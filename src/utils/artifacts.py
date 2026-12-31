"""Everything a run must leave behind, in one directory, so a number can be recomputed from the run itself.

A run directory holds:

    config.json        the resolved configuration the run used, not the file it came from
    metadata.json      commit, seed, environment, hardware, checksums, splits, scalars, parameter counts,
                       the checkpoint rule, and the status
    history.jsonl      one line per epoch: loss, validation MAE, and the time it took
    metrics.json       the final metrics, with the checkpoint each set came from
    checkpoint_best.pt / checkpoint_final.pt
    preds_best.npz / preds_final.npz
    status             completed, interrupted or failed, written last

Nothing essential to a run lives only in a kernel's private output. The status file is written on the way out and on
the way down, so an interrupted run is distinguishable from a finished one without reading a log.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch


def sha256_file(path, chunk=1 << 20):
    hasher = hashlib.sha256()
    with open(path, "rb") as file_handle:
        for chunk_bytes in iter(lambda: file_handle.read(chunk), b""):
            hasher.update(chunk_bytes)
    return hasher.hexdigest()


def git_commit(repo=None):
    try:
        return subprocess.run(["git", "-C", str(repo or Path(__file__).resolve().parent), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def git_dirty(repo=None):
    try:
        result = subprocess.run(["git", "-C", str(repo or Path(__file__).resolve().parent), "status", "--porcelain"],
                             capture_output=True, text=True, check=True).stdout.strip()
        return bool(result)
    except Exception:
        return None


def environment():
    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "processor": platform.processor() or None,
    }


def hardware():
    out = {"cuda": torch.cuda.is_available()}
    if torch.cuda.is_available():
        out["device_count"] = torch.cuda.device_count()
        out["devices"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        out["cudnn"] = torch.backends.cudnn.version()
    return out


def cuda_rng_state():
    """The CUDA generators' state, or None on a machine without a GPU.

    `torch.get_rng_state()` is the CPU generator only. A checkpoint that restores the CPU state and not the CUDA one
    resumes a GPU run with a fresh CUDA generator, so the dropout masks after the resume are not the ones the
    uninterrupted run would have drawn: the resumed run is a different run, and the difference is invisible because
    nothing in the log says so. It matters here because the durability rule is "a cut costs one epoch", and the
    2 January plan puts two runs in each twelve-hour session precisely so that a cut is survivable.
    """
    return torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None


def restore_cuda_rng_state(state):
    """Put the CUDA generators back where the checkpoint left them. True when it restored something."""
    if state is None or not torch.cuda.is_available():
        return False
    torch.cuda.set_rng_state_all(state)
    return True


def allocate_run_dir(base_directory, run_id: str) -> Path:
    """A run directory that cannot overwrite an earlier run.

    A run id that already exists on disk is never reused: the new run gets `<run_id>-r2`, `-r3`, and so on. The rule
    exists because a run that overwrites another run's directory destroys the only copy of its predictions, which is
    exactly what happened to the PeMS08 reproduction before this was written.
    """
    base_directory = Path(base_directory)
    candidate = base_directory / str(run_id)
    if not candidate.exists() or not any(candidate.iterdir()):
        return candidate
    suffix = 2
    while True:
        alternative = base_directory / f"{run_id}-r{suffix}"
        if not alternative.exists() or not any(alternative.iterdir()):
            return alternative
        suffix += 1


class RunArtifacts:
    """A run directory. Create it before the first step; close it whatever happens.

    Two rules live here, both after the PeMS08 loss:

    * the directory is allocated through `allocate_run_dir`, so a run can never write over another run;
    * a run closes as `awaiting-backup`, not `completed`. It becomes `completed` only when `confirm_backup` records a
      receipt naming the Drive files that hold its predictions and metrics, which is the only evidence that a second
      copy exists.
    """

    def __init__(self, root, config, seed=None, data_paths=None, adjacency=None, splits=None,
                 scalars=None, parameter_counts=None, checkpoint_rule=None, extra_fields=None):
        self.directory = Path(root)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.started_at = time.time()
        # append, not truncate: a resumed run reopens its own directory, and the epochs before the resume are
        # part of its history. A new run always gets a directory `allocate_run_dir` proved empty, so nothing else
        # can be appended to.
        self._history_file = open(self.directory / "history.jsonl", "a")
        self.write_json("config.json", config)
        meta = {
            "run": self.directory.name,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "commit": git_commit(),
            "commit_dirty": git_dirty(),
            "seed": seed,
            "environment": environment(),
            "hardware": hardware(),
            "data": {name: {"path": str(p), "sha256": sha256_file(p)} for name, p in (data_paths or {}).items()},
            "adjacency_sha256": None if adjacency is None else hashlib.sha256(
                np.ascontiguousarray(adjacency).tobytes()).hexdigest(),
            "splits": splits,
            "normalisation": scalars,
            "parameter_counts": parameter_counts,
            "checkpoint_rule": checkpoint_rule,
        }
        if extra_fields:
            meta.update(extra_fields)
        self.metadata = meta
        self.write_json("metadata.json", meta)
        self.set_status("running")

    def write_json(self, name, payload):
        with open(self.directory / name, "w") as f:
            json.dump(payload, f, indent=1, default=str)

    def set_status(self, status, **extra_fields):
        (self.directory / "status").write_text(status + "\n")
        self.metadata["status"] = status
        self.metadata.update(extra_fields)
        self.write_json("metadata.json", self.metadata)

    def epoch(self, epoch_index, batch_loss, validation_mae, seconds=None):
        self._history_file.write(json.dumps({"epoch": int(epoch_index), "loss": float(batch_loss), "val_mae": float(validation_mae),
                                        "seconds": None if seconds is None else float(seconds)}) + "\n")
        self._history_file.flush()

    def checkpoint(self, state, name):
        torch.save(state, self.directory / f"checkpoint_{name}.pt")

    def predictions(self, name, arrays):
        np.savez_compressed(self.directory / f"preds_{name}.npz", **arrays)

    def metrics(self, payload):
        self.write_json("metrics.json", payload)

    def backup_receipt(self):
        """The Drive receipt for this run, or None when no copy has been confirmed."""
        receipt_path = self.directory / "backup.json"
        if not receipt_path.exists():
            return None
        try:
            return json.loads(receipt_path.read_text())
        except Exception:
            return None

    def close(self, status="awaiting-backup", **extra_fields):
        """Close the run. `completed` is refused unless a backup receipt exists, so an unbacked run cannot look done."""
        if status == "completed" and self.backup_receipt() is None:
            status = "awaiting-backup"
            extra_fields["backup_required"] = "no backup.json: the predictions are not confirmed to be on Drive"
        self._history_file.close()
        extra_fields.setdefault("seconds", round(time.time() - self.started_at, 1))
        self.set_status(status, **extra_fields)


def confirm_backup(run_directory, drive_files, note=None):
    """Record that a run's predictions and metrics are on Drive. The only way a run becomes `completed`."""
    run_directory = Path(run_directory)
    receipt = {"confirmed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "drive_files": drive_files, "note": note}
    (run_directory / "backup.json").write_text(json.dumps(receipt, indent=1, default=str))
    status_file = run_directory / "status"
    status_file.write_text("completed\n")
    metadata_path = run_directory / "metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        metadata["status"] = "completed"
        metadata["backup"] = receipt
        metadata_path.write_text(json.dumps(metadata, indent=1, default=str))
    return receipt
