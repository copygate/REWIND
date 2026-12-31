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
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def git_commit(repo=None):
    try:
        return subprocess.run(["git", "-C", str(repo or Path(__file__).resolve().parent), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def git_dirty(repo=None):
    try:
        out = subprocess.run(["git", "-C", str(repo or Path(__file__).resolve().parent), "status", "--porcelain"],
                             capture_output=True, text=True, check=True).stdout.strip()
        return bool(out)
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


def allocate_run_dir(base, run_id: str) -> Path:
    """A run directory that cannot overwrite an earlier run.

    A run id that already exists on disk is never reused: the new run gets `<run_id>-r2`, `-r3`, and so on. The rule
    exists because a run that overwrites another run's directory destroys the only copy of its predictions, which is
    exactly what happened to the PeMS08 reproduction before this was written.
    """
    base = Path(base)
    candidate = base / str(run_id)
    if not candidate.exists() or not any(candidate.iterdir()):
        return candidate
    n = 2
    while True:
        alt = base / f"{run_id}-r{n}"
        if not alt.exists() or not any(alt.iterdir()):
            return alt
        n += 1


class RunArtifacts:
    """A run directory. Create it before the first step; close it whatever happens.

    Two rules live here, both after the PeMS08 loss:

    * the directory is allocated through `allocate_run_dir`, so a run can never write over another run;
    * a run closes as `awaiting-backup`, not `completed`. It becomes `completed` only when `confirm_backup` records a
      receipt naming the Drive files that hold its predictions and metrics, which is the only evidence that a second
      copy exists.
    """

    def __init__(self, root, cfg, seed=None, data_paths=None, adjacency=None, splits=None,
                 scalars=None, parameter_counts=None, checkpoint_rule=None, extra=None):
        self.dir = Path(root)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.started = time.time()
        # append, not truncate: a resumed run reopens its own directory, and the epochs before the resume are
        # part of its history. A new run always gets a directory `allocate_run_dir` proved empty, so nothing else
        # can be appended to.
        self._history = open(self.dir / "history.jsonl", "a")
        self.write_json("config.json", cfg)
        meta = {
            "run": self.dir.name,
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
        if extra:
            meta.update(extra)
        self.meta = meta
        self.write_json("metadata.json", meta)
        self.set_status("running")

    def write_json(self, name, obj):
        with open(self.dir / name, "w") as f:
            json.dump(obj, f, indent=1, default=str)

    def set_status(self, status, **info):
        (self.dir / "status").write_text(status + "\n")
        self.meta["status"] = status
        self.meta.update(info)
        self.write_json("metadata.json", self.meta)

    def epoch(self, index, loss, val_mae, seconds=None):
        self._history.write(json.dumps({"epoch": int(index), "loss": float(loss), "val_mae": float(val_mae),
                                        "seconds": None if seconds is None else float(seconds)}) + "\n")
        self._history.flush()

    def checkpoint(self, state, name):
        torch.save(state, self.dir / f"checkpoint_{name}.pt")

    def predictions(self, name, arrays):
        np.savez_compressed(self.dir / f"preds_{name}.npz", **arrays)

    def metrics(self, obj):
        self.write_json("metrics.json", obj)

    def backup_receipt(self):
        """The Drive receipt for this run, or None when no copy has been confirmed."""
        path = self.dir / "backup.json"
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text())
        except Exception:
            return None

    def close(self, status="awaiting-backup", **info):
        """Close the run. `completed` is refused unless a backup receipt exists, so an unbacked run cannot look done."""
        if status == "completed" and self.backup_receipt() is None:
            status = "awaiting-backup"
            info["backup_required"] = "no backup.json: the predictions are not confirmed to be on Drive"
        self._history.close()
        info.setdefault("seconds", round(time.time() - self.started, 1))
        self.set_status(status, **info)


def confirm_backup(run_dir, drive_files, note=None):
    """Record that a run's predictions and metrics are on Drive. The only way a run becomes `completed`."""
    run_dir = Path(run_dir)
    receipt = {"confirmed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "drive_files": drive_files, "note": note}
    (run_dir / "backup.json").write_text(json.dumps(receipt, indent=1, default=str))
    status = run_dir / "status"
    status.write_text("completed\n")
    meta_path = run_dir / "metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        meta["status"] = "completed"
        meta["backup"] = receipt
        meta_path.write_text(json.dumps(meta, indent=1, default=str))
    return receipt
