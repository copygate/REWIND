"""The seam, not the parts: one array goes in, one verdict comes out, and every hop in between is checked.

The rest of the suite tests components in process. This file runs the shipped entry points as a user runs them —
`pre_process_data.py`, then `main.py` for each arm, then `report.py` — as subprocesses, in a working directory that
is neither the repository root nor free of spaces, with nothing passed between the steps except the files each one
writes. Three seams are the reason it exists:

* **the working directory.** Each step is started from `<tmp>/a directory with spaces`, never from the repository
  root. A path that only resolves from one directory, or a `sys.path` that only works there, fails here.
* **the artefact contract.** Each hop's output is asserted to exist and to have the shape the next hop reads: the
  three split files with `x`, `y` and `index`; the run directory's config, metadata, history, both checkpoints, both
  prediction sets, metrics and status; `preds_best.npz` with `test_p`, `test_y` and `origins`.
* **the number at the end.** The report must reproduce the run's own `metrics.json`, and its verdict must be one
  `docs/DESIGN.md` names.

A renamed key, a path that only resolves from the root, or a `status` written in another shape breaks this test and
nothing else in the suite.
"""
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from conftest import LAG, N, S, T, planted_array

REPO = Path(__file__).resolve().parents[1]
# The verdicts `docs/DESIGN.md` names, plus INCOMPLETE, which report.py prints when the capacity control was not
# trained. Anything else is a verdict the design does not define.
LEGAL_VERDICTS = {"ALIVE", "DEAD", "FAILS THE GUARD", "RULE-EQUIVALENT", "DUPLICATE ARTEFACT", "INCOMPLETE"}


def run_step(arguments, working_directory):
    """One shipped entry point, as a user starts it: a fresh process, that working directory, and a hard failure."""
    completed = subprocess.run([sys.executable] + [str(a) for a in arguments], cwd=str(working_directory),
                               capture_output=True, text=True)
    assert completed.returncode == 0, (f"{arguments[0]} exited {completed.returncode} from {working_directory}\n"
                                       f"stdout:\n{completed.stdout[-3000:]}\nstderr:\n{completed.stderr[-3000:]}")
    return completed.stdout


def fixture(root):
    """A raw array, an adjacency, a config and an empty working directory outside the repository."""
    root.mkdir(parents=True, exist_ok=True)
    array = planted_array()
    dataset_folder = root / "PEMS08"
    dataset_folder.mkdir(exist_ok=True)
    np.savez_compressed(dataset_folder / "PEMS08.npz", data=array[:, :, None].astype(np.float32))
    generator = torch.Generator().manual_seed(0)
    adjacency = (torch.rand(N, N, generator=generator) > 0.6).float()
    adjacency = ((adjacency + adjacency.T) > 0).float()
    adjacency.fill_diagonal_(0.0)
    adjacency_path = root / "adj_O8.pkl"
    with open(adjacency_path, "wb") as file_handle:
        pickle.dump([None, None, adjacency.numpy()], file_handle)
    config = json.load(open(REPO / "config" / "PEMS08.json"))
    config.update({"dataset_class": "PEMS08", "data": str(dataset_folder),
                   "adjacency matrix": str(adjacency_path), "num_nodes": N, "layers": 1,
                   "hidden_dimension": 8, "batch_size": 32, "max_epoch": 3, "N_t": S, "lag": LAG,
                   "input_length": T, "output_dim": T, "learning_rate": 3e-3,
                   "lr_decay_milestones": [2], "seed": 0, "save": str(root / "save"),
                   "rewind_warmup": 1, "rewind_ramp": 1})
    config_path = root / "config.json"
    config_path.write_text(json.dumps(config))
    elsewhere = root / "a directory with spaces"
    elsewhere.mkdir()
    return config_path, config, elsewhere


def check_the_hop_that_just_ran(config, stdout, arms):
    """Everything the previous hop promised, asserted before the next one reads it."""
    for split, expected in (("train", 0.6), ("val", 0.2), ("test", 0.2)):
        split_file = np.load(os.path.join(config["data"], f"{split}.npz"))
        assert set(split_file.files) >= {"x", "y", "index"}, f"{split}.npz lost a key: {split_file.files}"
        assert split_file["x"].shape[1:] == (T, N, 1), f"{split}.npz x is {split_file['x'].shape}"
        assert split_file["index"].shape == (len(split_file["x"]),), "index does not cover the windows"
    assert "windows" in stdout, "pre_process_data.py printed no window count"

    run_directories = {}
    for arm in arms:
        candidates = sorted(p for p in Path(config["save"]).glob(f"{arm}-s*") if p.is_dir())
        assert candidates, f"the {arm} run wrote no directory under {config['save']}"
        run = candidates[-1]
        run_directories[arm] = run
        for name in ("config.json", "metadata.json", "history.jsonl", "metrics.json", "status",
                     "checkpoint_best.pt", "checkpoint_final.pt", "preds_best.npz", "preds_final.npz",
                     "checkpoints/last.pt"):
            assert (run / name).exists(), f"{arm}: the run directory has no {name}"
        history = [json.loads(line) for line in (run / "history.jsonl").read_text().splitlines()]
        assert len(history) == config["max_epoch"], f"{arm}: {len(history)} history lines for {config['max_epoch']} epochs"
        assert [line["epoch"] for line in history] == list(range(config["max_epoch"])), f"{arm}: epochs are not 0..n"
        assert {"loss", "val_mae", "seconds"} <= set(history[0]), f"{arm}: history lost a field"
        metrics = json.loads((run / "metrics.json").read_text())
        assert {"test_at_best", "test_at_final", "best_epoch", "best_val_mae"} <= set(metrics), f"{arm}: metrics keys"
        metadata = json.loads((run / "metadata.json").read_text())
        assert metadata["status"] == "awaiting-backup", f"{arm}: metadata status is {metadata['status']!r}"
        assert metadata["seed"] == config["seed"], f"{arm}: metadata records seed {metadata['seed']}"
        assert (run / "status").read_text().strip() == "awaiting-backup", f"{arm}: the status file disagrees"
        predictions = np.load(run / "preds_best.npz")
        assert {"test_p", "test_y", "origins"} <= set(predictions.files), f"{arm}: preds_best lost a key"
        assert predictions["test_p"].shape == predictions["test_y"].shape, f"{arm}: predictions and targets differ"
        assert predictions["origins"].shape[0] == predictions["test_p"].shape[0], f"{arm}: origins do not cover"
    return run_directories


def test_one_array_to_one_verdict(tmp_path):
    """pre_process -> three arms -> the falsifier, from a directory that is not the repository root."""
    config_path, config, elsewhere = fixture(tmp_path)
    arms = ("base", "rewind", "rewind_blind")

    stdout = run_step([REPO / "src/utils/pre_process_data.py", "--dataset", "PEMS08", "--config", config_path], elsewhere)
    assert "windows" in stdout
    for arm in arms:
        run_step([REPO / "src/main.py", "--config_path", config_path, "--arm", arm, "--device", "cpu"], elsewhere)
    run_directories = check_the_hop_that_just_ran(config, stdout, arms)

    report_path = tmp_path / "report.json"
    run_step([REPO / "src/utils/report.py", "--config_path", config_path, "--arm-run", run_directories["rewind"],
              "--base-run", run_directories["base"], "--blind-run", run_directories["rewind_blind"],
              "--out", report_path], elsewhere)
    report = json.loads(report_path.read_text())

    assert report["arm"] == "rewind" and report["base_arm"] == "base", f"the report read the wrong arms: {report['arm']}"
    overall = report["verdict"]["overall"]
    assert any(overall.startswith(verdict) for verdict in LEGAL_VERDICTS), f"verdict {overall!r} is not in the design"
    assert set(report["verdict"]) >= {"F1", "F2", "F3", "F4", "overall"}, "the verdict lost a criterion"

    # the number the report attributes to the arm is the number the run recorded: the seam that makes the falsifier
    # a function of an artefact rather than of a rebuild
    recorded = json.loads((run_directories["rewind"] / "metrics.json").read_text())["test_at_best"]["mae"]
    scored = next(c for c in report["comparisons"] if c["name"].startswith("all cells: REWIND - base"))
    assert abs(scored["mae_b"] - recorded) < 1e-3, f"the report scored the arm at {scored['mae_b']}, the run at {recorded}"

    # and every comparison the design needs is present
    names = " | ".join(c["name"] for c in report["comparisons"])
    for required in ("F1 ", "F2 ", "F3 "):
        assert required in names, f"the report has no {required} comparison: {names}"
    print(f"[end to end] arms {arms} | report {overall} | arm MAE {scored['mae_b']:.3f} vs recorded {recorded:.3f}")


def test_a_resumed_run_keeps_the_same_artefact_contract(tmp_path):
    """One epoch, then the same run resumed to two: the schema after the resume is the schema before it."""
    config_path, config, elsewhere = fixture(tmp_path)
    run_step([REPO / "src/utils/pre_process_data.py", "--dataset", "PEMS08", "--config", config_path], elsewhere)
    first = json.loads(config_path.read_text())
    first["max_epoch"] = 1
    first_path = tmp_path / "one-epoch.json"
    first_path.write_text(json.dumps(first))
    run_step([REPO / "src/main.py", "--config_path", first_path, "--arm", "rewind", "--device", "cpu"], elsewhere)
    run = sorted(p for p in Path(config["save"]).glob("rewind-s*") if p.is_dir())[-1]
    assert len((run / "history.jsonl").read_text().splitlines()) == 1, "the first pass wrote the wrong history"

    run_step([REPO / "src/main.py", "--config_path", config_path, "--arm", "rewind", "--device", "cpu",
              "--resume", run, "--epochs", "2"], elsewhere)
    history = [json.loads(line) for line in (run / "history.jsonl").read_text().splitlines()]
    assert [line["epoch"] for line in history] == [0, 1], f"the resumed run's history is {[l['epoch'] for l in history]}"
    metrics = json.loads((run / "metrics.json").read_text())
    assert metrics["best_epoch"] in (0, 1), f"the resumed run recorded best_epoch {metrics['best_epoch']}"
    assert (run / "status").read_text().strip() == "awaiting-backup"
    predictions = np.load(run / "preds_best.npz")
    assert {"test_p", "test_y", "origins"} <= set(predictions.files), "the resumed run's predictions lost a key"

    # and the falsifier reads the resumed run without complaint
    base_run = sorted(p for p in Path(config["save"]).glob("base-s*") if p.is_dir())
    if not base_run:
        # the same epoch budget as the resumed arm: the falsifier refuses two runs that trained for different numbers
        # of epochs, which is one of the refusals the audit added
        run_step([REPO / "src/main.py", "--config_path", config_path, "--arm", "base", "--device", "cpu",
                  "--epochs", "2"], elsewhere)
        base_run = sorted(p for p in Path(config["save"]).glob("base-s*") if p.is_dir())
    report_path = tmp_path / "resumed-report.json"
    run_step([REPO / "src/utils/report.py", "--config_path", config_path, "--arm-run", run,
              "--base-run", base_run[-1], "--out", report_path], elsewhere)
    report = json.loads(report_path.read_text())
    assert any(report["verdict"]["overall"].startswith(v) for v in LEGAL_VERDICTS), report["verdict"]["overall"]
    print(f"[end to end] resumed run history {[l['epoch'] for l in history]} | verdict {report['verdict']['overall']}")
