"""The report's label counts the seeds it was given.

README.md and docs/DESIGN.md both say a result is the released protocol at three seeds, and report.py's own
`RESULT_SEEDS` says the same. The label asked one question, "are there 300 epochs", and answered it from one
directory, so a single 300-epoch seed printed `RESULT - 300 epochs, seed 1`: the document and the code disagreeing
about the one sentence a reader takes a number away with, which is the failure this repository keeps finding.

The run directories here are written by hand rather than trained. That is the point: the label is a function of what
the directories record, and building them directly is what makes each case cheap enough to test.
"""
import json
import os

import numpy as np
import pytest

from utils import report as report_module
from test_learning import synthetic_dataset


def a_run(tmp_path, name, config_path, arm, seed, epochs, offset):
    """A run directory holding a config, a metadata block and saved predictions, and nothing else."""
    config = json.load(open(config_path))
    test_split = np.load(os.path.join(config["data"], "test.npz"))
    targets = test_split["y"][..., 0].astype(np.float64)
    directory = tmp_path / name
    directory.mkdir()
    (directory / "config.json").write_text(json.dumps({
        "arm": arm, "dataset_class": config["dataset_class"], "seed": seed, "smoke": False,
        "data": config["data"], "input_length": config["input_length"], "output_dim": config["output_dim"],
        "lag": config["lag"], "N_t": config["N_t"]}))
    (directory / "metadata.json").write_text(json.dumps({"epochs_run": epochs, "splits": {}, "smoke": False}))
    np.savez_compressed(directory / "preds_best.npz", test_p=targets + offset, test_y=targets,
                        origins=test_split["index"])
    return str(directory)


def score(config_path, arm_runs, base_run, tmp_path, name="report.json"):
    out_path = tmp_path / name
    argv = ["--config_path", config_path, "--base-run", base_run, "--out", str(out_path)]
    for run in arm_runs:
        argv += ["--arm-run", run]
    report_module.main(argv)
    return json.load(open(out_path))


def test_one_three_hundred_epoch_run_is_not_a_result(tmp_path):
    config_path, _ = synthetic_dataset(tmp_path)
    arm = a_run(tmp_path, "rewind-s1", config_path, "rewind", 1, 300, 1.0)
    base = a_run(tmp_path, "base-s1", config_path, "base", 1, 300, 2.0)
    body = score(config_path, [arm], base, tmp_path)
    assert "RESULT" not in body["label"], body["label"]
    assert "1 of 3 seeds" in body["label"], body["label"]


def test_three_seeds_at_the_released_protocol_are_a_result(tmp_path):
    config_path, _ = synthetic_dataset(tmp_path)
    arms = [a_run(tmp_path, f"rewind-s{seed}", config_path, "rewind", seed, 300, float(seed)) for seed in (1, 2, 3)]
    base = a_run(tmp_path, "base-s1", config_path, "base", 1, 300, 4.0)
    body = score(config_path, arms, base, tmp_path)
    assert body["label"] == "RESULT - 300 epochs, 3 seeds", body["label"]
    assert body["seed_floor"]["seeds"] == [1, 2, 3], body["seed_floor"]
    assert body["seed_floor"]["sd"] > 0, body["seed_floor"]


def test_a_copied_seed_is_refused(tmp_path):
    config_path, _ = synthetic_dataset(tmp_path)
    first = a_run(tmp_path, "rewind-s1", config_path, "rewind", 1, 300, 1.0)
    copy = a_run(tmp_path, "rewind-s2", config_path, "rewind", 2, 300, 1.0)      # same predictions, different seed
    base = a_run(tmp_path, "base-s1", config_path, "base", 1, 300, 2.0)
    with pytest.raises(SystemExit) as refusal:
        score(config_path, [first, copy], base, tmp_path)
    assert "identical predictions" in str(refusal.value)


def test_two_directories_claiming_one_seed_are_refused(tmp_path):
    config_path, _ = synthetic_dataset(tmp_path)
    first = a_run(tmp_path, "rewind-a", config_path, "rewind", 1, 300, 1.0)
    second = a_run(tmp_path, "rewind-b", config_path, "rewind", 1, 300, 2.0)
    base = a_run(tmp_path, "base-s1", config_path, "base", 1, 300, 3.0)
    with pytest.raises(SystemExit) as refusal:
        score(config_path, [first, second], base, tmp_path)
    assert "two directories claiming one seed" in str(refusal.value)
