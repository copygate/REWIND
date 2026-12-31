"""A smoke run cannot be scored, and the falsifier refuses a run it cannot prove is the run it was told it is.

Every test here is one of the attacks the audit ran against the repository on 31 December 2026, kept as a test so the
hole cannot come back:

* the README's smoke line for three arms, then the README's falsifier line on those three directories, printed
  **ALIVE** — because a smoke run trained for one epoch on sixteen windows with the gate's warmup disabled, and nothing
  recorded that;
* a copy of one arm's directory with a single string changed was scored as another arm;
* a single day block made the paired bootstrap return a zero-width interval, so every interval "excluded zero".

A refusal is only worth having if the honest path still works, so the last test trains three real arms and scores them.
"""
import json
import os
import shutil

import numpy as np
import pytest

from utils import report as report_module
import main as train_module
from test_learning import synthetic_dataset, train_arm


def train(config_path, arm, smoke=False):
    if smoke:
        train_module.main(["--config_path", config_path, "--arm", arm, "--device", "cpu", "--smoke"])
    else:
        return train_arm(config_path, arm)
    save = json.load(open(config_path))["save"]
    return sorted(os.path.join(save, d) for d in os.listdir(save) if d.startswith(arm + "-s"))[-1]


def test_a_smoke_run_records_that_it_is_one(tmp_path, capsys):
    config_path, _ = synthetic_dataset(tmp_path)
    run = train(config_path, "rewind", smoke=True)
    printed = capsys.readouterr().out

    assert "-smoke-" in os.path.basename(run), f"the run directory is not named as a smoke run: {run}"
    assert json.load(open(os.path.join(run, "config.json"))).get("smoke") is True, "config.json does not record smoke"
    assert json.load(open(os.path.join(run, "metadata.json"))).get("smoke") is True, "metadata.json does not record smoke"
    assert "SMOKE RUN" in printed and "repeat-last-week rule alone scores" in printed, (
        "a smoke run printed a test MAE without saying what it measured:\n" + printed[-1500:])


def test_the_falsifier_refuses_a_smoke_run(tmp_path):
    config_path, _ = synthetic_dataset(tmp_path)
    arm = train(config_path, "rewind", smoke=True)
    base = train(config_path, "base", smoke=True)
    with pytest.raises(SystemExit) as refusal:
        report_module.main(["--config_path", config_path, "--arm-run", arm, "--base-run", base])
    assert "smoke" in str(refusal.value), refusal.value


def test_the_falsifier_refuses_a_copied_directory(tmp_path):
    config_path, _ = synthetic_dataset(tmp_path)
    base_run = train_arm(config_path, "base")
    arm_run = train_arm(config_path, "rewind")

    # the audit's attack: copy one arm's directory, change the arm string, and hand it over as the other arm
    forged = str(tmp_path / "forged-rewind")
    shutil.copytree(base_run, forged)
    forged_config = json.load(open(os.path.join(forged, "config.json")))
    forged_config["arm"] = "rewind"
    json.dump(forged_config, open(os.path.join(forged, "config.json"), "w"))

    with pytest.raises(SystemExit) as refusal:
        report_module.main(["--config_path", config_path, "--arm-run", forged, "--base-run", base_run])
    assert "identical predictions" in str(refusal.value), refusal.value

    # and the same forged directory against the real arm's run is refused for the other reason: the base is not a base
    with pytest.raises(SystemExit) as refusal:
        report_module.main(["--config_path", config_path, "--arm-run", forged, "--base-run", arm_run])
    assert "base" in str(refusal.value), refusal.value


def test_the_falsifier_refuses_one_day_block(tmp_path):
    config_path, _ = synthetic_dataset(tmp_path)
    base_run = train_arm(config_path, "base")
    arm_run = train_arm(config_path, "rewind")
    # both sides moved onto the same single day of origins, so the window check passes and only the block count is left
    moved = {}
    for source, name in ((arm_run, "one-day-arm"), (base_run, "one-day-base")):
        target = str(tmp_path / name)
        shutil.copytree(source, target)
        predictions = np.load(os.path.join(target, "preds_best.npz"))
        arrays = {key: predictions[key] for key in predictions.files}
        arrays["origins"] = 1140 + (np.arange(len(arrays["origins"])) % 5)       # every origin inside one 288-step day
        np.savez_compressed(os.path.join(target, "preds_best.npz"), **arrays)
        moved[name] = target
    with pytest.raises(SystemExit) as refusal:
        report_module.main(["--config_path", config_path, "--arm-run", moved["one-day-arm"],
                            "--base-run", moved["one-day-base"]])
    assert "day block" in str(refusal.value), refusal.value


def test_a_real_run_still_scores(tmp_path):
    """The refusals must not close the honest path: three trained arms still produce a verdict and its identities."""
    config_path, _ = synthetic_dataset(tmp_path)
    base_run = train_arm(config_path, "base")
    arm_run = train_arm(config_path, "rewind")
    blind_run = train_arm(config_path, "rewind_blind")
    out = tmp_path / "report.json"
    report_module.main(["--config_path", config_path, "--arm-run", arm_run, "--base-run", base_run,
                        "--blind-run", blind_run, "--out", str(out)])
    body = json.load(open(out))
    assert body["verdict"]["overall"].split(":")[0] in {"ALIVE", "DEAD", "FAILS THE GUARD", "RULE-EQUIVALENT",
                                                       "DUPLICATE ARTEFACT", "INCOMPLETE"}, body["verdict"]
    assert set(body["runs"]) == {"arm", "base", "blind"}, body["runs"]
    assert body["runs"]["arm"]["epochs"] == json.load(open(os.path.join(arm_run, "metadata.json")))["epochs_run"]
    assert body["runs"]["arm"]["smoke"] is False
    print(f"[refusals] honest path still scores: {body['verdict']['overall'][:50]} | runs {sorted(body['runs'])}")
