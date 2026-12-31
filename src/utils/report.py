"""Score REWIND against the two things it has to beat, on the cells that decide it.

    python3 src/utils/report.py --config_path config/PEMS08.json --arm-run save/rewind-s1-... --base-run save/base-s1-...

`--arm-run` may be repeated, once per seed. The first directory is the one every comparison is computed on; the rest
are read for the seed spread, which is printed beside the verdict because a difference smaller than the run-to-run
spread is not resolvable at that seed count. `RESULT` in the label needs the released protocol at three seeds, and
the label counts the directories it was given rather than assuming them.

The question, fixed in docs/DESIGN.md before the model was built:

  F1  On the scored test cells where the exact-match rule does NOT fire, is REWIND's MAE lower than the backbone's
      (which is what the rule leaves there), with a paired day-block interval excluding zero?
  F2  On the cells where the rule DOES fire, is REWIND not worse than the rule (interval's upper bound within
      +0.05 MAE)?
  F3  Does REWIND beat its capacity-matched blind control on the same F1 cells?
  F4  Does F1 hold on the distinct sensors, not only on the duplicated columns?

The rule is applied to the baseline run's own predictions here, so both sides of every comparison are on the same
backbone budget. Everything is computed from a run's saved predictions; nothing is retrained.
"""
import argparse
import json
import os
import sys
from pathlib import Path

if __package__ in (None, ""):            # run as a script: put src/ on the path so the package imports resolve
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from utils import util
from utils.engine import build_model

RESULT_EPOCHS = 300          # the full protocol
RESULT_SEEDS = 3             # README and DESIGN.md: a result is the released protocol at three seeds
MINIMUM_TEST_WINDOWS = 100   # below this a "test split" is a wiring check; PeMS08 ships 3,549


# ------------------------------------------------------------------ predictions from a finished run
def load_run(run_dir, role):
    """A finished run's saved predictions, and the identity the run itself recorded. Nothing is rebuilt.

    The first version of this function rebuilt the arm from its checkpoint and scored it, and it was wrong in a way
    nothing caught for a day: the gate's schedule (`_epoch`) is not in a state dict, so a rebuilt arm sat at epoch 0,
    its weight was masked to zero by the warmup, and the report scored the bare backbone of a model trained with the
    gate open. Reading `preds_best.npz` makes the report a function of an artefact.

    The second version read the arm from the run but the dataset, the epoch count and the seed from `--config_path`,
    which is the file the caller typed, not the run. That is how a two-epoch run could be reported as "SIGNAL - 300
    epochs", and how a copy of one arm's directory could be scored as another arm. Every identity field now comes from
    the run's own `config.json` and `metadata.json`, and a run that cannot prove it is the run the caller asked for is
    refused rather than scored. `role` is what the caller believes this directory is: `arm`, `base` or `blind`.
    """
    config_path = os.path.join(run_dir, "config.json")
    metadata_path = os.path.join(run_dir, "metadata.json")
    if not os.path.exists(config_path) or not os.path.exists(metadata_path):
        raise SystemExit(f"{run_dir} has no config.json/metadata.json: it is not a run directory this report can read")
    run_config = json.load(open(config_path))
    run_metadata = json.load(open(metadata_path))
    arm = run_config.get("arm")
    if arm is None:
        raise SystemExit(f"{run_dir}/config.json records no arm; refusing to guess which one it was")
    expected = {"arm": None, "base": "base", "blind": "rewind_blind"}[role]
    if expected is not None and arm != expected:
        raise SystemExit(f"--{role}-run points at a run whose arm is {arm!r}; this argument is for {expected!r}")
    if role == "arm" and arm == "base":
        raise SystemExit("--arm-run points at the backbone itself; the arm has to be the model being tested")
    if run_config.get("smoke") or run_metadata.get("smoke"):
        raise SystemExit(f"{run_dir} is a --smoke run: one epoch on sixteen windows with the gate's warmup disabled. "
                         f"Its numbers are a wiring check, not a measurement, and this report will not score them")
    epochs = run_metadata.get("epochs_run")
    if epochs is None:
        raise SystemExit(f"{run_dir}/metadata.json records no epochs_run; a report cannot say what the run trained")
    path = os.path.join(run_dir, "preds_best.npz")
    if not os.path.exists(path):
        raise SystemExit(f"no saved predictions at {path}: this report is a function of a run's artefacts, and the "
                         f"artefact is missing. Refusing to rebuild the model instead.")
    prediction_file = np.load(path)
    for required_key in ("test_p", "test_y", "origins"):
        if required_key not in prediction_file.files:
            raise SystemExit(f"{path} has no {required_key!r}; it predates the prediction contract and cannot be scored")
    return {"pred": np.asarray(prediction_file["test_p"], dtype=np.float64), "real": np.asarray(prediction_file["test_y"], dtype=np.float64),
            "origins": np.asarray(prediction_file["origins"], dtype=np.int64),
            "weight": None if "weight" not in prediction_file.files else np.asarray(prediction_file["weight"], dtype=np.float64),
            "cfg": run_config, "arm": arm, "role": role, "directory": os.path.abspath(run_dir),
            "dataset": run_config.get("dataset_class"), "epochs": int(epochs), "seed": run_config.get("seed"),
            "splits": run_metadata.get("splits") or {}}


def label_for(arm_runs):
    """`RESULT` only for the released protocol at RESULT_SEEDS distinct seeds. Anything else says what it is.

    The old label asked one question, "are there 300 epochs", and answered it with one directory, so a single
    seed was printed as a RESULT while README.md and docs/DESIGN.md both say a result is three seeds. The label is
    the one sentence a reader takes a number away with, so it counts the seeds it was given.
    """
    epochs = min(run["epochs"] for run in arm_runs)
    if epochs >= RESULT_EPOCHS and len(arm_runs) >= RESULT_SEEDS:
        return "RESULT - %d epochs, %d seeds" % (epochs, len(arm_runs))
    reasons = []
    if epochs < RESULT_EPOCHS:
        reasons.append("%d of %d epochs" % (epochs, RESULT_EPOCHS))
    if len(arm_runs) < RESULT_SEEDS:
        reasons.append("%d of %d seeds" % (len(arm_runs), RESULT_SEEDS))
    return "SIGNAL - %s: a direction check, not a result" % ", ".join(reasons)


def check_comparable(arm_run, base_run, blind_run):
    """Refuse a comparison the report cannot prove is a comparison.

    Three runs from one protocol share a dataset, a window set and an epoch budget. A report that scores two runs
    that disagree on any of those is not comparing the arms; it is comparing whatever the caller happened to have on
    disk, which is exactly how a copied directory becomes an ALIVE verdict.
    """
    if arm_run["dataset"] != base_run["dataset"]:
        raise SystemExit(f"the arm ran on {arm_run['dataset']} and the base on {base_run['dataset']}: nothing here is comparable")
    if arm_run["epochs"] != base_run["epochs"]:
        raise SystemExit(f"the arm trained {arm_run['epochs']} epochs and the base {base_run['epochs']}: an undertrained "
                         f"arm against a trained one is not a comparison")
    if blind_run is not None:
        if blind_run["dataset"] != arm_run["dataset"] or blind_run["epochs"] != arm_run["epochs"]:
            raise SystemExit("the blind control was trained on another dataset or for another number of epochs")
        if blind_run["arm"] == arm_run["arm"]:
            raise SystemExit("--blind-run and --arm-run are the same arm; the control has to be a different model")
    for run in (arm_run, base_run) + ((blind_run,) if blind_run is not None else ()):
        if len(run["origins"]) < MINIMUM_TEST_WINDOWS:
            raise SystemExit(f"the {run['role']} run was scored on {len(run['origins'])} test windows, below the "
                             f"{MINIMUM_TEST_WINDOWS} this report will call a test split. A run that small is a wiring "
                             f"check: its numbers are not a measurement and its verdict is not a verdict")
    if np.array_equal(arm_run["pred"], base_run["pred"]):
        raise SystemExit(f"{arm_run['directory']} and {base_run['directory']} hold identical predictions: one of them "
                         f"is a copy of the other, or both were scored from the same artefact. Refusing to report a "
                         f"comparison between a run and itself")
    if arm_run["arm"] == base_run["arm"]:
        raise SystemExit(f"--arm-run and --base-run are both {arm_run['arm']!r}: the report would compare a run with itself")

def rule_masks(raw, origins, input_length=12, lag_steps=2016, forecast_horizon=12):
    """Per (window, sensor): does the exact-match rule fire; and the lagged target values it would substitute."""
    origin_steps = np.asarray(origins, dtype=np.int64)
    input_indices = origin_steps[:, None] + np.arange(input_length)[None, :] - input_length
    week_indices = input_indices - lag_steps
    if week_indices.min() < 0:
        raise IndexError("a test window is within one lag of the start of the array")
    step_matches = (raw[input_indices] == raw[week_indices])
    exact_match = step_matches.all(axis=1)                                     # (n, N)
    match_fraction = step_matches.mean(axis=1)                               # (n, N)
    target_steps = origin_steps[:, None] + np.arange(forecast_horizon)[None, :]
    lagged_values = raw[target_steps - lag_steps]                                  # (n, H, N)
    return exact_match, match_fraction, lagged_values


def distinct_sensor_columns(raw):
    """Indices of one representative per group of byte-identical sensor series."""
    first_column_for_series, kept_columns = {}, []
    for sensor_index in range(raw.shape[1]):
        series_bytes = raw[:, sensor_index].tobytes()
        if series_bytes in first_column_for_series:
            continue
        first_column_for_series[series_bytes] = sensor_index
        kept_columns.append(sensor_index)
    return np.asarray(kept_columns, dtype=int)


def compare_on_mask(name, err_a, err_b, mask, blocks, bootstrap_reps=2000, seed=0):
    """MAE(b) - MAE(a) on `mask`, with the paired day-block interval. Negative means b is better."""
    cell_mask = np.asarray(mask, bool)
    if cell_mask.sum() == 0:
        return {"name": name, "cells": 0, "change": None, "lo": None, "hi": None, "mae_a": None, "mae_b": None}
    mean_a = float((err_a * cell_mask).sum() / cell_mask.sum())
    mean_b = float((err_b * cell_mask).sum() / cell_mask.sum())
    bootstrap = util.paired_bootstrap(err_a, err_b, cell_mask, blocks, bootstrap_reps=bootstrap_reps, seed=seed)
    return {"name": name, "cells": int(cell_mask.sum()), "mae_a": round(mean_a, 4), "mae_b": round(mean_b, 4),
            "change": round(bootstrap["change"], 4), "lo": round(bootstrap["lo"], 4), "hi": round(bootstrap["hi"], 4), "days": bootstrap["days"]}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", default="config/PEMS08.json")
    parser.add_argument("--arm-run", required=True, action="append",
                        help="a run directory; repeat it once per seed. The first is the one the comparisons use, and "
                             "a run labelled RESULT needs at least RESULT_SEEDS of them")
    parser.add_argument("--base-run", required=True)
    parser.add_argument("--blind-run", default=None)
    parser.add_argument("--split", default="test")
    parser.add_argument("--out", default=None)
    parser.add_argument("--reps", type=int, default=2000)
    args = parser.parse_args(argv)

    config = json.load(open(args.config_path))
    arm_runs = [load_run(directory, "arm") for directory in args.arm_run]
    arm_run = arm_runs[0]
    base_run = load_run(args.base_run, "base")
    blind_run = load_run(args.blind_run, "blind") if args.blind_run else None
    check_comparable(arm_run, base_run, blind_run)
    for extra_run in arm_runs[1:]:
        if extra_run["dataset"] != arm_run["dataset"] or extra_run["epochs"] != arm_run["epochs"]:
            raise SystemExit(f"{extra_run['directory']} trained {extra_run['epochs']} epochs on {extra_run['dataset']} and "
                             f"{arm_run['directory']} trained {arm_run['epochs']} on {arm_run['dataset']}: a seed is only a "
                             f"replicate of the same protocol")
        if np.array_equal(extra_run["pred"], arm_run["pred"]):
            raise SystemExit(f"{extra_run['directory']} and {arm_run['directory']} hold identical predictions: one is a "
                             f"copy of the other, and a copied seed is not a second seed")
    seeds = [run["seed"] for run in arm_runs]
    if len(set(seeds)) != len(seeds):
        raise SystemExit(f"the arm runs record the seeds {seeds}: two directories claiming one seed are one seed, "
                         f"and a spread computed over them is not a spread")
    if config.get("dataset_class") and arm_run["dataset"] and config["dataset_class"] != arm_run["dataset"]:
        raise SystemExit(f"--config_path is for {config['dataset_class']} and the run is {arm_run['dataset']}")
    # a day-block bootstrap over one block resamples the same block every time: lo == hi == change, so every
    # interval "excludes zero" and every verdict is an artefact of the window count rather than of the model
    day_block_count = int(len(np.unique(util.day_blocks(arm_run["origins"], int(config["output_dim"])))))
    if day_block_count < 2:
        raise SystemExit(f"the test windows cover {day_block_count} day block: a day-block bootstrap cannot say "
                         f"anything from one block, and an interval of zero width is not an interval that excludes "
                         f"zero. Refusing to print a verdict.")
    raw = np.load(os.path.join(config["data"], f"{config['dataset_class']}.npz"))["data"][:, :, 0].astype(np.float64)
    input_length, forecast_horizon = int(config["input_length"]), int(config["output_dim"])
    lag_steps = int(config.get("lag", 2016))
    targets, arm_predictions, base_predictions = arm_run["real"], arm_run["pred"], base_run["pred"]
    exact_match, match_fraction, lagged_values = rule_masks(raw, arm_run["origins"], input_length=input_length, lag_steps=lag_steps, forecast_horizon=forecast_horizon)
    # the model's targets are float32; a float64 comparison would call every cell a non-copy and make the rule look
    # perfect and the gate look worthless for a reason that has nothing to do with either
    lagged_values = np.asarray(lagged_values, dtype=targets.dtype)
    scored_cells = targets != 0
    rule_fires = np.repeat(exact_match[:, None, :], forecast_horizon, axis=1) & scored_cells          # (n, H, N)
    rule_silent = (~np.repeat(exact_match[:, None, :], forecast_horizon, axis=1)) & scored_cells
    rule_predictions = np.where(rule_fires, lagged_values, base_predictions)                                # the rule applied to the baseline

    arm_error = np.abs(arm_predictions - targets)
    base_error = np.abs(base_predictions - targets)
    rule_error = np.abs(rule_predictions - targets)
    day_block_index = util.day_blocks(arm_run["origins"], forecast_horizon)

    # what the verdict rests on, printed with the verdict: a verdict whose inputs are invisible is the failure this
    # script exists to prevent
    run_identities = {}
    for role, run in (("arm", arm_run), ("base", base_run)) + ((("blind", blind_run),) if blind_run is not None else ()):
        run_identities[role] = {"directory": run["directory"], "arm": run["arm"], "dataset": run["dataset"],
                                "epochs": run["epochs"], "seed": run["seed"],
                                "test_windows": int(len(run["origins"])), "smoke": bool(run["cfg"].get("smoke"))}
    report_body = {
        "runs": run_identities,
        "dataset": config.get("dataset_class"),
        "arm": arm_run["arm"], "base_arm": base_run["arm"],
        "epochs": arm_run["epochs"], "seed": arm_run["seed"], "split": args.split,
        # one run is one seed. A result needs the full protocol at three seeds; this script scores one run at a
        # time, so what it prints is always a signal, whatever the epoch count says.
        # the run's own epoch count and seed, not the config file the caller typed: a two-epoch run reported as
        # "SIGNAL - 300 epochs" is the label lying about the one thing it exists to disclose
        # a result is the released protocol at three seeds, and this script used to say RESULT for one 300-epoch run
        # because it only ever saw one directory. A label that promises three seeds while scoring one is the same
        # class of failure as a smoke run scored as a measurement, so the label now counts what it was given.
        "label": label_for(arm_runs),
        "cells": {"scored": int(scored_cells.sum()), "rule_fires": int(rule_fires.sum()), "rule_silent": int(rule_silent.sum()),
                  "rule_fire_share": round(float(rule_fires.sum() / max(scored_cells.sum(), 1)), 4)},
        "rule": util.gate_quality(np.repeat(exact_match[:, None, :], forecast_horizon, axis=1), targets == lagged_values, targets),
        "comparisons": [
            compare_on_mask("F1 REWIND - base, cells the rule does not fire on", base_error, arm_error, rule_silent, day_block_index, args.reps),
            compare_on_mask("F2 REWIND - rule, cells the rule fires on", rule_error, arm_error, rule_fires, day_block_index, args.reps),
            compare_on_mask("all cells: REWIND - rule", rule_error, arm_error, scored_cells, day_block_index, args.reps),
            compare_on_mask("all cells: REWIND - base", base_error, arm_error, scored_cells, day_block_index, args.reps),
            compare_on_mask("all cells: rule - base", base_error, rule_error, scored_cells, day_block_index, args.reps),
        ],
    }

    # the strata the mechanism is supposed to win: the rule's trigger, one step short of it, and further away.
    # Name and mask are kept together, because the gate's per-stratum readout below has to use the same pairing: a
    # stratum that comes out empty is dropped here, and zipping two lists of different length would label the gate's
    # numbers with the wrong stratum.
    strata, kept_strata = [], []
    for stratum_name, stratum_mask in (("exact (rule fires)", match_fraction >= 1.0),
                    ("11 of 12 steps", (match_fraction >= 11 / 12) & (match_fraction < 1.0)),
                    ("10 of 12 or fewer", match_fraction < 11 / 12)):
        stratum_cells = np.repeat(stratum_mask[:, None, :], forecast_horizon, axis=1) & scored_cells
        if stratum_cells.sum() == 0:
            continue
        strata.append({"stratum": stratum_name, "cells": int(stratum_cells.sum()),
                       "share_target_equals_lag": round(float((targets == lagged_values)[stratum_cells].mean()), 4),
                       "mae_base": round(float((base_error * stratum_cells).sum() / stratum_cells.sum()), 4),
                       "mae_rule": round(float((rule_error * stratum_cells).sum() / stratum_cells.sum()), 4),
                       "mae_arm": round(float((arm_error * stratum_cells).sum() / stratum_cells.sum()), 4)})
        kept_strata.append((stratum_name, stratum_cells))
    report_body["strata"] = strata

    if arm_run["weight"] is not None:
        gate_weights = arm_run["weight"]
        gate_fires = (gate_weights >= 0.5) & scored_cells
        report_body["gate"] = {
            "mean_weight": round(float(gate_weights[scored_cells].mean()), 4),
            "fire_share": round(float(gate_fires.sum() / max(scored_cells.sum(), 1)), 4),
            "precision_vs_true_copy": round(float(((gate_weights >= 0.5) & (targets == lagged_values) & scored_cells).sum()
                                                  / max(((gate_weights >= 0.5) & scored_cells).sum(), 1)), 4),
            "recall_vs_true_copy": round(float(((gate_weights >= 0.5) & (targets == lagged_values) & scored_cells).sum()
                                               / max(((targets == lagged_values) & scored_cells).sum(), 1)), 4),
            "by_stratum": [{"stratum": name, "mean_weight": round(float(gate_weights[cell].mean()), 4)}
                           for name, cell in kept_strata],
        }

    # F3: the capacity-matched control
    if blind_run is not None:
        blind_error = np.abs(blind_run["pred"] - targets)
        report_body["comparisons"].append(
            compare_on_mask("F3 REWIND - blind control, cells the rule does not fire on", blind_error, arm_error, rule_silent,
                    day_block_index, args.reps))
        report_body["comparisons"].append(
            compare_on_mask("blind control - base, all cells", base_error, blind_error, scored_cells, day_block_index, args.reps))

    # the duplicate-sensor guard: the released arrays repeat whole series, and a gain that lives only there is a
    # duplicate artifact rather than a mechanism
    distinct_sensors = distinct_sensor_columns(raw)
    report_body["distinct_sensors"] = {
        "kept": int(len(distinct_sensors)), "of": int(raw.shape[1]),
        "F1": compare_on_mask("F1 on distinct sensors", base_error[:, :, distinct_sensors], arm_error[:, :, distinct_sensors],
                      rule_silent[:, :, distinct_sensors], day_block_index, args.reps),
    }

    # the verdict, by the rule written before the model. F3 and F4 are requirements, not options: the design
    # document says a gain that a capacity-matched blind control also gets is parameters, and a gain that lives on
    # duplicated sensors is an artefact of the released arrays. A report that could print ALIVE with the control never
    # trained would be the document and the code disagreeing, which is worse than either.
    by_name = {x["name"]: x for x in report_body["comparisons"]}
    # the seed floor: paired-block-stats asks for the run-to-run spread beside the comparison, because a difference
    # smaller than the spread between two seeds of the same arm is not resolvable at this seed count, whatever its
    # interval says. It is reported here and it does not move the verdict: the verdict rules were fixed in
    # docs/DESIGN.md before the model was built, and a rule changed after seeing the interval is not a rule.
    if len(arm_runs) > 1:
        scored = arm_runs[0]["real"] != 0
        seed_maes = [round(float(np.abs(run["pred"] - run["real"])[scored].mean()), 4) for run in arm_runs]
        seed_sd = round(float(np.std(seed_maes, ddof=1)), 4)
        f1_change = by_name["F1 REWIND - base, cells the rule does not fire on"]["change"]
        report_body["seed_floor"] = {
            "seeds": seeds, "mae_all_cells": seed_maes, "sd": seed_sd,
            "f1_change": f1_change,
            "note": ("F1's change is smaller than the spread between seeds of the arm itself: not resolvable at this "
                     "seed count" if f1_change is not None and abs(f1_change) < seed_sd else
                     "F1's change is larger than the spread between seeds of the arm itself"),
        }

    f1_result = by_name["F1 REWIND - base, cells the rule does not fire on"]
    f2_result = by_name["F2 REWIND - rule, cells the rule fires on"]
    f3_result = by_name.get("F3 REWIND - blind control, cells the rule does not fire on")
    f4_result = report_body["distinct_sensors"]["F1"]
    f1_passes = f1_result["change"] is not None and f1_result["change"] < 0 and f1_result["hi"] < 0
    f2_passes = f2_result["change"] is not None and f2_result["hi"] <= 0.05
    f3_passes = f3_result is not None and f3_result["change"] is not None and f3_result["change"] < 0 and f3_result["hi"] < 0
    f4_passes = f4_result["change"] is not None and f4_result["change"] < 0 and f4_result["hi"] < 0
    verdict = {"F1": "pass" if f1_passes else "fail", "F2": "pass" if f2_passes else "fail",
               "F3": "not run" if f3_result is None else ("pass" if f3_passes else "fail"),
               "F4": "pass" if f4_passes else "fail"}
    if not f1_passes:
        verdict["overall"] = "DEAD: REWIND does not beat the backbone where the rule is silent"
    elif not f2_passes:
        verdict["overall"] = "FAILS THE GUARD: it buys the silent cells by losing the ones the rule gets right"
    elif f3_result is None:
        verdict["overall"] = "INCOMPLETE: the capacity control was not run, so a gain cannot be attributed"
    elif not f3_passes:
        verdict["overall"] = "RULE-EQUIVALENT: a blind head with the same capacity does as well"
    elif not f4_passes:
        verdict["overall"] = "DUPLICATE ARTEFACT: the gain does not survive the distinct-sensor guard"
    else:
        verdict["overall"] = "ALIVE: the mechanism beats the rule where the rule cannot act, and keeps its cells"
    report_body["verdict"] = verdict

    out_path = Path(args.out) if args.out else Path(args.arm_run) / "report.json"
    out_path.write_text(json.dumps(report_body, indent=1))
    print(json.dumps(report_body, indent=1))
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
