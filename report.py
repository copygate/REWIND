"""Score REWIND against the two things it has to beat, on the cells that decide it.

    python3 report.py --config_path config/PEMS08.json --arm-run save/rewind-s1-... --base-run save/base-s1-...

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

import numpy as np
import torch

import util
from engine import build_model

RESULT_EPOCHS = 300          # the full protocol
RESULT_SEEDS = 3


# ------------------------------------------------------------------ predictions from a finished run
def load_run(run_dir, config):
    """A finished run's saved predictions, and the config that produced them. Nothing is rebuilt.

    The first version of this function rebuilt the arm from its checkpoint and scored it, and it was wrong in a way
    nothing caught for a day: the gate's schedule (`_epoch`) is not in a state dict, so a rebuilt arm sat at epoch 0,
    its weight was masked to zero by the warmup, and the report scored the bare backbone of a model trained with the
    gate open. On the fixture that read 43.36 against the run's own 7.59, and it printed a verdict about the wrong
    model. Reading `preds_best.npz` makes the report a function of an artefact rather than of a rebuild, which is also
    what makes it checkable by someone who does not trust this code: `tests/test_report_matches_run.py` requires the
    report's number to equal the run's own `metrics.json`.
    """
    cfg = dict(config)
    cfg["arm"] = json.load(open(os.path.join(run_dir, "config.json")))["arm"]
    path = os.path.join(run_dir, "preds_best.npz")
    if not os.path.exists(path):
        raise SystemExit(f"no saved predictions at {path}: this report is a function of a run's artefacts, and the "
                         f"artefact is missing. Refusing to rebuild the model instead.")
    z = np.load(path)
    for key in ("test_p", "test_y", "origins"):
        if key not in z.files:
            raise SystemExit(f"{path} has no {key!r}; it predates the prediction contract and cannot be scored")
    return {"pred": np.asarray(z["test_p"], dtype=np.float64), "real": np.asarray(z["test_y"], dtype=np.float64),
            "origins": np.asarray(z["origins"], dtype=np.int64),
            "weight": None if "weight" not in z.files else np.asarray(z["weight"], dtype=np.float64),
            "cfg": cfg, "arm": cfg["arm"]}


def rule_masks(raw, origins, seq_x=12, lag=2016, horizon=12):
    """Per (window, sensor): does the exact-match rule fire; and the lagged target values it would substitute."""
    o = np.asarray(origins, dtype=np.int64)
    idx_x = o[:, None] + np.arange(seq_x)[None, :] - seq_x
    idx_w = idx_x - lag
    if idx_w.min() < 0:
        raise IndexError("a test window is within one lag of the start of the array")
    eq = (raw[idx_x] == raw[idx_w])
    exact = eq.all(axis=1)                                     # (n, N)
    match_frac = eq.mean(axis=1)                               # (n, N)
    steps = o[:, None] + np.arange(horizon)[None, :]
    lagged = raw[steps - lag]                                  # (n, H, N)
    return exact, match_frac, lagged


def distinct_columns(raw):
    """Indices of one representative per group of byte-identical sensor series."""
    seen, keep = {}, []
    for j in range(raw.shape[1]):
        h = raw[:, j].tobytes()
        if h in seen:
            continue
        seen[h] = j
        keep.append(j)
    return np.asarray(keep, dtype=int)


def compare(name, err_a, err_b, mask, blocks, reps=2000, seed=0):
    """MAE(b) - MAE(a) on `mask`, with the paired day-block interval. Negative means b is better."""
    m = np.asarray(mask, bool)
    if m.sum() == 0:
        return {"name": name, "cells": 0, "change": None, "lo": None, "hi": None, "mae_a": None, "mae_b": None}
    a = float((err_a * m).sum() / m.sum())
    b = float((err_b * m).sum() / m.sum())
    bs = util.paired_bootstrap(err_a, err_b, m, blocks, reps=reps, seed=seed)
    return {"name": name, "cells": int(m.sum()), "mae_a": round(a, 4), "mae_b": round(b, 4),
            "change": round(bs["change"], 4), "lo": round(bs["lo"], 4), "hi": round(bs["hi"], 4), "days": bs["days"]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config_path", default="config/PEMS08.json")
    ap.add_argument("--arm-run", required=True)
    ap.add_argument("--base-run", required=True)
    ap.add_argument("--blind-run", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default=None)
    ap.add_argument("--reps", type=int, default=2000)
    a = ap.parse_args(argv)

    config = json.load(open(a.config_path))
    arm = load_run(a.arm_run, config)
    base = load_run(a.base_run, config)
    raw = np.load(os.path.join(config["data"], f"{config['dataset_class']}.npz"))["data"][:, :, 0].astype(np.float64)
    seq_x, horizon = int(config["input_length"]), int(config["output_dim"])
    lag = int(config.get("lag", 2016))
    if not np.array_equal(arm["origins"], base["origins"]):
        raise SystemExit("the two runs were scored on different windows; nothing here is comparable")

    y, p_arm, p_base = arm["real"], arm["pred"], base["pred"]
    exact, match_frac, lagged = rule_masks(raw, arm["origins"], seq_x=seq_x, lag=lag, horizon=horizon)
    # the model's targets are float32; a float64 comparison would call every cell a non-copy and make the rule look
    # perfect and the gate look worthless for a reason that has nothing to do with either
    lagged = np.asarray(lagged, dtype=y.dtype)
    scored = y != 0
    fire = np.repeat(exact[:, None, :], horizon, axis=1) & scored          # (n, H, N)
    nonfire = (~np.repeat(exact[:, None, :], horizon, axis=1)) & scored
    p_rule = np.where(fire, lagged, p_base)                                # the rule applied to the baseline

    err_arm = np.abs(p_arm - y)
    err_base = np.abs(p_base - y)
    err_rule = np.abs(p_rule - y)
    blocks = util.day_blocks(arm["origins"], horizon)

    report = {
        "dataset": config.get("dataset_class"),
        "arm": arm["arm"], "base_arm": base["arm"],
        "epochs": int(config["max_epoch"]), "seed": int(config["seed"]), "split": a.split,
        # one run is one seed. A result needs the full protocol at three seeds; this script scores one run at a
        # time, so what it prints is always a signal, whatever the epoch count says.
        "label": ("SIGNAL - %d epochs, one seed: a direction check, not a result"
                  % int(config["max_epoch"])),
        "cells": {"scored": int(scored.sum()), "rule_fires": int(fire.sum()), "rule_silent": int(nonfire.sum()),
                  "rule_fire_share": round(float(fire.sum() / max(scored.sum(), 1)), 4)},
        "rule": util.gate_quality(np.repeat(exact[:, None, :], horizon, axis=1), y == lagged, y),
        "comparisons": [
            compare("F1 REWIND - base, cells the rule does not fire on", err_base, err_arm, nonfire, blocks, a.reps),
            compare("F2 REWIND - rule, cells the rule fires on", err_rule, err_arm, fire, blocks, a.reps),
            compare("all cells: REWIND - rule", err_rule, err_arm, scored, blocks, a.reps),
            compare("all cells: REWIND - base", err_base, err_arm, scored, blocks, a.reps),
            compare("all cells: rule - base", err_base, err_rule, scored, blocks, a.reps),
        ],
    }

    # the strata the mechanism is supposed to win: the rule's trigger, one step short of it, and further away.
    # Name and mask are kept together, because the gate's per-stratum readout below has to use the same pairing: a
    # stratum that comes out empty is dropped here, and zipping two lists of different length would label the gate's
    # numbers with the wrong stratum.
    strata, kept = [], []
    for name, m in (("exact (rule fires)", match_frac >= 1.0),
                    ("11 of 12 steps", (match_frac >= 11 / 12) & (match_frac < 1.0)),
                    ("10 of 12 or fewer", match_frac < 11 / 12)):
        cell = np.repeat(m[:, None, :], horizon, axis=1) & scored
        if cell.sum() == 0:
            continue
        strata.append({"stratum": name, "cells": int(cell.sum()),
                       "share_target_equals_lag": round(float((y == lagged)[cell].mean()), 4),
                       "mae_base": round(float((err_base * cell).sum() / cell.sum()), 4),
                       "mae_rule": round(float((err_rule * cell).sum() / cell.sum()), 4),
                       "mae_arm": round(float((err_arm * cell).sum() / cell.sum()), 4)})
        kept.append((name, cell))
    report["strata"] = strata

    if arm["weight"] is not None:
        w = arm["weight"]
        fire_arm = (w >= 0.5) & scored
        report["gate"] = {
            "mean_weight": round(float(w[scored].mean()), 4),
            "fire_share": round(float(fire_arm.sum() / max(scored.sum(), 1)), 4),
            "precision_vs_true_copy": round(float(((w >= 0.5) & (y == lagged) & scored).sum()
                                                  / max(((w >= 0.5) & scored).sum(), 1)), 4),
            "recall_vs_true_copy": round(float(((w >= 0.5) & (y == lagged) & scored).sum()
                                               / max(((y == lagged) & scored).sum(), 1)), 4),
            "by_stratum": [{"stratum": name, "mean_weight": round(float(w[cell].mean()), 4)}
                           for name, cell in kept],
        }

    # F3: the capacity-matched control
    if a.blind_run:
        blind = load_run(a.blind_run, config)
        err_blind = np.abs(blind["pred"] - y)
        report["comparisons"].append(
            compare("F3 REWIND - blind control, cells the rule does not fire on", err_blind, err_arm, nonfire,
                    blocks, a.reps))
        report["comparisons"].append(
            compare("blind control - base, all cells", err_base, err_blind, scored, blocks, a.reps))

    # the duplicate-sensor guard: the released arrays repeat whole series, and a gain that lives only there is a
    # duplicate artifact rather than a mechanism
    keep = distinct_columns(raw)
    report["distinct_sensors"] = {
        "kept": int(len(keep)), "of": int(raw.shape[1]),
        "F1": compare("F1 on distinct sensors", err_base[:, :, keep], err_arm[:, :, keep],
                      nonfire[:, :, keep], blocks, a.reps),
    }

    # the verdict, by the rule written before the model. F3 and F4 are requirements, not options: the design
    # document says a gain that a capacity-matched blind control also gets is parameters, and a gain that lives on
    # duplicated sensors is an artefact of the released arrays. A report that could print ALIVE with the control never
    # trained would be the document and the code disagreeing, which is worse than either.
    c = {x["name"]: x for x in report["comparisons"]}
    f1 = c["F1 REWIND - base, cells the rule does not fire on"]
    f2 = c["F2 REWIND - rule, cells the rule fires on"]
    f3 = c.get("F3 REWIND - blind control, cells the rule does not fire on")
    f4 = report["distinct_sensors"]["F1"]
    f1_pass = f1["change"] is not None and f1["change"] < 0 and f1["hi"] < 0
    f2_pass = f2["change"] is not None and f2["hi"] <= 0.05
    f3_pass = f3 is not None and f3["change"] is not None and f3["change"] < 0 and f3["hi"] < 0
    f4_pass = f4["change"] is not None and f4["change"] < 0 and f4["hi"] < 0
    verdict = {"F1": "pass" if f1_pass else "fail", "F2": "pass" if f2_pass else "fail",
               "F3": "not run" if f3 is None else ("pass" if f3_pass else "fail"),
               "F4": "pass" if f4_pass else "fail"}
    if not f1_pass:
        verdict["overall"] = "DEAD: REWIND does not beat the backbone where the rule is silent"
    elif not f2_pass:
        verdict["overall"] = "FAILS THE GUARD: it buys the silent cells by losing the ones the rule gets right"
    elif f3 is None:
        verdict["overall"] = "INCOMPLETE: the capacity control was not run, so a gain cannot be attributed"
    elif not f3_pass:
        verdict["overall"] = "RULE-EQUIVALENT: a blind head with the same capacity does as well"
    elif not f4_pass:
        verdict["overall"] = "DUPLICATE ARTEFACT: the gain does not survive the distinct-sensor guard"
    else:
        verdict["overall"] = "ALIVE: the mechanism beats the rule where the rule cannot act, and keeps its cells"
    report["verdict"] = verdict

    out = Path(a.out) if a.out else Path(a.arm_run) / "report.json"
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
