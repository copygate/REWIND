"""Score the repeat-gate arm against the two things it has to beat, on the cells that decide it.

    python3 -m regformer.report --prepared runs/prepared-pems08 \\
        --arm-run runs/repeat_gate-s0-... --base-run runs/base-s0-... [--blind-run runs/repeat_gate_blind-s0-...]

The question this script answers is fixed in `docs/DESIGN.md` and was written before the arm:

  F1  On the scored test cells where the exact-match rule does NOT fire, is the arm's MAE lower than the backbone's
      (which is what the rule leaves there), with a paired day-block interval excluding zero?
  F2  On the cells where the rule DOES fire, is the arm not worse than the rule (interval's upper bound within
      +0.05 MAE)?
  F3  Does the arm beat its capacity-matched blind control on the same F1 cells? Without this the gain is the extra
      parameters, not the repeat evidence.

The rule is the one already in the paper: for every window and sensor whose twelve input steps equal the same steps
one lag earlier, replace the prediction with the value one lag before each target step. It is applied to the
baseline run's own predictions here, so both sides of every comparison are on the same backbone budget.

Everything is computed from a run's saved checkpoint and the prepared array; nothing is retrained. The report is
written next to the arm run as `report.json`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from regformer import metrics
from regformer.metrics import day_blocks
from regformer.training import model_batch
from regformer.train import build

RESULT_EPOCHS = 300          # the full protocol
RESULT_SEEDS = 3


# ------------------------------------------------------------------ predictions from a finished run
def load_run(run_dir, prepared, split="test", device="cpu"):
    """Rebuild the arm from its config, load its best checkpoint, and predict the split."""
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    arm_name = cfg.get("arm") or _arm_from_run_id(run_dir.name)
    cfg["arm"] = arm_name
    model = build(arm_name, cfg)
    raw, sp, mean, std, adj = prepared
    steps = np.asarray(sp[split]["step"]) + int(cfg["seq_x"])
    if hasattr(model, "prepare"):
        # before the state dict: an arm's fitted buffers have the shape of the array, so the module has to be
        # prepared against the same data before its own saved buffers can be loaded into it
        model.prepare(raw, sp, mean, std, int(cfg["seq_x"]), int(cfg["slots"]))
    state = torch.load(run_dir / "checkpoint_best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(state)
    model.eval()
    preds, weights, ys = [], [], []
    with torch.no_grad():
        for i in range(0, len(steps), 16):
            x, y, s, kw = model_batch(model, raw, mean, std, steps[i:i + 16], int(cfg["seq_x"]),
                                      int(cfg["horizon"]), int(cfg["slots"]), lag=int(cfg.get("lag", 2016)))
            p = model(x, slot=s, adjacency=torch.as_tensor(adj, dtype=torch.float32), **kw)
            preds.append(p.cpu().numpy())
            ys.append(y.cpu().numpy())
            w = getattr(model, "last", {}).get("weight")
            weights.append(None if w is None else w.cpu().numpy())
    out = dict(pred=np.concatenate(preds), y=np.concatenate(ys), origins=steps, cfg=cfg, arm=arm_name)
    out["weight"] = None if weights[0] is None else np.concatenate(weights)
    return out


def _arm_from_run_id(name):
    """`<arm>-s<seed>-<timestamp>`: the run id carries the arm, for runs written before it was in the config."""
    parts = name.split("-")
    for i in range(len(parts) - 1, 0, -1):
        if len(parts[i]) > 1 and parts[i][0] == "s" and parts[i][1:].isdigit():
            return "-".join(parts[:i])
    raise SystemExit(f"cannot read the arm from the run id {name!r}; add it to the run's config.json")


def load_prepared(path):
    z = np.load(f"{path}/prepared.npz")
    raw = np.asarray(z["raw"], dtype=np.float64)
    sp = {k: {"step": z[k]} for k in ("train", "val", "test")}
    return raw, sp, float(z["mean"]), float(z["std"]), np.asarray(z["adjacency"])


# ------------------------------------------------------------------ the rule, and the cells it leaves alone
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


# ------------------------------------------------------------------ scoring
def compare(name, err_a, err_b, mask, blocks, reps=2000, seed=0):
    """MAE(b) - MAE(a) on `mask`, with the paired day-block interval. Negative means b is better."""
    m = np.asarray(mask, bool)
    if m.sum() == 0:
        return {"name": name, "cells": 0, "change": None, "lo": None, "hi": None,
                "mae_a": None, "mae_b": None}
    a = float((err_a * m).sum() / m.sum())
    b = float((err_b * m).sum() / m.sum())
    bs = metrics.paired_bootstrap(err_a, err_b, m, blocks, reps=reps, seed=seed)
    return {"name": name, "cells": int(m.sum()), "mae_a": round(a, 4), "mae_b": round(b, 4),
            "change": round(bs["change"], 4), "lo": round(bs["lo"], 4), "hi": round(bs["hi"], 4),
            "days": bs["days"]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared", required=True)
    ap.add_argument("--arm-run", required=True)
    ap.add_argument("--base-run", required=True)
    ap.add_argument("--blind-run", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default=None)
    ap.add_argument("--reps", type=int, default=2000)
    a = ap.parse_args(argv)

    raw, sp, mean, std, adj = load_prepared(a.prepared)
    prepared = (raw, sp, mean, std, adj)
    arm = load_run(a.arm_run, prepared, a.split)
    base = load_run(a.base_run, prepared, a.split)
    seq_x, horizon = int(arm["cfg"]["seq_x"]), int(arm["cfg"]["horizon"])
    lag = int(arm["cfg"].get("lag", 2016))
    if not np.array_equal(arm["origins"], base["origins"]):
        raise SystemExit("the two runs were scored on different windows; nothing here is comparable")

    y, p_arm, p_base = arm["y"], arm["pred"], base["pred"]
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
    blocks = day_blocks(arm["origins"], horizon)

    report = {
        "dataset": arm["cfg"].get("dataset") if isinstance(arm["cfg"], dict) else None,
        "arm": arm["arm"], "base_arm": base["arm"],
        "epochs": int(arm["cfg"]["epochs"]), "seed": int(arm["cfg"]["seed"]), "split": a.split,
        # one run is one seed. A result needs the full protocol at three seeds; this script scores one run at a
        # time, so what it prints is always a signal, whatever the epoch count says.
        "label": ("SIGNAL - %d epochs, one seed: a direction check, not a result"
                  % int(arm["cfg"]["epochs"])),
        "cells": {"scored": int(scored.sum()), "rule_fires": int(fire.sum()), "rule_silent": int(nonfire.sum()),
                  "rule_fire_share": round(float(fire.sum() / max(scored.sum(), 1)), 4)},
        "rule": metrics.gate_quality(np.repeat(exact[:, None, :], horizon, axis=1), y == lagged, y),
        "comparisons": [
            compare("F1 ReGFormer - base, cells the rule does not fire on", err_base, err_arm, nonfire, blocks, a.reps),
            compare("F2 ReGFormer - rule, cells the rule fires on", err_rule, err_arm, fire, blocks, a.reps),
            compare("all cells: ReGFormer - rule", err_rule, err_arm, scored, blocks, a.reps),
            compare("all cells: ReGFormer - base", err_base, err_arm, scored, blocks, a.reps),
            compare("all cells: rule - base", err_base, err_rule, scored, blocks, a.reps),
        ],
    }

    # the strata the mechanism is supposed to win: the rule's trigger, one step short of it, and further away
    strata = []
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
            "by_stratum": [{"stratum": s["stratum"],
                            "mean_weight": round(float(w[np.repeat(mm[:, None, :], horizon, axis=1) & scored].mean()), 4)}
                           for s, mm in zip(strata, (match_frac >= 1.0,
                                                     (match_frac >= 11 / 12) & (match_frac < 1.0),
                                                     match_frac < 11 / 12))],
        }

    # F3: the capacity-matched control
    if a.blind_run:
        blind = load_run(a.blind_run, prepared, a.split)
        err_blind = np.abs(blind["pred"] - y)
        report["comparisons"].append(
            compare("F3 ReGFormer - blind control, cells the rule does not fire on", err_blind, err_arm, nonfire,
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

    # the verdict, by the rule written before the arm
    c = {x["name"]: x for x in report["comparisons"]}
    f1 = c["F1 ReGFormer - base, cells the rule does not fire on"]
    f2 = c["F2 ReGFormer - rule, cells the rule fires on"]
    f1_pass = f1["change"] is not None and f1["change"] < 0 and f1["hi"] < 0
    f2_pass = f2["change"] is not None and f2["hi"] <= 0.05
    verdict = {"F1": "pass" if f1_pass else "fail", "F2": "pass" if f2_pass else "fail"}
    if "F3 ReGFormer - blind control, cells the rule does not fire on" in c:
        f3 = c["F3 ReGFormer - blind control, cells the rule does not fire on"]
        verdict["F3"] = "pass" if (f3["change"] is not None and f3["change"] < 0 and f3["hi"] < 0) else "fail"
    if not f1_pass:
        verdict["overall"] = "DEAD: ReGFormer does not beat the backbone where the rule is silent"
    elif not f2_pass:
        verdict["overall"] = "FAILS THE GUARD: it buys the silent cells by losing the ones the rule gets right"
    elif verdict.get("F3") == "fail":
        verdict["overall"] = "RULE-EQUIVALENT: a blind head with the same capacity does as well"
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
