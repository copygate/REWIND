"""Train one arm under the fixed protocol and write a complete run directory.

    python3 -m regformer.train --prepared runs/prepared-pems08 --arm gate --run-dir runs --epochs 60

Every arm goes through the same loop, the same loader and the same evaluation. The run directory holds the config, the
metadata, the history, both checkpoints, both prediction sets, the metrics and a status file (see
regformer/artifacts.py).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

from regformer.vendor.dstfgcn import DSTFGCN, BackboneConfig
from regformer.model import ReGFormer
from regformer.artifacts import allocate_run_dir
from regformer.training import run_arm

ARMS = ("base", "regformer", "regformer_blind", "regformer_sim")


def build(arm, cfg):
    """The backbone, and the gate over it. One place, so the arm a run trained is the arm a report rebuilds."""
    base = DSTFGCN(BackboneConfig(n_nodes=cfg["n_nodes"], seq_x=cfg["seq_x"], horizon=cfg["horizon"],
                                  channels=cfg["channels"], layers=cfg["layers"], n_slots=cfg["slots"],
                                  in_channels=1, diffusion_orders=cfg["diffusion_orders"]))
    if arm == "base":
        return base
    if arm in ("regformer", "regformer_blind", "regformer_sim"):
        #   gate        the mechanism: the evidence, and the model's own disagreement with the lagged value
        #   gate_blind  the capacity-matched control: the same head, the evidence replaced by zeros
        #   gate_sim    the ablation: the evidence without the disagreement term, so it cannot judge its own forecast
        return ReGFormer(base, n_slots=cfg["slots"], lag=cfg["lag"],
                               hidden=cfg.get("regformer_hidden", 16),
                               mode={"regformer": "arm", "regformer_blind": "blind", "regformer_sim": "arm"}[arm],
                               use_disagreement=(arm != "regformer_sim"),
                               warmup=cfg.get("regformer_warmup", 0), ramp=cfg.get("regformer_ramp", 0),
                               regformer_l2=cfg.get("regformer_l2", 0.05),
                               decision_weight=cfg.get("regformer_decision_weight", 1.0))
    raise SystemExit(f"unknown arm {arm}; choose from {', '.join(ARMS)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared", required=True)
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--run-dir", required=True,
                    help="a base directory; the run gets its own <run-id> inside it, and an existing run id is never "
                         "reused (the new run takes <run-id>-r2, -r3, ...)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--diffusion-orders", type=int, default=1)
    ap.add_argument("--smoke", action="store_true", help="a few windows per split, one epoch: wiring only")
    ap.add_argument("--lag", type=int, default=2016, help="the repeat gate's lag in steps: one week of five-minute "
                                                         "samples on PeMS; must match the data's sampling")
    ap.add_argument("--regformer-hidden", type=int, default=16)
    ap.add_argument("--regformer-l2", type=float, default=0.05, help="ridge on the gate's weight, so opening costs")
    ap.add_argument("--regformer-warmup", type=int, default=0, help="epochs the gate is held exactly shut")
    ap.add_argument("--regformer-ramp", type=int, default=0, help="epochs over which it then opens")
    ap.add_argument("--regformer-decision-weight", type=float, default=1.0,
                    help="weight of the gate's own decision objective, on top of the loss on the blended output")
    ap.add_argument("--resume", default=None,
                    help="a run directory holding checkpoints/last.pt to resume from; --epochs is the TOTAL count")
    a = ap.parse_args()

    if a.smoke:
        a.epochs, a.batch = 1, 4
        a.regformer_warmup, a.regformer_ramp = 0, 0          # a one-epoch wiring run has no room for a schedule
    z = np.load(f"{a.prepared}/prepared.npz")
    raw = z["raw"]
    adj = torch.tensor(np.asarray(z["adjacency"]), dtype=torch.float32)   # the layer reads a tensor
    sp = {k: {"step": z[k]} for k in ("train", "val", "test")}
    if a.smoke:
        # the LAST windows, not the first: an arm that reads a week-earlier window cannot use the first period of the
        # series, and a smoke test on those windows would have nothing to train on
        sp = {"train": {"step": sp["train"]["step"][-16:]}, "val": {"step": sp["val"]["step"][-8:]},
              "test": {"step": sp["test"]["step"][-8:]}}
    mean, std = float(z["mean"]), float(z["std"])
    cfg = dict(seq_x=int(z["seq_x"]), horizon=int(z["horizon"]),
               slots=int(z["slots"]) if "slots" in z.files else 2016, n_nodes=raw.shape[1],
               channels=a.channels, layers=a.layers, diffusion_orders=a.diffusion_orders,
               batch=a.batch, lr=a.lr, weight_decay=1e-4, milestones=[int(0.5 * a.epochs), int(0.75 * a.epochs)],
               gamma=0.5, epochs=a.epochs, grad_clip=5.0, seed=a.seed,
               lag=a.lag, regformer_hidden=a.regformer_hidden, regformer_l2=a.regformer_l2,
               regformer_warmup=a.regformer_warmup, regformer_ramp=a.regformer_ramp,
               regformer_decision_weight=a.regformer_decision_weight)

    if a.resume:
        # resuming continues the SAME run: same directory, same id, same artifacts. Allocating a fresh id here would
        # split one run across two directories and lose the link between them.
        a.run_dir = str(Path(a.resume))
        print(f"resuming run {Path(a.resume).name} in {a.run_dir}", flush=True)
    else:
        run_id = f"{a.arm}-s{a.seed}-{time.strftime('%Y%m%d-%H%M%S')}"
        a.run_dir = str(allocate_run_dir(a.run_dir, run_id))
        print(f"run id {run_id} -> {a.run_dir}", flush=True)
    cfg["arm"] = a.arm                     # recorded, so a finished run can be rebuilt without guessing its arm
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    model = build(a.arm, cfg)
    cfg["parameter_counts"] = {"total": int(sum(p.numel() for p in model.parameters()))}
    print(f"arm {a.arm}: {cfg['parameter_counts']['total']:,} parameters", flush=True)
    try:
        out = run_arm(model, raw, sp, mean, std, adj, cfg, out_dir=a.run_dir, resume_from=a.resume)
    except Exception as exc:                       # a failed run still leaves its directory and its status
        import pathlib
        pathlib.Path(a.run_dir).mkdir(parents=True, exist_ok=True)
        (pathlib.Path(a.run_dir) / "status").write_text("failed\n")
        (pathlib.Path(a.run_dir) / "error.txt").write_text(repr(exc))
        raise
    print(f"test MAE at best {out['test_at_best']:.4f} | at final {out['test_at_final']:.4f} | "
          f"best epoch {out['best_epoch']} | wrote {a.run_dir}", flush=True)


if __name__ == "__main__":
    main()
