"""Train one arm and score it. The entry point, in the shape of the published repository's.

    python3 train.py --config_path config/PEMS08.json --device cuda:0 --arm rewind

Every arm goes through the same loop, the same splits, the same scaler, the same checkpoint rule and the same metrics.
The run directory (under the config's `save`) holds its config, metadata, history, both checkpoints, both prediction
sets, its metrics and its status, so a number can be recomputed from what the run left behind rather than from a log
line. That is the one thing this repository does that the published one does not: `preds_best.npz` is what makes the
falsifier computable at all.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

import util
from artifacts import RunArtifacts, allocate_run_dir
from engine import ARMS, build_model, trainer


def load_split(folder, name):
    z = np.load(os.path.join(folder, f"{name}.npz"))
    return {"x": z["x"], "y": z["y"], "index": z["index"]}


@torch.no_grad()
def score(model, split, raw, scaler, config, device="cpu", batch_size=16, keep=False):
    """MAE and RMSE over nonzero targets, in raw flow units, and the predictions when asked for."""
    model.eval()
    adj = torch.as_tensor(config["_adjacency"], dtype=torch.float32)
    preds, reals, weights, origins = [], [], [], []
    for i in range(0, len(split["index"]), batch_size):
        idx = np.arange(i, min(i + batch_size, len(split["index"])))
        x, y, slot, kw = util.batch_for(model, split, idx, raw, scaler, config)
        p = model(x, slot=slot, adjacency=adj, **kw)
        if not torch.isfinite(p).all():
            raise FloatingPointError("non-finite prediction")
        preds.append(p.cpu().numpy()); reals.append(y.numpy())
        w = getattr(model, "last", {}).get("weight")
        weights.append(None if w is None else w.cpu().numpy())
        origins.append(np.asarray(split["index"])[idx])
    p = np.concatenate(preds); r = np.concatenate(reals)
    m = r != 0
    out = {"mae": float(np.abs(p - r)[m].mean()), "rmse": float(np.sqrt(((p - r) ** 2)[m].mean()))}
    if keep:
        out["pred"], out["real"], out["origins"] = p, r, np.concatenate(origins)
        out["weight"] = None if weights[0] is None else np.concatenate(weights)
    return out


@torch.no_grad()
def gate_line(model, split, raw, scaler, config):
    """The arm's own diagnostics on one validation batch: the line the epoch-six check reads."""
    if not hasattr(model, "diagnostics"):
        return None
    was = model.training
    model.eval()
    try:
        idx = np.arange(min(16, len(split["index"])))
        x, y, slot, kw = util.batch_for(model, split, idx, raw, scaler, config)
        model(x, slot=slot, adjacency=torch.as_tensor(config["_adjacency"], dtype=torch.float32), **kw)
        return model.diagnostics() or None
    finally:
        model.train(was)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config_path", type=str, default="config/PEMS08.json")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--arm", type=str, default="rewind", choices=ARMS)
    ap.add_argument("--epochs", type=int, default=None, help="override the config's max_epoch")
    ap.add_argument("--resume", default=None, help="a run directory holding checkpoints/last.pt; --epochs is the TOTAL")
    ap.add_argument("--smoke", action="store_true", help="a handful of windows, one epoch: wiring only")
    a = ap.parse_args(argv)

    config = json.load(open(a.config_path))
    config["arm"] = a.arm
    if a.epochs is not None:
        config["max_epoch"] = a.epochs
    if a.smoke:
        config["max_epoch"] = 1
        config["batch_size"] = 4
        config["rewind_warmup"] = config["rewind_ramp"] = 0
    torch.manual_seed(config["seed"]); np.random.seed(config["seed"])

    folder = config["data"]
    raw = np.load(os.path.join(folder, f"{config['dataset_class']}.npz"))["data"][:, :, 0].astype(np.float64)
    splits = {name: load_split(folder, name) for name in ("train", "val", "test")}
    if a.smoke:
        splits = {k: {f: v[f][-16:] for f in ("x", "y", "index")} for k, v in splits.items()}
    scaler = util.StandardScaler(*[json.load(open(os.path.join(folder, "scaler.json")))[k] for k in ("mean", "std")])
    config["_adjacency"] = np.load(os.path.join(folder, "adjacency.npy")) if os.path.exists(
        os.path.join(folder, "adjacency.npy")) else np.asarray(
        __import__("pickle").load(open(config["adjacency matrix"], "rb"))[2], dtype=np.float32)
    config["num_nodes"] = int(raw.shape[1])

    if a.resume:
        run_dir = a.resume
    else:
        run_id = f"{a.arm}-s{config['seed']}-{time.strftime('%Y%m%d-%H%M%S')}"
        run_dir = str(allocate_run_dir(config.get("save", "save"), run_id))
    run = RunArtifacts(run_dir, cfg={k: v for k, v in config.items() if not k.startswith("_")}, seed=config["seed"],
                       splits={k: {"count": int(len(v["index"])), "first": int(v["index"][0]),
                                   "last": int(v["index"][-1])} for k, v in splits.items()},
                       scalars={"mean": scaler.mean, "std": scaler.std},
                       checkpoint_rule="select on validation MAE, restore the best, also score the final epoch")
    print(f"run {run.dir.name} -> {run.dir}", flush=True)

    eng = trainer(config, config["_adjacency"], a.device, arm=a.arm)
    model = eng.model
    print(f"arm {a.arm}: {sum(p.numel() for p in model.parameters()):,} parameters", flush=True)
    if hasattr(model, "prepare"):
        model.prepare(raw, {k: {"step": v["index"] - config["input_length"]} for k, v in splits.items()},
                      scaler.mean, scaler.std, config["input_length"], config["N_t"])

    train_steps = splits["train"]["index"] - config["input_length"]
    keep = np.ones(len(train_steps), bool)
    if getattr(model, "wants_week", False) or getattr(model, "wants_lagged", False):
        keep = train_steps >= int(config.get("lag", config["N_t"]))
        if not keep.all():
            print(f"the week window needs {config.get('lag')} steps of history: "
                  f"{int((~keep).sum())} early training windows are dropped", flush=True)
    train_idx_all = np.arange(len(train_steps))[keep]

    start, best, best_epoch, history, best_state = 0, float("inf"), -1, [], None
    last = os.path.join(run_dir, "checkpoints", "last.pt")
    if a.resume and os.path.exists(last):
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); eng.optimizer.load_state_dict(ck["opt"])
        eng.scheduler.load_state_dict(ck["sched"]); start = int(ck["epoch"]) + 1
        best, best_epoch, best_state, history = ck["best"], ck["best_epoch"], ck["best_state"], ck["history"]
        np.random.set_state(ck["np_rng"]); torch.set_rng_state(ck["torch_rng"])
        print(f"resumed at epoch {start} of {config['max_epoch']} (best val {best:.4f})", flush=True)

    for epoch in range(start, config["max_epoch"]):
        if hasattr(model, "set_epoch"):
            model.set_epoch(epoch)
        order = np.random.permutation(train_idx_all)
        started = time.time()
        batch_losses = []
        for i in range(0, len(order), config["batch_size"]):
            idx = order[i:i + config["batch_size"]]
            x, y, slot, kw = util.batch_for(model, splits["train"], idx, raw, scaler, config)
            batch_losses.append(eng.train(x, y, slot, **kw)[0])
        eng.scheduler.step()
        val = score(model, splits["val"], raw, scaler, config, a.device, batch_size=config["batch_size"])
        epoch_seconds = time.time() - started
        history.append((epoch, float(np.mean(batch_losses)), val["mae"], epoch_seconds))
        gate = gate_line(model, splits["val"], raw, scaler, config)
        if gate:
            print(f"  gate: scale {gate.get('gate_scale', float('nan')):.2f} | mean |w| "
                  f"{gate.get('weight_abs_mean', float('nan')):.4f} | fires on {gate.get('fire_rate', 0.0) * 100:.1f}% "
                  f"of cells", flush=True)
        print(f"epoch {epoch}: loss {np.mean(batch_losses):.4f} | val MAE {val['mae']:.4f} | "
              f"val RMSE {val['rmse']:.4f} | {epoch_seconds:.1f}s", flush=True)
        run.epoch(epoch, float(np.mean(batch_losses)), val["mae"], seconds=epoch_seconds)
        if val["mae"] < best - 1e-6:
            best, best_epoch = val["mae"], epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        os.makedirs(os.path.join(run_dir, "checkpoints"), exist_ok=True)
        torch.save({"model": model.state_dict(), "opt": eng.optimizer.state_dict(),
                    "sched": eng.scheduler.state_dict(), "epoch": epoch, "best": best, "best_epoch": best_epoch,
                    "best_state": best_state, "history": history, "np_rng": np.random.get_state(),
                    "torch_rng": torch.get_rng_state(), "config": {k: v for k, v in config.items()
                                                                   if not k.startswith("_")}}, last)

    final_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    at_best = score(model, splits["test"], raw, scaler, config, a.device, batch_size=config["batch_size"], keep=True)
    run.predictions("best", {"test_p": at_best["pred"], "test_y": at_best["real"], "origins": at_best["origins"],
                             **({"weight": at_best["weight"]} if at_best["weight"] is not None else {})})
    run.checkpoint(best_state, "best")
    model.load_state_dict(final_state)
    at_final = score(model, splits["test"], raw, scaler, config, a.device, batch_size=config["batch_size"], keep=True)
    run.predictions("final", {"test_p": at_final["pred"], "test_y": at_final["real"], "origins": at_final["origins"]})
    run.checkpoint(final_state, "final")
    run.metrics({"test_at_best": {"mae": at_best["mae"], "rmse": at_best["rmse"]},
                 "test_at_final": {"mae": at_final["mae"], "rmse": at_final["rmse"]},
                 "best_epoch": best_epoch, "best_val_mae": best})
    run.close("awaiting-backup", epochs_run=len(history), best_epoch=best_epoch)
    print(f"test MAE at best {at_best['mae']:.4f} | at final {at_final['mae']:.4f} | best epoch {best_epoch} | "
          f"wrote {run_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
