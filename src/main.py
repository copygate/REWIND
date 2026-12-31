"""Train one arm and score it. The entry point, in the shape of the published repository's.

    python3 src/main.py --config_path config/PEMS08.json --device cuda:0 --arm rewind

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

from utils import util
from utils.artifacts import RunArtifacts, allocate_run_dir
from utils.engine import ARMS, build_model, Trainer


def load_split(folder, name):
    split_file = np.load(os.path.join(folder, f"{name}.npz"))
    return {"x": split_file["x"], "y": split_file["y"], "index": split_file["index"]}


@torch.no_grad()
def score(model, split, raw, scaler, config, device="cpu", batch_size=16, keep=False):
    """MAE and RMSE over nonzero targets, in raw flow units, and the predictions when asked for."""
    model.eval()
    adjacency = torch.as_tensor(config["_adjacency"], dtype=torch.float32)
    predictions, target_values, gate_weights, origins = [], [], [], []
    for start in range(0, len(split["index"]), batch_size):
        idx = np.arange(start, min(start + batch_size, len(split["index"])))
        batch_inputs, batch_targets, slots, extra_inputs = util.batch_for(model, split, idx, raw, scaler, config)
        prediction = model(batch_inputs, slot=slots, adjacency=adjacency, **extra_inputs)
        if not torch.isfinite(prediction).all():
            raise FloatingPointError("non-finite prediction")
        predictions.append(prediction.cpu().numpy()); target_values.append(batch_targets.numpy())
        gate_weight = getattr(model, "last_diagnostics", {}).get("weight")
        gate_weights.append(None if gate_weight is None else gate_weight.cpu().numpy())
        origins.append(np.asarray(split["index"])[idx])
    prediction = np.concatenate(predictions); reference_targets = np.concatenate(target_values)
    scored_mask = reference_targets != 0
    result = {"mae": float(np.abs(prediction - reference_targets)[scored_mask].mean()), "rmse": float(np.sqrt(((prediction - reference_targets) ** 2)[scored_mask].mean()))}
    if keep:
        result["pred"], result["real"], result["origins"] = prediction, reference_targets, np.concatenate(origins)
        result["weight"] = None if gate_weights[0] is None else np.concatenate(gate_weights)
    return result


@torch.no_grad()
def gate_line(model, split, raw, scaler, config):
    """The arm's own diagnostics on one validation batch: the line the epoch-six check reads."""
    if not hasattr(model, "diagnostics"):
        return None
    was_training = model.training
    model.eval()
    try:
        idx = np.arange(min(16, len(split["index"])))
        x, targets, slots, extra_inputs = util.batch_for(model, split, idx, raw, scaler, config)
        model(x, slot=slots, adjacency=torch.as_tensor(config["_adjacency"], dtype=torch.float32), **extra_inputs)
        return model.diagnostics() or None
    finally:
        model.train(was_training)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", type=str, default="config/PEMS08.json")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--arm", type=str, default="rewind", choices=ARMS)
    parser.add_argument("--epochs", type=int, default=None, help="override the config's max_epoch")
    parser.add_argument("--resume", default=None, help="a run directory holding checkpoints/last.pt; --epochs is the TOTAL")
    parser.add_argument("--smoke", action="store_true", help="a handful of windows, one epoch: wiring only")
    args = parser.parse_args(argv)

    config = json.load(open(args.config_path))
    config["arm"] = args.arm
    if args.epochs is not None:
        config["max_epoch"] = args.epochs
    if args.smoke:
        config["max_epoch"] = 1
        config["batch_size"] = 4
        config["rewind_warmup"] = config["rewind_ramp"] = 0
    torch.manual_seed(config["seed"]); np.random.seed(config["seed"])

    folder = config["data"]
    raw = np.load(os.path.join(folder, f"{config['dataset_class']}.npz"))["data"][:, :, 0].astype(np.float64)
    splits = {name: load_split(folder, name) for name in ("train", "val", "test")}
    if args.smoke:
        splits = {k: {f: v[f][-16:] for f in ("x", "y", "index")} for k, v in splits.items()}
    scaler = util.StandardScaler(*[json.load(open(os.path.join(folder, "scaler.json")))[k] for k in ("mean", "std")])
    config["_adjacency"] = np.load(os.path.join(folder, "adjacency.npy")) if os.path.exists(
        os.path.join(folder, "adjacency.npy")) else np.asarray(
        __import__("pickle").load(open(config["adjacency matrix"], "rb"))[2], dtype=np.float32)
    config["num_nodes"] = int(raw.shape[1])

    if args.resume:
        run_dir = args.resume
    else:
        run_id = f"{args.arm}-s{config['seed']}-{time.strftime('%Y%m%d-%H%M%S')}"
        run_dir = str(allocate_run_dir(config.get("save", "save"), run_id))
    run_artifacts = RunArtifacts(run_dir, config={k: v for k, v in config.items() if not k.startswith("_")}, seed=config["seed"],
                       splits={k: {"count": int(len(v["index"])), "first": int(v["index"][0]),
                                   "last": int(v["index"][-1])} for k, v in splits.items()},
                       scalars={"mean": scaler.mean, "std": scaler.std},
                       checkpoint_rule="select on validation MAE, restore the best, also score the final epoch")
    print(f"run {run_artifacts.directory.name} -> {run_artifacts.directory}", flush=True)

    engine = Trainer(config, config["_adjacency"], args.device, arm=args.arm)
    model = engine.model
    print(f"arm {args.arm}: {sum(p.numel() for p in model.parameters()):,} parameters", flush=True)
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
    last_checkpoint_path = os.path.join(run_dir, "checkpoints", "last.pt")
    if args.resume and os.path.exists(last_checkpoint_path):
        checkpoint = torch.load(last_checkpoint_path, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"]); engine.optimizer.load_state_dict(checkpoint["opt"])
        engine.scheduler.load_state_dict(checkpoint["sched"]); start = int(checkpoint["epoch"]) + 1
        best, best_epoch, best_state, history = checkpoint["best"], checkpoint["best_epoch"], checkpoint["best_state"], checkpoint["history"]
        np.random.set_state(checkpoint["np_rng"]); torch.set_rng_state(checkpoint["torch_rng"])
        print(f"resumed at epoch {start} of {config['max_epoch']} (best val {best:.4f})", flush=True)

    for epoch in range(start, config["max_epoch"]):
        if hasattr(model, "set_epoch"):
            model.set_epoch(epoch)
        visit_order = np.random.permutation(train_idx_all)
        started = time.time()
        batch_losses = []
        for start in range(0, len(visit_order), config["batch_size"]):
            batch_indices = visit_order[start:start + config["batch_size"]]
            inputs, targets, slots, extra_inputs = util.batch_for(model, splits["train"], batch_indices, raw, scaler, config)
            batch_losses.append(engine.train(inputs, targets, slots, **extra_inputs)[0])
        engine.scheduler.step()
        validation = score(model, splits["val"], raw, scaler, config, args.device, batch_size=config["batch_size"])
        epoch_seconds = time.time() - started
        history.append((epoch, float(np.mean(batch_losses)), validation["mae"], epoch_seconds))
        gate_diagnostics = gate_line(model, splits["val"], raw, scaler, config)
        if gate_diagnostics:
            print(f"  gate: scale {gate_diagnostics.get('gate_scale', float('nan')):.2f} | mean |w| "
                  f"{gate_diagnostics.get('weight_abs_mean', float('nan')):.4f} | fires on {gate_diagnostics.get('fire_rate', 0.0) * 100:.1f}% "
                  f"of cells", flush=True)
        print(f"epoch {epoch}: loss {np.mean(batch_losses):.4f} | val MAE {validation['mae']:.4f} | "
              f"val RMSE {validation['rmse']:.4f} | {epoch_seconds:.1f}s", flush=True)
        run_artifacts.epoch(epoch, float(np.mean(batch_losses)), validation["mae"], seconds=epoch_seconds)
        if validation["mae"] < best - 1e-6:
            best, best_epoch = validation["mae"], epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        os.makedirs(os.path.join(run_dir, "checkpoints"), exist_ok=True)
        torch.save({"model": model.state_dict(), "opt": engine.optimizer.state_dict(),
                    "sched": engine.scheduler.state_dict(), "epoch": epoch, "best": best, "best_epoch": best_epoch,
                    "best_state": best_state, "history": history, "np_rng": np.random.get_state(),
                    "torch_rng": torch.get_rng_state(), "config": {k: v for k, v in config.items()
                                                                   if not k.startswith("_")}}, last_checkpoint_path)

    final_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    at_best = score(model, splits["test"], raw, scaler, config, args.device, batch_size=config["batch_size"], keep=True)
    run_artifacts.predictions("best", {"test_p": at_best["pred"], "test_y": at_best["real"], "origins": at_best["origins"],
                             **({"weight": at_best["weight"]} if at_best["weight"] is not None else {})})
    run_artifacts.checkpoint(best_state, "best")
    model.load_state_dict(final_state)
    at_final = score(model, splits["test"], raw, scaler, config, args.device, batch_size=config["batch_size"], keep=True)
    run_artifacts.predictions("final", {"test_p": at_final["pred"], "test_y": at_final["real"], "origins": at_final["origins"]})
    run_artifacts.checkpoint(final_state, "final")
    run_artifacts.metrics({"test_at_best": {"mae": at_best["mae"], "rmse": at_best["rmse"]},
                 "test_at_final": {"mae": at_final["mae"], "rmse": at_final["rmse"]},
                 "best_epoch": best_epoch, "best_val_mae": best})
    run_artifacts.close("awaiting-backup", epochs_run=len(history), best_epoch=best_epoch)
    print(f"test MAE at best {at_best['mae']:.4f} | at final {at_final['mae']:.4f} | best epoch {best_epoch} | "
          f"wrote {run_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
