"""The training and evaluation loop the arms run, with nothing else in it.

This is the loop the PeMS04 arms use, reduced to the parts a reviewer needs to check: how a batch is built, how the
inputs are normalised, what the loss masks, how the checkpoint is chosen, and how the metrics are computed.

    from regformer.training import chronological_splits, make_batch, masked_huber, run_arm
    sp = chronological_splits(T, seq_x=12, horizon=12)
    model = ...                       # any module with forward(x, slot, adjacency) -> (B, H, N)
    history = run_arm(model, raw, sp, mean_flow, std_flow, adj, cfg)

Shapes and units are in the package README. Nothing here touches the disk or the network.
"""
from __future__ import annotations

import numpy as np
import torch

from regformer.data import (chronological_splits, make_batch_week,  # noqa: F401  (re-exported)
                           make_batch_week_lagged)
from regformer.artifacts import RunArtifacts


def make_batch(raw, mean_flow, std_flow, origins, seq_x=12, horizon=12, slots=2016, device="cpu"):
    """origins: (B,) the first TARGET step of each window.

    x:     (B, seq_x, N) float32, standardised with the train scalars; the backbone unsqueezes the channel
    y:     (B, horizon, N) float32, RAW flow, not normalised
    slot:  (B,) int64, the weekly slot of the window, (origin - seq_x) % slots
    """
    o = np.asarray(origins)
    if o.min() < seq_x or o.max() + horizon > len(raw):
        raise IndexError(f"window out of range: origins {o.min()}..{o.max()}, seq_x {seq_x}, horizon {horizon}, "
                         f"T {len(raw)}; negative indices would wrap silently instead of raising")
    # The input index is built from seq_x and the target index from horizon. Deriving one from the other only works
    # while the two are equal, which they were in every run so far: with horizon != seq_x the old arithmetic built an
    # input window of the wrong length and the model silently trained on it.
    idx_x = o[:, None] + np.arange(seq_x)[None, :] - seq_x      # (B, seq_x) the past steps, oldest first
    idx_y = o[:, None] + np.arange(horizon)[None, :]            # (B, horizon) the target steps
    x = torch.tensor((raw[idx_x] - mean_flow) / std_flow, dtype=torch.float32, device=device)
    y = torch.tensor(raw[idx_y], dtype=torch.float32, device=device)
    slot = torch.tensor((o - seq_x) % slots, dtype=torch.long, device=device)
    assert x.shape[1] == seq_x and y.shape[1] == horizon, (x.shape, y.shape, seq_x, horizon)
    return x, y, slot


def masked_huber(pred, target, rho=1.0):
    """Huber on nonzero targets, with the mask renormalised so its mean is 1 (so the loss scale does not depend on
    how many zeros a batch happens to contain)."""
    mask = (target != 0).float()
    if float(mask.sum()) == 0.0:
        # a batch with no scored cell carries no error signal; returning a nan here would poison every weight on the
        # backward pass, which is exactly what an all-zero window would do
        return pred.sum() * 0.0
    mask = mask / mask.mean()
    e = (pred - target).abs()
    return (torch.where(e > rho, e - 0.5 * rho, (0.5 / rho) * e ** 2) * mask).mean()



def model_batch(model, raw, mean_flow, std_flow, origins, seq_x=12, horizon=12, slots=2016, lag=None, device="cpu"):
    """Build a batch, and the extra inputs this arm declares it wants, in one place.

    An arm declares `wants_week` (the window one lag earlier), `wants_lagged` (the values one lag before each target
    step) and `wants_origins` (the origin step of each window). Every arm that declares none of them gets exactly the
    batch the baseline is trained on, so a new arm cannot silently receive a different batch from the reference.
    """
    wants_week = bool(getattr(model, "wants_week", False))
    wants_lagged = bool(getattr(model, "wants_lagged", False))
    wants_origins = bool(getattr(model, "wants_origins", False))
    o = np.asarray(origins)
    if not (wants_week or wants_lagged):
        x, y, s = make_batch(raw, mean_flow, std_flow, o, seq_x, horizon, slots, device)
        kw = {}
        if wants_origins:
            kw["origins"] = torch.as_tensor(o, dtype=torch.long, device=device)
        return x, y, s, kw
    lag = int(slots if lag is None else lag)
    x, x_week, lagged, y, s = make_batch_week_lagged(raw, mean_flow, std_flow, o, seq_x, horizon, slots, lag, device)
    kw = {}
    if wants_week:
        kw["x_week"] = x_week
    if wants_lagged:
        kw["lagged"] = lagged
    if wants_origins:
        kw["origins"] = torch.as_tensor(o, dtype=torch.long, device=device)
    return x, y, s, kw



@torch.no_grad()
def gate_stats(model, raw, sp, mean_flow, std_flow, adj, seq_x=12, horizon=12, slots=2016, device="cpu"):
    """One validation batch through an arm that has a gate, and the arm's own diagnostics for it.

    Logged every epoch because the question "has the gate opened before its schedule says it should" is the one that
    decides whether a long run is worth continuing, and it has to be answerable from the log while the run is going,
    not from a report afterwards. Returns None for an arm with no gate.
    """
    if not hasattr(model, "diagnostics"):
        return None
    steps = np.asarray(sp["val"]["step"]) + seq_x
    if len(steps) == 0:
        return None
    was_training = model.training
    model.eval()
    try:
        x, y, s, kw = model_batch(model, raw, mean_flow, std_flow, steps[:16], seq_x, horizon, slots,
                                  lag=slots, device=device)
        model(x, slot=s, adjacency=adj, **kw)
        return model.diagnostics() or None
    finally:
        if was_training:
            model.train()


@torch.no_grad()
def evaluate(model, raw, sp, mean_flow, std_flow, adj, split="val", batch=16, device="cpu",
             seq_x=12, horizon=12, slots=2016, return_predictions=False):
    """MAE and RMSE over nonzero targets, on the given split, in RAW flow units."""
    model.eval()
    steps = np.asarray(sp[split]["step"]) + seq_x
    needs_history = bool(getattr(model, "wants_week", False) or getattr(model, "wants_lagged", False))
    if needs_history and steps.min() < slots:
        raise ValueError(f"the {split} split has windows before {slots} steps, whose week-earlier window does not "
                         f"exist; this arm cannot be scored on them")
    preds, reals = [], []
    for i in range(0, len(steps), batch):
        x, y, s, kw = model_batch(model, raw, mean_flow, std_flow, steps[i:i + batch], seq_x, horizon, slots,
                                  lag=slots, device=device)
        p = model(x, slot=s, adjacency=adj, **kw)
        if not torch.isfinite(p).all():
            raise FloatingPointError(f"non-finite prediction on {split} at window {i}")
        preds.append(p.cpu())
        reals.append(y.cpu())
    p, r = torch.cat(preds), torch.cat(reals)
    m = r != 0
    mae = float((p - r).abs()[m].mean())
    rmse = float(((p - r) ** 2)[m].mean().sqrt())
    if return_predictions:
        return mae, rmse, {"pred": p.numpy(), "real": r.numpy(), "origins": steps}
    return mae, rmse


def run_arm(model, raw, sp, mean_flow, std_flow, adj, cfg, device="cpu", log=print, out_dir=None,
            run_artifacts=None, resume_from=None):
    """The fixed-epoch protocol: train for cfg['epochs'], select on validation MAE, restore the best, also score the
    final epoch. Returns the history and both sets of test metrics, and writes predictions and checkpoints when
    out_dir is given, so a number can be recomputed from what the run left behind instead of from its log line."""
    seq_x, horizon = int(cfg.get("seq_x", 12)), int(cfg.get("horizon", 12))
    slots = int(cfg.get("slots", 2016))
    # Everything the run needs to be reproducible is written before the first gradient step, and the status file is
    # written on the way out, so an interrupted run cannot be mistaken for a finished one.
    run = run_artifacts
    if run is None and out_dir is not None:
        run = RunArtifacts(out_dir, cfg=cfg, seed=cfg.get("seed"),
                           splits={k: {"first": int(np.min(v["step"])), "last": int(np.max(v["step"])),
                                       "count": int(len(v["step"]))} for k, v in sp.items()},
                           scalars={"mean": float(mean_flow), "std": float(std_flow)},
                           parameter_counts={"total": int(sum(p.numel() for p in model.parameters()))},
                           checkpoint_rule="select on validation MAE, restore the best, also score the final epoch")
    # The reference is fitted on the train split and frozen here, by the loop, before the first gradient step: a
    # reference fitted during training would be a second thing learning, and its statistics would drift with the
    # weights. A model that owns a reference and has not fitted it must not start.
    if hasattr(model, "prepare"):
        model.prepare(raw, sp, mean_flow, std_flow, seq_x, slots)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=cfg["milestones"], gamma=cfg["gamma"])
    # A run checkpoints every epoch and can be resumed from any of those checkpoints, because a long session on a
    # machine we do not own can be lost and because Colab disconnects. What is saved is everything the next epoch
    # depends on, the RNG streams included, so a resumed run continues the same trajectory instead of a similar one.
    from pathlib import Path as _Path
    ckpt_dir = None if out_dir is None else _Path(out_dir) / "checkpoints"
    start_epoch = 0
    train_steps = np.asarray(sp["train"]["step"]) + seq_x
    wants_week = bool(getattr(model, "wants_week", False))
    if wants_week or bool(getattr(model, "wants_lagged", False)):
        # The week-earlier window needs one full period of history behind the origin. Windows before that cannot supply
        # it, so they are dropped from TRAINING only, and the number dropped is logged: at the PeMS04 configuration it
        # is the first week of the training split, and the validation and test splits are far past it.
        has_history = train_steps >= slots
        if not has_history.all():
            log(f"the week window needs {slots} steps of history: {int((~has_history).sum())} early training windows "
                f"are dropped from this arm")
            train_steps = train_steps[has_history]
    if len(train_steps) == 0:
        raise ValueError("no training windows left after the arm's history requirement; check the split and the lag")
    best, best_epoch, history, best_state = float("inf"), -1, [], None
    if resume_from is not None:
        path = _Path(resume_from) / "checkpoints" / "last.pt"
        if not path.exists():
            raise FileNotFoundError(f"no checkpoint to resume from at {path}")
        ck = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start_epoch = int(ck["epoch"]) + 1
        best, best_epoch, best_state = ck["best"], ck["best_epoch"], ck["best_state"]
        history = ck["history"]
        np.random.set_state(ck["np_rng"])
        torch.set_rng_state(ck["torch_rng"])
        log(f"resumed from {path} at epoch {start_epoch} of {cfg['epochs']} (best val so far {best:.4f})")
    for epoch in range(start_epoch, cfg["epochs"]):
        model.train()
        if hasattr(model, "set_epoch"):
            # an arm whose mechanism is scheduled (the repeat gate's warmup) reads the epoch from here, so the
            # schedule lives with the arm and not in this loop
            model.set_epoch(epoch)
        order = np.random.permutation(len(train_steps))
        for i in range(0, len(order), cfg["batch"]):
            batch_origins = train_steps[order[i:i + cfg["batch"]]]
            x, y, s, kw = model_batch(model, raw, mean_flow, std_flow, batch_origins, seq_x, horizon, slots,
                                      lag=slots, device=device)
            opt.zero_grad()
            pred = model(x, slot=s, adjacency=adj, **kw)
            # an arm may bring its own objective (the provenance arm trains a quantile head); every arm that
            # does not keeps exactly the Huber loss the gate arms were run with
            loss = model.loss(pred, y) if hasattr(model, "loss") else masked_huber(pred, y)
            if not (torch.isfinite(pred).all() and torch.isfinite(loss)):
                raise FloatingPointError(f"non-finite prediction or loss at epoch {epoch}, batch {i}")
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            if not torch.isfinite(gn):
                raise FloatingPointError(f"non-finite gradient norm at epoch {epoch}, batch {i}")
            opt.step()
        sched.step()
        val_mae, _ = evaluate(model, raw, sp, mean_flow, std_flow, adj, "val", cfg["batch"], device,
                              seq_x, horizon, slots)
        history.append((epoch, float(loss.detach()), val_mae))
        gate = gate_stats(model, raw, sp, mean_flow, std_flow, adj, seq_x, horizon, slots, device)
        if gate:
            log(f"  gate: scale {gate.get('gate_scale', float('nan')):.2f} | mean |w| "
                f"{gate.get('weight_abs_mean', float('nan')):.4f} | fires on {gate.get('fire_rate', 0.0) * 100:.1f}% "
                f"of cells")
        if run is not None:
            run.epoch(epoch, float(loss.detach()), val_mae)
        if val_mae < best - 1e-6:
            best, best_epoch = val_mae, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        log(f"epoch {epoch}: loss {float(loss.detach()):.4f} | val MAE {val_mae:.4f}")
        if ckpt_dir is not None:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "epoch": epoch, "best": best, "best_epoch": best_epoch, "best_state": best_state,
                        "history": history, "np_rng": np.random.get_state(), "torch_rng": torch.get_rng_state(),
                        "cfg": cfg}, ckpt_dir / "last.pt")
    final_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    test_best, test_best_rmse, pr = evaluate(model, raw, sp, mean_flow, std_flow, adj, "test", cfg["batch"], device,
                                seq_x, horizon, slots, return_predictions=True)
    if run is not None:
        run.predictions("best", pr)
        run.checkpoint(best_state, "best")
    model.load_state_dict(final_state)
    test_final, test_final_rmse, pr_final = evaluate(model, raw, sp, mean_flow, std_flow, adj, "test", cfg["batch"], device,
                                       seq_x, horizon, slots, return_predictions=True)
    if run is not None:
        run.predictions("final", pr_final)
        run.checkpoint(final_state, "final")
        run.metrics({"test_at_best": {"mae": float(test_best), "rmse": float(test_best_rmse)},
                     "test_at_final": {"mae": float(test_final), "rmse": float(test_final_rmse)},
                     "best_epoch": best_epoch, "best_val_mae": best})
        # not "completed": a run is complete only once its predictions are confirmed on Drive
        run.close("awaiting-backup", epochs_run=len(history), best_epoch=best_epoch)
    return dict(history=history, best_epoch=best_epoch, best_val_mae=best,
                test_at_best=test_best, test_at_final=test_final)
