"""The permanent version of the smoke test that caught the saturation.

The first build trained the gate only through the blend. On this fixture it saturated at weight 1 on every sensor
within a few epochs: the backbone was worse than the lagged value early, the gate opened, the backbone's gradient was
scaled by (1 - w) and stalled, and tanh at saturation had no gradient left to pull the gate back. The fix was the
gate's own decision objective plus a warmup.

These two tests keep that finding. The first is the guard: with the shipped configuration the gate must separate the
sensors that repeat from the ones that do not, and must not saturate on the ones that do not. The second is the
canary: without the decision term and without the warmup, the same fixture must end up less selective. If that stops
being true, the paragraph above is stale and DESIGN.md's section 5 needs re-measuring.
"""
import numpy as np
import torch
from conftest import LAG, N, S, T, planted, show, topology

from regformer.data import chronological_splits, make_batch_week_lagged
from regformer.model import ReGFormer
from regformer.training import run_arm
from regformer.vendor.dstfgcn import DSTFGCN, BackboneConfig

REPEAT = (0, 1, 2)


def _trunk():
    return DSTFGCN(BackboneConfig(n_nodes=N, seq_x=T, horizon=T, channels=8, layers=1, n_slots=S,
                                  in_channels=1, diffusion_orders=1))


def _cfg(**kw):
    cfg = dict(seq_x=T, horizon=T, slots=S, lag=LAG, batch=32, lr=3e-3, weight_decay=1e-4, milestones=[5, 8],
               gamma=0.5, epochs=10, grad_clip=5.0, seed=0, regformer_hidden=16, regformer_l2=0.05,
               regformer_warmup=4, regformer_ramp=2, regformer_decision_weight=1.0)
    cfg.update(kw)
    return cfg


def _train(raw, sp, mean, std, arm="shipped", **kw):
    torch.manual_seed(0); np.random.seed(0)
    base = _trunk()
    cfg = _cfg(**kw)
    if arm == "base":
        model = base
    else:
        model = ReGFormer(base, n_slots=S, lag=LAG, hidden=16, warmup=cfg["regformer_warmup"],
                                ramp=cfg["regformer_ramp"], regformer_l2=cfg["regformer_l2"],
                                decision_weight=cfg["regformer_decision_weight"])
    res = run_arm(model, raw, sp, mean, std, topology(), cfg, log=lambda *a, **k: None)
    return model, res


def _weights(model, raw, sp, mean, std):
    model.eval()
    steps = np.asarray(sp["test"]["step"]) + T
    x, xw, lagged, y, slot = make_batch_week_lagged(raw, mean, std, steps, T, T, S, LAG)
    with torch.no_grad():
        model(x, slot=slot, adjacency=topology(), x_week=xw, lagged=lagged, origins=torch.as_tensor(steps))
    return model.last["weight"]


def test_the_shipped_configuration_separates_repeats_and_does_not_saturate():
    raw = planted()
    sp = chronological_splits(len(raw), seq_x=T, horizon=T)
    tr = np.unique(np.asarray(sp["train"]["step"]) + T)
    mean, std = float(raw[tr].mean()), float(raw[tr].std())
    arm, res = _train(raw, sp, mean, std)
    _, base = _train(raw, sp, mean, std, arm="base")
    w = _weights(arm, raw, sp, mean, std)
    repeat_w = float(w[:, :, list(REPEAT)].mean())
    other_w = float(w[:, :, [j for j in range(N) if j not in REPEAT]].mean())
    show("shipped configuration", weight_on_repeating=round(repeat_w, 3), weight_on_ordinary=round(other_w, 3),
         arm_test_mae=round(res["test_at_best"], 2), base_test_mae=round(base["test_at_best"], 2))
    assert repeat_w > other_w + 0.1, "the gate did not learn where the repetition is"
    assert other_w < 0.9, "the gate saturated on the sensors that do not repeat"
    assert res["test_at_best"] < base["test_at_best"], "the arm did not beat the backbone it was trained with"


def test_without_the_decision_term_and_warmup_the_gate_is_less_selective():
    raw = planted()
    sp = chronological_splits(len(raw), seq_x=T, horizon=T)
    tr = np.unique(np.asarray(sp["train"]["step"]) + T)
    mean, std = float(raw[tr].mean()), float(raw[tr].std())
    shipped, _ = _train(raw, sp, mean, std)
    bare, _ = _train(raw, sp, mean, std, regformer_warmup=0, regformer_ramp=0, regformer_decision_weight=0.0)
    w_ship = _weights(shipped, raw, sp, mean, std)
    w_bare = _weights(bare, raw, sp, mean, std)
    other = [j for j in range(N) if j not in REPEAT]
    gap = float(w_bare[:, :, other].mean() - w_ship[:, :, other].mean())
    show("ablation", ordinary_weight_shipped=round(float(w_ship[:, :, other].mean()), 3),
         ordinary_weight_without_decision=round(float(w_bare[:, :, other].mean()), 3), gap=round(gap, 3))
    assert gap > 0.1, ("the ablation no longer reproduces the saturation this design was built to fix; "
                       "re-measure DESIGN.md section 5 rather than deleting this test")
