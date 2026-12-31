"""The arm is the backbone at epoch 0, bit for bit.

This is the test a reviewer looks for first: it is what makes every later difference attributable to learning rather
than to a structural change. It fails if anything in the gate starts open, if the blend is applied with a non-zero
weight at initialisation, or if the arm's forward path diverges from the backbone's for any other reason.
"""
import numpy as np
import torch
from conftest import LAG, N, S, T, planted, show, topology

from regformer.model import ReGFormer
from regformer.vendor.dstfgcn import DSTFGCN, BackboneConfig


def trunk(n=N, channels=8, layers=1, slots=S):
    return DSTFGCN(BackboneConfig(n_nodes=n, seq_x=T, horizon=T, channels=channels, layers=layers, n_slots=slots,
                                  in_channels=1, diffusion_orders=1))


def prepared(raw):
    from regformer.data import chronological_splits
    sp = chronological_splits(len(raw), seq_x=T, horizon=T)
    tr = np.unique(np.asarray(sp["train"]["step"]) + T)
    return sp, float(raw[tr].mean()), float(raw[tr].std())


def test_the_arm_is_the_backbone_at_epoch_zero():
    torch.manual_seed(0)
    raw = planted()
    sp, mean, std = prepared(raw)
    base = trunk()
    arm = ReGFormer(base, n_slots=S, lag=LAG)
    arm.prepare(raw, sp, mean, std, T, S)
    arm.eval(); base.eval()
    from regformer.data import make_batch_week_lagged
    steps = np.asarray(sp["val"]["step"])[:4] + T
    x, xw, lagged, y, slot = make_batch_week_lagged(raw, mean, std, steps, T, T, S, LAG)
    with torch.no_grad():
        a = arm(x, slot=slot, adjacency=topology(), x_week=xw, lagged=lagged, origins=torch.as_tensor(steps))
        b = base(x, slot=slot, adjacency=topology())
    show("identity at epoch 0", identical=bool(torch.equal(a, b)), max_weight=float(arm.last["weight"].abs().max()))
    assert torch.equal(a, b), "the arm is not the backbone at initialisation"
    assert float(arm.last["weight"].abs().max()) == 0.0, "the gate is not exactly shut at initialisation"
