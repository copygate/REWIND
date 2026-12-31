"""Nothing at or after the forecast origin may change a feature, a weight or a forecast."""
import numpy as np
import torch
from conftest import LAG, N, S, T, planted, show, topology

from regformer.data import make_batch_week_lagged
from regformer.model import ReGFormer
from regformer.vendor.dstfgcn import DSTFGCN, BackboneConfig


def test_the_future_is_not_read():
    raw = planted()
    from regformer.data import chronological_splits
    sp = chronological_splits(len(raw), seq_x=T, horizon=T)
    tr = np.unique(np.asarray(sp["train"]["step"]) + T)
    mean, std = float(raw[tr].mean()), float(raw[tr].std())
    base = DSTFGCN(BackboneConfig(n_nodes=N, seq_x=T, horizon=T, channels=8, layers=1, n_slots=S,
                                  in_channels=1, diffusion_orders=1))
    arm = ReGFormer(base, n_slots=S, lag=LAG)
    arm.prepare(raw, sp, mean, std, T, S)
    arm.eval()
    rng = np.random.default_rng(7)
    ok = True
    for s in (np.asarray(sp["val"]["step"])[:3] + T):
        spoiled = raw.copy()
        spoiled[int(s):] = rng.random((len(spoiled) - int(s), spoiled.shape[1])) * 1e6
        outs = []
        for arr in (raw, spoiled):
            x, xw, lagged, y, slot = make_batch_week_lagged(arr, mean, std, [s], T, T, S, LAG)
            with torch.no_grad():
                f = arm.evidence(x, xw, torch.as_tensor([s]))
                p = arm(x, slot=slot, adjacency=topology(), x_week=xw, lagged=lagged, origins=torch.as_tensor([s]))
            outs.append((f, p))
        same = bool(torch.equal(outs[0][0], outs[1][0])) and bool(torch.equal(outs[0][1], outs[1][1]))
        ok &= same
        show("future destroyed", origin=int(s), unchanged=same)
    assert ok, "a feature or a forecast read the future"
