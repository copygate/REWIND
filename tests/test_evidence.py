"""What the evidence measures: an exact repeat, a near repeat, and an ordinary window are told apart."""
import numpy as np
import torch
from conftest import LAG, N, S, T, planted, show

from regformer.data import chronological_splits, make_batch_week_lagged
from regformer.model import RepeatEvidence


def test_exact_and_near_repeats_are_told_apart():
    raw = planted()
    sp = chronological_splits(len(raw), seq_x=T, horizon=T)
    tr = np.unique(np.asarray(sp["train"]["step"]) + T)
    mean, std = float(raw[tr].mean()), float(raw[tr].std())
    ev = RepeatEvidence(N, lag=LAG)
    ev.fit(raw, sp, T, lag=LAG, mean_flow=mean, std_flow=std)
    o = int(sp["val"]["step"][0]) + T
    x, xw, _, _, _ = make_batch_week_lagged(raw, mean, std, [o], T, T, S, LAG)
    f = ev(x, xw, torch.as_tensor([o]))[0]
    i = {name: k for k, name in enumerate(RepeatEvidence.FEATURES)}
    show("exact repeat", exact=float(f[0, i["exact"]]), match_frac=float(f[0, i["match_frac"]]),
         mean_abs_dev=float(f[0, i["mean_abs_dev"]]))
    show("ordinary", exact=float(f[3, i["exact"]]), match_frac=float(f[3, i["match_frac"]]))
    assert float(f[0, i["exact"]]) == 1.0 and float(f[0, i["mean_abs_dev"]]) == 0.0
    assert float(f[3, i["exact"]]) == 0.0 and float(f[3, i["match_frac"]]) < 0.5

    near = raw.copy()
    near[o - 3, 0] += 25.0                    # one of the twelve steps off: the rule goes blind, the evidence does not
    x, xw, _, _, _ = make_batch_week_lagged(near, mean, std, [o], T, T, S, LAG)
    f = ev(x, xw, torch.as_tensor([o]))[0]
    show("near repeat", exact=float(f[0, i["exact"]]), match_frac=float(f[0, i["match_frac"]]),
         mean_abs_dev=float(f[0, i["mean_abs_dev"]]))
    assert float(f[0, i["exact"]]) == 0.0
    assert 0.0 < float(f[0, i["match_frac"]]) < 1.0
    assert float(f[0, i["mean_abs_dev"]]) > 0.0
