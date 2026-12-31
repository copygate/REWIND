"""Scoring: MAE and MAPE over nonzero targets, the gate's precision and recall, the paired day-block bootstrap.

Every number states which cells it is scored on. The bootstrap resamples whole origin days, because two windows
twelve steps apart share eleven of their input steps and are therefore not independent.
"""
import numpy as np


def masked_mape(pred, real, floor=1e-3):
    """MAPE exactly as the released implementation defines it, so our number and the published one are the same number.

    `util.masked_mape(preds, labels, null_val=0.0)` at commit 85d8659: the mask is the cells whose target is not
    exactly zero, renormalised so its mean is one, which makes the result the mean over the nonzero cells; the term is
    |pred - real| / real; non-finite terms are set to zero before the mean. The paper's Eq. 14 states the same formula
    and Section 5.5 says the reported figures are the average over the 12 prediction steps, so the per-horizon values
    are averaged rather than pooled.

    `floor` guards the division. It never binds on PeMS flow: the arrays are integer counts whose smallest nonzero
    value is 1, and the measured value with and without the floor is identical to four decimals
    (docs/mape-definition.md).
    """
    mask = (real != 0).astype(np.float64)
    mask = mask / max(float(mask.mean()), 1e-8)
    with np.errstate(divide="ignore", invalid="ignore"):        # a zero target is 0/0 here and dropped by the mask
        term = np.abs(np.asarray(pred, dtype=np.float64) - np.asarray(real, dtype=np.float64)) \
            / np.clip(np.asarray(real, dtype=np.float64), floor, None)
        return float(np.nan_to_num(term * mask).mean()) * 100.0


def mape_over_horizons(pred, real):
    """The reported MAPE: per horizon, then the mean over horizons, as the released test loop does it."""
    return float(np.mean([masked_mape(pred[:, h], real[:, h]) for h in range(np.shape(real)[1])]))


def copy_cells(raw, origins, horizon=12, lag=2016):
    """(n, H, N) bool: the target cell equals the value one lag earlier."""
    steps = np.asarray(origins)[:, None] + np.arange(horizon)[None, :]
    return raw[steps] == raw[steps - lag]


def score(pred, real, copy, per_horizon=True):
    """MAE on all cells, on copy cells and on the rest."""
    mask = real != 0
    out = {}

    def mae(p, m, r=None):
        r = real if r is None else r
        n = max(int(m.sum()), 1)
        return float((np.abs(p - r) * m).sum() / n)

    out["mae_all"] = mae(pred, mask)
    out["mae_copy"] = mae(pred, mask & copy)
    out["mae_noncopy"] = mae(pred, mask & ~copy)
    out["cells_all"] = int(mask.sum())
    out["cells_copy"] = int((mask & copy).sum())
    if per_horizon:
        out["per_horizon"] = [mae(pred[:, h], mask[:, h], real[:, h]) for h in range(pred.shape[1])]
    return out


def gate_quality(fire, copy, real):
    """Precision and recall of the gate's decisions against the true copy cells."""
    mask = real != 0
    tp = int((fire & copy & mask).sum())
    fp = int((fire & ~copy & mask).sum())
    fn = int((~fire & copy & mask).sum())
    return dict(precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1), tp=tp, fp=fp, fn=fn)


def day_blocks(origins, horizon=12, per_day=288):
    """Which day each forecast window belongs to."""
    return (np.asarray(origins) + horizon) // per_day


PER_DAY = 288          # five-minute samples in a day


def day_blocks(origins, horizon=12, per_day=PER_DAY):
    """Which target day each forecast window ends on."""
    return (np.asarray(origins) + horizon) // per_day


import numpy as np


def paired_bootstrap(err_a, err_b, mask, blocks, reps=2000, seed=0):
    """Mean change err_b - err_a and its 95 per cent interval, resampling whole days.

    The statistic is a ratio of sums, not a mean of day means: MAE is total error over total cells, so a resample
    has to carry both the error sums and the cell counts of the days it draws. Averaging per-day means instead gives
    every day the same weight whatever its cell count, which biases the interval whenever the days differ in how
    many nonzero cells they hold, and it is not the statistic the point estimate reports. Both sides of the
    comparison use the same resample, so the pairing is preserved.
    """
    mask = np.asarray(mask, bool)
    # only scored cells count: zero the rest before summing, so a cell with no target cannot carry error
    err_a = np.asarray(err_a, float) * mask
    err_b = np.asarray(err_b, float) * mask
    blocks = np.asarray(blocks)
    ud, idx = np.unique(blocks, return_inverse=True)
    # per-block sums of each arm's error and of the cell count, then a ratio over the drawn blocks
    sum_a = np.bincount(idx, weights=err_a.reshape(len(err_a), -1).sum(axis=1), minlength=len(ud))
    sum_b = np.bincount(idx, weights=err_b.reshape(len(err_b), -1).sum(axis=1), minlength=len(ud))
    cells = np.bincount(idx, weights=mask.reshape(len(mask), -1).sum(axis=1), minlength=len(ud))
    point = float((sum_b.sum() - sum_a.sum()) / max(cells.sum(), 1))
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(ud), size=(reps, len(ud)))
    num = (sum_b[pick] - sum_a[pick]).sum(axis=1)
    den = np.maximum(cells[pick].sum(axis=1), 1)
    bs = num / den
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(change=point, lo=float(lo), hi=float(hi), days=int(len(ud)))
