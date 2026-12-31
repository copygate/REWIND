"""Data, batches and metrics, in one module, the way the published repository arranges it.

Every number states which cells it is scored on. The bootstrap resamples whole origin days, because two windows
twelve steps apart share eleven of their input steps and are therefore not independent.
"""
import numpy as np
import torch

from model.DSTFGCN import DSTFGCN, BackboneConfig  # noqa: F401  (the backbone is what a batch is built for)


def chronological_splits(T, seq_x=12, horizon=12, bounds=(0.6, 0.8)):
    """Dict of split -> dict(a, b, n, step) for the train, val and test windows of a series of length T."""
    edges = {"train": (0, int(T * bounds[0])),
             "val": (int(T * bounds[0]), int(T * bounds[1])),
             "test": (int(T * bounds[1]), T)}
    out = {}
    for name, (a, b) in edges.items():
        n = (b - a) - (seq_x + horizon) + 1
        out[name] = dict(a=a, b=b, n=n, step=np.arange(n) + a)
    return out


def disjoint(sp, seq_x=12, horizon=12):
    """True when no target step is shared between the validation and test splits."""
    val_last_target = int(sp["val"]["step"][-1]) + seq_x + horizon - 1
    test_first_target = int(sp["test"]["step"][0]) + seq_x
    return val_last_target < test_first_target


def make_batch_week(raw, mean_flow, std_flow, origins, seq_x=12, horizon=12, slots=2016, lag=2016, device="cpu"):
    """The same batch as make_batch, plus the window one week earlier, for the data-driven temporal graph.

    x_week[b, t] is the flow at the same phase of the week as x[b, t]: origin - seq_x - lag + t. Every one of those
    steps is strictly in the past, so nothing about the target enters the input.
    """
    import numpy as np
    import torch
    o = np.asarray(origins)
    if o.min() - lag < 0:
        raise IndexError("a week-earlier window would start before the array: origins must exceed the lag")
    idx_x = o[:, None] + np.arange(seq_x)[None, :] - seq_x
    idx_w = idx_x - lag
    idx_y = o[:, None] + np.arange(horizon)[None, :]
    x = torch.tensor((raw[idx_x] - mean_flow) / std_flow, dtype=torch.float32, device=device)
    xw = torch.tensor((raw[idx_w] - mean_flow) / std_flow, dtype=torch.float32, device=device)
    y = torch.tensor(raw[idx_y], dtype=torch.float32, device=device)
    slot = torch.tensor((o - seq_x) % slots, dtype=torch.long, device=device)
    return x, xw, y, slot


def make_batch_week_lagged(raw, mean_flow, std_flow, origins, seq_x=12, horizon=12, slots=2016, lag=2016,
                           device="cpu"):
    """make_batch_week, plus the values one lag before each target step.

    `lagged[b, h]` is the flow at step origin + h - lag: the value the repeat gate substitutes, and the value the
    fixed rule substitutes. It is strictly in the past (a week earlier than the target), so passing it to the model
    leaks nothing. Shapes: x (B, seq_x, N), x_week (B, seq_x, N), lagged (B, horizon, N), y (B, horizon, N), slot (B,).
    """
    import numpy as np
    import torch
    o = np.asarray(origins)
    if o.min() - lag < 0:
        raise IndexError("a week-earlier window would start before the array: origins must exceed the lag")
    idx_x = o[:, None] + np.arange(seq_x)[None, :] - seq_x
    idx_w = idx_x - lag
    idx_y = o[:, None] + np.arange(horizon)[None, :]
    x = torch.tensor((raw[idx_x] - mean_flow) / std_flow, dtype=torch.float32, device=device)
    xw = torch.tensor((raw[idx_w] - mean_flow) / std_flow, dtype=torch.float32, device=device)
    lagged = torch.tensor(raw[idx_y - lag], dtype=torch.float32, device=device)
    y = torch.tensor(raw[idx_y], dtype=torch.float32, device=device)
    slot = torch.tensor((o - seq_x) % slots, dtype=torch.long, device=device)
    return x, xw, lagged, y, slot


def make_batch(raw, mean_flow, std_flow, origins, seq_x=12, horizon=12, slots=2016, device="cpu"):
    """The batch an arm that asks for nothing extra receives: x (B, seq_x, N) standardised, y (B, horizon, N) raw.

    `model_batch` dispatches here for every arm that declares no `wants_*` flag, and `batch_for` builds the same three
    tensors from a split file; a test checks that the two agree, so the plain path cannot rot unnoticed.
    """
    o = np.asarray(origins)
    idx_x = o[:, None] + np.arange(seq_x)[None, :] - seq_x
    idx_y = o[:, None] + np.arange(horizon)[None, :]
    x = torch.tensor((raw[idx_x] - mean_flow) / std_flow, dtype=torch.float32, device=device)
    y = torch.tensor(raw[idx_y], dtype=torch.float32, device=device)
    slot = torch.tensor((o - seq_x) % slots, dtype=torch.long, device=device)
    return x, y, slot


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


PER_DAY = 288          # five-minute samples in a day


def day_blocks(origins, horizon=12, per_day=PER_DAY):
    """Which target day each forecast window ends on."""
    return (np.asarray(origins) + horizon) // per_day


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


class StandardScaler:
    """One mean and one standard deviation, fitted on the training split, applied to inputs only."""

    def __init__(self, mean, std):
        self.mean, self.std = float(mean), float(std)

    def transform(self, x):
        return (x - self.mean) / self.std

    def inverse_transform(self, x):
        return x * self.std + self.mean


class DataLoader:
    """Batches over one split's windows, in the published repository's idiom: `shuffle()` then `get_iterator()`.

    The split files carry `x`, `y` and `index`, where `index` is the origin step of every window. The origin is what
    the model needs for its time slot and for the value one lag earlier; without it a window cannot be placed on the
    series, which is why it is in the file rather than recomputed.
    """

    def __init__(self, path, batch_size, shuffle=True, drop_last=False):
        z = np.load(path)
        self.x = np.asarray(z["x"], dtype=np.float64)
        self.y = np.asarray(z["y"], dtype=np.float64)
        self.index = np.asarray(z["index"], dtype=np.int64)
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.order = np.arange(len(self.index))

    def __len__(self):
        return len(self.index) // self.batch_size if self.drop_last else -(-len(self.index) // self.batch_size)

    def shuffle_(self):
        if self.shuffle:
            self.order = np.random.permutation(len(self.index))

    shuffle = shuffle_          # the published repository calls it `shuffle()`

    def get_iterator(self):
        for i in range(0, len(self.order), self.batch_size):
            idx = self.order[i:i + self.batch_size]
            if len(idx) < self.batch_size and self.drop_last:
                continue
            yield self.x[idx], self.y[idx], self.index[idx]


def load_dataset(dataset_dir, batch_size, shuffle=True):
    """The three splits and the scaler, from data/<DS>/{train,val,test}.npz written by pre_process_data.py."""
    import os
    loaders = {name: DataLoader(os.path.join(dataset_dir, f"{name}.npz"), batch_size, shuffle=shuffle)
               for name in ("train", "val", "test")}
    tr = loaders["train"]
    scaler = StandardScaler(tr.x.mean(), tr.x.std())
    return dict(train_loader=loaders["train"], val_loader=loaders["val"], test_loader=loaders["test"],
                scaler=scaler, y_test=loaders["test"].y)


def masked_mae(preds, labels, null_val=0.0):
    """MAE over the cells whose target is not null, in the units the caller passes."""
    mask = (np.asarray(labels) != null_val)
    return float(np.abs(np.asarray(preds) - np.asarray(labels))[mask].mean())


def masked_rmse(preds, labels, null_val=0.0):
    mask = (np.asarray(labels) != null_val)
    return float(np.sqrt(((np.asarray(preds) - np.asarray(labels)) ** 2)[mask].mean()))


def metric(pred, real):
    """(MAE, MAPE, RMSE), the triple the published repository logs per horizon."""
    return masked_mae(pred, real), masked_mape(pred, real), masked_rmse(pred, real)


def batch_for(model, split, idx, raw, scaler, config):
    """One batch from a split file, plus the extra inputs this arm declares it wants.

    An arm declares `wants_week` (the window one lag earlier), `wants_lagged` (the values one lag before each target
    step) and `wants_origins` (the first target step of each window). Every arm that declares none of them gets exactly
    the batch the baseline is trained on, so a new arm cannot silently receive a different batch from the reference.
    """
    T, H = int(config["input_length"]), int(config["output_dim"])
    lag = int(config.get("lag", config["N_t"]))
    t = np.asarray(split["index"])[idx]
    x = torch.as_tensor((split["x"][idx][..., 0] - scaler.mean) / scaler.std, dtype=torch.float32)
    y = torch.as_tensor(split["y"][idx][..., 0], dtype=torch.float32)
    slot = torch.as_tensor((t - T) % int(config["N_t"]), dtype=torch.long)
    kw = {}
    wants_week = bool(getattr(model, "wants_week", False))
    wants_lagged = bool(getattr(model, "wants_lagged", False))
    if wants_week or wants_lagged:
        idx_x = t[:, None] + np.arange(T)[None, :] - T
        if wants_week:
            kw["x_week"] = torch.as_tensor((raw[idx_x - lag] - scaler.mean) / scaler.std, dtype=torch.float32)
        if wants_lagged:
            kw["lagged"] = torch.as_tensor(raw[t[:, None] + np.arange(H)[None, :] - lag], dtype=torch.float32)
    if bool(getattr(model, "wants_origins", False)):
        kw["origins"] = torch.as_tensor(t, dtype=torch.long)
    return x, y, slot, kw


def masked_huber(preds, labels, null_val=0.0, rho=1.0):
    """Huber on the cells whose target is not null, with the mask renormalised so its mean is 1.

    The renormalisation is what keeps the loss scale independent of how many zeros a batch happens to contain, which
    matters because a zero in these arrays is missing, not a measurement.
    """
    mask = (labels != null_val).float()
    if float(mask.sum()) == 0.0:
        return (preds * 0.0).sum()
    mask = mask / mask.mean()
    e = (preds - labels).abs()
    return (torch.where(e > rho, e - 0.5 * rho, (0.5 / rho) * e ** 2) * mask).mean()
