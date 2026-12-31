"""Data, batches and metrics, in one module, the way the published repository arranges it.

Every number states which cells it is scored on. The bootstrap resamples whole origin days, because two windows
twelve steps apart share eleven of their input steps and are therefore not independent.
"""
import numpy as np
import torch

from module.DSTFGCN import DSTFGCN, BackboneConfig  # noqa: F401  (the backbone is what a batch is built for)


def chronological_splits(T, input_length=12, forecast_horizon=12, split_fractions=(0.6, 0.8)):
    """Dict of split -> dict(a, b, n, step) for the train, val and test windows of a series of length T."""
    split_edges = {"train": (0, int(T * split_fractions[0])),
             "val": (int(T * split_fractions[0]), int(T * split_fractions[1])),
             "test": (int(T * split_fractions[1]), T)}
    splits = {}
    for split_name, (start_step, end_step) in split_edges.items():
        window_count = (end_step - start_step) - (input_length + forecast_horizon) + 1
        splits[split_name] = dict(a=start_step, b=end_step, n=window_count, step=np.arange(window_count) + start_step)
    return splits


def splits_are_disjoint(splits, input_length=12, forecast_horizon=12):
    """True when no target step is shared between the validation and test splits."""
    last_validation_target = int(splits["val"]["step"][-1]) + input_length + forecast_horizon - 1
    first_test_target = int(splits["test"]["step"][0]) + input_length
    return last_validation_target < first_test_target


def make_batch_week(raw, flow_mean, flow_std, origins, input_length=12, forecast_horizon=12, slot_count=2016, lag_steps=2016, device="cpu"):
    """The same batch as make_batch, plus the window one week earlier, for the data-driven temporal graph.

    x_week[b, t] is the flow at the same phase of the week as x[b, t]: origin - seq_x - lag + t. Every one of those
    steps is strictly in the past, so nothing about the target enters the input.
    """
    import numpy as np
    import torch
    origin_steps = np.asarray(origins)
    if origin_steps.min() - input_length - lag_steps < 0:
        # the week window starts at origin - input_length - lag, not at origin - lag; a negative index wraps to the
        # end of the array in numpy, which would read the future without an error
        raise IndexError("a week-earlier window would start before the array: origins must exceed input_length + lag")
    input_indices = origin_steps[:, None] + np.arange(input_length)[None, :] - input_length
    week_indices = input_indices - lag_steps
    target_indices = origin_steps[:, None] + np.arange(forecast_horizon)[None, :]
    x = torch.tensor((raw[input_indices] - flow_mean) / flow_std, dtype=torch.float32, device=device)
    week_earlier_window = torch.tensor((raw[week_indices] - flow_mean) / flow_std, dtype=torch.float32, device=device)
    targets = torch.tensor(raw[target_indices], dtype=torch.float32, device=device)
    slots = torch.tensor((origin_steps - input_length) % slot_count, dtype=torch.long, device=device)
    return x, week_earlier_window, targets, slots


def make_batch_week_lagged(raw, flow_mean, flow_std, origins, input_length=12, forecast_horizon=12, slot_count=2016, lag_steps=2016,
                           device="cpu"):
    """make_batch_week, plus the values one lag before each target step.

    `lagged[b, h]` is the flow at step origin + h - lag: the value the repeat gate substitutes, and the value the
    fixed rule substitutes. It is strictly in the past (a week earlier than the target), so passing it to the model
    leaks nothing. Shapes: x (B, seq_x, N), x_week (B, seq_x, N), lagged (B, horizon, N), y (B, horizon, N), slot (B,).
    """
    import numpy as np
    import torch
    origin_steps = np.asarray(origins)
    if origin_steps.min() - input_length - lag_steps < 0:
        # the week window starts at origin - input_length - lag, not at origin - lag; a negative index wraps to the
        # end of the array in numpy, which would read the future without an error
        raise IndexError("a week-earlier window would start before the array: origins must exceed input_length + lag")
    input_indices = origin_steps[:, None] + np.arange(input_length)[None, :] - input_length
    week_indices = input_indices - lag_steps
    target_indices = origin_steps[:, None] + np.arange(forecast_horizon)[None, :]
    x = torch.tensor((raw[input_indices] - flow_mean) / flow_std, dtype=torch.float32, device=device)
    week_earlier_window = torch.tensor((raw[week_indices] - flow_mean) / flow_std, dtype=torch.float32, device=device)
    lagged_values = torch.tensor(raw[target_indices - lag_steps], dtype=torch.float32, device=device)
    targets = torch.tensor(raw[target_indices], dtype=torch.float32, device=device)
    slots = torch.tensor((origin_steps - input_length) % slot_count, dtype=torch.long, device=device)
    return x, week_earlier_window, lagged_values, targets, slots


def make_batch(raw, flow_mean, flow_std, origins, input_length=12, forecast_horizon=12, slot_count=2016, device="cpu"):
    """The batch an arm that asks for nothing extra receives: x (B, seq_x, N) standardised, y (B, horizon, N) raw.

    `model_batch` dispatches here for every arm that declares no `wants_*` flag, and `batch_for` builds the same three
    tensors from a split file; a test checks that the two agree, so the plain path cannot rot unnoticed.
    """
    origin_steps = np.asarray(origins)
    input_indices = origin_steps[:, None] + np.arange(input_length)[None, :] - input_length
    target_indices = origin_steps[:, None] + np.arange(forecast_horizon)[None, :]
    x = torch.tensor((raw[input_indices] - flow_mean) / flow_std, dtype=torch.float32, device=device)
    targets = torch.tensor(raw[target_indices], dtype=torch.float32, device=device)
    slots = torch.tensor((origin_steps - input_length) % slot_count, dtype=torch.long, device=device)
    return x, targets, slots


def model_batch(model, raw, flow_mean, flow_std, origins, input_length=12, forecast_horizon=12, slot_count=2016, lag_steps=None, device="cpu"):
    """Build a batch, and the extra inputs this arm declares it wants, in one place.

    An arm declares `wants_week` (the window one lag earlier), `wants_lagged` (the values one lag before each target
    step) and `wants_origins` (the origin step of each window). Every arm that declares none of them gets exactly the
    batch the baseline is trained on, so a new arm cannot silently receive a different batch from the reference.
    """
    wants_week = bool(getattr(model, "wants_week", False))
    wants_lagged = bool(getattr(model, "wants_lagged", False))
    wants_origins = bool(getattr(model, "wants_origins", False))
    origin_steps = np.asarray(origins)
    if not (wants_week or wants_lagged):
        x, y, slots = make_batch(raw, flow_mean, flow_std, origin_steps, input_length, forecast_horizon, slot_count, device)
        extra_inputs = {}
        if wants_origins:
            extra_inputs["origins"] = torch.as_tensor(origin_steps, dtype=torch.long, device=device)
        return x, y, slots, extra_inputs
    lag_steps = int(slot_count if lag_steps is None else lag_steps)
    x, week_earlier_window, lagged, y, slots = make_batch_week_lagged(raw, flow_mean, flow_std, origin_steps, input_length, forecast_horizon, slot_count, lag_steps, device)
    extra_inputs = {}
    if wants_week:
        extra_inputs["x_week"] = week_earlier_window
    if wants_lagged:
        extra_inputs["lagged"] = lagged
    if wants_origins:
        extra_inputs["origins"] = torch.as_tensor(origin_steps, dtype=torch.long, device=device)
    return x, y, slots, extra_inputs



@torch.no_grad()
def gate_stats(model, raw, splits, flow_mean, flow_std, adjacency, input_length=12, forecast_horizon=12, slot_count=2016, device="cpu"):
    """One validation batch through an arm that has a gate, and the arm's own diagnostics for it.

    Logged every epoch because the question "has the gate opened before its schedule says it should" is the one that
    decides whether a long run is worth continuing, and it has to be answerable from the log while the run is going,
    not from a report afterwards. Returns None for an arm with no gate.
    """
    if not hasattr(model, "diagnostics"):
        return None
    origin_steps = np.asarray(splits["val"]["step"]) + input_length
    if len(origin_steps) == 0:
        return None
    was_training = model.training
    model.eval()
    try:
        x, y, slots, extra_inputs = model_batch(model, raw, flow_mean, flow_std, origin_steps[:16], input_length, forecast_horizon, slot_count,
                                  lag_steps=slot_count, device=device)
        model(x, slot=slots, adjacency=adjacency, **extra_inputs)
        return model.diagnostics() or None
    finally:
        if was_training:
            model.train()


def masked_mape(predictions, targets, mape_floor=1e-3):
    """MAPE exactly as the released implementation defines it, so our number and the published one are the same number.

    `util.masked_mape(preds, labels, null_val=0.0)` at commit 85d8659: the mask is the cells whose target is not
    exactly zero, renormalised so its mean is one, which makes the result the mean over the nonzero cells; the term is
    |pred - real| / real; non-finite terms are set to zero before the mean. The paper's Eq. 14 states the same formula
    and Section 5.5 says the reported figures are the average over the 12 prediction steps, so the per-horizon values
    are averaged rather than pooled.

    `floor` guards the division and cannot bind on PeMS flow: the arrays are integer counts whose smallest nonzero
    value is 1, which is three orders of magnitude above the floor, so the clip is inactive on every scored cell by
    construction rather than by measurement.
    """
    scored_mask = (targets != 0).astype(np.float64)
    scored_mask = scored_mask / max(float(scored_mask.mean()), 1e-8)
    with np.errstate(divide="ignore", invalid="ignore"):        # a zero target is 0/0 here and dropped by the mask
        percentage_error = np.abs(np.asarray(predictions, dtype=np.float64) - np.asarray(targets, dtype=np.float64)) \
            / np.clip(np.asarray(targets, dtype=np.float64), mape_floor, None)
        return float(np.nan_to_num(percentage_error * scored_mask).mean()) * 100.0


def mape_over_horizons(predictions, targets):
    """The reported MAPE: per horizon, then the mean over horizons, as the released test loop does it."""
    return float(np.mean([masked_mape(predictions[:, h], targets[:, h]) for h in range(np.shape(targets)[1])]))


def copy_cells(raw, origins, horizon=12, lag_steps=2016):
    """(n, H, N) bool: the target cell equals the value one lag earlier."""
    target_steps = np.asarray(origins)[:, None] + np.arange(horizon)[None, :]
    return raw[target_steps] == raw[target_steps - lag_steps]


def score(predictions, targets, copy_mask, keep_per_horizon=True):
    """MAE on all cells, on copy cells and on the rest."""
    scored_mask = targets != 0
    results = {}

    def mean_absolute_error(p, m, r=None):
        r = targets if r is None else r
        n = max(int(m.sum()), 1)
        return float((np.abs(p - r) * m).sum() / n)

    results["mae_all"] = mean_absolute_error(predictions, scored_mask)
    results["mae_copy"] = mean_absolute_error(predictions, scored_mask & copy_mask)
    results["mae_noncopy"] = mean_absolute_error(predictions, scored_mask & ~copy_mask)
    results["cells_all"] = int(scored_mask.sum())
    results["cells_copy"] = int((scored_mask & copy_mask).sum())
    if keep_per_horizon:
        results["per_horizon"] = [mean_absolute_error(predictions[:, h], scored_mask[:, h], targets[:, h]) for h in range(predictions.shape[1])]
    return results


def gate_quality(gate_fires, copy_mask, targets):
    """Precision and recall of the gate's decisions against the true copy cells."""
    scored_mask = targets != 0
    true_positives = int((gate_fires & copy_mask & scored_mask).sum())
    false_positives = int((gate_fires & ~copy_mask & scored_mask).sum())
    false_negatives = int((~gate_fires & copy_mask & scored_mask).sum())
    return dict(precision=true_positives / max(true_positives + false_positives, 1), recall=true_positives / max(true_positives + false_negatives, 1), tp=true_positives, fp=false_positives, fn=false_negatives)


PER_DAY = 288          # five-minute samples in a day


def day_blocks(origins, horizon=12, steps_per_day=PER_DAY):
    """Which target day each forecast window ends on."""
    return (np.asarray(origins) + horizon) // steps_per_day


def paired_bootstrap(error_a, error_b, cell_mask, day_block_index, bootstrap_reps=2000, seed=0):
    """Mean change err_b - err_a and its 95 per cent interval, resampling whole days.

    The statistic is a ratio of sums, not a mean of day means: MAE is total error over total cells, so a resample
    has to carry both the error sums and the cell counts of the days it draws. Averaging per-day means instead gives
    every day the same weight whatever its cell count, which biases the interval whenever the days differ in how
    many nonzero cells they hold, and it is not the statistic the point estimate reports. Both sides of the
    comparison use the same resample, so the pairing is preserved.
    """
    cell_mask = np.asarray(cell_mask, bool)
    # only scored cells count: zero the rest before summing, so a cell with no target cannot carry error
    error_a = np.asarray(error_a, float) * cell_mask
    error_b = np.asarray(error_b, float) * cell_mask
    day_block_index = np.asarray(day_block_index)
    unique_blocks, block_index = np.unique(day_block_index, return_inverse=True)
    # per-block sums of each arm's error and of the cell count, then a ratio over the drawn blocks
    error_sum_a = np.bincount(block_index, weights=error_a.reshape(len(error_a), -1).sum(axis=1), minlength=len(unique_blocks))
    error_sum_b = np.bincount(block_index, weights=error_b.reshape(len(error_b), -1).sum(axis=1), minlength=len(unique_blocks))
    cell_counts = np.bincount(block_index, weights=cell_mask.reshape(len(cell_mask), -1).sum(axis=1), minlength=len(unique_blocks))
    point_estimate = float((error_sum_b.sum() - error_sum_a.sum()) / max(cell_counts.sum(), 1))
    generator = np.random.default_rng(seed)
    draws = generator.integers(0, len(unique_blocks), size=(bootstrap_reps, len(unique_blocks)))
    numerator = (error_sum_b[draws] - error_sum_a[draws]).sum(axis=1)
    denominator = np.maximum(cell_counts[draws].sum(axis=1), 1)
    bootstrap_changes = numerator / denominator
    lower_bound, upper_bound = np.percentile(bootstrap_changes, [2.5, 97.5])
    return dict(change=point_estimate, lo=float(lower_bound), hi=float(upper_bound), days=int(len(unique_blocks)))


class StandardScaler:
    """One mean and one standard deviation, fitted on the training split, applied to inputs only."""

    def __init__(self, mean, std):
        self.mean, self.std = float(mean), float(std)

    def transform(self, values):
        return (values - self.mean) / self.std

    def inverse_transform(self, values):
        return values * self.std + self.mean


class DataLoader:
    """Batches over one split's windows, in the published repository's idiom: `shuffle()` then `get_iterator()`.

    The split files carry `x`, `y` and `index`, where `index` is the origin step of every window. The origin is what
    the model needs for its time slot and for the value one lag earlier; without it a window cannot be placed on the
    series, which is why it is in the file rather than recomputed.
    """

    def __init__(self, path, batch_size, shuffle=True, drop_last=False):
        split_file = np.load(path)
        self.x = np.asarray(split_file["x"], dtype=np.float64)
        self.y = np.asarray(split_file["y"], dtype=np.float64)
        self.index = np.asarray(split_file["index"], dtype=np.int64)
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.visit_order = np.arange(len(self.index))

    def __len__(self):
        return len(self.index) // self.batch_size if self.drop_last else -(-len(self.index) // self.batch_size)

    def reshuffle(self):
        if self.shuffle:
            self.visit_order = np.random.permutation(len(self.index))

    shuffle = reshuffle          # the published repository calls it `shuffle()`

    def get_iterator(self):
        for start in range(0, len(self.visit_order), self.batch_size):
            batch_indices = self.visit_order[start:start + self.batch_size]
            if len(batch_indices) < self.batch_size and self.drop_last:
                continue
            yield self.x[batch_indices], self.y[batch_indices], self.index[batch_indices]


def load_dataset(data_directory, batch_size, shuffle=True):
    """The three splits and the scaler, from data/<DS>/{train,val,test}.npz written by pre_process_data.py."""
    import os
    splits = {name: DataLoader(os.path.join(data_directory, f"{name}.npz"), batch_size, shuffle=shuffle)
               for name in ("train", "val", "test")}
    training_split = splits["train"]
    scaler = StandardScaler(training_split.x.mean(), training_split.x.std())
    return dict(train_loader=splits["train"], val_loader=splits["val"], test_loader=splits["test"],
                scaler=scaler, y_test=splits["test"].y)


def masked_mae(predictions, targets, null_value=0.0):
    """MAE over the cells whose target is not null, in the units the caller passes."""
    scored_mask = (np.asarray(targets) != null_value)
    return float(np.abs(np.asarray(predictions) - np.asarray(targets))[scored_mask].mean())


def masked_rmse(predictions, targets, null_value=0.0):
    scored_mask = (np.asarray(targets) != null_value)
    return float(np.sqrt(((np.asarray(predictions) - np.asarray(targets)) ** 2)[scored_mask].mean()))


def metric(pred, real):
    """(MAE, MAPE, RMSE), the triple the published repository logs per horizon."""
    return masked_mae(pred, real), masked_mape(pred, real), masked_rmse(pred, real)


def batch_for(model, split, idx, raw, scaler, config, device=None):
    """One batch from a split file, plus the extra inputs this arm declares it wants.

    An arm declares `wants_week` (the window one lag earlier), `wants_lagged` (the values one lag before each target
    step) and `wants_origins` (the first target step of each window). Every arm that declares none of them gets exactly
    the batch the baseline is trained on, so a new arm cannot silently receive a different batch from the reference.

    The batch is built on the device the model is on, not on the CPU. Every tensor here used to be built on the CPU
    whatever the model was, which is invisible on `--device cpu` and fatal on `--device cuda:0`: the first batch of
    the first epoch raised `Expected all tensors to be on the same device`. The documented GPU command was never run
    against this repository, so nothing caught it. `device` may be passed explicitly; when it is not, the model's own
    parameters say where the batch belongs, so there is one answer and not two.
    """
    if device is None:
        device = next(model.parameters()).device
    input_length, forecast_horizon = int(config["input_length"]), int(config["output_dim"])
    lag_steps = int(config.get("lag", config["N_t"]))
    origin_steps = np.asarray(split["index"])[idx]
    x = torch.as_tensor((split["x"][idx][..., 0] - scaler.mean) / scaler.std, dtype=torch.float32, device=device)
    y = torch.as_tensor(split["y"][idx][..., 0], dtype=torch.float32, device=device)
    slot = torch.as_tensor((origin_steps - input_length) % int(config["N_t"]), dtype=torch.long, device=device)
    extra_inputs = {}
    wants_week = bool(getattr(model, "wants_week", False))
    wants_lagged = bool(getattr(model, "wants_lagged", False))
    if wants_week or wants_lagged:
        input_indices = origin_steps[:, None] + np.arange(input_length)[None, :] - input_length
        if wants_week:
            extra_inputs["x_week"] = torch.as_tensor((raw[input_indices - lag_steps] - scaler.mean) / scaler.std, dtype=torch.float32, device=device)
        if wants_lagged:
            extra_inputs["lagged"] = torch.as_tensor(raw[origin_steps[:, None] + np.arange(forecast_horizon)[None, :] - lag_steps], dtype=torch.float32, device=device)
    if bool(getattr(model, "wants_origins", False)):
        extra_inputs["origins"] = torch.as_tensor(origin_steps, dtype=torch.long, device=device)
    return x, y, slot, extra_inputs


def masked_huber(predictions, targets, null_value=0.0, huber_delta=1.0):
    """Huber on the cells whose target is not null, with the mask renormalised so its mean is 1.

    The renormalisation is what keeps the loss scale independent of how many zeros a batch happens to contain, which
    matters because a zero in these arrays is missing, not a measurement.
    """
    scored_mask = (targets != null_value).float()
    if float(scored_mask.sum()) == 0.0:
        return (predictions * 0.0).sum()
    scored_mask = scored_mask / scored_mask.mean()
    absolute_error = (predictions - targets).abs()
    return (torch.where(absolute_error > huber_delta, absolute_error - 0.5 * huber_delta, (0.5 / huber_delta) * absolute_error ** 2) * scored_mask).mean()
