"""The chronological split every number in this repository uses.

Windows are placed on the series once, by absolute step, and the three splits never share a target step. That
is the property the causality test asserts: the gate is fitted on validation windows and scored on test
windows, and no window of one appears in the other.
"""
import numpy as np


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
