"""The falsifier's arithmetic, on synthetic error arrays where the right answer is known by construction."""
import numpy as np

from regformer import metrics
from regformer.report import compare, distinct_columns, rule_masks


def _blocks(n):
    return np.arange(n) // 8


def test_compare_signs_and_interval():
    y = np.full((40, 3, 2), 100.0)
    good = np.full_like(y, 100.0)          # exact: zero error
    bad = np.full_like(y, 110.0)           # ten off everywhere
    mask = np.ones_like(y, bool)
    c = compare("b - a", np.abs(bad - y), np.abs(good - y), mask, _blocks(40), reps=200)
    assert c["change"] == -10.0 and c["hi"] < 0, c
    c2 = compare("b - a", np.abs(good - y), np.abs(bad - y), mask, _blocks(40), reps=200)
    assert c2["change"] == 10.0 and c2["lo"] > 0, c2


def test_rule_masks_fire_only_on_an_exact_twelve_step_repeat():
    lag, seq_x, horizon = 24, 12, 12
    L = lag + seq_x + horizon + 40
    o = lag + seq_x + 5                              # the origin every assertion below is about
    raw = np.zeros((L, 3))
    raw[:, 0] = np.arange(L) + 100.0
    for step in range(lag, L):                       # sensor 0: an exact repeat at the lag, explicitly
        raw[step, 0] = raw[step - lag, 0]
    raw[:, 1] = np.arange(L) + 200.0                 # sensor 1: no repetition
    raw[:, 2] = raw[:, 0]
    raw[o - 3, 2] += 7.0                             # sensor 2: one step INSIDE the window off, so the rule is blind
    origins = np.array([o])
    exact, frac, lagged = rule_masks(raw, origins, seq_x=seq_x, lag=lag, horizon=horizon)
    assert exact[0, 0] and not exact[0, 1] and not exact[0, 2], exact
    assert frac[0, 2] < 1.0
    assert np.allclose(lagged[0, :, 0], raw[origins[0] + np.arange(horizon) - lag, 0])


def test_distinct_columns_keeps_one_of_each_duplicate():
    raw = np.zeros((10, 4))
    raw[:, 0] = np.arange(10)
    raw[:, 1] = np.arange(10) + 1
    raw[:, 2] = raw[:, 0]
    raw[:, 3] = raw[:, 1]
    keep = distinct_columns(raw)
    assert list(keep) == [0, 1], keep
