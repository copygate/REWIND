"""Every batch builder in util runs, and an arm that asks for nothing extra gets exactly the plain batch.

The latent bug this guards: `model_batch` dispatched to a `make_batch` that did not exist, so the path every plain arm
takes raised NameError the first time anything called it. Nothing called it, so the suite stayed green and the module
shipped a public function that could not run. A test that calls it is cheaper than finding out from a run.
"""
import numpy as np
import torch
from conftest import LAG, N, S, T, planted

import util


def _origins(n=4):
    return np.arange(LAG + T, LAG + T + n)


def test_the_plain_batch_is_the_week_batch_without_the_extra_arrays():
    raw = planted()
    mean, std = float(raw.mean()), float(raw.std())
    x, y, slot = util.make_batch(raw, mean, std, _origins(), T, T, S)
    x_week, week, lagged, y_week, slot_week = util.make_batch_week_lagged(raw, mean, std, _origins(), T, T, S, LAG)
    assert torch.equal(x, x_week) and torch.equal(y, y_week) and torch.equal(slot, slot_week)
    assert x.shape == (4, T, N) and y.shape == (4, T, N)
    assert week.shape == x.shape and lagged.shape == y.shape


def test_model_batch_gives_a_plain_arm_the_plain_batch():
    raw = planted()
    mean, std = float(raw.mean()), float(raw.std())

    class Plain:
        pass

    x, y, slot, extra = util.model_batch(Plain(), raw, mean, std, _origins(3), T, T, S)
    assert extra == {}, extra
    assert x.shape == (3, T, N) and y.shape == (3, T, N) and slot.shape == (3,)

    class Week:
        wants_week = True
        wants_lagged = True

    x, y, slot, extra = util.model_batch(Week(), raw, mean, std, _origins(3), T, T, S)
    assert set(extra) == {"x_week", "lagged"}, extra
    assert extra["x_week"].shape == x.shape and extra["lagged"].shape == y.shape
    print(f"[batches] plain {tuple(x.shape)} | week {tuple(extra['x_week'].shape)}")
