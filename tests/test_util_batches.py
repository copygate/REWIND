"""Every batch builder in util runs, and an arm that asks for nothing extra gets exactly the plain batch.

The latent bug this guards: `model_batch` dispatched to a `make_batch` that did not exist, so the path every plain arm
takes raised NameError the first time anything called it. Nothing called it, so the suite stayed green and the module
shipped a public function that could not run. A test that calls it is cheaper than finding out from a run.
"""
import numpy as np
import torch
from conftest import LAG, N, S, T, planted_array

from utils import util


def window_origins(window_count=4):
    return np.arange(LAG + T, LAG + T + window_count)


def test_the_plain_batch_is_the_week_batch_without_the_extra_arrays():
    array = planted_array()
    flow_mean, flow_std = float(array.mean()), float(array.std())
    inputs, targets, slots = util.make_batch(array, flow_mean, flow_std, window_origins(), T, T, S)
    week_inputs, week_earlier_window, lagged_values, week_targets, week_slots = util.make_batch_week_lagged(array, flow_mean, flow_std, window_origins(), T, T, S, LAG)
    assert torch.equal(inputs, week_inputs) and torch.equal(targets, week_targets) and torch.equal(slots, week_slots)
    assert inputs.shape == (4, T, N) and targets.shape == (4, T, N)
    assert week_earlier_window.shape == inputs.shape and lagged_values.shape == targets.shape


def test_model_batch_gives_a_plain_arm_the_plain_batch():
    array = planted_array()
    flow_mean, flow_std = float(array.mean()), float(array.std())

    class Plain:
        pass

    inputs, targets, slots, extra_inputs = util.model_batch(Plain(), array, flow_mean, flow_std, window_origins(3), T, T, S)
    assert extra_inputs == {}, extra_inputs
    assert inputs.shape == (3, T, N) and targets.shape == (3, T, N) and slots.shape == (3,)

    class Week:
        wants_week = True
        wants_lagged = True

    inputs, targets, slots, extra_inputs = util.model_batch(Week(), array, flow_mean, flow_std, window_origins(3), T, T, S)
    assert set(extra_inputs) == {"x_week", "lagged"}, extra_inputs
    assert extra_inputs["x_week"].shape == inputs.shape and extra_inputs["lagged"].shape == targets.shape
    print(f"[batches] plain {tuple(inputs.shape)} | week {tuple(extra_inputs['x_week'].shape)}")
