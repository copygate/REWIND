"""The four places where the mathematics and the code were not the same object.

Each test fails on the tree as it stood at 097bc93 and passes after the fixes in this patch:

1. the ridge term reached the loss but not the gradient, because the weight it read was detached;
2. the batch builders' guard was short by input_length, so an origin inside the lag window passed it and numpy read
   the tail of the array (the future) without an error;
3. the warmup made "the gate is still shut" true by construction, so the epoch-six kill rule could not fail;
4. the causality argument needs h <= lag for every horizon, and nothing checked it.
"""
import numpy as np
import torch
import pytest
from conftest import LAG, N, S, T, planted_array

from module.REWIND import REWIND
from module.DSTFGCN import DSTFGCN, BackboneConfig
from utils.util import chronological_splits, make_batch_week_lagged


def build(mode="arm", **kwargs):
    torch.manual_seed(0)
    raw = planted_array()
    splits = chronological_splits(len(raw), input_length=T, forecast_horizon=T)
    training = np.unique(np.asarray(splits["train"]["step"]) + T)
    flow_mean, flow_std = float(raw[training].mean()), float(raw[training].std())
    backbone = DSTFGCN(BackboneConfig(node_count=N, input_length=T, forecast_horizon=T, feature_width=8, layer_count=1,
                                      slot_count=S, input_channels=1, diffusion_orders=1))
    arm = REWIND(backbone, slot_count=S, lag_steps=LAG, mode=mode, **kwargs)
    arm.prepare(raw, splits, flow_mean, flow_std, T, S)
    origins = np.asarray(splits["val"]["step"])[:3] + T
    inputs, week, lagged, targets, slots = make_batch_week_lagged(raw, flow_mean, flow_std, origins, T, T, S, LAG)
    return arm, inputs, week, lagged, targets, slots, origins, flow_std


def test_the_ridge_reaches_the_gradient():
    """With the weight detached the ridge changed the printed loss and nothing else."""
    grads = {}
    for ridge in (0.0, 0.5):
        arm, inputs, week, lagged, targets, slots, origins, _ = build(ridge_weight=ridge, decision_loss_weight=0.0)
        with torch.no_grad():
            arm.gate_head.readout_bias.fill_(1.0)                      # open the gate so w != 0
        out = arm(inputs, slot=slots, adjacency=torch.eye(N), x_week=week, lagged=lagged, origins=torch.as_tensor(origins))
        loss = arm.loss(out, targets)
        arm.zero_grad(); loss.backward()
        grads[ridge] = arm.gate_head.readout_weights.grad.clone()
    assert not torch.equal(grads[0.0], grads[0.5]), "the ridge is still detached: it adds a constant to the loss and nothing to the gradient"


def test_the_warmup_weight_is_reported_unscaled():
    """During the warmup the blend weight is zero by construction; the unscaled one is what the gate learned."""
    arm, inputs, week, lagged, targets, slots, origins, _ = build(warmup_epochs=7, ramp_epochs=6, decision_loss_weight=1.0)
    with torch.no_grad():
        arm.gate_head.readout_bias.fill_(2.0)
    arm.set_epoch(0)
    arm(inputs, slot=slots, adjacency=torch.eye(N), x_week=week, lagged=lagged, origins=torch.as_tensor(origins))
    assert float(arm.last_diagnostics["weight"].abs().max()) == 0.0
    assert float(arm.last_diagnostics["weight_unscaled_abs_mean"]) > 0.5, "the epoch-six check has nothing to read"


def test_a_window_inside_the_lag_is_refused():
    """origin - input_length - lag < 0 wraps to the end of the array, which is the future."""
    raw = planted_array()
    flow_mean, flow_std = float(raw.mean()), float(raw.std())
    for origin in (LAG, LAG + T - 1):
        with pytest.raises(IndexError):
            make_batch_week_lagged(raw, flow_mean, flow_std, np.asarray([origin]), T, T, S, LAG)
    # the first origin that is legal still works
    make_batch_week_lagged(raw, flow_mean, flow_std, np.asarray([LAG + T]), T, T, S, LAG)


def test_a_horizon_longer_than_the_lag_is_refused():
    """The causality argument needs h <= lag for every h; the constructor now says so."""
    backbone = DSTFGCN(BackboneConfig(node_count=N, input_length=T, forecast_horizon=T, feature_width=8, layer_count=1,
                                      slot_count=S, input_channels=1, diffusion_orders=1))
    with pytest.raises(ValueError):
        REWIND(backbone, slot_count=S, lag_steps=T - 1)
