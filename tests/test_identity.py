"""The arm is the backbone at epoch 0, bit for bit.

This is the test a reviewer looks for first: it is what makes every later difference attributable to learning rather
than to a structural change. It fails if anything in the gate starts open, if the blend is applied with a non-zero
weight at initialisation, or if the arm's forward path diverges from the backbone's for any other reason.
"""
import numpy as np
import torch
from conftest import LAG, N, S, T, planted_array, show, topology

from module.REWIND import REWIND
from module.DSTFGCN import DSTFGCN, BackboneConfig


def tiny_backbone(sensor_count=N, feature_width=8, layer_count=1, slot_count=S):
    return DSTFGCN(BackboneConfig(node_count=sensor_count, input_length=T, forecast_horizon=T, feature_width=feature_width, layer_count=layer_count, slot_count=slot_count,
                                  input_channels=1, diffusion_orders=1))


def prepared_splits(raw):
    from utils.util import chronological_splits
    splits = chronological_splits(len(raw), input_length=T, forecast_horizon=T)
    training_steps = np.unique(np.asarray(splits["train"]["step"]) + T)
    return splits, float(raw[training_steps].mean()), float(raw[training_steps].std())


def test_the_arm_is_the_backbone_at_epoch_zero():
    torch.manual_seed(0)
    raw = planted_array()
    splits, flow_mean, flow_std = prepared_splits(raw)
    backbone = tiny_backbone()
    arm = REWIND(backbone, slot_count=S, lag_steps=LAG)
    arm.prepare(raw, splits, flow_mean, flow_std, T, S)
    arm.eval(); backbone.eval()
    from utils.util import make_batch_week_lagged
    origins = np.asarray(splits["val"]["step"])[:4] + T
    inputs, week_earlier_window, lagged_values, targets, slots = make_batch_week_lagged(raw, flow_mean, flow_std, origins, T, T, S, LAG)
    with torch.no_grad():
        arm_forecast = arm(inputs, slot=slots, adjacency=topology(), x_week=week_earlier_window, lagged=lagged_values, origins=torch.as_tensor(origins))
        backbone_forecast = backbone(inputs, slot=slots, adjacency=topology())
    show("identity at epoch 0", identical=bool(torch.equal(arm_forecast, backbone_forecast)), max_weight=float(arm.last_diagnostics["weight"].abs().max()))
    assert torch.equal(arm_forecast, backbone_forecast), "the arm is not the backbone at initialisation"
    assert float(arm.last_diagnostics["weight"].abs().max()) == 0.0, "the gate is not exactly shut at initialisation"
