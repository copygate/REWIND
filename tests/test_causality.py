"""Nothing at or after the forecast origin may change a feature, a weight or a forecast."""
import numpy as np
import torch
from conftest import LAG, N, S, T, planted_array, show, topology

from utils.util import make_batch_week_lagged
from module.REWIND import REWIND
from module.DSTFGCN import DSTFGCN, BackboneConfig


def test_the_future_is_not_read():
    raw = planted_array()
    from utils.util import chronological_splits
    splits = chronological_splits(len(raw), input_length=T, forecast_horizon=T)
    training_steps = np.unique(np.asarray(splits["train"]["step"]) + T)
    flow_mean, flow_std = float(raw[training_steps].mean()), float(raw[training_steps].std())
    backbone = DSTFGCN(BackboneConfig(node_count=N, input_length=T, forecast_horizon=T, feature_width=8, layer_count=1, slot_count=S,
                                  input_channels=1, diffusion_orders=1))
    arm = REWIND(backbone, slot_count=S, lag_steps=LAG)
    arm.prepare(raw, splits, flow_mean, flow_std, T, S)
    arm.eval()
    generator = np.random.default_rng(7)
    all_unchanged = True
    for origin in (np.asarray(splits["val"]["step"])[:3] + T):
        spoiled_array = raw.copy()
        spoiled_array[int(origin):] = generator.random((len(spoiled_array) - int(origin), spoiled_array.shape[1])) * 1e6
        outputs = []
        for array in (raw, spoiled_array):
            inputs, week_earlier_window, lagged_values, targets, slots = make_batch_week_lagged(array, flow_mean, flow_std, [origin], T, T, S, LAG)
            with torch.no_grad():
                features = arm.repeat_evidence(inputs, week_earlier_window, torch.as_tensor([origin]))
                forecast = arm(inputs, slot=slots, adjacency=topology(), x_week=week_earlier_window, lagged=lagged_values, origins=torch.as_tensor([origin]))
            outputs.append((features, forecast))
        unchanged = bool(torch.equal(outputs[0][0], outputs[1][0])) and bool(torch.equal(outputs[0][1], outputs[1][1]))
        all_unchanged &= unchanged
        show("future destroyed", origin=int(origin), unchanged=unchanged)
    assert all_unchanged, "a feature or a forecast read the future"
