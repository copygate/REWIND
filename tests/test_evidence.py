"""What the evidence measures: an exact repeat, a near repeat, and an ordinary window are told apart."""
import numpy as np
import torch
from conftest import LAG, N, S, T, planted_array, show

from utils.util import chronological_splits, make_batch_week_lagged
from module.REWIND import RepeatEvidence


def test_exact_and_near_repeats_are_told_apart():
    raw = planted_array()
    splits = chronological_splits(len(raw), input_length=T, forecast_horizon=T)
    training_steps = np.unique(np.asarray(splits["train"]["step"]) + T)
    flow_mean, flow_std = float(raw[training_steps].mean()), float(raw[training_steps].std())
    evidence = RepeatEvidence(N, lag_steps=LAG)
    evidence.fit(raw, splits, T, lag_steps=LAG, flow_mean=flow_mean, flow_std=flow_std)
    origin = int(splits["val"]["step"][0]) + T
    inputs, week_earlier_window, _, _, _ = make_batch_week_lagged(raw, flow_mean, flow_std, [origin], T, T, S, LAG)
    features = evidence(inputs, week_earlier_window, torch.as_tensor([origin]))[0]
    feature_index = {name: k for k, name in enumerate(RepeatEvidence.FEATURES)}
    show("exact repeat", exact=float(features[0, feature_index["exact"]]), match_frac=float(features[0, feature_index["match_frac"]]),
         mean_abs_dev=float(features[0, feature_index["mean_abs_dev"]]))
    show("ordinary", exact=float(features[3, feature_index["exact"]]), match_frac=float(features[3, feature_index["match_frac"]]))
    assert float(features[0, feature_index["exact"]]) == 1.0 and float(features[0, feature_index["mean_abs_dev"]]) == 0.0
    assert float(features[3, feature_index["exact"]]) == 0.0 and float(features[3, feature_index["match_frac"]]) < 0.5

    near_repeat = raw.copy()
    near_repeat[origin - 3, 0] += 25.0                    # one of the twelve steps off: the rule goes blind, the evidence does not
    inputs, week_earlier_window, _, _, _ = make_batch_week_lagged(near_repeat, flow_mean, flow_std, [origin], T, T, S, LAG)
    features = evidence(inputs, week_earlier_window, torch.as_tensor([origin]))[0]
    show("near repeat", exact=float(features[0, feature_index["exact"]]), match_frac=float(features[0, feature_index["match_frac"]]),
         mean_abs_dev=float(features[0, feature_index["mean_abs_dev"]]))
    assert float(features[0, feature_index["exact"]]) == 0.0
    assert 0.0 < float(features[0, feature_index["match_frac"]]) < 1.0
    assert float(features[0, feature_index["mean_abs_dev"]]) > 0.0
