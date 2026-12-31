"""The falsifier's arithmetic, on synthetic error arrays where the right answer is known by construction."""
import numpy as np

from utils import util as metrics
from utils.report import compare_on_mask, distinct_sensor_columns, rule_masks


def block_index(window_count):
    return np.arange(window_count) // 8


def test_compare_signs_and_interval():
    targets = np.full((40, 3, 2), 100.0)
    perfect_predictions = np.full_like(targets, 100.0)          # exact: zero error
    offset_predictions = np.full_like(targets, 110.0)           # ten off everywhere
    cell_mask = np.ones_like(targets, bool)
    comparison = compare_on_mask("b - a", np.abs(offset_predictions - targets), np.abs(perfect_predictions - targets), cell_mask, block_index(40), bootstrap_reps=200)
    assert comparison["change"] == -10.0 and comparison["hi"] < 0, comparison
    second_comparison = compare_on_mask("b - a", np.abs(perfect_predictions - targets), np.abs(offset_predictions - targets), cell_mask, block_index(40), bootstrap_reps=200)
    assert second_comparison["change"] == 10.0 and second_comparison["lo"] > 0, second_comparison


def test_rule_masks_fire_only_on_an_exact_twelve_step_repeat():
    lag, seq_x, horizon = 24, 12, 12
    series_length = lag + seq_x + horizon + 40
    origin = lag + seq_x + 5                              # the origin every assertion below is about
    array = np.zeros((series_length, 3))
    array[:, 0] = np.arange(series_length) + 100.0
    for step_index in range(lag, series_length):                       # sensor 0: an exact repeat at the lag, explicitly
        array[step_index, 0] = array[step_index - lag, 0]
    array[:, 1] = np.arange(series_length) + 200.0                 # sensor 1: no repetition
    array[:, 2] = array[:, 0]
    array[origin - 3, 2] += 7.0                             # sensor 2: one step INSIDE the window off, so the rule is blind
    origins = np.array([origin])
    exact_match, match_fraction, lagged_values = rule_masks(array, origins, input_length=seq_x, lag_steps=lag, forecast_horizon=horizon)
    assert exact_match[0, 0] and not exact_match[0, 1] and not exact_match[0, 2], exact_match
    assert match_fraction[0, 2] < 1.0
    assert np.allclose(lagged_values[0, :, 0], array[origins[0] + np.arange(horizon) - lag, 0])


def test_distinct_columns_keeps_one_of_each_duplicate():
    array = np.zeros((10, 4))
    array[:, 0] = np.arange(10)
    array[:, 1] = np.arange(10) + 1
    array[:, 2] = array[:, 0]
    array[:, 3] = array[:, 1]
    kept_columns = distinct_sensor_columns(array)
    assert list(kept_columns) == [0, 1], kept_columns
