"""A finished run's report must reproduce that run's own metrics.

This is the test whose absence let nine green tests sit next to a falsifier that returned a wrong verdict. The failure
it catches is specific: `report.py` used to rebuild the arm from its checkpoint and score it, and the gate's schedule
(`_epoch`) is not in a state dict, so a rebuilt arm sat at epoch 0 with its weight masked to zero and the report scored
the bare backbone of a model that had been trained with the gate open. On the fixture that read 43.36 against the run's
own 7.59, with `mean_weight 0.0` against a saved mean of 0.7158, and printed a DEAD verdict about a model that beat the
backbone.

The fix is that the report reads the run's saved predictions rather than rebuilding anything: then the report is a
function of an artefact, and this test is a comparison of two numbers that came from the same file.
"""
import json
import os

import numpy as np

from utils import report as report_module
from test_learning import synthetic_dataset, train_arm


def test_the_report_reproduces_the_run_it_scores(tmp_path):
    config_path, array = synthetic_dataset(tmp_path)
    base_run = train_arm(config_path, "base")
    arm_run = train_arm(config_path, "rewind")
    blind_run = train_arm(config_path, "rewind_blind")

    out_path = tmp_path / "report.json"
    report_module.main(["--config_path", config_path, "--arm-run", arm_run, "--base-run", base_run, "--blind-run", blind_run,
                        "--out", str(out_path)])
    report_body = json.load(open(out_path))
    recorded_metrics = json.load(open(os.path.join(arm_run, "metrics.json")))
    saved_predictions = np.load(os.path.join(arm_run, "preds_best.npz"))

    # the number the report attributes to the arm, on all cells, is the number the run recorded
    overall_comparison = next(c for c in report_body["comparisons"] if c["name"].startswith("all cells: REWIND - base"))
    assert abs(overall_comparison["mae_b"] - recorded_metrics["test_at_best"]["mae"]) < 1e-3, (
        f"the report scores the arm at {overall_comparison['mae_b']} but the run recorded {recorded_metrics['test_at_best']['mae']}")

    # and the gate it reports is the gate the run saved, not a rebuilt arm with the schedule reset
    assert report_body["gate"]["mean_weight"] == round(float(saved_predictions["weight"].mean()), 4), (
        f"report mean weight {report_body['gate']['mean_weight']} vs saved {float(saved_predictions['weight'].mean()):.4f}")

    print(f"[report] arm {overall_comparison['mae_b']} vs metrics {recorded_metrics['test_at_best']['mae']} | "
          f"gate mean {report_body['gate']['mean_weight']} | verdict {report_body['verdict']['overall'][:40]}")
