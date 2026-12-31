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

import report as report_module
from test_learning import _dataset, _train


def test_the_report_reproduces_the_run_it_scores(tmp_path):
    cfg, raw = _dataset(tmp_path)
    base = _train(cfg, "base")
    arm = _train(cfg, "rewind")
    blind = _train(cfg, "rewind_blind")

    out = tmp_path / "report.json"
    report_module.main(["--config_path", cfg, "--arm-run", arm, "--base-run", base, "--blind-run", blind,
                        "--out", str(out)])
    rep = json.load(open(out))
    metrics = json.load(open(os.path.join(arm, "metrics.json")))
    saved = np.load(os.path.join(arm, "preds_best.npz"))

    # the number the report attributes to the arm, on all cells, is the number the run recorded
    overall = next(c for c in rep["comparisons"] if c["name"].startswith("all cells: REWIND - base"))
    assert abs(overall["mae_b"] - metrics["test_at_best"]["mae"]) < 1e-3, (
        f"the report scores the arm at {overall['mae_b']} but the run recorded {metrics['test_at_best']['mae']}")

    # and the gate it reports is the gate the run saved, not a rebuilt arm with the schedule reset
    assert rep["gate"]["mean_weight"] == round(float(saved["weight"].mean()), 4), (
        f"report mean weight {rep['gate']['mean_weight']} vs saved {float(saved['weight'].mean()):.4f}")

    print(f"[report] arm {overall['mae_b']} vs metrics {metrics['test_at_best']['mae']} | "
          f"gate mean {rep['gate']['mean_weight']} | verdict {rep['verdict']['overall'][:40]}")
