"""The oracle runs, and it refuses to run without a trained model.

The oracle is a screen, not a mechanism: it applies a grid of tilts to a trained backbone's temporal graph with the
target in hand, and reports the best gain any tilt of that shape could have achieved. These tests check the harness
(schema, arithmetic, determinism, the refusal), not the number: the fixture is a one-epoch model on synthetic data, so
its gain is meaningless by construction and is not asserted.
"""
import json
import os

import pytest
import torch

from utils import oracle_tilt
from test_learning import synthetic_dataset, train_arm


def test_the_oracle_reports_a_schema_and_refuses_without_a_checkpoint(tmp_path):
    config_path, array = synthetic_dataset(tmp_path)
    base_run = train_arm(config_path, "base")
    out_path = tmp_path / "oracle.json"
    oracle_tilt.main(["--config_path", config_path, "--run", base_run, "--strengths=-1,0,1", "--out", str(out_path)])
    report_body = json.load(open(out_path))
    print(f"[oracle] base {report_body['base_mae']} oracle {report_body['oracle_mae']} gain {report_body['oracle_gain']} "
          f"{report_body['verdict'][:30]}")
    for required_key in ("base_mae", "oracle_mae", "oracle_gain", "oracle_gain_interval", "windows_improved_share",
                "chosen_direction_counts", "per_direction", "verdict", "windows"):
        assert required_key in report_body, f"{required_key} missing from the oracle report"
    assert report_body["oracle_mae"] <= report_body["base_mae"] + 1e-9, "the oracle is worse than no tilt, which is impossible"
    assert report_body["oracle_gain_interval"][0] <= report_body["oracle_gain"] <= report_body["oracle_gain_interval"][1] + 1e-6
    assert report_body["verdict"].split(":")[0] in ("DEAD", "ALIVE", "BORDERLINE")

    empty_run = tmp_path / "empty-run"
    empty_run.mkdir()
    (empty_run / "config.json").write_text(open(os.path.join(base_run, "config.json")).read())
    with pytest.raises(SystemExit):
        oracle_tilt.main(["--config_path", config_path, "--run", str(empty_run), "--strengths=0"])
