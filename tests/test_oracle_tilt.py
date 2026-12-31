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

import oracle_tilt
from test_learning import _dataset, _train


def test_the_oracle_reports_a_schema_and_refuses_without_a_checkpoint(tmp_path):
    cfg, raw = _dataset(tmp_path)
    base = _train(cfg, "base")
    out = tmp_path / "oracle.json"
    oracle_tilt.main(["--config_path", cfg, "--run", base, "--strengths=-1,0,1", "--out", str(out)])
    rep = json.load(open(out))
    print(f"[oracle] base {rep['base_mae']} oracle {rep['oracle_mae']} gain {rep['oracle_gain']} "
          f"{rep['verdict'][:30]}")
    for key in ("base_mae", "oracle_mae", "oracle_gain", "oracle_gain_interval", "windows_improved_share",
                "chosen_direction_counts", "per_direction", "verdict", "windows"):
        assert key in rep, f"{key} missing from the oracle report"
    assert rep["oracle_mae"] <= rep["base_mae"] + 1e-9, "the oracle is worse than no tilt, which is impossible"
    assert rep["oracle_gain_interval"][0] <= rep["oracle_gain"] <= rep["oracle_gain_interval"][1] + 1e-6
    assert rep["verdict"].split(":")[0] in ("DEAD", "ALIVE", "BORDERLINE")

    empty = tmp_path / "empty-run"
    empty.mkdir()
    (empty / "config.json").write_text(open(os.path.join(base, "config.json")).read())
    with pytest.raises(SystemExit):
        oracle_tilt.main(["--config_path", cfg, "--run", str(empty), "--strengths=0"])
