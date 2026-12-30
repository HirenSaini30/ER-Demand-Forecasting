"""Regression evaluation: R², baseline selection, identical target sets and the saved prediction schema."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from erdf.evaluate import point_metrics  # noqa: E402
from evaluate_regression import (PRED, SCHEMA, TIME_COL, block_bootstrap, pred_path, save_predictions,  # noqa: E402
                                 select_baselines)


def test_r2_known_answer():
    y = [1.0, 2.0, 3.0, 4.0]  # SST about the evaluation mean 2.5 is 5
    assert point_metrics(y, y)["r2"] == 1.0
    assert point_metrics(y, [2.5] * 4)["r2"] == 0.0
    assert point_metrics(y, [1.0, 2.0, 3.0, 5.0])["r2"] == pytest.approx(1 - 1 / 5)


def test_baseline_chosen_on_validation_only():
    rows = [("val", "seasonal_naive", 2.0), ("val", "how_mean", 1.0), ("val", "profile_level", 0.1),
            ("test", "seasonal_naive", 0.5), ("test", "how_mean", 3.0)]
    t = pd.DataFrame(rows, columns=["split", "model", "mae"]).assign(kind="hour", k=1)
    assert select_baselines(t) == {("hour", 1): "how_mean"}


def test_bootstrap_of_constant_and_paired_difference():
    times = pd.date_range("2016-01-01", periods=2000, freq="h")
    values = np.column_stack([np.full(2000, 1.0), np.full(2000, 1.5)])
    boot = block_bootstrap(times, values, 168, "val", n_boot=50)
    np.testing.assert_allclose(boot, [[1.0, 1.5]] * 50)


def test_saved_schema_and_identical_targets(real_data, tiny_models, tmp_path):
    _, models = tiny_models
    for name in ("seasonal_naive", "profile_level"):
        save_predictions(models[name], real_data, "val", root=tmp_path, fit=False)
    for kind in ("hour", "window"):
        a, b = (pd.read_parquet(pred_path("val", n, kind, 0, tmp_path)) for n in ("seasonal_naive", "profile_level"))
        assert list(a.columns) == [TIME_COL[kind], *SCHEMA]
        pd.testing.assert_frame_equal(a[[TIME_COL[kind], "k", "y"]], b[[TIME_COL[kind], "k", "y"]])


@pytest.mark.skipif(not PRED.exists(), reason="run scripts/evaluate_regression.py first")
def test_saved_runs_share_targets():
    for split in ("val", "test"):
        for kind in ("hour", "window"):
            files = sorted((PRED / split).glob(f"*_{kind}_seed*.parquet"))
            assert len(files) == 7 + 2 * 5  # seven deterministic models, two with five seeds
            ref = pd.read_parquet(files[0])
            for f in files[1:]:
                d = pd.read_parquet(f)
                assert list(d.columns) == [TIME_COL[kind], *SCHEMA]
                pd.testing.assert_frame_equal(d[[TIME_COL[kind], "k", "y"]], ref[[TIME_COL[kind], "k", "y"]])
