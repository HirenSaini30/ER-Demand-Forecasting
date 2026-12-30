"""Fit every model on 2014-01-01 .. 2016-12-31, export to artifacts/<model>/, reload and verify.

Seed 0 everywhere. The LSTM is reproducible on the same device, not bit-identical across devices.
Usage: uv run python scripts/train.py [model ...]
"""
from __future__ import annotations

import platform
import shutil
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from erdf import serving  # noqa: E402
from erdf.data import load_hourly  # noqa: E402
from erdf.models import MODELS, make_model  # noqa: E402
from erdf.targets import HOURS, WINDOWS, fit_frame  # noqa: E402
from erdf.utils import device  # noqa: E402

CHECK_ORIGINS = pd.DatetimeIndex(["2017-01-01 00:00", "2017-03-12 01:00", "2017-10-09 09:00"])


def verify(name: str, fresh, data: pd.DataFrame, artifacts: Path) -> None:
    """Reloaded artifact through the serving path == freshly fitted model through the batch path."""
    loaded = serving.load(name, artifacts)
    for o in CHECK_ORIGINS:
        hourly = loaded.forecast_hourly(data, o)
        windows = loaded.forecast_windows(data, o)
        want_h = [fresh.predict(data, pd.DatetimeIndex([o + pd.Timedelta(hours=h)]), h).iloc[0] for h in HOURS]
        want_w = [fresh.predict_window(data, pd.DatetimeIndex([o]), w).iloc[0] for w in WINDOWS]
        for got, want in ((hourly, want_h), (windows, want_w)):
            want = pd.DataFrame(want)
            # rtol: the LSTM may be fitted on MPS / CUDA and served on CPU (float32)
            np.testing.assert_allclose(got[want.columns], want, rtol=1e-5, err_msg=f"{name} at {o}")


def main(names: list[str], artifacts: Path = serving.ARTIFACTS) -> None:
    data = load_hourly()
    train = fit_frame(data, "test")  # 2014-01-01 .. 2016-12-31
    meta = {"device": device(), "python": platform.python_version(),
            "versions": {p: version(p) for p in ("numpy", "pandas", "scikit-learn", "statsmodels", "torch",
                                                 "xgboost")}}
    start = time.perf_counter()
    for name in names:
        t0 = time.perf_counter()
        model = make_model(name).fit(train)
        fit_s = time.perf_counter() - t0
        shutil.rmtree(artifacts / name, ignore_errors=True)  # regenerated from scratch
        path = serving.save(model, artifacts, train, meta)
        verify(name, model, data, artifacts)
        size = sum(p.stat().st_size for p in path.iterdir())
        print(f"{name:15s} fit {fit_s:6.1f} s  {size:>10,d} bytes  {len(list(path.iterdir()))} files  reload verified")
    print(f"total {time.perf_counter() - start:.1f} s on device {meta['device']}")


if __name__ == "__main__":
    main(sys.argv[1:] or list(MODELS))
