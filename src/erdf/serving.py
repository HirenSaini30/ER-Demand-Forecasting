"""Save, load and serve fitted models. Research-informed prototype, not clinically validated.

Nothing is refitted on load. A forecast at origin o is built from a frame holding only ``data`` rows at or before
o (NaN afterwards), so no later observation can reach a model. The artifacts are fitted on 2014-2016: origins
inside ``manifest['fit_range']`` are in-sample and must not be presented as forecast skill.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from erdf.models import MODELS, Model, make_model
from erdf.targets import HOURS, WINDOWS

ARTIFACTS = Path(__file__).resolve().parents[2] / "artifacts"
DEFAULT_MODEL = "profile_level"  # best cumulative-window MAE on 2016 validation; XGBoost is the main ML alternative
_H = pd.Timedelta(hours=1)


def save(model: Model, artifacts_dir: Path, train: pd.DataFrame, extra: dict | None = None) -> Path:
    """Write ``artifacts_dir/<model.name>/``. ``train`` is the frame the model was fitted on."""
    path = Path(artifacts_dir) / model.name
    model.save(path)
    manifest = {
        "model": model.name,
        "config": model.config,
        "fit_range": [str(train.index[0]), str(train.index[-1])],
        "n_observed_hours": int(train["y"].notna().sum()),
        "horizons": list(HOURS),
        "windows": list(WINDOWS),
        **(extra or {}),
    }
    (path / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))
    return path


class ServingModel:
    """A loaded artifact: ``name``, fitted ``model``, ``manifest``."""

    def __init__(self, model: Model, manifest: dict):
        self.name, self.model, self.manifest = model.name, model, manifest

    def _frame(self, data: pd.DataFrame, origin: pd.Timestamp | str, ahead: int) -> tuple[pd.DataFrame, pd.Timestamp]:
        origin = pd.Timestamp(origin)
        if origin.tzinfo is not None or origin != origin.floor("h"):
            raise ValueError("origin must be a naive local timestamp on the hour")
        start = self.model.history_start(origin, data.index[0])
        if data.index[0] > start or data.index[-1] < origin:
            raise ValueError(f"data must cover {start} .. {origin}")
        index = pd.date_range(start, origin + ahead * _H, freq="h")
        return data.loc[start:origin, ["y"]].reindex(index), origin

    def forecast_hourly(self, data: pd.DataFrame, origin: pd.Timestamp | str,
                        horizons: tuple[int, ...] = HOURS) -> pd.DataFrame:
        """One row per horizon: horizon, target_time (= origin + h), mean, lo80, hi80, lo95, hi95."""
        if not horizons or any(h not in HOURS for h in horizons):
            raise ValueError(f"horizons must be a non-empty subset of {HOURS}")
        frame, origin = self._frame(data, origin, max(horizons))
        rows = [{"horizon": h, "target_time": origin + h * _H,
                 **self.model.predict(frame, pd.DatetimeIndex([origin + h * _H]), h).iloc[0].to_dict()}
                for h in horizons]
        return pd.DataFrame(rows)

    def forecast_windows(self, data: pd.DataFrame, origin: pd.Timestamp | str,
                         windows: tuple[int, ...] = WINDOWS) -> pd.DataFrame:
        """One row per window: window, start (= origin + 1h), end (= origin + W h), mean, lo80 .. hi95."""
        if not windows or any(w not in WINDOWS for w in windows):
            raise ValueError(f"windows must be a non-empty subset of {WINDOWS}")
        frame, origin = self._frame(data, origin, max(windows))
        o = pd.DatetimeIndex([origin])
        rows = [{"window": w, "start": origin + _H, "end": origin + w * _H,
                 **self.model.predict_window(frame, o, w).iloc[0].to_dict()} for w in windows]
        return pd.DataFrame(rows)


def load(name: str = DEFAULT_MODEL, artifacts_dir: Path = ARTIFACTS) -> ServingModel:
    """Load ``artifacts_dir/<name>``; FileNotFoundError if it has not been trained."""
    if name not in MODELS:  # also keeps ``name`` from escaping the artifacts directory
        raise ValueError(f"unknown model {name!r}; choose from {tuple(MODELS)}")
    path = Path(artifacts_dir) / name
    manifest = json.loads((path / "manifest.json").read_text())
    return ServingModel(make_model(name, **manifest["config"]).load(path), manifest)
