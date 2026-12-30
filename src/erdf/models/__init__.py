"""Model registry. ``make_model(name)`` returns an unfitted model with the validated default configuration."""
from __future__ import annotations

from erdf.models.base import Model
from erdf.models.baselines import HourOfWeekMean, OffsetGLM, PoissonGLM, ProfileLevel, SeasonalNaive
from erdf.models.gbm import XGBoostForecaster
from erdf.models.lstm import LSTMForecaster
from erdf.models.negbin import NegBinGLM
from erdf.models.sarima import SARIMA

MODELS: dict[str, type[Model]] = {m.name: m for m in (
    SeasonalNaive, HourOfWeekMean, ProfileLevel, OffsetGLM, PoissonGLM, NegBinGLM, SARIMA, XGBoostForecaster,
    LSTMForecaster)}


def make_model(name: str, **config) -> Model:
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {tuple(MODELS)}")
    return MODELS[name](**config)
