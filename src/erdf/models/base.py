"""Shared fit / save / load plumbing. Artifacts are JSON (plus booster JSON or a torch state_dict); never pickle."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from erdf.models.window_dispersion import estimate_window_dispersion


class Model:
    """Subclasses set ``name`` and ``config`` (constructor kwargs, JSON-safe) and implement ``_fit``, ``_save``,
    ``_load``, ``predict`` and ``predict_window``.

    ``window_dispersion``: "train" = estimate phi_W on training residuals during ``fit``; None = Poisson window
    sums; a {W: phi_W} dict = fixed. The fitted value is ``self.phi``."""

    name: str
    config: dict
    point_type = "mean"  # what ``mean`` is (conditional mean / naive forecast), not a median
    window_dispersion: str | dict[int, float] | None = None
    phi: dict[int, float] | None = None

    def history_start(self, origin: pd.Timestamp, data_start: pd.Timestamp) -> pd.Timestamp:
        """First row serving must pass in to forecast at ``origin``; 1000 h covers every look-back."""
        return origin - pd.Timedelta(hours=999)

    def fit(self, train: pd.DataFrame) -> Model:
        wd = self.window_dispersion
        self.phi = estimate_window_dispersion(self, train) if wd == "train" else wd
        self._fit(train)
        return self

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        state = {"phi": self.phi, **self._save(path)}
        (path / "state.json").write_text(json.dumps(state, sort_keys=True))

    def load(self, path: Path) -> Model:
        state = json.loads((path / "state.json").read_text())
        phi = state.pop("phi")
        self.phi = None if phi is None else {int(w): v for w, v in phi.items()}
        self._load(state, path)
        return self
