"""LSTM (PyTorch), multi-output: one network maps the last L = 168 hours to means for o+1 .. o+24.

Origin o = last observed hour; only rows <= o are read. Input (B, 168, 7): y / s, missing-mask, sin/cos hour,
sin/cos day of week, US-holiday flag. Scaling (DeepAR-style mean scaling): s = nanmean of the window + 1
(``level_eps``), so the network never sees absolute volume. Loss: Poisson NLL on the scaled targets with missing
targets masked (a quasi-likelihood). Early stopping on the last ``holdout_weeks`` of the training frame; the
best-epoch weights are kept (no refit). A window is the sum of outputs 1..W.

Intervals: Poisson for single hours, NB with phi_W for windows.
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.lib.stride_tricks import sliding_window_view

from erdf.features import holiday_flags
from erdf.models.baselines import _SumOfHours
from erdf.models.gbm import level_scale
from erdf.utils import device as default_device
from erdf.utils import set_seed

L, HORIZON_OUT, N_FEAT = 168, 24, 7


def _calendar(idx: pd.DatetimeIndex) -> np.ndarray:
    """(T, 5) float32: sin/cos hour, sin/cos day of week, holiday flag."""
    hr, dw = 2 * np.pi * idx.hour.to_numpy() / 24, 2 * np.pi * idx.day_of_week.to_numpy() / 7
    flag = holiday_flags(idx).astype(float)
    return np.stack([np.sin(hr), np.cos(hr), np.sin(dw), np.cos(dw), flag], axis=1).astype(np.float32)


def _windows(y: np.ndarray, cal: np.ndarray, ends: np.ndarray, level_eps: float = 1.0,
             level_floor: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Inputs (N, L, 7) and scales (N,) for windows covering positions ends-L+1 .. ends (padding allowed)."""
    pad = L - 1
    yp = np.concatenate([np.full(pad, np.nan), y])
    cp = np.concatenate([np.zeros((pad, cal.shape[1]), np.float32), cal])
    wy = sliding_window_view(yp, L)[ends]  # (N, L); the window ending at e starts at padded index e
    wc = sliding_window_view(cp, L, axis=0)[ends].transpose(0, 2, 1)  # (N, L, 5)
    mask = np.isnan(wy)
    n_obs = (~mask).sum(1)
    mean = np.where(n_obs > 0, np.nansum(wy, 1) / np.maximum(n_obs, 1), 0.0)
    scale = level_scale(mean, level_eps, level_floor)
    ys = np.where(mask, 0.0, wy / scale[:, None])
    x = np.concatenate([ys[..., None], mask[..., None].astype(float), wc], axis=2).astype(np.float32)
    return x, scale.astype(np.float32)


class _Net(nn.Module):
    def __init__(self, hidden: int, layers: int, dropout: float) -> None:
        super().__init__()
        self.lstm = nn.LSTM(N_FEAT, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, HORIZON_OUT)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, L, F) -> (B, 24) scaled positive means
        if len(x) == 1:  # torch CPU (mkldnn) raises "could not create a primitive" for batch size 1
            return self(torch.cat([x, x]))[:1]
        out, _ = self.lstm(x)
        return F.softplus(self.head(self.drop(out[:, -1])))


class LSTMForecaster(_SumOfHours):
    name = "lstm"

    def __init__(self, hidden: int = 32, layers: int = 1, dropout: float = 0.1, lr: float = 3e-3,
                 batch_size: int = 512, max_epochs: int = 30, patience: int = 4, holdout_weeks: int = 13,
                 seed: int = 0, level_eps: float = 1.0, level_floor: float = 0.0,
                 window_dispersion: str | dict[int, float] | None = "train", device: str | None = None):
        self.net_config = dict(hidden=hidden, layers=layers, dropout=dropout)
        self.lr, self.batch_size, self.max_epochs, self.patience = lr, batch_size, max_epochs, patience
        self.holdout_weeks, self.seed = holdout_weeks, seed
        self.level_eps, self.level_floor, self.window_dispersion = level_eps, level_floor, window_dispersion
        self.config = {**self.net_config, "lr": lr, "batch_size": batch_size, "max_epochs": max_epochs,
                       "patience": patience, "holdout_weeks": holdout_weeks, "seed": seed, "level_eps": level_eps,
                       "level_floor": level_floor, "window_dispersion": window_dispersion}
        self.device = device or default_device()
        self.net: _Net | None = None
        self.best_epoch = -1

    @staticmethod
    def _loss(mu: torch.Tensor, t: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        """Masked mean Poisson NLL over (B, 24); m = 1 where the target is observed."""
        nll = F.poisson_nll_loss(mu, t, log_input=False, full=False, eps=1e-8, reduction="none")
        return (nll * m).sum() / m.sum().clamp_min(1.0)

    def _targets(self, y: np.ndarray, origins: np.ndarray, scale: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ty = sliding_window_view(y, HORIZON_OUT)[origins + 1]  # (N, 24): y[o+1 .. o+24]
        m = ~np.isnan(ty)
        return (np.where(m, ty, 0.0) / scale[:, None]).astype(np.float32), m.astype(np.float32)

    def _fit(self, train: pd.DataFrame) -> None:
        set_seed(self.seed)
        y, cal, n = train["y"].to_numpy(float), _calendar(train.index), len(train)
        c = n - self.holdout_weeks * 168  # first hold-out target position
        tr_o = np.arange(L - 1, c - HORIZON_OUT)  # all targets before the hold-out
        ho_o = np.arange(max(c - 1, L - 1), n - HORIZON_OUT)  # all targets inside it
        if c <= L or len(tr_o) == 0 or len(ho_o) == 0:
            raise ValueError("training frame too short for window + hold-out")
        dev = torch.device(self.device)
        data = {}
        for k, o in (("tr", tr_o), ("ho", ho_o)):
            x, s = _windows(y, cal, o, self.level_eps, self.level_floor)
            t, m = self._targets(y, o, s)
            keep = m.sum(1) > 0
            data[k] = tuple(torch.from_numpy(a[keep]).to(dev) for a in (x, t, m))
        self.net = _Net(**self.net_config).to(dev)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        gen = torch.Generator().manual_seed(self.seed)
        best, best_state, bad, self.best_epoch = float("inf"), None, 0, -1
        N = len(data["tr"][0])
        for ep in range(self.max_epochs):
            self.net.train()
            perm = torch.randperm(N, generator=gen).to(dev)
            for i in range(0, N, self.batch_size):
                x, t, m = (a[perm[i : i + self.batch_size]] for a in data["tr"])
                loss = self._loss(self.net(x), t, m)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
            self.net.eval()
            with torch.no_grad():
                x, t, m = data["ho"]
                vl = float(np.mean([self._loss(self.net(x[j : j + 2048]), t[j : j + 2048], m[j : j + 2048]).item()
                                    for j in range(0, len(x), 2048)]))
            if vl < best - 1e-6:
                best, bad, self.best_epoch = vl, 0, ep
                best_state = copy.deepcopy(self.net.state_dict())
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is None:
            raise RuntimeError("LSTM hold-out loss was never finite; check the training frame for NaN targets")
        self.net.load_state_dict(best_state)

    def hour_means(self, data: pd.DataFrame, origins: pd.DatetimeIndex) -> np.ndarray:
        """(N, 24) means for y[o+1 .. o+24] from the window ending at each origin o."""
        if self.net is None:
            raise RuntimeError("fit or load first")
        pos = data.index.get_indexer(origins)
        if (pos < 0).any():
            raise ValueError("origins outside data index")
        x, s = _windows(data["y"].to_numpy(float), _calendar(data.index), pos, self.level_eps, self.level_floor)
        dev, out = torch.device(self.device), []
        self.net.eval()
        with torch.no_grad():
            for j in range(0, len(x), 4096):
                out.append(self.net(torch.from_numpy(x[j : j + 4096]).to(dev)).cpu().numpy())
        return np.clip(np.concatenate(out) * s[:, None], 0.0, None)

    def _mean(self, data: pd.DataFrame, index: pd.DatetimeIndex, k: int, kind: str) -> np.ndarray:
        if not 1 <= k <= HORIZON_OUT:
            raise ValueError(f"horizon / window must be in 1..{HORIZON_OUT}")
        if kind == "hour":
            return self.hour_means(data, index - pd.Timedelta(hours=k))[:, k - 1]
        return self.hour_means(data, index)[:, :k].sum(1)

    def _save(self, path: Path) -> dict:
        torch.save(self.net.state_dict(), path / "model.pt")
        return {"best_epoch": self.best_epoch}

    def _load(self, s: dict, path: Path) -> None:
        self.best_epoch = s["best_epoch"]
        self.device = "cpu"  # one origin at a time; also works on machines without MPS / CUDA
        self.net = _Net(**self.net_config)
        self.net.load_state_dict(torch.load(path / "model.pt", map_location="cpu", weights_only=True))
