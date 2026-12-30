"""Feature importance on validation 2016 (models fitted on 2014-15, seed 0) -> reports/feature_importance/*.csv.

Everything here is MODEL RELIANCE, NOT CAUSAL EFFECT: it says what a fitted model uses, not what drives arrivals.

Usage: uv run python scripts/feature_importance.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from xgboost import DMatrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from erdf.data import load_hourly  # noqa: E402
from erdf.features import CALENDAR, HISTORY, WSUMS  # noqa: E402
from erdf.models import make_model  # noqa: E402
from erdf.models.lstm import _calendar, _windows  # noqa: E402
from erdf.targets import fit_frame, target_index, window_origins  # noqa: E402

OUT = ROOT / "reports" / "feature_importance"
NOTE = "model reliance, not causal effect"
TARGETS = (("hour", 1), ("hour", 24), ("window", 4), ("window", 24))
GROUPS = {
    "calendar (target time)": CALENDAR,
    "recent hours": ["y_o", "y_o_m1", "y_o_m2", "y_o_m23"],
    "same hour, earlier days/weeks": ["lag_same_hour_1d", "lag_same_hour_2d", "lag_168h", "lag_336h"],
    "rolling level/spread": ["roll_mean_24", "roll_std_24", "roll_mean_168", "roll_std_168"],
    "past window totals": WSUMS,
    "window calendar": ["frac_weekend", "any_holiday"],
}
CHANNELS = ["arrivals (scaled)", "missing mask", "sin hour", "cos hour", "sin weekday", "cos weekday", "holiday"]


def rows_of(data: pd.DataFrame, kind: str, k: int) -> pd.DatetimeIndex:
    return target_index(data, "val") if kind == "hour" else window_origins(data, "val", k)


def variance_shares(blocks: dict[str, np.ndarray]) -> dict[str, float]:
    """cov(block, total) / var(total): shares sum to 1; a share can be negative if a block offsets others."""
    total = sum(blocks.values())
    v = total.var()
    return {b: float(np.mean((e - e.mean()) * (total - total.mean())) / v) for b, e in blocks.items()}


def xgboost_shap(data: pd.DataFrame, train: pd.DataFrame) -> None:
    model = make_model("xgboost", seed=0).fit(train)
    feats, groups = [], []
    for kind, k in TARGETS:
        X = model._design(data, k, kind)[0].iloc[data.index.get_indexer(rows_of(data, kind, k))]
        booster = model.models[f"{kind}_{k}"].get_booster()
        c = booster.predict(DMatrix(X), pred_contribs=True)  # exact TreeSHAP, log space, last column = bias
        np.testing.assert_allclose(np.exp(c.sum(1)), model.models[f"{kind}_{k}"].predict(X), rtol=1e-4)
        mean_abs = dict(zip(X.columns, np.abs(c[:, :-1]).mean(0)))
        total = sum(mean_abs.values())
        feats += [{"kind": kind, "k": k, "feature": f, "mean_abs_shap": v, "share": v / total}
                  for f, v in mean_abs.items()]
        groups += [{"kind": kind, "k": k, "group": g, "share": sum(mean_abs.get(f, 0.0) for f in fs) / total}
                   for g, fs in GROUPS.items() if any(f in mean_abs for f in fs)]
    save("xgboost_shap_features", feats)
    save("xgboost_shap_groups", groups)


def glm_blocks(name: str, model, state: dict, window: bool) -> tuple[list[str], list[str]]:
    """Column names and block labels of the PoissonGLM / NegBinGLM design, in the order ``_design`` builds it."""
    cont = HISTORY + (WSUMS if window else [])
    names = [(f"log1p {c} (per SD)", "history") for c in cont]
    names += [(f"missing {c}", "missing indicators") for c in state["nan_cols"]]
    if name == "poisson_glm":
        names += [(f"hour_of_week={i}", "hour of week") for i in range(168)]
        names += [(f"month={i}", "month") for i in range(1, 13)]
    else:
        names += [(f"hour={i % 24},weekend={i // 24}", "hour x weekend") for i in range(1, 48)]
        names += [(f"month={i}", "month") for i in range(2, 13)]
    names += [("holiday", "holiday")]
    if window:
        names += [("frac_weekend", "window calendar"), ("any_holiday", "window calendar")]
    if name == "negbin_glm":
        names = [("const", "constant")] + [n for n, keep in zip(names, state["keep"]) if keep]
    return [n for n, _ in names], [b for _, b in names]


def glms(data: pd.DataFrame, train: pd.DataFrame) -> None:
    coefs, shares = [], []
    for name in ("poisson_glm", "negbin_glm", "offset_glm"):
        model = make_model(name).fit(train)
        for kind, k in TARGETS:
            key, idx = f"{kind}_{k}", rows_of(data, kind, k)
            coef = model._models[key][0]
            if name == "offset_glm":
                x_all, off = model._xy(data, k, kind)
                pos = data.index.get_indexer(idx)
                x, off = x_all[pos], off[pos]
                names = ([f"hour_of_week={i}" for i in range(168)] + [f"month={i}" for i in range(1, 13)]
                         + ["holiday"])
                blocks = ["hour of week"] * 168 + ["month"] * 12 + ["holiday"]
            else:
                x = model._matrix(data, idx, k, kind)
                names, blocks = glm_blocks(name, model, model._states[key], kind == "window")
            assert len(names) == len(coef) == x.shape[1], (name, key, len(names), len(coef), x.shape)
            coefs += [{"model": name, "kind": kind, "k": k, "term": n, "block": b, "coef": c, "irr": np.exp(c)}
                      for n, b, c in zip(names, blocks, coef)]
            eta = {b: x[:, np.array(blocks) == b] @ coef[np.array(blocks) == b] for b in dict.fromkeys(blocks)
                   if b != "constant"}
            if name == "offset_glm":
                eta["level offset" if kind == "hour" else "offset (ProfileLevel window forecast)"] = np.log(off)
            shares += [{"model": name, "kind": kind, "k": k, "block": b, "variance_share": s}
                       for b, s in variance_shares(eta).items()]
    save("glm_coefficients", coefs)
    save("glm_variance_shares", shares)


def profile_level(data: pd.DataFrame, train: pd.DataFrame) -> None:
    model = make_model("profile_level").fit(train)
    out = []
    for kind, k in TARGETS:
        idx = rows_of(data, kind, k)
        origins = idx - pd.Timedelta(hours=k) if kind == "hour" else idx
        steps = np.array([k]) if kind == "hour" else np.arange(1, k + 1)
        m = model.hour_means(data, origins, steps).sum(1)  # = profile part x level ratio
        y = data["y"].astype(float)
        lvl = y.rolling(model.L, min_periods=model.L // 2).mean().reindex(origins).to_numpy()
        ratio = np.where(np.isnan(lvl), model._train_mean, lvl) / model._train_mean
        for part, share in variance_shares({"calendar profile": np.log(m / ratio),
                                            "trailing level": np.log(ratio)}).items():
            out.append({"kind": kind, "k": k, "component": part, "variance_share": share})
    save("profile_level_variance", out)


def lstm_ig(data: pd.DataFrame, train: pd.DataFrame, steps: int = 256, n_origins: int = 512) -> None:
    model = make_model("lstm", seed=0).fit(train)
    net = model.net.to("cpu").eval()
    y, cal = data["y"].to_numpy(float), _calendar(data.index)
    out = []
    for kind, k in TARGETS:
        idx = rows_of(data, kind, k)
        origins = idx - pd.Timedelta(hours=k) if kind == "hour" else idx
        origins = origins[np.sort(np.random.default_rng(0).choice(len(origins), n_origins, replace=False))]
        x, scale = _windows(y, cal, data.index.get_indexer(origins), model.level_eps, model.level_floor)
        x, scale = torch.from_numpy(x), torch.from_numpy(scale)
        base = x.mean((0, 1), keepdim=True).expand_as(x)  # per-channel average input, constant in time

        def f(z: torch.Tensor, k: int = k, kind: str = kind, scale: torch.Tensor = scale) -> torch.Tensor:
            mu = net(z)  # forecast in arrivals, (N,)
            return (mu[:, k - 1] if kind == "hour" else mu[:, :k].sum(1)) * scale  # scale held fixed

        grad = torch.zeros_like(x)
        for a in (np.arange(steps) + 0.5) / steps:  # midpoint rule
            z = (base + float(a) * (x - base)).requires_grad_(True)
            grad += torch.autograd.grad(f(z).sum(), z)[0]
        attr = (x - base) * grad / steps
        with torch.no_grad():
            delta = f(x) - f(base)
        err = (attr.sum((1, 2)) - delta).abs()
        by_channel = attr.sum(1).abs().mean(0).numpy()  # |sum over the 168 h| per channel, mean over origins
        out += [{"kind": kind, "k": k, "channel": c, "mean_abs_ig": v, "share": v / by_channel.sum(),
                 "steps": steps, "n_origins": n_origins, "completeness_abs_error": float(err.mean()),
                 "completeness_rel_error": float(err.sum() / delta.abs().sum())}
                for c, v in zip(CHANNELS, by_channel)]
    save("lstm_integrated_gradients", out)


def save(name: str, rows: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).assign(split="val", interpretation=NOTE).to_csv(OUT / f"{name}.csv", index=False)
    print(f"wrote {name}.csv ({len(rows)} rows)", flush=True)


if __name__ == "__main__":
    data = load_hourly()
    train = fit_frame(data, "val")
    for step in (xgboost_shap, glms, profile_level, lstm_ig):
        step(data, train)
