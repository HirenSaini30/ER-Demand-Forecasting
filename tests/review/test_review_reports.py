"""Independent review (docs/REVIEW.md): the report tables agree with an independent recomputation from the saved
predictions, and the saved targets are the ones defined in DECISIONS P2. Skipped when the (git-ignored) prediction
files have not been generated (scripts/evaluate_regression.py, scripts/evaluate_classification.py)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

from erdf.targets import fit_frame, target_index, window_origins

ROOT = Path(__file__).resolve().parents[2]
PRED, REG, CLF = ROOT / "reports" / "predictions", ROOT / "reports" / "regression", ROOT / "reports" / "classification"
SEEDS = {"xgboost": range(5), "lstm": range(5)}
H = pd.Timedelta(hours=1)


def need(*paths: Path) -> None:
    if not all(p.exists() for p in paths):
        pytest.skip("reports not generated")


def recompute(f: pd.DataFrame) -> dict[str, float]:
    y, m = f.y.to_numpy(float), f["mean"].to_numpy(float)
    e = m - y
    lo, hi = f.lo95.to_numpy(float), f.hi95.to_numpy(float)
    return {"mae": np.abs(e).mean(), "rmse": np.sqrt((e**2).mean()), "wape": np.abs(e).sum() / y.sum(),
            "r2": 1 - (e**2).sum() / ((y - y.mean()) ** 2).sum(), "bias": e.mean(),
            "cov80": ((y >= f.lo80) & (y <= f.hi80)).mean(), "cov95": ((y >= lo) & (y <= hi)).mean(),
            "is95": np.mean(hi - lo + 40 * np.maximum(lo - y, 0) + 40 * np.maximum(y - hi, 0))}


@pytest.mark.parametrize("split", ["val", "test"])
@pytest.mark.parametrize("model", ["how_mean", "profile_level", "sarima", "xgboost"])
def test_regression_tables_match_recomputation(split, model):
    need(REG / f"comparison_{split}.csv", PRED / split / f"{model}_hour_seed0.parquet")
    table = pd.read_csv(REG / f"comparison_{split}.csv").set_index(["kind", "k", "model"])
    for kind, ks in (("hour", (1, 12, 24)), ("window", (4, 24))):
        runs = [pd.read_parquet(PRED / split / f"{model}_{kind}_seed{s}.parquet") for s in SEEDS.get(model, [0])]
        for k in ks:
            got = pd.DataFrame([recompute(f[f.k == k]) for f in runs]).mean()
            for c, v in got.items():
                assert v == pytest.approx(table.loc[(kind, k, model), c], rel=1e-9, abs=1e-12), (kind, k, c)


def test_baseline_is_chosen_on_validation_and_carried_to_test():
    need(REG / "comparison_val.csv", REG / "comparison_test.csv")
    val, test = (pd.read_csv(REG / f"comparison_{s}.csv") for s in ("val", "test"))
    b = val[val.model.isin(["seasonal_naive", "how_mean"])]
    chosen = b.loc[b.groupby(["kind", "k"]).mae.idxmin()].set_index(["kind", "k"]).model
    for t in (val, test):
        assert (t.baseline.to_numpy() == chosen.loc[list(zip(t.kind, t.k))].to_numpy()).all()
        mae = t.set_index(["kind", "k", "model"]).mae
        want = [1 - r.mae / mae[(r.kind, r.k, r.baseline)] for r in t.itertuples()]
        np.testing.assert_allclose(t.improvement_vs_baseline, want, rtol=1e-12)


@pytest.mark.parametrize("split", ["val", "test"])
def test_saved_targets_are_single_hours_and_cumulative_windows(split, real_data):
    need(PRED / split / "profile_level_hour_seed0.parquet")
    y = real_data["y"]
    hourly = pd.read_parquet(PRED / split / "profile_level_hour_seed0.parquet")
    for _, g in hourly.groupby("k"):
        assert pd.DatetimeIndex(g.target).equals(target_index(real_data, split))
        np.testing.assert_array_equal(g.y.to_numpy(), y.reindex(pd.DatetimeIndex(g.target)).to_numpy())
    windows = pd.read_parquet(PRED / split / "profile_level_window_seed0.parquet")
    for k, g in windows.groupby("k"):
        o = pd.DatetimeIndex(g.origin)
        assert o.equals(window_origins(real_data, split, int(k)))
        brute = sum(y.reindex(o + i * H).to_numpy() for i in range(1, int(k) + 1))  # y[o+1] + ... + y[o+W]
        np.testing.assert_array_equal(g.y.to_numpy(), brute)


@pytest.mark.parametrize("split", ["val", "test"])
def test_classification_tables_match_sklearn(split, real_data):
    need(CLF / f"classes_{split}.parquet", CLF / f"metrics_{split}.csv")
    preds = pd.read_parquet(CLF / f"classes_{split}.parquet")
    metrics = pd.read_csv(CLF / f"metrics_{split}.csv").set_index(["kind", "k", "method"])
    confusions = pd.read_csv(CLF / f"confusion_{split}.csv")
    train, y = fit_frame(real_data, split)["y"], real_data["y"]
    for kind, k in (("hour", 1), ("hour", 24), ("window", 4), ("window", 24)):
        # independent thresholds and true labels (Low < q25, High > q75, ties Moderate)
        q25, q75 = np.percentile((train if kind == "hour" else train.rolling(k).sum()).dropna(), [25, 75])
        idx = target_index(real_data, split) if kind == "hour" else window_origins(real_data, split, k)
        v = (y if kind == "hour" else y.rolling(k).sum().shift(-k)).reindex(idx).to_numpy()
        true = np.where(v < q25, 0, np.where(v > q75, 2, 1))
        t = preds[(preds.kind == kind) & (preds.k == k)]
        for method in ("profile_level:point", "negbin_glm:proba", "xgboost:point", "clf_logreg", "clf_xgboost",
                       "base_calendar"):
            rows = []
            for seed, g in t[t.method == method].groupby("seed"):
                assert pd.DatetimeIndex(g.time).equals(idx)
                np.testing.assert_array_equal(g.true.to_numpy(), true)
                p = g.pred.to_numpy()
                rows.append({"macro_f1": f1_score(true, p, average="macro", labels=[0, 1, 2], zero_division=0),
                             "weighted_f1": f1_score(true, p, average="weighted", labels=[0, 1, 2], zero_division=0),
                             "accuracy": accuracy_score(true, p),
                             "balanced_accuracy": balanced_accuracy_score(true, p)})
                c = confusions[(confusions.kind == kind) & (confusions.k == k) & (confusions.method == method)
                               & (confusions.seed == seed)]
                cm = c.pivot(index="true", columns="pred", values="count").loc[
                    ["Low", "Moderate", "High"], ["Low", "Moderate", "High"]].to_numpy()
                np.testing.assert_array_equal(cm, confusion_matrix(true, p, labels=[0, 1, 2]))
            for c, val in pd.DataFrame(rows).mean().items():
                assert val == pytest.approx(metrics.loc[(kind, k, method), c], abs=1e-5)  # csv: 5 decimals
