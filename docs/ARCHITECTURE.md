# Architecture

## Module map (`src/erdf/`)

| Module | Role |
|---|---|
| `data.py` | Parse the raw Excel pivot, apply missing-data rules; `load_hourly()` (cached parquet) |
| `features.py` | `make_features(df, h)` (rows = targets), `make_window_features(df, W)` (rows = origins) |
| `targets.py` | `HOURS`, `WINDOWS`, `SPLITS`, `fit_frame`, `target_index`, `window_sums`, `window_origins` |
| `evaluate.py` | `Forecaster` contract, backtests, leakage check, metrics (re-exports `targets`) |
| `proba.py` | Forecast frame, interval quantiles, exceedance probabilities |
| `models/base.py` | `Model`: fit (+ window dispersion), save, load |
| `models/baselines.py` | SeasonalNaive, HourOfWeekMean, ProfileLevel, OffsetGLM, PoissonGLM |
| `models/{negbin,sarima,gbm,lstm}.py` | NegBinGLM, SARIMA, XGBoostForecaster, LSTMForecaster |
| `models/window_dispersion.py` | NB window law and φ_W estimation on training data |
| `serving.py` | `save`, `load`, `ServingModel.forecast_hourly` / `forecast_windows` |

## Data flow

```
data/raw/*.xlsx -> data.load_hourly() -> y (continuous hourly index, NaN = missing)
  -> targets.fit_frame -> model.fit -> serving.save -> artifacts/<model>/
  -> serving.load -> forecast at an origin from rows <= origin only
  -> evaluate.backtest_* -> long frames -> evaluate.summarize
```

## Conventions

- Origin `o` = start of the last fully observed hour. Horizon `h` is the single hour starting at `o + h`.
  Window `W` is the total over `o+1 … o+W`. "Next 1 hour" is reported once, as `h = 1`.
- A feature may only use information available at the origin.
- Splits: train 2014–15, validation 2016, test 2017. Selection uses 2016 only; 2017 numbers are exploratory.

## Evaluation API

```python
from erdf.data import load_hourly
from erdf.evaluate import backtest_hourly, backtest_windows, summarize, check_no_leakage
from erdf.models import MODELS, make_model

data = load_hourly()
model = make_model("profile_level")
hourly  = backtest_hourly(model, data, "val")               # fits on 2014–15
windows = backtest_windows(model, data, "val", fit=False)   # reuse the fit
summarize(hourly); summarize(windows)
```

| Function | Returns |
|---|---|
| `backtest_hourly(model, data, split, horizons=HOURS, fit=True)` | `target, origin, horizon, y, mean, lo80, hi80, lo95, hi95` |
| `backtest_windows(model, data, split, windows=WINDOWS, fit=True)` | `origin, window, y, mean, lo80, hi80, lo95, hi95` |
| `summarize(preds)` | per horizon / window: `mae, rmse, wape, r2, bias, poisson_dev, n, cov80, width80, is80, cov95, width95, is95` |
| `point_metrics(y, yhat)`, `interval_metrics(df)`, `interval_score(y, lo, hi, alpha)` | dict / float |
| `check_no_leakage(model, data, index, k, kind="hour"\|"window", n=5, seed=0)` | raises `AssertionError` on leakage |
| `model.exceed_proba(data, index, k, thr, kind="hour"\|"window")` | P(target > thr); not defined for `seasonal_naive` |

`split` is `"val"` or `"test"`; rows are identical for every model. `frame.attrs["predict_s"]` holds the total
prediction time. Latency for one origin is measured through `serving`, not from backtests.
`exceed_proba` gives class probabilities for demand levels (DECISIONS P5): for thresholds `q25 < q75`,
P(High) = `exceed_proba(..., q75)`, P(Low) = 1 − `exceed_proba(...)` at `ceil(q25) − 1` (counts are integers).

## Serving API

```python
m = serving.load("xgboost")
m.forecast_hourly(data, origin, horizons=HOURS)    # horizon, target_time, mean, lo80 … hi95
m.forecast_windows(data, origin, windows=WINDOWS)  # window, start, end, mean, lo80 … hi95
```

- `data` needs column `y` and must cover the model's history up to the origin (1000 h; SARIMA: from the end of
  the fitting period). Rows after the origin are never read.
- Artifacts are fitted on 2014–2016: an origin inside `manifest["fit_range"]` is in-sample. Use 2017 origins for
  demonstration forecasts and label them exploratory.
- SARIMA filters every hour since the end of 2016 on each new origin, so it takes about a second in late 2017.
  Other models take milliseconds.
- `xgboost` artifacts load single-threaded.

## Adding a model

1. Subclass `erdf.models.base.Model`; set `name`, and `config` (JSON-safe constructor arguments) in `__init__`.
2. Implement `_fit(train)`, `predict`, `predict_window`, `_save(path) -> dict`, `_load(state, path)`
   (JSON, npz or framework-native files; never pickle). Add `exceed_proba` if it has a predictive distribution.
3. Add it to `MODELS` in `models/__init__.py` and a tiny configuration to `TINY` in `tests/conftest.py`: contract,
   leakage and round-trip tests then cover it.
