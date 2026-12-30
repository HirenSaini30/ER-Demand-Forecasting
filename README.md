# ED demand forecasting

[![CI](https://github.com/HirenSaini30/ER-Demand-Forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/HirenSaini30/ER-Demand-Forecasting/actions/workflows/ci.yml)

Forecasts emergency department patient arrivals from historical demand patterns and compares nine statistical and
machine learning models across hourly and cumulative prediction windows.

This is a research prototype built on one public series from 2014 to 2017. It is not clinically validated and is
not for operational or clinical decisions. It was developed with AI coding assistance (Claude Code).

## Results

2016 is the validation year, the only year used to make choices. Models were fitted on 2014–2015.

| Model | Next 6 h MAE | Next 6 h R² | Next 24 h WAPE | Latency |
|---|---|---|---|---|
| **ProfileLevel** | **4.162** | **0.76** | **8.9 %** | **7.8 ms** |
| XGBoost | 4.199 | 0.75 | 9.1 % | 33.6 ms |
| OffsetGLM | 4.208 | 0.75 | 9.2 % | 32.8 ms |
| LSTM | 4.269 | 0.74 | 9.3 % | 59.8 ms |
| Hour-of-week mean (calendar baseline) | 4.539 | 0.71 | 9.6 % | 20.0 ms |

MAE is in arrivals. WAPE is total absolute error divided by total arrivals. Latency is the median time to produce
every forecast for one origin on an Apple M4 Pro. XGBoost and LSTM errors are means over five seeds.

ProfileLevel is the default model. It is comparable to the learned models on single hours, has the lowest MAE on
every cumulative window, runs in 8 ms, and has two terms you can inspect. Its margin over XGBoost is small and
within the bootstrap confidence interval. ProfileLevel came out of investigating why the more complex models scored
almost the same. XGBoost is the main machine learning alternative.

![MAE by forecast target on 2016 validation, with panels for single hours and cumulative totals](reports/figures/regression/mae_by_target_val.png)

### 2017 (exploratory)

The 2017 data was inspected during earlier research, so it is not a clean held-out test. These models were fitted
on 2014–2016.

- **Next 24 hours, total arrivals (ProfileLevel):** MAE 9.214, WAPE 8.0 %. The MAE is about 10.3 % lower than
  the calendar baseline's.
- **Next 6 hours, demand class (ProfileLevel):** accuracy 76.9 %, macro F1 0.760. The calendar-mode classifier
  reaches 58.3 % and 0.596.

A demand class is Low, Moderate, or High relative to training-period quartiles. It describes expected load. The
project does not issue surge warnings because surge detection was weak; see [`FINAL_REPORT.md`](FINAL_REPORT.md),
section 6.

![One week of next-hour forecasts in 2017 against observed hourly arrivals](reports/figures/regression/week_hour_1.png)

## How the models work

ProfileLevel scales a typical week by the current volume:

```text
forecast(hour) = training mean for that hour of the week
                 × (mean arrivals in the last 336 hours / training mean)
```

A cumulative forecast is the sum of the hourly forecasts. "ProfileLevel" is this project's name for the approach,
not an established architecture.

| Model | Approach |
|---|---|
| `seasonal_naive` | Same hour last week |
| `how_mean` | Mean of the same hour of the week over four weeks |
| `profile_level` | Hour-of-week profile × recent level |
| `offset_glm` | Poisson regression on calendar terms, offset by the last week's level |
| `poisson_glm` | Poisson regression on lagged counts, rolling statistics, and calendar |
| `negbin_glm` | Negative binomial regression |
| `sarima` | SARIMA (1,0,1)(1,1,1)[24] |
| `xgboost` | Gradient-boosted trees, Poisson objective, level-normalised counts |
| `lstm` | One-layer LSTM: 168 hours in, 24 hourly means out |

Most models use Poisson intervals for single hours and negative binomial intervals for cumulative windows.
[`docs/METHODS.md`](docs/METHODS.md) lists the settings and exceptions.

XGBoost relies mostly on calendar features for single hours, and on past window totals and calendar features for
cumulative windows. These shares measure model reliance, not causal effect.

![XGBoost TreeSHAP shares by feature group](reports/figures/feature_importance/xgboost_shap_groups.png)

## Dataset and evaluation

- **Data:** hourly ED arrivals from UnityPoint Health, Des Moines, Iowa
  ([Dryad](https://doi.org/10.5061/dryad.q57d4g4), CC0 1.0). Volume grows about 9 % a year.
- **Missing values:** month-end days and a few other gaps (1,180 hours, 3.4 %) are excluded, never filled with
  zero. See [`docs/DATA.md`](docs/DATA.md).
- **Splits:** train on 2014–2015, validate on 2016, then treat 2017 as exploratory.
- **Targets:** arrivals in the single hour 1, 4, 6, 12, or 24 hours ahead, and total arrivals over the next 4, 6,
  12, or 24 hours. Forecasts include 80 % and 95 % intervals.
- **Leakage checks:** tests overwrite the data after the forecast origin and confirm that forecasts do not change.

## Installation

You need [uv](https://docs.astral.sh/uv/). It installs Python 3.13 and the locked dependencies.

```bash
git clone https://github.com/HirenSaini30/ER-Demand-Forecasting.git
cd ER-Demand-Forecasting
uv sync
uv run python scripts/download_data.py    # CC0 data from Zenodo, sha256-checked
```

## Usage

### Forecast

The repository includes models fitted on 2014–2016 in `artifacts/`, so you can forecast without training. The
origin is the last observed hour.

```bash
PYTHONPATH=src uv run python - <<'EOF'
from erdf import serving
from erdf.data import load_hourly

data = load_hourly()
model = serving.load("profile_level")
print(model.forecast_hourly(data, "2017-10-09 09:00"))   # 1, 4, 6, 12, 24 h ahead
print(model.forecast_windows(data, "2017-10-09 09:00"))  # next 4, 6, 12, 24 h totals
EOF
```

Origins before 2017 fall inside the fitting period, so those forecasts are in-sample. `PYTHONPATH=src` covers a
macOS case where Python 3.13 skips the package's hidden `.pth` file.

### Train

```bash
uv run python scripts/train.py            # all models, about 75 s; rewrites artifacts/
uv run python scripts/train.py xgboost    # one model
```

### Explore the notebook

```bash
uv run --with jupyter jupyter lab notebooks/walkthrough.ipynb
```

## Reproducing results

Run these after installation, in order. Times are from an Apple M4 Pro.

```bash
uv run python scripts/train.py
uv run python scripts/evaluate_regression.py       # backtests, tables, predictions (about 5 min)
uv run python scripts/make_regression_figures.py   # needs the predictions from the line above
uv run python scripts/feature_importance.py        # about 75 s
uv run python scripts/evaluate_classification.py   # about 10 min
uv run --with reportlab python scripts/make_report_pdf.py
uv run pytest -q                                   # about 3 min
```

Without the dataset, run `uv run pytest -q -m "not data"`. Git ignores the prediction files because they contain
observed counts; the evaluation scripts regenerate them.

## Limitations

- One arrival series with unknown site composition (possibly three hospitals) and an undocumented definition of
  "arrival". No acuity, occupancy, boarding, staffing, or weather inputs.
- No clean held-out year: 2017 was already inspected.
- Single hours are noisy (R² about 0.42). For next-24-hour totals, R² is 0.25 in 2016 and 0.06 in 2017.
- Next-24-hour demand classes are not useful: volume growth puts 78 % of 2017 totals in High.
- Serving models are frozen at the end of 2016, with no drift monitoring or retraining.
- Forecasts replay historical data. Nothing connects to a live hospital system.

## Documentation

- [Final report](FINAL_REPORT.md) ([PDF](ER_Demand_Forecasting_Report.pdf))
- [Regression results](docs/RESULTS_REGRESSION.md) and [classification results](docs/RESULTS_CLASSIFICATION.md)
- [Methods](docs/METHODS.md), [architecture](docs/ARCHITECTURE.md), [data](docs/DATA.md), and
  [decisions](docs/DECISIONS.md)
- [Code and leakage review](docs/REVIEW.md)

## References

The dataset accompanies Choudhury and Urena (2020),
[doi:10.12968/bjhc.2019.0067](https://doi.org/10.12968/bjhc.2019.0067).
[`docs/REFERENCES.md`](docs/REFERENCES.md) lists the literature behind each technique.

## License

Code is under the [MIT License](LICENSE). The dataset is CC0 1.0 and is not included in the repository.
