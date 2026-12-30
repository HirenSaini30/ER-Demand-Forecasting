# Decisions (pre-declared before any evaluation in this project)

This project was derived from a private research repository. "Research repository" below refers to it.
Research prototype, not clinically validated.

## P1 · Data and splits
- Source: hourly ED arrivals, UnityPoint Health Des Moines, Dryad doi:10.5061/dryad.q57d4g4 (**CC0 1.0**),
  mirrored on Zenodo 5021567, sha256 `6e9f8a4386fd05103e6f95add37ec62df3a7709efb3335d466b06ce75ad5e34f`.
- Missing-data rules carried over: blank pivot cells = 0 arrivals; month-end days, four single-record "stub" days
  and the spring-forward 02:00 hour are missing (NaN), never zero.
- Splits: train 2014–2015 · validation 2016 · test 2017. **All selection uses 2016 only.** 2017 was inspected
  repeatedly in the research repository, so every 2017 number here is labelled **exploratory**.
- Production artifacts are fitted on 2014–2016.
- Weather is not used: it had no measurable effect in the research repository (Δ MAE ≤ 0.002).

## P2 · Targets
- **Individual future hour** `h ∈ {1, 4, 6, 12, 24}`: arrivals in the single hour starting at origin + h.
- **Cumulative window** `W ∈ {4, 6, 12, 24}`: total arrivals over the next W hours (origin+1 … origin+W).
- "Next 1 hour" is both h = 1 and W = 1; it is reported once, as h = 1.
- Origin = last fully observed hour. Every model is scored on the same targets (every observed target hour or
  fully observed window in the split).

## P3 · Models (no retuning — hyperparameters as validated in the research repository)
Baselines: SeasonalNaive (same hour last week), HourOfWeekMean (4-week). Models: ProfileLevel (L = 336 h),
OffsetGLM (α = 1e-5), Poisson GLM (α = 1e-3, history + calendar), Negative Binomial GLM (NB2), SARIMA
(1,0,1)(1,1,1)[24], XGBoost (depth 3, lr 0.1, min_child_weight 20, normalize_level, level_eps 0), LSTM (hidden 32,
1 layer, lr 3e-3, 168 h input). Verified fixes carried over: level_eps, HoW-mean distribution floor, quantile/
median point-type labelling (quantile model itself dropped), window NB dispersion φ_W, exact SARIMA moments.
Intervals: Poisson for single hours; NB with φ_W (estimated on training residuals) for windows.

## P4 · Regression metrics
MAE, RMSE, WAPE = Σ|e|/Σy, R² = 1 − SSE/SST with SST around the evaluation-period mean, bias = mean(ŷ − y),
80 %/95 % interval coverage, interval score (95 %), inference latency (median ms per forecast call for one origin,
all targets). **Strongest relevant baseline** per target = the better of SeasonalNaive and HourOfWeekMean on
2016 validation MAE; improvement = 1 − MAE/MAE_baseline. Skill vs ProfileLevel is also reported.

## P5 · Demand-level classification (expected load, not surges)
- Classes per target, from the **fitting-period distribution of that target pooled over all origins**:
  **Low** < 25th percentile, **Moderate** 25th–75th, **High** > 75th percentile. Thresholds use the training
  frame only (2014–15 for validation, 2014–16 for test and artifacts) and are never tuned.
- Meaning: "High" = busier than three-quarters of training-period hours/windows — *expected high demand*, largely
  calendar-driven (time of day). It is **not** an unexpected surge (a deviation from the expected level); surge
  detection results stay in the research repository and are not re-run or mixed in here.
- Because volume grows ≈ 9 %/yr, class distributions shift towards High in later years; distributions are
  reported per split.
- Methods: (a) **derived** from numerical forecasts — point forecast binned at the thresholds, and the most
  probable class under each model's predictive distribution; (b) **dedicated** — multinomial logistic regression
  and XGBoost multiclass (`multi:softprob`) on the same leak-safe features; (c) **baselines** — majority class,
  calendar mode (most frequent training class for the target's hour of week), seasonal-naive class (class of the
  same target one week earlier).
- Metrics: per-class precision/recall/F1, macro and weighted F1, accuracy, balanced accuracy, confusion matrices,
  class distribution, all on the same targets as regression.

## P7 · Migration decisions
- XGBoost window models use the configuration selected on 2016 validation in the research repository
  (max_depth 4, learning_rate 0.05, min_child_weight 20, level-normalised; mean window MAE 5.828 vs 5.850 with the
  hourly settings). Hourly XGBoost keeps P3. `XGBoostForecaster(window_params=…)`.
- Hourly intervals are Poisson for every count model (the research production rule; hourly NB α only widened
  already over-covering intervals). Windows use NB with φ_W.
- Serving accepts any origin with enough history; evaluation always uses the split targets in `erdf.targets`, so
  reported numbers are out of sample for the fitted period (models fitted on 2014–15 for validation, 2014–16 for
  test). Artifacts (fitted 2014–16) are for demonstration forecasts only.
- Dropped from the research code: weather/oracle features, surge thresholds and classifier, quantile model,
  DailyNaive, expected-peak ranking, Diebold–Mariano tests, experiment ledger.

## P8 · Clarifications after the independent review (docs/REVIEW.md; no decision changed)
- (L10) "Origin" is the hour before the target window, `target − h`. It is not guaranteed to be observed: after
  a missing month-end day, about 3 % of h = 24 origins fall inside the gap, so those forecasts use older
  information. This is identical for every model and is kept as it is.
- (L11) P7's "5.828 vs 5.850" are the research repository's own Phase S tuning numbers (mean over seeds 0–2).
  They come from that protocol's targets and are not directly comparable with this project's tables.
- (L7) `model.pt` is torch's zip container, which stores the state dict through a pickle stream. It is loaded
  with `torch.load(weights_only=True)`, the restricted unpickler that allows tensors only. Do not load `.pt`
  files from untrusted sources.
- (L8) Trained artifacts (≈ 1 MB, no data) are intentionally *not* git-ignored, because they are a deliverable.
  The data and the per-target prediction files (observed counts) are git-ignored.
- (M1) Kept by design: prediction parquet files stay git-ignored because they contain observed arrival counts.
  They regenerate with `scripts/evaluate_regression.py` and `scripts/evaluate_classification.py`.

## P6 · Engineering
Artifacts: JSON / npz / XGBoost booster JSON / torch state_dict + manifest; no pickle/joblib. Python 3.13 via uv.
Data and artifacts regenerate from scripts; data is git-ignored by default (CC0 permits redistribution).
