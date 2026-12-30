# Results: demand-level classification

Research-informed prototype — **not clinically validated; not decision support**. 2017 numbers are
**exploratory** (the year was inspected repeatedly in earlier private research). Method: DECISIONS P5.
Every number here comes from `reports/classification/`.

```bash
uv run python scripts/evaluate_classification.py          # fit, predict, report (about 10 min)
uv run python scripts/evaluate_classification.py report   # tables and figures only
```

## What these classes mean (and do not)

"High" means *busier than the 75th percentile of training-period hours (or W-hour totals)*, pooled over all
times of day. It is **expected load**, and much of it is predictable from the clock. It is **not an unexpected
surge** (demand well above what was expected for that time). Surge detection is not evaluated here; see
[`FINAL_REPORT.md`](../FINAL_REPORT.md), section 6. A model that scores well here has shown that it knows *when the department is usually busy
and how busy the recent period has been*, not that it can warn of the unusual.

## Definitions

- Low: y < q25. High: y > q75. Moderate: otherwise, **including y equal to q25 or q75**. Counts are integers, so
  ties are common and Moderate holds more than half of the training targets (hourly: well over half).
- Thresholds come from the fitting frame only (single hours: all observed hours; windows: all W-hour sums fully
  inside it) and are not tuned.
- **Derived, point** (`model:point`): the regression forecast mean binned at the thresholds.
- **Derived, probability** (`model:proba`): most probable class under the model's own predictive law (Poisson or
  NB; NB with φ_W for windows; SARIMA Gaussian with exact variance). `seasonal_naive` has none.
- **Dedicated**: `clf_logreg` (multinomial, C = 1) and `clf_xgboost` (`multi:softprob`, the regression tree
  settings), same leak-safe features, no class weights, no tuning. The optional class-weighted variant was not run.
- **Baselines**: `base_majority`; `base_calendar` (most frequent training class for the target's hour of week,
  ties to the lower class); `base_seasonal_naive` (class of the same target 168 h earlier).
- Stochastic methods (XGBoost, LSTM, `clf_xgboost`): seeds 0–4, metrics averaged. Gain CI: paired circular
  moving-block bootstrap (168 h blocks, 2000 resamples) of macro F1 minus calendar mode.

## Thresholds and class distribution

| Target | q25, q75 (fit 2014–15) | fit shares L/M/H % | 2016 shares | q25, q75 (fit 2014–16) | fit shares | 2017 shares |
| --- | --- | --- | --- | --- | --- | --- |
| single hour (every h) | 2, 5 | 19 / 56 / 24 | 16 / 52 / 32 | 2, 6 | 18 / 64 / 17 | 13 / 59 / 27 |
| W=4 total | 9, 21 | 21 / 57 / 22 | 17 / 50 / 33 | 10, 22 | 24 / 55 / 21 | 17 / 44 / 39 |
| W=6 total | 15, 30 | 24 / 52 / 24 | 19 / 44 / 38 | 16, 32 | 25 / 53 / 22 | 17 / 40 / 43 |
| W=12 total | 35, 56 | 23 / 52 / 24 | 14 / 48 / 39 | 37, 59 | 25 / 52 / 23 | 10 / 45 / 45 |
| W=24 total | 83, 100 | 23 / 52 / 25 | 5 / 37 / 58 | 86, 105 | 23 / 52 / 25 | 1 / 21 / 78 |

Shares drift towards High because volume grows while thresholds stay fixed. The drift grows with W: the 24 h
total is High for most of 2017 and almost never Low. Hourly q75 also moves from 5 to 6 between the two fits, so
2016 and 2017 hourly scores are not like-for-like. Figure: `reports/figures/classification/class_distribution.png`.

## Results per target

"Derived" and "dedicated" are the best method of that family **selected on 2016 macro F1** and carried to 2017
(the 2016 gains are therefore optimistic). All methods: `comparison.md`, `metrics_{val,test}.csv`.

### Single future hour

| Target | Role | Method | 2016: macro F1 / bal. acc.; gain [95 % CI] | 2017 (exploratory): same |
| --- | --- | --- | --- | --- |
| h=1 | derived | `negbin_glm:point` | 0.565 / 0.598; +0.099 [+0.086, +0.111] | 0.553 / 0.570; +0.162 [+0.151, +0.172] |
| h=1 | dedicated | `clf_logreg` | 0.501 / 0.485; +0.035 [+0.023, +0.046] | 0.432 / 0.423; +0.040 [+0.024, +0.056] |
| h=1 | calendar | `base_calendar` | 0.466 / 0.480 | 0.392 / 0.443 |
| h=4 | derived | `poisson_glm:point` | 0.564 / 0.581; +0.098 [+0.086, +0.109] | 0.538 / 0.537; +0.146 [+0.137, +0.156] |
| h=4 | dedicated | `clf_logreg` | 0.496 / 0.481; +0.030 [+0.018, +0.040] | 0.431 / 0.422; +0.039 [+0.021, +0.056] |
| h=4 | calendar | `base_calendar` | 0.466 / 0.480 | 0.392 / 0.443 |
| h=6 | derived | `poisson_glm:point` | 0.564 / 0.581; +0.098 [+0.085, +0.110] | 0.536 / 0.533; +0.144 [+0.134, +0.153] |
| h=6 | dedicated | `clf_logreg` | 0.497 / 0.481; +0.031 [+0.019, +0.042] | 0.427 / 0.419; +0.035 [+0.019, +0.051] |
| h=6 | calendar | `base_calendar` | 0.466 / 0.480 | 0.392 / 0.443 |
| h=12 | derived | `negbin_glm:point` | 0.566 / 0.599; +0.100 [+0.087, +0.112] | 0.549 / 0.564; +0.157 [+0.146, +0.168] |
| h=12 | dedicated | `clf_logreg` | 0.496 / 0.480; +0.030 [+0.017, +0.041] | 0.431 / 0.423; +0.040 [+0.023, +0.056] |
| h=12 | calendar | `base_calendar` | 0.466 / 0.480 | 0.392 / 0.443 |
| h=24 | derived | `negbin_glm:point` | 0.565 / 0.598; +0.099 [+0.086, +0.111] | 0.547 / 0.562; +0.156 [+0.144, +0.167] |
| h=24 | dedicated | `clf_logreg` | 0.498 / 0.483; +0.032 [+0.019, +0.043] | 0.434 / 0.425; +0.042 [+0.026, +0.059] |
| h=24 | calendar | `base_calendar` | 0.466 / 0.480 | 0.392 / 0.443 |

### Cumulative windows

| Target | Role | Method | 2016: macro F1 / bal. acc.; gain [95 % CI] | 2017 (exploratory): same |
| --- | --- | --- | --- | --- |
| W=4 | derived | `profile_level:proba` | 0.703 / 0.706; +0.114 [+0.096, +0.134] | 0.715 / 0.728; +0.174 [+0.156, +0.191] |
| W=4 | dedicated | `clf_logreg` | 0.684 / 0.684; +0.096 [+0.077, +0.114] | 0.706 / 0.719; +0.165 [+0.149, +0.182] |
| W=4 | calendar | `base_calendar` | 0.588 / 0.619 | 0.541 / 0.610 |
| W=6 | derived | `profile_level:proba` | 0.748 / 0.752; +0.105 [+0.087, +0.123] | 0.760 / 0.764; +0.163 [+0.144, +0.182] |
| W=6 | dedicated | `clf_xgboost` | 0.739 / 0.746; +0.096 [+0.079, +0.112] | 0.754 / 0.764; +0.158 [+0.140, +0.176] |
| W=6 | calendar | `base_calendar` | 0.643 / 0.669 | 0.596 / 0.653 |
| W=12 | derived | `negbin_glm:point` | 0.709 / 0.714; +0.066 [+0.048, +0.085] | 0.699 / 0.693; +0.115 [+0.094, +0.136] |
| W=12 | dedicated | `clf_xgboost` | 0.706 / 0.700; +0.063 [+0.042, +0.082] | 0.698 / 0.690; +0.114 [+0.093, +0.134] |
| W=12 | calendar | `base_calendar` | 0.643 / 0.678 | 0.584 / 0.669 |
| W=24 | derived | `how_mean:proba` | 0.449 / 0.447; +0.238 [+0.199, +0.273] | 0.350 / 0.354; +0.201 [+0.168, +0.232] |
| W=24 | dedicated | `clf_logreg` | 0.430 / 0.444; +0.219 [+0.185, +0.249] | 0.374 / 0.373; +0.225 [+0.194, +0.257] |
| W=24 | calendar | `base_calendar` | 0.211 / 0.343 | 0.149 / 0.345 |

## Reading the results

1. **Forecast horizon hardly matters for single hours.** h = 1 and h = 24 score about the same: the class of a
   future hour is set by time of day and slow level, not by what happened in the last few hours.
2. **Much of the gain over calendar mode is level tracking.** Calendar mode cannot follow volume growth. Its
   hourly macro F1 drops from 0.466 to 0.392 in 2017, where it never predicts High, so the gains over it
   rise. Simply copying last week's class (`base_seasonal_naive`) already gains
   +0.074 on 2017 single hours. Read the gains as "uses the recent level", not as surge skill.
3. **For single hours, the decision rule matters more than the model.** Binning a point forecast beats both the
   most-probable-class rule and the dedicated classifiers on macro F1, because the latter two favour the wide
   Moderate class (they aim at accuracy). On accuracy the order reverses: 2017 h = 1,
   `clf_logreg` 0.600, `negbin_glm:point` 0.582, majority class 0.594. So this does **not** show that
   regression models carry more information than dedicated classifiers. Hourly accuracy is barely above
   the majority class.
4. **Windows up to 12 h are more predictable** (summing averages out count noise), and models, derived or
   dedicated, lie close together. The best dedicated classifier is within about 0.02 macro F1 of the best derived
   method on every window up to 12 h.
5. **W = 24 is not a useful three-class problem with these thresholds.** In 2017 High is
   78 % of windows and Low under 1 %. No method's accuracy meaningfully exceeds that of always answering
   High; the large gains over calendar mode only reflect calendar mode collapsing to Moderate. On 2017 the derived
   method selected on 2016 scores below the seasonal-naive class (0.350 vs 0.360) and the selected dedicated one
   barely above it (0.374; no CI against seasonal naive was computed).
6. **Best approach per target**: single hours — a count GLM point forecast (`negbin_glm` / `poisson_glm`; their 2016
   differences are negligible) if Low and High matter, `clf_logreg` if only accuracy does. W = 4 and 6 —
   `profile_level` probabilities, a profile × level estimator with no fitted regression. W = 12 — `negbin_glm`
   point. W = 24 — none worth recommending.

## Limitations

- Not surge prediction, not clinically validated; thresholds are statistical quartiles, not capacity or staffing
  limits.
- Fixed thresholds with ≈ 9 %/yr growth make classes drift; rolling thresholds would answer a different question
  and were not evaluated.
- One hospital system, one validation year and one exploratory test year. CIs cover time-block sampling within a
  year, not year-to-year variation or threshold choice, and are not adjusted for the number of comparisons.
- Dedicated classifiers and `multi:softprob` use untuned settings; class weighting or a macro-F1-oriented decision
  rule could change point 3.
- LSTM results are reproducible on the same device, not bit-identical across devices.

Figures: `reports/figures/classification/` (confusion matrices at h = 1 and W = 24, macro F1 by target, drift).
