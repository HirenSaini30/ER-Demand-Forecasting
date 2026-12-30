# Regression results

Research-informed prototype, not clinically validated; not decision support. Every number comes from
`reports/regression/`, `reports/feature_importance/` (all further metrics: `reports/regression/comparison.md`).
Protocol: DECISIONS P1–P4, P7. Validation = 2016 (fit 2014–15). **Test 2017 is exploratory (previously inspected)**
(fit 2014–16). XGBoost and LSTM: seeds 0–4, mean ± sd. CIs: circular block bootstrap, 2000 draws, block 168 h
(windows max(168, 2W)), on the seed-averaged absolute error; they reflect time sampling, not seed or refit variance.
The strongest baseline, chosen per target on 2016 validation MAE, is HourOfWeekMean for all nine targets.

## Best model per target

Validation 2016 (the only basis for selection):

| target | strongest baseline | best model | MAE [95 % CI] | R² | vs baseline | MAE − ProfileLevel [95 % CI] | runner-up |
| --- | --- | --- | --- | --- | --- | --- | --- |
| h=1 | how_mean | negbin_glm | 1.616 [1.590, 1.642] | 0.412 | +9.6% | -0.001 [-0.007, +0.006] | offset_glm (vs ProfileLevel -0.001 [-0.004, +0.002]) |
| h=4 | how_mean | offset_glm | 1.616 [1.591, 1.642] | 0.417 | +9.6% | -0.001 [-0.004, +0.002] | profile_level |
| h=6 | how_mean | offset_glm | 1.616 [1.591, 1.642] | 0.417 | +9.6% | -0.001 [-0.004, +0.002] | lstm (vs ProfileLevel -0.000 [-0.006, +0.005]) |
| h=12 | how_mean | offset_glm | 1.617 [1.592, 1.642] | 0.416 | +9.5% | -0.001 [-0.005, +0.002] | lstm (vs ProfileLevel -0.001 [-0.006, +0.005]) |
| h=24 | how_mean | offset_glm | 1.617 [1.591, 1.642] | 0.416 | +9.5% | -0.001 [-0.005, +0.002] | negbin_glm (vs ProfileLevel -0.000 [-0.008, +0.007]) |
| W=4 | how_mean | profile_level | 3.345 [3.252, 3.440] | 0.709 | +8.7% | reference | xgboost (vs ProfileLevel +0.013 [-0.015, +0.042]) |
| W=6 | how_mean | profile_level | 4.162 [4.033, 4.294] | 0.757 | +8.3% | reference | xgboost (vs ProfileLevel +0.037 [-0.015, +0.094]) |
| W=12 | how_mean | profile_level | 6.133 [5.871, 6.423] | 0.745 | +8.3% | reference | xgboost (vs ProfileLevel +0.100 [-0.038, +0.240]) |
| W=24 | how_mean | profile_level | 9.171 [8.620, 9.806] | 0.253 | +7.9% | reference | xgboost (vs ProfileLevel +0.231 [-0.052, +0.522]) |

Test 2017 — exploratory (previously inspected); not used for selection:

| target | strongest baseline | best model | MAE [95 % CI] | R² | vs baseline | MAE − ProfileLevel [95 % CI] | runner-up |
| --- | --- | --- | --- | --- | --- | --- | --- |
| h=1 | how_mean | lstm | 1.712 [1.686, 1.739] | 0.425 | +10.3% | -0.007 [-0.015, -0.001] | negbin_glm (vs ProfileLevel -0.007 [-0.014, -0.000]) |
| h=4 | how_mean | lstm | 1.712 [1.685, 1.739] | 0.425 | +10.3% | -0.008 [-0.015, -0.001] | negbin_glm (vs ProfileLevel -0.006 [-0.013, +0.000]) |
| h=6 | how_mean | lstm | 1.712 [1.685, 1.740] | 0.425 | +10.3% | -0.007 [-0.014, -0.001] | negbin_glm (vs ProfileLevel -0.006 [-0.013, +0.000]) |
| h=12 | how_mean | negbin_glm | 1.713 [1.687, 1.740] | 0.423 | +10.2% | -0.006 [-0.013, +0.001] | offset_glm (vs ProfileLevel -0.005 [-0.009, -0.001]) |
| h=24 | how_mean | lstm | 1.714 [1.688, 1.741] | 0.424 | +10.2% | -0.006 [-0.014, +0.001] | negbin_glm (vs ProfileLevel -0.005 [-0.012, +0.002]) |
| W=4 | how_mean | profile_level | 3.491 [3.397, 3.589] | 0.723 | +10.1% | reference | offset_glm (vs ProfileLevel +0.013 [-0.005, +0.033]) |
| W=6 | how_mean | profile_level | 4.330 [4.187, 4.472] | 0.770 | +10.0% | reference | offset_glm (vs ProfileLevel +0.016 [-0.015, +0.049]) |
| W=12 | how_mean | profile_level | 6.370 [6.066, 6.662] | 0.754 | +9.3% | reference | poisson_glm (vs ProfileLevel +0.039 [-0.078, +0.153]) |
| W=24 | how_mean | profile_level | 9.214 [8.591, 9.814] | 0.057 | +10.3% | reference | xgboost (vs ProfileLevel +0.159 [-0.109, +0.451]) |

## Reading the results

- **Hourly targets are a tie.** On validation all models except the two naive baselines are within 0.01 MAE of each
  other and none beats ProfileLevel with a CI excluding zero. The nominal winners (NegBinGLM at h=1, OffsetGLM at
  h≥4) lead by 0.001.
- **Window targets: ProfileLevel is best at every W**, on both splits. The CI of the difference excludes zero against
  26 of 32 (validation) and 23 of 32 (test) model-target pairs; see comparison_{val,test}.csv for which.
- **Accuracy is flat across horizons** (h=1 to h=24): what is predictable here is mostly the hour-of-week profile and
  a slow level, both known a day ahead.
- **Near-Poisson noise floor.** The `poisson_floor_mae` column is the MAE expected if arrivals were Poisson around the
  model's own means. ProfileLevel is 0.2–0.3 % above it on validation and 1.0 % on test. This is a diagnostic of each
  model's own means, not proof that the remaining error is irreducible.
- **R²** is about 0.42 for single hours (negative for SeasonalNaive) and 0.70–0.77 for W=4–12. At W=24 ProfileLevel's is 0.25 on
  validation and 0.06 on test (other models lower, several negative on test): daily totals vary little once the time of day is averaged out, and R² is taken
  about the evaluation-period mean.
- **Window bias.** On validation PoissonGLM, NegBinGLM, SARIMA and LSTM under-forecast the 24 h total by 2.6–4.7
  arrivals (ProfileLevel 0.7, OffsetGLM 0.4), consistent with volume growth they do not fully carry forward
  (interpretation, not tested).
- **Intervals.** Hourly Poisson intervals over-cover (80 % nominal: about 0.87–0.89 for the count models; the hour-of-week mean, whose intervals come from its
  floored 4-week mean, sits at 0.83–0.84). SARIMA's
  Gaussian intervals are close to nominal at 80 % and under-cover at 95 % (about 0.92–0.94).
- **Test vs validation.** On 2017 LSTM, OffsetGLM and NegBinGLM beat ProfileLevel at some hourly horizons with CIs
  just below zero (≤ 0.008 MAE, about 0.4 %). This is practically negligible, exploratory, unadjusted for the many
  comparisons, and not seen on validation.

## Tables — validation 2016

**Arrivals in hour h: MAE**

| model | h=1 | h=4 | h=6 | h=12 | h=24 |
| --- | --- | --- | --- | --- | --- |
| seasonal_naive | 2.212 | 2.212 | 2.212 | 2.212 | 2.212 |
| how_mean | 1.787 | 1.787 | 1.787 | 1.787 | 1.787 |
| profile_level | 1.617 | 1.617 | 1.617 | 1.618 | 1.618 |
| offset_glm | 1.616 | 1.616 | 1.616 | 1.617 | 1.617 |
| poisson_glm | 1.622 | 1.623 | 1.624 | 1.623 | 1.622 |
| negbin_glm | 1.616 | 1.618 | 1.618 | 1.619 | 1.618 |
| sarima | 1.623 | 1.625 | 1.625 | 1.625 | 1.625 |
| xgboost | 1.618 ± 0.001 | 1.620 ± 0.002 | 1.620 ± 0.002 | 1.619 ± 0.001 | 1.622 ± 0.002 |
| lstm | 1.620 ± 0.002 | 1.618 ± 0.001 | 1.617 ± 0.001 | 1.617 ± 0.002 | 1.620 ± 0.002 |

**Arrivals in hour h: R²**

| model | h=1 | h=4 | h=6 | h=12 | h=24 |
| --- | --- | --- | --- | --- | --- |
| seasonal_naive | -0.132 | -0.132 | -0.132 | -0.132 | -0.132 |
| how_mean | 0.282 | 0.282 | 0.282 | 0.282 | 0.282 |
| profile_level | 0.419 | 0.419 | 0.419 | 0.418 | 0.418 |
| offset_glm | 0.417 | 0.417 | 0.417 | 0.416 | 0.416 |
| poisson_glm | 0.408 | 0.408 | 0.408 | 0.407 | 0.407 |
| negbin_glm | 0.412 | 0.411 | 0.411 | 0.409 | 0.409 |
| sarima | 0.415 | 0.413 | 0.413 | 0.412 | 0.411 |
| xgboost | 0.416 ± 0.001 | 0.415 ± 0.002 | 0.415 ± 0.001 | 0.416 ± 0.001 | 0.413 ± 0.002 |
| lstm | 0.414 ± 0.001 | 0.415 ± 0.002 | 0.416 ± 0.001 | 0.416 ± 0.001 | 0.415 ± 0.002 |

**Total arrivals over next W hours: MAE**

| model | W=4 | W=6 | W=12 | W=24 |
| --- | --- | --- | --- | --- |
| seasonal_naive | 4.473 | 5.471 | 7.929 | 11.623 |
| how_mean | 3.664 | 4.539 | 6.685 | 9.958 |
| profile_level | 3.345 | 4.162 | 6.133 | 9.171 |
| offset_glm | 3.372 | 4.208 | 6.234 | 9.545 |
| poisson_glm | 3.384 | 4.234 | 6.353 | 9.820 |
| negbin_glm | 3.394 | 4.257 | 6.401 | 9.821 |
| sarima | 3.413 | 4.288 | 6.393 | 9.798 |
| xgboost | 3.358 ± 0.003 | 4.199 ± 0.004 | 6.233 ± 0.010 | 9.401 ± 0.039 |
| lstm | 3.410 ± 0.004 | 4.269 ± 0.010 | 6.332 ± 0.026 | 9.641 ± 0.044 |

**Total arrivals over next W hours: R²**

| model | W=4 | W=6 | W=12 | W=24 |
| --- | --- | --- | --- | --- |
| seasonal_naive | 0.482 | 0.576 | 0.572 | -0.211 |
| how_mean | 0.652 | 0.711 | 0.698 | 0.129 |
| profile_level | 0.709 | 0.757 | 0.745 | 0.253 |
| offset_glm | 0.705 | 0.753 | 0.737 | 0.202 |
| poisson_glm | 0.698 | 0.745 | 0.723 | 0.140 |
| negbin_glm | 0.695 | 0.741 | 0.718 | 0.141 |
| sarima | 0.695 | 0.740 | 0.720 | 0.134 |
| xgboost | 0.706 ± 0.000 | 0.754 ± 0.000 | 0.737 ± 0.001 | 0.224 ± 0.007 |
| lstm | 0.696 ± 0.002 | 0.744 ± 0.002 | 0.726 ± 0.003 | 0.177 ± 0.008 |

## Tables — test 2017, exploratory (previously inspected)

**Arrivals in hour h: MAE**

| model | h=1 | h=4 | h=6 | h=12 | h=24 |
| --- | --- | --- | --- | --- | --- |
| seasonal_naive | 2.386 | 2.386 | 2.386 | 2.386 | 2.386 |
| how_mean | 1.908 | 1.908 | 1.908 | 1.908 | 1.908 |
| profile_level | 1.719 | 1.719 | 1.719 | 1.719 | 1.720 |
| offset_glm | 1.713 | 1.713 | 1.714 | 1.714 | 1.715 |
| poisson_glm | 1.719 | 1.718 | 1.719 | 1.717 | 1.722 |
| negbin_glm | 1.713 | 1.713 | 1.713 | 1.713 | 1.715 |
| sarima | 1.724 | 1.724 | 1.724 | 1.724 | 1.724 |
| xgboost | 1.720 ± 0.002 | 1.718 ± 0.002 | 1.719 ± 0.001 | 1.718 ± 0.002 | 1.719 ± 0.001 |
| lstm | 1.712 ± 0.002 | 1.712 ± 0.003 | 1.712 ± 0.003 | 1.714 ± 0.005 | 1.714 ± 0.001 |

**Arrivals in hour h: R²**

| model | h=1 | h=4 | h=6 | h=12 | h=24 |
| --- | --- | --- | --- | --- | --- |
| seasonal_naive | -0.126 | -0.126 | -0.126 | -0.126 | -0.126 |
| how_mean | 0.294 | 0.294 | 0.294 | 0.294 | 0.294 |
| profile_level | 0.428 | 0.428 | 0.428 | 0.428 | 0.428 |
| offset_glm | 0.426 | 0.426 | 0.425 | 0.425 | 0.425 |
| poisson_glm | 0.419 | 0.421 | 0.420 | 0.420 | 0.417 |
| negbin_glm | 0.424 | 0.424 | 0.424 | 0.423 | 0.422 |
| sarima | 0.425 | 0.425 | 0.424 | 0.424 | 0.424 |
| xgboost | 0.427 ± 0.001 | 0.428 ± 0.001 | 0.427 ± 0.001 | 0.427 ± 0.001 | 0.426 ± 0.001 |
| lstm | 0.425 ± 0.002 | 0.425 ± 0.000 | 0.425 ± 0.001 | 0.425 ± 0.002 | 0.424 ± 0.002 |

**Total arrivals over next W hours: MAE**

| model | W=4 | W=6 | W=12 | W=24 |
| --- | --- | --- | --- | --- |
| seasonal_naive | 4.829 | 5.965 | 8.687 | 12.697 |
| how_mean | 3.882 | 4.809 | 7.027 | 10.269 |
| profile_level | 3.491 | 4.330 | 6.370 | 9.214 |
| offset_glm | 3.504 | 4.346 | 6.438 | 9.501 |
| poisson_glm | 3.512 | 4.350 | 6.409 | 9.560 |
| negbin_glm | 3.522 | 4.385 | 6.468 | 9.574 |
| sarima | 3.560 | 4.443 | 6.580 | 9.785 |
| xgboost | 3.525 ± 0.005 | 4.379 ± 0.004 | 6.469 ± 0.012 | 9.373 ± 0.009 |
| lstm | 3.531 ± 0.009 | 4.406 ± 0.010 | 6.548 ± 0.027 | 9.806 ± 0.084 |

**Total arrivals over next W hours: R²**

| model | W=4 | W=6 | W=12 | W=24 |
| --- | --- | --- | --- | --- |
| seasonal_naive | 0.465 | 0.557 | 0.536 | -0.757 |
| how_mean | 0.657 | 0.718 | 0.702 | -0.136 |
| profile_level | 0.723 | 0.770 | 0.754 | 0.057 |
| offset_glm | 0.721 | 0.768 | 0.747 | -0.005 |
| poisson_glm | 0.717 | 0.764 | 0.745 | -0.010 |
| negbin_glm | 0.715 | 0.761 | 0.741 | -0.013 |
| sarima | 0.713 | 0.759 | 0.737 | -0.026 |
| xgboost | 0.718 ± 0.001 | 0.765 ± 0.001 | 0.746 ± 0.001 | 0.033 ± 0.002 |
| lstm | 0.713 ± 0.002 | 0.758 ± 0.002 | 0.735 ± 0.003 | -0.061 ± 0.018 |

## Inference latency

One origin, all 5 hourly and 4 window forecasts, loaded artifact through `erdf.serving`, 200 calls on distinct 2017
origins. Apple M4 Pro, 14 cores, 48 GB, macOS 27.3.1, CPU inference; load average 5.8 (start) / 4.0 (end) (not a fully idle machine).

| model | median ms | p95 ms |
| --- | --- | --- |
| seasonal_naive | 12.5 | 13.6 |
| how_mean | 20.0 | 20.8 |
| profile_level | 7.8 | 8.0 |
| offset_glm | 32.8 | 34.6 |
| poisson_glm | 36.1 | 43.3 |
| negbin_glm | 36.2 | 37.7 |
| sarima | 675.5 | 1222.2 |
| xgboost | 33.6 | 42.4 |
| lstm | 59.8 | 62.7 |

SARIMA re-filters every hour since the end of 2016 for each new origin, so its latency grows with the origin date.

## Feature importance (validation; model reliance, not causal effect)

- XGBoost TreeSHAP: calendar is 77 % / 76 % of mean |SHAP| at h=1 / h=24. For windows, past window totals are 52 %
  (W=4) and 44 % (W=24); at W=24 rolling level/spread is 19 %.
- ProfileLevel: the calendar profile is 98 % of the log-forecast variance for single hours and W=4, 29 % at W=24
  (the trailing level is 71 %).
- GLMs: `glm_coefficients.csv` (IRR; history terms are per 1 SD of log1p, one-hot terms are collinear so single
  coefficients are not interpretable alone) and `glm_variance_shares.csv` (cov(block, η)/var(η); can be negative).
  OffsetGLM's window offset is the ProfileLevel window forecast, so its ~99 % share includes calendar effects.
- LSTM integrated gradients (256 steps, 512 origins, per-channel average baseline, scale held fixed): the hour
  sin/cos channels dominate for h=1, h=24 and W=4; weekday channels dominate for W=24. Completeness error is 2.5–5.4 %
  of |f(x) − f(baseline)|, so treat small shares as approximate. The scaling step removes absolute level before
  the network, so these shares say nothing about how much the level matters.

Figures: `reports/figures/regression/`, `reports/figures/feature_importance/`.
Reproduce: `scripts/train.py`, `scripts/evaluate_regression.py`, `scripts/feature_importance.py`,
`scripts/make_regression_figures.py`.
