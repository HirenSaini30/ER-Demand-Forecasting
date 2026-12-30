# ED demand forecasting: final report

Model performance and findings for hourly emergency department (ED) arrival forecasting. The report
consolidates this project's evaluation (`reports/`, `docs/RESULTS_*.md`, `docs/REVIEW.md`) and findings from a
private research repository that this project was derived from. Findings marked "research repository" cannot be
reproduced from this code.

> **Research-informed prototype — not clinically validated. Not for operational or clinical decisions.**
> All forecasts are computed on a historical 2014–2017 series. Nothing here uses live hospital data.

## 1. Summary

1. **ProfileLevel is the default model.** It multiplies a training-period hour-of-week profile by the average
   arrival level of the last two weeks. It is comparable to the learned models for single hours and has the lowest
   MAE on every cumulative window. On 2016 validation it beats the strongest baseline by 9.5 % at hour 1 and by
   7.9 % on the 24-hour total.
2. **The more complex models do not measurably beat it.** XGBoost, the LSTM, SARIMA, and the GLMs are tied with
   ProfileLevel for single hours: every 95 % CI of the MAE difference at hour 1 includes zero. All of them rely
   mainly on an hour-of-week profile and a slowly moving level.
3. **Single hours are noisy.** Models sit within about 1–3 % of the Poisson MAE floor of their own forecasts, and
   R² is about 0.42. The floor is a diagnostic, not proof that the remaining error cannot be reduced.
4. **Cumulative totals are much more predictable.** R² is 0.71–0.76 for the next 4–12 hours. The 24-hour total is the
   exception: R² is 0.25 in 2016 and about 0 in 2017, because daily totals vary little relative to the error and the
   level keeps growing.
5. **Demand-level classes (Low / Moderate / High) work for 4–12-hour windows** (macro F1 0.70–0.75). They are modest
   for single hours (≈ 0.57) and degenerate for 24-hour totals, where volume growth puts most windows in "High".
6. **Surge detection was weak** (§6), so the project forecasts expected demand and does not issue surge
   warnings.

## 2. Data and evaluation protocol

| Item | Detail |
|---|---|
| Data | Hourly ED arrivals, UnityPoint Health, Des Moines, Iowa, 2014-01-01 … 2017-12-30. Dryad doi:10.5061/dryad.q57d4g4, CC0 1.0. About 115 arrivals/day in 2017; volume grows ≈ 9 %/yr |
| Missing data | Month-end days, four single-record days and the spring-forward 02:00 hour are missing (1,180 h, 3.4 %). They are excluded, never treated as zero |
| Splits | Train 2014–2015 · **validation 2016 (the only year used for any choice)** · test 2017. 2017 was inspected during earlier research, so every 2017 number is **exploratory** |
| Targets | **Arrivals in hour h** (h = 1, 4, 6, 12, 24): the single hour starting h hours after the origin. **Total over next W hours** (W = 4, 6, 12, 24): the cumulative count |
| Protocol | Rolling origin over every observed target. Every model is scored on identical targets. Models are fitted once per period; no data after the origin is used (tested by corruption tests) |
| Baselines | Seasonal naive (same hour last week) and the 4-week hour-of-week mean. The strongest baseline, chosen on 2016 per target, is the hour-of-week mean for every target |

## 3. Arrival forecasting performance

### 3.1 Mean absolute error (arrivals) — 2016 validation

| Model | h1 | h4 | h6 | h12 | h24 | Next 4 h | Next 6 h | Next 12 h | Next 24 h |
|---|---|---|---|---|---|---|---|---|---|
| Seasonal naive | 2.212 | 2.212 | 2.212 | 2.212 | 2.212 | 4.473 | 5.471 | 7.929 | 11.623 |
| Hour-of-week mean (baseline) | 1.787 | 1.787 | 1.787 | 1.787 | 1.787 | 3.664 | 4.539 | 6.685 | 9.958 |
| **ProfileLevel** | 1.617 | 1.617 | 1.617 | 1.618 | 1.618 | **3.345** | **4.162** | **6.133** | **9.171** |
| OffsetGLM | 1.616 | 1.616 | 1.616 | 1.617 | 1.617 | 3.372 | 4.208 | 6.234 | 9.545 |
| Poisson GLM | 1.622 | 1.623 | 1.624 | 1.623 | 1.622 | 3.384 | 4.234 | 6.353 | 9.820 |
| Negative binomial GLM | 1.616 | 1.618 | 1.618 | 1.619 | 1.618 | 3.394 | 4.257 | 6.401 | 9.821 |
| SARIMA | 1.623 | 1.625 | 1.625 | 1.625 | 1.625 | 3.413 | 4.288 | 6.393 | 9.798 |
| XGBoost (5 seeds) | 1.618 | 1.620 | 1.620 | 1.619 | 1.622 | 3.358 | 4.199 | 6.233 | 9.401 |
| LSTM (5 seeds) | 1.620 | 1.618 | 1.617 | 1.617 | 1.620 | 3.410 | 4.269 | 6.332 | 9.641 |

### 3.2 R² — 2016 validation

| Model | h1–h24 | Next 4 h | Next 6 h | Next 12 h | Next 24 h |
|---|---|---|---|---|---|
| Seasonal naive | −0.13 | 0.48 | 0.58 | 0.57 | −0.21 |
| Hour-of-week mean | 0.28 | 0.65 | 0.71 | 0.70 | 0.13 |
| **ProfileLevel** | 0.42 | **0.71** | **0.76** | **0.75** | **0.25** |
| OffsetGLM | 0.42 | 0.71 | 0.75 | 0.74 | 0.20 |
| Poisson GLM | 0.41 | 0.70 | 0.74 | 0.72 | 0.14 |
| Negative binomial GLM | 0.41 | 0.70 | 0.74 | 0.72 | 0.14 |
| SARIMA | 0.41 | 0.69 | 0.74 | 0.72 | 0.13 |
| XGBoost | 0.41–0.42 | 0.71 | 0.75 | 0.74 | 0.22 |
| LSTM | 0.41–0.42 | 0.70 | 0.74 | 0.73 | 0.18 |

### 3.3 Improvement over the strongest baseline, intervals and latency (2016)

| Model | Gain vs baseline, h1 / next 4 h / next 24 h | 95 % coverage, h1 / next 24 h | Latency, median ms |
|---|---|---|---|
| ProfileLevel | **+9.5 % / +8.7 % / +7.9 %** | 0.977 / 0.961 | **8** |
| OffsetGLM | +9.6 % / +8.0 % / +4.1 % | 0.974 / 0.960 | 33 |
| XGBoost | +9.4 % / +8.3 % / +5.6 % | 0.976 / 0.965 | 34 |
| LSTM | +9.4 % / +6.9 % / +3.2 % | 0.975 / 0.962 | 60 |
| Poisson GLM | +9.2 % / +7.6 % / +1.4 % | 0.973 / 0.954 | 36 |
| Negative binomial GLM | +9.6 % / +7.4 % / +1.4 % | 0.976 / 0.939 | 36 |
| SARIMA | +9.2 % / +6.8 % / +1.6 % | 0.938 / 0.938 | 675 |
| Seasonal naive | −23.8 % / −22.1 % / −16.7 % | 0.959 / 0.945 | 13 |

Latency is the median for one forecast origin producing every hour and window, measured on an Apple M4 Pro.
Hourly Poisson intervals over-cover (95 % nominal → ≈ 0.97; 80 % → 0.87–0.89) because counts are discrete. SARIMA's
Gaussian intervals under-cover.

### 3.4 2017 test year (exploratory)

| Model | h1 MAE | Next 4 h | Next 24 h | R² h1 / next 24 h |
|---|---|---|---|---|
| ProfileLevel | 1.719 | 3.491 | 9.214 | 0.43 / 0.06 |
| OffsetGLM | 1.713 | 3.504 | 9.501 | 0.43 / −0.00 |
| XGBoost | 1.720 | 3.525 | 9.373 | 0.43 / 0.03 |
| LSTM | 1.712 | 3.531 | 9.806 | 0.43 / −0.06 |
| Negative binomial GLM | 1.713 | 3.522 | 9.574 | 0.42 / −0.01 |
| Poisson GLM | 1.719 | 3.512 | 9.560 | 0.42 / −0.01 |
| SARIMA | 1.724 | 3.560 | 9.785 | 0.42 / −0.03 |
| Hour-of-week mean | 1.908 | 3.882 | 10.269 | 0.29 / −0.14 |
| Seasonal naive | 2.386 | 4.829 | 12.697 | −0.13 / −0.76 |

ProfileLevel again has the lowest MAE on every cumulative window. The LSTM is 0.007 MAE better than ProfileLevel
at hours 1–6 in 2017 but not in 2016, so it is not treated as an improvement. The 24-hour R² is near zero in a year
whose level is about 11 % above 2016.

## 4. Demand-level classification

**Definitions.** Each target is labelled *Low* below the 25th percentile of its training-period distribution,
*High* above the 75th, and *Moderate* otherwise. Ties at integer thresholds count as Moderate. The thresholds
were declared before evaluation and never tuned. These classes describe **expected load**, which is largely
predictable from time of day. They are not unexpected surges (§6).

| Target | Thresholds q25 / q75 (fit 2014–15) | Class shares L/M/H %: training → 2016 → 2017 |
|---|---|---|
| Single hour | 2 / 5 | 19/56/24 → 16/52/32 → 13/59/27 |
| Next 4 h | 9 / 21 | 21/57/22 → 17/50/33 → 17/44/39 |
| Next 6 h | 15 / 30 | 24/52/24 → 19/44/38 → 17/40/43 |
| Next 12 h | 35 / 56 | 23/52/24 → 14/48/39 → 10/45/45 |
| Next 24 h | 83 / 100 | 23/52/25 → 5/37/58 → 1/21/78 |

The 2017 shares use thresholds refitted on 2014–16. Shares drift towards High as volume grows.

Macro F1 / balanced accuracy. Each method was selected on 2016; 2017 is exploratory. The gain is the macro-F1 gain
over the calendar baseline (most frequent training class for that hour of the week), with its block-bootstrap
95 % CI.

| Target | Best derived from forecasts, 2016 [gain, CI] | Best dedicated classifier, 2016 | Calendar baseline, 2016 | Best derived, 2017 |
|---|---|---|---|---|
| Hour 1 | 0.565 / 0.598 [+0.099, +0.086 to +0.111] | 0.501 / 0.485 (logistic) | 0.466 / 0.480 | 0.553 / 0.570 |
| Hour 24 | 0.565 / 0.598 [+0.099, +0.086 to +0.111] | 0.498 / 0.483 (logistic) | 0.466 / 0.480 | 0.547 / 0.562 |
| Next 4 h | 0.703 / 0.706 [+0.114, +0.096 to +0.134] | 0.684 / 0.684 (logistic) | 0.588 / 0.619 | 0.715 / 0.728 |
| Next 6 h | 0.748 / 0.752 [+0.105, +0.087 to +0.123] | 0.739 / 0.746 (XGBoost) | 0.643 / 0.669 | 0.760 / 0.764 |
| Next 12 h | 0.709 / 0.714 [+0.066, +0.048 to +0.085] | 0.706 / 0.700 (XGBoost) | 0.643 / 0.678 | 0.699 / 0.693 |
| Next 24 h | 0.449 / 0.447 [+0.238, +0.199 to +0.273] | 0.430 / 0.444 (logistic) | 0.211 / 0.343 | 0.350 / 0.354 |

Per-class precision, recall and F1, weighted F1, accuracy and confusion matrices for every method are in
`reports/classification/`.

Findings:
- **Converting a good count forecast into classes beats learning the classes directly**, on every target.
- The calendar baseline never predicts High for 2017 hours, so part of the gain is level tracking.
- **The 24-hour classes are degenerate.** With fixed thresholds and growing volume, 78 % of 2017 totals are High,
  and no method meaningfully beats always predicting High. The thresholds were left as declared.

## 5. What the models rely on (feature importance)

These are measures of model reliance, not causal effects.

- **XGBoost (SHAP, next hour):** hour of day carries about 60–65 % of the attribution and the recent level 9–16 %
  (depending on the SHAP reference point for the level offset). Lagged counts carry about 10 %. For the 24-hour
  total, the level and recent window sums dominate.
- **GLMs:** the hour-of-week block explains about 76 % (Poisson GLM) to 95 % (OffsetGLM) of the
  linear-predictor variance.
- **LSTM (integrated gradients):** about 76 % of the attribution goes to the hour-of-day inputs. It needs about a
  week of history, which it uses to estimate the level rather than short-term dynamics.
- **ProfileLevel:** the profile explains about 98 % of the log-forecast variance for single hours, and the level
  about 71 % for the 24-hour total.
- **Ablations (research repository):** removing calendar features worsens deviance by 11–13 %, and removing the
  level by up to 41 % for 24-hour totals. Lagged history, rolling statistics and weather can be removed for hourly
  targets without measurable loss.
- **Weather** (lagged or even observed at the target hour) has no measurable effect: Δ MAE ≤ 0.002.

## 6. Surge detection (research repository; kept separate)

A *surge* there was defined against expectation: an hour above the 95th percentile of the same hour of day over the
trailing eight weeks.

- **Point forecasts never cross a 95th-percentile threshold, so their surge F1 is 0 by construction.** Probability
  scores at a fixed 10 % alert rate reach F1 ≈ 0.17 for single hours and ≈ 0.24–0.25 for 24-hour totals. For the
  best-F1 models (Poisson GLM for single hours, ProfileLevel for 24-hour totals) precision is 0.13–0.19, so about
  4 in 5 alerts are false: 13–17 false alarms per week. The LSTM alerts less often and is more precise but finds
  fewer surges. For 24-hour totals its precision is 0.24, with 7 false alarms per week and recall 0.19.
- **Hourly surges behave like random noise.** 443 surge hours in 2017 formed 418 episodes. Back-to-back surges
  occurred as often as chance predicts. Missed surges look like ordinary hours (every input |SMD| < 0.3).
- **A perfect day-level signal would barely help** (+0.003 PR-AUC). External day-level covariates are therefore
  unlikely to fix hourly surge detection. Real-time operational data (ambulance arrivals, triage queue, occupancy)
  is the untested candidate.
- **A calendar-only score out-recalls the models on 24-hour surge episodes.** Much of the apparent window "skill"
  is weekday predictability.

## 7. Quality assurance

- **Independent review** (`docs/REVIEW.md`): no critical or high findings and no data leakage; 1 medium and 13 low
  findings, all resolved or documented with a rationale.
  - Corruption tests overwrite every value after the forecast origin. They show no model's forecasts change, for
    all 9 production models, both backtests, the classification pipeline and the serving path.
  - 640 regression and 256 classification numbers were independently recomputed and match the reports.
- **Determinism:** retraining produces byte-identical artifacts (28 files, including the LSTM on MPS).
- **Tests:** 167 pass, including the review tests.
- **Earlier research audits:**
  - Weak baselines had overstated "ML beats naive"; the conclusion changed once ProfileLevel was added.
  - Mean forecasts were scored on a median-optimal metric. The choice of point forecast moves MAE by more than the
    gap between models.
  - Rankings below the resolution of one test year should not be interpreted.
  - Both audits are in the private research repository.

## 8. Limitations

- One arrival series, with unknown site composition (possibly three hospitals) and an undocumented definition of
  "arrival". There are no occupancy, acuity, boarding or staffing data.
- One test year, already inspected, so every 2017 result is exploratory and there is no clean held-out year.
- Artifacts are frozen at 2016. Volume grows ≈ 9 %/yr, and there is no drift monitoring or retraining.
- Fixed demand-class thresholds drift with growth (see the 24-hour classes).
- Hourly intervals over-cover because counts are discrete. SARIMA intervals under-cover.

## 9. Sources

Reproduction commands are in `README.md`. Numbers come from `reports/regression/comparison_{val,test}.csv`,
`reports/classification/`, `reports/feature_importance/`, and `reports/surge/model_metrics_surge_test.csv` (copied
from the research repository). The ablation, weather, surge-episode, and audit findings in sections 5–7 come from
the private research repository. Literature is listed in `docs/REFERENCES.md`.
