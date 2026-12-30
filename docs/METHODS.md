# Methods

No model here reproduces a paper. "Related work" names the publication whose idea a model draws on; full
citations and access notes are in [`REFERENCES.md`](REFERENCES.md). Hyperparameters are those of DECISIONS P3
(no retuning). Seed 0.

Strategies: **direct** = one model per horizon and per window; **multi-output** = one network for all 24 hours;
a window total for the others is the sum of hourly means or the exact state-space sum.

Intervals: Poisson for single hours and, for windows, negative binomial with Var = φ_W · mean, where φ_W is
estimated from training data only (refit without the last six months of the fitting frame, then Pearson
dispersion of non-overlapping windows in them). Exceptions are stated below.

| Name | What it implements | Related work |
|---|---|---|
| `seasonal_naive` | Same hour one week earlier (fallbacks: two weeks earlier, training hour-of-week mean). Empirical training-residual quantiles by hour of day | Recommended baseline |
| `how_mean` | Mean of the same hour of week over 4 weeks; where it is 0 the interval law uses 0.1 × the training hour-of-week mean | Matteson 2011 (**EMS calls**; its industry method without the prior-year terms) |
| `profile_level` | Training hour-of-week profile × (mean of the last 336 h / training mean). The estimator is a baseline from the research repository's audit, not a published method | Matteson 2011 (**EMS calls**, not ED arrivals) |
| `offset_glm` | Direct Poisson GLM on hour-of-week, month and holiday with an offset for the trailing 168 h level; α = 1e-5 | Matteson 2011 |
| `poisson_glm` | Direct Poisson GLM on lagged counts, rolling statistics and calendar; α = 1e-3 | Matteson 2011; Zhang 2022 (calendar features) |
| `negbin_glm` | NB2 regression, α fitted by maximum likelihood (its own interval law, no φ_W); reduced calendar (hour × weekend, month, holiday) | Cameron and Trivedi 1986 (NB2) |
| `sarima` | SARIMA (1,0,1)(1,1,1)[24], exact multi-step and window-sum variance; Gaussian intervals clipped at 0 | Choudhury and Urena 2020 (hourly ARIMA on this dataset, with a different order) |
| `xgboost` | Direct gradient boosting, Poisson objective, depth 3, learning rate 0.1, min child weight 20, counts divided by the origin-time level (`level_eps` 0), early stopping on the last 13 training weeks then refit. Cumulative-window models use depth 4 and learning rate 0.05 (`window_params`, DECISIONS P7) | Chen and Guestrin 2016; Porto and Fogliatto 2024 (daily); Hu 2023 (shift level, abstract only); Zhang 2022 |
| `lstm` | 1-layer LSTM, 32 units, last 168 h in, 24 means out, mean scaling, Poisson loss, lr 3e-3 | Hochreiter and Schmidhuber 1997; Zhang 2022 |

The window dispersion φ_W is a project choice, not a published method.
