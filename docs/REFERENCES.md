# References

DOIs were checked against Crossref, the dataset record against DataCite, and preprints against arXiv. This project
claims no novel method, and no model reproduces a paper.

## Data

Choudhury A, Urena E. Forecasting hourly emergency department arrival using time series analysis (dataset). Dryad,
2020. [doi:10.5061/dryad.q57d4g4](https://doi.org/10.5061/dryad.q57d4g4). CC0 1.0.

## Techniques implemented from the literature

### Forecasting studies

| Study | What it influenced | Read |
|---|---|---|
| Matteson DS, McLean MW, Woodard DB, Henderson SG. Forecasting emergency medical service call arrival rates. *Ann Appl Stat.* 2011;5(2B):1379–1406. [doi:10.1214/10-AOAS442](https://doi.org/10.1214/10-AOAS442), [arXiv:1107.4919](https://arxiv.org/abs/1107.4919) | Poisson counts over an hour-of-week structure; the same-hour average of recent weeks as a baseline (`how_mean`). Studies ambulance calls, not ED arrivals | Full text |
| Choudhury A, Urena E. Forecasting hourly emergency department arrival using time series analysis. *Br J Healthc Manag.* 2020;26(1):34–43. [doi:10.12968/bjhc.2019.0067](https://doi.org/10.12968/bjhc.2019.0067); preprint [arXiv:1901.02714](https://arxiv.org/abs/1901.02714) | An hourly ARIMA arm on the same data (`sarima`, with a different order) | Published version: abstract only. Preprint: full text |
| Zhang Y, Zhang J, Tao M, Shu J, Zhu D. Forecasting patient arrivals at emergency department using calendar and meteorological information. *Appl Intell.* 2022;52(10):11232–11243. [doi:10.1007/s10489-021-03085-9](https://doi.org/10.1007/s10489-021-03085-9) | Calendar features; tree ensembles and an LSTM for hourly arrivals | Full text |
| Porto BM, Fogliatto FS. Enhanced forecasting of emergency department patient arrivals using feature engineering approach and machine learning. *BMC Med Inform Decis Mak.* 2024;24:377. [doi:10.1186/s12911-024-02788-6](https://doi.org/10.1186/s12911-024-02788-6) | Gradient boosting on timestamp-derived features (daily data) | Full text |
| Hu Y, Cato KD, Chan CW, Dong J, Gavin N, Rossetti SC, Chang BP. Use of real-time information to predict future arrivals in the emergency department. *Ann Emerg Med.* 2023;81(6):728–737. [doi:10.1016/j.annemergmed.2022.11.005](https://doi.org/10.1016/j.annemergmed.2022.11.005) | Recent arrival counts as predictors (lag features) | Abstract only |

### Methods

Original publications for methods used here, mostly through libraries.

| Publication | Use in this project |
|---|---|
| Cameron AC, Trivedi PK. Econometric models based on count data. Comparisons and applications of some estimators and tests. *J Appl Econom.* 1986;1(1):29–53. [doi:10.1002/jae.3950010104](https://doi.org/10.1002/jae.3950010104) | Negative binomial (NB2) regression |
| Hochreiter S, Schmidhuber J. Long short-term memory. *Neural Comput.* 1997;9(8):1735–1780. [doi:10.1162/neco.1997.9.8.1735](https://doi.org/10.1162/neco.1997.9.8.1735) | `lstm` |
| Chen T, Guestrin C. XGBoost. *Proc. KDD.* 2016:785–794. [doi:10.1145/2939672.2939785](https://doi.org/10.1145/2939672.2939785) | `xgboost` and the dedicated XGBoost classifier |
| Gneiting T, Raftery AE. Strictly proper scoring rules, prediction, and estimation. *J Am Stat Assoc.* 2007;102(477):359–378. [doi:10.1198/016214506000001437](https://doi.org/10.1198/016214506000001437) | Interval score |
| Sundararajan M, Taly A, Yan Q. Axiomatic attribution for deep networks. 2017. [arXiv:1703.01365](https://arxiv.org/abs/1703.01365) | Integrated gradients for the LSTM |
| Lundberg SM, Erion G, Chen H, et al. From local explanations to global understanding with explainable AI for trees. *Nat Mach Intell.* 2020;2(1):56–67. [doi:10.1038/s42256-019-0138-9](https://doi.org/10.1038/s42256-019-0138-9) | TreeSHAP for XGBoost |

## Project-specific adaptations

These are choices made for this project, not methods taken from a publication.

- **ProfileLevel:** the training hour-of-week profile × the ratio of the last 336 hours' mean to the training mean.
  It began as a diagnostic baseline in earlier private research. The name is local to this project.
- **Window dispersion:** negative binomial intervals for cumulative totals, with one dispersion factor per window
  length, estimated on the last six months of the training data by a model fitted without them.
- **Level normalisation and offsets:** XGBoost divides counts by the recent level; OffsetGLM uses the log level as
  an offset.
- **Demand classes:** Low, Moderate, and High from training-period quartiles.
- **Evaluation protocol:** chronological splits, selection on 2016 only, identical targets for every model, block
  bootstrap confidence intervals, tests that overwrite data after the forecast origin, and the exploratory label on
  2017.
