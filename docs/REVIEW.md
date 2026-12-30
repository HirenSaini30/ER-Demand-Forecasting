# Independent review

A separate AI coding agent (Claude Code) wrote this review. Two things changed afterwards: the sample Streamlit app
was removed from the repository, and so was the `docs/PROGRESS.md` working file. Findings that mention them are
kept as a record.

Research-informed prototype, not clinically validated. This review covers the code, the data-leakage risks, the
metrics and how they are reported. Scope: everything in `src/erdf/`, `scripts/`, `tests/`, `reports/`, the docs,
and a read-only comparison with the research repository's `docs/MODEL_PERFORMANCE.md`. I did not modify
`src/`, `scripts/`, the existing tests or `reports/`. New tests are in `tests/review/`.

## Summary

- **No critical or high findings.** No leakage was found. The corruption tests run the **production**
  configurations, fitted on the real 2014–15 frame, at two cut points inside 2016. They cover `backtest_hourly`
  (h = 1, 24), `backtest_windows` (W = 4, 24), derived class probabilities, both dedicated classifiers, the three
  classification baselines and the serving path of every trained artifact. Every forecast with origin ≤ cut stays
  identical (within float tolerance) for all 9 models. Each test also checks that it is not vacuous: (a) the same
  check catches a model that looks one hour past the origin, and (b) for every model, forecasts made after the
  cut do change.
- **Metrics in the reports were recomputed independently**: 640 regression cells (8 models × 2 splits × 5
  targets × 8 metrics; for XGBoost and LSTM, the mean over seeds 0–4), max |diff| 2.8e-14. 256 classification
  cells checked against sklearn (8 methods × 4 targets × 2 splits), max |diff| 5.0e-6, which is the 5-decimal
  rounding of the CSV. Confusion matrices match exactly.
- **Target alignment verified by brute force.** h is the single hour origin + h. W is y[o+1] + … + y[o+W]. The
  target set is every observed hour, or every fully observed window, inside the split. Target sets are identical
  for all 34 prediction files per split and between regression and classification.
- **Determinism**: `scripts/train.py` was run twice (via `train.main` into two temp dirs). The SHA-256 of all 28
  artifact files is identical between the runs, and identical to the existing `artifacts/`. This
  includes the LSTM fitted on MPS. A fresh val backtest of `profile_level`, `offset_glm`, `how_mean` and
  `xgboost` reproduces the saved predictions exactly (max |diff| 0).
- **Secret scan** (tree without `.venv`, `.git`, caches, `uv.lock`; patterns for keys, tokens, private keys, AWS,
  GitHub, OpenAI, Slack, Google): **no secrets**. The only hits are the `.gitignore` patterns themselves. There are
  no `.env`, `.pem`, `.key`, `.pkl` or `.joblib` files. A local path in a since-removed working file is
  finding L4.
- `uv run pytest -q`: **156 passed** (114 existing + 42 review). The suite now takes about 160 s; the review
  corruption tests account for about 140 s.

## Findings

| id | severity | file:line | finding | evidence | fix | status |
|---|---|---|---|---|---|---|
| M1 | medium | `.gitignore:13` | `*.parquet` ignores `reports/predictions/**` (39 MB) and `reports/classification/classes_*.parquet` (13 MB). These files back every reported number and are the inputs of `evaluate_regression.py metrics`, `evaluate_classification.py report` and `make_regression_figures.py`. A clone therefore cannot re-derive or audit any table without the full refit (about 10+ min), and `tests/review/test_review_reports.py` skips. | `git check-ignore -v reports/predictions/val/lstm_hour_seed0.parquet` → `.gitignore:13:*.parquet` | Add `!reports/**/*.parquet` (or commit a compact metrics-only subset), or state in README that `reports/` tables need `evaluate_*.py predict` first | verified |
| L1 | low | `docs/RESULTS_REGRESSION.md:58` | "Hourly Poisson intervals over-cover (80 % nominal: about 0.87–0.89 for the count models)" leaves out `how_mean`, which is a Poisson count model at 0.837 (val) / 0.826 (test). The other count models range from 0.869 to 0.885. | `comparison_{val,test}.csv` `cov80`, kind = hour | "about 0.87–0.89 (HourOfWeekMean 0.83–0.84)" | verified |
| L2 | low | `docs/METHODS.md:23` | The xgboost row gives only the hourly settings (depth 3, lr 0.1). Window models use depth 4, lr 0.05 (DECISIONS P7, `src/erdf/models/gbm.py:35`, artifact manifest `window_params`). | `artifacts/xgboost/manifest.json` | Add "windows: depth 4, lr 0.05 (P7)" | verified |
| L3 | low | `README.md:37-44`, layout table | Results and app sections (the app was later removed) are still placeholders ("Not yet produced"), although `reports/` exists. The layout table lists only 2 of 6 scripts. | file content | Lead consolidates README (planned in PROGRESS) | verified |
| L4 | low | `docs/PROGRESS.md` (since removed) | Stale working notes, including a local file path. | file content | Update or remove | verified |
| L5 | low | `README.md:21-26` | The quick-start Python snippet fails under plain `uv run python` in this environment (`ModuleNotFoundError: No module named 'erdf'`, because the editable `.pth` carries the macOS `hidden` flag). The README documents the `PYTHONPATH=src` workaround; with it, the snippet runs and returns the forecasts shown. The ARCHITECTURE evaluation snippet also runs with `PYTHONPATH=src` (ProfileLevel val MAE h=1 1.6169, matching the tables). | `ls -lO .venv/.../_editable_impl_erdf.pth` → `hidden` | Optionally add the research repo's `sitecustomize.py` shim, or show `PYTHONPATH=src` in the snippet itself | verified |
| L6 | low | `pyproject.toml:13,15` | `pytest` is a runtime dependency. `scipy` has no lower bound. Every imported third-party package is declared: holidays, matplotlib, numpy, pandas, scipy, sklearn, statsmodels, torch, xgboost, plus implicit openpyxl and pyarrow. `uv lock --check` passes. | grep of imports in `src scripts tests` | Move pytest to a dev group; pin `scipy>=…` | verified |
| L7 | low | `src/erdf/models/lstm.py:166,173` | `model.pt` is torch's zip container, which holds `data.pkl` (pickle). Loading uses `weights_only=True` (restricted unpickler), which DECISIONS P6 allows. It is still not strictly "no pickle". | `unzip -l artifacts/lstm/model.pt` → `model/data.pkl` | Acceptable as is. For zero pickle, switch to safetensors (new dependency, needs a DECISIONS entry) | verified |
| L8 | low | `.gitignore:31-35` | The broad name patterns `*token*`, `*secret*` and `*credential*` would silently ignore legitimate files (e.g. a future `tokenize.py`). `artifacts/` is *not* ignored, so 1.4 MB of models would be committed. Check that this is intended. | file content | Narrow to `*.token`, `secrets.*`, …; decide on `artifacts/` | verified |
| L9 | low | `scripts/evaluate_classification.py:301` | `stage in SPLITS` accepts `train`, which crashes with `ValueError` from `fit_frame` instead of printing the usage message. | code reading | `stage in ("val", "test")` | verified |
| L10 | low | `src/erdf/targets.py:34-37`, `docs/DECISIONS.md:20` | P2 says "origin = last fully observed hour", but hourly targets need not have an observed origin. After a missing month-end day the origin lies in the gap, so the information is older than h. This affects h = 24: 289 of 8,471 targets per split (h = 1: 13). Window origins have the same issue: 13 per W. It is identical for every model, so comparisons stay fair. | `y.reindex(target_index(d, s) - h).isna().sum()` | One sentence in DECISIONS P2 / ARCHITECTURE | verified |
| L11 | low | `docs/DECISIONS.md:56` | P7's "mean window MAE 5.828 vs 5.850" is correct as a citation: it is the mean over seeds 0–2 of research `results/experiments.csv` rows 401–409 (5.8282 / 5.8504). It comes from the research Phase S tuning protocol, though. Under this project's protocol the P7 configuration gives a seed-0 mean window MAE of 5.800, so the two are not comparable, and the "hourly settings" alternative was not re-run here. | recomputed from the research ledger (read-only) | Add "(research Phase S tuning ledger, seeds 0–2)" | verified |
| L12 | low | `src/erdf/models/lstm.py:141` | If the hold-out loss is never finite (NaN in epoch 0), `best_state` stays `None` and `load_state_dict(None)` raises an obscure error. Not observed. | code reading | Raise a clear error, or keep the last state | suspected |
| L13 | low | `tests/test_models.py:38` | The existing leakage test uses tiny configurations with `window_dispersion=None` on a ten-week fit, and checks n = 2 sampled rows per target. Leakage through φ_W estimation or full early stopping would not be exercised. | code reading | Closed by `tests/review/test_review_corruption.py` (production configs, full backtests) | verified (closed) |

No verified bug required an `xfail` test.

## Verified OK

**Leakage**
- Features (`features.py`): every history feature is a positional shift ≥ h. Rolling statistics end at o.
  Same-hour lags use 24·⌈h/24⌉. Window features are the h = 1 features of o + 1, plus the window calendar (known in
  advance) and past window sums that are complete at o (`wsum_1d` shift 24·⌈W/24⌉ ≥ W).
- Targets/origins (`targets.py`): `window_sums` = rolling(W).shift(−W). `window_origins` keeps (o, o+W] inside
  the split.
- Classification thresholds (`classify.py:26`) use only the fitting frame passed in. The corruption test asserts
  that thresholds of `fit_frame(bad)` equal those of `fit_frame(clean)`, and that `DedicatedClassifier.thr` equals
  them.
- Preprocessing: the PoissonGLM/NegBin median imputation, missing indicators and standardisation are fitted on
  training rows (`baselines.py:307-311`). The logreg classifier reuses that state (`classify.py:73`). The NegBin
  column selection is chosen at fit time.
- Early-stopping hold-outs: XGBoost (`gbm.py:100-104`) uses the last 13 training weeks, with window rows purged
  so that no target reaches into the hold-out. The XGB classifier does the same (`classify.py:87-89`). For the
  LSTM (`lstm.py:102-104`), training targets end before the hold-out. All of these are then refit or restored
  inside the training frame.
- φ_W (`window_dispersion.py:40-58`): a deep copy is fitted on the fitting frame minus its last 6 months. φ_W is
  the Pearson dispersion of non-overlapping windows inside those 6 months. Only `train` is passed in.
- SARIMA: `predicted_state[:, o+1]` = E[α_{o+1} | y_≤o]. Resuming from the stored state is exact (existing test).
  The corruption test passes with the production order.
- LSTM: the input window ends at o, the scale is the nanmean of that window + 1, and the calendar is of the input
  hours only.
- Serving (`serving.py:44-52`) reindexes data to NaN after the origin. With production artifacts, a forecast is
  bit-identical whether or not the data after the origin are corrupted (all 9 models).

**Target alignment**: brute-force recomputation of `y` in the saved predictions (hourly = `y[target]`, window = Σ
`y[o+i]`). All origins are complete (every candidate origin with a fully observed window is present). Tables and
figures label "Arrivals in hour h" vs "Total arrivals over next W hours". The classification `time`/`true` arrays
equal the regression target sets.

**Metrics**: MAE, RMSE, WAPE, R² (SST about the evaluation-period mean, `evaluate.py:125`), bias = mean(ŷ − y),
inclusive coverage, interval score (Gneiting–Raftery, α = 0.05), and improvement over the val-selected baseline
(`how_mean` for all 9 targets, carried to test, also verified in the review tests). The Poisson MAE floor formula
2μ·pmf(⌊μ⌋, μ) is correct. Macro/weighted F1, accuracy, balanced accuracy and confusion matrices match sklearn.
The block bootstrap is paired: the same block starts are used for every model and seed.

**Protocol**: nothing is selected on 2017. The baseline, the "best derived/dedicated" classification methods and
the sample-week model choice are all chosen on validation. Every report, doc and figure title labels 2017
exploratory (checked: `comparison.md` ×2, RESULTS_*, figure titles in both figure scripts, rendered
`mae_by_target_test.png`). Seeds: 0 for all models, 0–4 for XGBoost/LSTM/`clf_xgboost`. P5 thresholds are plain
training quartiles with no tuning. Tie handling is consistent (strict `<`/`>` in `label`; `class_proba` uses
P(Y ≤ ⌈q25⌉−1) and P(Y > ⌊q75⌋); SARIMA uses a continuity correction at ⌊thr⌋ + 0.5). Class distributions are
reported per split and fit period, and match `class_distribution.csv` to the rounding shown.

**Migration fidelity**, compared with research `docs/MODEL_PERFORMANCE.md` (read-only):
- ProfileLevel, OffsetGLM, PoissonGLM and SeasonalNaive val and test MAE are identical at every shared target.
  The research h = 3 is replaced by h = 4 here (PoissonGLM val h4 1.623 is new).
- The seed-0 runs of XGBoost and LSTM reproduce the research numbers exactly, e.g. XGBoost val W 3.361 / 4.203 /
  6.238 / 9.396 and LSTM test W24 9.793. The research production XGBoost already used the Phase S window
  configuration (research `src/edf/serving.py:54`), so P7 continues it.
- The table values for XGBoost and LSTM differ from the research numbers only because they are means over 5 seeds.
- ProfileLevel φ_W in the artifact: 1.04 / 1.08 / 1.11 / 1.29, the same as the research artifact.
- `level_eps` 0 for XGBoost (LSTM keeps its documented mean + 1 scaling), the HoW-mean distribution floor (`baselines.py:108`), the exact SARIMA hourly
  and window-sum variance (re-derived: g_l = Σ_{j<W−l} Z Tʲ R, which matches `sarima.py:115-117`), and the
  `point_type` "mean" are retained.

**Engineering**:
- Artifacts are JSON, XGBoost booster JSON and a torch state_dict loaded with `weights_only=True`. There is no
  pickle/joblib file.
- `.gitignore` covers `data/`, secrets, `.claude/`, `CLAUDE.md` and `.mcp.json` (checked with `git check-ignore`).
- The download script verifies sha256 and writes nothing on mismatch (existing test). `serving.load` rejects
  unknown names (no path escape).
- Every number checked in RESULTS_REGRESSION.md matches `reports/`. That covers both best-model tables (all
  columns, the runner-up and the val baseline), the 26/32 and 23/32 CI counts, the floor ratios (0.2–0.3 % /
  1.0 %), W24 biases, SARIMA coverage, the feature-importance shares (77/76 %, 52/44/19 %, 98/29 %), and the IG
  completeness of 2.5–5.4 %.
- Every number checked in RESULTS_CLASSIFICATION.md matches as well: all 27 per-target rows (macro F1, balanced
  accuracy, gain and CI; the selected method re-derived from val), the threshold/share table, the 2017 h=1
  accuracies 0.600/0.582/0.594, the seasonal-naive gain +0.074, the W24 0.350 vs 0.360, and the claim that the
  calendar mode never predicts High in 2017.
- The docs claim no superiority within the CIs, and no clinical use.

## Review tests

- `tests/review/test_review_corruption.py`: corruption through backtests, the classification pipeline and the
  serving of artifacts, for every model with production configurations, plus a planted one-hour peek that the
  check must catch.
- `tests/review/test_review_reports.py`: an independent recomputation of the regression and classification tables
  from the saved predictions, the baseline-selection protocol, and brute-force target alignment. It skips when the
  git-ignored parquet files are absent (M1).

Reproduce the checks outside pytest: `PYTHONPATH=src uv run pytest -q tests/review`. For determinism, run
`train.main(list(MODELS), <tmpdir>)` twice and compare `shasum -a 256` of the files.

## Resolution (2026-12-29)

| id | Status | Resolution |
|---|---|---|
| M1 | kept by design | Prediction parquet files contain observed counts and stay git-ignored like the raw data (user instruction); they regenerate with the evaluation scripts. DECISIONS P8. |
| L1 | fixed | `docs/RESULTS_REGRESSION.md` now states the hour-of-week mean's 0.83–0.84 coverage. |
| L2 | fixed | `docs/METHODS.md` xgboost row lists the window settings (depth 4, lr 0.05). |
| L3 | fixed | README results, figures and reproduction sections written. |
| L4 | fixed | `docs/PROGRESS.md` was later removed. |
| L5 | documented | README explains the `PYTHONPATH=src` workaround for the macOS hidden-`.pth` issue. |
| L6 | fixed | `pytest` moved to the `dev` dependency group; `scipy>=1.18`; lockfile regenerated. |
| L7 | documented | DECISIONS P8: `.pt` uses a pickle stream inside torch's zip container, loaded with `weights_only=True`. |
| L8 | fixed | Broad `*token*` / `*secret*` / `*credential*` patterns replaced by specific credential filenames; artifacts intentionally tracked (DECISIONS P8). |
| L9 | fixed | `scripts/evaluate_classification.py` accepts only `val`, `test`, `report`; others print the usage message. |
| L10 | documented | DECISIONS P8: origins inside missing days (~3 % at h = 24), identical for all models. |
| L11 | documented | DECISIONS P8: P7's numbers are research-protocol tuning values. |
| L12 | fixed | `LSTMForecaster.fit` raises a clear error if the hold-out loss is never finite. |
| L13 | covered | `tests/review/test_review_corruption.py` exercises production configurations, φ_W and full early stopping. |
