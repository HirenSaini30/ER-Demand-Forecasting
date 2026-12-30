# Data

## Provenance

| Item | Value |
|---|---|
| File | `data/raw/iowa_ed_hourly.xlsx` ("Supplementary file 1.xlsx") |
| Source | Dryad doi:10.5061/dryad.q57d4g4, mirrored as Zenodo record 5021567 |
| URL | https://zenodo.org/records/5021567/files/Supplementary%20file%201.xlsx?download=1 |
| Licence | **CC0 1.0** (Dryad record, via the DataCite API; the Zenodo mirror is assumed to carry the same terms) |
| Bytes | 268,031 |
| sha256 | `6e9f8a4386fd05103e6f95add37ec62df3a7709efb3335d466b06ce75ad5e34f` |

`scripts/download_data.py` skips a present file with the right hash and writes nothing on a mismatch. `data/` is
git-ignored; `load_hourly(refresh=True)` regenerates the parquet cache.

The series is from UnityPoint Health, Des Moines, Iowa. The source preprint (arXiv:1901.02714) says data were
collected from three hospitals, so site composition is unknown. The definition of an "arrival" is not documented.
The file has observations through 2017-12-30, although the source paper states Jan 2014 – Aug 2017.

## Schema

`erdf.data.load_hourly()`: index `ts` (naive local clock, hourly, 2014-01-01 00:00 … 2017-12-31 23:00, 35,064
rows), column `y` (arrivals in the hour starting at `ts`; NaN = missing).

Raw layout: one-sheet Excel pivot. Rows: a year label then "12 AM" … "11 PM". Columns: day labels ("1-Jan")
alternating with daily totals; the month abbreviation is in header row index 3.

## Missing-data rules

A blank cell on a present day is **0 arrivals**. These are **missing** (NaN), never zero:

1. Every calendar month-end day, and 29 Feb 2016 (no data in the extract).
2. Four "stub" days holding a single 00:00 record: 2014-08-31, 2014-11-30, 2015-04-30, 2016-07-30.
3. The 02:00 hour on the four US spring-forward days (it does not exist on the local clock).

Total: 1,180 missing hours (3.4 %). Raw grand total 142,005; after dropping the stubs 142,001.
The fall-back 01:00 cell covers two real hours and is kept as is. No result covers month-end days.

## Descriptive facts

| Year | Total arrivals | Observed hours | Mean / hour |
|---|---|---|---|
| 2014 | 31,214 | 8,471 | 3.685 |
| 2015 | 33,746 | 8,471 | 3.984 |
| 2016 | 36,509 | 8,471 | 4.310 |
| 2017 | 40,532 | 8,471 | 4.785 |

Volume grows about 9 % a year (+30 % from 2014 to 2017), so a frozen model drifts. Weather is not used
(DECISIONS P1).
