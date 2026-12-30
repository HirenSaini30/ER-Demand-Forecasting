"""Parse the Iowa ED hourly pivot table into a continuous hourly series.

Raw layout (docs/DATA.md): rows = year block ("2014".."2017") then 24 hour labels; columns = day labels
("1-Jan") alternating with "<day> Total" subtotal columns; month abbreviation sits in header row 3.
Blank cell on a present day = 0 arrivals. Calendar days with no column, or the last day of a month that is
entirely blank, are MISSING (NaN).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "iowa_ed_hourly.xlsx"
CACHE = ROOT / "data" / "processed" / "iowa_hourly.parquet"
YEARS = (2014, 2015, 2016, 2017)
GRAND_TOTAL = 142005
YEAR_TOTALS = {2014: 31216, 2015: 33747, 2016: 36510, 2017: 40532}
_HOURS = [f"{(h % 12) or 12} {'AM' if h < 12 else 'PM'}" for h in range(24)]


def _read_pivot(path: Path = RAW) -> pd.DataFrame:
    """Return long frame (year, month, day, hour, value) for all present day columns (value NaN if blank)."""
    raw = pd.read_excel(path, header=None, sheet_name=0)
    labels, months = raw.iloc[2], raw.iloc[3]
    cols = [j for j in range(1, raw.shape[1])
            if isinstance(labels[j], str) and "-" in labels[j] and "Total" not in labels[j]
            and labels[j] != "<1/1/14" and isinstance(months[j], str)]
    recs = []
    first = raw[0].astype(str)
    for year in YEARS:
        start = first[first == str(year)].index[0]
        assert list(first[start + 1:start + 25]) == _HOURS, f"unexpected hour rows for {year}"
        for j in cols:
            day = int(labels[j].split("-")[0])
            col = pd.to_numeric(raw.iloc[start + 1:start + 25, j]).to_numpy()
            for h in range(24):
                recs.append((year, months[j], day, h, col[h]))
    long = pd.DataFrame(recs, columns=["year", "mon", "day", "hour", "v"])
    long["date"] = pd.to_datetime(long.year.astype(str) + "-" + long.mon + "-" + long.day.astype(str),
                                  format="%Y-%b-%d", errors="coerce")
    assert long.date.notna().all()
    return long


def parse_raw(path: Path = RAW) -> pd.DataFrame:
    """Parse the pivot into the hourly frame with column `y` (NaN = missing)."""
    long = _read_pivot(path)
    idx = pd.date_range("2014-01-01", "2017-12-31 23:00", freq="h", name="ts")
    s = pd.Series(long.v.to_numpy(), index=long.date + pd.to_timedelta(long.hour, unit="h"))
    s = s.reindex(idx)
    present_day = pd.Series(idx.normalize().isin(long.date.unique()), index=idx)  # column exists
    month_end = idx.normalize() == (idx.normalize() + pd.offsets.MonthEnd(0))
    # Normal days have >= 8 non-blank cells (min observed 15); month-end/short columns carry 0-1 stray records.
    stub = s.notna().groupby(idx.normalize()).transform("sum") < 8
    # Missing: month-end days (D2), stub days (<8 non-blank cells: 2014-08-31, 2014-11-30, 2015-04-30,
    # 2016-07-30, each a single record: 22:00 on 2014-08-31, else 00:00), days with
    # no column (29 Feb 2016). Other blanks -> 0.
    missing_day = ~present_day | month_end | stub
    y = s.fillna(0.0).astype(float)
    y[missing_day.to_numpy()] = np.nan
    # DST: the 02:00 hour on spring-forward days does not exist on the local clock (blank in all 4 years, see DATA.md).
    gap = idx.tz_localize("America/Chicago", nonexistent="NaT", ambiguous=True).isna()
    y[gap] = np.nan
    return y.to_frame("y")


def raw_total(path: Path = RAW) -> int:
    """Sum of all numeric cells in the day columns, including the stray 2014-08-31 record."""
    return int(_read_pivot(path).v.sum())


def load_hourly(refresh: bool = False) -> pd.DataFrame:
    """Continuous hourly frame, index `ts` (naive local clock), column `y`. Cached as parquet."""
    if CACHE.exists() and not refresh:
        return pd.read_parquet(CACHE)
    df = parse_raw()
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(CACHE)
    return df
