import io
import sys
from pathlib import Path

import pandas as pd
import pytest

from erdf import data

pytestmark = [pytest.mark.data, pytest.mark.skipif(not data.RAW.exists(), reason="dataset not downloaded")]


@pytest.fixture(scope="module")
def df():
    return data.parse_raw()


def test_raw_grand_total():
    assert data.raw_total() == data.GRAND_TOTAL == 142005


def test_year_totals_after_dropping_stub_days(df):
    stubs = {2014: 2, 2015: 1, 2016: 1, 2017: 0}  # single-record stub days are NaN
    by_year = df.y.groupby(df.index.year).sum()
    for yr, tot in data.YEAR_TOTALS.items():
        assert by_year[yr] == tot - stubs[yr]
    assert df.y.sum() == data.GRAND_TOTAL - 4


def test_index_continuous_hourly_and_non_negative(df):
    assert df.index.equals(pd.date_range("2014-01-01", "2017-12-31 23:00", freq="h")) and len(df) == 35064
    assert df.index.tz is None and df.y.dtype == "float64" and (df.y.dropna() >= 0).all()


def test_zero_vs_missing_rule(df):
    month_end = df.index.normalize() == df.index.normalize() + pd.offsets.MonthEnd(0)
    assert df.y[month_end].isna().all()
    assert df.y["2016-02-29"].isna().all() and df.y["2016-07-30"].isna().all()
    missing_days = df.y.groupby(df.index.normalize()).apply(lambda s: s.isna().all())
    assert missing_days.sum() == 49
    ok = df.y[~df.index.normalize().isin(missing_days[missing_days].index)]
    assert ok.isna().sum() == 4  # spring-forward 02:00
    assert (ok == 0).sum() > 1500 and (ok.dropna() == 0).mean() < 0.1  # blank cells became zeros
    for ts in ("2014-03-09 02:00", "2015-03-08 02:00", "2016-03-13 02:00", "2017-03-12 02:00"):
        assert pd.isna(df.y[ts])


def test_cache_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "CACHE", tmp_path / "c.parquet")
    pd.testing.assert_frame_equal(data.load_hourly(), data.load_hourly(), check_freq=False)


def test_download_refuses_checksum_mismatch(tmp_path, monkeypatch):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import download_data

    monkeypatch.setattr(download_data, "urlopen", lambda *a, **k: io.BytesIO(b"not the file"))
    assert download_data.main(tmp_path / "x.xlsx") == 1 and not (tmp_path / "x.xlsx").exists()
    monkeypatch.setattr(download_data, "urlopen", None)  # a present, correct file must not be fetched again
    assert download_data.main(data.RAW) == 0
