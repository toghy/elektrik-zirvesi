import importlib
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.calendar_tr import daily_calendar
from src.data import clean
from src.features import build_features
from src.peaks import peak_threshold

download = importlib.import_module("1_download_data")


def sample(start="2025-01-01", days=120):
    i = pd.date_range(start, periods=days * 24, freq="h")
    noise = np.random.default_rng(0).normal(0, 500, len(i))
    return pd.Series(35000 + 5000 * np.sin(i.hour / 24 * 6.28) + noise, index=i)


def test_no_leakage():
    """Removing consumption from D-1 onwards must not change the features of day D."""
    s = sample()
    for day in ("2025-03-10", "2025-04-05"):
        d = pd.Timestamp(day)
        cut = s.copy()
        cut.loc[d - pd.Timedelta("1D"):] = np.nan
        hours = slice(d, d + pd.Timedelta("23h"))
        pd.testing.assert_frame_equal(build_features(s).loc[hours], build_features(cut).loc[hours])


def test_eid_calendar():
    t = daily_calendar("2024-01-01", "2026-12-31")
    for eid in ("2024-04-10", "2025-06-06", "2026-03-20"):
        assert t.loc[eid, "eid_day"] == 1
        assert t.loc[pd.Timestamp(eid) - pd.Timedelta("1D"), "eid_eve"] == 1


def test_threshold_uses_previous_year():
    s = pd.Series(range(8760), index=pd.date_range("2025-01-01", periods=8760, freq="h"), dtype=float)
    assert peak_threshold(s, 2026) == 8660


def test_clean_fills_short_gaps_only():
    s = sample(days=5)
    s.iloc[10:12] = np.nan
    s.iloc[50:60] = np.nan
    c = clean(s)
    assert c.iloc[10:12].notna().all() and c.iloc[50:60].isna().all()


def test_epias_response_is_parsed():
    class Fake:
        def call(self, name, start_date, end_date):
            i = pd.date_range(start_date, end_date + " 23:00", freq="h")
            return pd.DataFrame({"date": i.strftime("%Y-%m-%dT%H:%M:%S+03:00"),
                                 "consumption" if name == "rt-cons" else "lep": 30000.0})
    d = download.fetch_epias(pd.Timestamp("2025-01-01"), pd.Timestamp("2025-07-15"), Fake())
    assert len(d) == 196 * 24 and d.index.is_unique and d.notna().all().all()
