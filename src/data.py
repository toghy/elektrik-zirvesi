"""Loads and checks the downloaded data."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA, CHARTS = ROOT / "data", ROOT / "charts"


def clean(s: pd.Series) -> pd.Series:
    """Puts the series on an hourly grid and fills gaps of up to 3 hours."""
    s = s[~s.index.duplicated(keep="last")].sort_index().asfreq("h")
    s = s.where(s > 5000)  # impossibly low values for national demand
    gap = s.isna()
    length = gap.groupby((~gap).cumsum()).transform("sum")
    return s.where(~gap | (length > 3), s.interpolate(limit_area="inside"))


def load():
    """(consumption, official EPİAŞ load plan or None, temperature or None)"""
    path = DATA / "consumption.csv"
    if not path.exists():
        raise SystemExit("data/consumption.csv not found. Run first: python 1_download_data.py")
    d = pd.read_csv(path, parse_dates=["time"], index_col="time")
    plan = d["official_plan"].asfreq("h") if "official_plan" in d and d["official_plan"].notna().any() else None
    t = DATA / "temperature.csv"
    temperature = pd.read_csv(t, parse_dates=["time"], index_col="time")["temperature"] if t.exists() else None
    return clean(d["consumption"].dropna()), plan, temperature
