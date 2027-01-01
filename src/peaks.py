"""Peak definitions and thresholds."""
import pandas as pd

SLICE_MW = 5000       # "top slice": how many MW down from the annual peak
THRESHOLD_HOUR = 100  # peak threshold: the previous year's Nth busiest hour


def top_slice_hours(year: pd.Series) -> int:
    """Hours in which demand was within SLICE_MW of the annual peak."""
    return int((year > year.max() - SLICE_MW).sum())


def peak_threshold(s: pd.Series, year: int) -> float:
    """Known before the year starts: demand in the previous year's 100th busiest hour."""
    return float(s.loc[str(year - 1)].nlargest(THRESHOLD_HOUR).iloc[-1])


def complete_years(s: pd.Series) -> list[int]:
    n = s.groupby(s.index.year).count()
    return [y for y in n.index if n[y] >= 8760]
