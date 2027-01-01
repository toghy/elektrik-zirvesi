"""Model features.

Rule: all 24 hours of day D are forecast at noon on day D-1. The last complete day
known at that point is D-2, so the most recent consumption input is 48 hours old.
"""
import numpy as np
import pandas as pd
from .calendar_tr import daily_calendar


def build_features(consumption: pd.Series, temperature: pd.Series | None = None) -> pd.DataFrame:
    """consumption: gap-free hourly series. Hours to be forecast may be NaN."""
    s = consumption.asfreq("h")
    x = pd.DataFrame(index=s.index)
    day = s.index.normalize()

    daily = s.resample("D").mean()
    level = daily.shift(2).rolling(7, min_periods=5).mean()  # D-8 ... D-2
    x["level"] = level.reindex(day).to_numpy()
    for lag in (48, 168, 336, 504):
        x[f"ratio_{lag}"] = s.shift(lag) / x["level"]
    x["trend"] = (level / level.shift(7)).reindex(day).to_numpy()

    x["hour"] = s.index.hour
    x["weekday"] = s.index.dayofweek
    x["year_sin"] = np.sin(2 * np.pi * s.index.dayofyear / 365.25)
    x["year_cos"] = np.cos(2 * np.pi * s.index.dayofyear / 365.25)

    t = daily_calendar(day[0], day[-1])
    by_hour = t.reindex(day)
    for k in ["eid", "public_holiday", "eid_eve", "eid_day", "bridge_day", "days_to_eid", "days_since_eid"]:
        x[k] = by_hour[k].to_numpy()
    # Flag lagged days that were holidays, so their low demand is not mistaken for a trend.
    special = ((t.eid + t.public_holiday + t.eid_eve) > 0).astype(int)
    for d in (2, 7, 14):
        x[f"special_day_{d}"] = special.shift(d).reindex(day).to_numpy()
    x["holidays_in_level"] = special.shift(2).rolling(7).sum().reindex(day).to_numpy()

    x["hours_from_sunset"] = x["hour"] + 0.5 - by_hour["sunset"].to_numpy()
    x["hours_from_sunrise"] = x["hour"] + 0.5 - by_hour["sunrise"].to_numpy()

    if temperature is not None:
        c = temperature.reindex(s.index)
        x["temperature"] = c
        x["temperature_day_mean"] = c.groupby(day).transform("mean")
        x["heating"] = (15 - c).clip(lower=0)
        x["cooling"] = (c - 22).clip(lower=0)
        x["heating_diff_168"] = x["heating"] - x["heating"].shift(168)
        x["cooling_diff_168"] = x["cooling"] - x["cooling"].shift(168)
    return x
