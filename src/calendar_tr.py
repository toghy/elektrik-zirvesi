"""Turkish calendar: holidays plus sunrise and sunset times."""
import numpy as np
import pandas as pd
import holidays

LAT, LON = 39.93, 32.86  # Ankara, as a proxy for the centre of the country


def sun_times(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Sunrise and sunset in Ankara (local decimal hours, UTC+3). Accurate to a few minutes."""
    n = dates.dayofyear.to_numpy()
    b = 2 * np.pi * (n - 81) / 365
    equation_of_time = 9.87 * np.sin(2 * b) - 7.53 * np.cos(b) - 1.5 * np.sin(b)  # minutes
    declination = np.radians(23.45) * np.sin(b)
    phi = np.radians(LAT)
    cos_h = (np.sin(np.radians(-0.833)) - np.sin(phi) * np.sin(declination)) / (np.cos(phi) * np.cos(declination))
    half_day = np.degrees(np.arccos(cos_h)) / 15
    noon = 12 + 3 - LON / 15 - equation_of_time / 60
    return pd.DataFrame({"sunrise": noon - half_day, "sunset": noon + half_day}, index=dates)


def daily_calendar(start, end) -> pd.DataFrame:
    """One row per day: public holidays, Eid, Eid eve, bridge days, sun times."""
    days = pd.date_range(start, end, freq="D")
    padded = pd.date_range(days[0] - pd.Timedelta("30D"), days[-1] + pd.Timedelta("30D"), freq="D")
    tr = holidays.Turkey(years=range(padded[0].year, padded[-1].year + 1), language="tr")
    name = pd.Series([tr.get(d.date(), "") for d in padded], index=padded)

    t = pd.DataFrame(index=padded)
    t["eid"] = name.str.contains("Ramazan Bayramı|Kurban Bayramı").astype(int)  # Turkish holiday names
    t["public_holiday"] = ((name != "") & (t.eid == 0)).astype(int)
    t["eid_eve"] = ((t.eid == 0) & (t.eid.shift(-1) == 1)).astype(int)
    eid_id = (t.eid.diff() == 1).cumsum()
    t["eid_day"] = t.eid.groupby(eid_id).cumsum() * t.eid

    off = (t.eid | t.public_holiday | (t.index.dayofweek >= 5)).astype(int)
    t["bridge_day"] = ((off == 0) & (off.shift(1) == 1) & (off.shift(-1) == 1)).astype(int)

    e = t.index.to_series().where(t.eid == 1)
    t["days_to_eid"] = (e.bfill() - t.index.to_series()).dt.days.clip(upper=10).fillna(10)
    t["days_since_eid"] = (t.index.to_series() - e.ffill()).dt.days.clip(upper=10).fillna(10)

    return t.join(sun_times(t.index)).loc[days]
