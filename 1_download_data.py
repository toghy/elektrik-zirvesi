"""Downloads hourly consumption and the official load plan from EPİAŞ, and temperature forecasts from Open-Meteo.

python 1_download_data.py                 # 2019 to yesterday
python 1_download_data.py --start 2024-01-01 --no-temperature
"""
import argparse
import pandas as pd
import requests
from src.data import DATA

# Largest cities; weights are approximate populations (millions)
CITIES = {
    "Istanbul": (41.01, 28.98, 15.7), "Ankara": (39.93, 32.86, 5.8), "Izmir": (38.42, 27.14, 4.5),
    "Bursa": (40.19, 29.06, 3.2), "Antalya": (36.90, 30.70, 2.7), "Adana": (37.00, 35.32, 2.3),
    "Gaziantep": (37.07, 37.38, 2.2),
}


def chunks(start, end, months=3):
    while start <= end:
        stop = min(start + pd.DateOffset(months=months) - pd.Timedelta("1D"), end)
        yield start.strftime("%Y-%m-%d"), stop.strftime("%Y-%m-%d")
        start = stop + pd.Timedelta("1D")


def to_series(df, column):
    # "2026-01-01T00:00:00+03:00" -> local time (Türkiye has been on fixed UTC+3 since 2016)
    return pd.Series(pd.to_numeric(df[column]).to_numpy(), index=pd.to_datetime(df["date"].astype(str).str[:19]))


def fetch_epias(start, end, eptr=None):
    if eptr is None:
        from eptr2 import EPTR2
        eptr = EPTR2(dotenv_path=".env")
    actual, plan = [], []
    for a, b in chunks(start, end):
        print("EPİAŞ", a, b, flush=True)
        actual.append(to_series(eptr.call("rt-cons", start_date=a, end_date=b), "consumption"))
        plan.append(to_series(eptr.call("load-plan", start_date=a, end_date=b), "lep"))
    d = pd.DataFrame({"consumption": pd.concat(actual), "official_plan": pd.concat(plan)})
    d.index.name = "time"
    return d


def fetch_temperature(start, end):
    """For each hour, the temperature forecast issued 48 hours EARLIER.

    Observed temperature is not used because it is unknown when the forecast is made.
    The GFS archive starts in March 2021; earlier hours stay empty, which LightGBM can handle.
    """
    start = max(start, pd.Timestamp("2021-04-01"))
    total, weight = 0, 0
    for city, (lat, lon, w) in CITIES.items():
        print("Temperature", city, flush=True)
        parts = []
        for a, b in chunks(start, end, months=12):
            r = requests.get("https://previous-runs-api.open-meteo.com/v1/forecast", timeout=120, params=dict(
                latitude=lat, longitude=lon, start_date=a, end_date=b, models="gfs_seamless",
                hourly="temperature_2m_previous_day2", timezone="Europe/Istanbul"))
            r.raise_for_status()
            h = r.json()["hourly"]
            parts.append(pd.Series(h["temperature_2m_previous_day2"], index=pd.to_datetime(h["time"]), dtype=float))
        total, weight = total + w * pd.concat(parts), weight + w
    s = (total / weight).rename("temperature")
    s.index.name = "time"
    return s


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2019-01-01")
    p.add_argument("--end", default=None, help="default: yesterday")
    p.add_argument("--no-temperature", action="store_true")
    args = p.parse_args()
    today = pd.Timestamp.now(tz="Europe/Istanbul").tz_localize(None).normalize()
    start = pd.Timestamp(args.start)
    end = pd.Timestamp(args.end) if args.end else today - pd.Timedelta("1D")
    DATA.mkdir(exist_ok=True)
    d = fetch_epias(start, end)
    d.to_csv(DATA / "consumption.csv")
    print(f"Wrote {len(d):,} hours to data/consumption.csv")
    if not args.no_temperature:
        fetch_temperature(start, end if args.end else end + pd.Timedelta("2D")).to_csv(DATA / "temperature.csv")
        print("Wrote data/temperature.csv")
