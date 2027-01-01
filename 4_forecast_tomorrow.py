"""Forecasts the day two days after the last complete day in the data.

If the data runs up to yesterday, the result is tomorrow's forecast.
"""
import pandas as pd
from src.data import DATA, load
from src.features import build_features
from src.model import predict, train
from src.peaks import peak_threshold

s, _, temperature = load()
last_full_day = (s.index[-1] - pd.Timedelta("23h")).normalize()
target = last_full_day + pd.Timedelta("2D")
last_hour = last_full_day + pd.Timedelta("23h")
s = s.loc[:last_hour].reindex(pd.date_range(s.index[0], target + pd.Timedelta("23h"), freq="h"))
x = build_features(s, temperature)
past = slice("2019-02-01", last_hour)
p = predict(train(x.loc[past], s.loc[past]), x.loc[target:]).round(0).rename("forecast_mw")
p.to_csv(DATA / f"forecast_{target:%Y-%m-%d}.csv", index_label="time")
print(p.to_string())
threshold = peak_threshold(s.dropna(), target.year)
print(f"\nExpected peak {p.max():,.0f} MW, threshold {threshold:,.0f} MW:", "PEAK ALERT" if p.max() >= threshold else "normal day")
