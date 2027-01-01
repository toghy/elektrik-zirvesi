# 155 Hours a Year: Türkiye's Electricity Peak

Power systems are kept ready for their busiest hour. How many hours a year does that peak actually last, and can it be seen one day ahead?

![Top slice of demand](charts/1_top_slice.png)

## Findings

- **The peak is very short.** In 2025, hourly demand reached 59,504 MW. The top 5,000 MW of that was used for only 155 hours, or 1.8% of the year.
- **It varies from year to year.** The same measure ranged from 23 to 349 hours between 2019 and 2025, and never exceeded 4% of a year.
- **The timing is clear.** In 2021-2025, 99% of each year's 100 busiest hours fell in July and August, and 75% between 13:00 and 17:00.
- **It is largely predictable.** The model saw 39 of the 47 peak days in the test period one day ahead.

![When peaks happen](charts/2_when_peaks_happen.png)

## Peak alert

![Peak alert](charts/3_peak_alert.png)

| Test: January 2025 - October 2026 | Peak days caught | Missed | False alerts | Hourly error (MAPE) |
|---|---|---|---|---|
| Same hour last week | 28 / 47 | 19 | 19 | 5.4% |
| LightGBM | **39 / 47** | 8 | 11 | **2.2%** |

## Method

- **Data:** EPİAŞ real-time consumption, hourly averages, January 2019 - October 2026.
- **Top slice:** hours in which demand was within 5,000 MW of the annual peak. It measures demand, not cost or installed capacity.
- **Peak day:** a day on which demand exceeds the previous year's 100th busiest hour for at least one hour. The threshold is known before the year starts.
- **Alert:** the forecast made at noon the day before exceeds the same threshold.
- **Model:** LightGBM on past consumption, calendar, holidays and daylight. The reported results do not include temperature data; the code also uses temperature forecasts when they are available.
- **Evaluation:** the most recent consumption the model sees is two days old, and it is retrained every month on past data only. `tests/` checks for data leakage. Settings were chosen on 2024; 2025-2026 was used only for testing.

## Usage

Requires a free [EPİAŞ Transparency Platform](https://seffaflik.epias.com.tr) account.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # EPİAŞ username and password

python 1_download_data.py       # consumption, load plan, temperature forecasts
python 2_peak_analysis.py       # peak analysis and charts
python 3_peak_alert.py          # backtest
python 4_forecast_tomorrow.py   # the next day's 24 hours
python -m pytest tests
```

## Structure

```
src/calendar_tr.py  holidays, Eid, sunrise and sunset
src/features.py     model features
src/model.py        training and backtest
src/peaks.py        peak definitions and thresholds
src/data.py         loading and cleaning
tests/              leakage, calendar and data tests
```

## Sources

- Consumption and load plan: EPİAŞ Transparency Platform, via [eptr2](https://github.com/Tideseed/eptr2)
- Temperature forecasts: [Open-Meteo](https://open-meteo.com) (CC BY 4.0)
- Related work: [fethkarc/turkey-load-forecast](https://github.com/fethkarc/turkey-load-forecast), an hourly comparison with the official EPİAŞ forecast
