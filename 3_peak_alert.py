"""Can peak days be seen one day ahead?

Peak day: demand exceeds the previous year's 100th busiest hour for at least one hour.
Alert: the day-ahead forecast exceeds the same threshold.
"""
import json
import matplotlib.pyplot as plt
import pandas as pd
from src.data import CHARTS, DATA, load
from src.features import build_features
from src.model import backtest, mape
from src.peaks import peak_threshold
from src.plotting import BLUE, INK, MUTED, ORANGE, titles

TEST_START = "2025-01-01"


def main():
    s, plan, temperature = load()
    print("Temperature:", "yes" if temperature is not None else "no", "| Official plan:", "yes" if plan is not None else "no")
    x = build_features(s, temperature)
    end = (s.index[-1] - pd.Timedelta("23h")).normalize()
    t = pd.DataFrame({"actual": s, "Same hour last week": s.shift(168)})
    t["Model"] = backtest(x, s, TEST_START, end)
    if plan is not None:
        t["Official plan"] = plan.where(plan > 0)
    t = t.loc[TEST_START:].dropna()  # every method is scored on the same hours
    t.round(1).to_csv(DATA / "test_forecasts.csv")

    g = t.groupby(t.index.normalize()).max()  # daily peaks
    threshold = pd.Series({y: peak_threshold(s, y) for y in g.index.year.unique()})
    by_day = pd.Series(g.index.year, index=g.index).map(threshold)
    is_peak = g.actual >= by_day
    rows = []
    for c in [c for c in t if c != "actual"]:
        alert = g[c] >= by_day
        rows.append(dict(method=c, peak_days=int(is_peak.sum()), caught=int((alert & is_peak).sum()),
                         missed=int((is_peak & ~alert).sum()), false_alerts=int((alert & ~is_peak).sum()),
                         hourly_mape=round(mape(t.actual, t[c]), 2), daily_peak_mape=round(mape(g.actual, g[c]), 2)))
    result = pd.DataFrame(rows).set_index("method")
    print(f"Test: {t.index[0]} - {t.index[-1]}\n{result.T.to_string()}")
    CHARTS.mkdir(exist_ok=True)
    with open(CHARTS / "alert_results.json", "w", encoding="utf-8") as f:
        json.dump({"test": [str(t.index[0]), str(t.index[-1])], "temperature": temperature is not None,
                   "threshold_mw": {int(k): round(v) for k, v in threshold.items()},
                   "result": result.to_dict("index")}, f, ensure_ascii=False, indent=1)

    # Plot each summer that contains peak days
    summers = [y for y in threshold.index if is_peak[str(y)].any()]
    fig, axs = plt.subplots(len(summers), 1, figsize=(11, 3.1 * len(summers) + 1.5), sharey=True, squeeze=False)
    h = fig.get_figheight()
    fig.subplots_adjust(left=0.07, right=0.98, top=1 - 1.75 / h, bottom=0.75 / h, hspace=0.35)
    for ax, y in zip(axs[:, 0], summers):
        d = g.loc[f"{y}-06-15":f"{y}-09-15"] / 1000
        pk, al = is_peak[d.index], d.Model >= threshold[y] / 1000
        ax.axhline(threshold[y] / 1000, color=MUTED, lw=1.2, ls="--")
        ax.text(d.index[0], threshold[y] / 1000 + 0.3, "peak threshold", color=MUTED, fontsize=10.5)
        ax.plot(d.actual, color="#b3b3b3", lw=1.5, zorder=1)
        k = dict(s=60, zorder=3, edgecolor="white", linewidth=1)
        ax.scatter(d.index[pk & al], d.actual[pk & al], color=BLUE, label="Peak day, seen one day ahead", **k)
        ax.scatter(d.index[pk & ~al], d.actual[pk & ~al], color=ORANGE, marker="D", label="Peak day, missed", **k)
        ax.scatter(d.index[~pk & al], d.actual[~pk & al], color=INK, marker="x", s=45, zorder=3, label="False alert")
        ticks = pd.date_range(d.index[0], d.index[-1], freq="15D")
        ax.set_xticks(ticks, [f"{q.day} {q:%b}" for q in ticks])
        ax.set_title(str(y), loc="left", fontsize=13, fontweight="bold"); ax.set_ylabel("GW")
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.03, 1 - 0.98 / h), ncol=3, frameon=False)
    m = result.loc["Model"]
    titles(fig, f"Peak days seen one day ahead: {m.caught:.0f} of {m.peak_days:.0f}",
           "Highest hourly electricity demand of each day in Türkiye, 15 June - 15 September")
    fig.savefig(CHARTS / "3_peak_alert.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    main()
