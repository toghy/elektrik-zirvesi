"""How many hours a year is the top slice of demand needed, and when do those hours fall?"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from src.data import CHARTS, load
from src.peaks import SLICE_MW, THRESHOLD_HOUR, complete_years, top_slice_hours
from src.plotting import BLUE, MUTED, ORANGE, titles

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def main():
    s, _, _ = load()
    CHARTS.mkdir(exist_ok=True)
    years = complete_years(s)
    rows = []
    for y in years:
        a = s.loc[str(y)]
        top = a.nlargest(THRESHOLD_HOUR).index
        hours = top_slice_hours(a)
        rows.append(dict(year=y, peak_mw=round(a.max()), peak_time=a.idxmax(), mean_mw=round(a.mean()),
                         top_slice_hours=hours, top_slice_pct=round(hours / len(a) * 100, 2),
                         days_with_top_100_hours=top.normalize().nunique(),
                         july_august_share_pct=round(top.month.isin([7, 8]).mean() * 100)))
    summary = pd.DataFrame(rows).set_index("year")
    summary.to_csv(CHARTS / "peak_summary.csv")
    print(summary.to_string())

    # 1) Load duration curve
    y = years[-1]
    a = s.loc[str(y)].sort_values(ascending=False).to_numpy() / 1000
    n, floor = summary.loc[y, "top_slice_hours"], a[0] - SLICE_MW / 1000
    fig, ax = plt.subplots(figsize=(11, 6.2))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.82, bottom=0.17)
    x = np.arange(1, len(a) + 1)
    ax.fill_between(x, 0, np.minimum(a, floor), color=BLUE, alpha=0.18, lw=0)
    ax.axhspan(floor, a[0], color=ORANGE, alpha=0.13, lw=0)
    ax.plot(x, a, color=BLUE, lw=2)
    ax.plot(x[:n], a[:n], color=ORANGE, lw=4)
    ax.annotate(f"{n} hours: {n / len(a) * 100:.1f}% of the year", (n, floor + 1.2), (900, floor + SLICE_MW / 2000),
                va="center", fontsize=14, fontweight="bold", arrowprops=dict(arrowstyle="-", color=MUTED))
    ax.axhline(a.mean(), color=MUTED, lw=1, ls="--")
    ax.text(len(a), a.mean() + 0.8, f"Average {a.mean():.0f} GW", ha="right", color=MUTED)
    ax.set_xlim(0, len(a)); ax.set_ylim(0, a[0] * 1.03)
    ax.set_xticks(range(0, 8761, 1000), [f"{v:,}" for v in range(0, 8761, 1000)])
    ax.set_xlabel("Hours of the year, busiest to quietest"); ax.set_ylabel("GW")
    titles(fig, f"{y}: the top {SLICE_MW:,} MW of demand was used for only {n} hours",
           f"All hours of {y} in Türkiye, ranked by hourly average electricity demand")
    fig.savefig(CHARTS / "1_top_slice.png", dpi=160); plt.close(fig)

    # 2) When the peak hours fall: last 5 complete years
    last5 = years[-5:]
    top = pd.DatetimeIndex(np.concatenate([s.loc[str(k)].nlargest(THRESHOLD_HOUR).index for k in last5]))
    t = pd.crosstab(top.month, top.hour).reindex(index=range(1, 13), columns=range(24), fill_value=0)
    fig, ax = plt.subplots(figsize=(11, 6.2))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.82, bottom=0.17)
    ax.imshow(t, cmap=LinearSegmentedColormap.from_list("s", ["#f4f4f4", "#f9b693", ORANGE]), aspect="auto")
    for i in range(12):
        for h in range(24):
            if t.iloc[i, h]:
                ax.text(h, i, t.iloc[i, h], ha="center", va="center", fontsize=10.5)
    ax.set_xticks(range(24)); ax.set_yticks(range(12), MONTHS); ax.set_xlabel("Hour of day"); ax.grid(False)
    ax.set_xticks(np.arange(-.5, 24), minor=True); ax.set_yticks(np.arange(-.5, 12), minor=True)
    ax.grid(which="minor", axis="both", color="white", lw=2)
    ax.tick_params(which="minor", size=0); ax.spines[:].set_visible(False)
    print(f"{last5[0]}-{last5[-1]}: July-August share {top.month.isin([7, 8]).mean() * 100:.1f}%, "
          f"13:00-17:00 share {top.hour.isin(range(13, 17)).mean() * 100:.1f}%")
    titles(fig, "Peak hours cluster on summer afternoons",
           f"The {THRESHOLD_HOUR} busiest hours of each year, {last5[0]}-{last5[-1]}, counted by month and hour (total {len(top)})")
    fig.savefig(CHARTS / "2_when_peaks_happen.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    main()
