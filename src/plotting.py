"""Shared chart style."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 12, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "axes.axisbelow": True,
    "xtick.major.size": 0, "ytick.major.size": 0, "figure.facecolor": "white",
})


def titles(fig, title, subtitle, source="Data: EPİAŞ Transparency Platform"):
    h = fig.get_figheight()
    fig.text(0.04, 1 - 0.32 / h, title, fontsize=17, fontweight="bold", va="top")
    fig.text(0.04, 1 - 0.76 / h, subtitle, fontsize=11.5, color=MUTED, va="top")
    fig.text(0.04, 0.14 / h, source, fontsize=9.5, color=MUTED)
