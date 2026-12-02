"""Headline figure: sign reversal of the heat-island effect on the electricity balance across January-September 2024."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rpaths import *
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#d9d8d4", "#fcfcfb"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "legend.frameon": False, "savefig.facecolor": SURF})
e = pd.read_csv(OUT / "E8_seasons_daily_cross_section.csv"); e = e[e.state == "tmax"]
fx = pd.read_csv(OUT / "E8b_fixed_sunshine_profile.csv")
labs = ["< 5", "5–10", "10–15", "15–20", "20–25", "25–30", "30–35", "≥ 35"]; edges = [-10, 5, 10, 15, 20, 25, 30, 35]; x = np.arange(8)
fig, axs = plt.subplots(1, 2, figsize=(12.6, 4.3), constrained_layout=True)
ax = axs[0]
for j, (o, col, mk, lab) in enumerate([("D", ORANGE, "o", "Total use"), ("B", BLUE, "s", "Grid purchases"), ("S", AQUA, "^", "PV self-consumption")]):
    t = e[e.outcome == o].set_index("lo_edge").loc[edges]
    ax.errorbar(x + (j - 1) * 0.2, t.coef, yerr=[t.coef - t.lo2, t.hi2 - t.coef], fmt=mk + "-", color=col, ms=5.5, lw=1.2, capsize=2.5, elinewidth=1.2, label=lab)
ax.axhline(0, color=INK2, lw=0.9); ax.set_xticks(x, labs); ax.set_xlabel("Daily maximum temperature of the cell (°C)")
ax.set_ylabel("kWh per cell-day per °C of heat-island intensity"); ax.legend(loc="upper left", fontsize=8.5)
ax.set_title("a  Effect of a 1 °C stronger heat island on the same day, January–September 2024", loc="left", fontsize=9.5)
ax = axs[1]
t = e[e.outcome == "N"].set_index("lo_edge").loc[edges]; f = fx[fx.outcome == "N"].set_index("lo_edge").loc[edges]
ax.errorbar(x - 0.1, t.coef, yerr=[t.coef - t.lo2, t.hi2 - t.coef], fmt="D-", color=YELLOW, ms=5.5, lw=1.2, capsize=2.5, elinewidth=1.2, label="Net grid load")
ax.errorbar(x + 0.1, f.coef, yerr=[f.coef - f.lo2, f.hi2 - f.coef], fmt="o-", color=BLUE, ms=5.5, lw=1.2, capsize=2.5, elinewidth=1.2, label="Net grid load, local sunshine held fixed")
ax.axhline(0, color=INK2, lw=0.9); ax.set_xticks(x, labs); ax.set_xlabel("Daily maximum temperature of the cell (°C)")
ax.set_ylabel("kWh per cell-day per °C of heat-island intensity"); ax.legend(loc="upper left", fontsize=8.5)
ax.set_title("b  Net grid load (purchases minus exports) of the metered PV buildings", loc="left", fontsize=9.5)
fig.savefig(FIG / "fig_sign_reversal.png", dpi=190); print("saved")
