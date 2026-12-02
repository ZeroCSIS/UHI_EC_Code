"""Summary figures for the revised analysis."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rpaths import *
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#d9d8d4", "#fcfcfb"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "legend.frameon": False, "savefig.facecolor": SURF})
def ttl(ax, s): ax.set_title(s, loc="left", fontsize=9.5, color=INK)
fig, axs = plt.subplots(2, 2, figsize=(12.6, 8.4), constrained_layout=True)
# (a) daily energy balance against daily maximum temperature
ax = axs[0, 0]; d = pd.read_csv(OUT / "E2_daily_curves.csv"); d = d[(d.Tbin >= 25) & (d.Tbin <= 37)]
for c, col, mk, lab in [("D", ORANGE, "o", "Total use"), ("G", AQUA, "^", "PV generation"), ("B", BLUE, "s", "Grid purchases"), ("N", YELLOW, "D", "Net grid load")]:
    ax.plot(d.Tbin + 0.5, d[c], mk + "-", color=col, ms=5, lw=1.8)
    ax.annotate(lab, (d.Tbin.iloc[-1] + 0.5, d[c].iloc[-1]), xytext=(7, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK)
for x in (30, 35): ax.axvline(x, color=INK2, lw=0.8, ls=(0, (4, 3)))
ax.set_xlim(24.8, 40.6); ax.set_xlabel("Daily maximum temperature of the cell (°C)"); ax.set_ylabel("kWh per cell-day (within-cell means)")
ttl(ax, "a  Daily energy balance of metered PV buildings vs daily maximum temperature")
# (b) daily cross-sectional heat-island effect by day category
ax = axs[0, 1]; r = pd.read_csv(OUT / "E7b_robustness.csv"); e7 = pd.read_csv(OUT / "E7_daily_cross_section.csv")
e7 = e7[(e7.state == "cell daily maximum temperature") & e7.regime.isin(["<30", "30-35", ">=35"])]
x = np.arange(3); regs = ["<30", "30-35", ">=35"]
for j, (o, col, mk, lab) in enumerate([("D", ORANGE, "o", "Total use"), ("B", BLUE, "s", "Grid purchases"), ("N", YELLOW, "D", "Net grid load")]):
    t = e7[e7.outcome == o].set_index("regime").loc[regs]
    ax.errorbar(x + (j - 1) * 0.16, t.coef, yerr=[t.coef - t.lo2, t.hi2 - t.coef], fmt=mk, color=col, ms=6.5, capsize=3, elinewidth=1.3, label=lab)
ax.axhline(0, color=INK2, lw=0.9); ax.set_xticks(x, ["< 30 °C", "30–35 °C", "≥ 35 °C"]); ax.set_xlabel("Daily maximum temperature of the cell")
ax.set_ylabel("kWh per cell-day per °C of heat-island intensity"); ax.legend(loc="upper left", fontsize=8.5)
ttl(ax, "b  Effect of a 1 °C stronger heat island on the same day (cell and day effects)")
# (c) half-hourly cross-sectional sliding windows
ax = axs[1, 0]; s = pd.read_csv(OUT / "E5_cross_robustness.csv"); s = s[(s.spec == "slide3 all hours") & (s.center <= 36.5)]
for o, col, mk, lab, dy in [("D", ORANGE, "o", "Total use", 0), ("B", BLUE, "s", "Grid purchases", -9), ("N", YELLOW, "D", "Net grid load", 9)]:
    t = s[s.outcome == o].sort_values("center")
    ax.fill_between(t.center, t.lo, t.hi, color=col, alpha=0.16, lw=0); ax.plot(t.center, t.coef, mk + "-", color=col, ms=4.5, lw=1.7)
    ax.annotate(lab, (t.center.iloc[-1], t.coef.iloc[-1]), xytext=(7, dy), textcoords="offset points", va="center", fontsize=8.5, color=INK)
ax.axhline(0, color=INK2, lw=0.9); ax.set_xlim(22, 39.6); ax.set_xlabel("Centre of 3 °C window of cell temperature (°C)"); ax.set_ylabel("kWh per 30 min per °C (3-h cumulative)")
ttl(ax, "c  Half-hourly heat-island responses, sliding 3 °C windows (station-clustered 95% bands)")
# (d) PV thermal channel
ax = axs[1, 1]; t = pd.read_csv(OUT / "P1_P3_thermal_channel.csv")
items = [("P1 all hours | PV generation density, net of sunshine", ["<25", "25-30", "30-35", ">=35"], "Hourly, net of local sunshine", BLUE, "o"),
         ("P2 shift-share | PV density x metropolitan capacity factor (controls: land-use shares x capacity factor)", ["<25", "25-30", "30-35", ">=35"], "Shift-share, land-use controls", AQUA, "^"),
         ("P3 night heat island | sunshine x PV density (controls: sunshine, sunshine x land use, daytime heat island)", ["Tmax<30", "Tmax 30-35", "Tmax>=35"], "Night after sunny day (by daily maximum: <30, 30–35, ≥35 °C)", ORANGE, "s")]
labs = ["< 25 °C", "25–30 °C", "30–35 °C", "≥ 35 °C"]
for j, (des, regs_, lab, col, mk) in enumerate(items):
    q = t[t.design == des].set_index("regime").loc[regs_]
    xs = (np.arange(4) if len(regs_) == 4 else np.array([1, 2, 3])) + (j - 1) * 0.2
    ax.errorbar(xs, q.coef, yerr=[q.coef - q.lo, q.hi - q.coef], fmt=mk, color=col, ms=6, capsize=3, elinewidth=1.3, label=lab)
ax.axhline(0, color=INK2, lw=0.9); ax.set_xticks(np.arange(4), labs); ax.set_ylim(-1.7, 0.8)
ax.set_xlabel("Temperature regime"); ax.set_ylabel("°C per unit of PV exposure (design-specific units)"); ax.legend(loc="lower left", fontsize=8.5)
ttl(ax, "d  PV thermal channel at station level: no interval excludes zero")
fig.savefig(FIG / "fig_summary.png", dpi=190)
print("saved")
