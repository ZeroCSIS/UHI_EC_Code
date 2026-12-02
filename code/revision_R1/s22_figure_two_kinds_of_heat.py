"""Figure for E9: hour-by-hour response of total use, grid purchases and PV self-consumption to weather heat and to heat-island heat."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from rpaths import *
OUTF = FIG / "fig_two_kinds_of_heat.png"
prof = pd.read_csv(OUT / "E9_hourly_profile.csv"); res = pd.read_csv(OUT / "E9_two_kinds_of_heat.csv")
m = res[res["sample"] == "summer, pooled"].set_index("quantity")
INK, SOFT, GRID, SURF = "#1b2430", "#56606c", "#e4dfd3", "#fcfcfb"; BLUE, ORANGE = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": SOFT, "axes.labelcolor": INK, "xtick.color": SOFT, "ytick.color": SOFT, "text.color": INK})
fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9), sharey=True, facecolor=SURF)
titles = {"W": "Weather heat: +1 °C in background (reference) temperature", "U": "Heat-island heat: +1 °C in heat-island intensity"}
for ax, c in zip(axes, ["W", "U"]):
    t = prof[prof.component == c].sort_values("hour"); x = t.hour + 0.5
    ax.set_facecolor(SURF)
    for a, b in [(0, 7), (17, 24)]: ax.axvspan(a, b, color="#ece8de", lw=0, zorder=0)
    ax.axhline(0, color=INK, lw=1.0, zorder=2)
    ax.fill_between(x, t.D_lo, t.D_hi, color=INK, alpha=0.10, lw=0, zorder=1)
    ax.plot(x, t.D, color=INK, lw=2.0, zorder=5, label="Total use (95% interval)")
    ax.plot(x, t.B, color=BLUE, lw=2.0, zorder=4, label="Bought from the grid")
    ax.plot(x, t.S, color=ORANGE, lw=2.0, zorder=4, label="Self-consumed PV")
    ax.set_xlim(0, 24); ax.set_xticks(range(0, 25, 3)); ax.set_xlabel("Hour of day")
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0); ax.set_axisbelow(True)
    for s in ["top", "right"]: ax.spines[s].set_visible(False)
    ax.set_title(titles[c], loc="left", fontsize=11.5, fontweight="bold", color=INK, pad=40)
    g, lo, hi = m.loc[f"grid_share_{c}", ["est", "lo_2way", "hi_2way"]]; d, dlo, dhi = m.loc[f"dark_share_{c}", ["est", "lo_2way", "hi_2way"]]
    ax.text(0, 1.03, f"Daily total {m.loc[f'dD_{c}', 'est']:+.0f} kWh per cell.  Bought from the grid: {100*g:.0f}% (95% interval {100*lo:.0f} to {100*hi:.0f}).\nArising after dark: {100*d:.0f}% ({100*dlo:.0f} to {100*dhi:.0f}).",
            transform=ax.transAxes, fontsize=9.6, color=SOFT, va="bottom", linespacing=1.35)
    ax.text(3.5, -1.6, "dark", color=SOFT, fontsize=9, ha="center"); ax.text(20.5, -1.6, "dark", color=SOFT, fontsize=9, ha="center")
axes[0].set_ylabel("Change in electricity (kWh per cell-hour per °C)"); axes[0].set_ylim(-1.8, 4.1)
axes[0].text(13.4, 3.22, "Total use", color=INK, fontsize=10, fontweight="bold", ha="center"); axes[0].text(7.55, 3.62, "Self-consumed PV", color=INK, fontsize=10, ha="right")
axes[0].text(9.6, -1.02, "Bought from the grid", color=INK, fontsize=10, ha="center")
axes[1].legend(loc="upper left", bbox_to_anchor=(0.30, 0.99), frameon=False, fontsize=9.6, handlelength=1.6)
fig.text(0.008, 0.005, "Daily model with cell effects, July–August 2024, 16,194 cell-days, 266 cells, 37 stations. Intervals: two-way clustering by station and day.", fontsize=8.6, color=SOFT)
fig.subplots_adjust(left=0.065, right=0.99, top=0.80, bottom=0.14, wspace=0.06)
fig.savefig(OUTF, dpi=200, facecolor=SURF); print("saved", OUTF)
