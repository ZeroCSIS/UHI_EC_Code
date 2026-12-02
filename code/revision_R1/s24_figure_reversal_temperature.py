"""Figure for E10: (top) temperature at which more heat starts to add load, for total use, grid purchases and net grid load;
(bottom) response to +1 degC in daily maximum temperature at seven temperatures. Left: heat as it arrives; right: at fixed local sunshine.
Reads results/E10_reversal_temperature.csv and results/E10_slopes.csv (written by s23)."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from rpaths import *
rev = pd.read_csv(OUT / "E10_reversal_temperature.csv"); sl = pd.read_csv(OUT / "E10_slopes.csv")
MAIN, FIX = "main: daily maximum temperature, quadratic spline", "at fixed local sunshine"
def R(spec, o): return rev[(rev.spec == spec) & (rev.outcome == o)].iloc[0]
INK, SOFT, GRIDC, SURF, BANDC = "#1b2430", "#56606c", "#e4dfd3", "#fcfcfb", "#efebe1"
COL = {"D": INK, "B": "#2a78d6", "N": "#1baf7a"}; NAME = {"D": "Total use", "B": "Grid purchases", "N": "Net grid load"}; ROW = {"D": 2, "B": 1, "N": 0}; DODGE = {"D": -0.75, "B": 0.0, "N": 0.75}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": SOFT, "axes.labelcolor": INK, "xtick.color": SOFT, "ytick.color": SOFT, "text.color": INK})
fig = plt.figure(figsize=(12.8, 6.7), facecolor=SURF)
gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 3.3], left=0.118, right=0.985, top=0.865, bottom=0.085, wspace=0.06, hspace=0.07)
XL = (4, 39.5)
for c, spec in enumerate([MAIN, FIX]):
    top = fig.add_subplot(gs[0, c]); ax = fig.add_subplot(gs[1, c], sharex=top)
    for a in (top, ax):
        a.set_facecolor(SURF)
        for sp in ["top", "right"]: a.spines[sp].set_visible(False)
    rs = {o: R(spec, o) for o in "DBN"}
    # shaded window
    if c == 0: w0, w1 = rs["D"].t_star, rs["N"].lo
    else: w0, w1 = min(r.t_star for r in rs.values()), max(r.t_star for r in rs.values())
    for a in (top, ax): a.axvspan(w0, w1, color=BANDC, lw=0, zorder=0)
    # ---- top strip: reversal temperatures
    for o in "DBN":
        r, y = rs[o], ROW[o]
        if bool(r.at_boundary):       # no reversal inside the observed range
            top.annotate("", (39.3, y), (r.lo, y), arrowprops=dict(arrowstyle="-|>", color=COL[o], lw=2.2, shrinkA=0, shrinkB=0, mutation_scale=13), zorder=4)
            top.plot([r.lo], [y], "|", ms=9, mew=2.2, color=COL[o], zorder=5)
            top.text(r.lo - 0.6, y, f"no reversal below {r.lo:.0f} °C", ha="right", va="center", fontsize=9.8, color=INK)
        else:
            top.plot([r.lo, r.hi], [y, y], color=COL[o], lw=2.2, solid_capstyle="round", zorder=4)
            top.plot([r.t_star], [y], "o", ms=9, mfc=COL[o], mec=SURF, mew=2, zorder=5)
            side = (r.hi + 0.6, "left") if (c == 0 or o != "B") else (r.lo - 0.6, "right")
            top.text(side[0], y, f"{r.t_star:.1f} °C ({r.lo:.1f}–{r.hi:.1f})", ha=side[1], va="center", fontsize=9.8, color=INK)
    top.set_ylim(-0.6, 2.6); top.set_yticks([2, 1, 0]); top.tick_params(axis="y", length=0); top.tick_params(axis="x", labelbottom=False, length=0)
    top.spines["left"].set_visible(False); top.spines["bottom"].set_color(GRIDC)
    if c == 0:
        top.set_yticklabels([NAME[o] for o in "DBN"], fontsize=10.5, color=INK)
        for lab, o in zip(top.get_yticklabels(), "DBN"): lab.set_fontweight("bold" if o == "N" else "normal")
    else: top.set_yticklabels([])
    # ---- bottom: response at seven temperatures
    ax.axhline(0, color=INK, lw=1.0, zorder=3)
    for o in "DBN":
        t = sl[(sl.spec == spec) & (sl.outcome == o)].sort_values("temperature"); x = t.temperature + DODGE[o]
        ax.plot(x, t.slope, color=COL[o], lw=1.4, alpha=0.55, zorder=4)
        ax.vlines(x, t.lo, t.hi, color=COL[o], lw=1.6, zorder=5)
        sig = ((t.lo > 0) | (t.hi < 0)).to_numpy()
        ax.plot(x[sig], t.slope[sig], "o", ms=7.5, mfc=COL[o], mec=SURF, mew=1.6, zorder=6)
        ax.plot(x[~sig], t.slope[~sig], "o", ms=7.5, mfc=SURF, mec=COL[o], mew=1.8, zorder=6)
    ax.set_xlim(*XL); ax.set_xticks(range(5, 40, 5)); ax.set_ylim(-135, 50); ax.set_xlabel("Daily maximum temperature (°C)")
    ax.grid(axis="y", color=GRIDC, lw=0.8, zorder=0); ax.set_axisbelow(True)
    if c == 0:
        ax.set_ylabel("Change per +1 °C in daily maximum\ntemperature (kWh per cell-day)")
        ax.text(4.6, 45, "above zero: more heat adds load\nbelow zero: more heat removes load", fontsize=9.2, color=SOFT, va="top", linespacing=1.4)
        ax.text((w0 + w1) / 2, -128, "window: more heat raises use\nbut not net grid load", fontsize=9.4, color=SOFT, ha="center", va="bottom", style="italic", linespacing=1.35)
        top.set_title("a   Heat as it arrives, with the sunshine that accompanies it", loc="left", fontsize=11.8, fontweight="bold", color=INK, pad=40)
        top.text(0, 1.06, "Day-to-day changes within the same cell and month, January–September 2024;\n63,093 cell-days in 240 cells. Intervals are 95% (5-day block bootstrap).", transform=top.transAxes, fontsize=9.3, color=SOFT, va="bottom", linespacing=1.35)
    else:
        ax.tick_params(axis="y", labelleft=False)
        ax.text(w0 - 0.8, -128, "all three reverse within\n1.5 °C of each other", fontsize=9.4, color=SOFT, ha="right", va="bottom", style="italic", linespacing=1.35)
        ax.plot([], [], "o", ms=7.5, mfc=SOFT, mec=SURF, mew=1.6, label="interval excludes zero"); ax.plot([], [], "o", ms=7.5, mfc=SURF, mec=SOFT, mew=1.8, label="interval includes zero")
        ax.legend(loc="upper left", frameon=False, fontsize=9.2, labelcolor=SOFT, handletextpad=0.3, borderaxespad=0.2)
        top.set_title("b   The same heat at fixed local sunshine", loc="left", fontsize=11.8, fontweight="bold", color=INK, pad=40)
        top.text(0, 1.06, "Same model, holding fixed the cell's sunshine that day\n(daily generation relative to the cell's near-maximum daily generation).", transform=top.transAxes, fontsize=9.3, color=SOFT, va="bottom", linespacing=1.35)
FIG.mkdir(exist_ok=True); fig.savefig(FIG / "fig_reversal_temperature.png", dpi=200, facecolor=SURF); print("saved")
