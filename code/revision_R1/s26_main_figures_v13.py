"""Panels for the main figures of the revised manuscript (v13). Reads results/*.csv only. Usage: python3 s26_main_figures_v13.py [output folder]"""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
from rpaths import *
PAN = Path(sys.argv[1]) if len(sys.argv) > 1 else FIG / "panels_v13"; PAN.mkdir(parents=True, exist_ok=True)
INK, SOFT, GRIDC, SURF, BAND = "#1b2430", "#56606c", "#e4dfd3", "#ffffff", "#efebe1"
BLUE, GREEN, ORANGE = "#2a78d6", "#1baf7a", "#eb6834"
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 12, "axes.edgecolor": SOFT, "axes.labelcolor": INK, "xtick.color": SOFT, "ytick.color": SOFT, "text.color": INK, "axes.linewidth": 0.9})
def base(w=6.4, h=4.5):
    fig, ax = plt.subplots(figsize=(w, h), facecolor=SURF); ax.set_facecolor(SURF)
    for s in ["top", "right"]: ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRIDC, lw=0.8, zorder=0); ax.set_axisbelow(True); return fig, ax
def dots(ax, x, y, lo, hi, color, lw=1.6, ms=8, line=True):
    x, y, lo, hi = map(np.asarray, (x, y, lo, hi)); sig = (lo > 0) | (hi < 0)
    if line: ax.plot(x, y, color=color, lw=1.3, alpha=0.5, zorder=4)
    ax.vlines(x, lo, hi, color=color, lw=lw, zorder=5)
    ax.plot(x[sig], y[sig], "o", ms=ms, mfc=color, mec=SURF, mew=1.5, zorder=6); ax.plot(x[~sig], y[~sig], "o", ms=ms, mfc=SURF, mec=color, mew=1.8, zorder=6)
def save(fig, name): fig.savefig(PAN / name, dpi=300, facecolor=SURF, bbox_inches="tight", pad_inches=0.06); plt.close(fig); print("saved", name)

# ---------------- Figure 2: heat-island effect by daily maximum temperature (January-September)
e8 = pd.read_csv(OUT / "E8_seasons_daily_cross_section.csv"); e8 = e8[e8.state == "tmax"].sort_values("lo_edge")
cr = pd.read_csv(OUT / "E8b_sign_change_temperature.csv"); cr = cr[(cr.state == "tmax") & (cr.spec == "linear interaction") & (cr.outcome == "D")].iloc[0]
LAB = ["<5", "5–10", "10–15", "15–20", "20–25", "25–30", "30–35", "≥35"]; X = np.arange(8)
d = e8[e8.outcome == "D"]; pct = 100 * d.coef.values / d.mean_daily_D.values; plo = 100 * d.lo2.values / d.mean_daily_D.values; phi = 100 * d.hi2.values / d.mean_daily_D.values
fig, ax = base()
xc = lambda T: (T - 2.5) / 5.0 if T >= 5 else 0          # bin centre scale: 5-10 -> 1
ax.axvspan(xc(cr.cross_lo), xc(cr.cross_hi), color=BAND, lw=0, zorder=0); ax.axvline(xc(cr.crossing), color=SOFT, lw=1.0, ls=(0, (4, 3)), zorder=1)
ax.axhline(0, color=INK, lw=1.0, zorder=3); dots(ax, X, pct, plo, phi, INK)
ax.set_xticks(X); ax.set_xticklabels(LAB); ax.set_xlabel("Daily maximum temperature of the cell (°C)"); ax.set_ylabel("Change in daily electricity use per +1 °C\nof heat-island intensity (%)")
ax.set_ylim(-10.5, 6.5); ax.text(xc(cr.crossing) + 0.08, -9.9, f"sign change at {cr.crossing:.1f} °C\n({cr.cross_lo:.1f}–{cr.cross_hi:.1f})", fontsize=10.5, color=SOFT, va="bottom")
ax.text(0.02, 0.94, "heat island saves electricity", transform=ax.transAxes, fontsize=10.5, color=SOFT, style="italic"); ax.text(0.98, 0.97, "heat island adds\nelectricity use", transform=ax.transAxes, fontsize=10.5, color=SOFT, style="italic", ha="right", va="top")
save(fig, "fig2a_heat_island_effect_percent.png")
fig, ax = base(); ax.axhline(0, color=INK, lw=1.0, zorder=3)
for o, c, dx, nm in [("D", INK, -0.22, "Total use"), ("B", BLUE, 0.0, "Grid purchases"), ("N", GREEN, 0.22, "Net grid load")]:
    t = e8[e8.outcome == o]; dots(ax, X + dx, t.coef.values, t.lo2.values, t.hi2.values, c, ms=7)
    ax.plot([], [], "-o", color=c, ms=7, mec=SURF, label=nm)
ax.set_xticks(X); ax.set_xticklabels(LAB); ax.set_xlabel("Daily maximum temperature of the cell (°C)"); ax.set_ylabel("Change per +1 °C of heat-island intensity\n(kWh per cell-day)")
ax.legend(frameon=False, loc="lower right", fontsize=10.5, handlelength=1.6)
save(fig, "fig2b_heat_island_effect_kwh.png")

# ---------------- Figure 4a: summer response by regime
e5 = pd.read_csv(OUT / "E5_daily_three_regime.csv"); REG = ["<30", "30-35", ">=35"]; RL = ["<30", "30–35", "≥35"]; X3 = np.arange(3)
fig, ax = base(); ax.axvspan(1.5, 2.5, color=BAND, lw=0, zorder=0); ax.axhline(0, color=INK, lw=1.0, zorder=3)
for o, c, dx, nm in [("G", ORANGE, -0.2, "PV generation"), ("D", INK, 0.0, "Total use"), ("N", GREEN, 0.2, "Net grid load")]:
    t = e5[e5["var"] == o].set_index("regime").loc[REG]; dots(ax, X3 + dx, t.slope.values, t.lo_day.values, t.hi_day.values, c)
    ax.plot([], [], "-o", color=c, ms=8, mec=SURF, label=nm)
ax.set_xticks(X3); ax.set_xticklabels(RL); ax.set_xlim(-0.5, 2.5); ax.set_xlabel("Daily maximum temperature (°C)"); ax.set_ylabel("Change per +1 °C in daily maximum\ntemperature (kWh per cell-day)")
ax.legend(frameon=False, loc="upper center", fontsize=10.5, handlelength=1.6, ncol=3, bbox_to_anchor=(0.5, 1.12), columnspacing=1.2)
save(fig, "fig4a_summer_response_by_regime.png")

# ---------------- Figure 4b: who supplies the extra use
e5c = pd.read_csv(OUT / "E5c_marginal_shares.csv"); t = e5c[e5c.spec.str.startswith("total")].set_index("quantity")
fig, ax = base(5.2, 4.5)
for i, (k, lab) in enumerate([("30-35", "30–35"), (">=35", "≥35")]):
    pv = t.loc[f"PV self-consumed share, {k}"]; gr = t.loc[f"grid-purchased share, {k}"]
    ax.bar(i, 100 * pv.est, width=0.56, color=ORANGE, zorder=3); ax.bar(i, 100 * gr.est, width=0.56, bottom=100 * pv.est + 0.9, color=BLUE, zorder=3)
    ax.vlines(i, 100 * pv.lo, 100 * pv.hi, color=INK, lw=1.6, zorder=5); ax.plot([i], [100 * pv.est], "o", ms=6, mfc=SURF, mec=INK, mew=1.5, zorder=6)
    ax.text(i + 0.33, 100 * pv.est / 2, f"{100*pv.est:.0f}%", va="center", fontsize=12, fontweight="bold"); ax.text(i + 0.33, 100 * pv.est + 100 * gr.est / 2, f"{100*gr.est:.0f}%", va="center", fontsize=12)
ax.set_xticks([0, 1]); ax.set_xticklabels(["30–35", "≥35"]); ax.set_xlim(-0.55, 1.75); ax.set_ylim(0, 104); ax.set_xlabel("Daily maximum temperature (°C)"); ax.set_ylabel("Supply of the extra use from\n+1 °C (%)")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=BLUE, label="Bought from the grid"), Patch(color=ORANGE, label="Supplied by rooftop PV")], frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=2, fontsize=10.5, columnspacing=1.2, handlelength=1.2)
save(fig, "fig4b_supply_of_extra_use.png")

# ---------------- Figure 4c: exposure above 35 degC as heat-island intensity is removed
e11 = pd.read_csv(OUT / "E11_exposure_reference_sensitivity.csv"); t = e11[(e11.part.str.startswith("c")) & (e11.threshold == 35)]
fig, ax = base(5.2, 4.5); v = 100 * t.share_cell_days.values; xs = np.arange(len(v))
ax.bar(xs, v, width=0.6, color=[INK] + [SOFT] * (len(v) - 1), zorder=3)
for i, a in enumerate(v): ax.text(i, a + 0.6, f"{a:.1f}%", ha="center", fontsize=11.5, fontweight="bold" if i == 0 else "normal")
ax.set_xticks(xs); ax.set_xticklabels(["observed", "−25%", "−50%", "−75%", "−100%"]); ax.set_ylim(0, 24.5); ax.set_xlabel("Heat-island intensity removed"); ax.set_ylabel("Cell-days reaching 35 °C (%)")
save(fig, "fig4c_exposure_above_35.png")

# ---------------- Figure 4d: hour-by-hour response to heat-island intensity
pr = pd.read_csv(OUT / "E9_hourly_profile.csv"); u = pr[pr.component == "U"].sort_values("hour"); x = u.hour + 0.5
fig, ax = base()
for a, b in [(0, 7), (17, 24)]: ax.axvspan(a, b, color=BAND, lw=0, zorder=0)
ax.axhline(0, color=INK, lw=1.0, zorder=3)
ax.fill_between(x, u.B_lo, u.B_hi, color=BLUE, alpha=0.15, lw=0, zorder=1); ax.fill_between(x, u.S_lo, u.S_hi, color=ORANGE, alpha=0.15, lw=0, zorder=1)
ax.plot(x, u.B, color=BLUE, lw=2.2, zorder=5, label="Bought from the grid"); ax.plot(x, u.S, color=ORANGE, lw=2.2, zorder=5, label="Supplied by rooftop PV")
ax.set_xlim(0, 24); ax.set_xticks(range(0, 25, 3)); ax.set_xlabel("Hour of day"); ax.set_ylabel("Change per +1 °C of heat-island intensity\n(kWh per cell-hour)")
ax.legend(frameon=False, loc="upper center", fontsize=10.5, handlelength=1.6, bbox_to_anchor=(0.5, 1.12), ncol=2, columnspacing=1.2); ax.text(3.5, ax.get_ylim()[0] + 0.05, "night", color=SOFT, fontsize=10, ha="center", va="bottom"); ax.text(20.5, ax.get_ylim()[0] + 0.05, "night", color=SOFT, fontsize=10, ha="center", va="bottom")
save(fig, "fig4d_hourly_heat_island_response.png")
