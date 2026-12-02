"""Result panels and concept diagrams for Figures 2-4 of the revised manuscript, in the colours of the Figure 1 drawing.
Result panels read results/*.csv only; concept diagrams are schematics (no data). Sizes are the sizes at which the panels are
placed on the 12-inch-wide slide, so font sizes are final: each panel is saved at exactly the size of its box on the slide
(BOX), so that it is neither enlarged nor stretched there. At the print width of a full-page figure (174 mm) the slide is reduced
to about 0.58, so the type sizes below print at about 7.3 pt (FS) and at least 6.7 pt (FS - 1). Usage: python3 s27_main_figures_v13b.py [output folder]"""
import sys, os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Patch, FancyArrowPatch
from matplotlib.lines import Line2D
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from rpaths import *
PAN = Path(sys.argv[1]) if len(sys.argv) > 1 else FIG / "panels_v13b"; PAN.mkdir(parents=True, exist_ok=True)

# ---- colours of the Figure 1 drawing
RED, BLUE, GREEN, ORANGE, GOLD = "#dd2c25", "#3c94e2", "#58a167", "#fc923a", "#fbd54c"
INK, SOFT, GRIDC, SURF = "#111111", "#555555", "#e3e3e3", "#ffffff"
USE = "#3a3f47"                                   # total electricity use: neutral ink
PINK_T, BLUE_T, BEIGE_T, GREEN_T, NIGHT_T = "#f7dbdc", "#deebf4", "#f4f0e7", "#dff0df", "#e3e6f0"
LIGHT = os.environ.get("FIG_LIGHT", "1") == "1"        # lighter plot backgrounds, so that text and marks on them read easily
def _mix(h, t): return "#" + "".join(f"{round(int(h[i:i + 2], 16) + (255 - int(h[i:i + 2], 16)) * t):02x}" for i in (1, 3, 5))
if LIGHT: PINK_T, BLUE_T, BEIGE_T, NIGHT_T = _mix(PINK_T, 0.5), _mix(BLUE_T, 0.45), _mix(BEIGE_T, 0.3), _mix(NIGHT_T, 0.45)
GRID_T = "#e6e6e6" if LIGHT else "#ffffff"        # gridlines over tinted backgrounds
COL = {"D": USE, "B": BLUE, "N": RED, "G": GREEN, "S": GREEN}; MK = {"D": "o", "B": "s", "N": "D", "G": "^", "S": "^"}
NAME = {"D": "Total electricity use", "B": "Grid purchases", "N": "Net grid load", "G": "PV generation"}
FS = 12.5
from decimal import Decimal, ROUND_HALF_UP
def rnd(v, nd=1):                                   # numbers printed in the panels are rounded half up, as in the text (21.25 -> 21.3)
    return str(Decimal(repr(float(v))).quantize(Decimal(1).scaleb(-nd), ROUND_HALF_UP))
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": FS, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "text.color": INK, "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8, "legend.fontsize": FS - 1})
def base(w, h, grid=True):
    fig, ax = plt.subplots(figsize=(w, h), facecolor=SURF); ax.set_facecolor(SURF)
    for s in ["top", "right"]: ax.spines[s].set_visible(False)
    if grid: ax.grid(axis="y", color=GRIDC, lw=0.7, zorder=0.5); ax.set_axisbelow(True)
    return fig, ax
def dots(ax, x, y, lo, hi, key, ms=6.6, line=True, lw=1.5):
    c, m = COL[key], MK[key]; x, y, lo, hi = map(np.asarray, (x, y, lo, hi)); sig = (lo > 0) | (hi < 0); ms = ms * (0.86 if m == "D" else 1.0)
    if line: ax.plot(x, y, color=c, lw=1.3, alpha=0.6, zorder=4)
    ax.vlines(x, lo, hi, color=c, lw=lw, zorder=5)
    ax.plot(x[sig], y[sig], m, ms=ms, mfc=c, mec=SURF, mew=1.1, zorder=6, ls="none"); ax.plot(x[~sig], y[~sig], m, ms=ms, mfc=SURF, mec=c, mew=1.6, zorder=6, ls="none")
def handle(key, label=None): return Line2D([], [], color=COL[key], marker=MK[key], ms=6.2 * (0.86 if MK[key] == "D" else 1), mec=SURF, mew=0.9, lw=1.3, label=label or NAME[key])
# size of each panel's box on the slide (inches), from build_figures_pptx.js
BOX = {"fig2b_concept_heating_and_cooling_branches.png": (3.87, 222 / 72), "fig2c_uhi_effect_percent.png": (5.55, 3.75), "fig2d_uhi_effect_kwh.png": (5.55, 3.75),
       "fig3b_concept_postponed_reversal.png": (3.87, 196 / 72), "fig3cd_reversal_temperature.png": (11.4, 5.35), "fig4b_concept_heat_island_shift.png": (3.87, 208 / 72),
       "fig4c_summer_response_by_regime.png": (5.9, 3.3), "fig4d_source_of_extra_use.png": (5.1, 3.3), "fig4e_exposure_above_35.png": (5.1, 3.3), "fig4f_hourly_uhi_response.png": (5.9, 3.3)}
DPI, PADIN = 400, 0.04
def save(fig, name, tight=True):
    """save at exactly the size of the panel's box: with a tight bounding box the figure is resized until the trimmed image fills
    the box (labels keep their size in points, the axes take what is left); the last pixels are padded or trimmed"""
    from PIL import Image
    bw, bh = BOX[name]
    if tight:
        for _ in range(25):
            fig.canvas.draw(); bb = fig.get_tightbbox(fig.canvas.get_renderer()); w, h = bb.width + 2 * PADIN, bb.height + 2 * PADIN
            if abs(w - bw) < 0.002 and abs(h - bh) < 0.002: break
            fw, fh = fig.get_size_inches(); fig.set_size_inches(fw + (bw - w), fh + (bh - h))
    fig.savefig(PAN / name, dpi=DPI, facecolor=SURF, **({"bbox_inches": "tight", "pad_inches": PADIN} if tight else {})); plt.close(fig)
    im = Image.open(PAN / name).convert("RGBA"); W, H = round(bw * DPI), round(bh * DPI)
    if im.size != (W, H):
        out = Image.new("RGBA", (W, H), (255, 255, 255, 255)); out.paste(im.crop((0, 0, min(W, im.width), min(H, im.height))), ((W - min(W, im.width)) // 2, (H - min(H, im.height)) // 2)); im = out
    im.save(PAN / name, dpi=(DPI, DPI)); print("saved", name, im.size)

# =====================================================================================================================
# Figure 2 results: effect of UHI intensity by daily maximum temperature (January-September)
e8 = pd.read_csv(OUT / "E8_seasons_daily_cross_section.csv"); e8 = e8[e8.state == "tmax"].sort_values("lo_edge")
cr = pd.read_csv(OUT / "E8b_sign_change_temperature.csv"); cr = cr[(cr.state == "tmax") & (cr.spec == "linear interaction") & (cr.outcome == "D")].iloc[0]
LAB = ["<5", "5–10", "10–15", "15–20", "20–25", "25–30", "30–35", "≥35"]; X = np.arange(8)
xc = lambda T: (T - 2.5) / 5.0                    # temperature -> position on the bin axis (5-10 -> 1)
d = e8[e8.outcome == "D"]; pct = 100 * d.coef.values / d.mean_daily_D.values; plo = 100 * d.lo2.values / d.mean_daily_D.values; phi = 100 * d.hi2.values / d.mean_daily_D.values
fig, ax = base(5.55, 3.75)
ax.axvspan(-0.6, xc(cr.crossing), color=BLUE_T, lw=0, zorder=0); ax.axvspan(xc(cr.crossing), 7.6, color=PINK_T, lw=0, zorder=0)
ax.axvspan(xc(cr.cross_lo), xc(cr.cross_hi), color=BEIGE_T, lw=0, zorder=0.2); ax.axvline(xc(cr.crossing), color=INK, lw=0.9, ls=(0, (4, 3)), zorder=1)
ax.axhline(0, color=INK, lw=0.9, zorder=3); dots(ax, X, pct, plo, phi, "D", ms=7)
ax.set_xticks(X); ax.set_xticklabels(LAB); ax.set_xlim(-0.6, 7.6); ax.set_ylim(-10.5, 8.6); ax.set_yticks(range(-10, 9, 2))
ax.set_xlabel("Daily maximum temperature of the cell (°C)"); ax.set_ylabel("Change in daily electricity use\nper +1 °C of UHI intensity (%)")
ax.text(-0.42, -9.9, "Heat island saves electricity", fontsize=FS, fontweight="bold", va="bottom"); ax.text(7.45, 8.15, "Heat island adds\nelectricity use", fontsize=FS, fontweight="bold", ha="right", va="top", linespacing=1.15)
ax.annotate(f"sign change\nat {rnd(cr.crossing)} °C\n({rnd(cr.cross_lo)}–{rnd(cr.cross_hi)})", (xc(cr.crossing), -5.6), (xc(cr.crossing) + 0.45, -7.4), fontsize=FS - 1, color=INK, va="center", linespacing=1.2, arrowprops=dict(arrowstyle="-", color=INK, lw=0.6))
save(fig, "fig2c_uhi_effect_percent.png")
fig, ax = base(5.55, 3.75)
ax.axvspan(-0.6, xc(cr.crossing), color=BLUE_T, lw=0, zorder=0); ax.axvspan(xc(cr.crossing), 7.6, color=PINK_T, lw=0, zorder=0); ax.axhline(0, color=INK, lw=0.9, zorder=3)
for o, dx in [("D", -0.22), ("B", 0.0), ("N", 0.22)]:
    t = e8[e8.outcome == o]; dots(ax, X + dx, t.coef.values, t.lo2.values, t.hi2.values, o, ms=6.2)
ax.set_xticks(X); ax.set_xticklabels(LAB); ax.set_xlim(-0.6, 7.6); ax.set_xlabel("Daily maximum temperature of the cell (°C)"); ax.set_ylabel("Change per +1 °C of UHI intensity\n(kWh per cell-day)")
ax.legend(handles=[handle("D"), handle("B"), handle("N")], frameon=False, loc="lower right", handlelength=1.7, borderaxespad=0.3)
save(fig, "fig2d_uhi_effect_kwh.png")

# =====================================================================================================================
# Figure 3 results: reversal temperatures and responses, as heat arrives and at fixed local sunshine
rev = pd.read_csv(OUT / "E10_reversal_temperature.csv"); sl = pd.read_csv(OUT / "E10_slopes.csv")
MAIN, FIX = "main: daily maximum temperature, quadratic spline", "at fixed local sunshine"
R = lambda spec, o: rev[(rev.spec == spec) & (rev.outcome == o)].iloc[0]
ROW = {"D": 2, "B": 1, "N": 0}; DODGE = {"D": -0.75, "B": 0.0, "N": 0.75}; SHORT = {"D": "Total use", "B": "Grid purchases", "N": "Net grid load"}
fig = plt.figure(figsize=(11.4, 5.35), facecolor=SURF)
gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 3.2], left=0.118, right=0.992, top=0.90, bottom=0.095, wspace=0.05, hspace=0.06); XL = (4, 39.5)
for c, spec in enumerate([MAIN, FIX]):
    top = fig.add_subplot(gs[0, c]); ax = fig.add_subplot(gs[1, c], sharex=top); rs = {o: R(spec, o) for o in "DBN"}
    for a in (top, ax):
        a.set_facecolor(SURF)
        for sp in ["top", "right"]: a.spines[sp].set_visible(False)
    if c == 0: w0, w1 = rs["D"].t_star, rs["N"].lo                       # window: use already rising with heat, net grid load not yet
    else: w0, w1 = min(r.t_star for r in rs.values()), max(r.t_star for r in rs.values())
    for a in (top, ax): a.axvspan(XL[0], w0, color=BLUE_T, lw=0, zorder=0); a.axvspan(w0, w1, color=BEIGE_T, lw=0, zorder=0); a.axvspan(w1, XL[1], color=PINK_T, lw=0, zorder=0)
    for o in "DBN":
        r, y = rs[o], ROW[o]
        if bool(r.at_boundary):
            top.annotate("", (39.3, y), (r.lo, y), arrowprops=dict(arrowstyle="-|>", color=COL[o], lw=2.0, shrinkA=0, shrinkB=0, mutation_scale=12), zorder=4); top.plot([r.lo], [y], "|", ms=9, mew=2.0, color=COL[o], zorder=5)
            top.text(r.lo - 0.6, y, f"no reversal below {rnd(r.lo, 0)} °C", ha="right", va="center", fontsize=FS - 0.5)
        else:
            top.plot([r.lo, r.hi], [y, y], color=COL[o], lw=2.0, solid_capstyle="round", zorder=4); top.plot([r.t_star], [y], MK[o], ms=7.5 * (0.86 if MK[o] == "D" else 1), mfc=COL[o], mec=SURF, mew=1.2, zorder=5)
            side = (r.hi + 0.6, "left") if o != "B" else (r.lo - 0.6, "right")
            top.text(side[0], y, f"{rnd(r.t_star)} °C ({rnd(r.lo)}–{rnd(r.hi)})", ha=side[1], va="center", fontsize=FS - 0.5)
    top.set_ylim(-0.65, 2.65); top.set_yticks([2, 1, 0]); top.tick_params(axis="y", length=0); top.tick_params(axis="x", labelbottom=False, length=0); top.spines["left"].set_visible(False); top.spines["bottom"].set_color("#9a9a9a")
    if c == 0:
        top.set_yticklabels([SHORT[o] for o in "DBN"], fontsize=FS)
        for lab, o in zip(top.get_yticklabels(), "DBN"): lab.set_fontweight("bold" if o == "N" else "normal")
    else: top.set_yticklabels([])
    ax.axhline(0, color=INK, lw=0.9, zorder=3)
    for o in "DBN":
        t = sl[(sl.spec == spec) & (sl.outcome == o)].sort_values("temperature"); dots(ax, t.temperature.values + DODGE[o], t.slope.values, t.lo.values, t.hi.values, o, ms=6.6)
    ax.set_xlim(*XL); ax.set_xticks(range(5, 40, 5)); ax.set_ylim(-135, 52); ax.set_xlabel("Daily maximum temperature (°C)"); ax.grid(axis="y", color=GRID_T, lw=0.8, zorder=0.5); ax.set_axisbelow(True)
    if c == 0:
        ax.set_ylabel("Change per +1 °C in daily maximum\ntemperature (kWh per cell-day)")
        ax.text((w0 + w1) / 2, -129, "Use rises with heat,\nnet grid load does not", fontsize=FS, fontweight="bold", ha="center", va="bottom", linespacing=1.2)
        top.set_title("Heat as it arrives, with the sunshine that accompanies it", loc="left", fontsize=FS, fontweight="bold", pad=8,
                      x=(0.014 - 0.118) / ((0.992 - 0.118) / 2.05))      # starts at the left edge of the panel, over the row labels, leaving room for the letter d
        ax.text(4.6, 47, "above zero: more heat adds load\nbelow zero: more heat removes load", fontsize=FS - 1, color=INK, va="top", linespacing=1.3)
    else:
        ax.tick_params(axis="y", labelleft=False)
        ax.text(w0 - 0.8, -129, "All three reverse within\n1.5 °C of each other", fontsize=FS, fontweight="bold", ha="right", va="bottom", linespacing=1.2)
        ax.legend(handles=[Line2D([], [], marker="o", ls="none", ms=6.2, mfc=SOFT, mec=SURF, mew=1.0, label="interval excludes zero"), Line2D([], [], marker="o", ls="none", ms=6.2, mfc=SURF, mec=SOFT, mew=1.5, label="interval includes zero")],
                  loc="upper left", frameon=False, handletextpad=0.3, borderaxespad=0.3)
        top.set_title("The same heat at fixed local sunshine", loc="left", fontsize=FS, fontweight="bold", pad=8)
save(fig, "fig3cd_reversal_temperature.png", tight=False)

# =====================================================================================================================
# Figure 4 results
e5 = pd.read_csv(OUT / "E5_daily_three_regime.csv"); REG = ["<30", "30-35", ">=35"]; X3 = np.arange(3)
fig, ax = base(5.9, 3.3); ax.axvspan(-0.5, 1.5, color=BEIGE_T, lw=0, zorder=0); ax.axvspan(1.5, 2.5, color=PINK_T, lw=0, zorder=0); ax.axhline(0, color=INK, lw=0.9, zorder=3)
ax.grid(axis="y", color=GRID_T, lw=0.8, zorder=0.5)
for o, dx in [("G", -0.2), ("D", 0.0), ("N", 0.2)]:
    t = e5[e5["var"] == o].set_index("regime").loc[REG]; dots(ax, X3 + dx, t.slope.values, t.lo_day.values, t.hi_day.values, o, ms=7)
ax.set_xticks(X3); ax.set_xticklabels(["<30", "30–35", "≥35"]); ax.set_xlim(-0.5, 2.5); ax.set_xlabel("Daily maximum temperature (°C)"); ax.set_ylabel("Change per +1 °C in daily maximum\ntemperature (kWh per cell-day)")
ax.legend(handles=[handle("G"), handle("D"), handle("N")], frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=1.7, columnspacing=1.3, borderaxespad=0.2)
ax.text(2.45, ax.get_ylim()[0] + 4, "beyond the buffer", fontsize=FS, fontweight="bold", ha="right", va="bottom")
save(fig, "fig4c_summer_response_by_regime.png")

e5c = pd.read_csv(OUT / "E5c_marginal_shares.csv"); t = e5c[e5c.spec.str.startswith("total")].set_index("quantity")
PV_F, GR_F = _mix(GREEN, 0.50), _mix(BLUE, 0.62)        # bars: tinted fill with an outline in the series colour, like the bands and lines of panel f
fig, ax = base(5.0, 3.3); BW = 0.46
ax.axvspan(-0.55, 0.5, color=BEIGE_T, lw=0, zorder=0); ax.axvspan(0.5, 1.75, color=PINK_T, lw=0, zorder=0); ax.grid(axis="y", color=GRID_T, lw=0.8, zorder=0.5)      # the two regimes, as in panel c
for i, k in enumerate(["30-35", ">=35"]):
    pv = t.loc[f"PV self-consumed share, {k}"]; gr = t.loc[f"grid-purchased share, {k}"]
    ax.bar(i, 100 * pv.est, width=BW, color=PV_F, edgecolor=GREEN, lw=1.4, zorder=3); ax.bar(i, 100 * gr.est - 1.2, width=BW, bottom=100 * pv.est + 1.2, color=GR_F, edgecolor=BLUE, lw=1.4, zorder=3)
    ax.vlines(i, 100 * pv.lo, 100 * pv.hi, color=USE, lw=1.3, zorder=5); ax.plot([i], [100 * pv.est], "o", ms=5.2, mfc=SURF, mec=USE, mew=1.2, zorder=6)
    ax.text(i + BW / 2 + 0.06, 100 * pv.est / 2, f"{rnd(100*pv.est, 0)}%", va="center", fontsize=FS, fontweight="bold"); ax.text(i + BW / 2 + 0.06, 100 * pv.est + 100 * gr.est / 2, f"{rnd(100*gr.est, 0)}%", va="center", fontsize=FS)
ax.set_xticks([0, 1]); ax.set_xticklabels(["30–35", "≥35"]); ax.set_xlim(-0.55, 1.75); ax.set_ylim(0, 104); ax.set_xlabel("Daily maximum temperature (°C)"); ax.set_ylabel("Source of the extra electricity\nused per +1 °C (%)")
ax.legend(handles=[Patch(facecolor=GR_F, edgecolor=BLUE, lw=1.2, label="Bought from the grid"), Patch(facecolor=PV_F, edgecolor=GREEN, lw=1.2, label="Supplied by rooftop PV")],
          frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, columnspacing=1.2, handlelength=1.1, borderaxespad=0.2)
save(fig, "fig4d_source_of_extra_use.png")

e11 = pd.read_csv(OUT / "E11_exposure_reference_sensitivity.csv"); t = e11[(e11.part.str.startswith("c")) & (e11.threshold == 35)]
fig, ax = base(5.0, 3.3); v = 100 * t.share_cell_days.values; xs = np.arange(len(v)); BW = 0.5
# one quantity, one hue: the red of 'days beyond the buffer' in panel b; the observed share is drawn stronger than the counterfactual ones
ax.bar(xs, v, width=BW, color=[_mix(RED, 0.35)] + [_mix(RED, 0.72)] * (len(v) - 1), edgecolor=[RED] + [_mix(RED, 0.25)] * (len(v) - 1), lw=1.4, zorder=3)
for i, a in enumerate(v):
    if a < 0.3: ax.plot([i - BW / 2, i + BW / 2], [0.12, 0.12], color=_mix(RED, 0.25), lw=1.6, solid_capstyle="butt", zorder=4)      # a visible stub where the share is about zero
    ax.text(i, a + 0.6, f"{rnd(a)}%", ha="center", fontsize=FS, fontweight="bold" if i == 0 else "normal")
ax.set_xticks(xs); ax.set_xticklabels(["observed", "−25%", "−50%", "−75%", "−100%"]); ax.set_ylim(0, 24.5); ax.set_xlabel("UHI intensity removed"); ax.set_ylabel("Summer cell-days reaching 35 °C (%)")
save(fig, "fig4e_exposure_above_35.png")

pr = pd.read_csv(OUT / "E9_hourly_profile.csv"); u = pr[pr.component == "U"].sort_values("hour"); x = u.hour + 0.5
fig, ax = base(5.9, 3.3)
for a, b in [(0, 7), (17, 24)]: ax.axvspan(a, b, color=NIGHT_T, lw=0, zorder=0)
ax.grid(axis="y", color=GRIDC, lw=0.7, zorder=0.5); ax.axhline(0, color=INK, lw=0.9, zorder=3)
ax.fill_between(x, u.B_lo, u.B_hi, color=BLUE, alpha=0.18, lw=0, zorder=1); ax.fill_between(x, u.S_lo, u.S_hi, color=GREEN, alpha=0.2, lw=0, zorder=1)
ax.plot(x, u.B, color=BLUE, lw=2.0, zorder=5, label="Bought from the grid"); ax.plot(x, u.S, color=GREEN, lw=2.0, zorder=5, label="Supplied by rooftop PV")
ax.set_xlim(0, 24); ax.set_xticks(range(0, 25, 3)); ax.set_xlabel("Hour of day"); ax.set_ylabel("Change per +1 °C of UHI intensity\n(kWh per cell-hour)")
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, columnspacing=1.2, handlelength=1.6, borderaxespad=0.2)
y0 = ax.get_ylim()[0]; ax.text(3.5, y0 + 0.06, "night", fontsize=FS, fontweight="bold", ha="center", va="bottom"); ax.text(20.5, y0 + 0.06, "night", fontsize=FS, fontweight="bold", ha="center", va="bottom")
save(fig, "fig4f_hourly_uhi_response.png")

# =====================================================================================================================
# Concept diagrams (schematic, not data)
def concept(w, h):
    fig, ax = plt.subplots(figsize=(w, h), facecolor=SURF); ax.set_facecolor(SURF)
    for s in ["top", "right"]: ax.spines[s].set_visible(False)
    ax.set_yticks([]); return fig, ax
def arr(ax, p, q, color, lw=1.8, ms=11, style="-|>"): ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, shrinkA=0, shrinkB=0, zorder=7))
sp = lambda z: np.log1p(np.exp(z))

# ---- Figure 2b: one curve, two branches; the heat island moves a building to the right along it
fig, ax = concept(3.87, 3.08); T = np.linspace(0, 42, 400); TB = 24.0
f = lambda t: 1.0 + 0.105 * sp((TB - 3.5 - t) / 3.0) + 0.21 * sp((t - TB - 2.0) / 2.5)
ax.axvspan(0, TB, color=BLUE_T, lw=0, zorder=0); ax.axvspan(TB, 42, color=PINK_T, lw=0, zorder=0); ax.axvline(TB, color=INK, lw=0.9, ls=(0, (4, 3)), zorder=1)
ax.plot(T, f(T), color=USE, lw=2.4, zorder=5)
for t0, col, lab, dy, ha in [(7.0, BLUE, "less\nheating", 1, "left"), (27.5, RED, "more\ncooling", -1, "left")]:
    t1 = t0 + 5.5; ax.plot([t0], [f(t0)], "o", ms=6.5, mfc=SURF, mec=USE, mew=1.5, zorder=8); arr(ax, (t0, f(t0)), (t1, f(t0)), "#8a1f1a", lw=1.4, ms=9)
    arr(ax, (t1, f(t0)), (t1, f(t1)), col, lw=2.6, ms=12); ax.plot([t1], [f(t1)], "o", ms=6.5, mfc=USE, mec=SURF, mew=1.0, zorder=8)
    ax.text((t0 + t1) / 2, f(t0) + 0.045 * dy, "+1 °C", fontsize=FS - 1, color="#8a1f1a", ha="center", va="bottom" if dy > 0 else "top", fontweight="bold")
    ax.text(t1 + 0.9, (f(t0) + f(t1)) / 2, lab, fontsize=FS - 0.5, color=INK, ha=ha, va="center", linespacing=1.1)
ax.text(1.2, f(1.2) + 0.11, "Heating", fontsize=FS + 0.5, fontweight="bold", ha="left", va="bottom"); ax.text(37.0, f(41.0), "Cooling", fontsize=FS + 0.5, fontweight="bold", ha="right", va="center")
ax.text(TB / 2, 0.87, "Heat island\nsaves electricity", fontsize=FS - 0.5, fontweight="bold", ha="center", va="bottom", linespacing=1.15); ax.text((TB + 42) / 2, 0.87, "Heat island\nadds use", fontsize=FS - 0.5, fontweight="bold", ha="center", va="bottom", linespacing=1.15)
ax.set_xlim(0, 42); ax.set_ylim(0.85, f(42) + 0.06); ax.set_xticks([TB]); ax.set_xticklabels(["≈24 °C"]); ax.set_xlabel("Daily maximum temperature"); ax.set_ylabel("Daily electricity use")
save(fig, "fig2b_concept_heating_and_cooling_branches.png")

# ---- Figure 3b: use minus generation; rooftop PV postpones the point at which heat burdens the grid
fig, ax = concept(3.87, 2.72); T = np.linspace(8, 40, 500); sg = lambda z: 1 / (1 + np.exp(-z))
u = 30 * np.tanh((T - 23) / 9.0); p = (22 + 16 * sg((T - 20) / 4.0)) * (1 - 0.85 * sg((T - 35.5) / 1.0)); n = u - p
tn = T[np.argmin(np.abs(n) + (T < 30) * 1e3)]
for a, b, c in [(8, 23, BLUE_T), (23, tn, BEIGE_T), (tn, 40, PINK_T)]: ax.axvspan(a, b, color=c, lw=0, zorder=0)
ax.fill_between(T, n, u, color=GREEN, alpha=0.2 if LIGHT else 0.30, lw=0, zorder=2); ax.axhline(0, color=INK, lw=0.9, zorder=3)
ax.plot(T, u, color=USE, lw=2.3, zorder=5); ax.plot(T, n, color=RED, lw=2.3, zorder=5)
for tx in (23, tn): ax.axvline(tx, color=INK, lw=0.9, ls=(0, (4, 3)), zorder=1)
ax.plot([23], [0], "o", ms=6.5, mfc=USE, mec=SURF, mew=1.0, zorder=8); ax.plot([tn], [0], "D", ms=6, mfc=RED, mec=SURF, mew=1.0, zorder=8)
ytop = 50; arr(ax, (23.3, ytop), (tn - 0.3, ytop), INK, lw=1.2, ms=9, style="<|-|>"); ax.text((23 + tn) / 2, ytop + 4, "postponed by\nrooftop PV", fontsize=FS - 0.5, fontweight="bold", ha="center", va="bottom", linespacing=1.1)
ax.text(28.9, 29.5, "Electricity use", fontsize=FS - 1, color=USE, fontweight="bold", ha="center", va="bottom"); ax.text(9, n[np.argmin(np.abs(T - 12))] - 5, "Net grid load", fontsize=FS - 0.5, color="#b0221c", fontweight="bold", ha="left", va="top")
mid = lambda t: np.interp(t, T, (u + n) / 2)                                      # the label follows the band between the two curves
ax.text(15.5, mid(15.5), "met by rooftop PV", fontsize=FS - 1, color="#245f37", fontweight="bold", ha="center", va="center", rotation_mode="anchor",
        rotation=np.degrees(np.arctan2(mid(21) - mid(10), 21 - 10)), transform_rotates_text=True)
ax.set_xlim(8, 40); ax.set_ylim(-72, 88); ax.set_yticks([0]); ax.set_xticks([23, tn]); ax.set_xticklabels(["≈23 °C", "≈35 °C"]); ax.set_xlabel("Daily maximum temperature"); ax.set_ylabel("Response to +1 °C")
save(fig, "fig3b_concept_postponed_reversal.png")

# ---- Figure 4b: the heat island shifts city temperatures past the ceiling of the buffer
fig, ax = concept(3.87, 2.72); T = np.linspace(24, 40.5, 500); pdf = lambda t, m, s: np.exp(-0.5 * ((t - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))
bg, city = pdf(T, 30.6, 1.6), pdf(T, 33.2, 2.2)      # widths chosen so that about one fifth of city days lie beyond 35 degC, as observed
ax.axvspan(24, 35, color=BEIGE_T, lw=0, zorder=0); ax.axvspan(35, 40.5, color=PINK_T, lw=0, zorder=0); ax.axvline(35, color=INK, lw=0.9, ls=(0, (4, 3)), zorder=1)
ax.fill_between(T, 0, bg, color="#a9adb3", alpha=0.35, lw=0, zorder=2); ax.plot(T, bg, color="#70757d", lw=2.0, zorder=5)
ax.fill_between(T[T >= 35], 0, city[T >= 35], color=RED, alpha=0.55, lw=0, zorder=3); ax.plot(T, city, color=RED, lw=2.3, zorder=6)
yb, yc = bg.max(), city.max(); arr(ax, (30.6, yb + 0.012), (33.2, yb + 0.012), "#8a1f1a", lw=1.5, ms=10); ax.text(31.9, yb + 0.02, "heat island", fontsize=FS - 0.5, color="#8a1f1a", fontweight="bold", ha="center", va="bottom")
ax.text(24.35, yb * 0.80, "Regional\nbackground", fontsize=FS - 0.5, color="#4a4e55", fontweight="bold", ha="left", va="center", linespacing=1.1); ax.text(33.85, yc * 0.50, "City", fontsize=FS - 0.5, color="#b0221c", fontweight="bold", ha="center", va="center")
ax.annotate("days beyond\nthe buffer", (36.3, pdf(36.3, 33.2, 2.2) * 0.45), (37.6, yc * 0.78), fontsize=FS - 0.5, fontweight="bold", ha="center", va="bottom", linespacing=1.1, arrowprops=dict(arrowstyle="-", color=INK, lw=0.7))
ax.set_xlim(24, 40.5); ax.set_ylim(0, yb + 0.075); ax.set_xticks([35]); ax.set_xticklabels(["≈35 °C\nceiling of the PV buffer"]); ax.set_xlabel("Daily maximum temperature in summer", labelpad=4); ax.set_ylabel("Share of days")
save(fig, "fig4b_concept_heat_island_shift.png")
