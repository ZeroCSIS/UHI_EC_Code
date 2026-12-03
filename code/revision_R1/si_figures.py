"""Supplementary Figures S3, S11 and S12.
S3  overview of key variables, summer 2024 (median and interquartile range across cells per 30-min step); reads the summer panel.
S11 sign consistency of the land-use interaction test; S12 marginal-effect curves (pooled 20-40 degC); both read the result
files of si_landuse_interaction.py. The station ticks in S12 need the restricted land-use and station-key files; without
them the figure is drawn without ticks."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.dates as mdates
from matplotlib.patches import Patch
from rpaths import PANEL, OUT, FIG, LANDUSE, STATION_KEY

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight"})
R = pd.read_csv(OUT / "S_landuse_interaction.csv")
C = pd.read_csv(OUT / "S_landuse_interaction_curves.csv")
CH = [("UHI->EC", "UHI → total use"), ("UHI->buy", "UHI → grid purchases"), ("PV->UHI", "PV self-consumption → UHI")]
SH = [("urban_share", "Moderator: impervious (built-up) share"), ("green_share", "Moderator: vegetated share")]
BINS = ["20-25", "25-30", "30-35", "35-40"]
P = pd.read_parquet(PANEL, columns=["grid_id", "station_id", "time", "power_allused", "power_buy", "power_selfpvuse", "uhi", "t_urban", "mobility"])

# ---- Figure S11
fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.6), sharey=True)
for ax, (sv, title), letter in zip(axes, SH, "AB"):
    for i, (ch, _) in enumerate(CH):
        for j, b in enumerate(BINS):
            r = R[(R.channel == ch) & (R.share_var == sv) & (R.bin == b)].iloc[0]
            b0 = R[(R.channel == ch) & (R.share_var == "none") & (R.bin == b)].iloc[0]
            same = np.sign(r.me_q50) == np.sign(b0.base)
            sig = (r.me_q50_lo > 0) or (r.me_q50_hi < 0)
            ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor="#c9d7e6" if same else "#d08c3c", edgecolor="white", lw=1.5))
            fmt = (lambda v: f"{v:+.4f}") if ch == "PV->UHI" else (lambda v: f"{v:+.3f}")
            ax.text(j + .5, i + .40, fmt(r.me_q50) + ("*" if sig else ""), ha="center", va="center", fontsize=7)
            ax.text(j + .5, i + .68, "(" + fmt(b0.base) + ")", ha="center", va="center", fontsize=7, color="#555555")
    ax.set_xlim(0, 4); ax.set_ylim(3, 0)
    ax.set_xticks(np.arange(4) + .5); ax.set_xticklabels([b.replace("-", "–") for b in BINS])
    ax.set_yticks(np.arange(3) + .5); ax.set_yticklabels([c[1] for c in CH])
    ax.set_xlabel("Cell temperature (°C)"); ax.set_title(title)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.text(-0.02, 1.08, letter, transform=ax.transAxes, fontweight="bold", fontsize=9, ha="right")
axes[1].tick_params(labelleft=False)
fig.legend(handles=[Patch(facecolor="#c9d7e6", label="Same sign as the model without interaction (in parentheses)")], loc="lower center",
           bbox_to_anchor=(0.55, -0.02), frameon=False, fontsize=7)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(FIG / "FigS11_landuse_sign.png", dpi=400)
plt.close(fig)

# ---- Figure S12
used = None
try:
    st = pd.read_csv(STATION_KEY).merge(pd.read_csv(LANDUSE).rename(columns={"station_en": "station"}), on="station")
    st = st[st.landuse_area_m2 > 0].copy()
    st["urban_share"] = st.urban_hard_share
    st["green_share"] = st.green_agri_share.fillna(0) + st.golf_share.fillna(0)
    samp = P[(P.power_allused > 0) & P.t_urban.between(20, 40, inclusive="left")]
    used = st[st.station_id.isin(samp.station_id.unique())]
except FileNotFoundError:
    pass
fig, axes = plt.subplots(3, 2, figsize=(6.5, 6.6))
units = {"UHI->EC": "kWh/30 min per °C", "UHI->buy": "kWh/30 min per °C", "PV->UHI": "10$^{-3}$ °C per kWh/30 min"}
k = 0
for i, (ch, chl) in enumerate(CH):
    sc = 1000 if ch == "PV->UHI" else 1
    for j, (sv, _) in enumerate(SH):
        ax = axes[i, j]
        g = C[(C.channel == ch) & (C.share_var == sv) & (C.bin == "pooled 20-40")]
        ax.fill_between(g.share_value, g.lo * sc, g.hi * sc, color="#d9d9d9", lw=0)
        ax.plot(g.share_value, g.me * sc, color="#222222", lw=1.4)
        ax.axhline(0, color="#777777", lw=0.6, ls="--")
        ylo, yhi = ax.get_ylim()
        if used is not None:
            ax.plot(used[sv], np.full(len(used), ylo + 0.03 * (yhi - ylo)), "|", color="#555555", ms=4, mew=0.6)
        ax.set_ylim(ylo, yhi); ax.set_xlim(0, 1)
        ax.set_xlabel("Impervious (built-up) share" if sv == "urban_share" else "Vegetated share")
        ax.set_ylabel(units[ch]); ax.set_title(chl, loc="left")
        ax.text(-0.22, 1.06, "ABCDEF"[k], transform=ax.transAxes, fontweight="bold", fontsize=9)
        k += 1
fig.tight_layout()
fig.savefig(FIG / "FigS12_landuse_curves.png", dpi=400)
plt.close(fig)

# ---- Figure S3
P["valid"] = P.power_allused > 0
for c in ["power_allused", "power_buy", "power_selfpvuse"]:
    P.loc[~P.valid, c] = np.nan
V = [("uhi", "UHI intensity", "°C"), ("power_allused", "Total electricity use", "kWh per 30 min"), ("power_buy", "Grid purchases", "kWh per 30 min"),
     ("power_selfpvuse", "PV self-consumption", "kWh per 30 min"), ("t_urban", "Cell air temperature", "°C"), ("mobility", "Real-time population", "persons")]
q = P.groupby("time")[[v for v, _, _ in V]].quantile([.25, .5, .75]).unstack()
fig, axes = plt.subplots(3, 2, figsize=(6.5, 6.0), sharex=True)
for k, (ax, (v, title, unit)) in enumerate(zip(axes.flat, V)):
    ax.fill_between(q.index, q[(v, .25)], q[(v, .75)], color="#d9d9d9", lw=0)
    ax.plot(q.index, q[(v, .5)], color="#222222", lw=0.5)
    ax.set_ylabel(unit); ax.set_title(title, loc="left")
    ax.text(-0.17, 1.06, "ABCDEF"[k], transform=ax.transAxes, fontweight="bold", fontsize=9)
for ax in axes[-1]:
    ax.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1, 15]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
fig.tight_layout()
fig.savefig(FIG / "FigS3_overview_key_variables.png", dpi=400)
plt.close(fig)
print("saved", FIG)
