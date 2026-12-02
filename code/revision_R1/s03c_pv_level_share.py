"""E5d: level of the PV contribution by temperature regime (summer daily panel, complete cell-days).
E5c gives the share of the ADDITIONAL use per degree that PV supplies (76% at 30-35 degC, 33% at or above 35 degC).
This script gives the complementary level figure: the share of ALL electricity used on a cell-day that is self-consumed
PV generation (sum of S over cell-days divided by sum of D), by regime of the cell's daily maximum temperature.
Intervals: day-block bootstrap (calendar days resampled with replacement, 500 replications, seed 7)."""
import numpy as np, pandas as pd
from rpaths import *
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
rng = np.random.default_rng(7)
d = pd.read_parquet(CACHE / "cell_day_plus.parquet")
REG = ["<30", "30-35", ">=35"]
d["regime"] = pd.cut(d.tmax, [-np.inf, 30, 35, np.inf], right=False, labels=REG).astype(str)
def shares(df):
    g = df.groupby("regime")[["S", "G", "D"]].sum().reindex(REG)
    s = g.S / g.D; q = g.G / g.D
    return np.r_[s.to_numpy(), s[">=35"] - s["30-35"], q.to_numpy()]
est = shares(d)
days = np.array(sorted(d.day.unique())); byday = {k: v for k, v in d.groupby("day")}
bs = np.array([shares(pd.concat([byday[k] for k in rng.choice(days, len(days))], ignore_index=True)) for _ in range(500)])
lo, hi = np.nanpercentile(bs, [2.5, 97.5], axis=0)
g = d.groupby("regime")
base = pd.DataFrame({"cell_days": g.size(), "cells": g.grid_id.nunique(), "days": g.day.nunique(), "D": g.D.mean(), "G": g.G.mean(), "S": g.S.mean(), "B": g.B.mean(), "X": g.X.mean(), "N": g.N.mean()}).reindex(REG)
rows = []
for i, r in enumerate(REG):
    rows.append(dict(quantity="self-supplied share of electricity use (S/D)", regime=r, est=est[i], lo=lo[i], hi=hi[i], **base.loc[r].to_dict()))
rows.append(dict(quantity="self-supplied share, >=35 minus 30-35", regime="difference", est=est[3], lo=lo[3], hi=hi[3]))
for i, r in enumerate(REG):
    rows.append(dict(quantity="generation relative to electricity use (G/D)", regime=r, est=est[4 + i], lo=lo[4 + i], hi=hi[4 + i], **base.loc[r].to_dict()))
# the same comparison within cells that have days in both upper regimes, so that the mix of cells does not drive it
w = d[d.regime.isin(["30-35", ">=35"])].groupby(["grid_id", "regime"])[["S", "D"]].sum().unstack().dropna()
for r in ["30-35", ">=35"]:
    rows.append(dict(quantity="self-supplied share, cells observed in both upper regimes", regime=r, est=w[("S", r)].sum() / w[("D", r)].sum(), cells=len(w)))
out = pd.DataFrame(rows); out.to_csv(OUT / "E5d_pv_level_share.csv", index=False)
print(out.round(4).to_string())
