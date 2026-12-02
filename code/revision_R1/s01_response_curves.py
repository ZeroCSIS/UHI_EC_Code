"""E1/E2: temperature response curves of the prosumer energy balance (no timestamp effects)."""
import numpy as np, pandas as pd
from rpaths import *
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
p = pd.read_parquet(CACHE / "cells.parquet")
v = p[p.valid].copy()
VARS = ["D", "G", "S", "B", "X", "N"]
# per-contract normalisation is avoided: use within cell x half-hour-of-day deviations (kWh per 30 min per cell)
def within(df, cols, keys):
    g = df.groupby(keys)[cols].transform("mean")
    return df[cols] - g + df[cols].mean()
WINDOWS = {"10-14h": (10, 13), "14-17h": (14, 16), "17-21h": (17, 20), "21-05h": None}
rows = []
for wname, hh in WINDOWS.items():
    s = v[v.hour.between(*hh)] if hh else v[(v.hour >= 21) | (v.hour < 5)]
    s = s.copy()
    s[VARS] = within(s, VARS, ["grid_id", "hod"])
    s["Tbin"] = np.floor(s.t_urban).astype(int)
    g = s.groupby("Tbin").agg(n=("D", "size"), days=("day", "nunique"), **{c: (c, "mean") for c in VARS})
    g = g[g.n >= 300].reset_index(); g["window"] = wname
    rows.append(g)
out = pd.concat(rows, ignore_index=True); out.to_csv(OUT / "E1_response_curves.csv", index=False)
for w in WINDOWS: print(w); print(out[out.window == w].drop(columns="window").round(2).to_string(index=False))
# E2 daily
full_day = v.groupby(["grid_id", "day"]).agg(n=("D", "size"), tmax=("t_urban", "max"), tmean=("t_urban", "mean"), **{c: (c, "sum") for c in VARS}).reset_index()
full_day = full_day[full_day.n == 48]
print("cell-days with complete 48 half hours:", len(full_day), "cells:", full_day.grid_id.nunique(), "days:", full_day.day.nunique())
d = full_day.copy(); d["dow"] = pd.to_datetime(d.day).dt.dayofweek
d[VARS] = within(d, VARS, ["grid_id"])
d["Tbin"] = np.floor(d.tmax).astype(int)
g = d.groupby("Tbin").agg(n=("D", "size"), days=("day", "nunique"), **{c: (c, "mean") for c in VARS}); g = g[g.n >= 100]
g.reset_index().to_csv(OUT / "E2_daily_curves.csv", index=False)
print("DAILY sums (kWh per cell-day), within-cell, by daily max temperature"); print(g.round(1).to_string())
full_day.to_parquet(CACHE / "cell_day.parquet")
