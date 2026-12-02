"""E6b: hourly replication with a like-for-like information set.
Electricity in hour [t, t+1) on heat-island intensity observed on the hour at t, t-1, t-2 (no interpolated temperatures),
own lags of purchases and self-consumption at t-1..t-3. Two-way (station, day) clustering.
Also the 30-min specification restricted to half hours whose most recent temperature is an actual observation (hh:30 records)."""
import numpy as np, pandas as pd, time
from rpaths import *
from rest import *
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
t0 = time.time()
p = pd.read_parquet(CACHE / "cells_lagged.parquet")
CTRL = ["mobilityw", "precip_mm", "wind_speed_mps", "contract_num"]
OUTS = {"D": "Dw", "B": "Bw", "S": "Sw", "G": "Gw", "N": "Nw"}
RANGES = {"20-25": (20, 25), "25-30": (25, 30), "30-35": (30, 35), "35-40": (35, 40), "<31": (20, 31), ">=33": (33, 40), ">=34": (34, 40)}
q = p[["grid_id", "station_id", "time", "valid", "t_urban", "uhi", "Bw", "Sw", "Xw", "mobilityw", "precip_mm", "wind_speed_mps", "contract_num"]].copy()
q["hs"] = q.time.dt.floor("h")
e = q.groupby(["grid_id", "hs"], sort=False).agg(station_id=("station_id", "first"), nv=("valid", "sum"), Bw=("Bw", "sum"), Sw=("Sw", "sum"), Xw=("Xw", "sum"),
                                                  mobilityw=("mobilityw", "mean"), precip_mm=("precip_mm", "sum"), contract_num=("contract_num", "mean")).reset_index()
on = q[q.time.dt.minute == 0][["grid_id", "hs", "t_urban", "uhi", "wind_speed_mps"]]
h = e.merge(on, on=["grid_id", "hs"], how="left").rename(columns={"hs": "time"}).sort_values(["grid_id", "time"]).reset_index(drop=True)
for c in ["Bw", "Sw", "Xw"]: h.loc[h.nv < 2, c] = np.nan
h["Dw"] = h.Bw + h.Sw; h["Gw"] = h.Sw + h.Xw; h["Nw"] = h.Bw - h.Xw
h = add_lags(h, ["uhi", "Bw", "Sw"], 3); h["uhi_l0"] = h.uhi
UH = ["uhi_l0", "uhi_l1", "uhi_l2"]
REGH = UH + L("Bw", 3) + L("Sw", 3) + CTRL
rows = []; store = {}
for rname, (lo, hi) in RANGES.items():
    s = h[(h.nv == 2) & (h.t_urban >= lo) & (h.t_urban < hi)]
    for o, col in OUTS.items():
        f = fit_fe(s, col, UH, REGH, twoway=True)
        if f is None: continue
        store[(rname, o)] = f; se2 = se_twoway(f)
        rows.append(dict(spec="hourly, on-the-hour temperature at t, t-1, t-2", range=rname, outcome=o, coef=f.est / 2, lo2=(f.est - 1.96 * se2) / 2, hi2=(f.est + 1.96 * se2) / 2, n=f.n, days=f.n_days))
print("hourly", round(time.time() - t0), flush=True)
drv = []
for a, b in [("30-35", "35-40"), ("<31", ">=33"), ("<31", ">=34")]:
    for o in OUTS:
        e_, se, l, hh = combine_twoway([store[(b, o)], store[(a, o)]], [1, -1]); drv.append(dict(quantity=f"hourly {o}: ({b}) minus ({a}), per 30 min", est=e_ / 2, lo=l / 2, hi=hh / 2))
# 30-min specification on hh:30 records only (lag 1 = on-the-hour observation)
REGS = L("uhi") + L("Bw") + L("Sw") + CTRL
for rname, (lo, hi) in RANGES.items():
    s = p[p.valid & (p.time.dt.minute == 30) & (p.t_urban >= lo) & (p.t_urban < hi)]
    for o, col in OUTS.items():
        f = fit_fe(s, col, L("uhi"), REGS, twoway=True)
        if f is None: continue
        se2 = se_twoway(f)
        rows.append(dict(spec="30 min, hh:30 records only", range=rname, outcome=o, coef=f.est, lo2=f.est - 1.96 * se2, hi2=f.est + 1.96 * se2, n=f.n, days=f.n_days))
res = pd.DataFrame(rows); res.to_csv(OUT / "E6b_hourly_replication.csv", index=False)
res["cell"] = res.coef.map(lambda x: f"{x:+.3f}") + np.where((res.lo2 > 0) | (res.hi2 < 0), "*", "")
for sp in res.spec.unique():
    t = res[res.spec == sp]; print(sp, "(kWh per 30 min per degC; * = two-way clustered 95% CI excludes 0)")
    print(t.pivot_table(index="range", columns="outcome", values="cell", aggfunc="first").reindex(list(RANGES))[list(OUTS)].to_string())
drv = pd.DataFrame(drv); drv.to_csv(OUT / "E6b_derived.csv", index=False); print(drv.round(3).to_string())
