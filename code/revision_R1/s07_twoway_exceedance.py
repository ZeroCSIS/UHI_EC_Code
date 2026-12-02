"""E6: key cross-sectional results with two-way (station, day) clustering; pooled temperature ranges; hourly-resolution replication;
heat-island contribution to exceedance of 35 degC."""
import numpy as np, pandas as pd, time
from rpaths import *
from rest import *
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
t0 = time.time()
p = pd.read_parquet(CACHE / "cells_lagged.parquet")
CTRL = ["mobilityw", "precip_mm", "wind_speed_mps", "contract_num"]
REGS = L("uhi") + L("Bw") + L("Sw") + CTRL
OUTS = {"D": "Dw", "B": "Bw", "S": "Sw", "G": "Gw", "N": "Nw"}
rows = []; store = {}
RANGES = {"20-25": (20, 25), "25-30": (25, 30), "30-35": (30, 35), "35-40": (35, 40), "<31": (20, 31), "31-33": (31, 33), ">=33": (33, 40), ">=34": (34, 40)}
for rname, (lo, hi) in RANGES.items():
    s = p[p.valid & (p.t_urban >= lo) & (p.t_urban < hi)]
    for o, col in OUTS.items():
        f = fit_fe(s, col, L("uhi"), REGS, twoway=True); store[(rname, o)] = f
        se2 = se_twoway(f)
        rows.append(dict(resolution="30 min", range=rname, outcome=o, coef=f.est, se_station=f.se, se_twoway=se2, lo2=f.est - 1.96 * se2, hi2=f.est + 1.96 * se2, n=f.n, days=f.n_days, stations=f.n_cl))
    print(rname, round(time.time() - t0), flush=True)
drv = []
for a, b in [("30-35", "35-40"), ("<31", ">=33"), ("<31", ">=34")]:
    for o in OUTS:
        e, se, l, h = combine_twoway([store[(b, o)], store[(a, o)]], [1, -1]); drv.append(dict(quantity=f"{o}: ({b}) minus ({a})", est=e, lo=l, hi=h))
for rname in ["25-30", "30-35", "35-40", "<31", ">=33"]:
    r, se, l, h = ratio_twoway(store[(rname, "B")], store[(rname, "D")]); drv.append(dict(quantity=f"grid share dB/dD at {rname}", est=r, lo=l, hi=h))
# ---- hourly replication (on-the-hour temperature only; electricity summed over the two half hours)
q = p[["grid_id", "station_id", "time", "valid", "t_urban", "uhi", "Bw", "Sw", "Xw", "mobilityw", "precip_mm", "wind_speed_mps", "contract_num"]].copy()
q["hs"] = q.time.dt.floor("h")
e = q.groupby(["grid_id", "hs"], sort=False).agg(station_id=("station_id", "first"), nv=("valid", "sum"), Bw=("Bw", "sum"), Sw=("Sw", "sum"), Xw=("Xw", "sum"),
                                                  mobilityw=("mobilityw", "mean"), precip_mm=("precip_mm", "sum"), contract_num=("contract_num", "mean")).reset_index()
on = q[q.time.dt.minute == 0][["grid_id", "hs", "t_urban", "uhi", "wind_speed_mps"]]
h = e.merge(on, on=["grid_id", "hs"], how="left").rename(columns={"hs": "time"}).sort_values(["grid_id", "time"]).reset_index(drop=True)
for c in ["Bw", "Sw", "Xw"]: h.loc[h.nv < 2, c] = np.nan
h["Dw"] = h.Bw + h.Sw; h["Gw"] = h.Sw + h.Xw; h["Nw"] = h.Bw - h.Xw
h = add_lags(h, ["uhi", "Bw", "Sw"], 3)
REGH = L("uhi", 3) + L("Bw", 3) + L("Sw", 3) + CTRL
for rname, (lo, hi) in RANGES.items():
    s = h[(h.nv == 2) & (h.t_urban >= lo) & (h.t_urban < hi)]
    for o, col in OUTS.items():
        f = fit_fe(s, col, L("uhi", 3), REGH, twoway=True)
        if f is None: continue
        store[("H", rname, o)] = f; se2 = se_twoway(f)
        rows.append(dict(resolution="hourly", range=rname, outcome=o, coef=f.est, se_station=f.se, se_twoway=se2, lo2=f.est - 1.96 * se2, hi2=f.est + 1.96 * se2, n=f.n, days=f.n_days, stations=f.n_cl))
print("hourly", round(time.time() - t0), flush=True)
for a, b in [("30-35", "35-40"), ("<31", ">=33")]:
    for o in OUTS:
        e_, se, l, hh = combine_twoway([store[("H", b, o)], store[("H", a, o)]], [1, -1]); drv.append(dict(quantity=f"hourly {o}: ({b}) minus ({a})", est=e_, lo=l, hi=hh))
res = pd.DataFrame(rows); res.to_csv(OUT / "E6_twoway_hourly.csv", index=False)
res["cell"] = res.coef.map(lambda x: f"{x:+.3f}") + np.where((res.lo2 > 0) | (res.hi2 < 0), "*", "")
for r in ["30 min", "hourly"]:
    t = res[res.resolution == r]; print(r, "(per 30 min / per hour; * = two-way clustered 95% CI excludes 0)")
    print(t.pivot_table(index="range", columns="outcome", values="cell", aggfunc="first").reindex(list(RANGES))[list(OUTS)].to_string())
print(res[(res.outcome == "N")][["resolution", "range", "coef", "se_station", "se_twoway", "n", "days"]].round(3).to_string())
drv = pd.DataFrame(drv); drv.to_csv(OUT / "E6_derived.csv", index=False); print(drv.round(3).to_string())
# ---- heat-island contribution to exceedance
c = p[["grid_id", "time", "day", "t_urban", "uhi", "valid", "hour"]].copy(); c["tref"] = c.t_urban - c.uhi
cd = c.groupby(["grid_id", "day"]).agg(tmax=("t_urban", "max"), trefmax=("tref", "max")).reset_index()
ex = dict(cell_days=len(cd), share_days_ge35_actual=float((cd.tmax >= 35).mean()), share_days_ge35_reference=float((cd.trefmax >= 35).mean()),
          share_halfhours_ge35_actual=float((c.t_urban >= 35).mean()), share_halfhours_ge35_reference=float((c.tref >= 35).mean()),
          share_halfhours_ge30_actual=float((c.t_urban >= 30).mean()), share_halfhours_ge30_reference=float((c.tref >= 30).mean()),
          mean_uhi_all=float(c.uhi.mean()), mean_uhi_dark=float(c[(c.hour >= 17) | (c.hour < 7)].uhi.mean()), mean_uhi_sunlit=float(c[c.hour.between(7, 16)].uhi.mean()),
          mean_uhi_when_ge35=float(c[c.t_urban >= 35].uhi.mean()))
pd.Series(ex).to_csv(OUT / "E6_exceedance.csv"); print(pd.Series(ex).round(4).to_string())
print("done", round(time.time() - t0))
