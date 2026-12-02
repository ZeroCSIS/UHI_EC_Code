"""E8: daily cross-sectional heat-island design across January-September 2024 (monthly panels):
does the effect of the heat island on electricity demand and on the grid change sign with temperature?"""
import numpy as np, pandas as pd, time
from rpaths import *
from rest import *
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
gk = pd.read_csv(GRID_KEY); st = pd.read_parquet(PANEL, columns=["grid_id", "station_id"]).drop_duplicates()
key = gk.merge(st, on="grid_id", how="left")
parts = []
for m in range(1, 10):
    f = MONTHLY / f"2024_{m:02d}" / f"analysis_panel_2024_{m:02d}.parquet"
    d = pd.read_parquet(f, columns=["time", "mesh_id", "uhi", "t_urban", "power_allused", "power_buy", "power_selfpvuse", "power_sell", "mobility", "precip_mm", "wind_speed_mps", "contract_num"])
    d["mesh_id"] = d.mesh_id.astype("int64"); d = d.merge(key, on="mesh_id", how="left")
    d["valid"] = d.power_allused > 0
    d = d.rename(columns={"power_allused": "D", "power_buy": "B", "power_selfpvuse": "S", "power_sell": "X"})
    for c in ["precip_mm", "wind_speed_mps"]: d.loc[d[c] == -999, c] = np.nan
    d["G"] = d.S + d.X; d["N"] = d.B - d.X; d["day"] = d.time.dt.normalize()
    v = d[d.valid]
    cd = v.groupby(["grid_id", "day"]).agg(n=("D", "size"), station_id=("station_id", "first"), tmax=("t_urban", "max"), tmean=("t_urban", "mean"), uhi_mean=("uhi", "mean"),
                                           mob=("mobility", "mean"), precip=("precip_mm", "sum"), wind=("wind_speed_mps", "mean"), contract=("contract_num", "mean"),
                                           **{c: (c, "sum") for c in ["D", "G", "S", "B", "X", "N"]}).reset_index()
    cd = cd[cd.n == 48]; cd["month"] = m; parts.append(cd); print(m, len(cd), cd.grid_id.nunique(), cd.station_id.nunique(), flush=True)
cd = pd.concat(parts, ignore_index=True); cd["time"] = pd.to_datetime(cd.day); cd.to_parquet(CACHE / "cell_day_jan_sep.parquet")
print("cell-days:", len(cd), "cells:", cd.grid_id.nunique(), "stations:", cd.station_id.nunique(), "days:", cd.day.nunique(), "| missing station:", cd.station_id.isna().sum())
cd = cd.dropna(subset=["station_id"])
CT = ["mob", "precip", "wind", "contract"]; OUTS = ["D", "B", "S", "G", "N"]
rows = []; store = {}
BINS = [(-10, 5), (5, 10), (10, 15), (15, 20), (20, 25), (25, 30), (30, 35), (35, 45)]
for state in ["tmean", "tmax"]:
    for lo, hi in BINS:
        s = cd[(cd[state] >= lo) & (cd[state] < hi)]
        if len(s) < 500: continue
        for o in OUTS:
            f = fit_fe(s, o, ["uhi_mean"], ["uhi_mean"] + CT, twoway=True)
            if f is None: continue
            se2 = se_twoway(f); store[(state, lo, o)] = f
            rows.append(dict(state=state, bin=f"{lo}-{hi}", lo_edge=lo, outcome=o, coef=f.est, lo2=f.est - 1.96 * se2, hi2=f.est + 1.96 * se2, n=f.n, days=f.n_days, cells=f.n_ent, stations=f.n_cl,
                             mean_daily_D=float(s.D.mean())))
res = pd.DataFrame(rows); res.to_csv(OUT / "E8_seasons_daily_cross_section.csv", index=False)
res["cell"] = res.coef.map(lambda x: f"{x:+.1f}") + np.where((res.lo2 > 0) | (res.hi2 < 0), "*", "")
for state in ["tmean", "tmax"]:
    t = res[res.state == state]; print("by daily", state, "(kWh per cell-day per degC of daily mean heat-island intensity; * two-way 95%)")
    print(t.pivot_table(index="lo_edge", columns="outcome", values="cell", aggfunc="first")[OUTS].to_string())
    print(t[t.outcome == "D"].set_index("lo_edge")[["n", "days", "cells", "stations", "mean_daily_D"]].round(0).T.to_string())
# by month, pooled over temperature
rows = []
for m in range(1, 10):
    s = cd[cd.month == m]
    for o in OUTS:
        f = fit_fe(s, o, ["uhi_mean"], ["uhi_mean"] + CT, twoway=True); se2 = se_twoway(f)
        rows.append(dict(month=m, outcome=o, coef=f.est, lo2=f.est - 1.96 * se2, hi2=f.est + 1.96 * se2, n=f.n, tmean=float(s.tmean.mean()), mean_daily_D=float(s.D.mean())))
bm = pd.DataFrame(rows); bm.to_csv(OUT / "E8_by_month.csv", index=False)
bm["cell"] = bm.coef.map(lambda x: f"{x:+.1f}") + np.where((bm.lo2 > 0) | (bm.hi2 < 0), "*", "")
print(bm.pivot_table(index="month", columns="outcome", values="cell", aggfunc="first")[OUTS].to_string()); print(bm[bm.outcome == "D"].set_index("month")[["n", "tmean", "mean_daily_D"]].round(1).T.to_string())
