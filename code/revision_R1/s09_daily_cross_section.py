"""E7: daily cross-sectional heat-island effect (cell and day effects): daily energy balance on the cell's daily heat-island intensity,
by day category of the cell's daily maximum temperature. No sub-daily dynamics, no interpolated temperatures.
E3b: temperature coefficient of PV yield from pyranometer stations."""
import numpy as np, pandas as pd
from rpaths import *
from rest import *
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
p = pd.read_parquet(CACHE / "cells.parquet")
v = p[p.valid]
cd = v.groupby(["grid_id", "day"]).agg(n=("D", "size"), station_id=("station_id", "first"), tmax=("t_urban", "max"), uhi_mean=("uhi", "mean"), uhi_at_max=("uhi", "max"),
                                       mob=("mobility", "mean"), precip=("precip_mm", "sum"), wind=("wind_speed_mps", "mean"), contract=("contract_num", "mean"),
                                       **{c: (c, "sum") for c in ["D", "G", "S", "B", "X", "N"]}).reset_index()
cd = cd[cd.n == 48].copy(); cd["time"] = pd.to_datetime(cd.day)
cd["metro_tmax"] = cd.groupby("day").tmax.transform("mean")
rows = []; store = {}
OUTS = ["D", "B", "S", "G", "N"]
for state, col in [("cell daily maximum temperature", "tmax"), ("metropolitan mean of daily maximum temperature", "metro_tmax")]:
    for rname, (lo, hi) in {"<30": (-50, 30), "30-35": (30, 35), ">=35": (35, 60), "<31": (-50, 31), ">=33": (33, 60), "all": (-50, 60)}.items():
        s = cd[(cd[col] >= lo) & (cd[col] < hi)]
        for o in OUTS:
            f = fit_fe(s, o, ["uhi_mean"], ["uhi_mean", "mob", "precip", "wind", "contract"], twoway=True)
            if f is None: continue
            store[(state, rname, o)] = f; se2 = se_twoway(f)
            rows.append(dict(state=state, regime=rname, outcome=o, coef=f.est, lo2=f.est - 1.96 * se2, hi2=f.est + 1.96 * se2, n=f.n, days=f.n_days, cells=f.n_ent, stations=f.n_cl))
res = pd.DataFrame(rows); res.to_csv(OUT / "E7_daily_cross_section.csv", index=False)
res["cell"] = res.coef.map(lambda x: f"{x:+.1f}") + np.where((res.lo2 > 0) | (res.hi2 < 0), "*", "")
for st in res.state.unique():
    t = res[res.state == st]; print(st, "(kWh per cell-day per degC of daily mean heat-island intensity; * two-way 95%)")
    print(t.pivot_table(index="regime", columns="outcome", values="cell", aggfunc="first").reindex(["<30", "30-35", ">=35", "<31", ">=33", "all"])[OUTS].to_string())
    print(t[t.outcome == "D"].set_index("regime")[["n", "days", "cells", "stations"]].T.to_string())
drv = []
for st in res.state.unique():
    for a, b in [("30-35", ">=35"), ("<30", ">=35"), ("<31", ">=33")]:
        for o in OUTS:
            e, se, l, h = combine_twoway([store[(st, b, o)], store[(st, a, o)]], [1, -1]); drv.append(dict(state=st, quantity=f"{o}: ({b}) minus ({a})", est=e, lo=l, hi=h))
    for r in ["<30", "30-35", ">=35"]:
        rr, se, l, h = ratio_twoway(store[(st, r, "B")], store[(st, r, "D")]); drv.append(dict(state=st, quantity=f"grid share dB/dD, {r}", est=rr, lo=l, hi=h))
drv = pd.DataFrame(drv); drv.to_csv(OUT / "E7_derived.csv", index=False); print(drv.round(2).to_string())
# ---- E3b: PV yield temperature coefficient at pyranometer stations
hr = pd.read_parquet(CACHE / "station_hourly.parquet"); st = pd.read_csv(CACHE / "stations.csv")
w = pd.read_parquet(WEATHER, columns=["timestamp", "station_en", "solar_MJ_m2", "temperature_c"])
out = []
for name in ["Choshi", "Tokyo"]:
    sid = st.loc[st.station == name, "station_id"].iloc[0]
    a = hr[hr.station_id == sid].set_index("hourstamp"); b = w[w.station_en == name].set_index("timestamp")
    df = pd.DataFrame({"cf": a.I, "R": b.solar_MJ_m2.shift(-1).reindex(a.index), "T": a["T"], "hour": a.hour, "doy": a.index.dayofyear}).dropna()
    for sel_name, sel in [("09-15h, R>=1.5 MJ/m2", df[df.hour.between(9, 14) & (df.R >= 1.5)]), ("09-15h, R>=2.5 MJ/m2 (clear)", df[df.hour.between(9, 14) & (df.R >= 2.5)])]:
        y = np.log(sel.cf / sel.R)                         # log yield per unit irradiance
        X = np.column_stack([np.ones(len(sel)), sel["T"] - 30, pd.get_dummies(sel.hour, drop_first=True, dtype=float), sel.doy - 213])
        bcoef, *_ = np.linalg.lstsq(X, y, rcond=None); e = y - X @ bcoef
        # day-clustered SE
        XtXi = np.linalg.inv(X.T @ X); g = pd.factorize(sel.index.normalize())[0]; Sg = np.zeros((g.max() + 1, X.shape[1])); np.add.at(Sg, g, X * e.to_numpy()[:, None])
        V = XtXi @ (Sg.T @ Sg) @ XtXi; se = np.sqrt(V[1, 1])
        out.append(dict(station=name, sample=sel_name, n=len(sel), days=int(g.max() + 1), pct_per_degC=100 * bcoef[1], lo=100 * (bcoef[1] - 1.96 * se), hi=100 * (bcoef[1] + 1.96 * se), T_range=f"{sel['T'].min():.1f}-{sel['T'].max():.1f}"))
out = pd.DataFrame(out); out.to_csv(OUT / "E3b_pv_yield_temperature.csv", index=False); print(out.round(2).to_string())
