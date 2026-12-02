"""E11: how robust is 'the regional background never reached 35 degC while 20.6% of urban cell-days did'?
(a) four definitions of the reference temperature; (b) individual reference stations; (c) share of cell-days at or above 35 degC
when a fraction k of each cell's heat-island intensity is removed (k = 0 ... 1)."""
import numpy as np, pandas as pd
from rpaths import *
p = pd.read_parquet(PANEL); print(p.columns.tolist()[:25])
gid = "grid_id" if "grid_id" in p.columns else "mesh_id"
p = p[[gid, "time", "t_urban", "uhi"]].dropna(); p["day"] = p.time.dt.floor("D")
rows = []
for k in [0, 0.25, 0.5, 0.75, 1.0]:
    cf = (p.t_urban - k * p.uhi).groupby([p[gid], p.day]).max()
    for thr in [33, 34, 35]: rows.append(dict(part="c: remove fraction k of heat-island intensity", item=f"k={k}", threshold=thr, share_cell_days=float((cf >= thr).mean()), n=len(cf)))
r = pd.read_parquet(ARCH / "deid__t_ref_summer.parquet"); r["day"] = r.timestamp.dt.floor("D")
dm = r.groupby("day")[["t_ref_q25", "t_ref_mean", "t_ref_q25_alt", "t_ref_mean_alt"]].max()
for c in dm.columns:
    for thr in [33, 34, 35]: rows.append(dict(part="a: reference definition", item=c, threshold=thr, share_cell_days=float((dm[c] >= thr).mean()), n=len(dm), max_temp=float(dm[c].max())))
w = pd.read_parquet(WEATHER); w = w[(w.timestamp >= "2024-07-01") & (w.timestamp < "2024-09-01")]; w["day"] = w.timestamp.dt.floor("D")
sm = w.groupby(["station_en", "day"]).temperature_c.max().unstack(0)
for s in ["Choshi", "Kamogawa", "Katori", "Kumagaya", "Kyonan", "Otaki", "Tonosho", "Yokoshibahikari"]:
    if s in sm.columns and sm[s].notna().sum() > 0: rows.append(dict(part="b: individual reference station (hourly records)", item=s, threshold=35, share_cell_days=float((sm[s] >= 35).mean()), n=int(sm[s].notna().sum()), max_temp=float(sm[s].max()), days_ge35=int((sm[s] >= 35).sum())))
    else: rows.append(dict(part="b: individual reference station (hourly records)", item=s, threshold=35, n=0))
res = pd.DataFrame(rows); res.to_csv(OUT / "E11_exposure_reference_sensitivity.csv", index=False)
pd.set_option("display.width", 220); print(res.round(3).to_string(index=False))
