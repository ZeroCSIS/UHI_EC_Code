"""F1 placebo: shift the weekly calendar by k days (k = 0 is the true calendar); also day-clustered inference."""
import numpy as np, pandas as pd
from rpaths import *
from rest import *
pd.set_option("display.width", 250)
hr = pd.read_parquet(CACHE / "station_hourly.parquet").sort_values(["station_id", "hourstamp"]).reset_index(drop=True).rename(columns={"hourstamp": "time"})
keep = hr.groupby("station_id").I.apply(lambda s: s.notna().mean()) > 0.5
hr = hr[hr.station_id.isin(keep[keep].index)].reset_index(drop=True)
hr["dow"] = hr.time.dt.dayofweek; hr["dmean"] = hr.D / hr.n_cells
hol = pd.to_datetime(["2024-07-15", "2024-08-12"])
hr = hr[~hr.day.between("2024-08-13", "2024-08-16")].copy()
hr["sh"] = hr.station_id.astype(str) + "_" + hr.hour.astype(str)
hr["daystr"] = hr.day.astype(str)
true_off = ((hr.dow >= 5) | hr.day.isin(hol)).astype(float)
rows = []
for col in ["dmean", "mobility"]:
    tmp = hr.assign(off=true_off)
    g = tmp.groupby(["station_id", "hour", "off"])[col].mean().unstack("off")
    gap = (g[0.0] - g[1.0]).rename("gap").reset_index()
    x = hr.merge(gap, on=["station_id", "hour"], how="left"); scale = x.drop_duplicates(["station_id", "hour"]).gap.std()
    for k in range(7):
        off = (((x.dow + k) % 7) >= 5).astype(float) if k else ((x.dow >= 5) | x.day.isin(hol)).astype(float)
        x["z"] = off * x.gap / scale
        d = x.dropna(subset=["uhi", "z"]).copy()
        d[["uhi", "z"]] = d[["uhi", "z"]] - d.groupby("sh")[["uhi", "z"]].transform("mean")
        f = fit_fe(d, "uhi", ["z"], ["z"], entity="station_id")
        fd = fit_fe(d, "uhi", ["z"], ["z"], entity="station_id", cluster="daystr")
        rows.append(dict(exposure=col, shift_days=k, coef=f.est, se_station=f.se, se_day=fd.se, t_station=f.est / f.se, t_day=fd.est / fd.se))
out = pd.DataFrame(rows); out.to_csv(OUT / "F1_weekly_cycle_placebo.csv", index=False); print(out.round(4).to_string())
