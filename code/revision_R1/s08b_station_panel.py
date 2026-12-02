"""P0: station-level hourly panel, PV capacity density, irradiance proxy and its validation against measured solar radiation."""
import numpy as np, pandas as pd
from rpaths import *
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
p = pd.read_parquet(CACHE / "cells.parquet")
st = pd.read_csv(CACHE / "stations.csv")
ncell = p.drop_duplicates("grid_id").groupby("station_id").size().rename("n_cells")
capc = p.drop_duplicates("grid_id").groupby("station_id").cap.sum().rename("cap_sum")     # kWh per 30 min at near-peak, all metered cells
nmet = p.drop_duplicates("grid_id").groupby("station_id").cap.count().rename("n_metered_cells")
contracts = p[p.valid].groupby(["station_id", "grid_id"]).contract_num.mean().groupby("station_id").sum().rename("contracts")
S = pd.concat([ncell, nmet, capc, contracts], axis=1).reset_index().merge(st, on="station_id", how="left")
S["cap_kw"] = 2 * S.cap_sum
S["area_km2"] = S.n_cells * 0.25
S["dens_kw_km2"] = S.cap_kw / S.area_km2
S["pv_area_frac"] = (S.cap_kw / 0.2) / (S.area_km2 * 1e6)          # 0.2 kW per m2 of module
S["kw_per_contract"] = S.cap_kw / S.contracts
S.to_csv(CACHE / "station_attrs.csv", index=False)
m = S[S.n_metered_cells > 0]
print("stations with metered cells:", len(m))
print(m[["cap_kw", "dens_kw_km2", "pv_area_frac", "kw_per_contract", "contracts", "urban_hard_share", "building_share"]].describe().round(4).to_string())
print("corr(dens, urban_hard_share):", m[["dens_kw_km2", "urban_hard_share", "building_share", "green_agri_share", "contracts"]].corr().round(2).to_string())
# half-hourly station aggregates over valid cells
v = p[p.valid]
g = v.groupby(["station_id", "time"]).agg(G=("G", "sum"), D=("D", "sum"), B=("B", "sum"), S=("S", "sum"), X=("X", "sum"), cap=("cap", "sum"), ncell=("grid_id", "size"),
                                          mobility=("mobility", "mean"), contract=("contract_num", "sum")).reset_index()
tt = p.groupby(["station_id", "time"]).agg(T=("t_urban", "mean"), uhi=("uhi", "mean"), precip=("precip_mm", "mean"), wind=("wind_speed_mps", "mean")).reset_index()
h = tt.merge(g, on=["station_id", "time"], how="left")
h["hourstamp"] = h.time.dt.floor("h")
hr = h.groupby(["station_id", "hourstamp"]).agg(G=("G", "sum"), D=("D", "sum"), B=("B", "sum"), S=("S", "sum"), X=("X", "sum"), cap=("cap", "mean"), nhalf=("G", "count"),
                                               mobility=("mobility", "mean"), precip=("precip", "sum"), wind=("wind", "first")).reset_index()
onhour = h[h.time.dt.minute == 0][["station_id", "time", "T", "uhi"]].rename(columns={"time": "hourstamp"})
hr = hr.merge(onhour, on=["station_id", "hourstamp"], how="left")
hr.loc[hr.nhalf < 2, ["G", "D", "B", "S", "X"]] = np.nan
hr["I"] = hr.G / (2 * hr.cap)                         # hourly capacity factor = irradiance proxy
hr = hr.merge(S[["station_id", "station", "dens_kw_km2", "area_km2", "urban_hard_share", "building_share", "green_agri_share", "water_coast_share", "n_cells"]], on="station_id", how="left")
hr["gdens"] = hr.G / hr.area_km2                      # kWh per km2 per hour
hr["ddens"] = hr.D / hr.area_km2
hr["hour"] = hr.hourstamp.dt.hour; hr["day"] = hr.hourstamp.dt.normalize()
hr.to_parquet(CACHE / "station_hourly.parquet")
print(hr.shape, hr.station_id.nunique(), "stations;", hr.I.notna().mean().round(3), "share with irradiance proxy")
# validation against measured solar radiation (Tokyo, Choshi): hourly MJ/m2 accumulated over the preceding hour
w = pd.read_parquet(WEATHER, columns=["timestamp", "station_en", "solar_MJ_m2", "temperature_c"])
w = w[(w.timestamp >= "2024-07-01") & (w.timestamp < "2024-09-01 01:00") & w.station_en.isin(["Tokyo", "Choshi"])]
val = []
for name in ["Tokyo", "Choshi"]:
    sid = st.loc[st.station == name, "station_id"]
    if sid.empty: continue
    a = hr[hr.station_id == sid.iloc[0]].set_index("hourstamp")
    b = w[w.station_en == name].set_index("timestamp")
    for shift in [0, 1]:          # solar stamped at the end of the hour -> compare with PV in the hour starting one hour earlier
        x = a.I; y = b.solar_MJ_m2.shift(-shift).reindex(x.index)
        ok = x.notna() & y.notna() & (a.hour.between(6, 17))
        # temperature check: panel on-the-hour T vs station record
        tchk = (a["T"] - b.temperature_c.reindex(a.index)).abs().median()
        val.append(dict(station=name, solar_shift_h=shift, n=int(ok.sum()), corr=float(np.corrcoef(x[ok], y[ok])[0, 1]), r2=float(np.corrcoef(x[ok], y[ok])[0, 1] ** 2),
                        n_cells=int(a.n_cells.iloc[0]), dens=float(a.dens_kw_km2.iloc[0]), median_abs_T_diff=float(tchk)))
    # daily totals
    xd = a[a.hour.between(5, 18)].groupby("day").I.mean(); yd = b.solar_MJ_m2.groupby(b.index.normalize()).sum().reindex(xd.index)
    val.append(dict(station=name, solar_shift_h="daily", n=int((xd.notna() & yd.notna()).sum()), corr=float(xd.corr(yd)), r2=float(xd.corr(yd) ** 2)))
val = pd.DataFrame(val); val.to_csv(OUT / "P0_irradiance_proxy_validation.csv", index=False); print(val.round(3).to_string())
# how local is sunshine? share of hourly daytime variance of I that is common across stations
dd = hr[hr.hour.between(8, 15) & hr.I.notna()]
tot = dd.I.var(); within_time = (dd.I - dd.groupby("hourstamp").I.transform("mean")).var()
print("daytime irradiance-proxy variance: total", round(tot, 4), "| within-timestamp (local) share:", round(within_time / tot, 3))
