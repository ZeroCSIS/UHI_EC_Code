"""P1-P3: PV thermal channel at station level (hourly), net of local sunshine.
P1 exposure model; P2 shift-share with leave-one-out metropolitan capacity factor; P3 night-time heat island after sunny days."""
import numpy as np, pandas as pd, time
from rpaths import *
from rest import *
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
hr = pd.read_parquet(CACHE / "station_hourly.parquet").sort_values(["station_id", "hourstamp"]).reset_index(drop=True)
hr = hr.rename(columns={"hourstamp": "time"})
keep = hr.groupby("station_id").I.apply(lambda s: s.notna().mean()) > 0.5
hr = hr[hr.station_id.isin(keep[keep].index)].reset_index(drop=True)
print("stations:", hr.station_id.nunique(), "hours:", hr.time.nunique())
hr["gd"] = hr.gdens / 100.0            # generation density in 100 kWh per km2 per hour
hr = add_lags(hr, ["uhi", "I", "gd", "T"], 3, entity="station_id")
hr["I_l0"] = hr.I; hr["gd_l0"] = hr.gd
hr["T_pre"] = hr["T_l3"]
rows = []
def rec(tag, regime, f, extra=None):
    if f is None: return
    l, h = f.ci(); d = dict(design=tag, regime=regime, coef=f.est, lo=l, hi=h, n=f.n, stations=f.n_cl, days=f.n_days)
    if extra: d.update(extra)
    rows.append(d)
REG = {"<25": (-50, 25), "25-30": (25, 30), "30-35": (30, 35), ">=35": (35, 60), "all": (-50, 60)}
# ---- P1: exposure model. Coefficient = cumulative (lags 0-3 h) effect of 100 kWh/km2/h of PV generation on station temperature anomaly, net of local sunshine
for rname, (lo, hi) in REG.items():
    s = hr[(hr.T_pre >= lo) & (hr.T_pre < hi)]
    for tag, sel in [("P1 all hours", s), ("P1 daytime 08-17h", s[s.hour.between(8, 16)])]:
        regs = L("gd", 3, 0) + L("I", 3, 0) + L("uhi", 3) + ["precip", "wind"]
        rec(tag + " | PV generation density, net of sunshine", rname, fit_fe(sel, "uhi", L("gd", 3, 0), regs, entity="station_id"))
        rec(tag + " | sunshine proxy itself", rname, fit_fe(sel, "uhi", L("I", 3, 0), regs, entity="station_id"))
        regs0 = L("gd", 3, 0) + L("uhi", 3) + ["precip", "wind"]
        rec(tag + " | PV generation density, sunshine NOT controlled", rname, fit_fe(sel, "uhi", L("gd", 3, 0), regs0, entity="station_id"))
# ---- P2: shift-share
tot = hr.groupby("time").agg(Gt=("G", "sum"), Ct=("cap", "sum"))
hr = hr.merge(tot, on="time", how="left")
hr["CF_loo"] = (hr.Gt - hr.G.fillna(0)) / (2 * (hr.Ct - hr.cap.fillna(0)))
hr["z_pv"] = hr.dens_kw_km2 / 100.0 * hr.CF_loo            # exposure: 100 kW/km2 x metropolitan capacity factor
hr["z_urb"] = hr.urban_hard_share * hr.CF_loo
hr["z_green"] = hr.green_agri_share * hr.CF_loo
hr["z_water"] = hr.water_coast_share * hr.CF_loo
hr["sh"] = hr.station_id.astype(str) + "_" + hr.hour.astype(str)
def fit_sh(sel, dep, sumc, regs):
    """station x hour-of-day effects removed by within transformation first, then station and timestamp effects (exact)."""
    d = sel.dropna(subset=[dep] + regs).copy()
    cols = [dep] + regs
    d[cols] = d[cols] - d.groupby("sh")[cols].transform("mean")
    return fit_fe(d, dep, sumc, regs, entity="station_id")
for rname, (lo, hi) in REG.items():
    s = hr[(hr.T_pre >= lo) & (hr.T_pre < hi) & hr.hour.between(6, 18)]
    rec("P2 shift-share | PV density x metropolitan capacity factor (controls: land-use shares x capacity factor)", rname,
        fit_sh(s, "uhi", ["z_pv"], ["z_pv", "z_urb", "z_green", "precip", "wind"]))
    rec("P2 shift-share | no land-use controls", rname, fit_sh(s, "uhi", ["z_pv"], ["z_pv", "precip", "wind"]))
# ---- P3: night-time
day = hr[hr.hour.between(6, 17)].groupby(["station_id", "day"]).agg(sun=("I", "mean"), tday=("T", "max"), uhi_day=("uhi", "mean")).reset_index()
nt = hr.copy(); nt["nday"] = np.where(nt.hour >= 21, nt.day, nt.day - pd.Timedelta(days=1)); nt = nt[(nt.hour >= 21) | (nt.hour < 5)]
night = nt.groupby(["station_id", "nday"]).agg(uhi_night=("uhi", "mean"), nh=("uhi", "count"), wind_n=("wind", "mean"), precip_n=("precip", "sum")).reset_index().rename(columns={"nday": "day"})
dn = day.merge(night, on=["station_id", "day"]).merge(hr.drop_duplicates("station_id")[["station_id", "dens_kw_km2", "urban_hard_share", "green_agri_share"]], on="station_id")
dn = dn[dn.nh == 8]; dn["time"] = pd.to_datetime(dn.day)
dn["sun_pv"] = dn.sun * dn.dens_kw_km2 / 100.0; dn["sun_urb"] = dn.sun * dn.urban_hard_share; dn["sun_green"] = dn.sun * dn.green_agri_share
for rname, (lo, hi) in {"Tmax<30": (-50, 30), "Tmax 30-35": (30, 35), "Tmax>=35": (35, 60), "all": (-50, 60)}.items():
    s = dn[(dn.tday >= lo) & (dn.tday < hi)]
    rec("P3 night heat island | sunshine x PV density (controls: sunshine, sunshine x land use, daytime heat island)", rname,
        fit_fe(s, "uhi_night", ["sun_pv"], ["sun_pv", "sun", "sun_urb", "sun_green", "uhi_day", "wind_n", "precip_n"], entity="station_id"))
    rec("P3 night heat island | no land-use controls", rname, fit_fe(s, "uhi_night", ["sun_pv"], ["sun_pv", "sun", "uhi_day", "wind_n", "precip_n"], entity="station_id"))
res = pd.DataFrame(rows); res.to_csv(OUT / "P1_P3_thermal_channel.csv", index=False)
res["cell"] = res.coef.map(lambda x: f"{x:+.4f}") + np.where((res.lo > 0) | (res.hi < 0), "*", "")
res["ci"] = "[" + res.lo.map(lambda x: f"{x:+.3f}") + ", " + res.hi.map(lambda x: f"{x:+.3f}") + "]"
pd.set_option("display.max_colwidth", 120)
print(res[["design", "regime", "cell", "ci", "n", "stations", "days"]].to_string())
# July / August split of the pooled P1-P3 estimates
print("month split (pooled regimes):")
for mm in [7, 8]:
    s = hr[hr.time.dt.month == mm]
    f = fit_fe(s[s.hour.between(8, 16)], "uhi", L("gd", 3, 0), L("gd", 3, 0) + L("I", 3, 0) + L("uhi", 3) + ["precip", "wind"], entity="station_id")
    f2 = fit_sh(s[s.hour.between(6, 18)], "uhi", ["z_pv"], ["z_pv", "z_urb", "z_green", "precip", "wind"])
    s3 = dn[dn.time.dt.month == mm]
    f3 = fit_fe(s3, "uhi_night", ["sun_pv"], ["sun_pv", "sun", "sun_urb", "sun_green", "uhi_day", "wind_n", "precip_n"], entity="station_id")
    print(mm, "P1 daytime:", round(f.est, 4), [round(x, 4) for x in f.ci()], "| P2:", round(f2.est, 4), [round(x, 4) for x in f2.ci()], "| P3:", round(f3.est, 4), [round(x, 4) for x in f3.ci()])
