"""F1: weekly-cycle test for an anthropogenic-heat signal in station temperature anomalies.
F2: long-run loop gain of the heat-island <-> demand system (hourly, station level), station-block bootstrap."""
import numpy as np, pandas as pd, time
from rpaths import *
from rest import *
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_colwidth", 110)
rng = np.random.default_rng(11)
hr = pd.read_parquet(CACHE / "station_hourly.parquet").sort_values(["station_id", "hourstamp"]).reset_index(drop=True).rename(columns={"hourstamp": "time"})
keep = hr.groupby("station_id").I.apply(lambda s: s.notna().mean()) > 0.5
hr = hr[hr.station_id.isin(keep[keep].index)].reset_index(drop=True)
hr["dow"] = hr.time.dt.dayofweek
hol = pd.to_datetime(["2024-07-15", "2024-08-12"])
hr["off"] = ((hr.dow >= 5) | hr.day.isin(hol)).astype(float)
hr["obon"] = hr.day.between("2024-08-13", "2024-08-16")
hr["sh"] = hr.station_id.astype(str) + "_" + hr.hour.astype(str)
hr["dmean"] = hr.D / hr.n_cells
rows = []
# ---------- F1
b = hr[~hr.obon].copy()
for name, col in [("mobility (persons)", "mobility"), ("metered demand (kWh per cell-hour)", "dmean")]:
    g = b.groupby(["station_id", "hour", "off"])[col].mean().unstack("off")
    gap = (g[0.0] - g[1.0]).rename("gap").reset_index()             # weekday minus off-day activity
    x = b.merge(gap, on=["station_id", "hour"], how="left")
    scale = x.drop_duplicates(["station_id", "hour"]).gap.std()
    x["z"] = x.off * x.gap / scale                                   # in SD units of the activity gap
    for wname, sel in [("all hours", x), ("daytime 08-18h", x[x.hour.between(8, 17)]), ("night 20-05h", x[(x.hour >= 20) | (x.hour < 5)])]:
        d = sel.dropna(subset=["uhi", "z"]).copy()
        d[["uhi", "z"]] = d[["uhi", "z"]] - d.groupby("sh")[["uhi", "z"]].transform("mean")
        f = fit_fe(d, "uhi", ["z"], ["z"], entity="station_id")
        l, h = f.ci()
        rows.append(dict(test="F1 weekly cycle: off-day x weekday-minus-off-day gap in " + name, window=wname, coef=f.est, lo=l, hi=h, n=f.n, stations=f.n_cl,
                         note="expected sign if anthropogenic heat matters: negative (less activity on off-days where weekday activity is higher -> cooler)"))
    # first stage sanity: does activity itself follow z?
    d = x.dropna(subset=[col, "z"]).copy(); d[[col, "z"]] = d[[col, "z"]] - d.groupby("sh")[[col, "z"]].transform("mean")
    f = fit_fe(d, col, ["z"], ["z"], entity="station_id"); l, h = f.ci()
    rows.append(dict(test="F1 first stage: activity on z, " + name, window="all hours", coef=f.est, lo=l, hi=h, n=f.n, stations=f.n_cl, note=f"gap SD = {scale:.2f}"))
f1 = pd.DataFrame(rows); f1.to_csv(OUT / "F1_weekly_cycle.csv", index=False); print(f1.drop(columns="note").round(4).to_string())
# ---------- F2
K = 3
hr = add_lags(hr, ["uhi", "dmean", "I", "T"], K, entity="station_id")
hr["T_pre"] = hr["T_l3"]
def loop(df, ctrl_sun=True):
    regsH = L("uhi", K) + L("dmean", K) + (L("I", K) if ctrl_sun else []) + ["precip", "wind"]
    regsD = L("dmean", K) + L("uhi", K) + (L("I", K) if ctrl_sun else []) + ["precip", "wind", "mobility"]
    fH = fit_fe(df, "uhi", L("dmean", K), regsH, entity="station_id"); fD = fit_fe(df, "dmean", L("uhi", K), regsD, entity="station_id")
    if fH is None or fD is None: return None
    aHH = fH.b[L("uhi", K)].sum(); aDD = fD.b[L("dmean", K)].sum()
    mHD = fH.est / (1 - aHH); mDH = fD.est / (1 - aDD)
    return dict(b_HD=fH.est, b_DH=fD.est, own_H=aHH, own_D=aDD, m_HD=mHD, m_DH=mDH, loop_gain=mHD * mDH, short_product=fH.est * fD.est, n=fH.n,
                b_HD_lo=fH.ci()[0], b_HD_hi=fH.ci()[1], b_DH_lo=fD.ci()[0], b_DH_hi=fD.ci()[1])
stations = hr.station_id.unique(); bys = {k: v for k, v in hr.groupby("station_id")}
out = []; t0 = time.time()
for ctrl in [True, False]:
    for rname, (lo, hi) in {"<25": (-50, 25), "25-30": (25, 30), "30-35": (30, 35), ">=35": (35, 60), "all": (-50, 60)}.items():
        sel = lambda d: d[(d.T_pre >= lo) & (d.T_pre < hi)]
        r = loop(sel(hr), ctrl)
        bs = []
        for _ in range(200):
            samp = rng.choice(stations, len(stations), True)
            parts = []
            for j, s in enumerate(samp):
                q = bys[s].copy(); q["station_id"] = f"b{j}"; parts.append(q)
            rr = loop(sel(pd.concat(parts, ignore_index=True)), ctrl)
            if rr: bs.append(rr["loop_gain"])
        r.update(regime=rname, sunshine_controlled=ctrl, gain_lo=float(np.percentile(bs, 2.5)), gain_hi=float(np.percentile(bs, 97.5)))
        out.append(r); print(rname, ctrl, round(time.time() - t0), flush=True)
f2 = pd.DataFrame(out)[["sunshine_controlled", "regime", "n", "b_DH", "b_DH_lo", "b_DH_hi", "b_HD", "b_HD_lo", "b_HD_hi", "own_H", "own_D", "m_DH", "m_HD", "short_product", "loop_gain", "gain_lo", "gain_hi"]]
f2.to_csv(OUT / "F2_loop_gain.csv", index=False); print(f2.round(4).to_string())
