"""E9b: two kinds of heat, same model on the monthly panels (default: cooling season June-September 2024).
Usage: python s21_two_kinds_of_heat_cooling_season.py [bootstrap reps] [months, e.g. 6,7,8,9]
E9: two kinds of heat. One daily model with cell effects in which cell temperature is split, as in the manuscript's own
definition, into the rural reference temperature (weather) and the heat-island intensity (urban). Compares who supplies the
heat-driven demand (grid purchases vs PV self-consumption) for each component, and when in the day that demand occurs."""
import numpy as np, pandas as pd, time, sys
from rpaths import *
from rest import *
from rest import _v
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 300)
rng = np.random.default_rng(11); t0 = time.time()
NB = int(sys.argv[1]) if len(sys.argv) > 1 else 600

# ------------------------------------------------------------------ cell-day panel (monthly panels, cooling season)
MONTHS = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "6,7,8,9").split(",")]
TAG = "m" + "".join(str(m) for m in MONTHS)
gk = pd.read_csv(GRID_KEY); stn = pd.read_parquet(PANEL, columns=["grid_id", "station_id"]).drop_duplicates(); key = gk.merge(stn, on="grid_id", how="left")
capt = pd.read_parquet(CACHE / "cells.parquet", columns=["grid_id", "cap"]).drop_duplicates()
parts = []
for m in MONTHS:
    d = pd.read_parquet(MONTHLY / f"2024_{m:02d}" / f"analysis_panel_2024_{m:02d}.parquet",
                        columns=["time", "mesh_id", "uhi", "t_urban", "power_allused", "power_buy", "power_selfpvuse", "power_sell", "mobility", "precip_mm", "wind_speed_mps", "contract_num"])
    d["mesh_id"] = d.mesh_id.astype("int64"); d = d.merge(key, on="mesh_id", how="left").merge(capt, on="grid_id", how="left")
    d = d.rename(columns={"power_allused": "D", "power_buy": "B", "power_selfpvuse": "S", "power_sell": "X"})
    for c in ["precip_mm", "wind_speed_mps"]: d.loc[d[c] == -999, c] = np.nan
    d["G"] = d.S + d.X; d["N"] = d.B - d.X; d["day"] = d.time.dt.normalize(); d["hour"] = d.time.dt.hour
    parts.append(d[(d.D > 0) & d.station_id.notna() & d.cap.notna()])
v = pd.concat(parts, ignore_index=True)
v["tref"] = v.t_urban - v.uhi
chk = v.groupby("time").tref.agg(["min", "max"]); print("months", MONTHS, "| reference temperature identical across cells at each time: max spread =", float((chk["max"] - chk["min"]).max()))
v["dark"] = (v.hour >= 17) | (v.hour < 7)
E = ["D", "B", "S", "G", "X"]
for c in ["D", "B", "S"]:
    v[c + "_dark"] = v[c].where(v.dark, 0.0); v[c + "_sun"] = v[c].where(~v.dark, 0.0)
cd = v.groupby(["grid_id", "day"]).agg(n=("D", "size"), station_id=("station_id", "first"), tmax=("t_urban", "max"), tmean=("t_urban", "mean"),
                                       uhi_mean=("uhi", "mean"), W=("tref", "mean"), cap=("cap", "first"), mob=("mobility", "mean"), precip=("precip_mm", "sum"),
                                       wind=("wind_speed_mps", "mean"), contract=("contract_num", "mean"), N=("N", "sum"),
                                       **{c: (c, "sum") for c in E}, **{f"{c}_{w}": (f"{c}_{w}", "sum") for c in ["D", "B", "S"] for w in ["dark", "sun"]}).reset_index()
cd = cd[cd.n == 48].copy()
hr = v.pivot_table(index=["grid_id", "day"], columns="hour", values=["D", "B", "S"], aggfunc="sum"); hr.columns = [f"{a}_h{b:02d}" for a, b in hr.columns]
cd = cd.merge(hr.reset_index(), on=["grid_id", "day"], how="left")
cd["time"] = pd.to_datetime(cd.day); cd["month"] = cd.time.dt.month; cd["dow"] = cd.time.dt.dayofweek; cd["trend"] = cd.time.dt.dayofyear - 213.0
cd["holiday"] = cd.time.isin(pd.to_datetime(["2024-05-03", "2024-05-06", "2024-07-15", "2024-08-12", "2024-09-16", "2024-09-23"])).astype(float); cd["obon"] = cd.time.between("2024-08-13", "2024-08-16").astype(float)
for k in range(1, 7): cd[f"dow{k}"] = (cd.dow == k).astype(float)
cd["sun"] = cd.G / (cd.cap * 48)
cd["Ubar"] = cd.groupby("day").uhi_mean.transform("mean"); cd["U"] = cd.uhi_mean - cd.Ubar            # urban component: within-day deviation
cd["Mmax"] = cd.groupby("day").tmax.transform("mean"); cd["Umax"] = cd.tmax - cd.Mmax                  # alternative: daily-maximum decomposition
cd["m_i"] = cd.groupby("grid_id").uhi_mean.transform("mean")
cd["Z"] = (cd.m_i - cd.m_i.mean()) * (cd.Ubar - cd.Ubar.mean())                                        # urban structure x metro-wide heat-island strength
for c in E + ["D_dark", "D_sun", "B_dark", "B_sun", "S_dark", "S_sun"]: cd[c + "_pc"] = cd[c] / cd.contract
cd.to_parquet(CACHE / f"cell_day_two_heats_{TAG}.parquet")
print("cell-days", len(cd), "cells", cd.grid_id.nunique(), "stations", cd.station_id.nunique(), "days", cd.day.nunique())
dd = cd.drop_duplicates("day")
print("day-level sd: W %.2f  Ubar %.2f | within-day sd of U %.2f | corr(W, Ubar) %.2f | corr(U, sun) within cell-day sample %.2f"
      % (dd.W.std(), dd.Ubar.std(), cd.U.std(), np.corrcoef(dd.W, dd.Ubar)[0, 1], np.corrcoef(cd.U, cd.sun - cd.groupby("day").sun.transform("mean"))[0, 1]))

SEAS = []
for m in MONTHS:
    cd[f"tr{m}"] = np.where(cd.month == m, cd.time.dt.day - 15.0, 0.0); SEAS.append(f"tr{m}")
    if m != MONTHS[0]: cd[f"mo{m}"] = (cd.month == m).astype(float); SEAS.append(f"mo{m}")
CAL = [f"dow{k}" for k in range(1, 7)] + ["holiday", "obon"] + SEAS
BASE = ["contract", "mob"] + CAL

# ------------------------------------------------------------------ estimation helpers
def fits(df, outs, wcol="W", ucol="U", extra=(), ubar=True):
    regs = [wcol, ucol] + (["Ubar"] if ubar else []) + BASE + list(extra)
    st = {}
    for o in outs:
        for comp, col in (("W", wcol), ("U", ucol)):
            st[(o, comp)] = fit_fe(df, o, [col], regs, fe2=False, twoway=True)
    return st
ATTR = ("infl", "infl_d", "infl_sd")
def var2(I):
    vs, vd, vsd = _v(I["infl"]), _v(I["infl_d"]), _v(I["infl_sd"])
    return max(vs + vd - vsd, vs, vd)                      # two-way, never below either one-way variance
def I_of(f, c=1.0): return {a: c * getattr(f, a) for a in ATTR}
def I_add(A, B, cb=1.0): return {a: A[a].add(cb * B[a], fill_value=0.0) for a in ATTR}
def I_ratio(num, den):
    r = num.est / den.est
    return r, {a: getattr(num, a).sub(r * getattr(den, a), fill_value=0.0) / den.est for a in ATTR}
def ci(est, I): se = float(np.sqrt(var2(I))); return est, est - 1.96 * se, est + 1.96 * se

def coef_fast(df, outs, wcol="W", ucol="U", extra=(), ubar=True):
    """point estimates of (W, U) coefficients for every outcome; cell effects by demeaning. Used inside the bootstrap."""
    regs = [wcol, ucol] + (["Ubar"] if ubar else []) + BASE + list(extra)
    d = df.dropna(subset=regs + list(outs))
    g = pd.factorize(d.grid_id)[0]; n = g.max() + 1; cnt = np.bincount(g, minlength=n).astype(float)
    M = d[regs + list(outs)].to_numpy(float)
    for j in range(M.shape[1]): M[:, j] -= (np.bincount(g, weights=M[:, j], minlength=n) / cnt)[g]
    X, Y = M[:, :len(regs)], M[:, len(regs):]
    b = np.linalg.lstsq(X, Y, rcond=None)[0]
    return {(o, "W"): b[0, k] for k, o in enumerate(outs)} | {(o, "U"): b[1, k] for k, o in enumerate(outs)}
def quantities(b, D="D", B="B", S="S", Dd="D_dark"):
    q = {}
    for c in ("W", "U"):
        q[f"dD_{c}"] = b[(D, c)]; q[f"dB_{c}"] = b[(B, c)]; q[f"dS_{c}"] = b[(S, c)]
        q[f"grid_share_{c}"] = b[(B, c)] / b[(D, c)]; q[f"pv_share_{c}"] = b[(S, c)] / b[(D, c)]
        if (Dd, c) in b: q[f"dark_share_{c}"] = b[(Dd, c)] / b[(D, c)]
    q["grid_share_U_minus_W"] = q["grid_share_U"] - q["grid_share_W"]
    q["dS_U_minus_W"] = q["dS_U"] - q["dS_W"]
    if "dark_share_U" in q: q["dark_share_U_minus_W"] = q["dark_share_U"] - q["dark_share_W"]
    return q
def block_boot(df, fn, B=NB, bl=5):
    days = np.array(sorted(df.day.unique())); byday = {k: x for k, x in df.groupby("day")}; n = len(days); out = []
    for _ in range(B):
        starts = rng.integers(0, n - bl + 1, size=int(np.ceil(n / bl))); idx = np.concatenate([np.arange(s, s + bl) for s in starts])[:n]
        try: out.append(fn(pd.concat([byday[days[i]] for i in idx], ignore_index=True)))
        except Exception: pass
    return pd.DataFrame(out)

MAIN = ["D", "B", "S", "G", "X", "D_dark", "D_sun", "B_dark", "B_sun", "S_sun"]
def analyse(df, tag, wcol="W", ucol="U", extra=(), ubar=True, suffix="", boot=True):
    outs = [o + suffix for o in MAIN]
    st = fits(df, outs, wcol, ucol, extra, ubar)
    if any(x is None for x in st.values()): return []
    g = lambda o, c: st[(o + suffix, c)]
    rows = []
    def add(name, est, I, bs=None):
        e, lo, hi = ci(est, I); r = dict(sample=tag, quantity=name, est=e, lo_2way=lo, hi_2way=hi)
        if bs is not None and len(bs): r["lo_boot"], r["hi_boot"] = np.percentile(bs.dropna(), [2.5, 97.5])
        rows.append(r)
    bq = None
    if boot:
        need = list(dict.fromkeys(["grid_id", "day", wcol, ucol, "Ubar"] + BASE + list(extra) + outs))
        bq = block_boot(df[need], lambda x: quantities(coef_fast(x, outs, wcol, ucol, extra, ubar), "D" + suffix, "B" + suffix, "S" + suffix, "D_dark" + suffix))
    col = lambda k: (bq[k] if bq is not None else None)
    R = {}
    for c in ("W", "U"):
        for o in ("D", "B", "S", "G", "X"):
            add(f"d{o}_{c}", g(o, c).est, I_of(g(o, c)), col(f"d{o}_{c}") if o in ("D", "B", "S") else None)
        r, I = I_ratio(g("B", c), g("D", c)); R[("grid", c)] = (r, I); add(f"grid_share_{c}", r, I, col(f"grid_share_{c}"))
        r, I = I_ratio(g("S", c), g("D", c)); add(f"pv_share_{c}", r, I, col(f"pv_share_{c}"))
        r, I = I_ratio(g("D_dark", c), g("D", c)); R[("dark", c)] = (r, I); add(f"dark_share_{c}", r, I, col(f"dark_share_{c}"))
        r, I = I_ratio(g("B_dark", c), g("D_dark", c)); add(f"grid_share_dark_hours_{c}", r, I)
        r, I = I_ratio(g("B_sun", c), g("D_sun", c)); add(f"grid_share_sunlit_hours_{c}", r, I)
    add("grid_share_U_minus_W", R[("grid", "U")][0] - R[("grid", "W")][0], I_add(R[("grid", "U")][1], R[("grid", "W")][1], -1.0), col("grid_share_U_minus_W"))
    add("dark_share_U_minus_W", R[("dark", "U")][0] - R[("dark", "W")][0], I_add(R[("dark", "U")][1], R[("dark", "W")][1], -1.0), col("dark_share_U_minus_W"))
    add("dS_U_minus_W", g("S", "U").est - g("S", "W").est, I_add(I_of(g("S", "U")), I_of(g("S", "W")), -1.0), col("dS_U_minus_W"))
    f = g("D", "U")
    for r in rows: r.update(n=f.n, cells=f.n_ent, stations=f.n_cl, days=f.n_days)
    print(tag, "done", round(time.time() - t0), flush=True)
    return rows

# ------------------------------------------------------------------ main, regimes, months, robustness
ALL = []
ALL += analyse(cd, "cooling season, pooled")
for name, s in [("cell Tmax < 30", cd[cd.tmax < 30]), ("cell Tmax 30-35", cd[(cd.tmax >= 30) & (cd.tmax < 35)]), ("cell Tmax >= 35", cd[cd.tmax >= 35]), ("cell Tmax >= 33", cd[cd.tmax >= 33]),
                ("cell Tmax >= 25", cd[cd.tmax >= 25])] + [(f"month {m}", cd[cd.month == m]) for m in MONTHS]:
    ALL += analyse(s, name)
ALL += analyse(cd, "robust: at fixed local sunshine", extra=("sun",))
ALL += analyse(cd, "robust: plus precipitation and wind", extra=("precip", "wind"))
ALL += analyse(cd, "robust: daily-maximum decomposition", wcol="Mmax", ucol="Umax", ubar=False)
ALL += analyse(cd, "robust: per contract", suffix="_pc")
ALL += analyse(cd, "robust: urban structure x metro heat-island strength", ucol="Z")
ALL += analyse(cd, "robust: urban structure, at fixed local sunshine", ucol="Z", extra=("sun",))
ALL += analyse(cd[(cd.dow < 5) & (cd.holiday == 0) & (cd.obon == 0)], "robust: working days only")
res = pd.DataFrame(ALL); res.to_csv(OUT / f"E9b_two_kinds_of_heat_{TAG}.csv", index=False)
KEY = ["dD_W", "dB_W", "dS_W", "grid_share_W", "dD_U", "dB_U", "dS_U", "grid_share_U", "grid_share_U_minus_W", "dS_U_minus_W", "dark_share_W", "dark_share_U", "dark_share_U_minus_W",
       "grid_share_dark_hours_W", "grid_share_sunlit_hours_W", "grid_share_dark_hours_U", "grid_share_sunlit_hours_U"]
for tag in res["sample"].unique():
    t = res[(res["sample"] == tag) & res.quantity.isin(KEY)].set_index("quantity").reindex(KEY)
    print("\n==", tag, "| n", int(t.n.iloc[0]), "cells", int(t.cells.iloc[0]), "stations", int(t.stations.iloc[0]), "days", int(t.days.iloc[0]))
    print(t[["est", "lo_2way", "hi_2way", "lo_boot", "hi_boot"]].round(3).to_string())

# ------------------------------------------------------------------ leave one station out (main contrast)
loo = []
for sid in sorted(cd.station_id.unique()):
    q = quantities(coef_fast(cd[cd.station_id != sid], MAIN)); loo.append(dict(dropped=sid, **{k: q[k] for k in ["grid_share_W", "grid_share_U", "grid_share_U_minus_W", "dark_share_W", "dark_share_U", "dark_share_U_minus_W"]}))
loo = pd.DataFrame(loo); loo.to_csv(OUT / f"E9b_leave_one_station_out_{TAG}.csv", index=False)
print("\nleave-one-station-out:"); print(loo.drop(columns="dropped").describe().loc[["min", "mean", "max"]].round(3).to_string())

# ------------------------------------------------------------------ hour-of-day profile
prof = []
HC = [f"{c}_h{h:02d}" for c in ["D", "B", "S"] for h in range(24)]
sth = fits(cd, HC)
for h in range(24):
    for c in ("W", "U"):
        r = dict(hour=h, component=c)
        for o in ["D", "B", "S"]:
            f = sth[(f"{o}_h{h:02d}", c)]; e, lo, hi = ci(f.est, I_of(f)); r[o] = e; r[o + "_lo"] = lo; r[o + "_hi"] = hi
        prof.append(r)
prof = pd.DataFrame(prof); prof.to_csv(OUT / f"E9b_hourly_profile_{TAG}.csv", index=False)
for c in ("W", "U"):
    t = prof[prof.component == c].set_index("hour")
    print(f"\nhourly response to 1 degC of {'weather (reference temperature)' if c == 'W' else 'heat-island intensity'}: kWh per cell-hour; sum over hours D={t.D.sum():.1f} B={t.B.sum():.1f} S={t.S.sum():.1f}")
    print(t[["D", "D_lo", "D_hi", "B", "S"]].round(2).T.to_string())
print("done", round(time.time() - t0))
