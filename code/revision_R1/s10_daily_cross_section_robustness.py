"""E7b: robustness of the daily cross-sectional heat-island design."""
import numpy as np, pandas as pd
from rpaths import *
from rest import *
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
p = pd.read_parquet(CACHE / "cells.parquet"); v = p[p.valid]
cd = v.groupby(["grid_id", "day"]).agg(n=("D", "size"), station_id=("station_id", "first"), tmax=("t_urban", "max"), uhi_mean=("uhi", "mean"),
                                       uhi_day=("uhi", lambda s: s[v.loc[s.index, "hour"].between(7, 16)].mean()), uhi_night=("uhi", lambda s: s[~v.loc[s.index, "hour"].between(7, 16)].mean()),
                                       cap=("cap", "first"), mob=("mobility", "mean"), precip=("precip_mm", "sum"), wind=("wind_speed_mps", "mean"), contract=("contract_num", "mean"),
                                       **{c: (c, "sum") for c in ["D", "G", "S", "B", "X", "N"]}).reset_index()
cd = cd[cd.n == 48].copy(); cd["time"] = pd.to_datetime(cd.day); cd["sun"] = cd.G / (cd.cap * 48)
cd["month"] = cd.time.dt.month; cd["dow"] = cd.time.dt.dayofweek
cd.to_parquet(CACHE / "cell_day_cross.parquet")
CT = ["mob", "precip", "wind", "contract"]; REG = {"<30": (-50, 30), "30-35": (30, 35), ">=35": (35, 60)}
OUTS = ["D", "B", "S", "G", "N"]
def run(df, x="uhi_mean", extra=()):
    st = {}
    for r, (lo, hi) in REG.items():
        s = df[(df.tmax >= lo) & (df.tmax < hi)]
        for o in OUTS:
            st[(r, o)] = fit_fe(s, o, [x], [x] + CT + list(extra), twoway=True)
    return st
def summ(st, tag):
    rows = []
    for o in OUTS:
        d = dict(variant=tag, outcome=o)
        for r in REG:
            f = st[(r, o)]
            if f is None: d[r] = np.nan; continue
            se = se_twoway(f); d[r] = f.est; d[r + "_sig"] = abs(f.est) > 1.96 * se
        if st[(">=35", o)] is not None and st[("30-35", o)] is not None:
            e, se, l, h = combine_twoway([st[(">=35", o)], st[("30-35", o)]], [1, -1]); d["chg35"] = e; d["chg35_lo"] = l; d["chg35_hi"] = h
        if st[(">=35", o)] is not None and st[("<30", o)] is not None:
            e, se, l, h = combine_twoway([st[(">=35", o)], st[("<30", o)]], [1, -1]); d["chg_cold_hot"] = e; d["cch_lo"] = l; d["cch_hi"] = h
        rows.append(d)
    return rows
rows = []
rows += summ(run(cd), "baseline")
rows += summ(run(cd[cd.month == 7]), "July"); rows += summ(run(cd[cd.month == 8]), "August")
rows += summ(run(cd, extra=("sun",)), "at fixed local sunshine (cell-day capacity factor)")
rows += summ(run(cd, x="uhi_day"), "heat-island intensity 07-17 h"); rows += summ(run(cd, x="uhi_night"), "heat-island intensity 17-07 h")
rows += summ(run(cd[(cd.dow < 5) & ~cd.time.isin(pd.to_datetime(["2024-07-15", "2024-08-12"])) & ~cd.time.between("2024-08-13", "2024-08-16")]), "working days only")
res = pd.DataFrame(rows); res.to_csv(OUT / "E7b_robustness.csv", index=False)
def fmt(r, c): return f"{r[c]:+.1f}" + ("*" if r.get(c + "_sig") else "")
for vname in res.variant.unique():
    t = res[res.variant == vname]; print(vname)
    print(pd.DataFrame({"<30": t.apply(lambda r: fmt(r, "<30"), axis=1), "30-35": t.apply(lambda r: fmt(r, "30-35"), axis=1), ">=35": t.apply(lambda r: fmt(r, ">=35"), axis=1),
                        "change at 35 [95% CI]": t.apply(lambda r: f"{r.chg35:+.1f} [{r.chg35_lo:+.1f}, {r.chg35_hi:+.1f}]", axis=1),
                        "(>=35) - (<30) [95% CI]": t.apply(lambda r: f"{r.chg_cold_hot:+.1f} [{r.cch_lo:+.1f}, {r.cch_hi:+.1f}]", axis=1)}).set_index(t.outcome).to_string())
# leave-one-day-out and leave-one-station-out for the change at 35 in N and B
lo = []
for kind, key in [("day", "day"), ("station", "station_id")]:
    hot_keys = sorted(cd[cd.tmax >= 35][key].unique())
    for k in hot_keys:
        st = run(cd[cd[key] != k])
        d = dict(kind=kind, dropped=str(k)[:10])
        for o in ["N", "B", "D"]:
            d[o + "_ge35"] = st[(">=35", o)].est; d[o + "_chg35"] = st[(">=35", o)].est - st[("30-35", o)].est
        lo.append(d)
lo = pd.DataFrame(lo); lo.to_csv(OUT / "E7b_leave_one_out.csv", index=False)
print(lo.groupby("kind")[["N_ge35", "N_chg35", "B_ge35", "B_chg35", "D_ge35", "D_chg35"]].agg(["min", "max"]).round(1).to_string())
print("share of leave-outs with N change at 35 > 0:", lo.groupby("kind").N_chg35.apply(lambda s: (s > 0).mean()).to_dict())
