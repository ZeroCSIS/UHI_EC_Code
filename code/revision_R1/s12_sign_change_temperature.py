"""E8b: temperature at which the heat-island effect on electricity changes sign (continuous interaction; delta-method, two-way clustered),
and the same profile holding local sunshine fixed."""
import numpy as np, pandas as pd
from rpaths import *
from rest import *
from rest import _v
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
cd = pd.read_parquet(CACHE / "cell_day_jan_sep.parquet").dropna(subset=["station_id"])
cap = cd.groupby("grid_id").G.quantile(0.995).rename("capd")          # near-maximum daily generation of the cell
cd = cd.merge(cap, on="grid_id"); cd["sun"] = cd.G / cd.capd
CT = ["mob", "precip", "wind", "contract"]
def crossing(df, y, state, c0, extra=(), quad=False):
    d = df.copy(); z = d[state] - c0
    d["u1"] = d.uhi_mean * z; regs = ["uhi_mean", "u1"]
    if quad: d["u2"] = d.uhi_mean * z ** 2; regs.append("u2")
    regs = regs + CT + list(extra) + [state]
    fa = fit_fe(d, y, ["uhi_mean"], regs, twoway=True); fb = fit_fe(d, y, ["u1"], regs, twoway=True)
    a, b = fa.est, fb.est
    T0 = c0 - a / b
    def acc(attr): return (-(getattr(fa, attr)) / b).add((a / b ** 2) * getattr(fb, attr), fill_value=0.0)
    v = _v(acc("infl")) + _v(acc("infl_d")) - _v(acc("infl_sd")); se = float(np.sqrt(max(v, _v(acc("infl")))))
    return dict(outcome=y, state=state, effect_at_c0=a, slope_per_degC=b, slope_lo=b - 1.96 * se_twoway(fb), slope_hi=b + 1.96 * se_twoway(fb), crossing=T0, cross_lo=T0 - 1.96 * se, cross_hi=T0 + 1.96 * se, n=fa.n)
rows = []
for state, c0 in [("tmean", 20.0), ("tmax", 25.0)]:
    for y in ["D", "B", "N"]:
        r = crossing(cd, y, state, c0); r["spec"] = "linear interaction"; rows.append(r)
        r = crossing(cd, y, state, c0, extra=("sun",)); r["spec"] = "linear interaction, local sunshine fixed"; rows.append(r)
res = pd.DataFrame(rows)[["spec", "state", "outcome", "effect_at_c0", "slope_per_degC", "slope_lo", "slope_hi", "crossing", "cross_lo", "cross_hi", "n"]]
res.to_csv(OUT / "E8b_sign_change_temperature.csv", index=False); print(res.round(2).to_string())
# binned profile at fixed local sunshine
rows = []
for lo, hi in [(-10, 5), (5, 10), (10, 15), (15, 20), (20, 25), (25, 30), (30, 35), (35, 45)]:
    s = cd[(cd.tmax >= lo) & (cd.tmax < hi)]
    for y in ["D", "B", "S", "N"]:
        f = fit_fe(s, y, ["uhi_mean"], ["uhi_mean", "sun"] + CT, twoway=True); se2 = se_twoway(f)
        rows.append(dict(bin=f"{lo}-{hi}", lo_edge=lo, outcome=y, coef=f.est, lo2=f.est - 1.96 * se2, hi2=f.est + 1.96 * se2, n=f.n))
fx = pd.DataFrame(rows); fx.to_csv(OUT / "E8b_fixed_sunshine_profile.csv", index=False)
fx["cell"] = fx.coef.map(lambda x: f"{x:+.1f}") + np.where((fx.lo2 > 0) | (fx.hi2 < 0), "*", "")
print("by daily maximum temperature, local sunshine fixed:"); print(fx.pivot_table(index="lo_edge", columns="outcome", values="cell", aggfunc="first")[["D", "B", "S", "N"]].to_string())
# share of demand: percent effect
m = cd.assign(b=pd.cut(cd.tmax, [-10, 5, 10, 15, 20, 25, 30, 35, 45], right=False)).groupby("b", observed=True).D.mean().round(0); print(m.to_string())
