"""E5b: robustness of the cross-sectional heat-island responses of the energy balance:
sliding 3 degC windows, pre-determined temperature state, month split, hourly aggregation, leave-one-day-out at >=35 degC."""
import numpy as np, pandas as pd, time
from rpaths import *
from rest import *
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
t0 = time.time()
p = pd.read_parquet(CACHE / "cells_lagged.parquet")
CTRL = ["mobilityw", "precip_mm", "wind_speed_mps", "contract_num"]
REGS = L("uhi") + L("Bw") + L("Sw") + CTRL
OUTS = {"D": "Dw", "B": "Bw", "S": "Sw", "G": "Gw", "N": "Nw"}
def run(s, tag, **kw):
    out = []
    for o, col in OUTS.items():
        f = fit_fe(s, col, L("uhi"), REGS)
        if f is None: continue
        l, h = f.ci(); out.append(dict(spec=tag, outcome=o, coef=f.est, lo=l, hi=h, n=f.n, stations=f.n_cl, days=f.n_days, **kw))
    return out
rows = []
# (b) sliding 3 degC windows, all hours and sunlit
for wname, sel in [("all hours", p.valid), ("sunlit 07-17h", p.valid & p.hour.between(7, 16))]:
    for c in np.arange(22.5, 38.01, 1.0):
        s = p[sel & (p.t_urban >= c - 1.5) & (p.t_urban < c + 1.5)]
        rows += run(s, f"slide3 {wname}", center=c)
    print("slide", wname, round(time.time() - t0), flush=True)
# (c) pre-determined temperature state (cell temperature 3 h earlier)
for lo, hi in [(20, 25), (25, 30), (30, 35), (35, 40)]:
    rows += run(p[p.valid & (p.T_pre >= lo) & (p.T_pre < hi)], "state: temperature 3 h earlier", bin=f"{lo}-{hi}")
# (e) month split
for mname, mm in [("July", 7), ("August", 8)]:
    for lo, hi in [(20, 25), (25, 30), (30, 35), (35, 40)]:
        rows += run(p[p.valid & (p.time.dt.month == mm) & (p.t_urban >= lo) & (p.t_urban < hi)], f"month: {mname}", bin=f"{lo}-{hi}")
print("month", round(time.time() - t0), flush=True)
# (f) leave-one-day-out, 35-40
s35 = p[p.valid & (p.t_urban >= 35) & (p.t_urban < 40)]
for dday in sorted(s35.day.unique()):
    rows += run(s35[s35.day != dday], "leave-one-day-out 35-40", dropped=str(dday)[:10])
print("lodo", round(time.time() - t0), flush=True)
res = pd.DataFrame(rows); res.to_csv(OUT / "E5_cross_robustness.csv", index=False)
res["cell"] = res.coef.map(lambda x: f"{x:+.3f}") + np.where((res.lo > 0) | (res.hi < 0), "*", "")
for sp in ["slide3 all hours", "slide3 sunlit 07-17h"]:
    t = res[res.spec == sp]; print(sp); print(t.pivot_table(index="center", columns="outcome", values="cell", aggfunc="first")[list(OUTS)].to_string())
    print(t[t.outcome == "D"].set_index("center")[["n", "days", "stations"]].T.to_string())
for sp in ["state: temperature 3 h earlier", "month: July", "month: August"]:
    t = res[res.spec == sp]; print(sp); print(t.pivot_table(index="bin", columns="outcome", values="cell", aggfunc="first")[list(OUTS)].to_string())
t = res[res.spec == "leave-one-day-out 35-40"]
print(t.groupby("outcome").agg(min=("coef", "min"), max=("coef", "max"), share_sig=("cell", lambda x: x.str.endswith("*").mean()), share_pos=("coef", lambda x: (x > 0).mean())).round(3).to_string())
print("done", round(time.time() - t0))
