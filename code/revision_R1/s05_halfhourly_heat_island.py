"""E4: cross-sectional heat-island effect on the prosumer energy balance, by temperature bin and clock window.
Cell and timestamp effects (exact), calendar-time lags 1-6, common sample, station-clustered inference."""
import numpy as np, pandas as pd, time
from rpaths import *
from rest import *
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
t0 = time.time()
p = pd.read_parquet(CACHE / "cells_lagged.parquet")
CTRL = ["mobilityw", "precip_mm", "wind_speed_mps", "contract_num"]
REGS = L("uhi") + L("Bw") + L("Sw") + CTRL          # same regressors for every outcome -> accounting identities hold for coefficients
OUTS = {"D": "Dw", "B": "Bw", "S": "Sw", "X": "Xw", "G": "Gw", "N": "Nw"}
BINS = [(20, 25), (25, 30), (30, 35), (35, 40)]
WIN = {"all hours": lambda s: s, "sunlit 07-17h": lambda s: s[s.hour.between(7, 16)], "dark 17-07h": lambda s: s[(s.hour >= 17) | (s.hour < 7)]}
rows = []; store = {}
for wname, wf in WIN.items():
    for lo, hi in BINS:
        s = wf(p[p.valid & (p.t_urban >= lo) & (p.t_urban < hi)])
        for o, col in OUTS.items():
            f = fit_fe(s, col, L("uhi"), REGS)
            if f is None: continue
            store[(wname, f"{lo}-{hi}", o)] = f
            l, h = f.ci()
            rows.append(dict(window=wname, bin=f"{lo}-{hi}", outcome=o, coef=f.est, se_station=f.se, lo=l, hi=h, n=f.n, cells=f.n_ent, stations=f.n_cl, days=f.n_days, tsteps=f.n_t))
        print(wname, lo, round(time.time() - t0), flush=True)
res = pd.DataFrame(rows); res.to_csv(OUT / "E4_uhi_energy_balance.csv", index=False)
res["cell"] = res.coef.map(lambda x: f"{x:+.3f}") + np.where((res.lo > 0) | (res.hi < 0), "*", "")
print(res.pivot_table(index=["window", "bin"], columns="outcome", values="cell", aggfunc="first")[list(OUTS)].to_string())
print(res[res.outcome == "D"][["window", "bin", "n", "cells", "stations", "days", "tsteps"]].to_string())
# derived quantities with station-clustered delta-method intervals
drv = []
for wname in WIN:
    for lo, hi in BINS:
        k = (wname, f"{lo}-{hi}")
        if (k[0], k[1], "D") not in store: continue
        fD, fB, fS = store[k + ("D",)], store[k + ("B",)], store[k + ("S",)]
        r, se, l, h = ratio(fB, fD); drv.append(dict(window=wname, bin=k[1], quantity="grid share of heat-island-driven demand dB/dD", est=r, lo=l, hi=h))
    for a, b in [("30-35", "35-40"), ("25-30", "30-35")]:
        for o in ["D", "B", "S"]:
            if (wname, a, o) in store and (wname, b, o) in store:
                e, se, l, h = combine([store[(wname, b, o)], store[(wname, a, o)]], [1, -1])
                drv.append(dict(window=wname, bin=f"{b} minus {a}", quantity=f"difference in {o} response", est=e, lo=l, hi=h))
drv = pd.DataFrame(drv); drv.to_csv(OUT / "E4_derived.csv", index=False); print(drv.round(3).to_string())
print("done", round(time.time() - t0))
