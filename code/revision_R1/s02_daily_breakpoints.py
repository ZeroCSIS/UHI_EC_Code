"""E2/E3: daily prosumer energy balance against daily maximum temperature; one-breakpoint piecewise-linear fits with day-block bootstrap."""
import numpy as np, pandas as pd, time
from rpaths import *
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
rng = np.random.default_rng(20261119)
d = pd.read_parquet(CACHE / "cell_day.parquet")
p = pd.read_parquet(CACHE / "cells.parquet", columns=["grid_id", "cap", "station_id"]).drop_duplicates("grid_id")
d = d.merge(p, on="grid_id", how="left")
d["day"] = pd.to_datetime(d.day); d["dow"] = d.day.dt.dayofweek; d["doy"] = d.day.dt.dayofyear
d["holiday"] = d.day.isin(pd.to_datetime(["2024-07-15", "2024-08-12"])).astype(int)
d["obon"] = d.day.between("2024-08-13", "2024-08-16").astype(int)
d["sun"] = d.G / (d.cap * 48)                      # cell-day capacity factor = local sunshine proxy
metro = d.groupby("day").apply(lambda x: x.G.sum() / (x.cap.sum() * 48), include_groups=False).rename("sun_metro")
d = d.merge(metro, on="day")
VARS = ["D", "G", "S", "B", "X", "N"]
print("cell-days:", len(d), "cells:", d.grid_id.nunique(), "stations:", d.station_id.nunique(), "days:", d.day.nunique())
print("Tmax quantiles:", d.tmax.quantile([0, .05, .25, .5, .75, .95, 1]).round(1).to_dict())

def design(df, tau, extra):
    T = df.tmax.to_numpy()
    cols = [np.minimum(T, tau) - tau, np.maximum(T, tau) - tau]          # slopes below / above the breakpoint
    X = np.column_stack(cols + [pd.get_dummies(df.dow, drop_first=True, dtype=float).to_numpy(), df[["holiday", "obon"]].to_numpy(float),
                                (df.doy - 213).to_numpy(float)[:, None]] + [df[e].to_numpy(float)[:, None] for e in extra])
    return X
def demean_cell(M, g):
    n = g.max() + 1; c = np.bincount(g, minlength=n).astype(float)
    out = M.copy()
    for j in range(M.shape[1]): out[:, j] -= (np.bincount(g, weights=M[:, j], minlength=n) / c)[g]
    return out
def fit_tau(df, y, tau, extra=()):
    g = pd.factorize(df.grid_id)[0]
    M = demean_cell(np.column_stack([df[y].to_numpy(float), design(df, tau, extra)]), g)
    b, res, rk, sv = np.linalg.lstsq(M[:, 1:], M[:, 0], rcond=None)
    e = M[:, 0] - M[:, 1:] @ b
    return b, float(e @ e)
TAUS = np.arange(27.0, 36.01, 0.25)
def best(df, y, extra=()):
    r = [(fit_tau(df, y, t, extra)) for t in TAUS]
    k = int(np.argmin([x[1] for x in r])); return TAUS[k], r[k][0][0], r[k][0][1]
def linear_slope(df, y, extra=()):
    g = pd.factorize(df.grid_id)[0]
    X = np.column_stack([df.tmax.to_numpy(float)[:, None], pd.get_dummies(df.dow, drop_first=True, dtype=float).to_numpy(), df[["holiday", "obon"]].to_numpy(float),
                         (df.doy - 213).to_numpy(float)[:, None]] + [df[e].to_numpy(float)[:, None] for e in extra])
    M = demean_cell(np.column_stack([df[y].to_numpy(float), X]), g)
    return np.linalg.lstsq(M[:, 1:], M[:, 0], rcond=None)[0][0]
days = np.array(sorted(d.day.unique())); byday = {k: v for k, v in d.groupby("day")}
def boot(fn, B=400):
    out = []
    for _ in range(B):
        samp = rng.choice(days, size=len(days), replace=True)
        df = pd.concat([byday[x] for x in samp], ignore_index=True)
        out.append(fn(df))
    return np.array(out)
rows = []; t0 = time.time()
for spec, extra in [("total response (sunshine co-varies)", ()), ("at fixed local sunshine", ("sun",))]:
    for y in VARS:
        tau, s1, s2 = best(d, y, extra)
        bs = boot(lambda df: best(df, y, extra), B=300)
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        rows.append(dict(spec=spec, var=y, tau=tau, tau_lo=lo[0], tau_hi=hi[0], slope_below=s1, sb_lo=lo[1], sb_hi=hi[1], slope_above=s2, sa_lo=lo[2], sa_hi=hi[2],
                         share_boot_sign_change=float(np.mean(np.sign(bs[:, 1]) != np.sign(bs[:, 2])))))
        print(spec, y, rows[-1], round(time.time() - t0), flush=True)
res = pd.DataFrame(rows); res.to_csv(OUT / "E2_daily_piecewise.csv", index=False)
print(res.round(2).to_string())
# fixed-breakpoint comparisons: slopes below/above 30, 33, 35 for B and N with bootstrap
rows = []
for tau in [30.0, 33.0, 35.0]:
    for y in ["D", "G", "S", "B", "X", "N"]:
        b, _ = fit_tau(d, y, tau); bs = boot(lambda df: fit_tau(df, y, tau)[0][:2], B=300)
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        rows.append(dict(tau=tau, var=y, below=b[0], below_lo=lo[0], below_hi=hi[0], above=b[1], above_lo=lo[1], above_hi=hi[1]))
fx = pd.DataFrame(rows); fx.to_csv(OUT / "E2_daily_fixed_breakpoints.csv", index=False); print(fx.round(2).to_string())
d.to_parquet(CACHE / "cell_day_plus.parquet")
