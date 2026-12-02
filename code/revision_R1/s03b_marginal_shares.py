"""E5c: share of each additional kWh of heat-driven demand that is purchased from the grid / covered by PV self-consumption,
by regime of daily maximum temperature (knots at 30 and 35 degC); day-block bootstrap (5-day blocks)."""
import numpy as np, pandas as pd
from rpaths import *
pd.set_option("display.width", 250)
rng = np.random.default_rng(23)
d = pd.read_parquet(CACHE / "cell_day_plus.parquet"); K1, K2 = 30.0, 35.0
def X3(df, extra=()):
    T = df.tmax.to_numpy(float)
    cols = [np.minimum(T, K1), np.clip(T, K1, K2) - K1, np.maximum(T, K2) - K2, pd.get_dummies(df.dow, drop_first=True, dtype=float).to_numpy(),
            df[["holiday", "obon"]].to_numpy(float), (df.doy - 213).to_numpy(float)[:, None]] + [df[e].to_numpy(float)[:, None] for e in extra]
    return np.column_stack(cols)
def dm(M, g):
    n = g.max() + 1; c = np.bincount(g, minlength=n).astype(float); out = M.copy()
    for j in range(M.shape[1]): out[:, j] -= (np.bincount(g, weights=M[:, j], minlength=n) / c)[g]
    return out
def slopes2(df, extra=()):
    g = pd.factorize(df.grid_id)[0]; X = dm(X3(df, extra), g)
    out = {}
    for y in ["D", "B", "S"]:
        yy = df[y].to_numpy(float); yy = yy - (np.bincount(g, weights=yy) / np.bincount(g))[g]
        out[y] = np.linalg.lstsq(X, yy, rcond=None)[0][:3]
    return np.array([out["B"][1] / out["D"][1], out["B"][2] / out["D"][2], out["S"][1] / out["D"][1], out["S"][2] / out["D"][2],
                     out["B"][2] / out["D"][2] - out["B"][1] / out["D"][1]])
days = np.array(sorted(d.day.unique())); byday = {k: v for k, v in d.groupby("day")}
def boot(extra, B=600, bl=5):
    out = []; n = len(days)
    for _ in range(B):
        starts = rng.integers(0, n - bl + 1, size=int(np.ceil(n / bl))); idx = np.concatenate([np.arange(s, s + bl) for s in starts])[:n]
        out.append(slopes2(pd.concat([byday[days[i]] for i in idx], ignore_index=True), extra))
    return np.array(out)
rows = []
for spec, extra in [("total response (sunshine co-varies)", ()), ("at fixed local sunshine", ("sun",))]:
    est = slopes2(d, extra); bs = boot(extra); lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    for j, name in enumerate(["grid-purchased share, 30-35", "grid-purchased share, >=35", "PV self-consumed share, 30-35", "PV self-consumed share, >=35", "change in grid-purchased share at 35"]):
        rows.append(dict(spec=spec, quantity=name, est=est[j], lo=lo[j], hi=hi[j]))
res = pd.DataFrame(rows); res.to_csv(OUT / "E5c_marginal_shares.csv", index=False); print(res.round(3).to_string())
