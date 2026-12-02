"""E5a: daily energy balance, three-regime piecewise-linear response with knots fixed at the Japan Meteorological Agency day categories
(30 degC 'manatsubi', 35 degC 'moshobi'); robustness to bootstrap scheme, month, leave-one-day-out, seasonal control, metropolitan aggregation."""
import numpy as np, pandas as pd, time
from rpaths import *
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
rng = np.random.default_rng(7)
d = pd.read_parquet(CACHE / "cell_day_plus.parquet")
VARS = ["D", "G", "S", "B", "X", "N"]; K1, K2 = 30.0, 35.0
print("cell-days by regime:", (d.tmax < K1).sum(), ((d.tmax >= K1) & (d.tmax < K2)).sum(), (d.tmax >= K2).sum(),
      "| calendar days with any cell >=35:", d[d.tmax >= K2].day.nunique(), "| >=36:", d[d.tmax >= 36].day.nunique(), "| >=37:", d[d.tmax >= 37].day.nunique())
def X3(df, trend="linear", extra=()):
    T = df.tmax.to_numpy(float)
    segs = [np.minimum(T, K1), np.clip(T, K1, K2) - K1, np.maximum(T, K2) - K2]
    cols = segs + [pd.get_dummies(df.dow, drop_first=True, dtype=float).to_numpy(), df[["holiday", "obon"]].to_numpy(float)]
    t = (df.doy - 213).to_numpy(float)
    if trend == "linear": cols.append(t[:, None])
    if trend == "quadratic": cols += [t[:, None], (t ** 2)[:, None]]
    if trend == "month": cols.append((pd.to_datetime(df.day).dt.month == 8).to_numpy(float)[:, None])
    cols += [df[e].to_numpy(float)[:, None] for e in extra]
    return np.column_stack(cols)
def dm(M, g):
    n = g.max() + 1; c = np.bincount(g, minlength=n).astype(float); out = M.copy()
    for j in range(M.shape[1]): out[:, j] -= (np.bincount(g, weights=M[:, j], minlength=n) / c)[g]
    return out
def slopes(df, y, **kw):
    g = pd.factorize(df.grid_id)[0]
    M = dm(np.column_stack([df[y].to_numpy(float), X3(df, **kw)]), g)
    return np.linalg.lstsq(M[:, 1:], M[:, 0], rcond=None)[0][:3]
days = np.array(sorted(d.day.unique())); byday = {k: v for k, v in d.groupby("day")}
def boot_iid(fn, B=500):
    return np.array([fn(pd.concat([byday[x] for x in rng.choice(days, len(days), True)], ignore_index=True)) for _ in range(B)])
def boot_block(fn, B=500, bl=5):
    out = []; n = len(days)
    for _ in range(B):
        starts = rng.integers(0, n - bl + 1, size=int(np.ceil(n / bl)))
        idx = np.concatenate([np.arange(s, s + bl) for s in starts])[:n]
        out.append(fn(pd.concat([byday[days[i]] for i in idx], ignore_index=True)))
    return np.array(out)
rows = []; t0 = time.time()
for y in VARS:
    s = slopes(d, y)
    b1 = boot_iid(lambda df: slopes(df, y)); b2 = boot_block(lambda df: slopes(df, y))
    for j, reg in enumerate(["<30", "30-35", ">=35"]):
        rows.append(dict(var=y, regime=reg, slope=s[j], lo_day=np.percentile(b1[:, j], 2.5), hi_day=np.percentile(b1[:, j], 97.5),
                         lo_block5=np.percentile(b2[:, j], 2.5), hi_block5=np.percentile(b2[:, j], 97.5)))
    # change of slope at 35
    diff = b2[:, 2] - b2[:, 1]
    rows.append(dict(var=y, regime="(>=35) minus (30-35)", slope=s[2] - s[1], lo_day=np.percentile(b1[:, 2] - b1[:, 1], 2.5), hi_day=np.percentile(b1[:, 2] - b1[:, 1], 97.5),
                     lo_block5=np.percentile(diff, 2.5), hi_block5=np.percentile(diff, 97.5)))
    print(y, round(time.time() - t0), flush=True)
main = pd.DataFrame(rows); main.to_csv(OUT / "E5_daily_three_regime.csv", index=False); print(main.round(2).to_string())
# robustness variants (point estimates)
rb = []
for name, df, kw in [("baseline", d, {}), ("July only", d[pd.to_datetime(d.day).dt.month == 7], {"trend": "none"}), ("August only", d[pd.to_datetime(d.day).dt.month == 8], {"trend": "none"}),
                     ("quadratic seasonal trend", d, {"trend": "quadratic"}), ("no seasonal trend", d, {"trend": "none"}), ("month dummy", d, {"trend": "month"}),
                     ("weekdays only", d[(d.dow < 5) & (d.holiday == 0) & (d.obon == 0)], {}), ("at fixed local sunshine", d, {"extra": ("sun",)}),
                     ("at fixed metropolitan sunshine", d, {"extra": ("sun_metro",)})]:
    for y in VARS:
        s = slopes(df, y, **kw); rb.append(dict(variant=name, var=y, s_lt30=s[0], s_30_35=s[1], s_ge35=s[2], n=len(df), days=df.day.nunique()))
rb = pd.DataFrame(rb); rb.to_csv(OUT / "E5_daily_robustness.csv", index=False)
print(rb.pivot(index="variant", columns="var", values="s_ge35")[VARS].round(1).to_string()); print(rb.pivot(index="variant", columns="var", values="s_30_35")[VARS].round(1).to_string())
print(rb.pivot(index="variant", columns="var", values="s_lt30")[VARS].round(1).to_string())
# leave-one-day-out for the >=35 slope
hot_days = sorted(d[d.tmax >= K2].day.unique()); lo = []
for x in hot_days:
    df = d[d.day != x]
    lo.append(dict(dropped=str(x)[:10], **{y: slopes(df, y)[2] for y in ["D", "G", "B", "N"]}))
lo = pd.DataFrame(lo); lo.to_csv(OUT / "E5_daily_leave_one_day_out.csv", index=False)
print("leave-one-hot-day-out (>=35 slope):"); print(lo[["D", "G", "B", "N"]].describe().loc[["min", "mean", "max"]].round(1).to_string())
print("share of leave-outs with N slope > 0:", (lo.N > 0).mean(), " G slope < D slope:", (lo.G < lo.D).mean())
# metropolitan daily aggregates
m = d.groupby("day").agg(tmax=("tmax", "mean"), **{y: (y, "sum") for y in VARS}, cells=("grid_id", "nunique")).reset_index()
m.to_csv(OUT / "E5_metro_daily.csv", index=False)
print(m.assign(Tb=np.floor(m.tmax)).groupby("Tb")[VARS + ["cells"]].mean().round(0).to_string())
