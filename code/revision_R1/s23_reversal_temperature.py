"""E10: reversal temperature of the temperature sensitivity of total use, grid purchases and net grid load of PV buildings.
Within cell x month daily design, January-September 2024."""
import numpy as np, pandas as pd, time, sys
from rpaths import *
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 300)
rng = np.random.default_rng(31); t0 = time.time()
NB = int(sys.argv[1]) if len(sys.argv) > 1 else 500
cd = pd.read_parquet(CACHE / "cell_day_jan_sep.parquet").dropna(subset=["station_id"]).copy()
cd["time"] = pd.to_datetime(cd.day); cd["dow"] = cd.time.dt.dayofweek; cd["dom"] = cd.time.dt.day - 15.0
HOL = ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-08", "2024-02-12", "2024-02-23", "2024-03-20", "2024-04-29", "2024-05-03", "2024-05-06", "2024-07-15", "2024-08-12", "2024-09-16", "2024-09-23"]
cd["holiday"] = cd.time.isin(pd.to_datetime(HOL)).astype(float); cd["obon"] = cd.time.between("2024-08-13", "2024-08-16").astype(float)
for k in range(1, 7): cd[f"dow{k}"] = (cd.dow == k).astype(float)
MONTHS = sorted(cd.month.unique())
for m in MONTHS: cd[f"tr{m}"] = np.where(cd.month == m, cd.dom, 0.0)
capd = cd.groupby("grid_id").G.quantile(0.995).rename("capd"); cd = cd.merge(capd, on="grid_id"); cd["sun"] = cd.G / cd.capd
cd["fe"] = cd.grid_id.astype("int64") * 100 + cd.month
CTRL = [f"dow{k}" for k in range(1, 7)] + ["holiday", "obon", "contract"] + [f"tr{m}" for m in MONTHS]
OUTS = ["D", "B", "N", "G", "S"]
print("cell-days", len(cd), "cells", cd.grid_id.nunique(), "days", cd.day.nunique(), "months", MONTHS)

def basis(T, knots, kind):
    T = np.asarray(T, float)
    if kind == "quad":      # quadratic spline: T, T^2, (T-k)_+^2
        return np.column_stack([T, T ** 2] + [np.clip(T - k, 0, None) ** 2 for k in knots])
    return np.column_stack([T] + [np.clip(T - k, 0, None) for k in knots])        # piecewise linear
def dbasis(T, knots, kind):
    T = np.asarray(T, float)
    if kind == "quad":
        return np.column_stack([np.ones_like(T), 2 * T] + [2 * np.clip(T - k, 0, None) for k in knots])
    return np.column_stack([np.ones_like(T)] + [(T > k).astype(float) for k in knots])
def fit(df, tcol, knots, kind, extra=()):
    g = pd.factorize(df.fe)[0]; n = g.max() + 1; cnt = np.bincount(g, minlength=n).astype(float)
    Bm = basis(df[tcol].to_numpy(float), knots, kind); nb = Bm.shape[1]
    M = np.column_stack([Bm, df[CTRL + list(extra)].to_numpy(float), df[OUTS].to_numpy(float)])
    for j in range(M.shape[1]): M[:, j] -= (np.bincount(g, weights=M[:, j], minlength=n) / cnt)[g]
    k = M.shape[1] - len(OUTS)
    b = np.linalg.lstsq(M[:, :k], M[:, k:], rcond=None)[0]
    return b[:nb, :]                       # spline coefficients, one column per outcome
def summarise(b, knots, kind, grid):
    """slope of f at the grid temperatures and the argmin of f over the grid (f integrated from the slope)."""
    S = dbasis(grid, knots, kind) @ b      # (len(grid), n_out)
    F = basis(grid, knots, kind) @ b
    tstar = grid[np.argmin(F, axis=0)]
    return S, tstar
def boot(df, fn, B=NB, bl=5):
    days = np.array(sorted(df.day.unique())); byday = {k: x for k, x in df.groupby("day")}; n = len(days); out = []
    for _ in range(B):
        starts = rng.integers(0, n - bl + 1, size=int(np.ceil(n / bl))); idx = np.concatenate([np.arange(s, s + bl) for s in starts])[:n]
        out.append(fn(pd.concat([byday[days[i]] for i in idx], ignore_index=True)))
    return out

def run(df, tag, tcol="tmax", knots=(10, 15, 20, 25, 30, 35), kind="quad", extra=(), grid=None, do_boot=True):
    grid = np.arange(5, 38.01, 0.25) if grid is None else grid
    need = ["fe", "day", tcol] + CTRL + list(extra) + OUTS
    d = df[need].dropna()
    b = fit(d, tcol, knots, kind, extra); S, ts = summarise(b, knots, kind, grid)
    rows = []; bs = None
    if do_boot:
        bs = boot(d, lambda x: summarise(fit(x, tcol, knots, kind, extra), knots, kind, grid))
        TS = np.array([x[1] for x in bs]); SS = np.array([x[0] for x in bs])
    for j, o in enumerate(OUTS):
        r = dict(spec=tag, outcome=o, t_star=ts[j], at_boundary=bool(ts[j] in (grid[0], grid[-1])))
        if do_boot:
            r["lo"], r["hi"] = np.percentile(TS[:, j], [2.5, 97.5]); r["share_boot_interior"] = float(np.mean((TS[:, j] > grid[0]) & (TS[:, j] < grid[-1])))
        rows.append(r)
    for a, c in [("N", "D"), ("B", "D"), ("N", "B")]:
        ia, ic = OUTS.index(a), OUTS.index(c); r = dict(spec=tag, outcome=f"{a} minus {c}", t_star=ts[ia] - ts[ic])
        if do_boot:
            dlt = TS[:, ia] - TS[:, ic]; r["lo"], r["hi"] = np.percentile(dlt, [2.5, 97.5]); r["share_boot_positive"] = float(np.mean(dlt > 0))
        rows.append(r)
    prof = []
    for T0 in [7.5, 12.5, 17.5, 22.5, 27.5, 32.5, 36.5] if tcol == "tmax" else [5, 10, 15, 20, 25, 30]:
        i = int(np.argmin(np.abs(grid - T0)))
        for j, o in enumerate(OUTS):
            r = dict(spec=tag, temperature=float(grid[i]), outcome=o, slope=S[i, j])
            if do_boot: r["lo"], r["hi"] = np.percentile(SS[:, i, j], [2.5, 97.5])
            prof.append(r)
    print(tag, "done", round(time.time() - t0), flush=True)
    return rows, prof, (grid, basis(grid, knots, kind) @ b, S)

R, P = [], []
r, p, curve = run(cd, "main: daily maximum temperature, quadratic spline"); R += r; P += p
pd.DataFrame({"tmax": curve[0], **{f"f_{o}": curve[1][:, j] - curve[1][:, j].min() for j, o in enumerate(OUTS)}, **{f"slope_{o}": curve[2][:, j] for j, o in enumerate(OUTS)}}).to_csv(OUT / "E10_response_curves.csv", index=False)
r, p, _ = run(cd, "robust: daily mean temperature", tcol="tmean", knots=(5, 10, 15, 20, 25, 30), grid=np.arange(2, 33.01, 0.25)); R += r; P += p
r, p, _ = run(cd, "robust: piecewise linear", kind="lin"); R += r; P += p
r, p, _ = run(cd[cd.month != 7], "robust: without July"); R += r; P += p
r, p, _ = run(cd[cd.month != 8], "robust: without August"); R += r; P += p
r, p, _ = run(cd, "at fixed local sunshine", extra=("sun",)); R += r; P += p
res = pd.DataFrame(R); res.to_csv(OUT / "E10_reversal_temperature.csv", index=False)
prof = pd.DataFrame(P); prof.to_csv(OUT / "E10_slopes.csv", index=False)
print(res.round(2).to_string(index=False))
for tag in ["main: daily maximum temperature, quadratic spline", "at fixed local sunshine"]:
    t = prof[prof.spec == tag]; t = t.assign(cell=t.slope.map(lambda x: f"{x:+.1f}") + np.where((t.lo > 0) | (t.hi < 0), "*", ""))
    print("\nslope (kWh per cell-day per degC) at temperature |", tag); print(t.pivot_table(index="temperature", columns="outcome", values="cell", aggfunc="first")[OUTS].to_string())
print("done", round(time.time() - t0))
