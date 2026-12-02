"""Estimation helpers for the half-hourly distributed-lag model used in si_halfhourly_tables.py.
Spec: exact two-way FE (grid cell, 30-min timestamp) via alternating projections; SE clustered by grid cell (CR1);
lags k=1..6 in calendar time on the balanced panel; records with power_allused==0 treated as missing;
power/mobility winsorised at 0.5/99.5 pct of valid records; UHI not winsorised; no contemporaneous t_urban control."""
import sys
import numpy as np, pandas as pd
from fe import demean_2way, ols_cluster, _codes
from scipy.stats import norm
K = 6
CTRL = ["mobility_w", "precip_mm", "wind_speed_mps", "contract_num"]
LAGVARS = ["uhi", "t_urban", "power_allused_w", "power_buy_w", "power_selfpvuse_w", "gen_w"]
CH = {  # name: (dep, driver, own)
    "PV->UHI":  ("uhi", "power_selfpvuse_w", "uhi"),
    "GEN->UHI": ("uhi", "gen_w", "uhi"),
    "EC->UHI":  ("uhi", "power_allused_w", "uhi"),
    "UHI->EC":  ("power_allused_w", "uhi", "power_allused_w"),
    "UHI->buy": ("power_buy_w", "uhi", "power_buy_w"),
    "UHI->PV":  ("power_selfpvuse_w", "uhi", "power_selfpvuse_w"),
}
L = lambda c: [f"{c}_lag{k}" for k in range(1, K + 1)]

def prepare(df, thermal="uhi"):
    df = df.rename(columns={"grid_id": "mesh_id", "station_id": "station"})
    df = df.sort_values(["mesh_id", "time"]).reset_index(drop=True)
    nm, nt = df.mesh_id.nunique(), df.time.nunique()
    assert len(df) == nm * nt and (df.groupby("mesh_id").time.nunique() == nt).all(), "panel not balanced"
    df["valid"] = df.power_allused > 0
    pw = ["power_allused", "power_buy", "power_selfpvuse", "power_sell"]
    for c in pw: df.loc[~df.valid, c] = np.nan
    for c in ["precip_mm", "wind_speed_mps"]: df.loc[df[c] == -999, c] = np.nan
    df["gen"] = df.power_selfpvuse + df.power_sell
    v = df[df.valid]
    for c in pw + ["gen", "mobility"]:
        lo, hi = v[c].quantile([0.005, 0.995]); df[c + "_w"] = df[c].clip(lo, hi)
    if thermal != "uhi": df["uhi"] = df[thermal]
    for c in LAGVARS:
        A = df[c].to_numpy(float).reshape(nm, nt)
        for k in range(1, K + 1):
            B = np.full_like(A, np.nan); B[:, k:] = A[:, :-k]
            df[f"{c}_lag{k}"] = B.reshape(-1)
    df["T_pre"] = df["t_urban_lag6"]
    df["T_metro"] = df.groupby("time").t_urban.transform("mean")
    df["hour"] = df.time.dt.hour
    df["day"] = df.time.dt.normalize()
    return df

def fit(sub, ch, extra=(), ctrl=CTRL, drop_ctrl=()):
    dep, drv, own = CH[ch] if isinstance(ch, str) else ch
    ctrl = [c for c in ctrl if c not in drop_ctrl]
    regs = L(drv) + (L(own) if own != drv else []) + ctrl + list(extra)
    regs = list(dict.fromkeys(regs))
    d = sub.dropna(subset=[dep] + regs)
    if len(d) < 200: return None
    g1, g2 = _codes(d.mesh_id.values), _codes(d.time.values)
    M, _ = demean_2way(d[[dep] + regs].to_numpy(float), g1, g2, tol=1e-9)
    b, V, r2, e = ols_cluster(M[:, 0], M[:, 1:], g1)
    b = pd.Series(b, index=regs); V = pd.DataFrame(V, index=regs, columns=regs)
    w = pd.Series(0.0, index=regs); w[L(drv)] = 1
    est = float(w @ b); se = float(np.sqrt(w.values @ V.values @ w.values))
    return dict(channel=ch if isinstance(ch, str) else f"{dep}<-{drv}", coef=est, se=se, lo=est - 1.96 * se, hi=est + 1.96 * se,
                p=float(2 * (1 - norm.cdf(abs(est / se)))), n=len(d), meshes=d.mesh_id.nunique(),
                days=d.day.nunique(), tsteps=d.time.nunique(), within_r2=r2, _b=b, _V=V)

def row(r, **kw):
    if r is None: return None
    out = {k: v for k, v in r.items() if not k.startswith("_")}; out.update(kw); return out

def binned(df, state, edges, channels, sample=None, tag=""):
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = df[df.valid & (df[state] >= lo) & (df[state] < hi)]
        if sample is not None: s = s[sample(s)]
        for ch in channels:
            r = fit(s, ch)
            if r: rows.append(row(r, state=state, bin=f"{lo:g}-{hi:g}", lo_edge=lo, hi_edge=hi, spec=tag))
    return pd.DataFrame(rows)
