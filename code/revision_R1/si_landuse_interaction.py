"""Supplementary Table S19 and Figures S11-S12: land-use interaction test (SI-4.3), re-estimated with the revised half-hourly model (est.py).

Original submission (v12 SI-4.3): channel lags x land-use share of the cell's station (1-km buffer), temperature bins
formed BEFORE building lags, single-pass two-way demeaning, contemporaneous t_urban among the controls.
Revised here: lags k=1..6 in calendar time on the complete balanced panel, exact two-way FE (cell, 30-min timestamp)
by alternating projections, no contemporaneous t_urban, SE clustered by cell (as Table S14).

Model, for channel c with dependent Y, driver D and share S of the cell's station:
  Y_it = sum_k b_k D_i,t-k + sum_k g_k (D_i,t-k * S_i) + sum_k f_k Y_i,t-k + controls + mu_i + tau_t + e_it
Reported: cumulative base effect sum b, cumulative interaction sum g, marginal effect sum b + s * sum g at the
25th/50th/75th percentile of S in the estimation sample and on a 0..1 grid (curves), and the same model without the
interaction on the same sample (baseline). Inputs: de-identified summer panel; land-use shares by station
(restricted input, mapped through the station key)."""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import norm
from est import prepare, L, CH, CTRL
from fe import demean_2way, ols_cluster, _codes

if len(sys.argv) >= 5:
    PANEL, LANDUSE, STATION_KEY, OUT = [Path(a) for a in sys.argv[1:5]]
else:
    from rpaths import PANEL, LANDUSE, STATION_KEY, OUT     # LANDUSE and STATION_KEY are restricted inputs (README)
OUT.mkdir(parents=True, exist_ok=True)
t0 = time.time()
df = prepare(pd.read_parquet(PANEL))
key = pd.read_csv(STATION_KEY)                      # station (name), station_id
lu = pd.read_csv(LANDUSE)
lu = lu[lu.landuse_area_m2 > 0].copy()
lu["green_share"] = lu.green_agri_share.fillna(0) + lu.golf_share.fillna(0)
lu = lu.rename(columns={"station_en": "station_name", "urban_hard_share": "urban_share"})
lu = lu[["station_name", "urban_share", "green_share"]].drop_duplicates("station_name")
m = key.rename(columns={"station": "station_name"}).merge(lu, on="station_name", how="inner")
sid = m.set_index("station_id")
for s in ["urban_share", "green_share"]:
    df[s] = df.station.map(sid[s])
print("cells with land use:", df.loc[df.urban_share.notna()].mesh_id.nunique(), "of", df.mesh_id.nunique(),
      "| stations:", df.loc[df.urban_share.notna()].station.nunique(), flush=True)

CHANNELS = ["UHI->EC", "UHI->buy", "PV->UHI"]
SHARES = ["urban_share", "green_share"]
BINS = [("20-25", 20, 25), ("25-30", 25, 30), ("30-35", 30, 35), ("35-40", 35, 40), ("pooled 20-40", 20, 40)]


def est_one(sub, ch, share=None):
    dep, drv, own = CH[ch]
    base = L(drv) + (L(own) if own != drv else []) + CTRL
    d = sub.dropna(subset=[dep] + base + ["urban_share", "green_share"]).copy()
    regs = list(base)
    if share:
        ints = [f"{c}_x_{share}" for c in L(drv)]
        for c, ic in zip(L(drv), ints):
            d[ic] = d[c] * d[share]
        regs += ints
    g1, g2 = _codes(d.mesh_id.values), _codes(d.time.values)
    M, _ = demean_2way(d[[dep] + regs].to_numpy(float), g1, g2, tol=1e-9)
    b, V, r2, e = ols_cluster(M[:, 0], M[:, 1:], g1)
    b = pd.Series(b, index=regs); V = pd.DataFrame(V, index=regs, columns=regs)
    wb = pd.Series(0.0, index=regs); wb[L(drv)] = 1
    out = dict(channel=ch, share_var=share or "none", n=len(d), cells=d.mesh_id.nunique(), stations=d.station.nunique(),
               base=float(wb @ b), base_se=float(np.sqrt(wb.values @ V.values @ wb.values)))
    curve = []
    if share:
        wg = pd.Series(0.0, index=regs); wg[[f"{c}_x_{share}" for c in L(drv)]] = 1
        G, Gse = float(wg @ b), float(np.sqrt(wg.values @ V.values @ wg.values))
        cov_bg = float(wb.values @ V.values @ wg.values)
        out.update(inter=G, inter_se=Gse, inter_p=float(2 * (1 - norm.cdf(abs(G / Gse)))))
        def me(s):
            est = out["base"] + s * G
            se = np.sqrt(max(out["base_se"] ** 2 + s * s * Gse ** 2 + 2 * s * cov_bg, 0))
            return est, se
        qs = d.groupby("mesh_id")[share].first().quantile([.25, .5, .75]).tolist()
        for tag, s in zip(["q25", "q50", "q75"], qs):
            est, se = me(s)
            out.update({f"me_{tag}": est, f"me_{tag}_lo": est - 1.96 * se, f"me_{tag}_hi": est + 1.96 * se,
                        f"me_{tag}_p": float(2 * (1 - norm.cdf(abs(est / se)))), f"share_{tag}": s})
        for s in np.linspace(0, 1, 101):
            est, se = me(s)
            curve.append(dict(channel=ch, share_var=share, share_value=s, me=est, lo=est - 1.96 * se, hi=est + 1.96 * se))
    else:
        out.update(base_lo=out["base"] - 1.96 * out["base_se"], base_hi=out["base"] + 1.96 * out["base_se"],
                   base_p=float(2 * (1 - norm.cdf(abs(out["base"] / out["base_se"])))))
    return out, curve


rows, curves = [], []
for lab, lo, hi in BINS:
    s = df[df.valid & (df.t_urban >= lo) & (df.t_urban < hi)]
    for ch in CHANNELS:
        for share in [None] + SHARES:
            r, c = est_one(s, ch, share)
            r["bin"] = lab; rows.append(r)
            for x in c: x["bin"] = lab
            curves += c
            print(f"{lab:13s} {ch:9s} {str(share):12s} n={r['n']:7d} base={r['base']:+.5f}"
                  + (f" inter={r['inter']:+.5f} (p={r['inter_p']:.3f}) me50={r['me_q50']:+.5f} [{r['me_q50_lo']:+.5f},{r['me_q50_hi']:+.5f}]" if share else
                     f" [{r['base_lo']:+.5f},{r['base_hi']:+.5f}]")
                  + f"  {time.time() - t0:.0f}s", flush=True)
pd.DataFrame(rows).to_csv(OUT / "S_landuse_interaction.csv", index=False)
pd.DataFrame(curves).to_csv(OUT / "S_landuse_interaction_curves.csv", index=False)
print("done", round(time.time() - t0))
