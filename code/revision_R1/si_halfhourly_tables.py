"""Supplementary Tables S12, S14 and S15: half-hourly distributed-lag model with exact two-way fixed effects (est.py),
summer 2024. Reads the de-identified summer half-hourly panel only.
  S14  sum of six lag coefficients by range of cell temperature, all channels, and pooled 20-40 degC
  S12  the same model within terciles of PV intensity (midday generation per contract, cell level); descriptive check
  S15  records lost by temperature range and time of day"""
from rpaths import PANEL, OUT
from est import *
import time
t0 = time.time()
df = prepare(pd.read_parquet(PANEL))
B = [20, 25, 30, 35, 40]; LAB = ["20-25", "25-30", "30-35", "35-40"]
# Table S14
allch = ["PV->UHI", "GEN->UHI", "EC->UHI", "UHI->EC", "UHI->buy", "UHI->PV"]
s = df[df.valid & df.t_urban.between(20, 40, inclusive="left")]
main = pd.concat([binned(df, "t_urban", B, allch, tag="main"),
                  pd.DataFrame([row(fit(s, ch), state="t_urban", bin="pooled 20-40", spec="main") for ch in allch])], ignore_index=True)
main.to_csv(OUT / "S14_halfhourly_model.csv", index=False); print("S14 done", round(time.time() - t0), flush=True)
# Table S12
terc = []
cell = df[df.valid & df.hour.between(10, 13)].groupby("mesh_id").agg(g=("gen_w", "mean"), c=("contract_num", "mean"))
cell["pvint"] = cell.g / cell.c.replace(0, np.nan)
cell["tercile"] = pd.qcut(cell.pvint, 3, labels=["low PV", "mid PV", "high PV"])
df["pv_tercile"] = df.mesh_id.map(cell.tercile)
for t in ["low PV", "mid PV", "high PV"]:
    r = binned(df[df.pv_tercile == t], "t_urban", B, ["UHI->EC", "UHI->buy", "UHI->PV"], tag=f"PV tercile: {t}")
    terc.append(r)
print("terciles", cell.groupby("tercile", observed=True).pvint.describe().round(3).to_string(), flush=True)
pd.concat(terc, ignore_index=True).to_csv(OUT / "S12_pv_intensity_terciles.csv", index=False); print("S12 done", round(time.time() - t0), flush=True)
# Table S15
night = lambda h: h.isin([19, 20, 21, 22, 23, 0, 1, 2, 3, 4, 5])
df["bin"] = pd.cut(df.t_urban, B, labels=LAB, right=False)
df["period"] = np.where(night(df.hour), "night (19-06h)", "day (06-19h)")
lagcols = L("uhi") + L("power_allused_w") + L("power_selfpvuse_w")
df["complete"] = df.valid & df[lagcols].notna().all(axis=1)
att = df.groupby(["bin", "period"], observed=True).agg(raw_records=("uhi", "size"), missing_zero_total=("valid", lambda s: 1 - s.mean()),
                                                         final_share=("complete", "mean")).reset_index()
att["lost_incomplete_lags"] = (1 - att.missing_zero_total) - att.final_share
att.to_csv(OUT / "S15_records_lost.csv", index=False); print(att.round(3).to_string()); print("done", round(time.time() - t0))
