"""E8c: leave-one-station-out and alternative samples for the sign reversal of the heat-island effect on electricity."""
import numpy as np, pandas as pd
from rpaths import *
from rest import *
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
cd = pd.read_parquet(CACHE / "cell_day_jan_sep.parquet").dropna(subset=["station_id"])
cap = cd.groupby("grid_id").G.quantile(0.995).rename("capd"); cd = cd.merge(cap, on="grid_id"); cd["sun"] = cd.G / cd.capd
CT = ["mob", "precip", "wind", "contract"]
def est(df, y, lo, hi, extra=()):
    s = df[(df.tmax >= lo) & (df.tmax < hi)]
    f = fit_fe(s, y, ["uhi_mean"], ["uhi_mean"] + CT + list(extra), twoway=True)
    return f.est, se_twoway(f)
rows = []
for sid in sorted(cd.station_id.unique()):
    d = cd[cd.station_id != sid]
    rows.append(dict(dropped=sid, D_cold=est(d, "D", -10, 10)[0], D_hot=est(d, "D", 30, 45)[0], B_cold=est(d, "B", -10, 10)[0], B_hot=est(d, "B", 30, 45)[0],
                     N_cold_fixsun=est(d, "N", -10, 10, ("sun",))[0], N_ge35_fixsun=est(d, "N", 35, 45, ("sun",))[0], N_ge35=est(d, "N", 35, 45)[0]))
lo = pd.DataFrame(rows); lo.to_csv(OUT / "E8c_leave_one_station_out.csv", index=False)
print(lo.drop(columns="dropped").agg(["min", "max"]).round(1).to_string())
# alternative samples / definitions for the pooled cold (<10) and hot (>=30) bins
alt = []
def add(tag, df, extra=()):
    for y in ["D", "B", "N"]:
        for nm, (a, b) in {"Tmax<10": (-10, 10), "Tmax 20-25": (20, 25), "Tmax 25-30": (25, 30), "Tmax>=30": (30, 45), "Tmax>=35": (35, 45)}.items():
            e, se = est(df, y, a, b, extra); alt.append(dict(variant=tag, outcome=y, regime=nm, coef=e, lo=e - 1.96 * se, hi=e + 1.96 * se))
add("baseline", cd); add("local sunshine fixed", cd, ("sun",))
add("working days", cd[pd.to_datetime(cd.day).dt.dayofweek < 5])
big = cd.groupby("grid_id").contract.mean(); add("cells with >=20 contracts", cd[cd.grid_id.isin(big[big >= 20].index)])
alt = pd.DataFrame(alt); alt.to_csv(OUT / "E8c_variants.csv", index=False)
alt["cell"] = alt.coef.map(lambda x: f"{x:+.1f}") + np.where((alt.lo > 0) | (alt.hi < 0), "*", "")
print(alt.pivot_table(index=["variant", "outcome"], columns="regime", values="cell", aggfunc="first")[["Tmax<10", "Tmax 20-25", "Tmax 25-30", "Tmax>=30", "Tmax>=35"]].to_string())
