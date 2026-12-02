"""Master data for the revised analysis: cell x half-hour energy balance, cell capacity proxy, station attributes."""
import numpy as np, pandas as pd
from rpaths import *

def load_cells():
    p = pd.read_parquet(PANEL)
    p = p.sort_values(["grid_id", "time"]).reset_index(drop=True)
    p["valid"] = p.power_allused > 0
    for c in ["precip_mm", "wind_speed_mps"]:
        p.loc[p[c] == -999, c] = np.nan
    p = p.rename(columns={"power_allused": "D", "power_buy": "B", "power_selfpvuse": "S", "power_sell": "X"})
    for c in ["D", "B", "S", "X"]:
        p.loc[~p.valid, c] = np.nan
    p["G"] = p.S + p.X            # PV generation of the metered contracts
    p["N"] = p.B - p.X            # net grid load (= D - G)
    p["day"] = p.time.dt.normalize()
    p["hod"] = p.time.dt.hour * 2 + p.time.dt.minute // 30   # half-hour of day 0..47
    return p

def cell_capacity(p, q=0.995):
    """Capacity proxy (kWh per 30 min at near-peak output) = q-quantile of generation in valid daytime records."""
    d = p[p.valid & p.hour.between(8, 15)]
    cap = d.groupby("grid_id").G.quantile(q).rename("cap")
    return cap

def station_table():
    sk = pd.read_csv(STATION_KEY)
    lu = pd.read_csv(LANDUSE)
    t = sk.merge(lu[["station_en", "lat", "lon", "urban_hard_share", "green_agri_share", "water_coast_share", "建物用地_share", "森林_share"]],
                 left_on="station", right_on="station_en", how="left")
    t = t.rename(columns={"建物用地_share": "building_share", "森林_share": "forest_share"}).drop(columns=["station_en"])
    return t

if __name__ == "__main__":
    p = load_cells()
    cap = cell_capacity(p)
    p = p.merge(cap, on="grid_id", how="left")
    p.to_parquet(CACHE / "cells.parquet")
    st = station_table(); st.to_csv(CACHE / "stations.csv", index=False)
    print(p.shape, p.valid.mean().round(4), "cells with capacity:", cap.notna().sum())
    print(cap.describe().round(2).to_dict())
    print(st.head(10).to_string()); print("stations with land use:", st.urban_hard_share.notna().sum(), "of", len(st))
