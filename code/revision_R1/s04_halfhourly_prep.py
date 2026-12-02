"""Common-sample half-hourly panel for cross-sectional heat-island regressions."""
import numpy as np, pandas as pd
from rpaths import *
from rest import add_lags
p = pd.read_parquet(CACHE / "cells.parquet")
v = p[p.valid]
for c in ["B", "S", "X", "mobility"]:
    lo, hi = v[c].quantile([0.005, 0.995]); p[c + "w"] = p[c].clip(lo, hi)
p["Dw"] = p.Bw + p.Sw; p["Gw"] = p.Sw + p.Xw; p["Nw"] = p.Bw - p.Xw
p = add_lags(p, ["uhi", "t_urban", "Bw", "Sw", "Xw", "Dw", "Gw"], 6)
p["T_pre"] = p["t_urban_l6"]
p.to_parquet(CACHE / "cells_lagged.parquet")
print(p.shape, [c for c in p.columns if c.endswith("_l1")])
