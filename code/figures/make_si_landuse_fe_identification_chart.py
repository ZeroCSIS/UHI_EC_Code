from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from figure_export_utils import apply_academic_rcparams, save_two_versions

apply_academic_rcparams()

RUN_ROOT = Path(
    "outputs/"
    "s20240701000000_20240831233000_w20240101000000_20240228233000_"
    "r1km_tp0p5_pb0p6_alt50_tpa0p45_pba0p55_alta30_freq30min_missdrop"
)
PANEL_SUMMER = RUN_ROOT / "summer_20240701_20240831/analysis_panel_summer.parquet"
LANDUSE_STATION = Path("Paper/si_landuse_station1km_by_station.csv")
CLEAN_LOG = RUN_ROOT / "summer_20240701_20240831/causal_uhi_power_mesh_summer_timeTS_withT_buy_selfpv_combined/cleaning_log.txt"

OUT_CSV = Path("Paper/si_landuse_fe_identification_diagnostic.csv")
OUT_PNG = Path("Paper/si_landuse_fe_identification_diagnostic.png")

DISPLAY_LABEL = {
    "urban_hard_share": "urban_share",
    "green_agri_plus_golf_share": "green_share",
    "urban_hard_x_uhi_lag1": "urban_share x UHI(lag1)",
    "greenagri_x_uhi_lag1": "green_share x UHI(lag1)",
    "urban_hard_x_selfpv_lag1": "urban_share x EC_selfpvuse(lag1)",
    "greenagri_x_selfpv_lag1": "green_share x EC_selfpvuse(lag1)",
}


def parse_cleaning_log(path: Path):
    drop_allused_zero = False
    winsor_bounds: dict[str, tuple[float, float]] = {}
    if not path.exists():
        return drop_allused_zero, winsor_bounds
    for line in path.read_text(encoding="utf-8").splitlines():
        if "rows with power_allused == 0" in line:
            drop_allused_zero = True
        m = re.match(r"winsorized ([A-Za-z0-9_]+) to \[([\-0-9\.]+), ([\-0-9\.]+)\]", line.strip())
        if m:
            winsor_bounds[m.group(1)] = (float(m.group(2)), float(m.group(3)))
    return drop_allused_zero, winsor_bounds


def two_way_within_residual(
    x: pd.Series,
    entity: pd.Series,
    time_key: pd.Series,
    max_iter: int = 200,
    tol: float = 1e-12,
) -> pd.Series:
    # Iterative projection to remove entity FE and time FE under unbalanced panels.
    r = pd.to_numeric(x, errors="coerce").astype(float).copy()
    r = r - r.mean()
    for _ in range(max_iter):
        prev = r.copy()
        r = r - r.groupby(entity).transform("mean")
        r = r - r.groupby(time_key).transform("mean")
        step = float((r - prev).abs().max())
        if step < tol:
            break
    return r


def r2_from_entity_dummies(x: pd.Series, entity: pd.Series) -> float:
    x = pd.to_numeric(x, errors="coerce")
    ok = x.notna() & entity.notna()
    x = x[ok]
    g = entity[ok]
    if x.empty:
        return float("nan")
    pred = x.groupby(g).transform("mean")
    sst = float(((x - x.mean()) ** 2).sum())
    sse = float(((x - pred) ** 2).sum())
    if sst <= 0:
        return float("nan")
    return 1.0 - sse / sst


def main():
    cols = [
        "time",
        "station",
        "mesh_id",
        "uhi",
        "power_allused",
        "power_selfpvuse",
        "t_urban",
        "mobility",
        "precip_mm",
        "wind_speed_mps",
        "contract_num",
    ]
    df = pd.read_parquet(PANEL_SUMMER, columns=cols)
    df["time"] = pd.to_datetime(df["time"])

    lu = pd.read_csv(LANDUSE_STATION)
    lu = lu[lu["landuse_area_m2"] > 0].copy()
    lu["green_agri_plus_golf_share"] = lu["green_agri_share"].fillna(0.0) + lu["golf_share"].fillna(0.0)
    lu = lu[["station_en", "urban_hard_share", "green_agri_plus_golf_share"]].drop_duplicates("station_en")
    lu = lu.rename(columns={"station_en": "station"})

    df = df.merge(lu, on="station", how="inner")

    drop_zero, wins = parse_cleaning_log(CLEAN_LOG)
    if drop_zero:
        df = df[df["power_allused"] > 0].copy()
    for col, (lo, hi) in wins.items():
        if col in df.columns:
            df[col] = df[col].clip(lower=lo, upper=hi)

    df = df.sort_values(["mesh_id", "time"]).copy()
    df["uhi_lag1"] = df.groupby("mesh_id")["uhi"].shift(1)
    df["power_selfpvuse_lag1"] = df.groupby("mesh_id")["power_selfpvuse"].shift(1)

    use_cols = [
        "mesh_id",
        "time",
        "urban_hard_share",
        "green_agri_plus_golf_share",
        "uhi_lag1",
        "power_selfpvuse_lag1",
    ]
    d = df[use_cols].dropna().copy()
    ent = d["mesh_id"]
    tk = d["time"]

    # Level terms (time-invariant by mesh)
    level_vars = ["urban_hard_share", "green_agri_plus_golf_share"]

    # Interaction terms used in the expanded robustness checks
    d["urban_hard_x_uhi_lag1"] = d["urban_hard_share"] * d["uhi_lag1"]
    d["greenagri_x_uhi_lag1"] = d["green_agri_plus_golf_share"] * d["uhi_lag1"]
    d["urban_hard_x_selfpv_lag1"] = d["urban_hard_share"] * d["power_selfpvuse_lag1"]
    d["greenagri_x_selfpv_lag1"] = d["green_agri_plus_golf_share"] * d["power_selfpvuse_lag1"]
    interaction_vars = [
        "urban_hard_x_uhi_lag1",
        "greenagri_x_uhi_lag1",
        "urban_hard_x_selfpv_lag1",
        "greenagri_x_selfpv_lag1",
    ]

    rows = []
    for v in level_vars + interaction_vars:
        tw = two_way_within_residual(d[v], ent, tk)
        std_raw = float(pd.to_numeric(d[v], errors="coerce").std(ddof=0))
        std_tw = float(pd.to_numeric(tw, errors="coerce").std(ddof=0))
        mean_abs_tw = float(pd.to_numeric(tw, errors="coerce").abs().mean())
        max_abs_tw = float(pd.to_numeric(tw, errors="coerce").abs().max())
        ratio = std_tw / std_raw if std_raw > 0 else np.nan
        rows.append(
            {
                "variable": v,
                "variable_label": DISPLAY_LABEL.get(v, v),
                "group": "level" if v in level_vars else "interaction",
                "std_raw": std_raw,
                "std_after_mesh_timestamp_FE_projection": std_tw,
                "ratio_demeaned_to_raw": ratio,
                "mean_abs_after_mesh_timestamp_FE_projection": mean_abs_tw,
                "max_abs_after_mesh_timestamp_FE_projection": max_abs_tw,
                "R2_from_mesh_dummies_only": r2_from_entity_dummies(d[v], ent),
                "n_obs": int(len(d)),
                "n_mesh": int(d["mesh_id"].nunique()),
                "n_station": int(df["station"].nunique()) if "station" in df.columns else np.nan,
            }
        )

    out = pd.DataFrame(rows)
    out.to_csv(OUT_CSV, index=False)

    # Plot: one-glance identification diagnostics
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4))

    for ax, grp, title in [
        (axes[0], "level", "A. Land-use level terms (should be absorbed by FE)"),
        (axes[1], "interaction", "B. Interaction terms (should remain identifiable)"),
    ]:
        sub = out[out["group"] == grp].copy()
        x = np.arange(len(sub))
        ax.bar(x - 0.18, sub["std_raw"], width=0.36, color="#8da0cb", label="Raw std")
        ax.bar(
            x + 0.18,
            sub["std_after_mesh_timestamp_FE_projection"],
            width=0.36,
            color="#fc8d62",
            label="Std after mesh+timestamp FE projection",
        )
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels(sub["variable_label"], rotation=18, ha="right")
        ax.set_title(title, fontsize=11, weight="bold")
        ax.grid(alpha=0.25, axis="y")
        ax.set_ylabel("Standard deviation (log scale)")

    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor="#8da0cb", edgecolor="none", label="Raw std"),
        Patch(
            facecolor="#fc8d62",
            edgecolor="none",
            label="Std after mesh+timestamp FE projection",
        ),
    ]
    fig.subplots_adjust(left=0.07, right=0.99, top=0.78, bottom=0.22, wspace=0.20)
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.90),
        ncol=2,
        frameon=False,
        fontsize=9,
    )

    fig.suptitle(
        "SI Diagnostic: Why land-use level terms are not identified but land-use interactions are",
        fontsize=13,
        weight="bold",
    )
    labeled_path, notxt_path = save_two_versions(fig, OUT_PNG.stem, OUT_PNG.parent)
    plt.close(fig)

    print(f"saved: {OUT_CSV}")
    print(f"saved pdf: {labeled_path}")
    print(f"saved pdf: {notxt_path}")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
