from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


RUN_ROOT = Path(
    "outputs/"
    "s20240701000000_20240831233000_w20240101000000_20240228233000_"
    "r1km_tp0p5_pb0p6_alt50_tpa0p45_pba0p55_alta30_freq30min_missdrop"
)
SUMMER_DIR = RUN_ROOT / "summer_20240701_20240831"
SUBSET_GRID = RUN_ROOT / "subset/grid_points_near_station.parquet"
SUBSET_STATIONS = RUN_ROOT / "subset/mainland_stations.csv"
PANEL_SUMMER = SUMMER_DIR / "analysis_panel_summer.parquet"

# Version 1: one station one point
OUT_POINTS_CSV = Path("Paper/method_uhi_spatial_by_tempbin_summer_points.csv")
OUT_POINTS_PNG = Path("Paper/method_uhi_spatial_by_tempbin_summer_points.png")
# Version 2: interpolated heatmap
OUT_HEAT_CSV = Path("Paper/method_uhi_spatial_by_tempbin_summer_heatmap.csv")
OUT_HEAT_PNG = Path("Paper/method_uhi_spatial_by_tempbin_summer_heatmap.png")

# Legacy names kept for compatibility with existing references.
OUT_LEGACY_CSV = Path("Paper/method_uhi_spatial_by_tempbin_summer.csv")
OUT_LEGACY_PNG = Path("Paper/method_uhi_spatial_by_tempbin_summer.png")

TEMP_BINS: List[Tuple[float, float, str]] = [
    (20.0, 25.0, "20-25C"),
    (25.0, 30.0, "25-30C"),
    (30.0, 35.0, "30-35C"),
    (35.0, 40.0, "35-40C"),
]


def _bin_label(x: float) -> str | None:
    for lo, hi, label in TEMP_BINS:
        if lo <= x < hi:
            return label
    return None


def _safe_font(size: int):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for p in candidates:
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            continue
    return ImageFont.load_default()


def _diverging_color(value: float, vmax: float) -> Tuple[int, int, int]:
    if vmax <= 0:
        return (180, 180, 180)
    x = max(-1.0, min(1.0, value / vmax))
    if x < 0:
        t = 1.0 + x
        r = int(45 + (240 - 45) * t)
        g = int(97 + (240 - 97) * t)
        b = int(172 + (240 - 172) * t)
    else:
        t = x
        r = int(240 + (178 - 240) * t)
        g = int(240 + (24 - 240) * t)
        b = int(240 + (43 - 240) * t)
    return (r, g, b)


def _diverging_rgb_array(values: np.ndarray, vmax: float) -> np.ndarray:
    if vmax <= 0:
        return np.full(values.shape + (3,), 180, dtype=np.uint8)
    x = np.clip(values / vmax, -1.0, 1.0)
    out = np.zeros(values.shape + (3,), dtype=np.float32)

    neg = x < 0
    pos = ~neg
    t_neg = 1.0 + x[neg]
    out[..., 0][neg] = 45 + (240 - 45) * t_neg
    out[..., 1][neg] = 97 + (240 - 97) * t_neg
    out[..., 2][neg] = 172 + (240 - 172) * t_neg

    t_pos = x[pos]
    out[..., 0][pos] = 240 + (178 - 240) * t_pos
    out[..., 1][pos] = 240 + (24 - 240) * t_pos
    out[..., 2][pos] = 240 + (43 - 240) * t_pos
    return np.clip(out, 0, 255).astype(np.uint8)


def _cross_join(df_left: pd.DataFrame, df_right: pd.DataFrame) -> pd.DataFrame:
    return (
        df_left.assign(_k=1)
        .merge(df_right.assign(_k=1), on="_k", how="inner")
        .drop(columns="_k")
    )


def build_mesh_source() -> pd.DataFrame:
    panel = pd.read_parquet(PANEL_SUMMER, columns=["mesh_id", "uhi", "t_urban"]).copy()
    panel["mesh_id"] = panel["mesh_id"].astype(str)
    panel["temp_bin"] = panel["t_urban"].map(_bin_label)
    panel = panel.dropna(subset=["temp_bin"])

    total_per_mesh = panel.groupby("mesh_id", as_index=False).size().rename(columns={"size": "n_total_in_bins"})
    agg = panel.groupby(["mesh_id", "temp_bin"], as_index=False).agg(
        uhi_mean=("uhi", "mean"),
        uhi_std=("uhi", "std"),
        n_obs=("uhi", "size"),
        t_urban_mean=("t_urban", "mean"),
    )

    grid = pd.read_parquet(SUBSET_GRID, columns=["mesh", "lat", "lon", "pref_name", "dist_station_km"]).copy()
    grid["mesh"] = grid["mesh"].astype(str)
    grid = grid.rename(columns={"mesh": "mesh_id"})

    bins = pd.DataFrame({"temp_bin": [b[2] for b in TEMP_BINS]})
    full = _cross_join(grid, bins)

    out = full.merge(agg, on=["mesh_id", "temp_bin"], how="left")
    out = out.merge(total_per_mesh, on="mesh_id", how="left")
    out["n_obs"] = out["n_obs"].fillna(0).astype(int)
    out["share_in_mesh_bins"] = out["n_obs"] / out["n_total_in_bins"]
    out = out.sort_values(["temp_bin", "mesh_id"]).reset_index(drop=True)

    out.to_csv(OUT_LEGACY_CSV, index=False)
    return out


def build_station_point_source() -> pd.DataFrame:
    panel = pd.read_parquet(PANEL_SUMMER, columns=["station", "uhi", "t_urban"]).copy()
    panel["temp_bin"] = panel["t_urban"].map(_bin_label)
    panel = panel.dropna(subset=["station", "temp_bin"])
    panel["station"] = panel["station"].astype(str)

    total_per_station = (
        panel.groupby("station", as_index=False).size().rename(columns={"size": "n_total_in_bins"})
    )
    agg = panel.groupby(["station", "temp_bin"], as_index=False).agg(
        uhi_mean=("uhi", "mean"),
        uhi_std=("uhi", "std"),
        n_obs=("uhi", "size"),
        t_urban_mean=("t_urban", "mean"),
    )

    used_stations = sorted(panel["station"].unique().tolist())
    station_xy = pd.read_csv(SUBSET_STATIONS, usecols=["station_en", "lat", "lon"]).rename(
        columns={"station_en": "station"}
    )
    station_xy["station"] = station_xy["station"].astype(str)
    station_xy = station_xy[station_xy["station"].isin(used_stations)].drop_duplicates("station")

    bins = pd.DataFrame({"temp_bin": [b[2] for b in TEMP_BINS]})
    full = _cross_join(station_xy, bins)

    out = full.merge(agg, on=["station", "temp_bin"], how="left")
    out = out.merge(total_per_station, on="station", how="left")
    out["n_obs"] = out["n_obs"].fillna(0).astype(int)
    out["share_in_station_bins"] = out["n_obs"] / out["n_total_in_bins"]
    out = out.sort_values(["temp_bin", "station"]).reset_index(drop=True)
    out.to_csv(OUT_POINTS_CSV, index=False)
    return out


def build_interpolated_source(mesh_df: pd.DataFrame) -> pd.DataFrame:
    lon_min, lon_max = mesh_df["lon"].min(), mesh_df["lon"].max()
    lat_min, lat_max = mesh_df["lat"].min(), mesh_df["lat"].max()
    lat_mid = 0.5 * (lat_min + lat_max)
    x_km = (lon_max - lon_min) * 111.32 * np.cos(np.deg2rad(lat_mid))
    y_km = (lat_max - lat_min) * 110.57

    # Keep interpolation grid close to geographic aspect ratio.
    long_side = 150
    if x_km >= y_km:
        nx = long_side
        ny = max(60, int(round(long_side * y_km / x_km)))
    else:
        ny = long_side
        nx = max(60, int(round(long_side * x_km / y_km)))

    gx = np.linspace(lon_min, lon_max, nx)
    gy = np.linspace(lat_min, lat_max, ny)
    xx, yy = np.meshgrid(gx, gy)

    rows = []
    eps = 1e-8
    for _, _, label in TEMP_BINS:
        sub = mesh_df[(mesh_df["temp_bin"] == label) & (mesh_df["n_obs"] > 0)][["lon", "lat", "uhi_mean"]].copy()
        px = sub["lon"].to_numpy(dtype=float)
        py = sub["lat"].to_numpy(dtype=float)
        pv = sub["uhi_mean"].to_numpy(dtype=float)

        num = np.zeros_like(xx, dtype=float)
        den = np.zeros_like(xx, dtype=float)
        for x0, y0, v0 in zip(px, py, pv):
            d2 = (xx - x0) ** 2 + (yy - y0) ** 2 + eps
            w = 1.0 / d2
            num += w * v0
            den += w
        zz = num / den

        rows.append(
            pd.DataFrame(
                {
                    "temp_bin": label,
                    "lon": xx.ravel(),
                    "lat": yy.ravel(),
                    "uhi_interp": zz.ravel(),
                }
            )
        )

    out = pd.concat(rows, ignore_index=True)
    out.to_csv(OUT_HEAT_CSV, index=False)
    return out


def _layout():
    width, height = 1900, 1200
    left, right = 90, 60
    top, bottom = 110, 170
    gap_x, gap_y = 60, 80
    panel_w = (width - left - right - gap_x) // 2
    panel_h = (height - top - bottom - gap_y) // 2
    pos = {
        "20-25C": (left, top),
        "25-30C": (left + panel_w + gap_x, top),
        "30-35C": (left, top + panel_h + gap_y),
        "35-40C": (left + panel_w + gap_x, top + panel_h + gap_y),
    }
    return width, height, panel_w, panel_h, pos, left, right


def _geo_panel_mapper(lon_min: float, lon_max: float, lat_min: float, lat_max: float, x0: int, y0: int, panel_w: int, panel_h: int):
    pad_x, pad_y = 20, 50
    inner_w = panel_w - 2 * pad_x
    inner_h = panel_h - 80
    lat_mid = 0.5 * (lat_min + lat_max)
    x_km_range = (lon_max - lon_min) * 111.32 * np.cos(np.deg2rad(lat_mid))
    y_km_range = (lat_max - lat_min) * 110.57
    scale = min(inner_w / x_km_range, inner_h / y_km_range)
    draw_w = x_km_range * scale
    draw_h = y_km_range * scale
    ox = x0 + pad_x + 0.5 * (inner_w - draw_w)
    oy = y0 + pad_y + 0.5 * (inner_h - draw_h)

    def map_xy(lon: float, lat: float) -> Tuple[float, float]:
        x_km = (lon - lon_min) * 111.32 * np.cos(np.deg2rad(lat_mid))
        y_km = (lat_max - lat) * 110.57
        return ox + x_km * scale, oy + y_km * scale

    return map_xy, (ox, oy, draw_w, draw_h)


def _draw_common_frame(img: Image.Image, title: str, vmax: float):
    draw = ImageDraw.Draw(img)
    font_title = _safe_font(44)
    font_tick = _safe_font(18)
    font_note = _safe_font(22)
    width, height, _, _, _, left, right = _layout()

    tw = draw.textlength(title, font=font_title)
    draw.text(((width - tw) / 2, 24), title, fill=(20, 20, 20), font=font_title)

    cb_x0, cb_y0 = left + 120, height - 95
    cb_w, cb_h = width - left - right - 240, 24
    for i in range(cb_w):
        frac = i / (cb_w - 1)
        val = -vmax + 2 * vmax * frac
        c = _diverging_color(val, vmax)
        draw.line([(cb_x0 + i, cb_y0), (cb_x0 + i, cb_y0 + cb_h)], fill=c, width=1)
    draw.rectangle([cb_x0, cb_y0, cb_x0 + cb_w, cb_y0 + cb_h], outline=(40, 40, 40), width=1)
    draw.text((cb_x0 - 90, cb_y0 - 3), f"{-vmax:.2f}", fill=(30, 30, 30), font=font_tick)
    draw.text((cb_x0 + cb_w + 10, cb_y0 - 3), f"{vmax:.2f}", fill=(30, 30, 30), font=font_tick)
    cbt = "Mean UHI within bin (degC)"
    ctw = draw.textlength(cbt, font=font_note)
    draw.text((cb_x0 + (cb_w - ctw) / 2, cb_y0 - 34), cbt, fill=(20, 20, 20), font=font_note)

    note = "Binning variable: urban absolute temperature (30-min). UHI baseline: q25 suburban reference."
    draw.text((left, height - 48), note, fill=(80, 80, 80), font=font_tick)


def draw_points_figure(station_df: pd.DataFrame, mesh_df: pd.DataFrame, out_png: Path) -> None:
    width, height, panel_w, panel_h, pos, _, _ = _layout()
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    font_sub = _safe_font(30)
    font_tick = _safe_font(18)

    lon_min, lon_max = mesh_df["lon"].min(), mesh_df["lon"].max()
    lat_min, lat_max = mesh_df["lat"].min(), mesh_df["lat"].max()

    obs_df = station_df[station_df["n_obs"] > 0]
    vmax = max(abs(obs_df["uhi_mean"].min()), abs(obs_df["uhi_mean"].max()))
    if not vmax:
        vmax = 1.0

    for label, (x0, y0) in pos.items():
        sub = station_df[station_df["temp_bin"] == label].copy()
        draw.rectangle([x0, y0, x0 + panel_w, y0 + panel_h], outline=(40, 40, 40), width=2)
        htxt = f"{label}  (stations={int((sub['n_obs']>0).sum())}, obs={int(sub['n_obs'].sum()):,})"
        draw.text((x0 + 16, y0 + 12), htxt, fill=(20, 20, 20), font=font_sub)

        map_xy, _ = _geo_panel_mapper(lon_min, lon_max, lat_min, lat_max, x0, y0, panel_w, panel_h)
        # one station, one point
        for _, r in sub.drop_duplicates("station").iterrows():
            px, py = map_xy(float(r["lon"]), float(r["lat"]))
            if int(r["n_obs"]) <= 0 or pd.isna(r["uhi_mean"]):
                color = (210, 210, 210)
            else:
                color = _diverging_color(float(r["uhi_mean"]), vmax)
            rr = 5
            draw.ellipse([px - rr, py - rr, px + rr, py + rr], fill=color, outline=(70, 70, 70))

        draw.text((x0 + 18, y0 + panel_h - 24), f"Lon {lon_min:.2f} to {lon_max:.2f}", fill=(80, 80, 80), font=font_tick)
        draw.text((x0 + panel_w - 170, y0 + panel_h - 24), f"Lat {lat_min:.2f}-{lat_max:.2f}", fill=(80, 80, 80), font=font_tick)

    _draw_common_frame(img, "Method Figure: Spatial UHI by Temperature Bin (Point version: one station one point)", vmax)
    img.save(out_png)


def draw_heatmap_figure(heat_df: pd.DataFrame, mesh_df: pd.DataFrame, out_png: Path) -> None:
    width, height, panel_w, panel_h, pos, _, _ = _layout()
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    font_sub = _safe_font(30)
    font_tick = _safe_font(18)

    lon_min, lon_max = mesh_df["lon"].min(), mesh_df["lon"].max()
    lat_min, lat_max = mesh_df["lat"].min(), mesh_df["lat"].max()

    obs_df = mesh_df[mesh_df["n_obs"] > 0]
    vmax = max(abs(obs_df["uhi_mean"].min()), abs(obs_df["uhi_mean"].max()))
    if not vmax:
        vmax = 1.0

    for label, (x0, y0) in pos.items():
        sub_h = heat_df[heat_df["temp_bin"] == label].copy()
        sub_m = mesh_df[mesh_df["temp_bin"] == label].copy()
        draw.rectangle([x0, y0, x0 + panel_w, y0 + panel_h], outline=(40, 40, 40), width=2)
        htxt = f"{label}  (mesh={int((sub_m['n_obs']>0).sum())}, obs={int(sub_m['n_obs'].sum()):,})"
        draw.text((x0 + 16, y0 + 12), htxt, fill=(20, 20, 20), font=font_sub)

        lon_vals = np.sort(sub_h["lon"].unique())
        lat_vals = np.sort(sub_h["lat"].unique())[::-1]
        lon_idx = {v: i for i, v in enumerate(lon_vals)}
        lat_idx = {v: i for i, v in enumerate(lat_vals)}
        mat = np.full((len(lat_vals), len(lon_vals)), np.nan, dtype=float)
        for _, r in sub_h.iterrows():
            i = lat_idx[float(r["lat"])]
            j = lon_idx[float(r["lon"])]
            mat[i, j] = float(r["uhi_interp"])

        rgb = _diverging_rgb_array(mat, vmax)
        mini = Image.fromarray(rgb, mode="RGB")
        mini = mini.transpose(Image.Transpose.FLIP_TOP_BOTTOM)

        _, (ox, oy, draw_w, draw_h) = _geo_panel_mapper(lon_min, lon_max, lat_min, lat_max, x0, y0, panel_w, panel_h)
        mini = mini.resize((int(round(draw_w)), int(round(draw_h))), resample=Image.Resampling.BILINEAR)
        img.paste(mini, (int(round(ox)), int(round(oy))))

        draw.rectangle(
            [int(round(ox)), int(round(oy)), int(round(ox + draw_w)), int(round(oy + draw_h))],
            outline=(140, 140, 140),
            width=1,
        )
        draw.text((x0 + 18, y0 + panel_h - 24), f"Lon {lon_min:.2f} to {lon_max:.2f}", fill=(80, 80, 80), font=font_tick)
        draw.text((x0 + panel_w - 170, y0 + panel_h - 24), f"Lat {lat_min:.2f}-{lat_max:.2f}", fill=(80, 80, 80), font=font_tick)

    _draw_common_frame(img, "Method Figure: Spatial UHI by Temperature Bin (Interpolated heatmap)", vmax)
    img.save(out_png)


def split_mesh_csv_for_qgis(mesh_df: pd.DataFrame) -> None:
    mapping = {
        "20-25C": "method_uhi_spatial_bin_20_25_summer.csv",
        "25-30C": "method_uhi_spatial_bin_25_30_summer.csv",
        "30-35C": "method_uhi_spatial_bin_30_35_summer.csv",
        "35-40C": "method_uhi_spatial_bin_35_40_summer.csv",
    }
    cols = [
        "mesh_id",
        "temp_bin",
        "lat",
        "lon",
        "pref_name",
        "dist_station_km",
        "uhi_mean",
        "uhi_std",
        "t_urban_mean",
        "n_obs",
        "n_total_in_bins",
        "share_in_mesh_bins",
    ]
    for k, fn in mapping.items():
        sub = mesh_df[mesh_df["temp_bin"] == k].copy()
        sub[cols].sort_values("mesh_id").to_csv(Path("Paper") / fn, index=False)


def main() -> None:
    mesh_df = build_mesh_source()
    station_df = build_station_point_source()
    heat_df = build_interpolated_source(mesh_df)
    split_mesh_csv_for_qgis(mesh_df)

    draw_points_figure(station_df, mesh_df, OUT_POINTS_PNG)
    draw_heatmap_figure(heat_df, mesh_df, OUT_HEAT_PNG)
    # Legacy output points to heatmap version
    draw_heatmap_figure(heat_df, mesh_df, OUT_LEGACY_PNG)

    print(f"saved: {OUT_POINTS_CSV}")
    print(f"saved: {OUT_POINTS_PNG}")
    print(f"saved: {OUT_HEAT_CSV}")
    print(f"saved: {OUT_HEAT_PNG}")
    print(f"saved (legacy): {OUT_LEGACY_CSV}")
    print(f"saved (legacy): {OUT_LEGACY_PNG}")


if __name__ == "__main__":
    main()
