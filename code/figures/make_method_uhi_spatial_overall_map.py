from __future__ import annotations

from pathlib import Path
from typing import Tuple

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

OUT_PNG = Path("Paper/method_uhi_spatial_overall_summer.png")
OUT_CSV = Path("Paper/method_uhi_spatial_overall_summer.csv")
OUT_HEAT_PNG = Path("Paper/method_uhi_spatial_overall_summer_heatmap.png")
OUT_HEAT_CSV = Path("Paper/method_uhi_spatial_overall_summer_heatmap.csv")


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


def _build_station_overall() -> pd.DataFrame:
    panel = pd.read_parquet(PANEL_SUMMER, columns=["station", "uhi"]).copy()
    panel = panel.dropna(subset=["station"])
    panel["station"] = panel["station"].astype(str)

    agg = panel.groupby("station", as_index=False).agg(
        uhi_mean=("uhi", "mean"),
        uhi_std=("uhi", "std"),
        n_obs=("uhi", "size"),
    )

    station_xy = pd.read_csv(SUBSET_STATIONS, usecols=["station_en", "lat", "lon"]).rename(
        columns={"station_en": "station"}
    )
    station_xy["station"] = station_xy["station"].astype(str)

    out = station_xy.merge(agg, on="station", how="left")
    out["n_obs"] = out["n_obs"].fillna(0).astype(int)
    out = out[out["n_obs"] > 0].sort_values("station").reset_index(drop=True)
    out.to_csv(OUT_CSV, index=False)
    return out


def _extent_from_grid() -> Tuple[float, float, float, float]:
    grid = pd.read_parquet(SUBSET_GRID, columns=["lat", "lon"])
    return (
        float(grid["lon"].min()),
        float(grid["lon"].max()),
        float(grid["lat"].min()),
        float(grid["lat"].max()),
    )


def _geo_mapper(
    lon_min: float,
    lon_max: float,
    lat_min: float,
    lat_max: float,
    x0: int,
    y0: int,
    panel_w: int,
    panel_h: int,
):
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


def _build_heat_surface(
    station_df: pd.DataFrame,
    lon_min: float,
    lon_max: float,
    lat_min: float,
    lat_max: float,
) -> pd.DataFrame:
    lat_mid = 0.5 * (lat_min + lat_max)
    x_km_range = (lon_max - lon_min) * 111.32 * np.cos(np.deg2rad(lat_mid))
    y_km_range = (lat_max - lat_min) * 110.57
    long_side = 320
    if x_km_range >= y_km_range:
        nx = long_side
        ny = max(120, int(round(long_side * y_km_range / x_km_range)))
    else:
        ny = long_side
        nx = max(120, int(round(long_side * x_km_range / y_km_range)))

    gx = np.linspace(lon_min, lon_max, nx)
    gy = np.linspace(lat_min, lat_max, ny)
    xx, yy = np.meshgrid(gx, gy)

    px = station_df["lon"].to_numpy(dtype=float)
    py = station_df["lat"].to_numpy(dtype=float)
    pv = station_df["uhi_mean"].to_numpy(dtype=float)

    x_scale = 111.32 * np.cos(np.deg2rad(lat_mid))
    y_scale = 110.57
    eps = 1e-9

    num = np.zeros_like(xx, dtype=float)
    den = np.zeros_like(xx, dtype=float)
    dmin2 = np.full_like(xx, np.inf, dtype=float)
    for x0, y0, v0 in zip(px, py, pv):
        d2 = ((xx - x0) * x_scale) ** 2 + ((yy - y0) * y_scale) ** 2 + eps
        w = 1.0 / d2
        num += w * v0
        den += w
        dmin2 = np.minimum(dmin2, d2)

    zz = num / den
    dmin_km = np.sqrt(dmin2)
    # Keep map within reasonable station-support radius.
    in_domain = dmin_km <= 35.0

    out = pd.DataFrame(
        {
            "lon": xx.ravel(),
            "lat": yy.ravel(),
            "uhi_interp": zz.ravel(),
            "dist_to_nearest_station_km": dmin_km.ravel(),
            "in_domain": in_domain.astype(int).ravel(),
        }
    )
    out.to_csv(OUT_HEAT_CSV, index=False)
    return out


def _draw_colorbar(draw: ImageDraw.ImageDraw, width: int, height: int, vmax: float):
    font_tick = _safe_font(18)
    font_note = _safe_font(22)
    left, right = 90, 60
    cb_x0, cb_y0 = left + 120, height - 95
    cb_w, cb_h = width - left - right - 240, 24
    for i in range(cb_w):
        frac = i / max(1, cb_w - 1)
        val = -vmax + 2 * vmax * frac
        c = _diverging_color(val, vmax)
        draw.line([(cb_x0 + i, cb_y0), (cb_x0 + i, cb_y0 + cb_h)], fill=c, width=1)
    draw.rectangle([cb_x0, cb_y0, cb_x0 + cb_w, cb_y0 + cb_h], outline=(40, 40, 40), width=1)
    draw.text((cb_x0 - 90, cb_y0 - 3), f"{-vmax:.2f}", fill=(30, 30, 30), font=font_tick)
    draw.text((cb_x0 + cb_w + 10, cb_y0 - 3), f"{vmax:.2f}", fill=(30, 30, 30), font=font_tick)
    title = "Mean UHI (degC)"
    tw = draw.textlength(title, font=font_note)
    draw.text((cb_x0 + (cb_w - tw) / 2, cb_y0 - 34), title, fill=(20, 20, 20), font=font_note)


def _draw_point_figure(station_df: pd.DataFrame) -> None:
    width, height = 1900, 840
    left, right = 90, 60
    top, bottom = 110, 170
    panel_w = width - left - right
    panel_h = height - top - bottom

    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    font_title = _safe_font(44)
    font_sub = _safe_font(30)
    font_tick = _safe_font(18)

    lon_min, lon_max, lat_min, lat_max = _extent_from_grid()
    obs = station_df.copy()
    vmax = max(abs(float(obs["uhi_mean"].min())), abs(float(obs["uhi_mean"].max())))
    if vmax <= 0:
        vmax = 1.0

    x0, y0 = left, top
    draw.rectangle([x0, y0, x0 + panel_w, y0 + panel_h], outline=(40, 40, 40), width=2)
    sub = f"Overall  (stations={len(obs)}, obs={int(obs['n_obs'].sum()):,})"
    draw.text((x0 + 16, y0 + 12), sub, fill=(20, 20, 20), font=font_sub)

    map_xy, _ = _geo_mapper(lon_min, lon_max, lat_min, lat_max, x0, y0, panel_w, panel_h)
    for _, r in obs.iterrows():
        px, py = map_xy(float(r["lon"]), float(r["lat"]))
        color = _diverging_color(float(r["uhi_mean"]), vmax)
        rr = 6
        draw.ellipse([px - rr, py - rr, px + rr, py + rr], fill=color, outline=(70, 70, 70))

    draw.text((x0 + 18, y0 + panel_h - 24), f"Lon {lon_min:.2f} to {lon_max:.2f}", fill=(80, 80, 80), font=font_tick)
    draw.text((x0 + panel_w - 170, y0 + panel_h - 24), f"Lat {lat_min:.2f}-{lat_max:.2f}", fill=(80, 80, 80), font=font_tick)

    title = "Method Figure: Overall Spatial UHI (Point version, no temperature bins)"
    tw = draw.textlength(title, font=font_title)
    draw.text(((width - tw) / 2, 24), title, fill=(20, 20, 20), font=font_title)

    _draw_colorbar(draw, width, height, vmax)
    note = "UHI baseline: q25 suburban reference. One point per station. Geographic scale is equal in lon/lat."
    draw.text((left, height - 48), note, fill=(80, 80, 80), font=font_tick)

    img.save(OUT_PNG)


def _draw_heatmap_figure(station_df: pd.DataFrame, heat_df: pd.DataFrame) -> None:
    width, height = 1900, 840
    left, right = 90, 60
    top, bottom = 110, 170
    panel_w = width - left - right
    panel_h = height - top - bottom

    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    font_title = _safe_font(44)
    font_sub = _safe_font(30)
    font_tick = _safe_font(18)

    lon_min, lon_max, lat_min, lat_max = _extent_from_grid()
    vmax = max(abs(float(station_df["uhi_mean"].min())), abs(float(station_df["uhi_mean"].max())))
    if vmax <= 0:
        vmax = 1.0

    x0, y0 = left, top
    draw.rectangle([x0, y0, x0 + panel_w, y0 + panel_h], outline=(40, 40, 40), width=2)
    sub = f"Overall  (stations={len(station_df)}, obs={int(station_df['n_obs'].sum()):,})"
    draw.text((x0 + 16, y0 + 12), sub, fill=(20, 20, 20), font=font_sub)

    lon_vals = np.sort(heat_df["lon"].unique())
    lat_vals = np.sort(heat_df["lat"].unique())[::-1]
    lon_idx = {v: i for i, v in enumerate(lon_vals)}
    lat_idx = {v: i for i, v in enumerate(lat_vals)}
    mat = np.full((len(lat_vals), len(lon_vals)), np.nan, dtype=float)
    msk = np.zeros_like(mat, dtype=bool)
    for _, r in heat_df.iterrows():
        i = lat_idx[float(r["lat"])]
        j = lon_idx[float(r["lon"])]
        mat[i, j] = float(r["uhi_interp"])
        msk[i, j] = int(r["in_domain"]) == 1

    rgb = _diverging_rgb_array(mat, vmax)
    alpha = np.where(msk, 255, 0).astype(np.uint8)
    rgba = np.dstack([rgb, alpha])
    mini = Image.fromarray(rgba, mode="RGBA")

    _, (ox, oy, draw_w, draw_h) = _geo_mapper(lon_min, lon_max, lat_min, lat_max, x0, y0, panel_w, panel_h)
    mini = mini.resize((int(round(draw_w)), int(round(draw_h))), resample=Image.Resampling.BILINEAR)
    img.paste(mini.convert("RGB"), (int(round(ox)), int(round(oy))), mini)

    draw.rectangle(
        [int(round(ox)), int(round(oy)), int(round(ox + draw_w)), int(round(oy + draw_h))],
        outline=(140, 140, 140),
        width=1,
    )

    draw.text((x0 + 18, y0 + panel_h - 24), f"Lon {lon_min:.2f} to {lon_max:.2f}", fill=(80, 80, 80), font=font_tick)
    draw.text((x0 + panel_w - 170, y0 + panel_h - 24), f"Lat {lat_min:.2f}-{lat_max:.2f}", fill=(80, 80, 80), font=font_tick)

    title = "Method Figure: Overall Spatial UHI (Heatmap version, no temperature bins)"
    tw = draw.textlength(title, font=font_title)
    draw.text(((width - tw) / 2, 24), title, fill=(20, 20, 20), font=font_title)

    _draw_colorbar(draw, width, height, vmax)
    note = "UHI baseline: q25 suburban reference. IDW interpolation from station-level mean UHI. Geographic scale is equal in lon/lat."
    draw.text((left, height - 48), note, fill=(80, 80, 80), font=font_tick)

    img.save(OUT_HEAT_PNG)


def main() -> None:
    station_df = _build_station_overall()
    lon_min, lon_max, lat_min, lat_max = _extent_from_grid()
    heat_df = _build_heat_surface(station_df, lon_min, lon_max, lat_min, lat_max)
    _draw_point_figure(station_df)
    _draw_heatmap_figure(station_df, heat_df)
    print(f"saved: {OUT_PNG}")
    print(f"saved: {OUT_CSV}")
    print(f"saved: {OUT_HEAT_PNG}")
    print(f"saved: {OUT_HEAT_CSV}")


if __name__ == "__main__":
    main()
