from __future__ import annotations

import glob
import math
import os
import re
from pathlib import Path
from typing import Dict, List, Tuple
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import geopandas as gpd
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


RUN_ROOT = Path(
    "outputs/"
    "s20240701000000_20240831233000_w20240101000000_20240228233000_"
    "r1km_tp0p5_pb0p6_alt50_tpa0p45_pba0p55_alta30_freq30min_missdrop"
)
PANEL_SUMMER = RUN_ROOT / "summer_20240701_20240831/analysis_panel_summer.parquet"
STATION_CSV = RUN_ROOT / "subset/mainland_stations.csv"
STATION_INFO_DOCX = Path("Paper/气象站_站点信息.docx")
LANDUSE_DIR = Path("Landuse_Kanto")

OUT_STATION = Path("Paper/si_landuse_station1km_by_station.csv")
OUT_SUMMARY = Path("Paper/si_landuse_station1km_summary_metrics.csv")
OUT_CLASSDICT = Path("Paper/si_landuse_l03_class_dict.csv")
OUT_FIG_OVERVIEW = Path("Paper/si_landuse_station1km_overview.png")
OUT_FIG_HEAT = Path("Paper/si_landuse_station1km_heatmap.png")
OUT_FIG_OVERVIEW_CSV = Path("Paper/si_landuse_station1km_overview.csv")
OUT_FIG_HEAT_CSV = Path("Paper/si_landuse_station1km_heatmap.csv")
OUT_RAIN_MAP = Path("Paper/si_landuse_station_rain_type_mapping.csv")

LANDUSE_COLS = [
    "田",
    "他農用地",
    "森林",
    "荒地",
    "建物用地",
    "道路",
    "鉄道",
    "他用地",
    "河川湖沼",
    "海浜",
    "海水域",
    "ゴルフ場",
]

CLASS_DESC = {
    "田": "rice paddy",
    "他農用地": "other agricultural land",
    "森林": "forest",
    "荒地": "wasteland",
    "建物用地": "building land",
    "道路": "road",
    "鉄道": "railway",
    "他用地": "other land",
    "河川湖沼": "river/lake",
    "海浜": "beach",
    "海水域": "sea water",
    "ゴルフ場": "golf course",
}

CLASS_LABEL_EN = {
    "田": "paddy",
    "他農用地": "other agri",
    "森林": "forest",
    "荒地": "wasteland",
    "建物用地": "building",
    "道路": "road",
    "鉄道": "rail",
    "他用地": "other built",
    "河川湖沼": "river/lake",
    "海浜": "beach",
    "海水域": "sea",
    "ゴルフ場": "golf",
}

RAIN_NAME_MAP_JP2EN = {
    "鴻巣": "Konosu",
    "ときがわ": "Tokigawa",
    "旭": "Asahi",
    "鋸南": "Kyonan",
    "船橋": "Funabashi",
    "小沢": "Ozawa",
    "相模湖": "Sagamiko",
    "相模原中央": "Sagamihara Chuo",
    "丹沢湖": "Tanzawako",
    "平塚": "Hiratsuka",
}


def _dm_to_deg(text: str) -> float | None:
    s = str(text).strip().replace("’", "'").replace("′", "'")
    m = re.match(r"(\d+)°([0-9.]+)'", s)
    if not m:
        return None
    deg = float(m.group(1))
    minutes = float(m.group(2))
    return deg + minutes / 60.0


def load_rain_only_stations_from_docx(stations_df: pd.DataFrame, max_deg_dist: float = 0.07) -> tuple[set[str], pd.DataFrame]:
    if not STATION_INFO_DOCX.exists():
        return set(), pd.DataFrame(columns=["name_jp", "lat_deg", "lon_deg", "matched_station_en", "dist_deg"])

    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}

    def cell_text(tc) -> str:
        t = [x.text for x in tc.findall(".//w:t", ns) if x.text]
        return "".join(t).strip()

    with ZipFile(STATION_INFO_DOCX) as z:
        root = ET.fromstring(z.read("word/document.xml"))

    tables = root.findall(".//w:tbl", ns)
    if len(tables) <= 1:
        return set(), pd.DataFrame(columns=["name_jp", "lat_deg", "lon_deg", "matched_station_en", "dist_deg"])

    rain_rows = []
    for tbl in tables[1:]:
        trs = tbl.findall("./w:tr", ns)
        if len(trs) < 2:
            continue
        header = [cell_text(tc) for tc in trs[0].findall("./w:tc", ns)]
        for tr in trs[1:]:
            vals = [cell_text(tc) for tc in tr.findall("./w:tc", ns)]
            if len(vals) < len(header):
                continue
            rec = dict(zip(header, vals))
            if rec.get("種類") != "雨":
                continue
            lat_deg = _dm_to_deg(rec.get("緯度", ""))
            lon_deg = _dm_to_deg(rec.get("経度", ""))
            if lat_deg is None or lon_deg is None:
                continue
            rain_rows.append(
                {
                    "name_jp": rec.get("観測所名", ""),
                    "lat_deg": lat_deg,
                    "lon_deg": lon_deg,
                }
            )

    rain_df = pd.DataFrame(rain_rows)
    if rain_df.empty:
        return set(), pd.DataFrame(columns=["name_jp", "lat_deg", "lon_deg", "matched_station_en", "dist_deg"])

    matched = []
    keep = set()
    station_set = set(stations_df["station_en"].astype(str).tolist())
    for _, r in rain_df.iterrows():
        name_jp = str(r["name_jp"])
        station_by_name = RAIN_NAME_MAP_JP2EN.get(name_jp)
        if station_by_name in station_set:
            station_en = station_by_name
            drow = stations_df.loc[stations_df["station_en"] == station_en].iloc[0]
            dmin = float(np.sqrt((float(drow["lat"]) - float(r["lat_deg"])) ** 2 + (float(drow["lon"]) - float(r["lon_deg"])) ** 2))
            accepted = True
        else:
            d = np.sqrt((stations_df["lat"] - float(r["lat_deg"])) ** 2 + (stations_df["lon"] - float(r["lon_deg"])) ** 2)
            j = d.idxmin()
            dmin = float(d.min())
            station_en = str(stations_df.loc[j, "station_en"])
            accepted = bool(dmin <= max_deg_dist)
        if accepted:
            keep.add(station_en)
        matched.append(
            {
                "name_jp": name_jp,
                "lat_deg": float(r["lat_deg"]),
                "lon_deg": float(r["lon_deg"]),
                "matched_station_en": station_en,
                "dist_deg": dmin,
                "accepted": accepted,
            }
        )
    return keep, pd.DataFrame(matched)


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


def load_landuse() -> gpd.GeoDataFrame:
    parts = []
    zips = sorted(glob.glob(str(LANDUSE_DIR / "*.zip")))
    if not zips:
        raise FileNotFoundError(f"No L03 zip files found in {LANDUSE_DIR}")
    for z in zips:
        base = os.path.basename(z)
        shp = base.replace("-jgd2011_GML.zip", ".shp")
        path = "zip://" + z + "!" + shp
        g = gpd.read_file(path, columns=["メッシュ"] + LANDUSE_COLS + ["範囲外", "geometry"])
        parts.append(g)
    land = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=parts[0].crs)
    land["メッシュ"] = land["メッシュ"].astype(str)
    for c in LANDUSE_COLS + ["範囲外"]:
        land[c] = pd.to_numeric(land[c], errors="coerce").fillna(0.0)
    return land


def load_stations() -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    st = pd.read_csv(STATION_CSV)
    used = (
        pd.read_parquet(PANEL_SUMMER, columns=["station"])
        .dropna()["station"]
        .astype(str)
        .unique()
        .tolist()
    )
    st["in_analysis_panel_raw"] = st["station_en"].astype(str).isin(used)
    rain_only_en, rain_map = load_rain_only_stations_from_docx(st)
    st["is_rain_only"] = st["station_en"].astype(str).isin(rain_only_en)
    # SI land-use heterogeneity uses stations with temperature-capable instruments only.
    st["in_analysis_panel"] = st["in_analysis_panel_raw"] & (~st["is_rain_only"])
    st["rain_map_note"] = ""
    if not rain_map.empty:
        unmatched = rain_map[~rain_map["accepted"]]
        if len(unmatched) > 0:
            st["rain_map_note"] = "docx rain rows with no close mainland match exist"
    g = gpd.GeoDataFrame(
        st,
        geometry=gpd.points_from_xy(st["lon"], st["lat"]),
        crs="EPSG:4326",
    )
    return g, rain_map


def compute_station_buffer_landuse(land: gpd.GeoDataFrame, stations: gpd.GeoDataFrame) -> pd.DataFrame:
    # Landuse data is EPSG:6668 (JGD2011 geographic), project to UTM 54N for 1km metric buffer.
    land_m = land.to_crs("EPSG:32654")
    st_m = stations.to_crs("EPSG:32654")
    sidx = land_m.sindex

    rows = []
    circle_area = math.pi * 1000 * 1000

    for idx, row in st_m.iterrows():
        circle = row.geometry.buffer(1000.0)
        cand_idx = list(sidx.intersection(circle.bounds))
        cand = land_m.iloc[cand_idx]
        cand = cand[cand.intersects(circle)]

        rec = {
            "station_en": str(row["station_en"]),
            "lat": float(stations.loc[idx, "lat"]),
            "lon": float(stations.loc[idx, "lon"]),
            "in_analysis_panel": bool(stations.loc[idx, "in_analysis_panel"]),
            "in_analysis_panel_raw": bool(stations.loc[idx, "in_analysis_panel_raw"]) if "in_analysis_panel_raw" in stations.columns else np.nan,
            "is_rain_only": bool(stations.loc[idx, "is_rain_only"]) if "is_rain_only" in stations.columns else np.nan,
            "circle_area_m2": circle_area,
        }

        if cand.empty:
            for c in LANDUSE_COLS:
                rec[c + "_m2"] = 0.0
            rec["landuse_area_m2"] = 0.0
            rec["coverage_ratio"] = 0.0
            rows.append(rec)
            continue

        inter_area = cand.geometry.intersection(circle).area.values
        mesh_area = cand.geometry.area.values
        ratio = np.divide(inter_area, mesh_area, out=np.zeros_like(inter_area), where=mesh_area > 0)

        total_landuse = 0.0
        for c in LANDUSE_COLS:
            area = float(np.nansum(cand[c].to_numpy(dtype=float) * ratio))
            rec[c + "_m2"] = area
            total_landuse += area

        rec["landuse_area_m2"] = total_landuse
        rec["coverage_ratio"] = total_landuse / circle_area if circle_area > 0 else np.nan
        rows.append(rec)

    out = pd.DataFrame(rows)

    # Class shares over the 12 land-use classes.
    denom = out["landuse_area_m2"].replace(0, np.nan)
    for c in LANDUSE_COLS:
        out[c + "_share"] = out[c + "_m2"] / denom

    # Macro groups
    out["urban_hard_m2"] = out["建物用地_m2"] + out["道路_m2"] + out["鉄道_m2"] + out["他用地_m2"]
    out["green_agri_m2"] = out["田_m2"] + out["他農用地_m2"] + out["森林_m2"] + out["荒地_m2"]
    out["water_coast_m2"] = out["河川湖沼_m2"] + out["海浜_m2"] + out["海水域_m2"]
    out["golf_m2"] = out["ゴルフ場_m2"]
    out["other_residual_m2"] = (out["landuse_area_m2"] - out["urban_hard_m2"] - out["green_agri_m2"] - out["water_coast_m2"] - out["golf_m2"]).clip(lower=0)

    for c in ["urban_hard", "green_agri", "water_coast", "golf", "other_residual"]:
        out[c + "_share"] = out[c + "_m2"] / denom

    # Dominant macro class
    macro_cols = ["urban_hard_share", "green_agri_share", "water_coast_share", "golf_share"]
    out["dominant_macro"] = out[macro_cols].fillna(-1.0).idxmax(axis=1)
    out.loc[out["landuse_area_m2"] <= 0, "dominant_macro"] = "NA"
    return out


def summarize_metrics(st: pd.DataFrame) -> pd.DataFrame:
    valid = st[st["landuse_area_m2"] > 0].copy()
    panel = valid[valid["in_analysis_panel"]].copy()
    rain_in_panel = int(st["in_analysis_panel_raw"].sum() - st["in_analysis_panel"].sum()) if "in_analysis_panel_raw" in st.columns else np.nan

    # Cosine similarity on 12-class shares among analysis stations.
    X = panel[[c + "_share" for c in LANDUSE_COLS]].fillna(0).to_numpy(dtype=float)
    if len(X) >= 2:
        norm = np.linalg.norm(X, axis=1, keepdims=True)
        Xn = np.divide(X, norm, out=np.zeros_like(X), where=norm > 0)
        sim = Xn @ Xn.T
        tri = np.triu_indices_from(sim, k=1)
        cos_mean = float(np.mean(sim[tri]))
        cos_p10 = float(np.percentile(sim[tri], 10))
        cos_p90 = float(np.percentile(sim[tri], 90))
    else:
        cos_mean = np.nan
        cos_p10 = np.nan
        cos_p90 = np.nan

    # Coefficient of variation for each class share (analysis stations).
    cv_rows = []
    for c in LANDUSE_COLS:
        arr = panel[c + "_share"].fillna(0).to_numpy(dtype=float)
        m = float(arr.mean()) if len(arr) else np.nan
        sd = float(arr.std(ddof=0)) if len(arr) else np.nan
        cv = sd / m if (m is not None and m > 0) else np.nan
        cv_rows.append((c, m, sd, cv))
    cv_df = pd.DataFrame(cv_rows, columns=["class_jp", "mean_share", "sd_share", "cv_share"])

    macro = panel[["urban_hard_share", "green_agri_share", "water_coast_share", "golf_share"]]
    dominant_share = macro.max(axis=1)
    dominant = panel["dominant_macro"].value_counts()

    summary_rows = [
        ("n_station_total", len(st)),
        ("n_station_rain_only", int(st["is_rain_only"].sum()) if "is_rain_only" in st.columns else np.nan),
        ("n_station_valid_landuse", len(valid)),
        ("n_station_in_analysis_panel_raw", int(st["in_analysis_panel_raw"].sum()) if "in_analysis_panel_raw" in st.columns else np.nan),
        ("n_station_in_analysis_panel", int(st["in_analysis_panel"].sum())),
        ("n_station_rain_only_excluded_from_panel", rain_in_panel),
        ("n_station_panel_valid_landuse", len(panel)),
        ("coverage_ratio_mean_valid", float(valid["coverage_ratio"].mean())),
        ("coverage_ratio_min_valid", float(valid["coverage_ratio"].min())),
        ("coverage_ratio_max_valid", float(valid["coverage_ratio"].max())),
        ("cosine_similarity_mean_panel", cos_mean),
        ("cosine_similarity_p10_panel", cos_p10),
        ("cosine_similarity_p90_panel", cos_p90),
        ("macro_urban_hard_mean_panel", float(macro["urban_hard_share"].mean())),
        ("macro_green_agri_mean_panel", float(macro["green_agri_share"].mean())),
        ("macro_water_coast_mean_panel", float(macro["water_coast_share"].mean())),
        ("macro_golf_mean_panel", float(macro["golf_share"].mean())),
        ("dominant_macro_share_median_panel", float(dominant_share.median())),
        ("dominant_macro_share_mean_panel", float(dominant_share.mean())),
        ("dominant_macro_count_urban_hard", int(dominant.get("urban_hard_share", 0))),
        ("dominant_macro_count_green_agri", int(dominant.get("green_agri_share", 0))),
        ("dominant_macro_count_water_coast", int(dominant.get("water_coast_share", 0))),
        ("dominant_macro_count_golf", int(dominant.get("golf_share", 0))),
    ]
    summary = pd.DataFrame(summary_rows, columns=["metric", "value"])

    # Append top/low CV classes.
    cv_sorted_hi = cv_df.sort_values("cv_share", ascending=False).head(3)
    cv_sorted_lo = cv_df.sort_values("cv_share", ascending=True).head(3)
    for i, r in cv_sorted_hi.reset_index(drop=True).iterrows():
        summary.loc[len(summary)] = [f"cv_high_{i+1}_class", r["class_jp"]]
        summary.loc[len(summary)] = [f"cv_high_{i+1}_value", r["cv_share"]]
    for i, r in cv_sorted_lo.reset_index(drop=True).iterrows():
        summary.loc[len(summary)] = [f"cv_low_{i+1}_class", r["class_jp"]]
        summary.loc[len(summary)] = [f"cv_low_{i+1}_value", r["cv_share"]]

    return summary


def _rgb_interp(c1: Tuple[int, int, int], c2: Tuple[int, int, int], t: float) -> Tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return (
        int(round(c1[0] + (c2[0] - c1[0]) * t)),
        int(round(c1[1] + (c2[1] - c1[1]) * t)),
        int(round(c1[2] + (c2[2] - c1[2]) * t)),
    )


def draw_overview(st: pd.DataFrame, summary: pd.DataFrame, out_png: Path) -> None:
    df = st[(st["in_analysis_panel"]) & (st["landuse_area_m2"] > 0)].copy()
    df = df.sort_values("urban_hard_share", ascending=False).reset_index(drop=True)
    # Plot with 4 macro classes: urban-hard, green-agri(+golf), water-coast, residual.
    df["green_agri_plus_golf_share"] = df["green_agri_share"].fillna(0.0) + df["golf_share"].fillna(0.0)

    width, height = 2200, 1450
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    f_title = _safe_font(44)
    f_sub = _safe_font(28)
    f_txt = _safe_font(20)
    f_small = _safe_font(16)

    title = "SI Figure: Land-use composition within 1-km radius of mainland stations (L03-2021)"
    draw.text((70, 24), title, fill=(20, 20, 20), font=f_title)

    # Panel A: stacked bars
    x0, y0 = 70, 110
    pw, ph = 1330, 1220
    draw.rectangle([x0, y0, x0 + pw, y0 + ph], outline=(40, 40, 40), width=2)
    draw.text((x0 + 16, y0 + 10), "A. Station-wise macro land-use shares (analysis stations)", fill=(25, 25, 25), font=f_sub)

    bar_x0 = x0 + 260
    bar_w = pw - 300
    bar_top = y0 + 66
    bar_bottom = y0 + ph - 74
    n = len(df)
    row_h = (bar_bottom - bar_top) / max(1, n)
    bar_colors = {
        "urban_hard_share": (199, 59, 59),
        "green_agri_plus_golf_share": (57, 135, 88),
        "water_coast_share": (64, 124, 186),
        "other_residual_share": (170, 170, 170),
    }
    bar_order = ["urban_hard_share", "green_agri_plus_golf_share", "water_coast_share", "other_residual_share"]
    bar_labels = {
        "urban_hard_share": "urban-hard",
        "green_agri_plus_golf_share": "green-agri (+golf)",
        "water_coast_share": "water-coast",
        "other_residual_share": "residual",
    }

    for i, r in df.iterrows():
        y = bar_top + i * row_h
        draw.text((x0 + 12, y + 1), str(r["station_en"]), fill=(40, 40, 40), font=f_small)
        x = bar_x0
        for c in bar_order:
            v = float(r[c]) if pd.notna(r[c]) else 0.0
            w = max(0.0, min(1.0, v)) * bar_w
            draw.rectangle([x, y, x + w, y + row_h - 2], fill=bar_colors[c], outline=None)
            x += w

    # x ticks (kept fully inside panel; avoid frame overlap)
    tick_y0 = bar_bottom + 8
    tick_y1 = bar_bottom + 20
    tick_ty = bar_bottom + 22
    for t in [0.0, 0.25, 0.5, 0.75, 1.0]:
        xt = bar_x0 + t * bar_w
        draw.line([xt, tick_y0, xt, tick_y1], fill=(80, 80, 80), width=1)
        draw.text((xt - 14, tick_ty), f"{t:.2f}", fill=(80, 80, 80), font=f_small)

    # legend
    lx, ly = bar_x0, y0 + 36
    gap = 215
    for j, c in enumerate(bar_order):
        x = lx + j * gap
        draw.rectangle([x, ly, x + 18, ly + 18], fill=bar_colors[c], outline=(50, 50, 50), width=1)
        draw.text((x + 24, ly - 2), bar_labels[c], fill=(35, 35, 35), font=f_small)

    # Panel B: map-like scatter
    mx0, my0 = 1460, 110
    mpw, mph = 670, 760
    draw.rectangle([mx0, my0, mx0 + mpw, my0 + mph], outline=(40, 40, 40), width=2)
    draw.text((mx0 + 16, my0 + 10), "B. Urban-hard share by station", fill=(25, 25, 25), font=f_sub)

    lon_min, lon_max = float(df["lon"].min()), float(df["lon"].max())
    lat_min, lat_max = float(df["lat"].min()), float(df["lat"].max())
    pad_x, pad_y = 24, 56
    inner_w = mpw - 2 * pad_x
    inner_h = mph - 80
    lat_mid = 0.5 * (lat_min + lat_max)
    x_km = (lon_max - lon_min) * 111.32 * np.cos(np.deg2rad(lat_mid))
    y_km = (lat_max - lat_min) * 110.57
    scale = min(inner_w / x_km, inner_h / y_km)
    draw_w = x_km * scale
    draw_h = y_km * scale
    ox = mx0 + pad_x + 0.5 * (inner_w - draw_w)
    oy = my0 + pad_y + 0.5 * (inner_h - draw_h)

    def map_xy(lon: float, lat: float) -> Tuple[float, float]:
        x1 = (lon - lon_min) * 111.32 * np.cos(np.deg2rad(lat_mid))
        y1 = (lat_max - lat) * 110.57
        return ox + x1 * scale, oy + y1 * scale

    # graticule
    for gx in np.linspace(lon_min, lon_max, 6):
        x1, y1 = map_xy(float(gx), lat_min)
        x2, y2 = map_xy(float(gx), lat_max)
        draw.line([x1, y1, x2, y2], fill=(235, 235, 235), width=1)
    for gy in np.linspace(lat_min, lat_max, 6):
        x1, y1 = map_xy(lon_min, float(gy))
        x2, y2 = map_xy(lon_max, float(gy))
        draw.line([x1, y1, x2, y2], fill=(235, 235, 235), width=1)

    vmin = float(df["urban_hard_share"].min())
    vmax = float(df["urban_hard_share"].max())
    span = max(1e-9, vmax - vmin)
    for _, r in df.iterrows():
        x, y = map_xy(float(r["lon"]), float(r["lat"]))
        t = (float(r["urban_hard_share"]) - vmin) / span
        c = _rgb_interp((84, 138, 201), (188, 48, 48), t)
        rr = 6
        draw.ellipse([x - rr, y - rr, x + rr, y + rr], fill=c, outline=(50, 50, 50), width=1)

    draw.rectangle([ox, oy, ox + draw_w, oy + draw_h], outline=(140, 140, 140), width=1)
    draw.text((mx0 + 16, my0 + mph - 24), f"Lon {lon_min:.2f}-{lon_max:.2f}", fill=(90, 90, 90), font=f_small)
    draw.text((mx0 + mpw - 170, my0 + mph - 24), f"Lat {lat_min:.2f}-{lat_max:.2f}", fill=(90, 90, 90), font=f_small)

    # color legend
    cbx0, cby0 = mx0 + 60, my0 + mph - 62
    cbw, cbh = 520, 18
    for i in range(cbw):
        t = i / max(1, cbw - 1)
        c = _rgb_interp((84, 138, 201), (188, 48, 48), t)
        draw.line([cbx0 + i, cby0, cbx0 + i, cby0 + cbh], fill=c, width=1)
    draw.rectangle([cbx0, cby0, cbx0 + cbw, cby0 + cbh], outline=(70, 70, 70), width=1)
    draw.text((cbx0 - 8, cby0 - 20), f"{vmin:.2f}", fill=(60, 60, 60), font=f_small)
    draw.text((cbx0 + cbw - 36, cby0 - 20), f"{vmax:.2f}", fill=(60, 60, 60), font=f_small)
    draw.text((cbx0 + 150, cby0 - 42), "urban-hard share", fill=(30, 30, 30), font=f_small)

    # Panel C: cosine-similarity schematic only
    tx0, ty0 = 1460, 900
    tpw, tph = 670, 430
    draw.rectangle([tx0, ty0, tx0 + tpw, ty0 + tph], outline=(40, 40, 40), width=2)
    draw.text((tx0 + 16, ty0 + 10), "C. Cosine-similarity schematic", fill=(25, 25, 25), font=f_sub)
    s = {r["metric"]: r["value"] for _, r in summary.iterrows()}
    plot_x0, plot_y0 = tx0 + 38, ty0 + 68
    plot_x1, plot_y1 = tx0 + tpw - 30, ty0 + tph - 62
    draw.rectangle([plot_x0, plot_y0, plot_x1, plot_y1], outline=(155, 155, 155), width=1)
    # Build pairwise cosine distribution from 12-class vectors.
    X = df[[c + "_share" for c in LANDUSE_COLS]].fillna(0.0).to_numpy(dtype=float)
    vals = np.array([])
    if len(X) >= 2:
        norm = np.linalg.norm(X, axis=1, keepdims=True)
        Xn = np.divide(X, norm, out=np.zeros_like(X), where=norm > 0)
        sim = Xn @ Xn.T
        tri = np.triu_indices_from(sim, k=1)
        vals = sim[tri]
    if vals.size > 0:
        hist, edges = np.histogram(vals, bins=28, range=(0.0, 1.0))
        hmax = max(1, int(hist.max()))
        nb = len(hist)
        bar_w = (plot_x1 - plot_x0 - 8) / nb
        for i, h in enumerate(hist):
            x1 = plot_x0 + 4 + i * bar_w
            x2 = x1 + bar_w - 1
            hh = (plot_y1 - plot_y0 - 12) * (h / hmax)
            y1 = plot_y1 - hh
            draw.rectangle([x1, y1, x2, plot_y1], fill=(196, 214, 236), outline=None)
        p10 = float(s.get("cosine_similarity_p10_panel", np.nan))
        pm = float(s.get("cosine_similarity_mean_panel", np.nan))
        p90 = float(s.get("cosine_similarity_p90_panel", np.nan))
        marks = [("p10", p10, (82, 135, 194)), ("mean", pm, (182, 58, 58)), ("p90", p90, (82, 135, 194))]
        for lab, val, col in marks:
            if pd.notna(val):
                xv = plot_x0 + (plot_x1 - plot_x0) * max(0.0, min(1.0, val))
                draw.line([xv, plot_y0, xv, plot_y1], fill=col, width=2)
                draw.text((xv - 18, plot_y0 - 24), lab, fill=col, font=f_small)
    draw.text((plot_x0 + 2, plot_y1 + 8), "0", fill=(80, 80, 80), font=f_small)
    draw.text((plot_x1 - 10, plot_y1 + 8), "1", fill=(80, 80, 80), font=f_small)
    draw.text((plot_x0 + 170, plot_y1 + 8), "pairwise cosine similarity", fill=(80, 80, 80), font=f_small)

    note = "Computation: 1-km circle around each station, overlap-area weighted from L03 1-km mesh class areas."
    draw.text((70, height - 32), note, fill=(80, 80, 80), font=f_small)
    img.save(out_png)


def draw_heatmap(st: pd.DataFrame, out_png: Path) -> None:
    df = st[(st["in_analysis_panel"]) & (st["landuse_area_m2"] > 0)].copy()
    df = df.sort_values("urban_hard_share", ascending=False).reset_index(drop=True)
    cols = [c + "_share" for c in LANDUSE_COLS]

    width, height = 2100, 1350
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    f_title = _safe_font(40)
    f_sub = _safe_font(22)
    f_small = _safe_font(16)

    draw.text((50, 20), "SI Figure: 12-class land-use share heatmap (1-km station buffers)", fill=(20, 20, 20), font=f_title)
    x0, y0 = 280, 110
    cell_w, cell_h = 120, 22
    nrow = len(df)
    ncol = len(cols)

    # Column labels (English-only to avoid CJK font dependency in figures).
    for j, c in enumerate(LANDUSE_COLS):
        x = x0 + j * cell_w + 5
        draw.text((x, y0 - 30), CLASS_LABEL_EN.get(c, c), fill=(40, 40, 40), font=f_small)

    # rows
    for i, r in df.iterrows():
        y = y0 + i * cell_h
        draw.text((30, y + 2), str(r["station_en"]), fill=(45, 45, 45), font=f_small)
        for j, c in enumerate(cols):
            v = float(r[c]) if pd.notna(r[c]) else 0.0
            # white -> deep red
            col = _rgb_interp((245, 245, 245), (184, 35, 53), min(1.0, max(0.0, v / 0.8)))
            x = x0 + j * cell_w
            draw.rectangle([x, y, x + cell_w - 2, y + cell_h - 2], fill=col, outline=(230, 230, 230))

    # axes frame
    draw.rectangle([x0 - 2, y0 - 2, x0 + ncol * cell_w, y0 + nrow * cell_h], outline=(60, 60, 60), width=1)
    draw.text((30, y0 - 30), "station", fill=(45, 45, 45), font=f_sub)

    # colorbar
    cbx0, cby0 = 500, height - 78
    cbw, cbh = 1100, 24
    for i in range(cbw):
        t = i / max(1, cbw - 1)
        col = _rgb_interp((245, 245, 245), (184, 35, 53), t)
        draw.line([cbx0 + i, cby0, cbx0 + i, cby0 + cbh], fill=col, width=1)
    draw.rectangle([cbx0, cby0, cbx0 + cbw, cby0 + cbh], outline=(70, 70, 70), width=1)
    draw.text((cbx0 - 20, cby0 - 24), "0", fill=(60, 60, 60), font=f_small)
    draw.text((cbx0 + cbw - 24, cby0 - 24), "1", fill=(60, 60, 60), font=f_small)
    draw.text((cbx0 + 410, cby0 - 48), "class share in 1-km buffer", fill=(40, 40, 40), font=f_sub)
    img.save(out_png)


def save_class_dict():
    rows = []
    for i, c in enumerate(LANDUSE_COLS, start=1):
        rows.append(
            {
                "field": f"L03b_{i:03d}",
                "class_jp": c,
                "class_en": CLASS_DESC[c],
                "unit": "m2",
                "source": "MLIT KSJ L03-a-2021",
            }
        )
    pd.DataFrame(rows).to_csv(OUT_CLASSDICT, index=False)


def main() -> None:
    land = load_landuse()
    stations, rain_map = load_stations()
    st = compute_station_buffer_landuse(land, stations)
    summary = summarize_metrics(st)
    st.to_csv(OUT_STATION, index=False)
    summary.to_csv(OUT_SUMMARY, index=False)
    save_class_dict()
    draw_overview(st, summary, OUT_FIG_OVERVIEW)
    draw_heatmap(st, OUT_FIG_HEAT)
    fig_df = st[(st["in_analysis_panel"]) & (st["landuse_area_m2"] > 0)].copy()
    fig_df.to_csv(OUT_FIG_OVERVIEW_CSV, index=False)
    fig_df.to_csv(OUT_FIG_HEAT_CSV, index=False)
    rain_map.to_csv(OUT_RAIN_MAP, index=False)

    print(f"saved: {OUT_STATION}")
    print(f"saved: {OUT_SUMMARY}")
    print(f"saved: {OUT_CLASSDICT}")
    print(f"saved: {OUT_FIG_OVERVIEW}")
    print(f"saved: {OUT_FIG_HEAT}")
    print(f"saved: {OUT_FIG_OVERVIEW_CSV}")
    print(f"saved: {OUT_FIG_HEAT_CSV}")
    print(f"saved: {OUT_RAIN_MAP}")


if __name__ == "__main__":
    main()
