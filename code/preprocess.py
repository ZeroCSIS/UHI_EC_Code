import argparse
import math
import os
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import config as uhi_config
from config import (
    ALT_ALTITUDE_THRESHOLD,
    ALTITUDE_THRESHOLD_MAIN,
    ALT_TOP_PCT,
    BASE,
    BOUNDARY_MESHES,
    CHUNK_CELLS,
    CHUNK_TIMES,
    CONTROL_VARS,
    GRID_ALL,
    GRID_SUBSET,
    MAX_TIMES,
    MESH_LIST_SUBSET,
    MISSING_POLICY,
    OUTPUT_ROOT,
    POP_BOTTOM_PCT,
    POP_BOTTOM_PCT_ALT,
    POP_BY_LABEL,
    POWER_AGG,
    POWER_COL,
    POWER_DB,
    RADIUS_KM,
    SEASONS,
    SUBSET_DIR,
    TARGET_FREQ,
    TOP_PCT,
    UHI_30MIN_FILE,
    UHI_30MIN_TMP_FILE,
    UHI_LEGACY_FILE,
    UHI_AGG,
    WEATHER_PARQUET,
)
from geo_utils import haversine_km

try:
    from jismesh import utils as jismesh_utils
except ModuleNotFoundError as exc:
    raise ImportError("jismesh is required for station -> mesh mapping") from exc

# Ensure dynamic imports resolve before importing project-local modules
WEATHER_DIR = Path(__file__).resolve().parents[1] / "WeatherDatasets"
SRC_DIR = BASE / "src"

for p in (WEATHER_DIR, SRC_DIR):
    sp = str(p)
    if sp not in sys.path:
        sys.path.insert(0, sp)

from weather_api import WeatherAPI

SRC_DIR = BASE / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def load_boundary_meshes():
    if BOUNDARY_MESHES.suffix.lower() == ".csv":
        boundary_df = pd.read_csv(BOUNDARY_MESHES)
    else:
        boundary_df = pd.read_parquet(BOUNDARY_MESHES)
    boundary_meshes = set(boundary_df["mesh"].astype(str))
    boundary_bbox = None
    try:
        grid_all = pd.read_parquet(GRID_ALL, columns=["mesh", "lat", "lon"])
        grid_all["mesh"] = grid_all["mesh"].astype(str)
        boundary_points = grid_all[grid_all["mesh"].isin(boundary_meshes)]
        if not boundary_points.empty:
            boundary_bbox = {
                "min_lat": float(boundary_points["lat"].min()),
                "max_lat": float(boundary_points["lat"].max()),
                "min_lon": float(boundary_points["lon"].min()),
                "max_lon": float(boundary_points["lon"].max()),
            }
    except Exception as exc:
        print("boundary bbox failed:", exc)
    return boundary_df, boundary_meshes, boundary_bbox


def _filter_islands_by_bbox(station_meta: pd.DataFrame, boundary_bbox):
    if not boundary_bbox:
        return station_meta
    outside = (
        (station_meta["lat"] < boundary_bbox["min_lat"])
        | (station_meta["lat"] > boundary_bbox["max_lat"])
        | (station_meta["lon"] < boundary_bbox["min_lon"])
        | (station_meta["lon"] > boundary_bbox["max_lon"])
    )
    station_meta["is_island"] = station_meta["is_island"] & outside
    return station_meta


def build_station_meta(boundary_meshes, boundary_bbox=None, force=False):
    mainland_path = SUBSET_DIR / "mainland_stations.csv"
    islands_path = SUBSET_DIR / "island_stations.csv"
    if mainland_path.exists() and islands_path.exists() and not force:
        mainland = pd.read_csv(mainland_path)
        islands = pd.read_csv(islands_path)
        return mainland, islands

    weather = pd.read_parquet(WEATHER_PARQUET, columns=["station_en", "lat", "lon", "timestamp"])
    weather["timestamp"] = pd.to_datetime(weather["timestamp"])
    station_meta = weather.drop_duplicates("station_en")[["station_en", "lat", "lon"]].copy()

    station_meta["mesh"] = station_meta.apply(
        lambda r: str(jismesh_utils.to_meshcode(float(r["lat"]), float(r["lon"]), level=4)),
        axis=1,
    )
    station_meta["is_island"] = ~station_meta["mesh"].isin(boundary_meshes)
    station_meta = _filter_islands_by_bbox(station_meta, boundary_bbox)

    islands = station_meta[station_meta["is_island"]].copy()
    mainland = station_meta[~station_meta["is_island"]].copy()

    islands.to_csv(islands_path, index=False)
    mainland.to_csv(mainland_path, index=False)

    plt.figure(figsize=(6, 6))
    plt.scatter(mainland["lon"], mainland["lat"], s=25, c="C0", label="mainland")
    if not islands.empty:
        plt.scatter(islands["lon"], islands["lat"], s=25, c="gray", label="islands")
    plt.title("Stations (mainland vs islands)")
    plt.xlabel("lon")
    plt.ylabel("lat")
    plt.legend()
    plt.gca().set_aspect("equal")
    plt.tight_layout()
    plt.savefig(SUBSET_DIR / "stations_mainland_islands.png", dpi=160)
    plt.close()

    print("stations total", len(station_meta), "mainland", len(mainland), "islands", len(islands))
    print("weather time range", weather["timestamp"].min(), weather["timestamp"].max())
    return mainland, islands


def plot_boundary_meshes(boundary_df, mainland, force=False):
    out_path = SUBSET_DIR / "boundary_meshes.png"
    if out_path.exists() and not force:
        return

    grid_all = pd.read_parquet(GRID_ALL)
    grid_all["mesh"] = grid_all["mesh"].astype(str)
    boundary_meshes = set(boundary_df["mesh"].astype(str))
    boundary_points = grid_all[grid_all["mesh"].isin(boundary_meshes)]

    plt.figure(figsize=(6, 6))
    plt.scatter(boundary_points["lon"], boundary_points["lat"], s=2, alpha=0.35, label="boundary meshes")
    plt.scatter(mainland["lon"], mainland["lat"], s=25, c="red", label="mainland stations")
    plt.title("Boundary mesh coverage")
    plt.xlabel("lon")
    plt.ylabel("lat")
    plt.legend()
    plt.gca().set_aspect("equal")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()

    print("boundary meshes", len(boundary_meshes), "grid points", len(boundary_points))


def build_grid_subset(mainland, force=False):
    if GRID_SUBSET.exists() and MESH_LIST_SUBSET.exists() and not force:
        return

    grid = pd.read_parquet(GRID_ALL)
    stations = mainland[["lat", "lon"]].to_numpy()

    def min_station_dist(row):
        lat, lon = float(row.lat), float(row.lon)
        best = None
        for slat, slon in stations:
            d = haversine_km(lat, lon, float(slat), float(slon))
            if best is None or d < best:
                best = d
        return best

    grid["dist_station_km"] = [min_station_dist(r) for r in grid.itertuples(index=False)]
    grid_subset = grid[grid["dist_station_km"] <= RADIUS_KM].copy()
    grid_subset.to_parquet(GRID_SUBSET, index=False)

    mesh_codes = pd.DataFrame({"RowN": range(1, len(grid_subset) + 1), "Mesh": grid_subset["mesh"]})
    mesh_codes.to_csv(MESH_LIST_SUBSET, index=False)

    plt.figure(figsize=(6, 6))
    plt.scatter(grid_subset["lon"], grid_subset["lat"], s=4, alpha=0.4, label="near meshes")
    plt.scatter(mainland["lon"], mainland["lat"], s=30, c="red", label="stations")
    plt.title(f"Near-station meshes (R={RADIUS_KM}km)")
    plt.xlabel("lon")
    plt.ylabel("lat")
    plt.legend()
    plt.gca().set_aspect("equal")
    plt.tight_layout()
    plt.savefig(SUBSET_DIR / "near_station_meshes.png", dpi=160)
    plt.close()

    print("all meshes", len(grid), "near meshes", len(grid_subset))


def extract_population(start_date, end_date, mesh_codes_file, output_file, input_root_dir, force=False):
    if output_file.exists() and not force:
        print("skip extraction, exists:", output_file)
        return
    if input_root_dir is None:
        raise ValueError("input_root_dir is required to extract mobility data")

    # NOTE: the extractor lives under src/DataProcessingSTL. Import it explicitly to avoid
    # accidentally importing another module with a different behavior.
    from DataProcessingSTL.extract_mobility_data import extract_sample_data

    # Extract directly to parquet to avoid temp CSV overhead.
    output_file.parent.mkdir(parents=True, exist_ok=True)
    extract_sample_data(
        start_date=start_date,
        end_date=end_date,
        mesh_codes_file=str(mesh_codes_file),
        input_root_dir=str(input_root_dir),
        output_file=str(output_file),
        output_format="parquet",
        data_types=("l",),
    )


def _combine_daily_outputs(daily_files, output_file: Path, force=False):
    daily_files = [p for p in daily_files if p.exists()]
    if not daily_files:
        print("no daily files to combine for", output_file)
        return
    if output_file.exists() and not force:
        out_mtime = output_file.stat().st_mtime
        if all(p.stat().st_mtime <= out_mtime for p in daily_files):
            print("skip combine, up-to-date:", output_file)
            return
        output_file.unlink()

    writer = None
    for path in sorted(daily_files):
        df = pd.read_parquet(path)
        if df.empty:
            continue
        table = pa.Table.from_pandas(df)
        if writer is None:
            writer = pq.ParquetWriter(output_file, table.schema)
        writer.write_table(table)

    if writer is not None:
        writer.close()
    else:
        empty_df = pd.read_parquet(daily_files[0]).head(0)
        empty_df.to_parquet(output_file, index=False)


def extract_population_daily(
    start_date,
    end_date,
    mesh_codes_file,
    output_file: Path,
    input_root_dir,
    force=False,
    workers=1,
):
    daily_dir = output_file.parent / "daily"
    daily_dir.mkdir(parents=True, exist_ok=True)

    date_range = pd.date_range(start_date, end_date, freq="D")
    daily_files = []
    tasks = []
    for day in date_range:
        day_str = day.strftime("%Y-%m-%d")
        day_stamp = day.strftime("%Y%m%d")
        daily_path = daily_dir / f"{output_file.stem}_{day_stamp}.parquet"
        daily_files.append(daily_path)
        if daily_path.exists() and not force:
            continue
        tasks.append((day_str, daily_path))

    if workers and workers > 1 and len(tasks) > 1:
        max_workers = min(int(workers), len(tasks))
        print(f"extract mobility with {max_workers} workers")
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = []
            for day_str, daily_path in tasks:
                futures.append(
                    executor.submit(
                        extract_population,
                        start_date=day_str,
                        end_date=day_str,
                        mesh_codes_file=mesh_codes_file,
                        output_file=daily_path,
                        input_root_dir=input_root_dir,
                        force=force,
                    )
                )
            for future in as_completed(futures):
                future.result()
    else:
        for day_str, daily_path in tasks:
            extract_population(
                start_date=day_str,
                end_date=day_str,
                mesh_codes_file=mesh_codes_file,
                output_file=daily_path,
                input_root_dir=input_root_dir,
                force=force,
            )

    _combine_daily_outputs(daily_files, output_file, force=force)


def plot_pop(pop_path: Path, label: str, t0: str | None = None, t1: str | None = None):
    if not pop_path.exists():
        print(label, "population file missing")
        return
    pop = pd.read_parquet(pop_path)
    pop["time"] = pd.to_datetime(pop["time"])

    if t0 is not None and t1 is not None:
        t0_ts = pd.Timestamp(t0)
        t1_ts = pd.Timestamp(t1)
        print(f"{label} config window", t0_ts, t1_ts)

    print(label, "population parquet", pop_path)
    print(label, "time range", pop["time"].min(), pop["time"].max())
    print(label, "meshes", pop["mesh"].nunique(), "rows", len(pop))

    plt.figure(figsize=(5, 3))
    pop["ex_volume"].clip(upper=pop["ex_volume"].quantile(0.99)).hist(bins=40)
    plt.title(f"{label} ex_volume (p99 clipped)")
    plt.xlabel("ex_volume")
    plt.ylabel("count")
    plt.tight_layout()
    plt.savefig(SUBSET_DIR / f"pop_hist_{label}.png", dpi=160)
    plt.close()


def build_baseline(time_start: str, time_end: str, pop_path: Path, out_dir: Path, boundary_meshes, boundary_bbox=None):
    df = pd.read_parquet(WEATHER_PARQUET)
    df = df.dropna(subset=["lat", "lon"])
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df[(df["timestamp"] >= pd.Timestamp(time_start)) & (df["timestamp"] <= pd.Timestamp(time_end))]

    station_meta = (
        df[["station_en", "lat", "lon", "altitude_m", "prefecture"]]
        .drop_duplicates(subset=["station_en"])
        .set_index("station_en")
    )

    center_lat, center_lon = 35.68, 139.76
    station_meta["dist_km"] = [
        haversine_km(center_lat, center_lon, float(r.lat), float(r.lon))
        for r in station_meta.itertuples()
    ]

    station_meta["mesh"] = station_meta.apply(
        lambda r: str(jismesh_utils.to_meshcode(float(r["lat"]), float(r["lon"]), level=4)),
        axis=1,
    )
    station_meta["is_island"] = ~station_meta["mesh"].isin(boundary_meshes)
    station_meta = _filter_islands_by_bbox(station_meta, boundary_bbox)

    islands = station_meta[station_meta["is_island"]].reset_index()
    islands.to_csv(out_dir / "islands.csv", index=False)

    pop = pd.read_parquet(pop_path)
    pop["time"] = pd.to_datetime(pop["time"])
    if "data_type" in pop.columns:
        pop = pop[pop["data_type"] == "l"]
    pop = pop[(pop["time"] >= pd.Timestamp(time_start)) & (pop["time"] <= pd.Timestamp(time_end))]
    pop["hour"] = pop["time"].dt.hour
    night_mask = (pop["hour"] >= 20) | (pop["hour"] <= 5)
    pop = pop[night_mask]
    pop["mesh"] = pop["mesh"].astype(str)
    pop_score = pop.groupby("mesh")["ex_volume"].median().rename("pop_score")

    pop_meshes = pop_score.index.to_list()
    pop_centroids = {}
    for mesh in pop_meshes:
        try:
            lat, lon = jismesh_utils.to_meshpoint(int(mesh), 0.5, 0.5)
            pop_centroids[mesh] = (float(lat), float(lon))
        except ValueError:
            continue

    def nearest_pop_mesh(lat: float, lon: float):
        best = None
        best_dist = None
        for mesh, (mlat, mlon) in pop_centroids.items():
            d = haversine_km(lat, lon, mlat, mlon)
            if best_dist is None or d < best_dist:
                best = mesh
                best_dist = d
        return best

    station_meta["pop_mesh"] = station_meta.apply(
        lambda r: nearest_pop_mesh(float(r["lat"]), float(r["lon"])),
        axis=1,
    )
    station_meta["pop_score"] = station_meta["pop_mesh"].map(pop_score)

    def select_rural(top_pct, pop_pct, alt_thresh):
        dist_threshold = station_meta["dist_km"].quantile(1.0 - top_pct)
        rural_mask = station_meta["dist_km"] >= dist_threshold

        if "altitude_m" in station_meta.columns and station_meta["altitude_m"].notna().any():
            median_alt = station_meta["altitude_m"].median()
            alt_mask = (station_meta["altitude_m"] - median_alt).abs() <= float(alt_thresh)
        else:
            median_alt = float("nan")
            alt_mask = pd.Series(True, index=station_meta.index)

        pop_threshold = station_meta["pop_score"].quantile(pop_pct)
        pop_mask = station_meta["pop_score"] <= pop_threshold

        out = station_meta.copy()
        out["is_far"] = rural_mask
        out["is_alt_ok"] = alt_mask
        out["is_pop_low"] = pop_mask
        out["dist_threshold"] = dist_threshold
        out["pop_threshold"] = pop_threshold
        out["median_alt"] = median_alt
        out["alt_threshold"] = alt_thresh
        return out[rural_mask & alt_mask & pop_mask & (~station_meta["is_island"])].reset_index()

    rural = select_rural(TOP_PCT, POP_BOTTOM_PCT, ALTITUDE_THRESHOLD_MAIN)
    rural.to_csv(out_dir / "rural_candidates.csv", index=False)

    print("rural stations selected:", len(rural))
    if not rural.empty:
        print("distance threshold >=", float(rural["dist_threshold"].iloc[0]))
        print("pop_score threshold <=", float(rural["pop_threshold"].iloc[0]))
        print("altitude median", float(rural["median_alt"].iloc[0]), "threshold", float(rural["alt_threshold"].iloc[0]))

    df_rural = df[df["station_en"].isin(set(rural["station_en"]))].copy()
    grouped = df_rural.groupby("timestamp")["temperature_c"]
    t_ref = pd.concat(
        [
            grouped.quantile(0.25).rename("t_ref_q25"),
            grouped.mean().rename("t_ref_mean"),
            grouped.count().rename("num_stations"),
        ],
        axis=1,
    ).reset_index()

    rural_alt = select_rural(ALT_TOP_PCT, POP_BOTTOM_PCT_ALT, ALT_ALTITUDE_THRESHOLD)
    rural_alt.to_csv(out_dir / "rural_candidates_alt.csv", index=False)
    if not rural_alt.empty:
        df_alt = df[df["station_en"].isin(set(rural_alt["station_en"]))].copy()
        grouped_alt = df_alt.groupby("timestamp")["temperature_c"]
        alt = pd.concat(
            [
                grouped_alt.quantile(0.25).rename("t_ref_q25_alt"),
                grouped_alt.mean().rename("t_ref_mean_alt"),
                grouped_alt.count().rename("num_stations_alt"),
            ],
            axis=1,
        ).reset_index()
        t_ref = t_ref.merge(alt, on="timestamp", how="outer")

    time_index = pd.date_range(time_start, time_end, freq="30min")
    t_ref = t_ref.set_index("timestamp").reindex(time_index).interpolate(method="time").reset_index()
    t_ref = t_ref.rename(columns={"index": "timestamp"})
    t_ref.to_parquet(out_dir / "t_ref.parquet", index=False)

    station_meta["is_rural"] = station_meta.index.isin(rural["station_en"])
    fig, ax = plt.subplots(figsize=(6, 6))
    colors = []
    for _, row in station_meta.iterrows():
        if row["is_island"]:
            colors.append("gray")
        elif row["is_rural"]:
            colors.append("C3")
        else:
            colors.append("C0")
    ax.scatter(station_meta["lon"], station_meta["lat"], c=colors, s=40, alpha=0.8, edgecolors="black", linewidths=0.4)
    for _, row in rural.iterrows():
        ax.annotate(row["station_en"], (row["lon"], row["lat"]), fontsize=7, xytext=(2, 2), textcoords="offset points")
    ax.set_title("Stations: rural(red), urban(blue), islands(gray)")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(out_dir / "station_rural_selection.png", dpi=160)
    plt.close(fig)

    station_mainland = station_meta[~station_meta["is_island"]]
    station_mainland.to_csv(out_dir / "mainland_station_meta.csv", index=False)
    fig, ax = plt.subplots(figsize=(6, 6))
    colors = []
    for _, row in station_mainland.iterrows():
        if row["is_rural"]:
            colors.append("C3")
        else:
            colors.append("C0")
    ax.scatter(
        station_mainland["lon"],
        station_mainland["lat"],
        c=colors,
        s=40,
        alpha=0.8,
        edgecolors="black",
        linewidths=0.4,
    )
    for _, row in station_mainland.reset_index().iterrows():
        ax.annotate(row["station_en"], (row["lon"], row["lat"]), fontsize=7, xytext=(2, 2), textcoords="offset points")
    ax.set_title("Stations: rural(red), urban(blue) mainland")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(out_dir / "station_rural_selection_mainland.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t_ref["timestamp"], t_ref["t_ref_mean"], label="mean (main)", linewidth=1.2)
    ax.plot(t_ref["timestamp"], t_ref["t_ref_q25"], label="q25 (main)", linewidth=1.2)
    if "t_ref_mean_alt" in t_ref.columns:
        ax.plot(t_ref["timestamp"], t_ref["t_ref_mean_alt"], label="mean (alt)", linestyle="--", linewidth=1.1)
    if "t_ref_q25_alt" in t_ref.columns:
        ax.plot(t_ref["timestamp"], t_ref["t_ref_q25_alt"], label="q25 (alt)", linestyle="--", linewidth=1.1)
    ax.set_title("T_ref baseline comparison")
    ax.set_xlabel("Time")
    ax.set_ylabel("Temperature (C)")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "t_ref_baselines.png", dpi=160)
    plt.close(fig)

    if len(rural) < 5:
        print("warning: too few rural stations")

    return t_ref


def build_neighbor_map(api, grid, k=4):
    stations = list(api.station_coords.items())
    station_names = [station for station, _ in stations]
    station_coords = [coords for _, coords in stations]
    neighbor_idx = []
    neighbor_w = []
    for _, row in grid.iterrows():
        lat = float(row["lat"])
        lon = float(row["lon"])
        distances = []
        for idx, (slat, slon) in enumerate(station_coords):
            d = haversine_km(lat, lon, float(slat), float(slon))
            distances.append((idx, d))
        distances.sort(key=lambda x: x[1])
        top = distances[: max(1, int(k))]
        neighbor_idx.append([i for i, _ in top])
        neighbor_w.append([1.0 / (float(d) ** 2 + 1e-6) for _, d in top])
    return station_names, neighbor_idx, neighbor_w


def idw_from_neighbors(neighbors, station_values, power=2.0):
    weights = []
    values = []
    for station, dist in neighbors:
        val = station_values.get(station)
        if val is None:
            continue
        w = 1.0 / (float(dist) ** float(power) + 1e-6)
        weights.append(w)
        values.append(float(val))
    if not weights:
        return float("nan")
    wsum = sum(weights)
    return float(sum(v * w for v, w in zip(values, weights)) / wsum)


def heatmap_from_grid(df, value_col):
    lats = np.sort(df["lat"].unique())[::-1]
    lons = np.sort(df["lon"].unique())
    lat_index = {lat: i for i, lat in enumerate(lats)}
    lon_index = {lon: i for i, lon in enumerate(lons)}
    grid = np.full((len(lats), len(lons)), np.nan, dtype=np.float32)
    for _, row in df.iterrows():
        grid[lat_index[row["lat"]], lon_index[row["lon"]]] = row[value_col]
    return grid


def station_values_matrix(api, station_names, times, var):
    times = pd.to_datetime(list(times))
    values = np.full((len(station_names), len(times)), np.nan, dtype=np.float32)
    for i, station in enumerate(station_names):
        series = api.station_series.get(station)
        if series is None or var not in series:
            continue
        s = series[var].dropna()
        if s.empty:
            continue
        if not s.index.is_unique:
            s = s[~s.index.duplicated(keep="last")]
        full_index = s.index.union(times)
        s = s.reindex(full_index).sort_index()
        s = s.interpolate(method="time", limit_area="inside")
        s = s.reindex(times)
        values[i, :] = s.to_numpy(dtype=np.float32, copy=False)
    return values


def idw_from_arrays(values, idx, weights):
    vals = values[idx]
    mask = ~np.isnan(vals)
    weighted = np.where(mask, vals * weights, 0.0)
    wsum = np.where(mask, weights, 0.0).sum(axis=1)
    return np.where(wsum > 0, weighted.sum(axis=1) / wsum, np.nan)


def resolve_uhi_path(out_dir: Path):
    new_path = out_dir / UHI_30MIN_FILE
    legacy_path = out_dir / UHI_LEGACY_FILE
    if new_path.exists():
        return new_path
    if legacy_path.exists():
        return legacy_path
    return new_path


def compute_uhi(time_start, time_end, out_dir: Path, force=False):
    grid = pd.read_parquet(GRID_SUBSET)
    t_ref = pd.read_parquet(out_dir / "t_ref.parquet")
    t_ref["timestamp"] = pd.to_datetime(t_ref["timestamp"])

    t_ref = t_ref[
        (t_ref["timestamp"] >= pd.Timestamp(time_start))
        & (t_ref["timestamp"] <= pd.Timestamp(time_end))
    ]
    if MAX_TIMES is not None:
        t_ref = t_ref.head(int(MAX_TIMES)).copy()

    if t_ref.empty:
        print("t_ref is empty")
        return

    api = WeatherAPI()
    station_names, neighbor_idx, neighbor_w = build_neighbor_map(api, grid, k=4)
    neighbor_idx = np.asarray(neighbor_idx, dtype=int)
    neighbor_w = np.asarray(neighbor_w, dtype=np.float32)
    station_for_mesh = [
        station_names[int(indices[0])] if len(indices) > 0 else None for indices in neighbor_idx
    ]
    station_for_mesh = np.asarray(station_for_mesh, dtype=object)

    time_values = t_ref["timestamp"].to_list()
    t_ref_mean_map = dict(zip(t_ref["timestamp"], t_ref["t_ref_mean"]))
    t_ref_q25_map = dict(zip(t_ref["timestamp"], t_ref["t_ref_q25"]))

    hourly_path = out_dir / UHI_30MIN_FILE
    hourly_tmp = out_dir / UHI_30MIN_TMP_FILE
    if hourly_path.exists() and not force:
        print("skip uhi_30min, exists:", hourly_path)
        return
    if hourly_tmp.exists():
        hourly_tmp.unlink()

    writer = None
    daily_agg = {}

    def iter_chunks(items, size):
        for i in range(0, len(items), size):
            yield items[i : i + size]

    cell_chunks = [
        grid.iloc[i : i + int(CHUNK_CELLS)]
        for i in range(0, len(grid), int(CHUNK_CELLS))
    ]
    idx_chunks = [
        slice(i, i + int(CHUNK_CELLS))
        for i in range(0, len(grid), int(CHUNK_CELLS))
    ]

    for time_chunk in iter_chunks(time_values, CHUNK_TIMES):
        time_chunk = list(time_chunk)
        temp_values = station_values_matrix(api, station_names, time_chunk, "temperature_c")
        precip_values = station_values_matrix(api, station_names, time_chunk, "precip_mm")
        wind_values = station_values_matrix(api, station_names, time_chunk, "wind_speed_mps")

        for cell_chunk, idx_slice in zip(cell_chunks, idx_chunks):
            rows = []
            mesh_vals = cell_chunk["mesh"].values
            lat_vals = cell_chunk["lat"].values
            lon_vals = cell_chunk["lon"].values
            station_vals = station_for_mesh[idx_slice]
            neighbor_idx_chunk = neighbor_idx[idx_slice]
            neighbor_w_chunk = neighbor_w[idx_slice]

            for t_idx, ts in enumerate(time_chunk):
                t_ref_mean = t_ref_mean_map.get(ts)
                t_ref_q25 = t_ref_q25_map.get(ts)
                if t_ref_mean is None and t_ref_q25 is None:
                    continue

                hour = pd.Timestamp(ts).hour
                is_night = (hour >= 18) or (hour < 6)

                t_urban = idw_from_arrays(temp_values[:, t_idx], neighbor_idx_chunk, neighbor_w_chunk)
                precip_mm = idw_from_arrays(precip_values[:, t_idx], neighbor_idx_chunk, neighbor_w_chunk)
                wind_speed_mps = idw_from_arrays(wind_values[:, t_idx], neighbor_idx_chunk, neighbor_w_chunk)
                humidity = np.full(len(cell_chunk), -999.0, dtype=np.float32)

                if t_ref_mean is None or (isinstance(t_ref_mean, float) and math.isnan(t_ref_mean)):
                    uhi_mean = np.full(len(cell_chunk), np.nan, dtype=np.float32)
                else:
                    uhi_mean = t_urban - float(t_ref_mean)
                if t_ref_q25 is None or (isinstance(t_ref_q25, float) and math.isnan(t_ref_q25)):
                    uhi_q25 = np.full(len(cell_chunk), np.nan, dtype=np.float32)
                else:
                    uhi_q25 = t_urban - float(t_ref_q25)

                rows.append(
                    pd.DataFrame(
                        {
                            "time": pd.Timestamp(ts),
                            "mesh": mesh_vals,
                            "lat": lat_vals,
                            "lon": lon_vals,
                            "station": station_vals,
                            "t_urban": t_urban,
                            "precip_mm": precip_mm,
                            "wind_speed_mps": wind_speed_mps,
                            "humidity": humidity,
                            "uhi_mean": uhi_mean,
                            "uhi_q25": uhi_q25,
                        }
                    )
                )

                date_str = pd.Timestamp(ts).strftime("%Y-%m-%d")
                for i, mesh in enumerate(mesh_vals):
                    key = (mesh, date_str)
                    bucket = daily_agg.setdefault(
                        key,
                        {
                            "sum_uhi_mean": 0.0,
                            "cnt_uhi_mean": 0.0,
                            "sum_uhi_q25": 0.0,
                            "cnt_uhi_q25": 0.0,
                            "sum_t_urban": 0.0,
                            "cnt_t_urban": 0.0,
                            "night_sum_uhi_mean": 0.0,
                            "night_cnt_uhi_mean": 0.0,
                            "night_sum_uhi_q25": 0.0,
                            "night_cnt_uhi_q25": 0.0,
                            "night_sum_t_urban": 0.0,
                            "night_cnt_t_urban": 0.0,
                        },
                    )

                    uhi_mean_i = uhi_mean[i]
                    uhi_q25_i = uhi_q25[i]
                    t_urban_i = t_urban[i]

                    if not math.isnan(uhi_mean_i):
                        bucket["sum_uhi_mean"] += float(uhi_mean_i)
                        bucket["cnt_uhi_mean"] += 1.0
                    if not math.isnan(uhi_q25_i):
                        bucket["sum_uhi_q25"] += float(uhi_q25_i)
                        bucket["cnt_uhi_q25"] += 1.0
                    if not math.isnan(t_urban_i):
                        bucket["sum_t_urban"] += float(t_urban_i)
                        bucket["cnt_t_urban"] += 1.0

                    if is_night:
                        if not math.isnan(uhi_mean_i):
                            bucket["night_sum_uhi_mean"] += float(uhi_mean_i)
                            bucket["night_cnt_uhi_mean"] += 1.0
                        if not math.isnan(uhi_q25_i):
                            bucket["night_sum_uhi_q25"] += float(uhi_q25_i)
                            bucket["night_cnt_uhi_q25"] += 1.0
                        if not math.isnan(t_urban_i):
                            bucket["night_sum_t_urban"] += float(t_urban_i)
                            bucket["night_cnt_t_urban"] += 1.0

            if rows:
                table = pa.Table.from_pandas(pd.concat(rows, ignore_index=True))
                if writer is None:
                    writer = pq.ParquetWriter(hourly_tmp, table.schema)
                writer.write_table(table)

    if writer is not None:
        writer.close()
        hourly_tmp.replace(hourly_path)

    def safe_div(s, c):
        return (float(s) / float(c)) if (c is not None and float(c) > 0.0) else float("nan")

    daily_rows = []
    night_rows = []
    for (mesh, date_str), stats in daily_agg.items():
        daily_rows.append(
            {
                "mesh": mesh,
                "date": date_str,
                "uhi_mean": safe_div(stats["sum_uhi_mean"], stats["cnt_uhi_mean"]),
                "uhi_q25": safe_div(stats["sum_uhi_q25"], stats["cnt_uhi_q25"]),
                "t_urban": safe_div(stats["sum_t_urban"], stats["cnt_t_urban"]),
            }
        )
        night_rows.append(
            {
                "mesh": mesh,
                "date": date_str,
                "uhi_mean": safe_div(stats["night_sum_uhi_mean"], stats["night_cnt_uhi_mean"]),
                "uhi_q25": safe_div(stats["night_sum_uhi_q25"], stats["night_cnt_uhi_q25"]),
                "t_urban": safe_div(stats["night_sum_t_urban"], stats["night_cnt_t_urban"]),
            }
        )

    daily_df = pd.DataFrame(daily_rows)
    night_df = pd.DataFrame(night_rows)

    daily_df.to_parquet(out_dir / "uhi_daily_avg.parquet", index=False)
    night_df.to_parquet(out_dir / "uhi_night_daily.parquet", index=False)

    if not daily_df.empty:
        day_mean = daily_df.groupby("mesh", as_index=False).agg(uhi_q25=("uhi_q25", "mean"))
        day_mean = day_mean.merge(grid[["mesh", "lat", "lon"]], on="mesh", how="left")
        mat = heatmap_from_grid(day_mean, "uhi_q25")

        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(mat, cmap="coolwarm", origin="upper")
        ax.set_title("UHI day mean (q25)")
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, shrink=0.8, label="uhi_q25")
        fig.tight_layout()
        fig.savefig(out_dir / "uhi_day_mean_heatmap.png", dpi=160)
        plt.close(fig)

    if not night_df.empty:
        night_mean = night_df.groupby("mesh", as_index=False).agg(uhi_q25=("uhi_q25", "mean"))
        night_mean = night_mean.merge(grid[["mesh", "lat", "lon"]], on="mesh", how="left")
        mat = heatmap_from_grid(night_mean, "uhi_q25")

        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(mat, cmap="coolwarm", origin="upper")
        ax.set_title("UHI night mean (q25)")
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, shrink=0.8, label="uhi_q25")
        fig.tight_layout()
        fig.savefig(out_dir / "uhi_night_mean_heatmap.png", dpi=160)
        plt.close(fig)

    print("UHI 30min saved", hourly_path)


def plot_uhi_vs_temp(out_dir: Path, label: str):
    uhi_path = resolve_uhi_path(out_dir)
    if not uhi_path.exists():
        print(label, "missing", uhi_path)
        return
    df = pd.read_parquet(uhi_path)
    df["time"] = pd.to_datetime(df["time"])
    df = df.dropna(subset=["t_urban", "uhi_q25"])
    if df.empty:
        print(label, "empty after dropna")
        return

    sample = df.sample(n=min(50000, len(df)), random_state=42)
    plt.figure(figsize=(5, 4))
    plt.scatter(sample["t_urban"], sample["uhi_q25"], s=6, alpha=0.25)
    plt.title(f"{label} UHI vs T_urban")
    plt.xlabel("T_urban (C)")
    plt.ylabel("UHI q25 (C)")
    plt.tight_layout()
    plt.savefig(out_dir / f"uhi_vs_turban_{label}.png", dpi=160)
    plt.close()

    ts = df.groupby("time")[["t_urban", "uhi_q25"]].mean().reset_index()
    fig, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    axes[0].plot(ts["time"], ts["t_urban"], color="C1")
    axes[0].set_ylabel("T_urban (C)")
    axes[0].set_title(f"{label} mean T_urban")
    axes[1].plot(ts["time"], ts["uhi_q25"], color="C3")
    axes[1].set_ylabel("UHI q25 (C)")
    axes[1].set_title(f"{label} mean UHI")
    axes[1].set_xlabel("time")
    fig.tight_layout()
    fig.savefig(out_dir / f"mean_turban_uhi_{label}.png", dpi=160)
    plt.close(fig)


def load_power_for_mesh(mesh_id, time_start, time_end):
    import duckdb

    con = duckdb.connect(str(POWER_DB))
    sql = """
        select cast(年月日時分 as timestamp) as time, cast(メッシュ as varchar) as mesh,
               sum(cast(電力量_供給 as double)) as power_buy,
               sum(cast(電力量_受電 as double)) as power_sell,
               sum(cast(自家消費量 as double)) as power_selfpvuse,
               max(cast(契約口数 as double)) as contract_num
        from electricity_indexed
        where 年月日時分 >= ? and 年月日時分 <= ? and cast(メッシュ as varchar) = ?
        group by 1, 2
        order by 1
    """
    df = con.execute(sql, [pd.Timestamp(time_start), pd.Timestamp(time_end), str(mesh_id)]).df()
    con.close()
    df["power_allused"] = df["power_buy"].fillna(0) + df["power_selfpvuse"].fillna(0)
    return df


def case_plot(folder: Path, time_start: str, time_end: str, label: str):
    uhi_path = resolve_uhi_path(folder)
    if not uhi_path.exists():
        print(f"{label} missing {uhi_path}")
        return
    uhi = pd.read_parquet(uhi_path)
    mesh_id = uhi["mesh"].iloc[0]
    uhi = uhi[(uhi["mesh"] == mesh_id) & (uhi["time"] >= time_start) & (uhi["time"] <= time_end)]

    power = load_power_for_mesh(mesh_id, time_start, time_end)
    merged = uhi.merge(power, on=["mesh", "time"], how="left")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(merged["time"], merged["uhi_q25"], label="UHI q25")
    ax.set_title(f"{label} mesh {mesh_id} UHI")
    ax.set_ylabel("UHI (C)")
    ax.set_xlabel("time")
    fig.tight_layout()
    fig.savefig(folder / f"case_uhi_{label}.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(merged["uhi_q25"], merged["power_allused"], s=6, alpha=0.5)
    ax.set_title(f"{label} mesh {mesh_id} power_allused vs UHI")
    ax.set_xlabel("UHI q25")
    ax.set_ylabel("power_allused")
    fig.tight_layout()
    fig.savefig(folder / f"case_power_vs_uhi_{label}.png", dpi=160)
    plt.close(fig)


def load_uhi(out_dir: Path, time_start: str, time_end: str):
    uhi_path = resolve_uhi_path(out_dir)
    if not uhi_path.exists():
        raise FileNotFoundError(f"missing UHI data: {uhi_path}")
    last_error = None
    for path in [uhi_path, out_dir / UHI_LEGACY_FILE]:
        if not path.exists():
            continue
        try:
            uhi = pd.read_parquet(path)
            break
        except Exception as exc:
            last_error = exc
            uhi = None
    if uhi is None:
        raise last_error
    uhi["time"] = pd.to_datetime(uhi["time"])
    uhi = uhi[(uhi["time"] >= pd.Timestamp(time_start)) & (uhi["time"] <= pd.Timestamp(time_end))]
    uhi = uhi.rename(columns={"mesh": "mesh_id", "uhi_q25": "uhi"})
    weather_cols = ["precip_mm", "wind_speed_mps", "humidity"]
    for col in weather_cols:
        if col not in uhi.columns:
            uhi[col] = -999.0
    keep_cols = ["time", "mesh_id", "uhi"] + weather_cols
    if "station" in uhi.columns:
        keep_cols.append("station")
    for col in CONTROL_VARS:
        if col in uhi.columns and col not in keep_cols:
            keep_cols.append(col)
    return uhi[keep_cols]


def load_power(mesh_list, time_start: str, time_end: str):
    import duckdb

    try:
        con = duckdb.connect(str(POWER_DB))
    except Exception as exc:
        print(f"duckdb connect failed ({exc}); retrying read_only")
        con = duckdb.connect(str(POWER_DB), read_only=True)
    con.execute("create or replace temp table wmesh(mesh varchar);")
    con.executemany("insert into wmesh values (?);", [(m,) for m in mesh_list])
    sql = """
        select cast(年月日時分 as timestamp) as time, cast(メッシュ as varchar) as mesh_id,
               sum(cast(電力量_供給 as double)) as power_buy,
               sum(cast(電力量_受電 as double)) as power_sell,
               sum(cast(自家消費量 as double)) as power_selfpvuse,
               max(cast(契約口数 as double)) as contract_num
        from electricity_indexed
        join wmesh w on cast(メッシュ as varchar) = w.mesh
        where 年月日時分 >= ? and 年月日時分 <= ?
        group by 1, 2
    """
    power = con.execute(sql, [pd.Timestamp(time_start), pd.Timestamp(time_end)]).df()
    con.close()
    power["power_allused"] = power["power_buy"].fillna(0) + power["power_selfpvuse"].fillna(0)
    return power


def load_mobility(pop_path: Path, time_start: str, time_end: str):
    if not pop_path.exists():
        print("mobility missing:", pop_path)
        return pd.DataFrame(columns=["time", "mesh_id", "mobility"])
    pop = pd.read_parquet(pop_path)
    pop["time"] = pd.to_datetime(pop["time"])
    if "data_type" in pop.columns:
        pop = pop[pop["data_type"] == "l"]
    pop = pop[(pop["time"] >= pd.Timestamp(time_start)) & (pop["time"] <= pd.Timestamp(time_end))]
    pop["mesh"] = pop["mesh"].astype(str)
    mob = pop.groupby(["time", "mesh"], as_index=False)["ex_volume"].mean()
    mob = mob.rename(columns={"mesh": "mesh_id", "ex_volume": "mobility"})
    return mob


def resample_panel(df: pd.DataFrame, freq: str):
    out = []
    agg = {"uhi": UHI_AGG}
    if POWER_COL in df.columns:
        agg[POWER_COL] = POWER_AGG
    for col in ["power_buy", "power_sell", "power_selfpvuse"]:
        if col in df.columns:
            agg[col] = POWER_AGG
    if "contract_num" in df.columns:
        agg["contract_num"] = "max"
    if "mobility" in df.columns:
        agg["mobility"] = "mean"
    if "station" in df.columns:
        agg["station"] = "first"
    for col in ["precip_mm", "wind_speed_mps", "humidity"]:
        if col in df.columns:
            agg[col] = "mean"
    for col in CONTROL_VARS:
        if col in df.columns:
            agg[col] = "mean"
    for mesh_id, sub in df.groupby("mesh_id"):
        sub = sub.sort_values("time").set_index("time")
        rs = sub.resample(freq).agg(agg)
        rs["mesh_id"] = mesh_id
        out.append(rs.reset_index())
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def data_quality(df: pd.DataFrame, label: str, out_dir: Path):
    if df.empty:
        print(label, "data quality: empty")
        return
    rows = []
    for mesh_id, sub in df.groupby("mesh_id"):
        tmin, tmax = sub["time"].min(), sub["time"].max()
        expected = len(pd.date_range(tmin, tmax, freq=TARGET_FREQ))
        observed = len(sub)
        missing = expected - observed
        rows.append(
            {
                "mesh_id": mesh_id,
                "tmin": tmin,
                "tmax": tmax,
                "expected": expected,
                "observed": observed,
                "missing": missing,
                "coverage": observed / expected if expected > 0 else np.nan,
            }
        )
    quality = pd.DataFrame(rows)
    quality.to_csv(out_dir / f"data_quality_{label}.csv", index=False)
    print(label, "coverage mean", quality["coverage"].mean(), "meshes", quality.shape[0])


def handle_missing(df: pd.DataFrame):
    if MISSING_POLICY == "interpolate":
        out = []
        for mesh_id, sub in df.groupby("mesh_id"):
            sub = sub.sort_values("time")
            sub = sub.set_index("time")
            sub = sub.interpolate(limit_direction="both")
            sub = sub.reset_index()
            out.append(sub)
        return pd.concat(out, ignore_index=True)
    return df.dropna().copy()


def check_stationarity(series: pd.Series, name: str, label: str):
    from statsmodels.tsa.stattools import adfuller

    series = series.dropna()
    if len(series) < 20:
        print(label, name, "ADF skipped (too short)")
        return None
    _, pvalue, _, _, _, _ = adfuller(series, autolag="AIC")
    print(label, name, "ADF p-value", round(pvalue, 4))
    return pvalue


def prepare_panel(out_dir: Path, time_start: str, time_end: str, label: str, pop_path: Path):
    mesh_list = pd.read_csv(MESH_LIST_SUBSET)["Mesh"].astype(str).tolist()
    uhi = load_uhi(out_dir, time_start, time_end)
    power = load_power(mesh_list, time_start, time_end)
    mobility = load_mobility(pop_path, time_start, time_end)
    df = uhi.merge(power, on=["time", "mesh_id"], how="inner")
    df = df.merge(mobility, on=["time", "mesh_id"], how="left")
    df = resample_panel(df, TARGET_FREQ)
    df = df.drop_duplicates(subset=["time", "mesh_id"])
    df["mobility"] = df["mobility"].fillna(0.0)
    for col in ["precip_mm", "wind_speed_mps", "humidity"]:
        if col in df.columns:
            df[col] = df[col].fillna(-999.0)
    df["hour"] = df["time"].dt.hour
    df["dow"] = df["time"].dt.dayofweek
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    df["date"] = df["time"].dt.normalize()
    data_quality(df, label, out_dir)
    df = handle_missing(df)
    df.to_parquet(out_dir / f"analysis_panel_{label}.parquet", index=False)

    pooled = df.groupby("time")[["uhi", POWER_COL]].mean().reset_index()
    check_stationarity(pooled["uhi"], "UHI", label)
    check_stationarity(pooled[POWER_COL], POWER_COL, label)
    pooled.to_csv(out_dir / f"analysis_avg_{label}.csv", index=False)
    return df


def write_combined_panel(panel_data):
    if not panel_data:
        return
    combined = []
    for label, df in panel_data.items():
        if df is None or df.empty:
            continue
        tmp = df.copy()
        tmp["season"] = label
        combined.append(tmp)
    if combined:
        out = pd.concat(combined, ignore_index=True)
        out.to_parquet(OUTPUT_ROOT / "analysis_panel_all.parquet", index=False)


def _assert_pop_covers_window(pop_path: Path, label: str, t0: str, t1: str):
    """Fail fast if population parquet doesn't cover the configured time window."""
    if not pop_path.exists():
        return
    pop = pd.read_parquet(pop_path)
    if pop.empty:
        raise RuntimeError(f"{label} population file is empty: {pop_path}")
    if "time" not in pop.columns:
        raise RuntimeError(f"{label} population file missing 'time' column: {pop_path}")
    pop["time"] = pd.to_datetime(pop["time"])
    tmin = pop["time"].min()
    tmax = pop["time"].max()
    t0_ts = pd.Timestamp(t0)
    t1_ts = pd.Timestamp(t1)
    if tmin > t0_ts or tmax < t1_ts:
        raise RuntimeError(
            f"{label} population parquet does not cover config window. "
            f"config={t0_ts}..{t1_ts}, parquet={tmin}..{tmax}, file={pop_path}"
        )


def _resolve_pop_path(label: str) -> Path:
    pop_path = POP_BY_LABEL.get(label)
    if pop_path is None:
        raise ValueError(f"missing mobility output for label={label} in config.POP_BY_LABEL")
    return pop_path


def main():
    parser = argparse.ArgumentParser(description="UHI preprocessing pipeline")
    parser.add_argument("--extract", default=False, action="store_true", help="extract mobility data from raw source")
    parser.add_argument(
        "--mobility-root",
        default="/nas1/清水千弘研究室 Dropbox/LocationMindMobilityMesh/LM00020",
        help="root dir for mobility data (required for --extract)",
    )
    parser.add_argument(
        "--resume-extract",
        action="store_true",
        help="extract mobility data day-by-day and combine (supports resume)",
    )
    parser.add_argument(
        "--extract-workers",
        type=int,
        default=max(1, min(4, os.cpu_count() or 1)),
        help="number of parallel workers for --resume-extract (default: min(4, cpu_count))",
    )
    parser.add_argument("--skip-baseline", action="store_true", help="skip baseline build")
    parser.add_argument("--skip-uhi", action="store_true", help="skip UHI computation")
    parser.add_argument("--skip-panel", action="store_true", help="skip panel build")
    parser.add_argument("--diagnostics", action="store_true", help="generate extra plots")
    parser.add_argument("--force", action="store_true", help="overwrite existing outputs")
    args = parser.parse_args()

    # Debug: confirm which config module is imported and what SEASONS actually is at runtime.
    print("config loaded from", getattr(uhi_config, "__file__", "<unknown>"))
    print("OUTPUT_ROOT", OUTPUT_ROOT)
    print("POP_BY_LABEL keys", sorted(POP_BY_LABEL))
    print("SEASONS:")
    for label, out_dir, t0, t1 in SEASONS:
        print(" -", label, "|", t0, "->", t1, "| out_dir:", out_dir)

    boundary_df, boundary_meshes, boundary_bbox = load_boundary_meshes()
    mainland, _ = build_station_meta(boundary_meshes, boundary_bbox, force=args.force)
    plot_boundary_meshes(boundary_df, mainland, force=args.force)
    build_grid_subset(mainland, force=args.force)

    if args.extract:
        extractor = extract_population_daily if args.resume_extract else extract_population

        for label, _, t0, t1 in SEASONS:
            pop_path = _resolve_pop_path(label)

            t0_ts = pd.Timestamp(t0)
            t1_ts = pd.Timestamp(t1)
            start_day = t0_ts.strftime("%Y-%m-%d")
            end_day = t1_ts.normalize().strftime("%Y-%m-%d")

            print(f"extract {label}: {start_day} -> {end_day} => {pop_path}")
            if args.resume_extract:
                extractor(
                    start_date=start_day,
                    end_date=end_day,
                    mesh_codes_file=MESH_LIST_SUBSET,
                    output_file=pop_path,
                    input_root_dir=args.mobility_root,
                    force=args.force,
                    workers=args.extract_workers,
                )
            else:
                extractor(
                    start_date=start_day,
                    end_date=end_day,
                    mesh_codes_file=MESH_LIST_SUBSET,
                    output_file=pop_path,
                    input_root_dir=args.mobility_root,
                    force=args.force,
                )

    # Plot and report population coverage with both config window and file window.
    for label, _, t0, t1 in SEASONS:
        pop_path = _resolve_pop_path(label)
        plot_pop(pop_path, label, t0=t0, t1=t1)
        # Fail fast if parquet is stale / truncated.
        _assert_pop_covers_window(pop_path, label, t0, t1)

    season_meta = []
    for label, out_dir, t0, t1 in SEASONS:
        pop_path = _resolve_pop_path(label)
        pop_ok = pop_path.exists()
        if not pop_ok:
            print(f"{label} population file missing: {pop_path}")
        season_meta.append((label, out_dir, t0, t1, pop_path, pop_ok))

    if not args.skip_baseline:
        for label, out_dir, t0, t1, pop_path, pop_ok in season_meta:
            if not pop_ok:
                print(f"skip baseline for {label}: missing population file")
                continue
            build_baseline(t0, t1, pop_path, out_dir, boundary_meshes, boundary_bbox)

    if not args.skip_uhi:
        for label, out_dir, t0, t1, _, _ in season_meta:
            t_ref_path = out_dir / "t_ref.parquet"
            if not t_ref_path.exists():
                print(f"skip UHI for {label}: missing {t_ref_path}")
                continue
            compute_uhi(t0, t1, out_dir, force=args.force)

    panel_data = {}
    if not args.skip_panel:
        for label, out_dir, t0, t1, pop_path, _ in season_meta:
            uhi_path = resolve_uhi_path(out_dir)
            if not uhi_path.exists():
                print(f"skip panel for {label}: missing {uhi_path}")
                continue
            panel_data[label] = prepare_panel(out_dir, t0, t1, label, pop_path)
        write_combined_panel(panel_data)

    if args.diagnostics:
        for label, out_dir, t0, t1, _, _ in season_meta:
            plot_uhi_vs_temp(out_dir, label)
            case_plot(out_dir, t0, t1, label)


if __name__ == "__main__":
    main()
