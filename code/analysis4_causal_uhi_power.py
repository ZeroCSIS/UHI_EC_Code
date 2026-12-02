import argparse
import json
from datetime import datetime, timezone
import re
import warnings
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.stattools import grangercausalitytests


POWER_COL = "power_allused"
UHI_COL = "uhi"
SENTINEL = -999
WEATHER_COLS = ["precip_mm", "wind_speed_mps", "humidity"]
NONNEGATIVE_COLS = [
    "power_allused",
    "power_buy",
    "power_sell",
    "power_selfpvuse",
    "contract_num",
    "mobility",
    "precip_mm",
    "wind_speed_mps",
]
DEFAULT_CONTROLS = ["t_urban", "mobility", "precip_mm", "wind_speed_mps", "humidity", "contract_num"]
DEFAULT_OUTLIER_COLS = ["uhi", "power_allused", "mobility", "power_buy", "power_sell", "power_selfpvuse"]
TIME_WINDOWS = [
    ("all", None, None),
    ("night", 23, 6),
    ("morning", 6, 11),
    ("midday", 11, 17),
    ("evening", 17, 23),
]
DEFAULT_TEMP_BINS_SUMMER = [20, 25, 30, 35, 40]
DEFAULT_TEMP_BINS_WINTER = [-10, 0, 10]
DEFAULT_TEMP_BINS = ",".join(str(v) for v in DEFAULT_TEMP_BINS_SUMMER)
REGION_TAGS = ["tokyo_center", "tokyo_other", "chiba", "saitama", "kanagawa"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Causal analysis between UHI and power_allused with lagged panel regression and Granger tests."
    )
    parser.add_argument(
        "--input",
        default=(
            "/home/peiran/ElectricityPredictionProjectLinux/UHI_Analysis/outputs/"
            "s20240801000000_20240828233000_w20231201000000_20231228233000_"
            "r1km_tp0p5_pb0p6_alt50_tpa0p45_pba0p55_alta30_freq30min_missdrop/"
            "summer_20240801_20240828/analysis_panel_summer_all.csv"
        ),
        help="path to analysis panel CSV or parquet",
    )
    parser.add_argument("--output-dir", default=None, help="output directory (default: <input>/causal_uhi_power)")
    parser.add_argument(
        "--output-suffix",
        default=None,
        help="suffix appended to output directory name (useful for comparing runs)",
    )
    parser.add_argument("--max-lag", type=int, default=6, help="max lag (in 30-min steps)")
    parser.add_argument(
        "--lag-bin-size",
        type=int,
        default=1,
        help="aggregate lags into bins (e.g., 2 means 1-2,3-4); 1 keeps original lags",
    )
    parser.add_argument(
        "--lag-bin-agg",
        choices=["mean", "sum"],
        default="mean",
        help="aggregation within lag bins (mean or sum)",
    )
    parser.add_argument(
        "--use-almon",
        action="store_true",
        help="use Almon polynomial lag terms instead of individual lags",
    )
    parser.add_argument(
        "--almon-degree",
        type=int,
        default=2,
        help="degree for Almon lag polynomial (used with --use-almon)",
    )
    parser.add_argument("--alpha", type=float, default=0.05, help="significance level")
    parser.add_argument(
        "--zero-power-policy",
        choices=["auto", "keep", "drop"],
        default="drop",
        help="how to handle zero power_allused (auto keeps unless zeros are common in daytime)",
    )
    parser.add_argument(
        "--outlier-policy",
        choices=["auto", "none", "drop", "winsorize"],
        default="auto",
        help="how to handle outliers for selected columns",
    )
    parser.add_argument(
        "--outlier-quantiles",
        type=float,
        nargs=2,
        default=(0.005, 0.995),
        metavar=("LOW_Q", "HIGH_Q"),
        help="quantiles used for outlier detection",
    )
    parser.add_argument(
        "--time-fe",
        choices=["hour", "date", "timestamp", "none"],
        default="hour",
        help="time fixed effects for panel regression",
    )
    parser.add_argument(
        "--controls",
        default=",".join(DEFAULT_CONTROLS),
        help="comma-separated control variables",
    )
    parser.add_argument(
        "--drop-t-urban",
        action="store_true",
        help="remove t_urban from controls if present",
    )
    parser.add_argument(
        "--region-filter",
        default=None,
        help="comma-separated region tags (tokyo_center,tokyo_other,chiba,saitama,kanagawa)",
    )
    parser.add_argument(
        "--region-map-csv",
        default=None,
        help="path to mainland_stations.csv used for station-region mapping",
    )
    parser.add_argument(
        "--drop-missing-col-threshold",
        type=float,
        default=0.95,
        help="drop columns with missing rate above this threshold",
    )
    parser.add_argument(
        "--uhi-positive-only",
        action="store_true",
        help="keep only rows with uhi > 0",
    )
    parser.add_argument(
        "--max-meshes",
        type=int,
        default=None,
        help="optional cap on number of meshes (for quick runs)",
    )
    parser.add_argument(
        "--aggregate-by",
        choices=["mesh", "station"],
        default="mesh",
        help="aggregate panel by station (station,time) instead of per-mesh",
    )
    parser.add_argument(
        "--power-col",
        default=POWER_COL,
        help="power column name to use as EC variable",
    )
    parser.add_argument(
        "--power-time-shift",
        type=int,
        default=0,
        help=(
            "shift power-series columns by N steps within lag-group before modeling "
            "(positive means use earlier recorded power at current timestamp)"
        ),
    )
    parser.add_argument(
        "--power-time-shift-scope",
        choices=["all", "power_to_thermal"],
        default="all",
        help=(
            "scope for --power-time-shift: "
            "'all' shifts original power columns globally; "
            "'power_to_thermal' shifts only power regressors used in thermal equation"
        ),
    )
    parser.add_argument(
        "--thermal-col",
        default=UHI_COL,
        help="thermal variable used in place of UHI (e.g., uhi or t_urban)",
    )
    parser.add_argument(
        "--power-uhi-cols",
        default=None,
        help="comma-separated power columns to use as lagged regressors in UHI equation (default: power-col only)",
    )
    parser.add_argument(
        "--entity-col",
        default="mesh_id",
        help="column used for entity fixed effects (default: mesh_id)",
    )
    parser.add_argument(
        "--lag-group-col",
        default="mesh_id",
        help="column used to build lag features (default: mesh_id)",
    )
    parser.add_argument(
        "--cluster-col",
        default=None,
        help="column used for clustered standard errors (default: entity-col)",
    )
    parser.add_argument(
        "--also-station",
        action="store_true",
        help="also run station-aggregated analysis and save to causal_uhi_power_station",
    )
    parser.add_argument(
        "--station-output-dir",
        default=None,
        help="output directory for station-aggregated run (default: <input>/causal_uhi_power_station)",
    )
    parser.add_argument(
        "--temp-bins",
        type=str,
        default=DEFAULT_TEMP_BINS,
        help="Comma-separated t_urban bins for heterogeneity.",
    )
    parser.add_argument(
        "--min-obs",
        type=int,
        default=200,
        help="Skip split subsets with fewer than this many rows.",
    )
    parser.add_argument(
        "--skip-splits",
        action="store_true",
        help="Skip time/station/temp split regressions.",
    )
    parser.add_argument(
        "--time-window-granger",
        action="store_true",
        help="Run Granger tests for each time window split.",
    )
    parser.add_argument(
        "--compare-eda",
        action="store_true",
        help="Generate a one-page comparison of EDA lag-corr vs causal lag effects (time windows only).",
    )
    parser.add_argument(
        "--eda-dir",
        type=str,
        default=None,
        help="Path to analysis3/eda_corr directory (default: <input_parent>/analysis3/eda_corr).",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="skip visualization outputs",
    )
    return parser.parse_args()


def load_panel(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path)
    if "time" in df.columns:
        df["time"] = pd.to_datetime(df["time"])
    return df


def _sanitize_output_suffix(text: Optional[str]) -> str:
    if not text:
        return ""
    safe = []
    for ch in str(text):
        if ch.isalnum() or ch in {"-", "_"}:
            safe.append(ch)
        else:
            safe.append("_")
    return "".join(safe).strip("_") or "tag"


def _resolve_outlier_cols(thermal_col: str) -> List[str]:
    resolved = []
    for col in DEFAULT_OUTLIER_COLS:
        if col == "uhi":
            resolved.append(thermal_col)
        else:
            resolved.append(col)
    # keep order but deduplicate
    return list(dict.fromkeys(resolved))


def apply_power_time_shift(
    df: pd.DataFrame,
    shift_steps: int,
    lag_group_col: str,
    power_col: str,
    power_uhi_cols: List[str],
) -> Tuple[pd.DataFrame, List[str]]:
    if shift_steps == 0:
        return df, []
    if lag_group_col not in df.columns:
        raise ValueError(f"lag_group_col '{lag_group_col}' not found for power-time-shift")
    if "time" not in df.columns:
        raise ValueError("time column missing for power-time-shift")

    power_candidates = [
        power_col,
        "power_allused",
        "power_buy",
        "power_sell",
        "power_selfpvuse",
        *power_uhi_cols,
    ]
    shift_cols = [c for c in dict.fromkeys(power_candidates) if c in df.columns]
    if not shift_cols:
        return df, []

    out = df.sort_values([lag_group_col, "time"]).copy()
    grp = out.groupby(lag_group_col, sort=False)
    for col in shift_cols:
        out[col] = grp[col].shift(shift_steps)

    log_lines = [f"power_time_shift_steps: {shift_steps}", f"power_shift_columns: {shift_cols}"]
    return out, log_lines


def apply_power_time_shift_for_regressors(
    df: pd.DataFrame,
    shift_steps: int,
    lag_group_col: str,
    power_uhi_cols: List[str],
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    if shift_steps == 0:
        return df, power_uhi_cols, []
    if lag_group_col not in df.columns:
        raise ValueError(f"lag_group_col '{lag_group_col}' not found for power-time-shift")
    if "time" not in df.columns:
        raise ValueError("time column missing for power-time-shift")

    source_cols = [c for c in dict.fromkeys(power_uhi_cols) if c in df.columns]
    if not source_cols:
        return df, power_uhi_cols, []

    out = df.sort_values([lag_group_col, "time"]).copy()
    grp = out.groupby(lag_group_col, sort=False)
    shifted_cols = []
    mapping = []
    for col in source_cols:
        shifted_col = f"{col}_shift{shift_steps}_reg"
        out[shifted_col] = grp[col].shift(shift_steps)
        shifted_cols.append(shifted_col)
        mapping.append(f"{col}->{shifted_col}")

    unresolved = [c for c in power_uhi_cols if c not in source_cols]
    effective_cols = shifted_cols + unresolved
    log_lines = [
        f"power_time_shift_steps: {shift_steps}",
        "power_time_shift_scope: power_to_thermal",
        f"power_regressor_shift_mapping: {mapping}",
        f"power_uhi_cols_effective: {effective_cols}",
    ]
    return out, effective_cols, log_lines


def _parse_region_filter(text: Optional[str]) -> List[str]:
    if not text:
        return []
    tags = [t.strip().lower() for t in str(text).split(",") if t.strip()]
    unknown = sorted(set(tags) - set(REGION_TAGS))
    if unknown:
        raise SystemExit(f"unknown region tags: {unknown} (valid: {REGION_TAGS})")
    return tags


def _default_region_map_path(input_path: Path) -> Path:
    return input_path.parent.parent / "subset" / "mainland_stations.csv"


def _build_station_region_map() -> dict:
    tokyo_center = {
        "Tokyo",
        "Nerima",
        "Setagaya",
        "Edogawa Rinkai",
        "Haneda",
    }
    tokyo_other = {
        "Fuchu",
        "Hachioji",
        "Ome",
        "Ogochi",
        "Ozawa",
    }
    chiba = {
        "Abiko",
        "Chiba",
        "Choshi",
        "Funabashi",
        "Kamogawa",
        "Katori",
        "Katsuura",
        "Kisarazu",
        "Kyonan",
        "Mobara",
        "Narita",
        "Otaki",
        "Sakahata",
        "Sakura",
        "Tateyama",
        "Tonosho",
        "Ushiku",
        "Yokoshibahikari",
    }
    saitama = {
        "Chichibu",
        "Hanno",
        "Hatoyama",
        "Kamiyoshida",
        "Konosu",
        "Koshigaya",
        "Kuki",
        "Kumagaya",
        "Mitsumine",
        "Saitama",
        "Tokigawa",
        "Tokorozawa",
        "Urayama",
        "Yorii",
    }
    kanagawa = {
        "Ebina",
        "Hakone",
        "Hiratsuka",
        "Hiyoshi",
        "Miura",
        "Odawara",
        "Sagamihara Chuo",
        "Sagamiko",
        "Tanzawako",
        "Tsujido",
        "Yokohama",
    }
    mapping = {}
    for name in tokyo_center:
        mapping[name] = "tokyo_center"
    for name in tokyo_other:
        mapping[name] = "tokyo_other"
    for name in chiba:
        mapping[name] = "chiba"
    for name in saitama:
        mapping[name] = "saitama"
    for name in kanagawa:
        mapping[name] = "kanagawa"
    return mapping


def filter_by_region(
    df: pd.DataFrame,
    input_path: Path,
    region_tags: List[str],
    region_map_csv: Optional[str],
) -> Tuple[pd.DataFrame, dict]:
    if not region_tags:
        return df, {"reason": "no region filter"}
    if "station" not in df.columns:
        return df, {"reason": "station column missing"}

    map_path = Path(region_map_csv) if region_map_csv else _default_region_map_path(input_path)
    if not map_path.exists():
        return df, {"reason": f"region map missing: {map_path}"}

    meta = pd.read_csv(map_path)
    station_map = _build_station_region_map()
    meta = meta.copy()
    meta["region"] = meta["station_en"].map(station_map)

    missing_region = meta[meta["region"].isna()]["station_en"].astype(str).tolist()
    region_map = meta.set_index("station_en")["region"]

    merged = df.merge(
        region_map.rename("region"),
        left_on="station",
        right_index=True,
        how="left",
    )
    missing_station = merged.loc[merged["region"].isna(), "station"].dropna().astype(str).unique().tolist()

    before = len(merged)
    filtered = merged[merged["region"].isin(region_tags)].copy()
    after = len(filtered)

    meta_info = {
        "region_tags": region_tags,
        "rows_before": before,
        "rows_after": after,
        "missing_region_stations": missing_region,
        "missing_station_in_map": missing_station,
        "region_map_path": str(map_path),
    }
    return filtered, meta_info


def aggregate_by_station(df: pd.DataFrame) -> pd.DataFrame:
    if "station" not in df.columns:
        print("aggregate_by=station requested but station column missing; keeping mesh-level data")
        return df
    if "time" not in df.columns:
        print("aggregate_by=station requested but time column missing; keeping mesh-level data")
        return df

    sum_cols = [
        POWER_COL,
        "power_buy",
        "power_sell",
        "power_selfpvuse",
        "contract_num",
        "mobility",
    ]
    mean_cols = [
        UHI_COL,
        "t_urban",
        "precip_mm",
        "wind_speed_mps",
        "humidity",
    ]
    agg = {}
    for col in sum_cols:
        if col in df.columns:
            agg[col] = "sum"
    for col in mean_cols:
        if col in df.columns:
            agg[col] = "mean"

    grouped = df.groupby(["station", "time"], as_index=False).agg(agg)
    grouped["mesh_id"] = grouped["station"].astype(str)
    grouped["time"] = pd.to_datetime(grouped["time"])
    grouped["hour"] = grouped["time"].dt.hour
    grouped["dow"] = grouped["time"].dt.dayofweek
    grouped["is_weekend"] = (grouped["dow"] >= 5).astype(int)
    grouped["date"] = grouped["time"].dt.normalize()
    return grouped


def ensure_output_dir(
    input_path: Path, output_dir: Optional[str], aggregate_by: str, output_suffix: Optional[str]
) -> Path:
    if output_dir:
        out_dir = Path(output_dir)
    else:
        suffix = "station" if aggregate_by == "station" else "mesh"
        out_dir = input_path.parent / f"causal_uhi_power_{suffix}"
    safe_suffix = _sanitize_output_suffix(output_suffix)
    if safe_suffix:
        out_dir = out_dir.parent / f"{out_dir.name}_{safe_suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def quality_report(df: pd.DataFrame, numeric_cols: List[str]) -> pd.DataFrame:
    rows = []
    for col in numeric_cols:
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors="coerce")
        rows.append(
            {
                "column": col,
                "count": int(s.shape[0]),
                "missing": int(s.isna().sum()),
                "missing_rate": float(s.isna().mean()),
                "sentinel": int((s == SENTINEL).sum()),
                "zero": int((s == 0).sum()),
                "negative": int((s < 0).sum()),
                "min": float(s.min()) if not s.dropna().empty else np.nan,
                "p1": float(s.quantile(0.01)) if not s.dropna().empty else np.nan,
                "p5": float(s.quantile(0.05)) if not s.dropna().empty else np.nan,
                "median": float(s.quantile(0.5)) if not s.dropna().empty else np.nan,
                "p95": float(s.quantile(0.95)) if not s.dropna().empty else np.nan,
                "p99": float(s.quantile(0.99)) if not s.dropna().empty else np.nan,
                "max": float(s.max()) if not s.dropna().empty else np.nan,
            }
        )
    return pd.DataFrame(rows)


def zero_rate_by_hour(df: pd.DataFrame, power_col: str) -> pd.DataFrame:
    if "hour" in df.columns:
        hours = df["hour"]
    else:
        hours = df["time"].dt.hour
    tmp = df.copy()
    tmp["hour"] = hours
    grp = tmp.groupby("hour")[power_col]
    out = grp.apply(lambda x: float((x == 0).mean())).reset_index(name="zero_rate")
    out["n_obs"] = grp.size().values
    return out


def zero_rate_by_mesh(df: pd.DataFrame, power_col: str) -> pd.DataFrame:
    grp = df.groupby("mesh_id")[power_col]
    out = grp.apply(lambda x: float((x == 0).mean())).reset_index(name="zero_rate")
    out["n_obs"] = grp.size().values
    return out.sort_values("zero_rate", ascending=False)


def outlier_summary(df: pd.DataFrame, cols: List[str], q_low: float, q_high: float) -> pd.DataFrame:
    rows = []
    for col in cols:
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if s.empty:
            continue
        lo = float(s.quantile(q_low))
        hi = float(s.quantile(q_high))
        tail_rate = float(((s < lo) | (s > hi)).mean())
        rows.append({"column": col, "q_low": lo, "q_high": hi, "tail_rate": tail_rate})
    return pd.DataFrame(rows)


def decide_zero_policy(df: pd.DataFrame, power_col: str) -> Tuple[str, dict]:
    if power_col not in df.columns:
        return "keep", {"reason": "missing power column"}
    hours = df["hour"] if "hour" in df.columns else df["time"].dt.hour
    zero_mask = df[power_col] == 0
    zero_rate = float(zero_mask.mean())
    daytime = (hours >= 9) & (hours <= 17)
    daytime_zero_rate = float(zero_mask[daytime].mean()) if daytime.any() else zero_rate
    if zero_rate > 0.05 and daytime_zero_rate > 0.01:
        return "drop", {"zero_rate": zero_rate, "daytime_zero_rate": daytime_zero_rate}
    return "keep", {"zero_rate": zero_rate, "daytime_zero_rate": daytime_zero_rate}


def decide_outlier_policy(df: pd.DataFrame, cols: List[str], q_low: float, q_high: float) -> Tuple[str, dict]:
    tails = []
    for col in cols:
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if s.empty:
            continue
        lo = s.quantile(q_low)
        hi = s.quantile(q_high)
        tails.append(float(((s < lo) | (s > hi)).mean()))
    if not tails:
        return "none", {"reason": "no outlier columns available"}
    tail_max = max(tails)
    if tail_max >= 0.005:
        return "winsorize", {"max_tail_rate": tail_max}
    return "none", {"max_tail_rate": tail_max}


def apply_cleaning(
    df: pd.DataFrame,
    power_col: str,
    controls: List[str],
    outlier_cols: List[str],
    zero_policy: str,
    outlier_policy: str,
    outlier_quantiles: Tuple[float, float],
    drop_missing_col_threshold: float,
    entity_col: str,
    lag_group_col: str,
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    log_lines = []
    cleaned = df.copy()

    for col in WEATHER_COLS:
        if col in cleaned.columns:
            cleaned.loc[cleaned[col] == SENTINEL, col] = np.nan

    dropped_cols = []
    for col in list(cleaned.columns):
        missing_rate = cleaned[col].isna().mean()
        if missing_rate > drop_missing_col_threshold:
            dropped_cols.append(col)
    if dropped_cols:
        cleaned = cleaned.drop(columns=dropped_cols)
        log_lines.append(f"dropped columns with high missing rate: {sorted(dropped_cols)}")

    controls = [c for c in controls if c in cleaned.columns]

    for col in NONNEGATIVE_COLS:
        if col not in cleaned.columns:
            continue
        neg_mask = cleaned[col] < 0
        neg_count = int(neg_mask.sum())
        if neg_count > 0:
            cleaned.loc[neg_mask, col] = np.nan
            log_lines.append(f"set {neg_count} negative values in {col} to NaN")

    if zero_policy == "drop":
        zero_mask = cleaned[power_col] == 0
        zero_count = int(zero_mask.sum())
        cleaned = cleaned.loc[~zero_mask].copy()
        log_lines.append(f"dropped {zero_count} rows with {power_col} == 0")
    else:
        log_lines.append(f"kept zeros in {power_col}")

    if outlier_policy in {"drop", "winsorize"}:
        q_low, q_high = outlier_quantiles
        for col in outlier_cols:
            if col not in cleaned.columns:
                continue
            s = cleaned[col]
            lo = s.quantile(q_low)
            hi = s.quantile(q_high)
            if outlier_policy == "drop":
                mask = (s >= lo) & (s <= hi)
                dropped = int((~mask).sum())
                cleaned = cleaned.loc[mask].copy()
                log_lines.append(f"dropped {dropped} outliers in {col} outside [{lo:.4f}, {hi:.4f}]")
            else:
                cleaned[col] = s.clip(lower=lo, upper=hi)
                log_lines.append(f"winsorized {col} to [{lo:.4f}, {hi:.4f}]")
    else:
        log_lines.append("no outlier handling applied")

    required = [power_col, UHI_COL, "time"] + controls
    if entity_col and entity_col in cleaned.columns:
        required.append(entity_col)
    if lag_group_col and lag_group_col in cleaned.columns and lag_group_col not in required:
        required.append(lag_group_col)
    required = [c for c in required if c in cleaned.columns]
    before = len(cleaned)
    cleaned = cleaned.dropna(subset=required)
    dropped = before - len(cleaned)
    if dropped:
        log_lines.append(f"dropped {dropped} rows with missing required values")

    return cleaned, log_lines, controls


def build_lags(
    df: pd.DataFrame,
    max_lag: int,
    power_cols: List[str],
    lag_bin_size: int,
    lag_bin_agg: str,
    lag_group_col: str,
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    out = df.sort_values([lag_group_col, "time"]).copy()
    grp = out.groupby(lag_group_col)
    uhi_lags = []
    power_lags = []
    power_cols = [c for c in power_cols if c]
    lag_bin_size = max(1, int(lag_bin_size))
    if lag_bin_size <= 1:
        for k in range(1, max_lag + 1):
            uhi_name = f"uhi_lag{k}"
            out[uhi_name] = grp[UHI_COL].shift(k)
            uhi_lags.append(uhi_name)
        for col in power_cols:
            for k in range(1, max_lag + 1):
                power_name = f"{col}_lag{k}"
                out[power_name] = grp[col].shift(k)
                power_lags.append(power_name)
        return out, uhi_lags, power_lags

    step = lag_bin_size
    for start in range(1, max_lag + 1, step):
        end = min(start + step - 1, max_lag)
        window = f"{start}_{end}"
        uhi_name = f"uhi_lag{window}"
        uhi_shifts = [grp[UHI_COL].shift(i) for i in range(start, end + 1)]
        uhi_stack = pd.concat(uhi_shifts, axis=1)
        out[uhi_name] = uhi_stack.sum(axis=1) if lag_bin_agg == "sum" else uhi_stack.mean(axis=1)
        uhi_lags.append(uhi_name)
        for col in power_cols:
            power_name = f"{col}_lag{window}"
            power_shifts = [grp[col].shift(i) for i in range(start, end + 1)]
            power_stack = pd.concat(power_shifts, axis=1)
            if lag_bin_agg == "sum":
                out[power_name] = power_stack.sum(axis=1)
            else:
                out[power_name] = power_stack.mean(axis=1)
            power_lags.append(power_name)
    return out, uhi_lags, power_lags


def build_almon_terms(
    df: pd.DataFrame,
    max_lag: int,
    power_cols: List[str],
    degree: int,
    lag_group_col: str,
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    out = df.sort_values([lag_group_col, "time"]).copy()
    grp = out.groupby(lag_group_col)
    uhi_terms = []
    power_terms = []
    power_cols = [c for c in power_cols if c]
    degree = max(0, int(degree))
    for deg in range(degree + 1):
        uhi_name = f"uhi_almon{deg}"
        uhi_series = None
        for k in range(1, max_lag + 1):
            weight = k**deg
            uhi_part = grp[UHI_COL].shift(k) * weight
            uhi_series = uhi_part if uhi_series is None else uhi_series + uhi_part
        out[uhi_name] = uhi_series
        uhi_terms.append(uhi_name)
        for col in power_cols:
            power_name = f"{col}_almon{deg}"
            power_series = None
            for k in range(1, max_lag + 1):
                weight = k**deg
                power_part = grp[col].shift(k) * weight
                power_series = power_part if power_series is None else power_series + power_part
            out[power_name] = power_series
            power_terms.append(power_name)
    return out, uhi_terms, power_terms


def two_way_demean(series: pd.Series, entity: pd.Series, time_key: pd.Series) -> pd.Series:
    mean_i = series.groupby(entity).transform("mean")
    mean_t = series.groupby(time_key).transform("mean")
    overall = series.mean()
    return series - mean_i - mean_t + overall


def panel_regression(
    df: pd.DataFrame,
    dep: str,
    max_lag: int,
    controls: List[str],
    time_fe: str,
    power_cols: List[str],
    lag_bin_size: int,
    lag_bin_agg: str,
    use_almon: bool,
    almon_degree: int,
    entity_col: str,
    lag_group_col: str,
    cluster_col: Optional[str],
    return_model: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, sm.regression.linear_model.RegressionResultsWrapper, pd.DataFrame]:
    if use_almon:
        d, uhi_lags, power_lags = build_almon_terms(df, max_lag, power_cols, almon_degree, lag_group_col)
    else:
        d, uhi_lags, power_lags = build_lags(
            df, max_lag, power_cols, lag_bin_size, lag_bin_agg, lag_group_col
        )
    lag_cols = uhi_lags + power_lags
    required = [dep] + lag_cols + controls
    d = d.dropna(subset=required).copy()
    if d.empty:
        return pd.DataFrame()

    if time_fe == "hour":
        time_key = d["time"].dt.hour
    elif time_fe == "date":
        if "date" in d.columns:
            time_key = pd.to_datetime(d["date"]).dt.date
        else:
            time_key = d["time"].dt.date
    elif time_fe == "timestamp":
        time_key = d["time"]
    else:
        time_key = pd.Series(0, index=d.index)

    entity = d[entity_col] if entity_col in d.columns else pd.Series(0, index=d.index)
    y = two_way_demean(d[dep], entity, time_key)
    X = pd.DataFrame({col: two_way_demean(d[col], entity, time_key) for col in lag_cols + controls})
    X = sm.add_constant(X, has_constant="add")

    n_entity = int(entity.nunique()) if not entity.empty else 1
    cluster_series = None
    if cluster_col:
        if cluster_col in d.columns:
            cluster_series = d[cluster_col]
        elif entity_col in d.columns:
            cluster_series = d[entity_col]
    else:
        cluster_series = d[entity_col] if entity_col in d.columns else None

    if cluster_series is not None and int(cluster_series.nunique()) > 1:
        model = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": cluster_series})
    else:
        model = sm.OLS(y, X).fit()

    rows = []
    for col in lag_cols + controls:
        rows.append(
            {
                "dep": dep,
                "var": col,
                "coef": model.params[col],
                "se": model.bse[col],
                "p_value": model.pvalues[col],
                "max_lag": max_lag,
                "n_obs": int(model.nobs),
                "n_mesh": int(n_entity),
                "controls": ",".join(controls) if controls else "none",
            }
        )
    raw_df = pd.DataFrame(rows)
    if use_almon:
        implied_rows = []
        implied_rows.extend(
            _almon_implied_rows(
                model,
                "uhi_",
                max_lag,
                almon_degree,
                dep,
                int(model.nobs),
                int(n_entity),
                controls,
            )
        )
        for pcol in power_cols:
            implied_rows.extend(
                _almon_implied_rows(
                    model,
                    f"{pcol}_",
                    max_lag,
                    almon_degree,
                    dep,
                    int(model.nobs),
                    int(n_entity),
                    controls,
                )
            )
        control_rows = [row for row in rows if row["var"] in controls]
        out_df = pd.DataFrame(implied_rows + control_rows)
    else:
        out_df = raw_df
    if return_model:
        return out_df, model, raw_df
    return out_df


def cumulative_effect_df(
    model: sm.regression.linear_model.RegressionResultsWrapper,
    lag_prefix: str,
    max_lag: int,
    alpha: float,
) -> pd.DataFrame:
    rows = []
    terms = []
    for name in model.params.index:
        window = _parse_lag_window(name, lag_prefix)
        if window:
            terms.append((window, name))
    if not terms:
        almon_prefix = lag_prefix.replace("lag", "almon")
        degree = _almon_degree_from_params(model, almon_prefix)
        if degree is None:
            return pd.DataFrame()
        params = list(model.params.index)
        param_index = {name: idx for idx, name in enumerate(params)}
        degree_index = {}
        for deg in range(degree + 1):
            name = f"{almon_prefix}{deg}"
            if name not in param_index:
                return pd.DataFrame()
            degree_index[deg] = param_index[name]
        for k in range(1, max_lag + 1):
            weights = np.zeros(len(params))
            for deg, idx in degree_index.items():
                weights[idx] = sum(i**deg for i in range(1, k + 1))
            t_res = model.t_test(weights)
            effect = float(np.asarray(t_res.effect).squeeze())
            ci = np.asarray(t_res.conf_int(alpha=alpha)).reshape(-1)
            ci_low, ci_high = ci[0], ci[1]
            rows.append(
                {
                    "Lag": k,
                    "Cumulative_Coef": effect,
                    "Lower_CI": float(ci_low),
                    "Upper_CI": float(ci_high),
                }
            )
        return pd.DataFrame(rows)
    terms = sorted(terms, key=lambda x: x[0][0])
    used = []
    for window, name in terms:
        used.append(name)
        hypothesis = " + ".join(used) + " = 0"
        t_res = model.t_test(hypothesis)
        effect = float(np.asarray(t_res.effect).squeeze())
        ci = np.asarray(t_res.conf_int(alpha=alpha)).reshape(-1)
        ci_low, ci_high = ci[0], ci[1]
        rows.append(
            {
                "Lag": window[1],
                "Cumulative_Coef": effect,
                "Lower_CI": float(ci_low),
                "Upper_CI": float(ci_high),
            }
        )
    return pd.DataFrame(rows)


def plot_cumulative_effect(
    df: pd.DataFrame,
    out_dir: Path,
    file_prefix: str,
    title_suffix: str = "",
):
    if df.empty:
        return
    df.to_csv(out_dir / f"{file_prefix}_cumulative_effect.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(df["Lag"], df["Cumulative_Coef"], marker="o", linewidth=1.2, color="C0")
    ax.fill_between(df["Lag"], df["Lower_CI"], df["Upper_CI"], color="C0", alpha=0.2)
    sig = (df["Lower_CI"] > 0) | (df["Upper_CI"] < 0)
    ax.scatter(
        df["Lag"],
        df["Cumulative_Coef"],
        s=40,
        c=np.where(sig, "#d62728", "#bdbdbd"),
        edgecolor="#333333",
        zorder=3,
    )
    ax.axhline(0, color="black", linestyle="--", linewidth=1)

    title = "Cumulative effect"
    if title_suffix:
        title = f"{title} - {title_suffix}"
    ax.set_title(title)
    ax.set_xlabel("lag")
    ax.set_ylabel("coef (with 95% CI)")
    ax.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="none",
                markersize=6,
                markerfacecolor="#d62728",
                markeredgecolor="#333333",
                label="p < 0.05",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="none",
                markersize=6,
                markerfacecolor="#bdbdbd",
                markeredgecolor="#333333",
                label="p >= 0.05",
            ),
        ],
        frameon=False,
    )

    fig.tight_layout()
    fig.savefig(out_dir / f"{file_prefix}_cumulative_effect.png", dpi=160)
    plt.close(fig)


def granger_mesh(df: pd.DataFrame, max_lag: int, power_col: str, alpha: float) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for mesh_id, sub in df.groupby("mesh_id"):
        sub = sub.sort_values("time")
        sub = sub[[power_col, UHI_COL]].dropna().copy()
        if len(sub) < max_lag * 5:
            continue
        if sub[power_col].nunique() < 2 or sub[UHI_COL].nunique() < 2:
            continue
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="verbose is deprecated", category=FutureWarning)
            res_uhi = grangercausalitytests(sub[[power_col, UHI_COL]], max_lag, verbose=False)
            res_pow = grangercausalitytests(sub[[UHI_COL, power_col]], max_lag, verbose=False)
        for lag in range(1, max_lag + 1):
            rows.append(
                {
                    "mesh_id": mesh_id,
                    "direction": "UHI_to_power",
                    "lag": lag,
                    "p_value": res_uhi[lag][0]["ssr_ftest"][1],
                }
            )
            rows.append(
                {
                    "mesh_id": mesh_id,
                    "direction": "power_to_UHI",
                    "lag": lag,
                    "p_value": res_pow[lag][0]["ssr_ftest"][1],
                }
            )

    res_df = pd.DataFrame(rows)
    if res_df.empty:
        return res_df, pd.DataFrame()

    res_df["p_fdr"] = np.nan
    for (direction, lag), sub in res_df.groupby(["direction", "lag"]):
        p_adj = multipletests(sub["p_value"].values, method="fdr_bh")[1]
        res_df.loc[sub.index, "p_fdr"] = p_adj

    summary = (
        res_df.groupby(["direction", "lag"])
        .apply(
            lambda x: pd.Series(
                {
                    "n_mesh": int(x["mesh_id"].nunique()),
                    "sig_rate": float((x["p_fdr"] < alpha).mean()),
                    "min_p_fdr": float(x["p_fdr"].min()),
                }
            )
        )
        .reset_index()
    )
    return res_df, summary


def aggregate_station_time_for_granger(df: pd.DataFrame) -> pd.DataFrame:
    if "station" not in df.columns:
        return pd.DataFrame()
    agg = {UHI_COL: "mean", POWER_COL: "sum"}
    out = df.groupby(["station", "time"], as_index=False).agg(agg)
    return out


def granger_station(df: pd.DataFrame, max_lag: int, power_col: str, alpha: float) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if df.empty or "station" not in df.columns:
        return pd.DataFrame(), pd.DataFrame()
    rows = []
    for station, sub in df.groupby("station"):
        sub = sub.sort_values("time")
        sub = sub[[power_col, UHI_COL]].dropna().copy()
        if len(sub) < max_lag * 5:
            continue
        if sub[power_col].nunique() < 2 or sub[UHI_COL].nunique() < 2:
            continue
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="verbose is deprecated", category=FutureWarning)
            res_uhi = grangercausalitytests(sub[[power_col, UHI_COL]], max_lag, verbose=False)
            res_pow = grangercausalitytests(sub[[UHI_COL, power_col]], max_lag, verbose=False)
        for lag in range(1, max_lag + 1):
            rows.append(
                {
                    "station": station,
                    "direction": "UHI_to_power",
                    "lag": lag,
                    "p_value": res_uhi[lag][0]["ssr_ftest"][1],
                }
            )
            rows.append(
                {
                    "station": station,
                    "direction": "power_to_UHI",
                    "lag": lag,
                    "p_value": res_pow[lag][0]["ssr_ftest"][1],
                }
            )

    res_df = pd.DataFrame(rows)
    if res_df.empty:
        return res_df, pd.DataFrame()

    res_df["p_fdr"] = np.nan
    for (direction, lag), sub in res_df.groupby(["direction", "lag"]):
        p_adj = multipletests(sub["p_value"].values, method="fdr_bh")[1]
        res_df.loc[sub.index, "p_fdr"] = p_adj

    summary = (
        res_df.groupby(["direction", "lag"])
        .apply(
            lambda x: pd.Series(
                {
                    "n_station": int(x["station"].nunique()),
                    "sig_rate": float((x["p_fdr"] < alpha).mean()),
                    "min_p_fdr": float(x["p_fdr"].min()),
                }
            )
        )
        .reset_index()
    )
    return res_df, summary


def granger_pooled(df: pd.DataFrame, max_lag: int, power_col: str) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    pooled = df.groupby("time")[[power_col, UHI_COL]].mean().dropna()
    if len(pooled) < max_lag * 5:
        return pd.DataFrame()
    if pooled[power_col].nunique() < 2 or pooled[UHI_COL].nunique() < 2:
        return pd.DataFrame()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="verbose is deprecated", category=FutureWarning)
        res_uhi = grangercausalitytests(pooled[[power_col, UHI_COL]], max_lag, verbose=False)
        res_pow = grangercausalitytests(pooled[[UHI_COL, power_col]], max_lag, verbose=False)
    rows = []
    for lag in range(1, max_lag + 1):
        rows.append(
            {
                "direction": "UHI_to_power",
                "lag": lag,
                "p_value": res_uhi[lag][0]["ssr_ftest"][1],
            }
        )
        rows.append(
            {
                "direction": "power_to_UHI",
                "lag": lag,
                "p_value": res_pow[lag][0]["ssr_ftest"][1],
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["p_fdr"] = np.nan
    for direction, sub in out.groupby("direction"):
        p_adj = multipletests(sub["p_value"].values, method="fdr_bh")[1]
        out.loc[sub.index, "p_fdr"] = p_adj
    return out


def _parse_lag_window(text: str, prefix: str) -> Optional[Tuple[int, int]]:
    base = prefix if prefix.endswith("lag") else f"{prefix}lag"
    match = re.search(rf"{re.escape(base)}(\d+)(?:_(\d+))?$", str(text))
    if not match:
        return None
    start = int(match.group(1))
    end = int(match.group(2) or start)
    return start, end


def _extract_lag(series: pd.Series, prefix: str) -> pd.Series:
    base = prefix if prefix.endswith("lag") else f"{prefix}lag"
    parts = series.str.extract(rf"{re.escape(base)}(\d+)(?:_(\d+))?$")
    start = pd.to_numeric(parts[0], errors="coerce")
    end = pd.to_numeric(parts[1], errors="coerce").fillna(start)
    return (start + end) / 2


def _almon_degree_from_params(
    model: sm.regression.linear_model.RegressionResultsWrapper, almon_prefix: str
) -> Optional[int]:
    degrees = []
    for name in model.params.index:
        match = re.search(rf"{re.escape(almon_prefix)}(\d+)$", str(name))
        if match:
            degrees.append(int(match.group(1)))
    if not degrees:
        return None
    return max(degrees)


def _almon_implied_rows(
    model: sm.regression.linear_model.RegressionResultsWrapper,
    prefix: str,
    max_lag: int,
    degree: int,
    dep: str,
    n_obs: int,
    n_mesh: int,
    controls: List[str],
) -> List[dict]:
    params = list(model.params.index)
    param_index = {name: idx for idx, name in enumerate(params)}
    weights_meta = []
    for deg in range(degree + 1):
        name = f"{prefix}almon{deg}"
        if name not in param_index:
            return []
        weights_meta.append((deg, param_index[name]))

    rows = []
    for k in range(1, max_lag + 1):
        weights = np.zeros(len(params))
        for deg, idx in weights_meta:
            weights[idx] = k**deg
        t_res = model.t_test(weights)
        effect = float(np.asarray(t_res.effect).squeeze())
        if hasattr(t_res, "sd") and t_res.sd is not None:
            se = float(np.asarray(t_res.sd).squeeze())
        else:
            se = float(np.asarray(t_res.stderr).squeeze())
        p_value = float(np.asarray(t_res.pvalue).squeeze())
        rows.append(
            {
                "dep": dep,
                "var": f"{prefix}lag{k}",
                "coef": effect,
                "se": se,
                "p_value": p_value,
                "max_lag": max_lag,
                "n_obs": int(n_obs),
                "n_mesh": int(n_mesh),
                "controls": ",".join(controls) if controls else "none",
            }
        )
    return rows


def _parse_bins(text: str) -> List[float]:
    parts = [p.strip() for p in text.split(",") if p.strip()]
    return [float(p) for p in parts]


def _infer_season(df: pd.DataFrame, input_path: Optional[Path]) -> str:
    name = str(input_path).lower() if input_path else ""
    if "winter" in name:
        return "winter"
    if "summer" in name:
        return "summer"
    if "time" in df.columns:
        months = pd.to_datetime(df["time"], errors="coerce").dt.month.dropna()
        if not months.empty:
            winter_rate = float(months.isin([12, 1, 2]).mean())
            summer_rate = float(months.isin([6, 7, 8]).mean())
            if winter_rate >= 0.5:
                return "winter"
            if summer_rate >= 0.5:
                return "summer"
    return "unknown"


def _bin_labels(bins: List[float]) -> List[str]:
    labels = []
    for i in range(len(bins) - 1):
        labels.append(f"{bins[i]:g}-{bins[i + 1]:g}")
    return labels


def _filter_time_window(df: pd.DataFrame, start_hour: int | None, end_hour: int | None) -> pd.DataFrame:
    if start_hour is None:
        return df
    out = df.copy()
    if "hour" not in out.columns:
        out["hour"] = out["time"].dt.hour
    if start_hour < end_hour:
        return out[(out["hour"] >= start_hour) & (out["hour"] < end_hour)].copy()
    return out[(out["hour"] >= start_hour) | (out["hour"] < end_hour)].copy()


def _sanitize_label(text: str) -> str:
    safe = []
    for ch in str(text):
        if ch.isalnum() or ch in {"-", "_"}:
            safe.append(ch)
        else:
            safe.append("_")
    return "".join(safe).strip("_") or "unknown"


def _thermal_display_name() -> str:
    name = str(UHI_COL).strip()
    key = name.lower()
    if key == "t_urban":
        return "T-Urban"
    if key == "uhi":
        return "UHI"
    return name


def summarize_uhi_effects(panel_df: pd.DataFrame, alpha: float) -> Optional[dict]:
    sub = panel_df[panel_df["var"].str.startswith("uhi_lag")].copy()
    if sub.empty:
        return None
    min_p = float(sub["p_value"].min())
    sig_rate = float((sub["p_value"] < alpha).mean())
    return {
        "min_p": min_p,
        "sig_rate": sig_rate,
        "n_obs": int(sub["n_obs"].iloc[0]),
        "n_mesh": int(sub["n_mesh"].iloc[0]),
    }


def summarize_lag_effects(panel_df: pd.DataFrame, dep: str, prefix: str, alpha: float) -> Optional[dict]:
    sub = panel_df[(panel_df["dep"] == dep) & panel_df["var"].str.startswith(prefix)].copy()
    if sub.empty:
        return None
    min_p = float(sub["p_value"].min())
    sig_rate = float((sub["p_value"] < alpha).mean())
    return {
        "min_p": min_p,
        "sig_rate": sig_rate,
        "n_obs": int(sub["n_obs"].iloc[0]),
        "n_mesh": int(sub["n_mesh"].iloc[0]),
    }


def plot_lag_effects(
    panel_df: pd.DataFrame,
    dep: str,
    prefix: str,
    out_path: Path,
    title: str,
    alpha: float,
) -> None:
    sub = panel_df[(panel_df["dep"] == dep) & panel_df["var"].str.startswith(prefix)].copy()
    if sub.empty:
        return
    sub["lag"] = _extract_lag(sub["var"], prefix.replace("lag", ""))
    sub = sub.sort_values("lag")
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.errorbar(
        sub["lag"],
        sub["coef"],
        yerr=1.96 * sub["se"],
        marker="o",
        linestyle="-",
        linewidth=1,
    )
    sig = sub["p_value"] < alpha
    ax.scatter(
        sub["lag"],
        sub["coef"],
        s=40,
        c=np.where(sig, "#d62728", "#bdbdbd"),
        edgecolor="#333333",
        zorder=3,
    )
    ax.axhline(0, color="black", linewidth=1)
    ax.set_title(title)
    ax.set_xlabel("lag")
    ax.set_ylabel("coef (with 95% CI)")
    ax.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="none",
                markersize=6,
                markerfacecolor="#d62728",
                markeredgecolor="#333333",
                label=f"p < {alpha:g}",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="none",
                markersize=6,
                markerfacecolor="#bdbdbd",
                markeredgecolor="#333333",
                label=f"p >= {alpha:g}",
            ),
        ],
        frameon=False,
    )
    ax.grid(True, linewidth=0.3, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def run_panel_subset(
    df: pd.DataFrame,
    label: str,
    out_dir: Path,
    max_lag: int,
    controls: List[str],
    time_fe: str,
    alpha: float,
    skip_plots: bool,
    lag_bin_size: int,
    lag_bin_agg: str,
    use_almon: bool,
    almon_degree: int,
    power_uhi_cols: List[str],
    entity_col: str,
    lag_group_col: str,
    cluster_col: Optional[str],
) -> Optional[List[dict]]:
    panel_all = []
    raw_all = []
    models = {}
    res = panel_regression(
        df,
        POWER_COL,
        max_lag,
        controls,
        time_fe,
        [POWER_COL],
        lag_bin_size,
        lag_bin_agg,
        use_almon,
        almon_degree,
        entity_col,
        lag_group_col,
        cluster_col,
        return_model=True,
    )
    if res:
        if len(res) == 3:
            panel_df, model, raw_df = res
            if raw_df is not None and not raw_df.empty:
                raw_all.append(raw_df)
        else:
            panel_df, model = res
        if not panel_df.empty:
            panel_all.append(panel_df)
            models["UHI_to_power"] = model
    res = panel_regression(
        df,
        UHI_COL,
        max_lag,
        controls,
        time_fe,
        power_uhi_cols,
        lag_bin_size,
        lag_bin_agg,
        use_almon,
        almon_degree,
        entity_col,
        lag_group_col,
        cluster_col,
        return_model=True,
    )
    if res:
        if len(res) == 3:
            panel_df, model, raw_df = res
            if raw_df is not None and not raw_df.empty:
                raw_all.append(raw_df)
        else:
            panel_df, model = res
        if not panel_df.empty:
            panel_all.append(panel_df)
            models["power_to_UHI"] = model

    if not panel_all:
        return None
    panel_df = pd.concat(panel_all, ignore_index=True)
    thermal_name = _thermal_display_name()
    out_dir.mkdir(parents=True, exist_ok=True)
    panel_df.to_csv(out_dir / "panel_regression.csv", index=False)
    if raw_all:
        pd.concat(raw_all, ignore_index=True).to_csv(out_dir / "panel_regression_almon_raw.csv", index=False)
    if not skip_plots:
        plot_lag_effects(
            panel_df,
            POWER_COL,
            "uhi_lag",
            out_dir / "panel_uhi_to_power.png",
            f"{label} {thermal_name} -> power",
            alpha,
        )
        for pcol in power_uhi_cols:
            prefix = f"{pcol}_lag"
            file_suffix = "" if pcol == POWER_COL else f"_{pcol}"
            plot_lag_effects(
                panel_df,
                UHI_COL,
                prefix,
                out_dir / f"panel_power_to_uhi{file_suffix}.png",
                f"{label} EC ({pcol}) -> {thermal_name}",
                alpha,
            )
        if "UHI_to_power" in models:
            cum_df = cumulative_effect_df(models["UHI_to_power"], "uhi_lag", max_lag, alpha)
            suffix = f"{label} {thermal_name} -> EC" if label else f"{thermal_name} -> EC"
            plot_cumulative_effect(cum_df, out_dir, "panel_uhi_to_power", title_suffix=suffix)
        if "power_to_UHI" in models:
            for pcol in power_uhi_cols:
                prefix = f"{pcol}_lag"
                file_suffix = "" if pcol == POWER_COL else f"_{pcol}"
                cum_df = cumulative_effect_df(models["power_to_UHI"], prefix, max_lag, alpha)
                suffix = f"{label} EC ({pcol}) -> {thermal_name}" if label else f"EC ({pcol}) -> {thermal_name}"
                plot_cumulative_effect(cum_df, out_dir, f"panel_power_to_uhi{file_suffix}", title_suffix=suffix)
    summaries = []
    summary = summarize_lag_effects(panel_df, POWER_COL, "uhi_lag", alpha)
    if summary:
        summary["subset"] = label
        summary["direction"] = "UHI_to_power"
        summaries.append(summary)
    for pcol in power_uhi_cols:
        summary = summarize_lag_effects(panel_df, UHI_COL, f"{pcol}_lag", alpha)
        if summary:
            summary["subset"] = label
            summary["direction"] = f"{pcol}_to_UHI"
            summaries.append(summary)
    return summaries or None


def plot_eda_causal_compare(
    eda_corr_path: Path,
    split_root: Path,
    out_path: Path,
    alpha: float,
) -> None:
    if not eda_corr_path.exists():
        print("missing EDA corr file:", eda_corr_path)
        return
    eda = pd.read_csv(eda_corr_path)
    if eda.empty or "window" not in eda.columns:
        print("EDA corr file has no data:", eda_corr_path)
        return

    window_order = [name for name, _, _ in TIME_WINDOWS]
    cmap = plt.get_cmap("tab10")
    colors = {name: cmap(idx % cmap.N) for idx, name in enumerate(window_order)}

    all_path = eda_corr_path.parent / "corr_lag_all.csv"
    all_df = None
    if all_path.exists():
        all_df = pd.read_csv(all_path)
    all_panel_path = split_root.parent / "panel_regression.csv"
    all_panel = None
    if all_panel_path.exists():
        all_panel = pd.read_csv(all_panel_path)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=False)
    thermal_name = _thermal_display_name()

    # EDA correlation by lag (thermal leads power: lag >= 0).
    for name in window_order:
        sub = eda[(eda["window"] == name) & (eda["lag"] >= 0)].dropna(subset=["corr"]).sort_values("lag")
        if sub.empty:
            continue
        axes[0, 0].plot(sub["lag"], sub["corr"], marker="o", linewidth=1, label=name, color=colors[name])
    if all_df is not None:
        sub = all_df[all_df["lag"] >= 0].dropna(subset=["corr"]).sort_values("lag")
        if not sub.empty:
            axes[0, 0].plot(
                sub["lag"],
                sub["corr"],
                marker="o",
                linewidth=1.5,
                color="#111111",
                label="all",
            )
    axes[0, 0].axhline(0, color="#333333", linewidth=1)
    axes[0, 0].set_title(f"EDA: {thermal_name} leads power")
    axes[0, 0].set_ylabel("corr")
    axes[0, 0].set_xlabel(f"lag ({thermal_name} -> power)")
    axes[0, 0].grid(True, linewidth=0.3, alpha=0.3)
    axes[0, 0].legend(fontsize=7, frameon=False, ncol=2, loc="best")

    # EDA correlation by lag (power leads thermal: lag < 0).
    for name in window_order:
        sub = eda[(eda["window"] == name) & (eda["lag"] < 0)].dropna(subset=["corr"]).copy()
        if sub.empty:
            continue
        sub["abs_lag"] = sub["lag"].abs()
        sub = sub.sort_values("abs_lag")
        axes[0, 1].plot(sub["abs_lag"], sub["corr"], marker="o", linewidth=1, color=colors[name])
    if all_df is not None:
        sub = all_df[all_df["lag"] < 0].dropna(subset=["corr"]).copy()
        if not sub.empty:
            sub["abs_lag"] = sub["lag"].abs()
            sub = sub.sort_values("abs_lag")
            axes[0, 1].plot(
                sub["abs_lag"],
                sub["corr"],
                marker="o",
                linewidth=1.5,
                color="#111111",
            )
    axes[0, 1].axhline(0, color="#333333", linewidth=1)
    axes[0, 1].set_title(f"EDA: power leads {thermal_name}")
    axes[0, 1].set_ylabel("corr")
    axes[0, 1].set_xlabel(f"lag (power -> {thermal_name})")
    axes[0, 1].grid(True, linewidth=0.3, alpha=0.3)

    # Causal panel effects by lag (thermal -> power).
    for name in window_order:
        panel_path = split_root / "time_windows" / name / "panel_regression.csv"
        if not panel_path.exists():
            continue
        panel_df = pd.read_csv(panel_path)
        sub = panel_df[(panel_df["dep"] == POWER_COL) & panel_df["var"].str.startswith("uhi_lag")].copy()
        if sub.empty:
            continue
        sub["lag"] = _extract_lag(sub["var"], "uhi_")
        sub = sub.sort_values("lag")
        axes[1, 0].plot(sub["lag"], sub["coef"], marker="o", linewidth=1, color=colors[name])
        sig = sub["p_value"] < alpha
        axes[1, 0].scatter(
            sub.loc[sig, "lag"],
            sub.loc[sig, "coef"],
            s=40,
            color=colors[name],
            edgecolor="#333333",
            zorder=3,
        )
    if all_panel is not None:
        sub = all_panel[(all_panel["dep"] == POWER_COL) & all_panel["var"].str.startswith("uhi_lag")].copy()
        if not sub.empty:
            sub["lag"] = _extract_lag(sub["var"], "uhi_")
            sub = sub.sort_values("lag")
            axes[1, 0].plot(sub["lag"], sub["coef"], marker="o", linewidth=1.5, color="#111111")
    axes[1, 0].axhline(0, color="#333333", linewidth=1)
    axes[1, 0].set_title(f"Causal: panel {thermal_name} -> power")
    axes[1, 0].set_xlabel(f"lag ({thermal_name} -> power)")
    axes[1, 0].set_ylabel("coef")
    axes[1, 0].grid(True, linewidth=0.3, alpha=0.3)
    if all_panel is not None:
        axes[1, 0].legend(
            handles=[Line2D([0], [0], color="#111111", marker="o", linestyle="-", label="all")],
            frameon=False,
            loc="best",
        )

    # Causal panel effects by lag (power -> thermal).
    for name in window_order:
        panel_path = split_root / "time_windows" / name / "panel_regression.csv"
        if not panel_path.exists():
            continue
        panel_df = pd.read_csv(panel_path)
        sub = panel_df[(panel_df["dep"] == UHI_COL) & panel_df["var"].str.startswith(f"{POWER_COL}_lag")].copy()
        if sub.empty:
            continue
        sub["lag"] = _extract_lag(sub["var"], f"{POWER_COL}_")
        sub = sub.sort_values("lag")
        axes[1, 1].plot(sub["lag"], sub["coef"], marker="o", linewidth=1, color=colors[name])
        sig = sub["p_value"] < alpha
        axes[1, 1].scatter(
            sub.loc[sig, "lag"],
            sub.loc[sig, "coef"],
            s=40,
            color=colors[name],
            edgecolor="#333333",
            zorder=3,
        )
    if all_panel is not None:
        sub = all_panel[(all_panel["dep"] == UHI_COL) & all_panel["var"].str.startswith(f"{POWER_COL}_lag")].copy()
        if not sub.empty:
            sub["lag"] = _extract_lag(sub["var"], f"{POWER_COL}_")
            sub = sub.sort_values("lag")
            axes[1, 1].plot(sub["lag"], sub["coef"], marker="o", linewidth=1.5, color="#111111")
    axes[1, 1].axhline(0, color="#333333", linewidth=1)
    axes[1, 1].set_title(f"Causal: panel power -> {thermal_name}")
    axes[1, 1].set_xlabel(f"lag (power -> {thermal_name})")
    axes[1, 1].set_ylabel("coef")
    axes[1, 1].grid(True, linewidth=0.3, alpha=0.3)
    if all_panel is not None:
        axes[1, 1].legend(
            handles=[Line2D([0], [0], color="#111111", marker="o", linestyle="-", label="all")],
            frameon=False,
            loc="best",
        )

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_panel_effects(
    panel_df: pd.DataFrame,
    out_dir: Path,
    power_col: str,
    power_uhi_cols: List[str],
    alpha: float,
):
    if panel_df.empty:
        return
    thermal_name = _thermal_display_name()
    n_cols = 1 + max(1, len(power_uhi_cols))
    fig, axes = plt.subplots(1, n_cols, figsize=(5 * n_cols, 4), sharey=False)
    if n_cols == 1:
        axes = [axes]

    left = panel_df[(panel_df["dep"] == power_col) & panel_df["var"].str.startswith("uhi_lag")].copy()
    plot_rows = []
    if not left.empty:
        tmp = left.copy()
        tmp["direction"] = "UHI_to_power"
        tmp["power_col"] = power_col
        plot_rows.append(tmp)
    for pcol in power_uhi_cols:
        sub = panel_df[(panel_df["dep"] == UHI_COL) & panel_df["var"].str.startswith(f"{pcol}_lag")].copy()
        if sub.empty:
            continue
        sub["direction"] = "power_to_UHI"
        sub["power_col"] = pcol
        plot_rows.append(sub)
    if plot_rows:
        pd.concat(plot_rows, ignore_index=True).to_csv(out_dir / "panel_effects_lagged.csv", index=False)
    if not left.empty:
        left["lag"] = _extract_lag(left["var"], "uhi_")
        left = left.sort_values("lag")
        axes[0].errorbar(
            left["lag"],
            left["coef"],
            yerr=1.96 * left["se"],
            marker="o",
            linestyle="-",
            linewidth=1,
        )
        sig = left["p_value"] < alpha
        axes[0].scatter(
            left["lag"],
            left["coef"],
            s=40,
            c=np.where(sig, "#d62728", "#bdbdbd"),
            edgecolor="#333333",
            zorder=3,
        )
    axes[0].axhline(0, color="black", linewidth=1)
    axes[0].set_title(f"{thermal_name} -> EC (panel coeffs)")
    axes[0].set_xlabel("lag")
    axes[0].set_ylabel("coef (with 95% CI)")
    axes[0].legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="none",
                markersize=6,
                markerfacecolor="#d62728",
                markeredgecolor="#333333",
                label=f"p < {alpha:g}",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="none",
                markersize=6,
                markerfacecolor="#bdbdbd",
                markeredgecolor="#333333",
                label=f"p >= {alpha:g}",
            ),
        ],
        frameon=False,
    )

    for idx, pcol in enumerate(power_uhi_cols, start=1):
        ax = axes[idx] if idx < len(axes) else axes[-1]
        right = panel_df[(panel_df["dep"] == UHI_COL) & panel_df["var"].str.startswith(f"{pcol}_lag")].copy()
        if not right.empty:
            right["lag"] = _extract_lag(right["var"], f"{pcol}_")
            right = right.sort_values("lag")
            ax.errorbar(
                right["lag"],
                right["coef"],
                yerr=1.96 * right["se"],
                marker="o",
                linestyle="-",
                linewidth=1,
            )
            sig = right["p_value"] < alpha
            ax.scatter(
                right["lag"],
                right["coef"],
                s=40,
                c=np.where(sig, "#d62728", "#bdbdbd"),
                edgecolor="#333333",
                zorder=3,
            )
        ax.axhline(0, color="black", linewidth=1)
        ax.set_title(f"EC ({pcol}) -> {thermal_name} (panel coeffs)")
        ax.set_xlabel("lag")
        ax.set_ylabel("coef (with 95% CI)")

    fig.tight_layout()
    fig.savefig(out_dir / "panel_effects_lagged.png", dpi=160)
    plt.close(fig)


def plot_granger_summary(summary: pd.DataFrame, out_dir: Path):
    if summary.empty:
        return
    summary.to_csv(out_dir / "granger_sig_rate.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for direction in summary["direction"].unique():
        sub = summary[summary["direction"] == direction].sort_values("lag")
        ax.plot(sub["lag"], sub["sig_rate"], marker="o", linewidth=1, label=direction)
    ax.set_title("Granger significance rate by lag")
    ax.set_xlabel("lag")
    ax.set_ylabel("sig_rate (FDR < alpha)")
    ax.legend()
    ax.grid(True, linewidth=0.3, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "granger_sig_rate.png", dpi=160)
    plt.close(fig)


def plot_binned_uhi_power(df: pd.DataFrame, out_dir: Path, max_lag: int, power_col: str, bins: int = 20):
    if UHI_COL not in df.columns or power_col not in df.columns:
        return
    if "mesh_id" not in df.columns or "time" not in df.columns:
        return

    base = df.sort_values(["mesh_id", "time"]).copy()
    base[f"{power_col}_lag0"] = base[power_col]
    grp = base.groupby("mesh_id")[power_col]
    for k in range(1, max_lag + 1):
        base[f"{power_col}_lag{k}"] = grp.shift(k)

    x = base[UHI_COL]
    if x.empty:
        return
    quantiles = np.linspace(0.02, 0.98, bins + 1)
    edges = np.unique(np.quantile(x.dropna(), quantiles))
    if len(edges) < 3:
        return

    for k in range(0, max_lag + 1):
        y = base[f"{power_col}_lag{k}"]
        if y.empty:
            continue
        tmp = pd.DataFrame({"x": x, "y": y}).dropna()
        if tmp.empty:
            continue
        tmp["bin"] = pd.cut(tmp["x"], bins=edges, include_lowest=True)
        stats = tmp.groupby("bin", observed=True)["y"].agg(["mean", "count"]).reset_index()
        if stats.empty:
            continue
        stats["center"] = stats["bin"].apply(lambda b: b.mid)
        stats = stats.sort_values("center")

        filename = "binned_uhi_power.png" if k == 0 else f"binned_uhi_power_lag{k}.png"
        stats.to_csv(out_dir / (filename.replace(".png", ".csv")), index=False)
        fig, ax = plt.subplots(figsize=(6.5, 4))
        thermal_name = _thermal_display_name()
        ax.plot(stats["center"], stats["mean"], marker="o", linewidth=1)
        ax.set_title(f"Binned mean: {power_col} vs {thermal_name} (lag{k})")
        ax.set_xlabel(f"{thermal_name} (C)")
        ax.set_ylabel(power_col)
        ax.grid(True, linewidth=0.3, alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / filename, dpi=160)
        plt.close(fig)


def _order_temp_bins(labels: list[str]) -> list[str]:
    def key_fn(text: str):
        try:
            return float(str(text).split("-")[0])
        except (ValueError, IndexError):
            return float("inf")
    return sorted(labels, key=key_fn)


def plot_time_temp_summary(split_root: Path, out_dir: Path) -> None:
    time_path = split_root / "panel_summary_time.csv"
    temp_path = split_root / "panel_summary_temp_bin.csv"
    if not time_path.exists() or not temp_path.exists():
        return
    time_df = pd.read_csv(time_path)
    temp_df = pd.read_csv(temp_path)
    if time_df.empty or temp_df.empty:
        return

    time_order = [name for name, _, _ in TIME_WINDOWS]
    time_df = time_df[time_df["subset"].isin(time_order)].copy()
    time_df["subset"] = pd.Categorical(time_df["subset"], categories=time_order, ordered=True)
    time_df = time_df.sort_values("subset")

    temp_order = _order_temp_bins(temp_df["temp_bin"].dropna().unique().tolist())
    temp_df["temp_bin"] = pd.Categorical(temp_df["temp_bin"], categories=temp_order, ordered=True)
    temp_df = temp_df.sort_values("temp_bin")
    combined = pd.concat(
        [
            time_df.assign(group="time_window"),
            temp_df.assign(group="temp_bin"),
        ],
        ignore_index=True,
    )
    combined.to_csv(out_dir / "panel_summary_time_temp.csv", index=False)

    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharey=True)
    thermal_name = _thermal_display_name()
    for direction, color, label in [
        ("UHI_to_power", "C0", f"{thermal_name} -> EC"),
        ("power_to_UHI", "C1", f"EC -> {thermal_name}"),
    ]:
        sub = time_df[time_df["direction"] == direction]
        if not sub.empty:
            axes[0].plot(sub["subset"], sub["sig_rate"], marker="o", linewidth=1, color=color, label=label)
        sub = temp_df[temp_df["direction"] == direction]
        if not sub.empty:
            axes[1].plot(sub["temp_bin"], sub["sig_rate"], marker="o", linewidth=1, color=color, label=label)

    axes[0].set_title("Sig_rate summary by time window")
    axes[0].set_ylabel("sig_rate")
    axes[0].set_ylim(0, 1)
    axes[0].grid(True, linewidth=0.3, alpha=0.3)
    axes[0].legend(frameon=False, loc="best")

    axes[1].set_title("Sig_rate summary by temperature bin")
    axes[1].set_xlabel("t_urban bin")
    axes[1].set_ylabel("sig_rate")
    axes[1].set_ylim(0, 1)
    axes[1].grid(True, linewidth=0.3, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "panel_summary_time_temp.png", dpi=160)
    plt.close(fig)


def plot_split_montage(
    split_root: Path,
    out_dir: Path,
    split_name: str,
    left_file: str,
    right_file: str,
    title: str,
    order: list[str] | None = None,
    out_name: str | None = None,
    data_mode: str | None = None,
    data_left: str | None = None,
    data_right: str | None = None,
    data_out_name: str | None = None,
    panel_power_col: str | None = None,
) -> None:
    base = split_root / split_name
    if not base.exists():
        return

    if order is None:
        dirs = [d for d in sorted(base.iterdir()) if d.is_dir()]
    else:
        dirs = []
        for name in order:
            d = base / str(name)
            if d.is_dir():
                dirs.append(d)
    if not dirs:
        return
    thermal_name = _thermal_display_name()

    def to_rgb(image: np.ndarray) -> np.ndarray:
        if image.ndim == 2:
            image = np.stack([image] * 3, axis=2)
        if image.shape[2] == 4:
            image = image[:, :, :3]
        if image.dtype.kind in {"u", "i"}:
            return image.astype(np.float32) / 255.0
        return image.astype(np.float32)

    rows = []
    default_w = 360
    default_h = 220
    for d in dirs:
        left_path = d / left_file
        right_path = d / right_file
        left_img = to_rgb(plt.imread(left_path)) if left_path.exists() else None
        right_img = to_rgb(plt.imread(right_path)) if right_path.exists() else None
        left_w = left_img.shape[1] if left_img is not None else (right_img.shape[1] if right_img is not None else default_w)
        right_w = right_img.shape[1] if right_img is not None else left_w
        left_h = left_img.shape[0] if left_img is not None else default_h
        right_h = right_img.shape[0] if right_img is not None else default_h
        row_h = max(left_h, right_h)
        rows.append(
            {
                "dir": d,
                "left_img": left_img,
                "right_img": right_img,
                "left_w": left_w,
                "right_w": right_w,
                "row_h": row_h,
                "left_path": left_path,
                "right_path": right_path,
            }
        )

    left_col_w = max(r["left_w"] for r in rows)
    right_col_w = max(r["right_w"] for r in rows)
    gap_col = 20
    gap_row = 20
    margin_left = 140
    margin_top = 40
    margin_right = 20
    margin_bottom = 20
    total_w = margin_left + margin_right + left_col_w + gap_col + right_col_w
    total_h = margin_top + margin_bottom + sum(r["row_h"] for r in rows) + gap_row * (len(rows) - 1)
    canvas = np.ones((int(total_h), int(total_w), 3), dtype=np.float32)

    fig, ax = plt.subplots(1, 1, figsize=(10, max(2.6 * len(rows), 3)))
    y_cursor = margin_top
    label_items = []
    missing_items = []
    for r in rows:
        row_h = r["row_h"]
        left_x = margin_left + (left_col_w - r["left_w"]) // 2
        right_x = margin_left + left_col_w + gap_col + (right_col_w - r["right_w"]) // 2
        left_y = y_cursor + (row_h - (r["left_img"].shape[0] if r["left_img"] is not None else default_h)) // 2
        right_y = y_cursor + (row_h - (r["right_img"].shape[0] if r["right_img"] is not None else default_h)) // 2

        if r["left_img"] is not None:
            h, w = r["left_img"].shape[:2]
            canvas[left_y : left_y + h, left_x : left_x + w, :] = r["left_img"]
        else:
            missing_items.append((left_x + r["left_w"] / 2, y_cursor + row_h / 2, f"missing {r['left_path'].name}"))
        if r["right_img"] is not None:
            h, w = r["right_img"].shape[:2]
            canvas[right_y : right_y + h, right_x : right_x + w, :] = r["right_img"]
        else:
            missing_items.append((right_x + r["right_w"] / 2, y_cursor + row_h / 2, f"missing {r['right_path'].name}"))

        label_items.append((margin_left - 10, y_cursor + row_h / 2, r["dir"].name))
        y_cursor += row_h + gap_row

    ax.imshow(canvas)
    ax.set_axis_off()

    col_y = margin_top / 2
    ax.text(margin_left + left_col_w / 2, col_y, f"{thermal_name} -> EC", ha="center", va="center", fontsize=9)
    ax.text(
        margin_left + left_col_w + gap_col + right_col_w / 2,
        col_y,
        f"EC -> {thermal_name}",
        ha="center",
        va="center",
        fontsize=9,
    )
    for x, y, text in label_items:
        ax.text(x, y, text, ha="right", va="center", fontsize=8)
    for x, y, text in missing_items:
        ax.text(x, y, text, ha="center", va="center", fontsize=8)

    fig.suptitle(title, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    name = out_name or f"{split_name}_montage.png"
    fig.savefig(out_dir / name, dpi=160)
    plt.close(fig)

    if data_mode:
        panel_power = panel_power_col or POWER_COL
        csv_name = data_out_name or name.replace(".png", ".csv")
        rows = []
        for d in dirs:
            if data_mode == "panel":
                panel_path = d / "panel_regression.csv"
                if not panel_path.exists():
                    continue
                df = pd.read_csv(panel_path)
                left = df[(df["dep"] == POWER_COL) & df["var"].str.startswith("uhi_lag")].copy()
                right = df[(df["dep"] == UHI_COL) & df["var"].str.startswith(f"{panel_power}_lag")].copy()
                if not left.empty:
                    left["direction"] = "UHI_to_power"
                    left["subset"] = d.name
                    rows.append(left)
                if not right.empty:
                    right["direction"] = "power_to_UHI"
                    right["subset"] = d.name
                    rows.append(right)
            elif data_mode == "cumulative":
                if data_left:
                    left_path = d / data_left
                    if left_path.exists():
                        df = pd.read_csv(left_path)
                        df["direction"] = "UHI_to_power"
                        df["subset"] = d.name
                        rows.append(df)
                if data_right:
                    right_path = d / data_right
                    if right_path.exists():
                        df = pd.read_csv(right_path)
                        df["direction"] = "power_to_UHI"
                        df["subset"] = d.name
                        rows.append(df)
        if rows:
            pd.concat(rows, ignore_index=True).to_csv(out_dir / csv_name, index=False)


def run_pipeline(
    raw_df: pd.DataFrame,
    input_path: Path,
    out_dir: Path,
    args: argparse.Namespace,
    aggregate_by: str,
    controls: List[str],
    region_tags: List[str],
    power_uhi_cols: List[str],
) -> None:
    if raw_df.empty:
        print("empty input data; skip run")
        return
    df = raw_df.copy()
    if aggregate_by == "station":
        df = aggregate_by_station(df)
    entity_col = args.entity_col or "mesh_id"
    lag_group_col = args.lag_group_col or entity_col
    cluster_col = args.cluster_col or entity_col
    missing_cols = [c for c in {entity_col, lag_group_col} if c and c not in df.columns]
    if missing_cols:
        raise ValueError(f"missing required columns for panel FE/lags: {missing_cols}")
    if args.cluster_col and args.cluster_col not in df.columns:
        raise ValueError(f"missing cluster column: {args.cluster_col}")

    original_power_uhi_cols = list(power_uhi_cols)
    effective_power_uhi_cols = list(power_uhi_cols)
    shift_logs = []
    if args.power_time_shift:
        if args.power_time_shift_scope == "all":
            df, shift_logs = apply_power_time_shift(
                df, args.power_time_shift, lag_group_col, POWER_COL, effective_power_uhi_cols
            )
        else:
            df, effective_power_uhi_cols, shift_logs = apply_power_time_shift_for_regressors(
                df, args.power_time_shift, lag_group_col, effective_power_uhi_cols
            )
    power_uhi_cols = effective_power_uhi_cols

    region_meta = None
    if region_tags:
        df, region_meta = filter_by_region(df, input_path, region_tags, args.region_map_csv)
    if args.max_meshes:
        keep_meshes = sorted(df["mesh_id"].dropna().unique())[: args.max_meshes]
        df = df[df["mesh_id"].isin(keep_meshes)].copy()
    if UHI_COL not in df.columns:
        raise ValueError(f"thermal column '{UHI_COL}' not found in input data")

    outlier_cols = _resolve_outlier_cols(UHI_COL)

    numeric_cols = [c for c in df.columns if c not in {"time", "mesh_id", "station", "date", "region"}]
    quality_report(df, numeric_cols).to_csv(out_dir / "quality_report.csv", index=False)
    zero_rate_by_hour(df, POWER_COL).to_csv(out_dir / "zero_rate_by_hour.csv", index=False)
    zero_rate_by_mesh(df, POWER_COL).to_csv(out_dir / "zero_rate_by_mesh.csv", index=False)

    outlier_q_low, outlier_q_high = args.outlier_quantiles
    outlier_summary(df, outlier_cols, outlier_q_low, outlier_q_high).to_csv(
        out_dir / "outlier_summary.csv", index=False
    )

    zero_policy = args.zero_power_policy
    zero_meta = {}
    if zero_policy == "auto":
        zero_policy, zero_meta = decide_zero_policy(df, POWER_COL)

    outlier_policy = args.outlier_policy
    outlier_meta = {}
    if outlier_policy == "auto":
        outlier_policy, outlier_meta = decide_outlier_policy(df, outlier_cols, outlier_q_low, outlier_q_high)

    controls_local = list(controls)
    cleaned, log_lines, controls_local = apply_cleaning(
        df,
        POWER_COL,
        controls_local,
        outlier_cols,
        zero_policy,
        outlier_policy,
        (outlier_q_low, outlier_q_high),
        args.drop_missing_col_threshold,
        entity_col,
        lag_group_col,
    )
    if args.uhi_positive_only:
        before = len(cleaned)
        cleaned = cleaned[cleaned[UHI_COL] > 0].copy()
        dropped = before - len(cleaned)
        log_lines.append(f"filtered uhi > 0: dropped {dropped} rows")

    log_lines.append(f"zero_policy: {zero_policy} meta={zero_meta}")
    log_lines.append(f"outlier_policy: {outlier_policy} meta={outlier_meta}")
    log_lines.append(f"aggregate_by: {aggregate_by}")
    log_lines.append(f"entity_col: {entity_col}")
    log_lines.append(f"lag_group_col: {lag_group_col}")
    log_lines.append(f"cluster_col: {cluster_col}")
    log_lines.append(f"power_col: {POWER_COL}")
    log_lines.append(f"power_time_shift: {args.power_time_shift}")
    log_lines.append(f"power_time_shift_scope: {args.power_time_shift_scope}")
    log_lines.append(f"thermal_col: {UHI_COL}")
    log_lines.append(f"power_uhi_cols_requested: {original_power_uhi_cols}")
    log_lines.append(f"power_uhi_cols_used: {power_uhi_cols}")
    log_lines.extend(shift_logs)
    if region_tags:
        log_lines.append(f"region_filter: {region_meta}")
    log_lines.append(f"rows_before: {len(df)} rows_after: {len(cleaned)}")
    log_lines.append(f"n_mesh_before: {df['mesh_id'].nunique()} n_mesh_after: {cleaned['mesh_id'].nunique()}")
    (out_dir / "cleaning_log.txt").write_text("\n".join(log_lines))

    granger_df, granger_summary = granger_mesh(cleaned, args.max_lag, POWER_COL, args.alpha)
    if not granger_df.empty:
        granger_df.to_csv(out_dir / "granger_mesh_results.csv", index=False)
        granger_summary.to_csv(out_dir / "granger_summary.csv", index=False)

    if aggregate_by == "mesh":
        pooled_df = granger_pooled(cleaned, args.max_lag, POWER_COL)
        if not pooled_df.empty:
            pooled_df.to_csv(out_dir / "granger_pooled.csv", index=False)

        station_time = aggregate_station_time_for_granger(cleaned)
        granger_station_df, granger_station_summary = granger_station(
            station_time, args.max_lag, POWER_COL, args.alpha
        )
        if not granger_station_df.empty:
            station_dir = out_dir / "granger_station"
            station_dir.mkdir(parents=True, exist_ok=True)
            granger_station_df.to_csv(station_dir / "granger_station_results.csv", index=False)
            granger_station_summary.to_csv(station_dir / "granger_station_summary.csv", index=False)
            if not args.skip_plots:
                plot_granger_summary(granger_station_summary, station_dir)

    panel_all = []
    raw_all = []
    models = {}
    res = panel_regression(
        cleaned,
        POWER_COL,
        args.max_lag,
        controls_local,
        args.time_fe,
        [POWER_COL],
        args.lag_bin_size,
        args.lag_bin_agg,
        args.use_almon,
        args.almon_degree,
        entity_col,
        lag_group_col,
        cluster_col,
        return_model=True,
    )
    if res:
        raw_df = None
        if len(res) == 3:
            panel_df, model, raw_df = res
        else:
            panel_df, model = res
        if not panel_df.empty:
            panel_all.append(panel_df)
            models["UHI_to_power"] = model
            if raw_df is not None and not raw_df.empty:
                raw_all.append(raw_df)
    res = panel_regression(
        cleaned,
        UHI_COL,
        args.max_lag,
        controls_local,
        args.time_fe,
        power_uhi_cols,
        args.lag_bin_size,
        args.lag_bin_agg,
        args.use_almon,
        args.almon_degree,
        entity_col,
        lag_group_col,
        cluster_col,
        return_model=True,
    )
    if res:
        raw_df = None
        if len(res) == 3:
            panel_df, model, raw_df = res
        else:
            panel_df, model = res
        if not panel_df.empty:
            panel_all.append(panel_df)
            models["power_to_UHI"] = model
            if raw_df is not None and not raw_df.empty:
                raw_all.append(raw_df)

    if panel_all:
        panel_df = pd.concat(panel_all, ignore_index=True)
        panel_df.to_csv(out_dir / "panel_regression.csv", index=False)
        if raw_all:
            pd.concat(raw_all, ignore_index=True).to_csv(out_dir / "panel_regression_almon_raw.csv", index=False)

        summary_rows = []
        for dep in panel_df["dep"].unique():
            sub = panel_df[panel_df["dep"] == dep]
            if dep == POWER_COL:
                mask = sub["var"].str.startswith("uhi_lag")
                direction = "UHI_to_power"
                min_p = float(sub.loc[mask, "p_value"].min()) if mask.any() else np.nan
                sig_rate = float((sub.loc[mask, "p_value"] < args.alpha).mean()) if mask.any() else np.nan
                summary_rows.append(
                    {
                        "direction": direction,
                        "dep": dep,
                        "max_lag": args.max_lag,
                        "min_p": min_p,
                        "sig_rate": sig_rate,
                        "controls": ",".join(controls_local) if controls_local else "none",
                    }
                )
            else:
                for pcol in power_uhi_cols:
                    mask = sub["var"].str.startswith(f"{pcol}_lag")
                    direction = f"{pcol}_to_UHI"
                    min_p = float(sub.loc[mask, "p_value"].min()) if mask.any() else np.nan
                    sig_rate = float((sub.loc[mask, "p_value"] < args.alpha).mean()) if mask.any() else np.nan
                    summary_rows.append(
                        {
                            "direction": direction,
                            "dep": dep,
                            "max_lag": args.max_lag,
                            "min_p": min_p,
                            "sig_rate": sig_rate,
                            "controls": ",".join(controls_local) if controls_local else "none",
                        }
                    )
        pd.DataFrame(summary_rows).to_csv(out_dir / "panel_summary.csv", index=False)

    if not args.skip_splits:
        split_root = out_dir / "splits"
        split_root.mkdir(parents=True, exist_ok=True)

        time_rows = []
        for name, start_hour, end_hour in TIME_WINDOWS:
            sub = _filter_time_window(cleaned, start_hour, end_hour)
            if len(sub) < args.min_obs:
                continue
            summaries = run_panel_subset(
                sub,
                name,
                split_root / "time_windows" / name,
                args.max_lag,
                controls_local,
                args.time_fe,
                args.alpha,
                args.skip_plots,
                args.lag_bin_size,
                args.lag_bin_agg,
                args.use_almon,
                args.almon_degree,
                power_uhi_cols,
                entity_col,
                lag_group_col,
                cluster_col,
            )
            if summaries:
                for summary in summaries:
                    summary["split"] = "time_window"
                    time_rows.append(summary)
        if time_rows:
            pd.DataFrame(time_rows).to_csv(split_root / "panel_summary_time.csv", index=False)

        if args.time_window_granger:
            granger_rows = []
            for name, start_hour, end_hour in TIME_WINDOWS:
                sub = _filter_time_window(cleaned, start_hour, end_hour)
                if len(sub) < args.min_obs:
                    continue
                g_df, g_summary = granger_mesh(sub, args.max_lag, POWER_COL, args.alpha)
                if g_summary.empty:
                    continue
                window_dir = split_root / "time_windows" / name
                window_dir.mkdir(parents=True, exist_ok=True)
                g_df.to_csv(window_dir / "granger_mesh_results.csv", index=False)
                g_summary = g_summary.copy()
                g_summary["window"] = name
                g_summary.to_csv(window_dir / "granger_summary.csv", index=False)
                if not args.skip_plots:
                    plot_granger_summary(g_summary, window_dir)
                granger_rows.append(g_summary)
            if granger_rows:
                pd.concat(granger_rows, ignore_index=True).to_csv(
                    split_root / "granger_summary_time.csv", index=False
                )

        station_rows = []
        if aggregate_by == "station":
            print("skip station split because aggregate_by=station")
        elif "station" not in cleaned.columns:
            print("skip station split because station column missing")
        else:
            stations = [s for s in cleaned["station"].dropna().unique() if str(s).strip()]
            for station in sorted(stations):
                sub = cleaned[cleaned["station"] == station]
                if len(sub) < args.min_obs:
                    continue
                safe_station = _sanitize_label(station)
                summaries = run_panel_subset(
                    sub,
                    str(station),
                    split_root / "station" / safe_station,
                    args.max_lag,
                    controls_local,
                    args.time_fe,
                    args.alpha,
                    args.skip_plots,
                    args.lag_bin_size,
                    args.lag_bin_agg,
                    args.use_almon,
                    args.almon_degree,
                    power_uhi_cols,
                    entity_col,
                    lag_group_col,
                    cluster_col,
                )
                if summaries:
                    for summary in summaries:
                        summary["split"] = "station"
                        summary["station"] = station
                        station_rows.append(summary)
        if station_rows:
            pd.DataFrame(station_rows).to_csv(split_root / "panel_summary_station.csv", index=False)

        temp_rows = []
        if "t_urban" not in cleaned.columns:
            print("skip temp-bin split because t_urban missing")
        else:
            bins_spec = args.temp_bins
            season = _infer_season(cleaned, input_path)
            if bins_spec == DEFAULT_TEMP_BINS and season == "winter":
                bins_spec = ",".join(str(v) for v in DEFAULT_TEMP_BINS_WINTER)
            bins = _parse_bins(bins_spec)
            if len(bins) < 3:
                print("skip temp-bin split because bins are insufficient:", bins)
                bins = []
            if bins:
                (out_dir / "temp_bins_used.txt").write_text(
                    f"spec={args.temp_bins}\n"
                    f"season={season}\n"
                    f"resolved_spec={bins_spec}\n"
                    + "bins=" + ",".join(f"{b:g}" for b in bins) + "\n"
                )
                labels = _bin_labels(bins)
                tmp = cleaned.copy()
                tmp["temp_bin"] = pd.cut(tmp["t_urban"], bins=bins, labels=labels, right=False, include_lowest=True)
                tmp = tmp.dropna(subset=["temp_bin"])
                for label in labels:
                    sub = tmp[tmp["temp_bin"] == label]
                    if len(sub) < args.min_obs:
                        continue
                    safe_label = _sanitize_label(label)
                    summaries = run_panel_subset(
                        sub,
                        label,
                        split_root / "temp_bins" / safe_label,
                        args.max_lag,
                        controls_local,
                        args.time_fe,
                        args.alpha,
                        args.skip_plots,
                        args.lag_bin_size,
                        args.lag_bin_agg,
                        args.use_almon,
                        args.almon_degree,
                        power_uhi_cols,
                        entity_col,
                        lag_group_col,
                        cluster_col,
                    )
                    if summaries:
                        for summary in summaries:
                            summary["split"] = "temp_bin"
                            summary["temp_bin"] = label
                            temp_rows.append(summary)
        if temp_rows:
            pd.DataFrame(temp_rows).to_csv(split_root / "panel_summary_temp_bin.csv", index=False)

    if not args.skip_plots:
        thermal_name = _thermal_display_name()
        if "panel_df" in locals() and not panel_df.empty:
            plot_panel_effects(panel_df, out_dir, POWER_COL, power_uhi_cols, args.alpha)
            if "UHI_to_power" in models:
                cum_df = cumulative_effect_df(models["UHI_to_power"], "uhi_lag", args.max_lag, args.alpha)
                plot_cumulative_effect(cum_df, out_dir, "panel_uhi_to_power", title_suffix=f"{thermal_name} -> EC")
            if "power_to_UHI" in models:
                for pcol in power_uhi_cols:
                    prefix = f"{pcol}_lag"
                    cum_df = cumulative_effect_df(models["power_to_UHI"], prefix, args.max_lag, args.alpha)
                    file_suffix = "" if pcol == POWER_COL else f"_{pcol}"
                    plot_cumulative_effect(
                        cum_df,
                        out_dir,
                        f"panel_power_to_uhi{file_suffix}",
                        title_suffix=f"EC ({pcol}) -> {thermal_name}",
                    )
        if not granger_summary.empty:
            plot_granger_summary(granger_summary, out_dir)
        plot_binned_uhi_power(cleaned, out_dir, args.max_lag, POWER_COL)
        if not args.skip_splits:
            plot_time_temp_summary(out_dir / "splits", out_dir)
            split_root = out_dir / "splits"
            time_order = [name for name, _, _ in TIME_WINDOWS]
            if POWER_COL in power_uhi_cols:
                plot_split_montage(
                    split_root,
                    out_dir,
                    "time_windows",
                    "panel_uhi_to_power.png",
                    "panel_power_to_uhi.png",
                    "Time-window panel effects",
                    order=time_order,
                    out_name="time_windows_panel_montage.png",
                    data_mode="panel",
                )
            temp_order = None
            temp_root = split_root / "temp_bins"
            if temp_root.exists():
                temp_names = [d.name for d in temp_root.iterdir() if d.is_dir()]
                if temp_names:
                    temp_order = _order_temp_bins(temp_names)
            if POWER_COL in power_uhi_cols:
                plot_split_montage(
                    split_root,
                    out_dir,
                    "temp_bins",
                    "panel_uhi_to_power.png",
                    "panel_power_to_uhi.png",
                    "Temperature-bin panel effects",
                    order=temp_order,
                    out_name="temp_bins_panel_montage.png",
                    data_mode="panel",
                )
            if POWER_COL in power_uhi_cols:
                plot_split_montage(
                    split_root,
                    out_dir,
                    "time_windows",
                    "panel_uhi_to_power_cumulative_effect.png",
                    "panel_power_to_uhi_cumulative_effect.png",
                    "Time-window cumulative effects",
                    order=time_order,
                    out_name="time_windows_cumulative_montage.png",
                    data_mode="cumulative",
                    data_left="panel_uhi_to_power_cumulative_effect.csv",
                    data_right="panel_power_to_uhi_cumulative_effect.csv",
                )
            if POWER_COL in power_uhi_cols:
                plot_split_montage(
                    split_root,
                    out_dir,
                    "temp_bins",
                    "panel_uhi_to_power_cumulative_effect.png",
                    "panel_power_to_uhi_cumulative_effect.png",
                    "Temperature-bin cumulative effects",
                    order=temp_order,
                    out_name="temp_bins_cumulative_montage.png",
                    data_mode="cumulative",
                    data_left="panel_uhi_to_power_cumulative_effect.csv",
                    data_right="panel_power_to_uhi_cumulative_effect.csv",
                )
            # extra montages for multiple power_uhi_cols
            if power_uhi_cols and any(p != POWER_COL for p in power_uhi_cols):
                for pcol in power_uhi_cols:
                    if pcol == POWER_COL:
                        continue
                    ptag = pcol.replace("/", "_")
                    plot_split_montage(
                        split_root,
                        out_dir,
                        "time_windows",
                        "panel_uhi_to_power.png",
                        f"panel_power_to_uhi_{ptag}.png",
                        f"Time-window panel effects (EC={pcol})",
                        order=time_order,
                        out_name=f"time_windows_panel_montage_{ptag}.png",
                        data_mode="panel",
                        data_out_name=f"time_windows_panel_montage_{ptag}.csv",
                        panel_power_col=pcol,
                    )
                    plot_split_montage(
                        split_root,
                        out_dir,
                        "temp_bins",
                        "panel_uhi_to_power.png",
                        f"panel_power_to_uhi_{ptag}.png",
                        f"Temperature-bin panel effects (EC={pcol})",
                        order=temp_order,
                        out_name=f"temp_bins_panel_montage_{ptag}.png",
                        data_mode="panel",
                        data_out_name=f"temp_bins_panel_montage_{ptag}.csv",
                        panel_power_col=pcol,
                    )
                    plot_split_montage(
                        split_root,
                        out_dir,
                        "time_windows",
                        "panel_uhi_to_power_cumulative_effect.png",
                        f"panel_power_to_uhi_{ptag}_cumulative_effect.png",
                        f"Time-window cumulative effects (EC={pcol})",
                        order=time_order,
                        out_name=f"time_windows_cumulative_montage_{ptag}.png",
                        data_mode="cumulative",
                        data_left="panel_uhi_to_power_cumulative_effect.csv",
                        data_right=f"panel_power_to_uhi_{ptag}_cumulative_effect.csv",
                        data_out_name=f"time_windows_cumulative_montage_{ptag}.csv",
                    )
                    plot_split_montage(
                        split_root,
                        out_dir,
                        "temp_bins",
                        "panel_uhi_to_power_cumulative_effect.png",
                        f"panel_power_to_uhi_{ptag}_cumulative_effect.png",
                        f"Temperature-bin cumulative effects (EC={pcol})",
                        order=temp_order,
                        out_name=f"temp_bins_cumulative_montage_{ptag}.png",
                        data_mode="cumulative",
                        data_left="panel_uhi_to_power_cumulative_effect.csv",
                        data_right=f"panel_power_to_uhi_{ptag}_cumulative_effect.csv",
                        data_out_name=f"temp_bins_cumulative_montage_{ptag}.csv",
                    )

    if args.compare_eda:
        eda_dir = Path(args.eda_dir) if args.eda_dir else input_path.parent / "analysis3" / "eda_corr"
        eda_corr = eda_dir / "corr_lag_time.csv"
        compare_path = out_dir / "eda_causal_time_compare.png"
        plot_eda_causal_compare(eda_corr, out_dir / "splits", compare_path, args.alpha)

    print(f"saved outputs to {out_dir}")


def main() -> None:
    args = parse_args()
    global POWER_COL
    global UHI_COL
    POWER_COL = args.power_col
    UHI_COL = args.thermal_col
    input_path = Path(args.input)
    controls = [c.strip() for c in args.controls.split(",") if c.strip()]
    region_tags = _parse_region_filter(args.region_filter)
    power_uhi_cols = (
        [c.strip() for c in args.power_uhi_cols.split(",") if c.strip()]
        if args.power_uhi_cols
        else [POWER_COL]
    )

    suffix_parts = []
    if args.output_suffix:
        suffix_parts.append(args.output_suffix)
    if args.drop_t_urban:
        controls = [c for c in controls if c != "t_urban"]
        lower_suffix = (args.output_suffix or "").lower()
        has_no_t = bool(re.search(r"(?:^|[_-])not(?:$|[_-])", lower_suffix))
        if not has_no_t:
            suffix_parts.append("noT")
    if region_tags:
        suffix_parts.append("filter_" + "-".join(region_tags))
    output_suffix = "_".join(suffix_parts) if suffix_parts else None

    raw_df = load_panel(input_path)
    out_dir = ensure_output_dir(input_path, args.output_dir, args.aggregate_by, output_suffix)
    run_config = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "input_path": str(input_path),
        "output_dir": str(out_dir),
        "aggregate_by": args.aggregate_by,
        "controls": controls,
        "region_tags": region_tags,
        "output_suffix": output_suffix,
        "power_col": POWER_COL,
        "thermal_col": UHI_COL,
        "power_uhi_cols": power_uhi_cols,
        "args": vars(args),
    }
    (out_dir / "run_config.json").write_text(json.dumps(run_config, ensure_ascii=False, indent=2))
    run_pipeline(raw_df, input_path, out_dir, args, args.aggregate_by, controls, region_tags, power_uhi_cols)

    if args.also_station:
        if args.aggregate_by == "station":
            print("also-station ignored because aggregate-by=station")
        else:
            station_out_dir = ensure_output_dir(
                input_path, args.station_output_dir, "station", output_suffix
            )
            station_run_config = {
                **run_config,
                "output_dir": str(station_out_dir),
                "aggregate_by": "station",
            }
            (station_out_dir / "run_config.json").write_text(
                json.dumps(station_run_config, ensure_ascii=False, indent=2)
            )
            run_pipeline(raw_df, input_path, station_out_dir, args, "station", controls, region_tags, power_uhi_cols)


if __name__ == "__main__":
    main()
