from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm


RUN_ROOT = Path(
    "outputs/"
    "s20240701000000_20240831233000_w20240101000000_20240228233000_"
    "r1km_tp0p5_pb0p6_alt50_tpa0p45_pba0p55_alta30_freq30min_missdrop"
)
PANEL_SUMMER = RUN_ROOT / "summer_20240701_20240831/analysis_panel_summer.parquet"
LANDUSE_STATION = Path("Paper/si_landuse_station1km_by_station.csv")
CLEAN_LOG = RUN_ROOT / "summer_20240701_20240831/causal_uhi_power_mesh_summer_timeTS_withT_buy_selfpv_combined/cleaning_log.txt"

R1_FILE = Path("Paper/r1_ec_selfpv_to_uhi_lag6_bins_line.csv")
R2_FILE = Path("Paper/r2_uhi_to_ec_lag6_allused_buy_bins_line.csv")

OUT_TABLE = Path("Paper/si_landuse_interaction_all_channels.csv")
OUT_CURVE = Path("Paper/si_landuse_interaction_marginal_curve_all_channels.csv")
OUT_KEY = Path("Paper/si_landuse_interaction_key_summary.csv")
OUT_SIGN = Path("Paper/si_landuse_interaction_sign_consistency_vs_main.csv")

K = 6
BASE_CONTROLS = ["t_urban", "mobility", "precip_mm", "wind_speed_mps", "humidity", "contract_num"]
TEMP_BINS = [(20.0, 25.0, "20-25"), (25.0, 30.0, "25-30"), (30.0, 35.0, "30-35"), (35.0, 40.0, "35-40")]
SHARE_VARS = ["urban_hard_share", "green_agri_plus_golf_share"]

CHANNELS = [
    {
        "channel": "UHI_to_EC_allused",
        "dep": "power_allused",
        "driver": "uhi",
        "dep_lag_base": "power_allused",
        "main_component": "power_allused",
    },
    {
        "channel": "UHI_to_EC_buy",
        "dep": "power_buy",
        "driver": "uhi",
        "dep_lag_base": "power_buy",
        "main_component": "power_buy",
    },
    {
        "channel": "EC_selfpvuse_to_UHI",
        "dep": "uhi",
        "driver": "power_selfpvuse",
        "dep_lag_base": "uhi",
        "main_component": "power_selfpvuse",
    },
]


def parse_cleaning_log(path: Path):
    dropped_cols: list[str] = []
    drop_allused_zero = False
    winsor_bounds: dict[str, tuple[float, float]] = {}
    if not path.exists():
        return dropped_cols, drop_allused_zero, winsor_bounds
    lines = path.read_text(encoding="utf-8").splitlines()
    for line in lines:
        if line.startswith("dropped columns with high missing rate:"):
            # Example: dropped columns with high missing rate: ['humidity']
            m = re.search(r"\[(.*)\]", line)
            if m:
                inside = m.group(1).strip()
                if inside:
                    dropped_cols = [x.strip().strip("'").strip('"') for x in inside.split(",") if x.strip()]
        if "rows with power_allused == 0" in line:
            drop_allused_zero = True
        m2 = re.match(r"winsorized ([A-Za-z0-9_]+) to \[([\-0-9\.]+), ([\-0-9\.]+)\]", line.strip())
        if m2:
            col = m2.group(1)
            lo = float(m2.group(2))
            hi = float(m2.group(3))
            winsor_bounds[col] = (lo, hi)
    return dropped_cols, drop_allused_zero, winsor_bounds


def two_way_demean(x: pd.Series, entity: pd.Series, time_key: pd.Series) -> pd.Series:
    m_i = x.groupby(entity).transform("mean")
    m_t = x.groupby(time_key).transform("mean")
    return x - m_i - m_t + x.mean()


def lincomb(params: pd.Series, cov: pd.DataFrame, names: Iterable[str], weights: Iterable[float] | None = None):
    names = list(names)
    if weights is None:
        weights = np.ones(len(names), dtype=float)
    else:
        weights = np.asarray(list(weights), dtype=float)
    idx = [params.index.get_loc(n) for n in names]
    b = params.to_numpy(dtype=float)[idx]
    V = cov.to_numpy(dtype=float)[np.ix_(idx, idx)]
    est = float(np.dot(weights, b))
    var = float(np.dot(weights, np.dot(V, weights)))
    se = math.sqrt(max(var, 0.0))
    if se > 0:
        z = est / se
        p = 2 * (1 - norm.cdf(abs(z)))
    else:
        p = np.nan
    ci_low = est - 1.96 * se
    ci_high = est + 1.96 * se
    return est, se, ci_low, ci_high, p


def prepare_data() -> tuple[pd.DataFrame, list[str]]:
    panel_cols = [
        "time",
        "station",
        "mesh_id",
        "hour",
        "uhi",
        "power_allused",
        "power_buy",
        "power_selfpvuse",
        "mobility",
        "precip_mm",
        "wind_speed_mps",
        "humidity",
        "t_urban",
        "contract_num",
    ]
    df = pd.read_parquet(PANEL_SUMMER, columns=panel_cols)
    df["time"] = pd.to_datetime(df["time"])

    lu = pd.read_csv(LANDUSE_STATION)
    # Keep all stations with valid land-use coverage to maximize overlap with the
    # main regression sample (mesh FE + timestamp FE), instead of reusing a
    # pre-screened station subset made for descriptive land-use plots.
    lu = lu[lu["landuse_area_m2"] > 0].copy()
    lu["green_agri_plus_golf_share"] = lu["green_agri_share"].fillna(0.0) + lu["golf_share"].fillna(0.0)
    lu = lu[
        [
            "station_en",
            "urban_hard_share",
            "green_agri_plus_golf_share",
            "water_coast_share",
            "other_residual_share",
        ]
    ].drop_duplicates("station_en")
    lu = lu.rename(columns={"station_en": "station"})
    df = df.merge(lu, on="station", how="inner")

    dropped_cols, drop_allused_zero, winsor = parse_cleaning_log(CLEAN_LOG)
    controls = [c for c in BASE_CONTROLS if c in df.columns and c not in set(dropped_cols)]

    if drop_allused_zero:
        df = df[df["power_allused"] > 0].copy()

    for col, (lo, hi) in winsor.items():
        if col in df.columns:
            df[col] = df[col].clip(lower=lo, upper=hi)

    # Keep raw (cleaned) panel here. Lag construction is done inside each scope
    # (all/temp-bin) to stay fully aligned with the main pipeline behavior.
    df = df.sort_values(["mesh_id", "time"]).copy()
    return df, controls


def build_scope_lags(df: pd.DataFrame, channel: dict) -> pd.DataFrame:
    out = df.sort_values(["mesh_id", "time"]).copy()
    grp = out.groupby("mesh_id", sort=False)
    lag_bases = sorted({channel["driver"], channel["dep_lag_base"]})
    for base in lag_bases:
        for k in range(1, K + 1):
            out[f"{base}_lag{k}"] = grp[base].shift(k)
    return out


def fit_one(
    df: pd.DataFrame,
    share_col: str,
    scope: str,
    channel: dict,
    controls: list[str],
) -> tuple[list[dict], list[dict]]:
    dep = channel["dep"]
    driver = channel["driver"]
    dep_lag_base = channel["dep_lag_base"]

    d = build_scope_lags(df, channel)
    drv_lags = [f"{driver}_lag{k}" for k in range(1, K + 1)]
    dep_lags = [f"{dep_lag_base}_lag{k}" for k in range(1, K + 1)]
    int_lags = [f"{x}_x_{share_col}" for x in drv_lags]
    for k in range(1, K + 1):
        d[f"{driver}_lag{k}_x_{share_col}"] = d[f"{driver}_lag{k}"] * d[share_col]

    cols = ["mesh_id", "station", "time", dep, share_col] + drv_lags + dep_lags + int_lags + controls
    d = d[cols].dropna().copy()
    if d.empty or d["mesh_id"].nunique() < 10:
        return [], []

    entity = d["mesh_id"]
    tkey = d["time"]
    y = two_way_demean(d[dep], entity, tkey)
    X = pd.DataFrame(index=d.index)
    for c in drv_lags + dep_lags + int_lags + controls:
        X[c] = two_way_demean(d[c], entity, tkey)
    X = sm.add_constant(X, has_constant="add")

    fit = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": d["mesh_id"]})
    params = fit.params
    cov = fit.cov_params()

    out_rows: list[dict] = []
    curve_rows: list[dict] = []
    n_obs = int(len(d))
    n_mesh = int(d["mesh_id"].nunique())
    n_station = int(d["station"].nunique()) if "station" in d.columns else np.nan
    q25, q50, q75 = d[share_col].quantile([0.25, 0.5, 0.75]).tolist()

    b_est, b_se, b_lo, b_hi, b_p = lincomb(params, cov, drv_lags)
    g_est, g_se, g_lo, g_hi, g_p = lincomb(params, cov, int_lags)
    common = {
        "channel": channel["channel"],
        "dep_var": dep,
        "driver_var": driver,
        "scope": scope,
        "share_var": share_col,
        "n_obs": n_obs,
        "n_mesh": n_mesh,
        "n_station": n_station,
    }
    out_rows.append(
        {
            **common,
            "metric": "cum_base_effect",
            "estimate": b_est,
            "se": b_se,
            "ci_low": b_lo,
            "ci_high": b_hi,
            "p_value": b_p,
        }
    )
    out_rows.append(
        {
            **common,
            "metric": "cum_interaction_effect",
            "estimate": g_est,
            "se": g_se,
            "ci_low": g_lo,
            "ci_high": g_hi,
            "p_value": g_p,
        }
    )

    idx_b = [params.index.get_loc(n) for n in drv_lags]
    idx_g = [params.index.get_loc(n) for n in int_lags]
    V = cov.to_numpy(dtype=float)
    Vbb = float(V[np.ix_(idx_b, idx_b)].sum())
    Vgg = float(V[np.ix_(idx_g, idx_g)].sum())
    Vbg = float(V[np.ix_(idx_b, idx_g)].sum())

    def marginal_at(sval: float):
        est = b_est + sval * g_est
        var = Vbb + (sval**2) * Vgg + 2 * sval * Vbg
        se = math.sqrt(max(var, 0.0))
        lo = est - 1.96 * se
        hi = est + 1.96 * se
        p = 2 * (1 - norm.cdf(abs(est / se))) if se > 0 else np.nan
        return est, se, lo, hi, p

    for tag, sval in [("q25", q25), ("q50", q50), ("q75", q75)]:
        est, se, lo, hi, p = marginal_at(float(sval))
        out_rows.append(
            {
                **common,
                "metric": f"marginal_effect_{tag}",
                "share_value": float(sval),
                "estimate": est,
                "se": se,
                "ci_low": lo,
                "ci_high": hi,
                "p_value": p,
            }
        )

    for sval in np.linspace(0.0, 1.0, 101):
        est, se, lo, hi, _ = marginal_at(float(sval))
        curve_rows.append(
            {
                "channel": channel["channel"],
                "scope": scope,
                "share_var": share_col,
                "share_value": float(sval),
                "marginal_effect": est,
                "ci_low": lo,
                "ci_high": hi,
            }
        )

    return out_rows, curve_rows


def load_main_sign_reference() -> pd.DataFrame:
    r1 = pd.read_csv(R1_FILE)
    r1 = r1[["temp_bin", "Cumulative_Coef"]].copy()
    r1["channel"] = "EC_selfpvuse_to_UHI"
    r1["main_sign"] = np.sign(r1["Cumulative_Coef"]).astype(int)

    r2 = pd.read_csv(R2_FILE)
    r2 = r2[["temp_bin", "component", "Cumulative_Coef"]].copy()
    r2["channel"] = np.where(
        r2["component"] == "power_buy",
        "UHI_to_EC_buy",
        np.where(r2["component"] == "power_allused", "UHI_to_EC_allused", "other"),
    )
    r2 = r2[r2["channel"] != "other"]
    r2["main_sign"] = np.sign(r2["Cumulative_Coef"]).astype(int)
    r2 = r2[["temp_bin", "channel", "main_sign", "Cumulative_Coef"]]
    r1 = r1.rename(columns={"Cumulative_Coef": "main_coef"})
    r2 = r2.rename(columns={"Cumulative_Coef": "main_coef"})
    return pd.concat([r1[["temp_bin", "channel", "main_sign", "main_coef"]], r2], ignore_index=True)


def build_sign_consistency(all_df: pd.DataFrame) -> pd.DataFrame:
    ref = load_main_sign_reference()
    sub = all_df[(all_df["scope"].str.startswith("temp_")) & (all_df["metric"] == "marginal_effect_q50")].copy()
    sub["temp_bin"] = sub["scope"].str.replace("temp_", "", regex=False)
    sub["est_sign"] = np.sign(sub["estimate"]).astype(int)
    merged = sub.merge(ref, on=["channel", "temp_bin"], how="left")
    merged["sign_match"] = merged["est_sign"] == merged["main_sign"]
    merged["same_direction_or_near_zero"] = merged["sign_match"] | (merged["p_value"] >= 0.10)
    cols = [
        "channel",
        "temp_bin",
        "share_var",
        "estimate",
        "ci_low",
        "ci_high",
        "p_value",
        "est_sign",
        "main_coef",
        "main_sign",
        "sign_match",
        "same_direction_or_near_zero",
        "n_obs",
        "n_mesh",
        "n_station",
    ]
    return merged[cols].sort_values(["channel", "share_var", "temp_bin"]).reset_index(drop=True)


def build_key_summary(all_df: pd.DataFrame, sign_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for ch in CHANNELS:
        cname = ch["channel"]
        for sv in SHARE_VARS:
            sub = all_df[(all_df["channel"] == cname) & (all_df["scope"] == "all") & (all_df["share_var"] == sv)]
            if sub.empty:
                continue
            for m in ["cum_base_effect", "cum_interaction_effect", "marginal_effect_q25", "marginal_effect_q50", "marginal_effect_q75"]:
                r = sub[sub["metric"] == m]
                if r.empty:
                    continue
                rr = r.iloc[0]
                rows.append(
                    {
                        "channel": cname,
                        "share_var": sv,
                        "scope": "all",
                        "metric": m,
                        "estimate": rr["estimate"],
                        "ci_low": rr["ci_low"],
                        "ci_high": rr["ci_high"],
                        "p_value": rr["p_value"],
                        "n_obs": rr["n_obs"],
                        "n_mesh": rr["n_mesh"],
                        "n_station": rr["n_station"],
                    }
                )

            ssub = sign_df[(sign_df["channel"] == cname) & (sign_df["share_var"] == sv)]
            if not ssub.empty:
                rows.append(
                    {
                        "channel": cname,
                        "share_var": sv,
                        "scope": "temp_bins",
                        "metric": "q50_sign_match_rate_vs_main",
                        "estimate": float(ssub["sign_match"].mean()),
                    }
                )
                rows.append(
                    {
                        "channel": cname,
                        "share_var": sv,
                        "scope": "temp_bins",
                        "metric": "q50_same_direction_or_near_zero_rate",
                        "estimate": float(ssub["same_direction_or_near_zero"].mean()),
                    }
                )
                core_25_40 = ssub[ssub["temp_bin"].isin(["25-30", "30-35", "35-40"])]
                if not core_25_40.empty:
                    rows.append(
                        {
                            "channel": cname,
                            "share_var": sv,
                            "scope": "temp_bins",
                            "metric": "q50_sign_match_rate_core_25_40",
                            "estimate": float(core_25_40["sign_match"].mean()),
                        }
                    )
                    rows.append(
                        {
                            "channel": cname,
                            "share_var": sv,
                            "scope": "temp_bins",
                            "metric": "q50_same_direction_or_near_zero_rate_core_25_40",
                            "estimate": float(core_25_40["same_direction_or_near_zero"].mean()),
                        }
                    )
                core_30_40 = ssub[ssub["temp_bin"].isin(["30-35", "35-40"])]
                if not core_30_40.empty:
                    rows.append(
                        {
                            "channel": cname,
                            "share_var": sv,
                            "scope": "temp_bins",
                            "metric": "q50_sign_match_rate_core_30_40",
                            "estimate": float(core_30_40["sign_match"].mean()),
                        }
                    )
                    rows.append(
                        {
                            "channel": cname,
                            "share_var": sv,
                            "scope": "temp_bins",
                            "metric": "q50_same_direction_or_near_zero_rate_core_30_40",
                            "estimate": float(core_30_40["same_direction_or_near_zero"].mean()),
                        }
                    )
    return pd.DataFrame(rows)


def main():
    df, controls = prepare_data()
    all_rows: list[dict] = []
    all_curve: list[dict] = []

    for ch in CHANNELS:
        for sv in SHARE_VARS:
            rows, cur = fit_one(df, sv, "all", ch, controls)
            all_rows.extend(rows)
            all_curve.extend(cur)
        for lo, hi, tag in TEMP_BINS:
            sub = df[(df["t_urban"] >= lo) & (df["t_urban"] < hi)].copy()
            for sv in SHARE_VARS:
                rows, cur = fit_one(sub, sv, f"temp_{tag}", ch, controls)
                all_rows.extend(rows)
                all_curve.extend(cur)

    all_df = pd.DataFrame(all_rows).sort_values(["channel", "share_var", "scope", "metric"]).reset_index(drop=True)
    curve_df = pd.DataFrame(all_curve).sort_values(["channel", "share_var", "scope", "share_value"]).reset_index(drop=True)

    sign_df = build_sign_consistency(all_df)
    key_df = build_key_summary(all_df, sign_df)

    all_df.to_csv(OUT_TABLE, index=False)
    curve_df.to_csv(OUT_CURVE, index=False)
    key_df.to_csv(OUT_KEY, index=False)
    sign_df.to_csv(OUT_SIGN, index=False)
    print(f"saved: {OUT_TABLE}")
    print(f"saved: {OUT_CURVE}")
    print(f"saved: {OUT_KEY}")
    print(f"saved: {OUT_SIGN}")
    if not key_df.empty:
        print(key_df.head(24).to_string(index=False))


if __name__ == "__main__":
    main()
