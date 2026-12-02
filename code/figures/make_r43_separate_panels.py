#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figure_export_utils import apply_academic_rcparams, save_two_versions

apply_academic_rcparams()
from matplotlib.patches import FancyBboxPatch
from scipy.interpolate import PchipInterpolator

TEMP_ORDER = ["20-25", "25-30", "30-35", "35-40"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate separate B/C/D panels for Figure 4.3.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--r1-csv", type=Path, default=Path("Paper/r1_ec_selfpv_to_uhi_lag6_bins_line.csv"))
    parser.add_argument("--r2-csv", type=Path, default=Path("Paper/r2_uhi_to_ec_lag6_allused_buy_bins_line.csv"))
    parser.add_argument("--b-output", type=Path, default=Path("Paper/r43b_loop_gain_phase_transition.png"))
    parser.add_argument("--b-data-output", type=Path, default=Path("Paper/r43b_loop_gain_phase_transition.csv"))
    parser.add_argument("--c-output", type=Path, default=Path("Paper/r43c_iterative_response.png"))
    parser.add_argument("--c-data-output", type=Path, default=Path("Paper/r43c_iterative_response.csv"))
    parser.add_argument("--d-output", type=Path, default=Path("Paper/r43d_channel_bridge.png"))
    parser.add_argument("--d-data-output", type=Path, default=Path("Paper/r43d_channel_bridge.csv"))
    parser.add_argument("--lag", type=int, default=6)
    return parser.parse_args()


def _configure_fonts() -> None:
    apply_academic_rcparams()


def _ordered(df: pd.DataFrame) -> pd.DataFrame:
    out = df[df["subset"].isin(TEMP_ORDER)].copy()
    out["subset"] = pd.Categorical(out["subset"], categories=TEMP_ORDER, ordered=True)
    return out.sort_values("subset")


def _temp_center(label: str) -> float:
    a, b = label.split("-")
    return (float(a) + float(b)) / 2.0


def _loop_gain_ci(beta_l: float, beta_u: float, gamma_l: float, gamma_u: float) -> tuple[float, float]:
    vals = [beta_l * gamma_l, beta_l * gamma_u, beta_u * gamma_l, beta_u * gamma_u]
    return min(vals), max(vals)


def _smooth_curve(x: np.ndarray, y: np.ndarray, x_min: float = 20.0, x_max: float = 40.0, n: int = 400) -> tuple[np.ndarray, np.ndarray]:
    x_nodes = np.r_[x_min, x, x_max]
    y_nodes = np.r_[y[0], y, y[-1]]
    x_dense = np.linspace(x_min, x_max, n)
    y_dense = PchipInterpolator(x_nodes, y_nodes)(x_dense)
    return x_dense, y_dense


def _add_temperature_background(ax: plt.Axes, alpha: float = 0.92) -> None:
    ax.axvspan(20, 25, color="#f4efe5", alpha=alpha, zorder=0)
    ax.axvspan(25, 35, color="#e6f1fa", alpha=alpha, zorder=0)
    ax.axvspan(35, 40, color="#fbe2e5", alpha=alpha, zorder=0)


def _load_core(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, float, float, float]:
    raw = pd.read_csv(args.input)
    lag_df = raw[raw["Lag"] == args.lag].copy()

    beta = _ordered(lag_df[(lag_df["direction"] == "UHI_to_power") & (lag_df["component"] == "power_allused")]).copy()
    gamma = _ordered(lag_df[(lag_df["direction"] == "power_to_UHI") & (lag_df["component"] == "power_selfpvuse")]).copy()
    if len(beta) != 4 or len(gamma) != 4:
        raise ValueError("Expected four temperature bins for beta and gamma.")

    merged = (
        beta[["subset", "Cumulative_Coef", "Lower_CI", "Upper_CI"]]
        .rename(columns={
            "subset": "temp_bin",
            "Cumulative_Coef": "beta_uhi_to_allused",
            "Lower_CI": "beta_lower_ci",
            "Upper_CI": "beta_upper_ci",
        })
        .merge(
            gamma[["subset", "Cumulative_Coef", "Lower_CI", "Upper_CI"]].rename(columns={
                "subset": "temp_bin",
                "Cumulative_Coef": "gamma_selfpv_to_uhi",
                "Lower_CI": "gamma_lower_ci",
                "Upper_CI": "gamma_upper_ci",
            }),
            on="temp_bin",
            how="inner",
        )
    )
    merged["temp_center"] = merged["temp_bin"].map(_temp_center)
    merged["loop_gain"] = merged["beta_uhi_to_allused"] * merged["gamma_selfpv_to_uhi"]
    merged["gain_rate_pct"] = merged["loop_gain"] * 100.0
    merged["amp_after_one_loop_pct"] = (1.0 + merged["loop_gain"]) * 100.0

    lows, highs = [], []
    for row in merged.itertuples(index=False):
        lo, hi = _loop_gain_ci(row.beta_lower_ci, row.beta_upper_ci, row.gamma_lower_ci, row.gamma_upper_ci)
        lows.append(lo)
        highs.append(hi)
    merged["loop_gain_lower_ci"] = lows
    merged["loop_gain_upper_ci"] = highs
    merged["gain_rate_lower_ci_pct"] = merged["loop_gain_lower_ci"] * 100.0
    merged["gain_rate_upper_ci_pct"] = merged["loop_gain_upper_ci"] * 100.0

    g_low = float(merged.loc[merged["temp_bin"] == "20-25", "loop_gain"].iloc[0])
    beta_mid = float(merged.loc[merged["temp_bin"].isin(["25-30", "30-35"]), "beta_uhi_to_allused"].mean())
    gamma_mid = float(merged.loc[merged["temp_bin"].isin(["25-30", "30-35"]), "gamma_selfpv_to_uhi"].mean())
    g_mid = beta_mid * gamma_mid
    g_high = float(merged.loc[merged["temp_bin"] == "35-40", "loop_gain"].iloc[0])

    r1 = pd.read_csv(args.r1_csv).copy()
    r1["temp_center"] = r1["temp_bin"].map(_temp_center)
    r1 = r1.sort_values("temp_center")

    r2 = pd.read_csv(args.r2_csv).copy()
    allused = r2[r2["component"] == "power_allused"].copy()
    allused["temp_center"] = allused["temp_bin"].map(_temp_center)
    allused = allused.sort_values("temp_center")
    buy = r2[r2["component"] == "power_buy"].copy()
    buy["temp_center"] = buy["temp_bin"].map(_temp_center)
    buy = buy.sort_values("temp_center")

    return merged, r1, allused, buy, g_low, g_mid, g_high


def make_panel_b(merged: pd.DataFrame, out_png: Path, out_csv: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.6, 5.8))
    ax.set_title("B: Loop Net Gain Phase Transition", loc="left", fontweight="bold", fontsize=20)
    _add_temperature_background(ax)

    x_c = merged["temp_center"].to_numpy()
    y_gain = merged["gain_rate_pct"].to_numpy()
    y_l = merged["gain_rate_lower_ci_pct"].to_numpy()
    y_u = merged["gain_rate_upper_ci_pct"].to_numpy()
    x_dense, y_dense = _smooth_curve(x_c, y_gain)
    _, yl_dense = _smooth_curve(x_c, y_l)
    _, yu_dense = _smooth_curve(x_c, y_u)

    ax.fill_between(x_dense, yl_dense, yu_dense, color="#b4467a", alpha=0.18, zorder=1)
    ax.plot(x_dense, y_dense, color="#8e1a4e", linewidth=2.8, zorder=2)
    ax.errorbar(
        x_c,
        y_gain,
        yerr=[y_gain - y_l, y_u - y_gain],
        fmt="o",
        color="#8e1a4e",
        ecolor="#8e1a4e",
        capsize=4,
        markersize=6.0,
        zorder=3,
    )
    ax.axhline(0, color="#404040", linestyle="--", linewidth=1.0)
    ax.axvline(25, color="#888888", linestyle="--", linewidth=0.9)
    ax.axvline(35, color="#c7373a", linestyle="--", linewidth=1.4)

    y_min = min(yl_dense.min(), -0.18)
    y_max = max(yu_dense.max(), 0.55)
    pad = (y_max - y_min) * 0.08
    ax.set_ylim(y_min - pad, y_max + pad)
    ax.text(35.25, ax.get_ylim()[1] * 0.90, "Phase transition\n(35°C)", fontsize=14.5, color="#a51c23", ha="left", va="center")
    ax.text(22.5, 0.11, "Weak +", fontsize=13.5, color="#7f5d1b", ha="center")
    ax.text(30.0, -0.12, "Negative", fontsize=13.5, color="#0d5e95", ha="center")
    ax.text(37.2, 0.24, "Positive", fontsize=13.5, color="#a51c23", ha="center")

    ax.set_xlim(20, 40)
    ax.set_xlabel("Background Temperature (°C)", fontsize=18)
    ax.set_ylabel("Loop Gain per Cycle (%)", fontsize=18)
    ax.tick_params(labelsize=14.5)
    ax.grid(axis="y", alpha=0.30, linewidth=0.35)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    labeled_path, notxt_path = save_two_versions(fig, out_png.stem, out_png.parent)
    plt.close(fig)
    merged.to_csv(out_csv, index=False)
    print(f"saved pdf: {labeled_path}")
    print(f"saved pdf: {notxt_path}")


def make_panel_c(g_low: float, g_mid: float, g_high: float, out_png: Path, out_csv: Path) -> None:
    regime_defs = [
        ("20–25°C (weak +)", g_low, "#d98c2f"),
        ("25–35°C (negative)", g_mid, "#1f77b4"),
        ("35–40°C (positive)", g_high, "#b2182b"),
    ]
    iterations = np.arange(0, 6)
    rows = []

    fig, ax = plt.subplots(figsize=(8.4, 5.8))
    ax.set_title("C: Regime-Specific Iterative Response", loc="left", fontweight="bold", fontsize=18)

    # Legend fixed at upper-left, with text labels moved away from it.
    text_offsets = {
        "20–25°C (weak +)": (1.16, -0.04),
        "25–35°C (negative)": (1.06, -0.22),
        "35–40°C (positive)": (1.18, 0.16),
    }
    for name, g_val, color in regime_defs:
        amp_pct = ((1.0 + g_val) ** iterations) * 100.0
        ax.plot(iterations, amp_pct, "o-", color=color, linewidth=2.2, markersize=5.0, label=name)
        tx, ty = text_offsets[name]
        ax.text(
            tx,
            amp_pct[1] + ty,
            f"{amp_pct[1]:.3f}%",
            color=color,
            fontsize=11.2,
            ha="left",
            va="center",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.72, pad=0.15),
        )
        for i, a in zip(iterations, amp_pct):
            rows.append({
                "series": name,
                "iteration": int(i),
                "loop_gain": float(g_val),
                "amplitude_pct": float(a),
                "amplitude_ratio": float(a / 100.0),
            })

    ax.axhline(100, color="#444444", linestyle="--", linewidth=1.0)
    ax.set_xlim(0, 5)
    y_all = np.hstack([((1.0 + g) ** iterations) * 100.0 for _, g, _ in regime_defs])
    ax.set_ylim(y_all.min() - 0.12, y_all.max() + 0.12)
    ax.set_xlabel("Feedback Iteration", fontsize=16)
    ax.set_ylabel("Relative Perturbation (% of initial)", fontsize=16)
    ax.tick_params(labelsize=13.5)
    ax.grid(axis="y", alpha=0.30, linewidth=0.35)
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(0.015, 0.985),
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.92,
        fontsize=11.2,
    )
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    labeled_path, notxt_path = save_two_versions(fig, out_png.stem, out_png.parent)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"saved pdf: {labeled_path}")
    print(f"saved pdf: {notxt_path}")


def make_panel_d(
    merged: pd.DataFrame,
    r1: pd.DataFrame,
    allused: pd.DataFrame,
    buy: pd.DataFrame,
    g_low: float,
    g_mid: float,
    g_high: float,
    out_png: Path,
    out_csv: Path,
) -> None:
    fig = plt.figure(figsize=(6.4, 10.2))
    canvas = fig.add_axes([0, 0, 1, 1])
    canvas.set_xlim(0, 1.0)
    canvas.set_ylim(0, 1)
    canvas.axis("off")
    canvas.text(0.03, 0.975, "D: Integrated Panorama", fontsize=16.5, fontweight="bold", ha="left", va="top")

    top = fig.add_axes([0.14, 0.68, 0.74, 0.22])
    mid = fig.add_axes([0.14, 0.43, 0.74, 0.20])
    bot = fig.add_axes([0.14, 0.14, 0.74, 0.23])

    # Top: R1 actual result with reference-like style.
    _add_temperature_background(top, alpha=0.92)
    x1 = r1["temp_center"].to_numpy()
    y1 = r1["Cumulative_Coef"].to_numpy()
    x1d, y1d = _smooth_curve(x1, y1, n=320)
    top.plot(x1d, y1d, color="#d7373a", linewidth=2.5)
    top.fill_between(x1d, y1d - 0.0008, y1d + 0.0008, color="#d7373a", alpha=0.12)
    top.axhline(0, color="#404040", linestyle="--", linewidth=0.9)
    top.axvline(35, color="#d7373a", linestyle="--", linewidth=1.2)
    top.set_xlim(20, 40)
    top.set_xticklabels([])
    top.set_ylabel("Coefficient", fontsize=11)
    top.tick_params(axis="y", labelsize=9.5)
    top.text(
        0.03,
        0.94,
        "Physical channel: PV self-consumption → UHI",
        transform=top.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.7, ec="none"),
    )

    # Middle: R2 actual result with allused + buy.
    _add_temperature_background(mid, alpha=0.92)
    x2 = allused["temp_center"].to_numpy()
    y2 = allused["Cumulative_Coef"].to_numpy()
    xb = buy["temp_center"].to_numpy()
    yb = buy["Cumulative_Coef"].to_numpy()
    x2d, y2d = _smooth_curve(x2, y2, n=320)
    xbd, ybd = _smooth_curve(xb, yb, n=320)
    mid.fill_between(xbd, ybd, y2d, color="#cfe8cf", alpha=0.55, zorder=1)
    mid.plot(x2d, y2d, color="#6f6f6f", linewidth=2.2, label="allused")
    mid.plot(xbd, ybd, color="#d7373a", linewidth=2.2, label="buy")
    mid.axhline(0, color="#404040", linestyle="--", linewidth=0.9)
    mid.axvline(35, color="#d7373a", linestyle="--", linewidth=1.2)
    mid.set_xlim(20, 40)
    mid.set_xticklabels([])
    mid.set_ylabel("Coefficient", fontsize=11)
    mid.tick_params(axis="y", labelsize=9.5)
    mid.text(
        0.03,
        0.94,
        "Demand channel: UHI → Electricity",
        transform=mid.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.7, ec="none"),
    )
    mid.legend(frameon=False, loc="upper left", fontsize=9.8)

    # Bottom: actual loop gain.
    _add_temperature_background(bot, alpha=0.92)
    x_c = merged["temp_center"].to_numpy()
    y_gain = merged["gain_rate_pct"].to_numpy()
    y_l = merged["gain_rate_lower_ci_pct"].to_numpy()
    y_u = merged["gain_rate_upper_ci_pct"].to_numpy()
    x_dense, y_dense = _smooth_curve(x_c, y_gain, n=360)
    _, yl_dense = _smooth_curve(x_c, y_l, n=360)
    _, yu_dense = _smooth_curve(x_c, y_u, n=360)
    bot.fill_between(x_dense, yl_dense, yu_dense, color="#b4467a", alpha=0.18)
    bot.plot(x_dense, y_dense, color="#8e1a4e", linewidth=2.5)
    bot.axhline(0, color="#404040", linestyle="--", linewidth=1.0)
    bot.axvline(35, color="#d7373a", linestyle="--", linewidth=1.2)
    bot.set_xlim(20, 40)
    bot.tick_params(axis="y", labelsize=9.5)
    bot.set_ylabel("Loop Gain (%)", fontsize=11)
    bot.set_xlabel("Temperature (°C)", fontsize=12)
    bot.text(
        0.03,
        0.94,
        "Feedback loop gain",
        transform=bot.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.7, ec="none"),
    )


    out_png.parent.mkdir(parents=True, exist_ok=True)
    labeled_path, notxt_path = save_two_versions(fig, out_png.stem, out_png.parent)
    plt.close(fig)
    print(f"saved pdf: {labeled_path}")
    print(f"saved pdf: {notxt_path}")

    rows = []
    for row in r1.itertuples(index=False):
        rows.append({
            "panel": "R1_top",
            "temp_bin": row.temp_bin,
            "temp_center": row.temp_center,
            "series": "PV_to_UHI",
            "value": row.Cumulative_Coef,
            "lower_ci": row.Lower_CI if "Lower_CI" in r1.columns else np.nan,
            "upper_ci": row.Upper_CI if "Upper_CI" in r1.columns else np.nan,
        })
    for row in allused.itertuples(index=False):
        rows.append({
            "panel": "R2_top",
            "temp_bin": row.temp_bin,
            "temp_center": row.temp_center,
            "series": "UHI_to_allused",
            "value": row.Cumulative_Coef,
            "lower_ci": row.Lower_CI if "Lower_CI" in allused.columns else np.nan,
            "upper_ci": row.Upper_CI if "Upper_CI" in allused.columns else np.nan,
        })
    for row in buy.itertuples(index=False):
        rows.append({
            "panel": "R2_top",
            "temp_bin": row.temp_bin,
            "temp_center": row.temp_center,
            "series": "UHI_to_buy",
            "value": row.Cumulative_Coef,
            "lower_ci": row.Lower_CI if "Lower_CI" in buy.columns else np.nan,
            "upper_ci": row.Upper_CI if "Upper_CI" in buy.columns else np.nan,
        })
    for row in merged.itertuples(index=False):
        rows.append({
            "panel": "loop_gain_bottom",
            "temp_bin": row.temp_bin,
            "temp_center": row.temp_center,
            "series": "loop_gain",
            "value": row.gain_rate_pct,
            "lower_ci": row.gain_rate_lower_ci_pct,
            "upper_ci": row.gain_rate_upper_ci_pct,
        })
    rows.extend([
        {"panel": "bridge_summary", "temp_bin": "20-25", "loop_gain": g_low, "gain_rate_pct": g_low * 100.0, "sign_logic": "+ x +"},
        {"panel": "bridge_summary", "temp_bin": "25-35", "loop_gain": g_mid, "gain_rate_pct": g_mid * 100.0, "sign_logic": "- x +"},
        {"panel": "bridge_summary", "temp_bin": "35-40", "loop_gain": g_high, "gain_rate_pct": g_high * 100.0, "sign_logic": "+ x +"},
    ])
    pd.DataFrame(rows).to_csv(out_csv, index=False)


def main() -> None:
    args = parse_args()
    for p in [args.input, args.r1_csv, args.r2_csv]:
        if not p.exists():
            raise FileNotFoundError(f"Required file not found: {p}")

    _configure_fonts()
    merged, r1, allused, buy, g_low, g_mid, g_high = _load_core(args)
    make_panel_b(merged, args.b_output, args.b_data_output)
    make_panel_c(g_low, g_mid, g_high, args.c_output, args.c_data_output)
    make_panel_d(merged, r1, allused, buy, g_low, g_mid, g_high, args.d_output, args.d_data_output)
    print(f"saved csv: {args.b_data_output}")
    print(f"saved csv: {args.c_data_output}")
    print(f"saved csv: {args.d_data_output}")


if __name__ == "__main__":
    main()
