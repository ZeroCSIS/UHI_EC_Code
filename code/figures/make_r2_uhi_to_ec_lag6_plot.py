#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figure_export_utils import apply_academic_rcparams, save_two_versions

apply_academic_rcparams()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot R2 temperature-bin cumulative coefficients for UHI->EC at lag=6 "
            "using power_allused and power_buy."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to temp_bins_cumulative_components_compare_full.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("Paper/r2_uhi_to_ec_lag6_allused_buy_bins_line.png"),
        help="Output PNG path.",
    )
    parser.add_argument(
        "--data-output",
        type=Path,
        default=Path("Paper/r2_uhi_to_ec_lag6_allused_buy_bins_line.csv"),
        help="Output CSV path.",
    )
    parser.add_argument(
        "--lag",
        type=int,
        default=6,
        help="Lag to plot (default: 6, i.e. 3h).",
    )
    parser.add_argument(
        "--buy-start-bin",
        type=str,
        default="25-30",
        help="Temperature bin from which the buy line starts (earlier bins are hidden in plot).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(f"Input file not found: {args.input}")

    df = pd.read_csv(args.input)
    sub = df[
        (df["direction"] == "UHI_to_power")
        & (df["Lag"] == args.lag)
        & (df["component"].isin(["power_allused", "power_buy"]))
    ].copy()
    if sub.empty:
        raise ValueError("No matching rows found for UHI_to_power, lag, and components.")

    order = ["20-25", "25-30", "30-35", "35-40"]
    sub["subset"] = pd.Categorical(sub["subset"], categories=order, ordered=True)
    sub = sub.sort_values(["component", "subset"])

    out_csv = sub.copy()
    out_csv = out_csv.rename(columns={"subset": "temp_bin"})
    out_csv = out_csv[
        ["temp_bin", "Lag", "component", "Cumulative_Coef", "Lower_CI", "Upper_CI", "direction", "sig"]
    ]
    out_csv.to_csv(args.data_output, index=False)

    allused = sub[sub["component"] == "power_allused"].sort_values("subset")
    buy = sub[sub["component"] == "power_buy"].sort_values("subset")
    if len(allused) != 4 or len(buy) != 4:
        raise ValueError("Expected four temperature bins for both power_allused and power_buy.")

    x = np.arange(4)

    if args.buy_start_bin not in order:
        raise ValueError(f"--buy-start-bin must be one of {order}, got: {args.buy_start_bin}")
    buy_start_idx = order.index(args.buy_start_bin)
    buy_plot_coef = buy["Cumulative_Coef"].to_numpy().astype(float).copy()
    buy_plot_low = (buy["Cumulative_Coef"] - buy["Lower_CI"]).to_numpy().astype(float).copy()
    buy_plot_high = (buy["Upper_CI"] - buy["Cumulative_Coef"]).to_numpy().astype(float).copy()
    if buy_start_idx > 0:
        buy_plot_coef[:buy_start_idx] = np.nan
        buy_plot_low[:buy_start_idx] = np.nan
        buy_plot_high[:buy_start_idx] = np.nan

    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    ax.axhline(0, color="#666666", linewidth=1.0, linestyle="--")

    # Highlight PV absorption wedge: allused - buy (electricity not passed to grid purchase).
    ax.fill_between(
        x,
        buy_plot_coef,
        allused["Cumulative_Coef"].to_numpy(),
        color="#cfe8cf",
        alpha=0.65,
        zorder=1,
        label="_nolegend_",
    )

    ax.errorbar(
        x,
        allused["Cumulative_Coef"].to_numpy(),
        yerr=[
            (allused["Cumulative_Coef"] - allused["Lower_CI"]).to_numpy(),
            (allused["Upper_CI"] - allused["Cumulative_Coef"]).to_numpy(),
        ],
        fmt="o-",
        color="#555555",
        ecolor="#555555",
        linewidth=2.0,
        markersize=6.8,
        capsize=4.5,
        zorder=3,
        label="allused",
    )

    ax.errorbar(
        x,
        buy_plot_coef,
        yerr=[
            buy_plot_low,
            buy_plot_high,
        ],
        fmt="s--",
        color="#c92a2a",
        ecolor="#c92a2a",
        linewidth=2.0,
        markersize=6.8,
        capsize=4.5,
        zorder=4,
        label="buy",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(order, fontsize=13)
    ax.set_xlabel("Background Temperature (°C)", fontsize=15)
    ax.set_ylabel("Cumulative Regression Coefficient", fontsize=15)
    ax.set_title("Empirical Coefficient Comparison", fontsize=15, fontweight="bold")
    ax.tick_params(axis="y", labelsize=13)
    ax.grid(axis="y", linewidth=0.35, alpha=0.28)
    ax.legend(frameon=False, loc="upper left", fontsize=13, handlelength=2.2)
    ax.annotate(
        "PV self-consumption\nabsorption",
        xy=(2.15, 1.20),
        xytext=(2.45, 1.70),
        fontsize=13,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="-|>", color="#666666", lw=1.2),
    )
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)
    fig.tight_layout()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    labeled_path, notxt_path = save_two_versions(fig, args.output.stem, args.output.parent)
    plt.close(fig)
    print(f"saved pdf: {labeled_path}")
    print(f"saved pdf: {notxt_path}")
    print(f"saved csv: {args.data_output}")


if __name__ == "__main__":
    main()
