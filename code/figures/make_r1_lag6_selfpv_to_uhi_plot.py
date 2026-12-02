#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from figure_export_utils import apply_academic_rcparams, save_two_versions

apply_academic_rcparams()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot temperature-bin coefficients for EC(selfpvuse)->UHI at lag=6 "
            "from temp_bins_cumulative_components_compare_full.csv."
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
        default=None,
        help="Output png path (default: <input_dir>/r1_ec_selfpv_to_uhi_lag6_bins_line.png)",
    )
    parser.add_argument(
        "--data-output",
        type=Path,
        default=None,
        help="Output csv path (default: same folder/stem as --output, .csv)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    out_png_path = (
        args.output
        if args.output is not None
        else input_path.parent / "r1_ec_selfpv_to_uhi_lag6_bins_line.png"
    )
    out_csv_path = (
        args.data_output
        if args.data_output is not None
        else out_png_path.with_suffix(".csv")
    )

    df = pd.read_csv(input_path)
    sub = df[
        (df["Lag"] == 6)
        & (df["direction"] == "power_to_UHI")
        & (df["component"] == "power_selfpvuse")
    ].copy()
    if sub.empty:
        raise ValueError("No rows matched Lag=6, direction=power_to_UHI, component=power_selfpvuse")

    order = ["20-25", "25-30", "30-35", "35-40"]
    sub["subset"] = pd.Categorical(sub["subset"], categories=order, ordered=True)
    sub = sub.sort_values("subset")
    export_cols = ["subset", "Lag", "Cumulative_Coef", "Lower_CI", "Upper_CI", "direction", "component", "sig"]
    sub_export = sub[export_cols].copy()
    sub_export = sub_export.rename(columns={"subset": "temp_bin"})

    x = list(range(len(sub)))
    y = sub["Cumulative_Coef"].to_numpy()
    yerr_low = (sub["Cumulative_Coef"] - sub["Lower_CI"]).to_numpy()
    yerr_high = (sub["Upper_CI"] - sub["Cumulative_Coef"]).to_numpy()

    y_min = float(sub["Lower_CI"].min())
    y_max = float(sub["Upper_CI"].max())
    span = y_max - y_min
    pad = max(span * 0.12, 0.0015)
    lower = y_min - pad
    upper = y_max + pad

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.set_ylim(lower, upper)

    # Match the conceptual panel style: red (net heating) above zero, blue (net cooling) below zero.
    ax.axhspan(0, upper, color="#f3cccc", alpha=0.7, zorder=0)
    ax.axhspan(lower, 0, color="#cfe2f3", alpha=0.75, zorder=0)

    ax.errorbar(
        x,
        y,
        yerr=[yerr_low, yerr_high],
        fmt="o-",
        linewidth=2.0,
        markersize=6.8,
        capsize=4.5,
        color="#111111",
        ecolor="#111111",
        zorder=3,
    )
    ax.axhline(0, color="#333333", linewidth=1.2, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels(sub["subset"].astype(str).tolist(), fontsize=13)
    ax.set_xlabel("Background Temperature (°C)", fontsize=15)
    ax.set_ylabel("Coefficient (EC selfpvuse -> UHI)", fontsize=15)
    ax.tick_params(axis="y", labelsize=13)
    ax.text(
        0.02,
        0.96,
        "Net heating",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=15,
        fontweight="bold",
    )
    ax.text(
        0.02,
        0.05,
        "Net cooling",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=15,
        fontweight="bold",
    )
    ax.grid(axis="y", linewidth=0.35, alpha=0.25)
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)
    fig.tight_layout()

    out_png_path.parent.mkdir(parents=True, exist_ok=True)
    labeled_path, notxt_path = save_two_versions(fig, out_png_path.stem, out_png_path.parent)
    plt.close(fig)
    sub_export.to_csv(out_csv_path, index=False)
    print(f"saved pdf: {labeled_path}")
    print(f"saved pdf: {notxt_path}")
    print(f"saved csv: {out_csv_path}")


if __name__ == "__main__":
    main()
