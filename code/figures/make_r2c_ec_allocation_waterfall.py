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
            "Build R2 panel-C style electricity-source allocation chart from "
            "UHI->EC lagged coefficients."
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
        default=Path("Paper/r2c_uhi_to_ec_allocation_waterfall_lag6.png"),
        help="Output PNG path.",
    )
    parser.add_argument(
        "--data-output",
        type=Path,
        default=Path("Paper/r2c_uhi_to_ec_allocation_waterfall_lag6.csv"),
        help="Output CSV path.",
    )
    parser.add_argument(
        "--lag",
        type=int,
        default=6,
        help="Lag to use (default: 6).",
    )
    return parser.parse_args()


def _pick(df: pd.DataFrame, comp: str) -> pd.DataFrame:
    out = df[df["component"] == comp].copy()
    order = ["25-30", "30-35", "35-40"]
    out = out[out["subset"].isin(order)].copy()
    out["subset"] = pd.Categorical(out["subset"], categories=order, ordered=True)
    return out.sort_values("subset")


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(f"Input file not found: {args.input}")

    df = pd.read_csv(args.input)
    sub = df[
        (df["direction"] == "UHI_to_power")
        & (df["Lag"] == args.lag)
        & (df["component"].isin(["power_allused", "power_buy", "power_selfpvuse"]))
    ].copy()
    if sub.empty:
        raise ValueError("No rows for UHI_to_power with selected lag and components.")

    allused = _pick(sub, "power_allused")
    buy = _pick(sub, "power_buy")
    pv = _pick(sub, "power_selfpvuse")
    if len(allused) != 3 or len(buy) != 3 or len(pv) != 3:
        raise ValueError("Expected 3 bins (25-30, 30-35, 35-40) for allused, buy, and power_selfpvuse.")

    merged = (
        allused[["subset", "Cumulative_Coef"]]
        .rename(columns={"Cumulative_Coef": "allused"})
        .merge(
            buy[["subset", "Cumulative_Coef"]].rename(columns={"Cumulative_Coef": "buy"}),
            on="subset",
            how="inner",
        )
        .merge(
            pv[["subset", "Cumulative_Coef"]].rename(columns={"Cumulative_Coef": "selfpvuse"}),
            on="subset",
            how="inner",
        )
    )

    # New plotting rule:
    # total bar length is fixed to |allused|;
    # partition by relative |PV| and |BUY|, directions follow signs of PV and BUY.
    denom = merged["selfpvuse"].abs() + merged["buy"].abs()
    denom = denom.replace(0, np.nan)
    merged["pv_scaled_abs"] = merged["allused"].abs() * merged["selfpvuse"].abs() / denom
    merged["buy_scaled_abs"] = merged["allused"].abs() * merged["buy"].abs() / denom
    merged["pv_scaled_signed"] = np.sign(merged["selfpvuse"]) * merged["pv_scaled_abs"]
    merged["buy_scaled_signed"] = np.sign(merged["buy"]) * merged["buy_scaled_abs"]
    merged = merged.rename(columns={"subset": "temp_bin"})
    merged.to_csv(args.data_output, index=False)

    x_labels = merged["temp_bin"].astype(str).tolist()
    x = np.arange(len(x_labels))
    bar_w = 0.42

    allused_v = merged["allused"].to_numpy()
    buy_scaled = merged["buy_scaled_signed"].to_numpy()
    buy_pos = np.where(buy_scaled > 0, buy_scaled, 0.0)
    buy_neg = np.where(buy_scaled < 0, buy_scaled, 0.0)
    stack_top = np.where(buy_scaled > 0, allused_v + buy_scaled, allused_v)
    stack_bottom = np.minimum(0.0, np.minimum(allused_v, buy_scaled))

    y_data_max = float(np.nanmax(np.r_[stack_top, 0.0]))
    y_data_min = float(np.nanmin(np.r_[stack_bottom, 0.0]))
    y_span = max(y_data_max - y_data_min, 1e-6)
    y_upper = y_data_max + 0.25 * y_span
    y_lower = y_data_min - 0.08 * y_span

    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    ax.axhline(0, color="#666666", linewidth=1.0, linestyle="--")

    bar_w = 0.46
    bar_x = x
    ax.bar(
        bar_x,
        allused_v,
        width=bar_w,
        color="#2b7bbb",
        edgecolor="#1c4f73",
        alpha=0.95,
        label="allused",
    )

    # Overlapped/stacked rule:
    # - buy > 0: stack on top of allused bar
    # - buy < 0: draw from zero downward
    buy_label_used = False
    for i, xi in enumerate(bar_x):
        if buy_pos[i] > 0:
            ax.bar(
                xi,
                buy_pos[i],
                width=bar_w,
                bottom=allused_v[i],
                color="#d62728",
                edgecolor="#8f1a1b",
                alpha=0.95,
                label="buy" if not buy_label_used else "_nolegend_",
            )
            buy_label_used = True
        if buy_neg[i] < 0:
            ax.bar(
                xi,
                buy_neg[i],
                width=bar_w,
                bottom=0.0,
                color="#d62728",
                edgecolor="#8f1a1b",
                alpha=0.95,
                label="buy" if not buy_label_used else "_nolegend_",
            )
            buy_label_used = True

    # Value labels on allused bars.
    label_offset = 0.05 * y_span
    for xi, yi, ytop in zip(bar_x, allused_v, stack_top):
        y_text = ytop + label_offset
        ax.text(
            xi,
            y_text,
            f"{yi:+.3f}",
            ha="center",
            va="bottom",
            fontsize=12,
            color="#333333",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=13)
    ax.set_ylim(y_lower, y_upper)
    ax.set_xlabel("Background Temperature (°C)", fontsize=15)
    ax.set_ylabel("Cumulative Regression Coefficient", fontsize=15)
    ax.set_title("Electricity Source Allocation Waterfall Chart", pad=10, fontsize=15, fontweight="bold")
    ax.tick_params(axis="y", labelsize=13)
    ax.grid(axis="y", linewidth=0.35, alpha=0.28)
    ax.legend(frameon=False, fontsize=13, loc="upper left")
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
