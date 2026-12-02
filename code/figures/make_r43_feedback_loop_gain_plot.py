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
            "Build R4.3 feedback-loop metrics and plot from "
            "temp_bins_cumulative_components_compare_full.csv."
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
        default=Path("Paper/r43_feedback_loop_gain_lag6.png"),
        help="Output PNG path.",
    )
    parser.add_argument(
        "--data-output",
        type=Path,
        default=Path("Paper/r43_feedback_loop_gain_lag6.csv"),
        help="Output CSV path.",
    )
    parser.add_argument(
        "--lag",
        type=int,
        default=6,
        help="Lag to use (default: 6, i.e. 3h).",
    )
    return parser.parse_args()


def _ordered(sub: pd.DataFrame) -> pd.DataFrame:
    order = ["20-25", "25-30", "30-35", "35-40"]
    out = sub[sub["subset"].isin(order)].copy()
    out["subset"] = pd.Categorical(out["subset"], categories=order, ordered=True)
    return out.sort_values("subset")


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(f"Input file not found: {args.input}")

    df = pd.read_csv(args.input)
    base = df[df["Lag"] == args.lag].copy()

    beta = _ordered(
        base[
            (base["direction"] == "UHI_to_power")
            & (base["component"] == "power_allused")
        ]
    ).copy()
    gamma = _ordered(
        base[
            (base["direction"] == "power_to_UHI")
            & (base["component"] == "power_selfpvuse")
        ]
    ).copy()

    if len(beta) != 4 or len(gamma) != 4:
        raise ValueError("Expected 4 bins for beta and gamma at selected lag.")

    merged = (
        beta[["subset", "Cumulative_Coef", "Lower_CI", "Upper_CI"]]
        .rename(
            columns={
                "Cumulative_Coef": "beta_uhi_to_allused",
                "Lower_CI": "beta_lower_ci",
                "Upper_CI": "beta_upper_ci",
            }
        )
        .merge(
            gamma[["subset", "Cumulative_Coef", "Lower_CI", "Upper_CI"]].rename(
                columns={
                    "Cumulative_Coef": "gamma_selfpv_to_uhi",
                    "Lower_CI": "gamma_lower_ci",
                    "Upper_CI": "gamma_upper_ci",
                }
            ),
            on="subset",
            how="inner",
        )
    )

    merged["loop_gain"] = merged["beta_uhi_to_allused"] * merged["gamma_selfpv_to_uhi"]
    merged["gain_rate_pct"] = merged["loop_gain"] * 100.0
    merged["amp_after_one_loop_pct"] = (1.0 + merged["loop_gain"]) * 100.0
    merged = merged.rename(columns={"subset": "temp_bin"})
    merged.to_csv(args.data_output, index=False)

    x_labels = merged["temp_bin"].astype(str).tolist()
    x = np.arange(len(x_labels))

    beta_v = merged["beta_uhi_to_allused"].to_numpy()
    beta_err = np.vstack(
        [
            (merged["beta_uhi_to_allused"] - merged["beta_lower_ci"]).to_numpy(),
            (merged["beta_upper_ci"] - merged["beta_uhi_to_allused"]).to_numpy(),
        ]
    )
    gamma_v = merged["gamma_selfpv_to_uhi"].to_numpy()
    gamma_err = np.vstack(
        [
            (merged["gamma_selfpv_to_uhi"] - merged["gamma_lower_ci"]).to_numpy(),
            (merged["gamma_upper_ci"] - merged["gamma_selfpv_to_uhi"]).to_numpy(),
        ]
    )

    gain_pct = merged["gain_rate_pct"].to_numpy()
    amp_pct = merged["amp_after_one_loop_pct"].to_numpy()

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(8.2, 6.6),
        sharex=True,
        gridspec_kw={"height_ratios": [1.35, 1.0]},
    )

    h_beta = ax1.errorbar(
        x,
        beta_v,
        yerr=beta_err,
        fmt="o-",
        color="#2b7bbb",
        ecolor="#2b7bbb",
        linewidth=2.0,
        markersize=6,
        capsize=4,
        label=r"$\beta$: UHI$\rightarrow$allused",
    )
    ax1.axhline(0.0, color="#666666", linewidth=1.0, linestyle="--")
    ax1.set_ylabel(r"$\beta$ coefficient")
    ax1.grid(axis="y", linewidth=0.35, alpha=0.35)

    ax1r = ax1.twinx()
    h_gamma = ax1r.errorbar(
        x,
        gamma_v,
        yerr=gamma_err,
        fmt="s-",
        color="#c92a2a",
        ecolor="#c92a2a",
        linewidth=1.8,
        markersize=5.2,
        capsize=4,
        label=r"$\gamma$: selfpvuse$\rightarrow$UHI",
    )
    ax1r.axhline(0.0, color="#666666", linewidth=1.0, linestyle="--")
    ax1r.set_ylabel(r"$\gamma$ coefficient")

    handles = [h_beta, h_gamma]
    labels = [h.get_label() for h in handles]
    ax1.legend(handles, labels, loc="upper left", frameon=False, fontsize=9)
    ax1.set_title("R4.3: Bidirectional feedback components and loop gain (lag=6, 3h)")

    colors = ["#d62728" if v > 0 else "#1f77b4" for v in gain_pct]
    ax2.axhline(0.0, color="#666666", linewidth=1.0, linestyle="--")
    bars = ax2.bar(x, gain_pct, width=0.56, color=colors, edgecolor="#333333", alpha=0.9)
    ax2.set_ylabel("Loop gain per cycle (%)")
    ax2.set_xlabel("Temperature bins (C)")
    ax2.grid(axis="y", linewidth=0.35, alpha=0.35)

    y_abs_max = max(abs(float(gain_pct.min())), abs(float(gain_pct.max())))
    y_lim = max(y_abs_max * 1.55, 0.25)
    ax2.set_ylim(-y_lim, y_lim)

    for i, (b, gp, ap) in enumerate(zip(bars, gain_pct, amp_pct)):
        y = b.get_height()
        if y >= 0:
            txt_y = y + 0.03 * y_lim
            va = "bottom"
        else:
            txt_y = y - 0.03 * y_lim
            va = "top"
        ax2.text(
            i,
            txt_y,
            f"{gp:+.3f}%\n({ap:.3f}%)",
            ha="center",
            va=va,
            fontsize=8.5,
            color="#222222",
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels)
    fig.text(
        0.11,
        0.018,
        r"Note: net loop gain $G=\beta(\mathrm{UHI}\rightarrow\mathrm{allused})\times\gamma(\mathrm{selfpvuse}\rightarrow\mathrm{UHI})$.",
        fontsize=8.5,
        color="#444444",
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    labeled_path, notxt_path = save_two_versions(fig, args.output.stem, args.output.parent)
    plt.close(fig)

    print(f"saved pdf: {labeled_path}")
    print(f"saved pdf: {notxt_path}")
    print(f"saved csv: {args.data_output}")


if __name__ == "__main__":
    main()
