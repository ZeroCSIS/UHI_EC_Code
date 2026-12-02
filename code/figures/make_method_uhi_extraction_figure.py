#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from figure_export_utils import apply_academic_rcparams, save_two_versions

apply_academic_rcparams()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot method figure for UHI extraction (rural station selection + baseline series)."
    )
    parser.add_argument(
        "--station-meta",
        type=Path,
        required=True,
        help="Path to mainland_station_meta.csv",
    )
    parser.add_argument(
        "--tref",
        type=Path,
        required=True,
        help="Path to t_ref.parquet",
    )
    parser.add_argument(
        "--rural-candidates",
        type=Path,
        default=None,
        help="Optional path to rural_candidates.csv (used for station labels).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("Paper/method_uhi_extraction_station_baseline.png"),
        help="Output PNG path.",
    )
    parser.add_argument(
        "--data-output",
        type=Path,
        default=Path("Paper/method_uhi_extraction_station_baseline.csv"),
        help="Output CSV path.",
    )
    parser.add_argument(
        "--max-annotate",
        type=int,
        default=10,
        help="Maximum number of rural station labels to annotate.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.station_meta.exists():
        raise FileNotFoundError(f"Missing station meta: {args.station_meta}")
    if not args.tref.exists():
        raise FileNotFoundError(f"Missing t_ref file: {args.tref}")

    station = pd.read_csv(args.station_meta)
    t_ref = pd.read_parquet(args.tref).copy()
    if "timestamp" in t_ref.columns:
        t_ref["timestamp"] = pd.to_datetime(t_ref["timestamp"])
    else:
        raise ValueError("t_ref must contain `timestamp` column.")

    rural = station[station["is_rural"] == True].copy()
    urban = station[station["is_rural"] == False].copy()

    rural_label_col = None
    if args.rural_candidates is not None and args.rural_candidates.exists():
        rc = pd.read_csv(args.rural_candidates)
        if "mesh" in rc.columns:
            rc["mesh"] = rc["mesh"].astype(str)
            station["mesh"] = station["mesh"].astype(str)
            station = station.merge(
                rc[["mesh"] + [c for c in ["station_en", "station_ja"] if c in rc.columns]],
                on="mesh",
                how="left",
            )
            rural = station[station["is_rural"] == True].copy()
            urban = station[station["is_rural"] == False].copy()
    if "station_en" in rural.columns:
        rural_label_col = "station_en"
    elif "station_ja" in rural.columns:
        rural_label_col = "station_ja"
    else:
        rural_label_col = "mesh"

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8))
    ax0, ax1 = axes

    # Panel A: station selection.
    ax0.scatter(
        urban["lon"],
        urban["lat"],
        s=44,
        c="#2b7bbb",
        edgecolors="#1f4d72",
        linewidths=0.5,
        alpha=0.88,
        label="Urban/mainland stations",
    )
    ax0.scatter(
        rural["lon"],
        rural["lat"],
        s=58,
        c="#d14a4a",
        edgecolors="#7a1f1f",
        linewidths=0.7,
        alpha=0.95,
        label="Rural reference candidates",
    )

    # Annotate top farthest rural stations (deterministic ordering).
    if not rural.empty:
        ann = rural.sort_values(["dist_km"], ascending=[False]).head(args.max_annotate)
        for _, row in ann.iterrows():
            ax0.annotate(
                str(row[rural_label_col]),
                (float(row["lon"]), float(row["lat"])),
                fontsize=7.5,
                xytext=(2, 2),
                textcoords="offset points",
                color="#222222",
            )

    ax0.set_title("A. Mainland Station Classification")
    ax0.set_xlabel("Longitude")
    ax0.set_ylabel("Latitude")
    ax0.grid(alpha=0.25, linewidth=0.4)
    ax0.legend(frameon=False, fontsize=8, loc="best")

    # Panel B: baseline temperature construction.
    ax1.plot(t_ref["timestamp"], t_ref["t_ref_mean"], color="#2b7bbb", linewidth=1.3, label="mean (main)")
    ax1.plot(t_ref["timestamp"], t_ref["t_ref_q25"], color="#d14a4a", linewidth=1.3, label="q25 (main)")
    if "t_ref_mean_alt" in t_ref.columns:
        ax1.plot(
            t_ref["timestamp"],
            t_ref["t_ref_mean_alt"],
            color="#2b7bbb",
            linestyle="--",
            linewidth=1.1,
            label="mean (alt)",
        )
    if "t_ref_q25_alt" in t_ref.columns:
        ax1.plot(
            t_ref["timestamp"],
            t_ref["t_ref_q25_alt"],
            color="#d14a4a",
            linestyle="--",
            linewidth=1.1,
            label="q25 (alt)",
        )

    ax1.set_title("B. Baseline Temperature Series")
    ax1.set_xlabel("Time")
    ax1.set_ylabel("Temperature (°C)")
    ax1.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=7))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    for label in ax1.get_xticklabels():
        label.set_rotation(20)
        label.set_ha("right")
    ax1.grid(alpha=0.25, linewidth=0.4)
    ax1.legend(frameon=False, fontsize=8, loc="best")

    fig.suptitle("Method Figure: UHI Reference Selection and Baseline Construction", y=1.02, fontsize=12)
    fig.tight_layout()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    labeled_path, notxt_path = save_two_versions(fig, args.output.stem, args.output.parent)
    plt.close(fig)

    station_export = station.copy()
    station_export["panel"] = "station_meta"
    t_export = t_ref.copy()
    t_export["panel"] = "t_ref"
    out = pd.concat([station_export, t_export], ignore_index=True, sort=False)
    out.to_csv(args.data_output, index=False)

    print(f"saved pdf: {labeled_path}")
    print(f"saved pdf: {notxt_path}")
    print(f"saved csv: {args.data_output}")


if __name__ == "__main__":
    main()
