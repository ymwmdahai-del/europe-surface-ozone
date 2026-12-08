#!/usr/bin/env python3
"""Fit the station-spacing MAE curve and locate its plateau onset."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import make_smoothing_spline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Density-wise MAE summary CSV")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    with args.input.open(encoding="utf-8-sig", newline="") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: int(row["density_index"]))
    density_index = [int(row["density_index"]) for row in rows]
    site_count = [int(row["site_count"]) for row in rows]
    spacing = np.array([float(row["nn_mean_km"]) for row in rows])
    mae_mean = np.array([float(row["MAE_mean"]) for row in rows])
    mae_sd = [float(row["MAE_sd"]) for row in rows]
    q = -np.log10(spacing)
    spline = make_smoothing_spline(q, mae_mean)
    smoothed_mae = spline(q)
    slope = spline.derivative()(q)
    absolute_slope = np.abs(slope)
    threshold_fraction = 0.10
    min_levels = 5
    max_slope = float(absolute_slope.max())
    threshold = threshold_fraction * max_slope
    below = absolute_slope < threshold
    # The sustained below-threshold run starts immediately after the last exceedance.
    exceedances = np.flatnonzero(~below)
    onset = int(exceedances[-1] + 1) if exceedances.size else 0
    if len(rows) - onset < min_levels:
        raise ValueError("The fitted curve has no plateau under the paper's five-level rule.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    table_path = args.output_dir / "mae_spacing_platform_local_slopes.csv"
    with table_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "density_index", "site_count", "spacing_km", "q_minus_log10_spacing", "mae_mean",
            "mae_sd", "smoothed_mae", "local_slope_dmae_dq", "absolute_local_slope",
            "below_slope_threshold", "at_or_after_platform_onset",
        ])
        writer.writerows(zip(
            density_index, site_count, spacing, q, mae_mean, mae_sd, smoothed_mae, slope,
            absolute_slope, below, np.arange(len(rows)) >= onset,
        ))

    summary = {
        "method": "Cubic smoothing spline fitted to MAE against q = -log10(station spacing), "
        "with smoothing selected by generalized cross-validation.",
        "platform_rule": "The first observed level with an absolute fitted slope below 10% of "
        "the maximum across at least five consecutive levels and all subsequent levels.",
        "source": str(args.input),
        "n_levels": len(rows),
        "q_definition": "q = -log10(d), where d is mean nearest-neighbor station spacing in km.",
        "slope_threshold_fraction_of_maximum": threshold_fraction,
        "maximum_absolute_slope_dmae_dq": max_slope,
        "slope_threshold_dmae_dq": threshold,
        "persistence_window_levels": min_levels,
        "platform_onset": {
            "density_index": density_index[onset],
            "site_count": site_count[onset],
            "station_spacing_km": float(spacing[onset]),
            "q_minus_log10_spacing": float(q[onset]),
            "observed_mae": float(mae_mean[onset]),
            "smoothed_mae": float(smoothed_mae[onset]),
            "local_slope_dmae_dq": float(slope[onset]),
            "absolute_local_slope": float(absolute_slope[onset]),
        },
    }
    summary_path = args.output_dir / "mae_spacing_platform_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
