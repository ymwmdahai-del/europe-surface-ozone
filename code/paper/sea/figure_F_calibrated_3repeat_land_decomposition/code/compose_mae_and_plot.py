#!/usr/bin/env python3
"""Compose calibrated land MAE decomposition with frozen original ocean/base MAE."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import sha256_file, write_csv, write_json
from config import FIGURE_DIR, METRIC_DIR, STATE_DIR, ensure_directories


def read_rows(path: Path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def number(row, key):
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return np.nan


def compose(mode: str):
    land_path = METRIC_DIR / f"random_land_mae_{mode}.csv"
    original_path = METRIC_DIR / f"original_mae_curves_{mode}.csv"
    land, original = read_rows(land_path), read_rows(original_path)
    if len(land) != len(original):
        raise ValueError("Random-land and frozen-original MAE bins differ")
    rows = []
    for new, old in zip(land, original):
        if (number(new, "lower_km"), number(new, "upper_km")) != (number(old, "lower_km"), number(old, "upper_km")):
            raise ValueError("Distance-bin mismatch")
        base, base_low, base_high = (number(old, key) for key in ("model_base_mae", "model_base_mae_ci95_low", "model_base_mae_ci95_high"))
        ocean, ocean_low, ocean_high = (number(old, key) for key in ("ocean_mae", "ocean_mae_ci95_low", "ocean_mae_ci95_high"))
        land_mae, land_low, land_high = (number(new, key) for key in ("land_mae", "land_mae_ci95_low", "land_mae_ci95_high"))
        rows.append({"bin": int(number(old, "bin")), "distance_label_km": old["distance_label_km"], "lower_km": number(old, "lower_km"), "upper_km": number(old, "upper_km"),
                     "common_support": new["common_support"], "land_mae": land_mae, "land_mae_ci95_low": land_low, "land_mae_ci95_high": land_high,
                     "ocean_mae": ocean, "ocean_mae_ci95_low": ocean_low, "ocean_mae_ci95_high": ocean_high,
                     "model_base_mae": base, "model_base_mae_ci95_low": base_low, "model_base_mae_ci95_high": base_high,
                     "pure_distance_mae_increment": land_mae - base,
                     "pure_distance_mae_increment_ci95_low": land_low - base_high,
                     "pure_distance_mae_increment_ci95_high": land_high - base_low,
                     "domain_transfer_mae_increment": ocean - land_mae,
                     "domain_transfer_mae_increment_ci95_low": ocean_low - land_high,
                     "domain_transfer_mae_increment_ci95_high": ocean_high - land_low,
                     "land_N": int(number(new, "N")), "ocean_N": int(number(old, "ocean_N")),
                     "effective_scenarios": int(number(new, "effective_scenarios")), "effective_repeats": int(number(new, "effective_repeats"))})
    output = METRIC_DIR / f"mae_decomposition_random_land_{mode}.csv"
    write_csv(output, rows)
    write_json(STATE_DIR / f"mae_composition_{mode}.json", {
        "frozen_original_mae_curves": str(original_path), "frozen_original_mae_sha256": sha256_file(original_path),
        "new_random_land_mae": str(land_path), "new_random_land_mae_sha256": sha256_file(land_path),
        "frozen_fields": ["ocean_mae", "ocean_mae_ci95_low", "ocean_mae_ci95_high", "model_base_mae", "model_base_mae_ci95_low", "model_base_mae_ci95_high"],
        "changed_fields": ["land_mae", "pure_distance_mae_increment", "domain_transfer_mae_increment"],
        "definition": "MAE components: land MAE is the calibrated 3-repeat random-network MAE; pure-distance increment is land MAE minus frozen baseline MAE; domain-transfer increment is frozen ocean MAE minus land MAE.",
        "ci_method": "conservative endpoint propagation; frozen-original and random-land intervals are not joint bootstrap replicates"})
    return rows


def plot(rows):
    x = np.array([(r["lower_km"] + r["upper_km"]) / 2 for r in rows])
    fig, ax = plt.subplots(figsize=(9, 5.8))
    specs = (("model_base_mae", "#636363", "Original model baseline MAE (frozen)"),
             ("pure_distance_mae_increment", "#31a354", "Random-network pure distance MAE increment"),
             ("domain_transfer_mae_increment", "#de2d26", "Recomposed domain-transfer MAE increment"))
    for key, color, label in specs:
        y = np.array([r[key] for r in rows])
        low = np.array([r[f"{key}_ci95_low"] for r in rows])
        high = np.array([r[f"{key}_ci95_high"] for r in rows])
        ax.plot(x, y, "o-", color=color, label=label)
        valid = np.isfinite(low) & np.isfinite(high)
        ax.fill_between(x[valid], low[valid], high[valid], color=color, alpha=.17)
    ax.axhline(0, color="k", lw=.8)
    ax.set(xlabel="Distance to nearest training station (km)", ylabel="MAE component (µg m⁻³)",
           title="Figure F-MAE — Calibrated 3-repeat land decomposition; ocean/base frozen", xlim=(-20, 2050))
    ax.legend(fontsize=8)
    ax.grid(alpha=.2)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(FIGURE_DIR / f"figure_F_mae_three_components.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("pilot", "full"), default="pilot")
    args = parser.parse_args()
    ensure_directories()
    plot(compose(args.mode))


if __name__ == "__main__":
    main()
