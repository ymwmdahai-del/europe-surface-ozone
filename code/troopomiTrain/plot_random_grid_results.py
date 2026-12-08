#!/usr/bin/env python3
"""Plot full random-record imputation results without rerunning inference."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from xgboost import XGBRegressor

from config import FEATURES, FIGURE_DIR, GRID_PREDICTION_DIR, IMPUTATION_SAMPLE_DIR, MODEL_DIR
from common import StreamingMetrics, write_json

SEASONS = {
    "DJF": (12, 1, 2),
    "MAM": (3, 4, 5),
    "JJA": (6, 7, 8),
    "SON": (9, 10, 11),
}


def save(fig: plt.Figure, stem: str) -> None:
    for suffix in ("png", "pdf"):
        fig.savefig(FIGURE_DIR / f"{stem}.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def yearly_means(mode: str) -> tuple[np.ndarray, np.ndarray, dict[int, np.ndarray], dict[int, int]]:
    daily_dir = GRID_PREDICTION_DIR / f"daily_{mode}"
    coordinate_path = GRID_PREDICTION_DIR / f"grid_coordinates_{mode}.npz"
    with np.load(coordinate_path) as data:
        lat, lon = np.asarray(data["lat"]), np.asarray(data["lon"])
    files = sorted(daily_dir.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No daily fields in {daily_dir}")
    sums: dict[int, np.ndarray] = {}
    counts: dict[int, np.ndarray] = {}
    dates: dict[int, int] = defaultdict(int)
    for path in files:
        year = datetime.strptime(path.stem, "%Y%m%d").year
        with np.load(path) as data:
            field = np.asarray(data["surface_o3_13utc"], np.float32)
        if year not in sums:
            sums[year] = np.zeros(field.shape, np.float64)
            counts[year] = np.zeros(field.shape, np.uint16)
        valid = np.isfinite(field)
        sums[year][valid] += field[valid]
        counts[year][valid] += 1
        dates[year] += 1
    means = {year: np.divide(sums[year], counts[year], out=np.full(sums[year].shape, np.nan), where=counts[year] > 0).astype(np.float32) for year in sums}
    return lat, lon, means, dict(dates)


def plot_maps(mode: str) -> dict:
    lat, lon, means, dates = yearly_means(mode)
    years = sorted(means)
    values = np.concatenate([means[year][np.isfinite(means[year])] for year in years])
    vmin, vmax = np.quantile(values, (0.02, 0.98))
    fig, axes = plt.subplots(1, len(years), figsize=(8 * len(years), 6.7), sharex=True, sharey=True, constrained_layout=True)
    axes = np.atleast_1d(axes)
    image = None
    for ax, year in zip(axes, years):
        image = ax.pcolormesh(lon, lat, means[year], shading="auto", cmap="turbo", vmin=vmin, vmax=vmax)
        ax.set(title=f"{year} mean imputed surface O₃ at 13 UTC\n({dates[year]} daily fields)", xlabel="Longitude (°E)", ylabel="Latitude (°N)")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.22, linewidth=0.5)
    colorbar = fig.colorbar(image, ax=axes, shrink=0.84, pad=0.02)
    colorbar.set_label("Surface O₃ (µg m⁻³)")
    save(fig, f"random_imputation_europe_annual_mean_{mode}")
    return {"years": years, "daily_fields": dates, "color_limits_ug_m3": [float(vmin), float(vmax)]}


def plot_seasonal_maps(mode: str) -> dict:
    daily_dir = GRID_PREDICTION_DIR / f"daily_{mode}"
    coordinate_path = GRID_PREDICTION_DIR / f"grid_coordinates_{mode}.npz"
    with np.load(coordinate_path) as data:
        lat, lon = np.asarray(data["lat"]), np.asarray(data["lon"])
    with np.load(sorted(daily_dir.glob("*.npz"))[0]) as data:
        shape = data["surface_o3_13utc"].shape
    sums = {season: np.zeros(shape, np.float64) for season in SEASONS}
    counts = {season: np.zeros(shape, np.uint16) for season in SEASONS}
    dates = {season: 0 for season in SEASONS}
    for path in sorted(daily_dir.glob("*.npz")):
        month = datetime.strptime(path.stem, "%Y%m%d").month
        season = next(name for name, months in SEASONS.items() if month in months)
        with np.load(path) as data:
            field = np.asarray(data["surface_o3_13utc"], np.float32)
        valid = np.isfinite(field)
        sums[season][valid] += field[valid]
        counts[season][valid] += 1
        dates[season] += 1
    means = {season: np.divide(sums[season], counts[season], out=np.full(shape, np.nan), where=counts[season] > 0).astype(np.float32) for season in SEASONS}
    values = np.concatenate([means[season][np.isfinite(means[season])] for season in SEASONS])
    vmin, vmax = np.quantile(values, (0.02, 0.98))
    cmap = plt.get_cmap("turbo").copy(); cmap.set_bad("white", alpha=0)
    fig, axes = plt.subplots(2, 2, figsize=(14, 11), sharex=True, sharey=True, constrained_layout=True)
    image = None
    for ax, season in zip(axes.ravel(), SEASONS):
        image = ax.pcolormesh(lon, lat, means[season], shading="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set(title=f"{season} mean imputed surface O₃ at 13 UTC\n({dates[season]} daily fields)", xlabel="Longitude (°E)", ylabel="Latitude (°N)")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.22, linewidth=0.5)
    colorbar = fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.87, pad=0.02)
    colorbar.set_label("Surface O₃ (µg m⁻³)")
    fig.suptitle("2023–2024 seasonal mean O₃ imputation (including ocean extrapolation)", fontsize=14)
    save(fig, f"random_imputation_europe_seasonal_mean_{mode}")
    return {"seasons": list(SEASONS), "daily_fields": dates, "mask": "all valid model predictions, including ocean extrapolation", "color_limits_ug_m3": [float(vmin), float(vmax)], "ocean_caveat": "Ocean values are extrapolations from a model trained on land monitoring stations and are not independently validated."}


def plot_scatter(mode: str) -> dict:
    root = IMPUTATION_SAMPLE_DIR / mode / "test"
    model = XGBRegressor()
    model.load_model(MODEL_DIR / f"tropomi_random_imputation_{mode}.json")
    model.set_params(device="cpu")
    X = np.load(root / "X.npy", mmap_mode="r")
    observed = np.load(root / "y.npy", mmap_mode="r")
    predicted = np.empty(observed.shape, np.float32)
    for indices in np.array_split(np.arange(len(observed)), max(1, int(np.ceil(len(observed) / 50_000)))):
        predicted[indices] = model.predict(X[indices]).astype(np.float32)
    metrics = StreamingMetrics(); metrics.update(observed, predicted); result = metrics.result()
    slope, intercept = np.polyfit(observed, predicted, 1)
    lo, hi = np.quantile(np.concatenate((observed, predicted)), (0.001, 0.999))
    fig, ax = plt.subplots(figsize=(7.6, 7.0))
    hexbin = ax.hexbin(observed, predicted, gridsize=140, bins="log", mincnt=1, cmap="viridis", extent=(lo, hi, lo, hi))
    ax.plot((lo, hi), (lo, hi), "k--", linewidth=1.2, label="1:1 line")
    ax.plot((lo, hi), (slope * lo + intercept, slope * hi + intercept), color="crimson", linewidth=1.8, label="Linear fit")
    ax.text(0.03, 0.97, "\n".join((f"y = {slope:.3f}x {intercept:+.3f}", f"R² = {result['R2']:.3f}", f"r = {result['Pearson_r']:.3f}", f"RMSE = {result['RMSE']:.2f} µg m⁻³", f"MAE = {result['MAE']:.2f} µg m⁻³", f"N = {result['N']:,}")), transform=ax.transAxes, va="top", bbox={"facecolor": "white", "alpha": 0.92, "edgecolor": "0.7"})
    ax.set(xlim=(lo, hi), ylim=(lo, hi), xlabel="Observed station O₃ at 13 UTC (µg m⁻³)", ylabel="Predicted station O₃ at 13 UTC (µg m⁻³)", title="Random station–date imputation test")
    ax.legend(loc="lower right")
    fig.colorbar(hexbin, ax=ax, label="log₁₀(sample count)")
    save(fig, f"random_imputation_fit_scatter_{mode}")
    return {**result, "linear_fit": {"slope": float(slope), "intercept": float(intercept)}}


def plot_importance(mode: str) -> list[dict]:
    model = XGBRegressor()
    model.load_model(MODEL_DIR / f"tropomi_random_imputation_final_{mode}.json")
    importance = model.feature_importances_
    order = np.argsort(importance)
    labels = np.asarray(FEATURES)[order]
    fig, ax = plt.subplots(figsize=(8.6, 10.0))
    ax.barh(labels, importance[order], color="#2878b5")
    ax.set(xlabel="XGBoost gain-based importance", title="Final random-record O₃ imputation model feature importance")
    ax.grid(axis="x", alpha=0.24)
    save(fig, f"random_imputation_feature_importance_{mode}")
    return [{"feature": str(name), "importance": float(value)} for name, value in zip(np.asarray(FEATURES)[order[::-1]], importance[order[::-1]])]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("pilot", "full"), default="full")
    args = parser.parse_args()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    summary = {"mode": args.mode, "map": plot_maps(args.mode), "seasonal_map": plot_seasonal_maps(args.mode), "random_test": plot_scatter(args.mode), "feature_importance": plot_importance(args.mode), "note": "The scatter metrics use a random station-date split and are not spatial extrapolation metrics."}
    path = GRID_PREDICTION_DIR / f"plot_summary_{args.mode}.json"
    write_json(path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
