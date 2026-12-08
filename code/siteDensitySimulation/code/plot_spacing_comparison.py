#!/usr/bin/env python3
"""Create a five-level map and metric comparison for simulated station spacing."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT_DIR = HERE.parent
CODE_DIR = PROJECT_DIR.parent
XGB_PROJECT_DIR = CODE_DIR / "xgboostTrain"
METRIC_DIR = PROJECT_DIR / "outputs" / "metrics"
MODEL_DIR = PROJECT_DIR / "outputs" / "models"
DENSITY_TABLE = METRIC_DIR / "density_mae_summary_full.csv"
SPLITS_PATH = XGB_PROJECT_DIR / "outputs" / "splits" / "date_splits.csv"
GRID_MAE_PATH = CODE_DIR / "inflectionPoint" / "accuracyPoint" / "Europe" / "grid_mae_by_density.nc"
OUTPUT_DIR = CODE_DIR / "paper" / "真是站点对应密度cams均匀分布模拟实验"
MAPE_OUTPUT_DIR = CODE_DIR / "paper" / "模型训练"
MAPE_FIGURE_STEM = "spacing_reconstruction_5x4_mape_final"
MAPE_TABLE_STEM = "spacing_reconstruction_metrics_with_mape_final"
CACHE_DIR = OUTPUT_DIR / "spacing_comparison_cache"
SELECTED_DENSITY_INDICES = (1, 7, 12, 20, 44)

if str(XGB_PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(XGB_PROJECT_DIR))

from data_access import FeatureStore  # noqa: E402


def read_test_days(path: Path = SPLITS_PATH) -> list[date]:
    with path.open(encoding="utf-8", newline="") as stream:
        return sorted(date.fromisoformat(row["date"]) for row in csv.DictReader(stream)
                      if row["split"] == "test")


def scenario_name(density_index: int, repeat: int) -> str:
    return f"full_d{density_index:02d}_r{repeat + 1:02d}"


def read_density_rows(path: Path = DENSITY_TABLE) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    required = {"density_index", "site_count", "nn_mean_km"}
    if not rows or required - set(rows[0]):
        raise ValueError(f"Density table is missing columns: {sorted(required - set(rows[0] if rows else []))}")
    for expected, row in enumerate(rows, 1):
        if int(row["density_index"]) != expected:
            raise ValueError("Density levels must be continuous and start at 1")
        if float(row["nn_mean_km"]) <= 0:
            raise ValueError(f"Invalid station spacing at density level {expected}")
    return rows


def select_density_levels(rows: list[dict]) -> list[dict]:
    if any(index < 1 or index > len(rows) for index in SELECTED_DENSITY_INDICES):
        raise ValueError(f"Selected density indices must be within 1..{len(rows)}")
    selected = [rows[index - 1] for index in SELECTED_DENSITY_INDICES]
    spacing = [float(row["nn_mean_km"]) for row in selected]
    if any(left <= right for left, right in zip(spacing, spacing[1:])):
        raise ValueError("Selected station spacings must be in strictly descending order")
    return selected


def cache_metadata(row: dict, test_days: list, model_paths: list[Path]) -> dict:
    return {
        "density_index": int(row["density_index"]),
        "scenario_ids": [path.parent.name for path in model_paths],
        "model_files": [{"size": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
                        for path in model_paths],
        "test_dates": [day.isoformat() for day in test_days],
        "method": "mean of three repeat predictions per test date; per-cell sample MAPE excludes zero targets",
    }


def save_level_cache(path: Path, metadata: dict, fields: dict, metrics: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".npz.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, metadata=json.dumps(metadata), metrics=json.dumps(metrics), **fields)
    temporary.replace(path)


def load_level_cache(path: Path, metadata: dict) -> tuple[dict, dict] | None:
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as saved:
        if json.loads(str(saved["metadata"].item())) != metadata:
            return None
        fields = {name: saved[name].copy() for name in
              ("predicted_mean", "bias_mean", "mae_mean", "mape_mean")}
        metrics = json.loads(str(saved["metrics"].item()))
    return fields, metrics


def evaluate_level(row: dict, test_days: list, store, land: np.ndarray,
                   model_paths: list[Path], cache_path: Path, metadata: dict) -> tuple[dict, dict]:
    cached = load_level_cache(cache_path, metadata)
    if cached is not None:
        return cached

    from xgboost import XGBRegressor

    models = []
    for path in model_paths:
        model = XGBRegressor()
        model.load_model(path)
        models.append(model)

    shape = land.shape
    count = np.zeros(shape, dtype=np.int32)
    prediction_sum = np.zeros(shape, dtype=np.float64)
    truth_sum = np.zeros(shape, dtype=np.float64)
    bias_sum = np.zeros(shape, dtype=np.float64)
    absolute_error_sum = np.zeros(shape, dtype=np.float64)
    percentage_error_sum = np.zeros(shape, dtype=np.float64)
    percentage_error_count = np.zeros(shape, dtype=np.int32)
    n = 0
    sum_y = sum_p = sum_y2 = sum_p2 = sum_yp = 0.0
    absolute_error = squared_error = bias_total = 0.0

    for day_number, day in enumerate(test_days, 1):
        matrix, target, valid = store.matrix(day)
        keep = valid & land.ravel()
        if not keep.any():
            raise ValueError(f"No valid European land cells on {day.isoformat()}")
        observed = target[keep].astype(np.float64, copy=False)
        prediction = np.mean(np.stack([model.predict(matrix[keep]) for model in models]), axis=0)
        residual = prediction - observed
        indices = np.flatnonzero(keep)
        prediction_sum.ravel()[indices] += prediction
        truth_sum.ravel()[indices] += observed
        bias_sum.ravel()[indices] += residual
        absolute_error_sum.ravel()[indices] += np.abs(residual)
        count.ravel()[indices] += 1
        nonzero_targets = observed != 0
        percentage_indices = indices[nonzero_targets]
        percentage_error_sum.ravel()[percentage_indices] += (
            100.0 * np.abs(residual[nonzero_targets] / observed[nonzero_targets]))
        percentage_error_count.ravel()[percentage_indices] += 1

        n += observed.size
        sum_y += observed.sum()
        sum_p += prediction.sum()
        sum_y2 += np.dot(observed, observed)
        sum_p2 += np.dot(prediction, prediction)
        sum_yp += np.dot(observed, prediction)
        bias_total += residual.sum()
        absolute_error += np.abs(residual).sum()
        squared_error += np.dot(residual, residual)
        print(f"  density {int(row['density_index']):02d}: test day {day_number}/{len(test_days)}", flush=True)

    if not n:
        raise ValueError("No valid test samples were evaluated")
    sst = sum_y2 - sum_y * sum_y / n
    covariance = sum_yp - sum_y * sum_p / n
    variance_y = sst
    variance_p = sum_p2 - sum_p * sum_p / n
    metrics = {
        "N": n,
        "R2": 1.0 - squared_error / sst if sst > 0 else float("nan"),
        "r": covariance / np.sqrt(variance_y * variance_p) if variance_y > 0 and variance_p > 0 else float("nan"),
        "bias": bias_total / n,
        "MAE": absolute_error / n,
        "RMSE": float(np.sqrt(squared_error / n)),
    }
    fields = {
        "predicted_mean": np.divide(prediction_sum, count, out=np.full(shape, np.nan), where=count > 0).astype(np.float32),
        "bias_mean": np.divide(bias_sum, count, out=np.full(shape, np.nan), where=count > 0).astype(np.float32),
        "mae_mean": np.divide(absolute_error_sum, count, out=np.full(shape, np.nan), where=count > 0).astype(np.float32),
        "mape_mean": np.divide(percentage_error_sum, percentage_error_count,
                       out=np.full(shape, np.nan), where=percentage_error_count > 0).astype(np.float32),
    }
    save_level_cache(cache_path, metadata, fields, metrics)
    return fields, metrics


def shared_limits(records: list[dict], land: np.ndarray) -> dict[str, tuple[float, float]]:
    fields = {name: np.concatenate([record["fields"][name][land] for record in records])
              for name in ("predicted_mean", "bias_mean", "mae_mean", "mape_mean")}
    ozone = fields["predicted_mean"]
    bias_limit = float(np.quantile(np.abs(fields["bias_mean"]), 0.99))
    mae_limits = np.quantile(fields["mae_mean"], [0.01, 0.99])
    mape_values = fields["mape_mean"][np.isfinite(fields["mape_mean"])]
    if mape_values.size == 0:
        raise ValueError("No nonzero-target samples are available for MAPE")
    mape_limit = max(float(np.quantile(mape_values, 0.99)), np.finfo(float).eps)
    return {
        "predicted_mean": tuple(float(x) for x in np.quantile(ozone, [0.02, 0.98])),
        "bias_mean": (-bias_limit, bias_limit),
        "mae_mean": tuple(float(x) for x in mae_limits),
        "mape_mean": (0.0, mape_limit),
    }


def plot_comparison(records: list[dict], land: np.ndarray, lat: np.ndarray, lon: np.ndarray,
                    test_day_count: int, output_dir: Path = OUTPUT_DIR,
                    include_mape: bool = False,
                    filename_stem: str = "spacing_reconstruction_5x4") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter
    from matplotlib.colors import TwoSlopeNorm

    plt.rcParams["font.family"] = "DejaVu Sans"
    output_dir.mkdir(parents=True, exist_ok=True)
    limits = shared_limits(records, land)
    concentration_unit = r"$\mu\mathrm{g\,m^{-3}}$"
    plot_specs = [
        ("predicted_mean", "Ozone Reconstruction", "turbo", concentration_unit),
        ("mae_mean", "Spatial MAE", "RdYlGn_r", concentration_unit),
        ("bias_mean", "Spatial Bias", "RdBu_r", concentration_unit),
    ] if include_mape else [
        ("predicted_mean", "Ozone Reconstruction", "turbo", concentration_unit),
        ("bias_mean", "Spatial Bias", "RdBu_r", concentration_unit),
        ("mae_mean", "Spatial MAE", "RdYlGn_r", concentration_unit),
    ]
    if include_mape:
        plot_specs.insert(2, ("mape_mean", "Spatial MAPE", "magma", "%"))
    map_columns = len(plot_specs)
    has_row_labels = include_mape
    has_summary = not include_mape
    column_count = map_columns + int(has_row_labels) + int(has_summary)
    label_width = 0.85 if has_row_labels else 0.0
    width_ratios = (([label_width] if has_row_labels else []) + [1.0] * map_columns
                    + ([0.82] if has_summary else []))
    fig = plt.figure(figsize=(23, 19) if include_mape else (20, 22))
    grid = fig.add_gridspec(len(records), column_count,
                            width_ratios=width_ratios,
                            left=0.025 if include_mape else 0.035,
                            right=0.985, top=0.91, bottom=0.19 if include_mape else 0.18,
                            wspace=0.045 if include_mape else 0.06,
                            hspace=0.035 if include_mape else 0.12)
    axes = np.empty((len(records), map_columns), dtype=object)
    mappables = [None] * map_columns
    projection = ccrs.PlateCarree()
    lat_land, lon_land = np.where(land)
    extent = [float(lon[lon_land].min()) - 0.3, float(lon[lon_land].max()) + 0.3,
              float(lat[lat_land].min()) - 0.3, float(lat[lat_land].max()) + 0.3]
    longitude_ticks = np.arange(np.ceil(extent[0] / 10) * 10, extent[1] + 1, 10)
    latitude_ticks = np.arange(np.ceil(extent[2] / 5) * 5, extent[3] + 1, 5)

    for row_index, record in enumerate(records):
        row = record["row"]
        spacing = float(row["nn_mean_km"])
        for column, (name, title, cmap, unit) in enumerate(plot_specs):
            map_column = column + int(has_row_labels)
            ax = fig.add_subplot(grid[row_index, map_column], projection=projection)
            axes[row_index, column] = ax
            values = record["fields"][name]
            field = np.ma.masked_where(~land | ~np.isfinite(values), values)
            vmin, vmax = limits[name]
            norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax) if name == "bias_mean" else None
            mesh = ax.pcolormesh(lon, lat, field, cmap=cmap, vmin=None if norm else vmin,
                                 vmax=None if norm else vmax, norm=norm, shading="auto", transform=projection)
            ax.add_feature(cfeature.BORDERS.with_scale("110m"), linewidth=0.35, edgecolor="0.25")
            ax.coastlines(resolution="110m", linewidth=0.45, color="0.15")
            ax.set_extent(extent, crs=projection)
            if include_mape:
                ax.set_xticks(longitude_ticks, crs=projection)
                ax.set_yticks(latitude_ticks, crs=projection)
                ax.xaxis.set_major_formatter(LongitudeFormatter(number_format=".0f"))
                ax.yaxis.set_major_formatter(LatitudeFormatter(number_format=".0f"))
                ax.tick_params(axis="both", labelsize=11, pad=2)
                ax.tick_params(axis="x", labelbottom=row_index == len(records) - 1)
                ax.tick_params(axis="y", labelleft=column == 0)
            else:
                ax.set_xticks([])
                ax.set_yticks([])
            if row_index == 0:
                ax.set_title(f"{title}\n({unit})", fontsize=17 if include_mape else 15,
                             pad=9 if include_mape else 10)
            mappables[column] = mesh

        if has_row_labels:
            label_ax = fig.add_subplot(grid[row_index, 0])
            label_ax.axis("off")
            label_ax.text(0.03, 0.5, f"Level {int(row['density_index'])}\n{spacing:.2f} km",
                          va="center", ha="left", fontsize=13, linespacing=1.25,
                          transform=label_ax.transAxes)
        else:
            axes[row_index, 0].text(
                0.02, 0.97, f"Level {int(row['density_index'])} | {spacing:.2f} km",
                transform=axes[row_index, 0].transAxes, va="top", ha="left", fontsize=13,
                bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "none", "pad": 3})

        if has_summary:
            summary_ax = fig.add_subplot(grid[row_index, map_columns])
            summary_ax.axis("off")
            metrics = record["metrics"]
            summary = (
                f"Mean spacing\n{spacing:.2f} km\n"
                f"Level {int(row['density_index'])} / 44\n"
                f"Sites {int(row['site_count']):,}\n\n"
                f"R$^2$  {metrics['R2']:.4f}\n"
                f"r       {metrics['r']:.4f}\n"
                f"Bias  {metrics['bias']:+.3f}\n"
                f"MAE  {metrics['MAE']:.3f}\n"
                f"N      {int(metrics['N']):,}"
            )
            summary_ax.text(0.04, 0.96, summary, va="top", ha="left", fontsize=13,
                            linespacing=1.2, transform=summary_ax.transAxes)

    fig.canvas.draw()
    for column, (name, title, _, unit) in enumerate(plot_specs):
        column_positions = [ax.get_position() for ax in axes[:, column]]
        left = min(position.x0 for position in column_positions)
        right = max(position.x1 for position in column_positions)
        colorbar_ax = fig.add_axes([left, 0.12 if include_mape else 0.112,
                                    right - left, 0.02 if include_mape else 0.018])
        colorbar = fig.colorbar(mappables[column], cax=colorbar_ax, orientation="horizontal", extend="both")
        colorbar.set_label(f"{title} ({unit})", fontsize=14 if include_mape else 12, labelpad=4)
        colorbar.ax.tick_params(labelsize=12 if include_mape else 11, pad=2)
    fig.suptitle("European Ozone Reconstruction Across Station Spacing",
                 fontsize=22 if include_mape else 20, y=0.975)
    fig.text(0.5, 0.025 if include_mape else 0.025,
             f"Note: Three-repeat ensemble averaged over {test_day_count} independent test days; "
             "statistics use valid European land cells. Shared color limits are used across all rows.",
             ha="center", va="bottom", fontsize=12 if include_mape else 11)
    for extension in ("png", "pdf"):
        fig.savefig(output_dir / f"{filename_stem}.{extension}", dpi=300 if extension == "png" else None)
    plt.close(fig)


def plot_metric_table(records: list[dict], output_dir: Path = MAPE_OUTPUT_DIR,
                      filename_stem: str = MAPE_TABLE_STEM) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    concentration_unit = r"$\mu\mathrm{g\,m^{-3}}$"
    headers = ["Level", "Mean spacing (km)", "Sites", "R$^2$", "r",
               f"Bias ({concentration_unit})", f"MAE ({concentration_unit})", "MAPE (%)", "N"]
    rows = []
    for record in records:
        row = record["row"]
        metrics = record["metrics"]
        rows.append([
            str(int(row["density_index"])),
            f"{float(row['nn_mean_km']):.2f}",
            f"{int(row['site_count']):,}",
            f"{metrics['R2']:.4f}",
            f"{metrics['r']:.4f}",
            f"{metrics['bias']:+.3f}",
            f"{metrics['MAE']:.3f}",
            f"{metrics['MAPE']:.2f}",
            f"{int(metrics['N']):,}",
        ])

    fig, ax = plt.subplots(figsize=(17, 3.8))
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=headers, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(13)
    table.scale(1.0, 1.8)
    for (row_index, _), cell in table.get_celld().items():
        cell.set_linewidth(0.6)
        if row_index == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#e8edf2")
    ax.set_title("Station Spacing Performance Summary", fontsize=19, pad=16)
    fig.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(output_dir / f"{filename_stem}.{extension}", dpi=300 if extension == "png" else None,
                    bbox_inches="tight")
    plt.close(fig)


def add_sample_weighted_mape(records: list[dict], test_days: list[date], store,
                             land: np.ndarray) -> None:
    sample_counts = np.zeros(land.size, dtype=np.int32)
    land_flat = land.ravel()
    for day in test_days:
        _, target, valid = store.matrix(day)
        keep = valid & land_flat & (target != 0)
        sample_counts[np.flatnonzero(keep)] += 1

    included = sample_counts > 0
    if not included.any():
        raise ValueError("No nonzero-target samples are available for MAPE")
    weights = sample_counts[included].astype(np.float64)
    for record in records:
        values = record["fields"]["mape_mean"].ravel()[included]
        if not np.isfinite(values).all():
            raise ValueError("MAPE field is missing values for valid nonzero-target samples")
        record["metrics"]["MAPE"] = float(np.average(values, weights=weights))


def plot_cams_truth_map(test_days: list[date], land: np.ndarray, lat: np.ndarray,
                       lon: np.ndarray, output_dir: Path = OUTPUT_DIR) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    if land.shape != (len(lat), len(lon)):
        raise ValueError("European land mask and CAMS coordinates have different shapes")
    land_flat = land.ravel()
    truth_sum = np.zeros(land.shape, dtype=np.float64)
    valid_days = np.zeros(land.shape, dtype=np.int16)
    with FeatureStore() as store:
        for day_number, day in enumerate(test_days, 1):
            _, target, valid = store.matrix(day)
            keep = valid & land_flat
            values = target[keep].astype(np.float64, copy=False)
            cells = np.flatnonzero(keep)
            truth_sum.ravel()[cells] += values
            valid_days.ravel()[cells] += 1
            print(f"  CAMS truth: test day {day_number}/{len(test_days)}", flush=True)

    truth = np.divide(truth_sum, valid_days, out=np.full(land.shape, np.nan),
                      where=valid_days > 0).astype(np.float32)
    valid_values = truth[land & np.isfinite(truth)]
    if valid_values.size == 0:
        raise ValueError("No valid land-only CAMS truth values are available")
    vmin, vmax = (float(value) for value in np.quantile(valid_values, [0.02, 0.98]))

    plt.rcParams["font.family"] = "DejaVu Sans"
    projection = ccrs.PlateCarree()
    fig = plt.figure(figsize=(13, 9))
    ax = fig.add_axes([0.07, 0.19, 0.84, 0.70], projection=projection)
    land_truth = np.ma.masked_where(~land | ~np.isfinite(truth), truth)
    mesh = ax.pcolormesh(lon, lat, land_truth, cmap="turbo", vmin=vmin, vmax=vmax,
                         shading="auto", transform=projection)
    ax.add_feature(cfeature.BORDERS.with_scale("110m"), linewidth=0.5, edgecolor="0.25")
    ax.coastlines(resolution="110m", linewidth=0.65, color="0.15")
    land_rows, land_columns = np.where(land)
    ax.set_extent([float(lon[land_columns].min()), float(lon[land_columns].max()),
                   float(lat[land_rows].min()), float(lat[land_rows].max())], crs=projection)
    gridlines = ax.gridlines(draw_labels=True, linewidth=0.3, color="0.4", alpha=0.45, linestyle=":")
    gridlines.top_labels = False
    gridlines.right_labels = False
    gridlines.xlabel_style = {"size": 11}
    gridlines.ylabel_style = {"size": 11}
    ax.set_title("CAMS Surface Ozone: Test-Period Mean", fontsize=19, pad=14)

    colorbar_ax = fig.add_axes([0.19, 0.105, 0.62, 0.02])
    colorbar = fig.colorbar(mesh, cax=colorbar_ax, orientation="horizontal", extend="both")
    colorbar.ax.set_title("CAMS 0 m ozone (µg m$^{-3}$)", fontsize=12, pad=6)
    colorbar.ax.tick_params(labelsize=11, pad=2)
    fig.text(0.5, 0.025,
             f"European land only; mean of the same {len(test_days)} independent test days used in the spacing comparison.",
             ha="center", va="bottom", fontsize=9)

    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [output_dir / "cams_0m_o3_truth_test_period.png",
               output_dir / "cams_0m_o3_truth_test_period.pdf"]
    for path in outputs:
        fig.savefig(path, dpi=300 if path.suffix == ".png" else None)
    plt.close(fig)
    return {"test_dates": [day.isoformat() for day in test_days],
            "aggregation_days": len(test_days),
            "valid_land_cells": int(np.isfinite(truth[land]).sum()), "ocean_masked": True,
            "color_limits": [vmin, vmax],
            "outputs": [str(path) for path in outputs]}


def run(plan_only: bool = False, output_dir: Path = OUTPUT_DIR,
    mape_only: bool = False, table_only: bool = False) -> dict:
    rows = read_density_rows()
    selected = select_density_levels(rows)
    test_days = read_test_days()
    if len(test_days) != 146:
        raise ValueError(f"Expected 146 independent test days; found {len(test_days)}")
    plans = []
    for row in selected:
        model_paths = [MODEL_DIR / scenario_name(int(row["density_index"]), repeat) / "model.json"
                       for repeat in range(3)]
        missing = [str(path) for path in model_paths if not path.is_file()]
        if missing:
            raise FileNotFoundError("Missing model files: " + ", ".join(missing))
        plans.append({"row": row, "model_paths": model_paths})

    print("Selected station-spacing levels (largest to smallest):")
    for plan in plans:
        row = plan["row"]
        print(f"  level {int(row['density_index']):02d}: "
              f"{float(row['nn_mean_km']):.2f} km, {int(row['site_count']):,} sites")
    print(f"Preflight passed: {len(test_days)} test days, {sum(len(p['model_paths']) for p in plans)} models.")
    if plan_only:
        return {"selected_levels": [int(plan["row"]["density_index"]) for plan in plans],
                "test_days": len(test_days), "models": sum(len(plan["model_paths"]) for plan in plans)}

    import xarray as xr

    with xr.open_dataset(GRID_MAE_PATH) as source:
        land = np.asarray(source.europe_land.values, dtype=bool)
        lat = np.asarray(source.lat.values)
        lon = np.asarray(source.lon.values)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = output_dir / "spacing_comparison_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    records = []
    with FeatureStore() as store:
        for plan in plans:
            row = plan["row"]
            metadata = cache_metadata(row, test_days, plan["model_paths"])
            fields, metrics = evaluate_level(row, test_days, store, land, plan["model_paths"],
                                             cache_dir / f"density_{int(row['density_index']):02d}.npz", metadata)
            records.append({"row": row, "fields": fields, "metrics": metrics})
        if mape_only or table_only:
            add_sample_weighted_mape(records, test_days, store, land)

    if table_only:
        plot_metric_table(records)
        return {"outputs": [str(MAPE_OUTPUT_DIR / f"{MAPE_TABLE_STEM}.{ext}")
                             for ext in ("png", "pdf")]}

    plot_comparison(records, land, lat, lon, len(test_days), MAPE_OUTPUT_DIR,
                    include_mape=True, filename_stem=MAPE_FIGURE_STEM)
    if mape_only:
        plot_metric_table(records)
        return {"outputs": [str(MAPE_OUTPUT_DIR / f"{stem}.{ext}")
                             for stem in (MAPE_FIGURE_STEM, MAPE_TABLE_STEM)
                             for ext in ("png", "pdf")]}

    plot_comparison(records, land, lat, lon, len(test_days), output_dir)
    summary = {
        "map_method": "Ensemble mean of three repeat predictions, averaged over 146 independent test days",
        "evaluation_domain": "Valid CAMS target and core predictors on Natural Earth geographic-Europe land",
        "shared_map_scales": {name: list(values) for name, values in shared_limits(records, land).items()},
        "levels": [{"density_index": int(record["row"]["density_index"]),
                    "site_count": int(record["row"]["site_count"]),
                    "mean_nearest_neighbor_spacing_km": float(record["row"]["nn_mean_km"]),
                    **record["metrics"]} for record in records],
        "outputs": [str(output_dir / f"spacing_reconstruction_5x4.{ext}") for ext in ("png", "pdf")]
               + [str(MAPE_OUTPUT_DIR / f"spacing_reconstruction_5x5_mape.{ext}")
                  for ext in ("png", "pdf")],
    }
    summary["cams_0m_truth_map"] = plot_cams_truth_map(test_days, land, lat, lon, output_dir)
    (output_dir / "spacing_reconstruction_5x4_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-only", action="store_true", help="validate selected levels and model availability without inference")
    parser.add_argument("--mape-only", action="store_true", help="generate only the new MAPE figure")
    parser.add_argument("--table-only", action="store_true", help="generate only the separate metrics table")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    run(args.plan_only, args.output_dir, args.mape_only, args.table_only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())