#!/usr/bin/env python3
"""Plot European grid-cell MAE maps at ten selected station-spacing levels."""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import xarray as xr

HERE = Path(__file__).resolve().parent
CODE_DIR = HERE.parents[2]
DENSITY_TABLE = CODE_DIR / "siteDensitySimulation/outputs/metrics/density_mae_summary_full.csv"
GRID_MAE_PATH = HERE / "grid_mae_by_density.nc"
DEFAULT_OUTPUT = HERE / "figures/mae_by_station_spacing"
SELECTED_DENSITY_INDICES = (1, 6, 11, 15, 20, 25, 30, 34, 39, 44)
COLOR_SCALE_QUANTILES = (0.01, 0.99)


def read_density_table(path: Path = DENSITY_TABLE) -> dict[int, dict[str, float | int]]:
    required = {
        "density_index", "site_count", "sites_per_10000_km2", "nn_mean_km", "MAE_mean",
    }
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or required - set(rows[0]):
        raise ValueError(f"Density table is missing columns: {sorted(required - set(rows[0] if rows else []))}")

    result: dict[int, dict[str, float | int]] = {}
    for expected_index, row in enumerate(rows, 1):
        index = int(row["density_index"])
        if index != expected_index:
            raise ValueError(f"Density indices must be continuous from 1; found {index} at row {expected_index}")
        result[index] = {
            "density_index": index,
            "site_count": int(row["site_count"]),
            "sites_per_10000_km2": float(row["sites_per_10000_km2"]),
            "nn_mean_km": float(row["nn_mean_km"]),
            "MAE_mean": float(row["MAE_mean"]),
        }
    if any(not np.isfinite(float(value)) for row in result.values() for value in row.values()):
        raise ValueError("Density table contains non-finite values")
    if any(row["nn_mean_km"] <= 0 for row in result.values()):
        raise ValueError("Average nearest-neighbor station spacing must be positive")
    return result


def validate_selected_indices(indices: tuple[int, ...], available: int) -> None:
    if len(indices) != 10 or len(set(indices)) != len(indices):
        raise ValueError("Exactly ten unique density indices are required")
    if tuple(sorted(indices)) != indices:
        raise ValueError("Selected density indices must be in ascending order")
    if indices[0] != 1 or indices[-1] != available:
        raise ValueError("Selected levels must include the lowest and highest density indices")
    if any(index < 1 or index > available for index in indices):
        raise ValueError(f"Density indices must be between 1 and {available}")


def common_color_limits(grid_mae_mean: np.ndarray, land: np.ndarray, indices: tuple[int, ...]) -> tuple[float, float]:
    selected = np.asarray(grid_mae_mean)[np.asarray(indices) - 1]
    mask = np.broadcast_to(~np.asarray(land, dtype=bool), selected.shape)
    values = np.ma.masked_where(mask, selected).compressed()
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError("No finite European-land MAE values are available")
    vmin, vmax = (float(value) for value in np.quantile(values, COLOR_SCALE_QUANTILES))
    if not vmin < vmax:
        raise ValueError("The shared MAE color scale has zero range")
    return vmin, vmax


def plot_map(field: np.ndarray, lat: np.ndarray, lon: np.ndarray, land: np.ndarray,
             metadata: dict[str, float | int], vmin: float, vmax: float,
             test_days: int, output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    projection = ccrs.PlateCarree()
    fig, ax = plt.subplots(figsize=(12.5, 8.2), subplot_kw={"projection": projection})
    masked = np.ma.masked_where(~land | ~np.isfinite(field), field)
    mesh = ax.pcolormesh(lon, lat, masked, cmap="RdYlGn_r", vmin=vmin, vmax=vmax,
                         shading="auto", transform=projection)
    ax.add_feature(cfeature.BORDERS.with_scale("110m"), linewidth=0.45, edgecolor="0.25")
    ax.coastlines(resolution="110m", linewidth=0.65)
    ax.set_extent([float(lon.min()) - 0.05, float(lon.max()) + 0.05,
                   float(lat.min()) - 0.05, float(lat.max()) + 0.05], crs=projection)
    lines = ax.gridlines(draw_labels=True, linewidth=0.25, color="0.5", alpha=0.5, linestyle=":")
    lines.top_labels = False
    lines.right_labels = False
    ax.set_title(
        "European grid-cell MAE at mean station spacing "
        f"{float(metadata['nn_mean_km']):.2f} km",
        fontsize=14, pad=12,
    )
    colorbar = fig.colorbar(mesh, ax=ax, pad=0.025, shrink=0.88, extend="both")
    colorbar.set_label(
        "Mean MAE across three repeats (µg m⁻³)\n"
        "shared 1%–99% scale across all ten maps; values outside are clipped"
    )
    fig.text(
        0.5, 0.032,
        f"Density level {int(metadata['density_index'])}: {int(metadata['site_count']):,} sites; "
        f"{float(metadata['sites_per_10000_km2']):.4g} sites per 10,000 km²; "
        f"all-European-land MAE = {float(metadata['MAE_mean']):.3f} µg m⁻³.\n"
        f"{test_days} independent test days; grid values are arithmetic means of three simulated-network repeats.",
        ha="center", va="bottom", fontsize=9,
    )
    fig.subplots_adjust(left=0.06, right=0.91, top=0.91, bottom=0.12)
    fig.savefig(output.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def run(grid_mae_path: Path = GRID_MAE_PATH, density_table_path: Path = DENSITY_TABLE,
        output: Path = DEFAULT_OUTPUT) -> dict:
    table = read_density_table(density_table_path)
    with xr.open_dataset(grid_mae_path) as source:
        required = {"grid_mae_mean", "europe_land", "lat", "lon", "density", "site_count", "sites_per_10000_km2"}
        missing = required - set(source.variables) - set(source.coords)
        if missing:
            raise ValueError(f"Grid-MAE dataset is missing variables: {sorted(missing)}")
        dataset = source.load()

    available = int(dataset.sizes["density"])
    validate_selected_indices(SELECTED_DENSITY_INDICES, available)
    if len(table) != available:
        raise ValueError(f"Density table has {len(table)} levels but grid-MAE data has {available}")
    if not np.array_equal(np.asarray(dataset.density.values), np.arange(1, available + 1)):
        raise ValueError("Grid-MAE density coordinate must be continuous from 1")

    lat = np.asarray(dataset.lat.values, dtype=np.float64)
    lon = np.asarray(dataset.lon.values, dtype=np.float64)
    land = np.asarray(dataset.europe_land.values, dtype=bool)
    grid_mae_mean = np.asarray(dataset.grid_mae_mean.values, dtype=np.float64)
    if grid_mae_mean.shape != (available, lat.size, lon.size) or land.shape != (lat.size, lon.size):
        raise ValueError("Grid-MAE dimensions do not match the spatial coordinates")
    vmin, vmax = common_color_limits(grid_mae_mean, land, SELECTED_DENSITY_INDICES)

    output.mkdir(parents=True, exist_ok=True)
    for pattern in ("mae_d*_spacing_*.png", "mae_d*_spacing_*.pdf"):
        for path in output.glob(pattern):
            path.unlink()
    entries = []
    for density_index in SELECTED_DENSITY_INDICES:
        metadata = table[density_index]
        netcdf_count = int(dataset.site_count.sel(density=density_index).item())
        netcdf_density = float(dataset.sites_per_10000_km2.sel(density=density_index).item())
        if metadata["site_count"] != netcdf_count or not np.isclose(metadata["sites_per_10000_km2"], netcdf_density, rtol=0, atol=0):
            raise ValueError(f"Density metadata mismatch at level {density_index}")
        spacing_label = f"{float(metadata['nn_mean_km']):07.2f}".replace(".", "p")
        stem = output / f"mae_d{density_index:02d}_spacing_{spacing_label}km"
        plot_map(grid_mae_mean[density_index - 1], lat, lon, land, metadata, vmin, vmax,
                 int(dataset.attrs["test_days"]), stem)
        entries.append({**metadata, "png": str(stem.with_suffix(".png")), "pdf": str(stem.with_suffix(".pdf"))})

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input": {"grid_mae": str(grid_mae_path.resolve()), "density_table": str(density_table_path.resolve()),
                  "grid_mae_contract_sha256": dataset.attrs.get("contract_sha256", "")},
        "method": "per-cell arithmetic mean of three repeats over independent test dates",
        "selected_density_indices": list(SELECTED_DENSITY_INDICES),
        "shared_color_scale": {
            "units": "µg m-3", "lower_quantile": COLOR_SCALE_QUANTILES[0],
            "upper_quantile": COLOR_SCALE_QUANTILES[1], "vmin": vmin, "vmax": vmax,
            "outside_range": "clipped to the endpoint color",
        },
        "maps": entries,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (output / "selected_station_spacing_levels.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["density_index", "site_count", "sites_per_10000_km2", "nn_mean_km", "MAE_mean", "png", "pdf"])
        writer.writeheader()
        writer.writerows(entries)
    return manifest


def run_one(density_index: int, grid_mae_path: Path = GRID_MAE_PATH,
            density_table_path: Path = DENSITY_TABLE, output: Path = DEFAULT_OUTPUT) -> dict:
    """Write one additional map on the same scale as the confirmed ten-map set."""
    table = read_density_table(density_table_path)
    with xr.open_dataset(grid_mae_path) as source:
        dataset = source.load()
    available = int(dataset.sizes["density"])
    validate_selected_indices(SELECTED_DENSITY_INDICES, available)
    if density_index not in table or not 1 <= density_index <= available:
        raise ValueError(f"density_index must be between 1 and {available}")
    lat = np.asarray(dataset.lat.values, dtype=np.float64)
    lon = np.asarray(dataset.lon.values, dtype=np.float64)
    land = np.asarray(dataset.europe_land.values, dtype=bool)
    grid_mae_mean = np.asarray(dataset.grid_mae_mean.values, dtype=np.float64)
    vmin, vmax = common_color_limits(grid_mae_mean, land, SELECTED_DENSITY_INDICES)
    metadata = table[density_index]
    spacing_label = f"{float(metadata['nn_mean_km']):07.2f}".replace(".", "p")
    output.mkdir(parents=True, exist_ok=True)
    stem = output / f"mae_d{density_index:02d}_spacing_{spacing_label}km"
    plot_map(grid_mae_mean[density_index - 1], lat, lon, land, metadata, vmin, vmax,
             int(dataset.attrs["test_days"]), stem)
    return {**metadata, "png": str(stem.with_suffix(".png")), "pdf": str(stem.with_suffix(".pdf")),
            "shared_color_scale": {"vmin": vmin, "vmax": vmax,
                                   "quantiles": list(COLOR_SCALE_QUANTILES)}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid-mae", type=Path, default=GRID_MAE_PATH)
    parser.add_argument("--density-table", type=Path, default=DENSITY_TABLE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--density-index", type=int,
                        help="write only one additional density level using the existing ten-map shared scale")
    args = parser.parse_args()
    if args.density_index is not None:
        result = run_one(args.density_index, args.grid_mae, args.density_table, args.output)
        print(f"Wrote density {args.density_index}, mean spacing {result['nn_mean_km']:.2f} km, to {args.output.resolve()}")
        return 0
    result = run(args.grid_mae, args.density_table, args.output)
    print(f"Wrote {len(result['maps'])} MAE maps to {args.output.resolve()}")
    print(f"Shared color scale: {result['shared_color_scale']['vmin']:.6f}–{result['shared_color_scale']['vmax']:.6f} µg m⁻³")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
