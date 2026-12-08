#!/usr/bin/env python3
"""Redraw the three Europe maps with country boundaries."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from scipy.ndimage import uniform_filter

HERE = Path(__file__).resolve().parent
PROJECT = HERE / "解释平均站点间距下的MAE差异来源"
TAIL = PROJECT / "tail10pct"
CODE = HERE.parent
STATIC_PATH = CODE / "xgboostTrain/cache/static_features.nc"
GRID_PATH = CODE / "inflectionPoint/accuracyPoint/Europe/grid_mae_by_density.nc"
FREQUENCY_PATH = PROJECT / "persistent_high_error_frequency_top10.nc"
BOUNDARY_PATH = CODE.parent / "data/ne_50m_admin_0_countries.geojson"


def exterior_rings(geometry: dict):
    if geometry["type"] == "Polygon":
        yield geometry["coordinates"][0]
    elif geometry["type"] == "MultiPolygon":
        for polygon in geometry["coordinates"]:
            yield polygon[0]


def add_country_boundaries(axis, features) -> None:
    for feature in features:
        for ring in exterior_rings(feature["geometry"]):
            coordinates = np.asarray(ring)
            breaks = np.flatnonzero(np.abs(np.diff(coordinates[:, 0])) > 5.0) + 1
            for segment in np.split(coordinates, breaks):
                if len(segment) > 1:
                    axis.plot(segment[:, 0], segment[:, 1], color="white", linewidth=0.45,
                              alpha=0.95, zorder=3, clip_on=True)


def terrain_relief(elevation: np.ndarray) -> np.ndarray:
    valid = np.isfinite(elevation).astype(float)
    values = np.where(np.isfinite(elevation), elevation, 0.0)
    count = uniform_filter(valid, size=3, mode="nearest") * 9.0
    mean = uniform_filter(values, size=3, mode="nearest") * 9.0 / np.maximum(count, 1.0)
    mean_sq = uniform_filter(values**2, size=3, mode="nearest") * 9.0 / np.maximum(count, 1.0)
    return np.sqrt(np.maximum(mean_sq - mean**2, 0.0))


def save_map(lat, lon, mask, field, title, colorbar_label, cmap, output_stem,
             quantiles=(0.02, 0.98), limits=None) -> None:
    values = np.where(mask, field, np.nan)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError(f"No finite values for {title}")
    if limits is None:
        vmin, vmax = np.quantile(finite, quantiles)
    else:
        vmin, vmax = limits

    figure, axis = plt.subplots(figsize=(8, 5.4))
    image = axis.pcolormesh(lon, lat, values, shading="auto", cmap=cmap,
                            vmin=float(vmin), vmax=float(vmax), zorder=1)
    add_country_boundaries(axis, BOUNDARIES)
    axis.set_xlim(lon[0] - np.diff(lon).mean() / 2,
                  lon[-1] + np.diff(lon).mean() / 2)
    axis.set_ylim(lat[0] - np.diff(lat).mean() / 2,
                  lat[-1] + np.diff(lat).mean() / 2)
    axis.set_title(title)
    axis.set_xlabel("Longitude (°)")
    axis.set_ylabel("Latitude (°)")
    axis.set_aspect("equal", adjustable="box")
    axis.grid(alpha=0.22, linewidth=0.45, zorder=2)
    figure.colorbar(image, ax=axis, shrink=0.86, pad=0.02, label=colorbar_label)
    figure.tight_layout()
    for suffix in ("png", "pdf"):
        figure.savefig(output_stem.with_suffix(f".{suffix}"), dpi=300 if suffix == "png" else None)
    plt.close(figure)


def main() -> None:
    with BOUNDARY_PATH.open(encoding="utf-8") as stream:
        global BOUNDARIES
        BOUNDARIES = json.load(stream)["features"]

    with xr.open_dataset(GRID_PATH) as source:
        lat = np.asarray(source.lat.values)
        lon = np.asarray(source.lon.values)
        land = np.asarray(source.europe_land.values, dtype=bool)
    with xr.open_dataset(STATIC_PATH) as source:
        if not (np.allclose(source.lat.values, lat) and np.allclose(source.lon.values, lon)):
            raise ValueError("Static-feature and Europe-grid coordinates differ")
        population = np.asarray(source["Population_2023"].values, dtype=float)
        elevation = np.asarray(source["elevation"].values, dtype=float)

    save_map(lat, lon, land, np.log10(np.maximum(population, 0.0) + 1.0),
             "(b) Population density", "log₁₀(population + 1)", "viridis",
             TAIL / "persistent_high_error_population_density")
    save_map(lat, lon, land, terrain_relief(elevation),
             "(d) Terrain relief (3×3-cell SD)", "Elevation SD (m)", "terrain",
             TAIL / "persistent_high_error_terrain_relief")

    with xr.open_dataset(FREQUENCY_PATH) as source:
        frequency_land = np.asarray(source.europe_land.values, dtype=bool)
        frequency = np.asarray(source["persistent_high_error_frequency_top10"].values,
                               dtype=float) * 100.0
        frequency_lat = np.asarray(source.lat.values)
        frequency_lon = np.asarray(source.lon.values)
    if not (np.allclose(frequency_lat, lat) and np.allclose(frequency_lon, lon)):
        raise ValueError("Frequency and Europe-grid coordinates differ")
    save_map(frequency_lat, frequency_lon, frequency_land, frequency,
             "Persistent high-MAE frequency (top 10% within each distance group)",
             "High-MAE frequency (%)", "magma_r",
             PROJECT / "persistent_high_error_frequency_top10", limits=(0.0, 100.0))
    print("Redrew population, terrain-relief, and persistent-high-MAE maps with country boundaries.")


if __name__ == "__main__":
    main()