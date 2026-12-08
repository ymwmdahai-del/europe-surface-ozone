#!/usr/bin/env python3
"""Plot the EDGAR v8.1 2022 NOx annual emissions grid over Europe."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import LogFormatterMathtext
import numpy as np
import xarray as xr
from rasterio.features import rasterize
from rasterio.transform import from_origin

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parents[1] / "data"
GRID_FILE = DATA_DIR / "edgar_v8.1_nox_2022/v8.1_FT2022_AP_NOx_2022_TOTALS_emi.nc"
BOUNDARIES = DATA_DIR / "ne_50m_admin_0_countries.geojson"
OUTPUT_PNG = HERE / "europe_2022_nox_grid_0p1deg.png"
OUTPUT_PDF = HERE / "europe_2022_nox_grid_0p1deg.pdf"
BOUNDS = (-25.0, 45.0, 30.0, 72.0)


def exterior_rings(geometry: dict):
    if geometry["type"] == "Polygon":
        yield geometry["coordinates"][0]
    elif geometry["type"] == "MultiPolygon":
        for polygon in geometry["coordinates"]:
            yield polygon[0]


def draw_boundary(axis, ring) -> None:
    coordinates = np.asarray(ring)
    west, east, south, north = BOUNDS
    inside = ((coordinates[:, 0] >= west - 0.2) & (coordinates[:, 0] <= east + 0.2)
              & (coordinates[:, 1] >= south - 0.2) & (coordinates[:, 1] <= north + 0.2))
    breaks = np.flatnonzero(~inside)
    segments = np.split(coordinates, breaks)
    for segment in segments:
        if len(segment) > 1:
            jumps = np.flatnonzero(np.abs(np.diff(segment[:, 0])) > 5.0) + 1
            for part in np.split(segment, jumps):
                if len(part) > 1:
                    axis.plot(part[:, 0], part[:, 1], color="white", linewidth=0.35,
                              alpha=0.9, zorder=3)


def land_mask(features: list[dict], lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    dx = float(np.diff(lon).mean())
    dy = float(np.diff(lat).mean())
    west, east, south, north = BOUNDS
    geometries = []
    for feature in features:
        geometry = feature["geometry"]
        coordinates = geometry["coordinates"]
        polygons = [coordinates] if geometry["type"] == "Polygon" else coordinates
        if any(
            np.asarray(polygon[0])[:, 0].max() >= west
            and np.asarray(polygon[0])[:, 0].min() <= east
            and np.asarray(polygon[0])[:, 1].max() >= south
            and np.asarray(polygon[0])[:, 1].min() <= north
            for polygon in polygons
        ):
            geometries.append((geometry, 1))

    north_up = rasterize(
        geometries,
        out_shape=(lat.size, lon.size),
        transform=from_origin(lon[0] - dx / 2, lat[-1] + dy / 2, dx, dy),
        fill=0,
        dtype="uint8",
    )
    return np.flipud(north_up).astype(bool)


def main() -> None:
    with xr.open_dataset(GRID_FILE) as dataset:
        emissions = dataset["emissions"].sel(
            lon=slice(BOUNDS[0], BOUNDS[1]), lat=slice(BOUNDS[2], BOUNDS[3])
        ).load()
        lon = np.asarray(emissions.lon.values)
        lat = np.asarray(emissions.lat.values)
        values = np.asarray(emissions.values, dtype=np.float64)
        attributes = dict(emissions.attrs)

    resolution = (float(np.diff(lon).mean()), float(np.diff(lat).mean()))
    if not (np.isclose(resolution[0], 0.1) and np.isclose(resolution[1], 0.1)):
        raise ValueError(f"Expected 0.1-degree grid, got {resolution}")
    if attributes.get("year") != "2022" or attributes.get("substance") != "NOx":
        raise ValueError(f"Unexpected inventory metadata: {attributes}")
    with BOUNDARIES.open(encoding="utf-8") as stream:
        features = [
            feature for feature in json.load(stream)["features"]
            if feature["properties"].get("CONTINENT") == "Europe"
        ]
    land = land_mask(features, lon, lat)
    positive = values[land & np.isfinite(values) & (values > 0)]
    if positive.size == 0:
        raise ValueError("No positive NOx emissions on land in the selected European extent")
    vmin, vmax = np.quantile(positive, [0.02, 0.995])
    display = np.ma.masked_where(~land | ~np.isfinite(values) | (values <= 0), values)

    figure, axis = plt.subplots(figsize=(11, 7.2), facecolor="white")
    axis.set_facecolor("white")
    image = axis.pcolormesh(lon, lat, display, shading="nearest", cmap="magma",
                            norm=LogNorm(vmin=float(vmin), vmax=float(vmax)), rasterized=True,
                            zorder=1)
    for feature in features:
        for ring in exterior_rings(feature["geometry"]):
            draw_boundary(axis, ring)

    west, east, south, north = BOUNDS
    axis.set_xlim(west, east)
    axis.set_ylim(south, north)
    axis.set_xticks(np.arange(-20, 46, 10))
    axis.set_yticks(np.arange(30, 73, 5))
    axis.set_xlabel("Longitude")
    axis.set_ylabel("Latitude")
    axis.tick_params(labelsize=9, colors="#35434a")
    axis.grid(color="white", linewidth=0.45, alpha=0.55, zorder=2)
    for spine in axis.spines.values():
        spine.set_color("#9aa9ad")

    figure.suptitle("European NOx emissions, 2022", x=0.08, y=0.96,
                    ha="left", fontsize=18, fontweight="semibold", color="#182b33")
    figure.text(0.08, 0.91, "EDGAR v8.1 | 0.1° annual grid | logarithmic colour scale",
                ha="left", fontsize=10, color="#53656b")
    color_axis = figure.add_axes([0.89, 0.24, 0.022, 0.55])
    colorbar = figure.colorbar(image, cax=color_axis, format=LogFormatterMathtext())
    colorbar.set_label("NOx emissions (tonnes cell⁻¹ year⁻¹)", fontsize=9)
    colorbar.ax.tick_params(labelsize=8)
    figure.text(0.08, 0.035,
                "Source: European Commission JRC, EDGAR v8.1. "
                "Colour limits: 2nd–99.5th percentiles of positive European cells. "
                "NOx is not speciated NO₂. Boundaries: Natural Earth 1:50m.",
                ha="left", fontsize=7.5, color="#53656b")
    figure.subplots_adjust(left=0.08, right=0.86, top=0.86, bottom=0.12)
    figure.savefig(OUTPUT_PNG, dpi=300, facecolor=figure.get_facecolor())
    figure.savefig(OUTPUT_PDF, facecolor=figure.get_facecolor())
    plt.close(figure)
    print(f"Wrote {OUTPUT_PNG}")
    print(f"Wrote {OUTPUT_PDF}")
    print(f"Grid: {resolution[0]:.1f}° × {resolution[1]:.1f}°, {values.shape[0]} × {values.shape[1]}")
    print(f"Land cells: {int(land.sum())}; positive NOx land cells: {positive.size}")
    print(f"European land total: {float(np.nansum(np.where(land, values, np.nan))) / 1e6:.3f} Mt")
    print(f"EDGAR global total: {attributes['global_total']}")


if __name__ == "__main__":
    main()