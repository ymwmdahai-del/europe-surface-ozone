#!/usr/bin/env python3
"""Plot real European monitoring sites beside a density-matched CAMS network."""
from __future__ import annotations

import csv
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1]
REAL_SITES = CODE / "inflectionPoint/accuracyPoint/Europe/actual_monitor_sites_2023_2024.csv"
SIMULATED_SITES = CODE / "siteDensitySimulation/cache/networks/repeat_01_sites.csv"
OUTPUT_DIR = HERE / "outputs/figures"
SIMULATED_SITE_COUNT = 2129
EXTENT = (-25, 35, 30, 72)


def read_coordinates(path: Path, longitude_key: str, latitude_key: str,
                     limit: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.DictReader(stream)
        coordinates = []
        for row in rows:
            if limit is not None and len(coordinates) >= limit:
                break
            coordinates.append((float(row[longitude_key]), float(row[latitude_key])))
    values = np.asarray(coordinates, dtype=float)
    if values.ndim != 2 or values.shape[1] != 2 or not np.isfinite(values).all():
        raise ValueError(f"Invalid station coordinates in {path}")
    return values[:, 0], values[:, 1]


def plot_sites(longitude: np.ndarray, latitude: np.ndarray, title: str, output: Path) -> None:
    projection = ccrs.PlateCarree()
    fig, ax = plt.subplots(figsize=(5.2, 4.5), subplot_kw={"projection": projection})
    ax.set_extent(EXTENT, crs=projection)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#fbfcfa", zorder=0)
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="white", zorder=0)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), edgecolor="#9bb3bd", linewidth=0.55, zorder=1)
    ax.coastlines(resolution="50m", color="#9bb3bd", linewidth=0.65, zorder=1)
    ax.scatter(longitude, latitude, s=8, color="#167d8d", alpha=0.86,
               edgecolors="white", linewidths=0.22, transform=projection, zorder=2)
    ax.set_title(title, fontsize=10.5, pad=7)
    ax.set_axis_off()
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.92)
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    real_lon, real_lat = read_coordinates(REAL_SITES, "longitude", "latitude")
    simulated_lon, simulated_lat = read_coordinates(
        SIMULATED_SITES, "lon", "lat", limit=SIMULATED_SITE_COUNT
    )
    if len(simulated_lon) != SIMULATED_SITE_COUNT:
        raise ValueError(f"Expected {SIMULATED_SITE_COUNT} simulated sites, found {len(simulated_lon)}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_sites(
        real_lon, real_lat,
        f"European real monitoring sites (n={len(real_lon):,})",
        OUTPUT_DIR / "09a_europe_real_station_distribution.png",
    )
    plot_sites(
        simulated_lon, simulated_lat,
        f"CAMS uniform network, level 27 (n={len(simulated_lon):,}; repeat 1)",
        OUTPUT_DIR / "09b_europe_cams_uniform_station_distribution.png",
    )
    print(f"Real monitoring stations: {len(real_lon)}")
    print(f"Density-matched CAMS sites: {len(simulated_lon)} (level 27, repeat 1)")
    print(f"PNG files saved under: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
