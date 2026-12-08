#!/usr/bin/env python3
"""Map persistent high-MAE frequency when high MAE means top 10% per distance stratum."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1]
GRID_MAE_PATH = CODE / "inflectionPoint/accuracyPoint/Europe/grid_mae_by_density.nc"
NETWORK_DIR = CODE / "siteDensitySimulation/cache/networks"
EARTH_RADIUS_KM = 6371.0088
N_REPEATS = 3
N_DISTANCE_GROUPS = 20
HIGH_ERROR_FRACTION = 0.10


def xyz(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    lat_r, lon_r = np.deg2rad(lat), np.deg2rad(lon)
    return np.column_stack((np.cos(lat_r) * np.cos(lon_r), np.cos(lat_r) * np.sin(lon_r), np.sin(lat_r)))


def quantile_groups(values: np.ndarray, bins: int) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    groups = np.empty(values.size, dtype=int)
    groups[order] = np.arange(values.size) * bins // values.size
    return groups


def read_nested_sites() -> dict[int, np.ndarray]:
    result = {}
    for repeat in range(1, N_REPEATS + 1):
        rows = np.genfromtxt(NETWORK_DIR / f"repeat_{repeat:02d}_sites.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
        rows.sort(order="rank")
        result[repeat] = np.column_stack((rows["lat"].astype(float), rows["lon"].astype(float)))
    return result


def main() -> None:
    with xr.open_dataset(GRID_MAE_PATH) as source:
        ds = source.load()
    lat, lon = ds.lat.values, ds.lon.values
    land = ds.europe_land.values.astype(bool)
    site_counts = ds.site_count.values.astype(int)
    grid_mae = ds.grid_mae.values.astype(float)
    positions = np.flatnonzero(land.ravel())
    mesh_lat, mesh_lon = np.meshgrid(lat, lon, indexing="ij")
    grid_xyz = xyz(mesh_lat[land], mesh_lon[land])
    sites = read_nested_sites()
    flags = np.zeros(land.size, dtype=np.uint16)

    for density_position, site_count in enumerate(site_counts):
        for repeat_position in range(N_REPEATS):
            tree = cKDTree(xyz(sites[repeat_position + 1][:site_count, 0], sites[repeat_position + 1][:site_count, 1]))
            chord, _ = tree.query(grid_xyz, k=1, workers=-1)
            distance = EARTH_RADIUS_KM * 2 * np.arcsin(np.clip(chord / 2, 0, 1))
            mae = grid_mae[density_position, repeat_position].ravel()[positions]
            valid = np.isfinite(mae)
            groups = np.full(mae.shape, -1, dtype=int)
            groups[valid] = quantile_groups(distance[valid], N_DISTANCE_GROUPS)
            high = np.zeros(mae.shape, dtype=bool)
            for group in range(N_DISTANCE_GROUPS):
                members = valid & (groups == group)
                high[members] = mae[members] >= np.quantile(mae[members], 1 - HIGH_ERROR_FRACTION)
            flags[positions[high]] += 1
            print(f"Processed density {density_position + 1:02d}/{len(site_counts)}, repeat {repeat_position + 1}/{N_REPEATS}", flush=True)

    frequency = np.full(land.size, np.nan, dtype=float)
    frequency[positions] = flags[positions] / (len(site_counts) * N_REPEATS)
    frequency = frequency.reshape(land.shape)
    out = xr.Dataset(
        {"persistent_high_error_frequency_top10": (("lat", "lon"), frequency.astype(np.float32)),
         "high_error_count": (("lat", "lon"), flags.reshape(land.shape)),
         "europe_land": (("lat", "lon"), land.astype(np.uint8))},
        coords={"lat": lat, "lon": lon},
        attrs={"definition": "Within each density x repeat scenario, highest-MAE 10% among 20 nearest-training-station-distance quantiles.",
               "frequency_denominator": int(len(site_counts) * N_REPEATS),
               "distance_quantile_groups": N_DISTANCE_GROUPS,
               "high_error_fraction_per_distance_group": HIGH_ERROR_FRACTION,
               "created_utc": datetime.now(timezone.utc).isoformat()},
    )
    out.to_netcdf(HERE / "persistent_high_error_frequency_top10.nc")

    values = np.where(land, frequency * 100, np.nan)
    fig, ax = plt.subplots(figsize=(11.5, 7.2))
    image = ax.pcolormesh(lon, lat, values, shading="auto", cmap="magma_r", vmin=0, vmax=100)
    ax.set(title="Persistent high-MAE frequency (top 10% within each distance group)",
           xlabel="Longitude (°)", ylabel="Latitude (°)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=.22, linewidth=.45)
    fig.colorbar(image, ax=ax, shrink=.86, pad=.02, label="High-MAE frequency (%)")
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(HERE / f"persistent_high_error_frequency_top10.{suffix}", dpi=300 if suffix == "png" else None)
    plt.close(fig)


if __name__ == "__main__":
    main()
