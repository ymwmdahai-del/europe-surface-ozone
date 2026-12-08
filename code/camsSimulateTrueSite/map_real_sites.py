#!/usr/bin/env python3
"""Map valid real European stations to unique nearest CAMS grid cells."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict

import numpy as np
import xarray as xr

from common import atomic_netcdf, setup_logging, write_csv, write_json
from config import ACTUAL_NETWORK_SUMMARY, ACTUAL_SITE_CSV, CACHE_DIR, FIGURE_DIR, SITE_DIR


def geometry_mask(geometry, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    from shapely import intersects_xy
    x, y = np.meshgrid(lon, lat)
    return np.asarray(intersects_xy(geometry, x, y), dtype=bool)


def european_country_geometries() -> dict[str, object]:
    import cartopy.io.shapereader as shpreader
    from shapely.ops import unary_union
    source = shpreader.natural_earth(resolution="110m", category="cultural", name="admin_0_countries")
    grouped: dict[str, list[object]] = defaultdict(list)
    for record in shpreader.Reader(source).records():
        if record.attributes.get("CONTINENT") == "Europe":
            grouped[record.attributes["ADM0_A3"]].append(record.geometry)
    return {code: unary_union(parts) for code, parts in grouped.items()}


def spherical_cell_areas(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    lat_edges = np.deg2rad(np.r_[lat[0] - np.diff(lat)[0] / 2, (lat[:-1] + lat[1:]) / 2, lat[-1] + np.diff(lat)[-1] / 2])
    lon_edges = np.deg2rad(np.r_[lon[0] - np.diff(lon)[0] / 2, (lon[:-1] + lon[1:]) / 2, lon[-1] + np.diff(lon)[-1] / 2])
    return 6371.0088 ** 2 * np.abs(np.sin(lat_edges[1:]) - np.sin(lat_edges[:-1]))[:, None] * np.abs(np.diff(lon_edges))[None, :]


def load_valid_sites() -> tuple[list[dict], dict, object]:
    with ACTUAL_SITE_CSV.open(encoding="utf-8") as stream:
        sites = list(csv.DictReader(stream))
    for row in sites:
        row["longitude"] = float(row["longitude"]); row["latitude"] = float(row["latitude"])
        row["valid_o3_observations_2023_2024"] = int(row["valid_o3_observations_2023_2024"])
    upstream = json.loads(ACTUAL_NETWORK_SUMMARY.read_text(encoding="utf-8"))
    station_qa = upstream["station_qa"]
    geometries = european_country_geometries(); codes = station_qa["included_natural_earth_countries"]
    from shapely.ops import unary_union
    return sites, station_qa, unary_union([geometries[code] for code in codes])


def nearest_indices(values: np.ndarray, points: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float); points = np.asarray(points, dtype=float)
    if values.ndim != 1 or values.size < 2 or np.any(np.diff(values) <= 0):
        raise ValueError("Grid coordinates must be increasing")
    right = np.searchsorted(values, points, side="left").clip(0, values.size - 1)
    left = np.maximum(right - 1, 0)
    return np.where(np.abs(points - values[left]) <= np.abs(values[right] - points), left, right)


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = map(np.deg2rad, (lat1, lon1, lat2, lon2))
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 6371.0088 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def map_sites_to_grid(sites: list[dict], lat: np.ndarray, lon: np.ndarray) -> tuple[list[dict], list[dict]]:
    site_lat = np.array([row["latitude"] for row in sites]); site_lon = np.array([row["longitude"] for row in sites])
    rows = nearest_indices(lat, site_lat); cols = nearest_indices(lon, site_lon)
    distance = haversine_km(site_lat, site_lon, lat[rows], lon[cols]); mapped = []
    for source, row, col, dist in zip(sites, rows, cols, distance):
        mapped.append({**source, "grid_row": int(row), "grid_col": int(col), "grid_index": int(row * lon.size + col),
                       "grid_latitude": float(lat[row]), "grid_longitude": float(lon[col]), "mapping_distance_km": float(dist)})
    grouped: dict[int, list[dict]] = defaultdict(list)
    for item in mapped: grouped[item["grid_index"]].append(item)
    unique = []
    for index in sorted(grouped):
        members = grouped[index]; unique.append({"grid_index": index, "grid_row": members[0]["grid_row"], "grid_col": members[0]["grid_col"],
            "grid_latitude": members[0]["grid_latitude"], "grid_longitude": members[0]["grid_longitude"], "station_count": len(members),
            "station_ids": ";".join(sorted(str(x["station_id"]) for x in members)),
            "countries_a3": ";".join(sorted(set(str(x["natural_earth_country_a3"]) for x in members)))})
    return mapped, unique


def _plot(lat, lon, mapped, unique, assessment_land) -> None:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    projection = ccrs.PlateCarree(); fig, ax = plt.subplots(figsize=(13, 8.5), subplot_kw={"projection": projection})
    ax.pcolormesh(lon, lat, np.where(assessment_land, 1, np.nan), cmap="Greys", alpha=.22, shading="auto", transform=projection)
    ax.add_feature(cfeature.BORDERS.with_scale("110m"), linewidth=.4); ax.coastlines("110m", linewidth=.6)
    for row in mapped:
        ax.plot([row["longitude"], row["grid_longitude"]], [row["latitude"], row["grid_latitude"]], color="#888888", lw=.2, alpha=.25, transform=projection)
    ax.scatter([x["longitude"] for x in mapped], [x["latitude"] for x in mapped], s=5, c="#2166ac", alpha=.55, label="Real stations", transform=projection)
    ax.scatter([x["grid_longitude"] for x in unique], [x["grid_latitude"] for x in unique], s=10, facecolors="none", edgecolors="#d73027", linewidths=.5, label="Unique CAMS cells", transform=projection)
    collisions = [x for x in unique if x["station_count"] > 1]
    if collisions: ax.scatter([x["grid_longitude"] for x in collisions], [x["grid_latitude"] for x in collisions], s=24, marker="s", facecolors="none", edgecolors="#762a83", label="Multiple stations/cell", transform=projection)
    ax.set_extent([lon.min(), lon.max(), lat.min(), lat.max()], crs=projection); ax.legend(loc="lower left")
    ax.set_title("Real European O₃ stations mapped to CAMS grid")
    fig.text(.5, .025, f"Original valid stations: {len(mapped):,}; unique CAMS cells: {len(unique):,}; collisions: {len(mapped)-len(unique):,}", ha="center")
    fig.savefig(FIGURE_DIR / "01_real_sites_cams_grid_mapping.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIGURE_DIR / "01_real_sites_cams_grid_mapping.pdf", bbox_inches="tight"); plt.close(fig)


def build_site_mapping(force: bool = False) -> dict:
    summary_path = SITE_DIR / "mapping_summary.json"
    if summary_path.exists() and not force:
        import json
        return json.loads(summary_path.read_text(encoding="utf-8"))
    with xr.open_dataset(CACHE_DIR / "static_features.nc") as ds:
        lat, lon = np.asarray(ds.lat, dtype=float), np.asarray(ds.lon, dtype=float)
    sites, station_qa, assessment_geometry = load_valid_sites()
    mapped, unique = map_sites_to_grid(sites, lat, lon); assessment_land = geometry_mask(assessment_geometry, lat, lon)
    area = spherical_cell_areas(lat, lon); counts = np.zeros((lat.size, lon.size), dtype=np.uint16)
    for row in unique: counts[row["grid_row"], row["grid_col"]] = row["station_count"]
    country_sites = defaultdict(int); country_cells: dict[str, set[int]] = defaultdict(set)
    for row in mapped:
        code = row["natural_earth_country_a3"]; country_sites[code] += 1; country_cells[code].add(row["grid_index"])
    summary = {"station_qa": station_qa, "original_stations": len(mapped), "mapped_stations": len(mapped), "unique_cams_cells": len(unique),
               "duplicate_station_collisions": len(mapped) - len(unique), "multi_station_cells": sum(x["station_count"] > 1 for x in unique),
               "mapping_distance_km": {"min": float(min(x["mapping_distance_km"] for x in mapped)), "mean": float(np.mean([x["mapping_distance_km"] for x in mapped])), "max": float(max(x["mapping_distance_km"] for x in mapped))},
               "assessment_land_cells": int(assessment_land.sum()), "assessment_land_area_km2": float(area[assessment_land].sum()),
               "countries": {code: {"stations": country_sites[code], "unique_cells": len(country_cells[code])} for code in sorted(country_sites)}}
    SITE_DIR.mkdir(parents=True, exist_ok=True); FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(SITE_DIR / "station_to_cams_grid.csv", mapped); write_csv(SITE_DIR / "unique_cams_cells.csv", unique)
    np.save(SITE_DIR / "unique_grid_indices.npy", np.array([x["grid_index"] for x in unique], dtype=np.int32))
    out = xr.Dataset({"mapped_station_count": (("lat", "lon"), counts), "assessment_land": (("lat", "lon"), assessment_land.astype(np.uint8)), "cell_area_km2": (("lat", "lon"), area.astype(np.float32))}, coords={"lat": lat, "lon": lon})
    out.attrs.update(assessment_countries_adm0_a3=",".join(station_qa["included_natural_earth_countries"]), mapping="nearest CAMS grid center; unique cells used for training")
    atomic_netcdf(out, SITE_DIR / "site_mapping_and_domain.nc"); write_json(summary_path, summary); _plot(lat, lon, mapped, unique, assessment_land)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--force", action="store_true"); args = parser.parse_args()
    logger = setup_logging("map_real_sites"); result = build_site_mapping(args.force); logger.info("Mapped %d stations to %d unique cells", result["mapped_stations"], result["unique_cams_cells"]); return 0


if __name__ == "__main__": raise SystemExit(main())
