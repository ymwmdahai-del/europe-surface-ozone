#!/usr/bin/env python3
"""Map continental and UK stations to CAMS cells and create all module-2 layouts."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict

import numpy as np
import xarray as xr

from build_domains import build as build_domains
from common import atomic_netcdf, hash_array, setup_logging, sha256_file, write_csv, write_json
from config import (ACTUAL_SITE_CSV, ADAPTATION_LEVELS, BUFFER_KM, CONTROL_REGIONS,
                    DOMAIN_DIR, FIGURE_DIR, HOLDOUT_COUNTRIES, MONITOR_PATH,
                    RANDOM_SEED, SITE_DIR, STATIC_CACHE, ensure_directories)


def nearest_indices(values: np.ndarray, points: np.ndarray) -> np.ndarray:
    values, points = np.asarray(values, float), np.asarray(points, float)
    right = np.searchsorted(values, points, side="left").clip(0, values.size - 1); left = np.maximum(right - 1, 0)
    return np.where(np.abs(points - values[left]) <= np.abs(values[right] - points), left, right)


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = map(np.deg2rad, (lat1, lon1, lat2, lon2)); dlat, dlon = lat2-lat1, lon2-lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    return 6371.0088 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def map_sites_to_grid(sites: list[dict], lat: np.ndarray, lon: np.ndarray) -> list[dict]:
    slat = np.asarray([float(x["latitude"]) for x in sites]); slon = np.asarray([float(x["longitude"]) for x in sites])
    rows, cols = nearest_indices(lat, slat), nearest_indices(lon, slon)
    distances = haversine_km(slat, slon, lat[rows], lon[cols]); result = []
    for site, row, col, distance in zip(sites, rows, cols, distances):
        result.append({**site, "grid_row": int(row), "grid_col": int(col), "grid_index": int(row*lon.size+col),
                       "grid_latitude": float(lat[row]), "grid_longitude": float(lon[col]), "mapping_distance_km": float(distance)})
    return result


def unique_cells(mapped: list[dict]) -> list[dict]:
    grouped: dict[int, list[dict]] = defaultdict(list)
    for row in mapped: grouped[int(row["grid_index"])].append(row)
    return [{"grid_index": index, "grid_row": members[0]["grid_row"], "grid_col": members[0]["grid_col"],
             "grid_latitude": members[0]["grid_latitude"], "grid_longitude": members[0]["grid_longitude"],
             "station_count": len(members), "station_ids": ";".join(sorted(str(x["station_id"]) for x in members)),
             "countries_a3": ";".join(sorted(set(str(x["natural_earth_country_a3"]) for x in members)))}
            for index, members in sorted(grouped.items())]


def load_continental_sites() -> list[dict]:
    with ACTUAL_SITE_CSV.open(encoding="utf-8") as stream: rows = list(csv.DictReader(stream))
    result = []
    for row in rows:
        if row["natural_earth_country_a3"] in HOLDOUT_COUNTRIES: continue
        try: lon, lat = float(row["longitude"]), float(row["latitude"])
        except ValueError: continue
        if np.isfinite(lon) and np.isfinite(lat) and int(row["valid_o3_observations_2023_2024"]) > 0:
            result.append({**row, "longitude": lon, "latitude": lat})
    return result


def load_uk_sites() -> list[dict]:
    with xr.open_dataset(MONITOR_PATH) as ds:
        code = np.asarray(ds.country_code.values).astype(str); candidates = np.flatnonzero(code == "GB")
        subset = ds.isel(station=candidates).sel(time=slice("2023-01-01", "2024-12-31"))
        valid_counts = np.asarray(subset.O3.count("time").values)
        rows = []
        for j, source_index in enumerate(candidates):
            try: lon, lat = float(ds.longitude.values[source_index]), float(ds.latitude.values[source_index])
            except (ValueError, TypeError): continue
            if valid_counts[j] <= 0 or not np.isfinite(lon+lat): continue
            rows.append({"station_id": str(ds.station.values[source_index]), "station_name": str(ds.station_name.values[source_index]),
                         "country_code": "GB", "natural_earth_country_a3": "GBR", "longitude": lon, "latitude": lat,
                         "valid_o3_observations_2023_2024": int(valid_counts[j]), "source": str(ds.source.values[source_index])})
    if not rows: raise RuntimeError("No valid 2023-2024 GB stations found in monitor dataset")
    return rows


def maximin_order(rows: list[dict], seed: int) -> list[int]:
    if not rows: return []
    rng = np.random.default_rng(seed)
    coords = np.array([[x.get("latitude", x["grid_latitude"]), x.get("longitude", x["grid_longitude"])] for x in rows])
    selected = [int(rng.integers(len(rows)))]
    minimum = haversine_km(coords[:, 0], coords[:, 1], coords[selected[0], 0], coords[selected[0], 1])
    while len(selected) < len(rows):
        nxt = int(np.argmax(minimum)); selected.append(nxt)
        minimum = np.minimum(minimum, haversine_km(coords[:, 0], coords[:, 1], coords[nxt, 0], coords[nxt, 1]))
    return selected


def level_count(level: str, total: int) -> int:
    if level.endswith("pct"): return max(1, round(total * int(level[:-3]) / 100))
    return min(int(level), total)


def build(force: bool = False) -> dict:
    ensure_directories(); build_domains(); summary_path = SITE_DIR / "mapping_summary.json"
    if summary_path.exists() and not force:
        import json
        return json.loads(summary_path.read_text(encoding="utf-8"))
    with xr.open_dataset(STATIC_CACHE) as ds: lat, lon = np.asarray(ds.lat, float), np.asarray(ds.lon, float)
    with xr.open_dataset(DOMAIN_DIR / "module2_domains.nc") as ds:
        train_candidate = np.asarray(ds.training_candidate_land, bool).ravel(); holdout = np.asarray(ds.uk_ireland_holdout_land, bool).ravel()
        control_masks = {name: np.asarray(ds[f"control_{name}"], bool).ravel() for name in CONTROL_REGIONS}
    continental_all = map_sites_to_grid(load_continental_sites(), lat, lon)
    excluded = defaultdict(int); continental = []
    for row in continental_all:
        idx = row["grid_index"]
        if not train_candidate[idx]: excluded["outside_training_candidate"] += 1
        else: continental.append(row)
    continental_unique = unique_cells(continental); base_cells = np.array([x["grid_index"] for x in continental_unique], np.int32)
    uk_mapped = [row for row in map_sites_to_grid(load_uk_sites(), lat, lon) if holdout[row["grid_index"]]]
    uk_unique = unique_cells(uk_mapped); order = maximin_order(uk_unique, RANDOM_SEED + 41)
    test_count = max(10, round(len(uk_unique) * .30)); test_rows = [uk_unique[i] for i in order[:test_count]]; candidate_rows = [uk_unique[i] for i in order[test_count:]]
    candidate_order = maximin_order(candidate_rows, RANDOM_SEED + 42) if candidate_rows else []
    test_cells = np.array([x["grid_index"] for x in test_rows], np.int32); layouts: dict[str, np.ndarray] = {"uk_0": base_cells}
    for level in ADAPTATION_LEVELS[1:]:
        count = level_count(level, len(candidate_rows)); added = np.array([candidate_rows[i]["grid_index"] for i in candidate_order[:count]], np.int32)
        layouts[f"uk_{level}"] = np.unique(np.r_[base_cells, added]).astype(np.int32)
    flat_lat, flat_lon = np.repeat(lat, lon.size), np.tile(lon, lat.size)
    test_lat, test_lon = flat_lat[test_cells], flat_lon[test_cells]
    for radius in BUFFER_KM:
        near = np.zeros(base_cells.size, bool)
        for tlat, tlon in zip(test_lat, test_lon): near |= haversine_km(flat_lat[base_cells], flat_lon[base_cells], tlat, tlon) <= radius
        layouts[f"uk_buffer_{radius}km"] = base_cells[~near]
    for name, mask in control_masks.items(): layouts[f"control_{name}_0"] = base_cells[~mask[base_cells]]
    SITE_DIR.mkdir(parents=True, exist_ok=True)
    for name, cells in layouts.items(): np.save(SITE_DIR / f"layout_{name}.npy", cells)
    np.save(SITE_DIR / "uk_fixed_test_cells.npy", test_cells)
    np.save(SITE_DIR / "uk_candidate_cells.npy", np.array([x["grid_index"] for x in candidate_rows], np.int32))
    write_csv(SITE_DIR / "continental_station_to_grid.csv", continental); write_csv(SITE_DIR / "continental_unique_cells.csv", continental_unique)
    write_csv(SITE_DIR / "uk_station_to_grid.csv", uk_mapped); write_csv(SITE_DIR / "uk_fixed_test_stations.csv", test_rows); write_csv(SITE_DIR / "uk_candidate_stations.csv", candidate_rows)
    layout_id = np.zeros(lat.size*lon.size, np.uint8); layout_id[base_cells] = 1; layout_id[test_cells] = 2
    atomic_netcdf(xr.Dataset({"base_training_cell": (("lat","lon"),(layout_id.reshape(lat.size,lon.size)==1).astype(np.uint8)),
                              "uk_fixed_test_cell": (("lat","lon"),(layout_id.reshape(lat.size,lon.size)==2).astype(np.uint8))}, coords={"lat":lat,"lon":lon}), SITE_DIR / "station_layouts.nc")
    summary = {"continental_input_stations": len(continental_all), "continental_retained_stations": len(continental),
               "continental_unique_cells": int(base_cells.size), "excluded": dict(excluded), "uk_valid_stations": len(uk_mapped),
               "uk_unique_cells": len(uk_unique), "uk_fixed_test_cells": int(test_cells.size), "uk_candidate_cells": len(candidate_rows),
               "layouts": {name: {"cells": int(cells.size), "sha256": hash_array(cells)} for name, cells in layouts.items()},
               "source_hashes": {"continental_csv": sha256_file(ACTUAL_SITE_CSV), "monitor_netcdf": sha256_file(MONITOR_PATH)},
               "fixed_test_disjoint_from_all_training": all(not np.intersect1d(test_cells, cells).size for cells in layouts.values())}
    if not summary["fixed_test_disjoint_from_all_training"]: raise AssertionError("Fixed UK tests leaked into a training layout")
    write_json(summary_path, summary); plot_mapping(lat, lon, continental, uk_mapped, test_rows); return summary


def plot_mapping(lat, lon, continental, uk, test) -> None:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    projection = ccrs.PlateCarree()
    fig, ax = plt.subplots(figsize=(12, 7), subplot_kw={"projection": projection})
    ax.coastlines(resolution="10m", color="#555555", linewidth=.55, zorder=1)
    ax.add_feature(cfeature.BORDERS.with_scale("10m"), edgecolor="#777777", linewidth=.45, zorder=1)
    ax.scatter([x["longitude"] for x in continental], [x["latitude"] for x in continental], s=3, alpha=.45, transform=projection, zorder=2, label="Continental training stations")
    ax.scatter([x["longitude"] for x in uk], [x["latitude"] for x in uk], s=15, c="#fd8d3c", transform=projection, zorder=3, label="UK adaptation candidates")
    ax.scatter([x["grid_longitude"] for x in test], [x["grid_latitude"] for x in test], s=35, marker="x", c="#bd0026", transform=projection, zorder=4, label="Fixed UK test cells")
    ax.set_extent((lon.min(), lon.max(), lat.min(), lat.max()), crs=projection)
    ax.set_xticks(np.arange(np.ceil(lon.min() / 10) * 10, lon.max() + 1, 10), crs=projection)
    ax.set_yticks(np.arange(np.ceil(lat.min() / 5) * 5, lat.max() + 1, 5), crs=projection)
    ax.set(xlabel="Longitude", ylabel="Latitude", title="Module 2 real-station layouts and fixed UK test set"); ax.legend()
    fig.savefig(FIGURE_DIR / "01_station_layout_mapping.png", dpi=300, bbox_inches="tight"); fig.savefig(FIGURE_DIR / "01_station_layout_mapping.pdf", bbox_inches="tight"); plt.close(fig)


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--force",action="store_true"); args=parser.parse_args(); result=build(args.force)
    setup_logging("map_stations").info("Mapped layouts: %s", {k:v["cells"] for k,v in result["layouts"].items()}); return 0

if __name__ == "__main__": raise SystemExit(main())
