#!/usr/bin/env python3
"""Build authoritative land, ocean, British Isles holdout and control-region masks."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import xarray as xr
from scipy.spatial import cKDTree

from common import atomic_netcdf, hash_array, setup_logging, sha256_file, write_json
from config import (CONTROL_REGIONS, DOMAIN_DIR, EARTH_RADIUS_KM, FIGURE_DIR,
                    HOLDOUT_COUNTRIES, NATURAL_EARTH_RESOLUTION, STATIC_CACHE, ensure_directories)


def geometry_mask(geometry, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    from shapely import intersects_xy
    x, y = np.meshgrid(lon, lat)
    return np.asarray(intersects_xy(geometry, x, y), dtype=bool)


def _source_hashes(path: Path) -> dict[str, str]:
    return {p.name: sha256_file(p) for p in sorted(path.parent.glob(path.stem + ".*"))}


def natural_earth():
    import cartopy.io.shapereader as shpreader
    from shapely.ops import unary_union
    land_path = Path(shpreader.natural_earth(NATURAL_EARTH_RESOLUTION, "physical", "land"))
    ocean_path = Path(shpreader.natural_earth(NATURAL_EARTH_RESOLUTION, "physical", "ocean"))
    country_path = Path(shpreader.natural_earth(NATURAL_EARTH_RESOLUTION, "cultural", "admin_0_countries"))
    land = unary_union(list(shpreader.Reader(land_path).geometries()))
    ocean = unary_union(list(shpreader.Reader(ocean_path).geometries()))
    grouped: dict[str, list[object]] = defaultdict(list); europe = []
    for record in shpreader.Reader(country_path).records():
        code = record.attributes.get("ADM0_A3")
        if code: grouped[code].append(record.geometry)
        if record.attributes.get("CONTINENT") == "Europe": europe.append(record.geometry)
    countries = {code: unary_union(parts) for code, parts in grouped.items()}
    missing = set(HOLDOUT_COUNTRIES) - countries.keys()
    if missing: raise RuntimeError(f"Natural Earth missing holdout countries: {sorted(missing)}")
    return land, ocean, unary_union(europe), countries, land_path, ocean_path, country_path


def _unit_sphere(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    lat_r, lon_r = np.deg2rad(lat), np.deg2rad(lon); cos_lat = np.cos(lat_r)
    return np.column_stack((cos_lat * np.cos(lon_r), cos_lat * np.sin(lon_r), np.sin(lat_r)))


def nearest_mask_distance_km(lat: np.ndarray, lon: np.ndarray, source: np.ndarray) -> np.ndarray:
    yy, xx = np.meshgrid(lat, lon, indexing="ij")
    tree = cKDTree(_unit_sphere(yy[source], xx[source]))
    chord, _ = tree.query(_unit_sphere(yy.ravel(), xx.ravel()), workers=-1)
    return (EARTH_RADIUS_KM * 2 * np.arcsin(np.clip(chord / 2, 0, 1))).reshape(yy.shape).astype(np.float32)


def build(force: bool = False) -> dict:
    ensure_directories(); output = DOMAIN_DIR / "module2_domains.nc"; summary_path = DOMAIN_DIR / "domain_summary.json"
    if output.exists() and summary_path.exists() and not force:
        import json
        return json.loads(summary_path.read_text(encoding="utf-8"))
    with xr.open_dataset(STATIC_CACHE) as ds:
        lat, lon = np.asarray(ds.lat, float), np.asarray(ds.lon, float)
    land_geometry, ocean_geometry, europe_geometry, countries, land_path, ocean_path, country_path = natural_earth()
    physical_land = geometry_mask(land_geometry, lat, lon)
    physical_ocean = geometry_mask(ocean_geometry, lat, lon)
    europe_land = geometry_mask(europe_geometry, lat, lon) & physical_land
    country_masks = {code: geometry_mask(countries[code], lat, lon) & physical_land for code in HOLDOUT_COUNTRIES}
    holdout = np.logical_or.reduce(list(country_masks.values()))
    training_candidate = europe_land & ~holdout & ~physical_ocean
    controls = {name: np.logical_or.reduce([geometry_mask(countries[code], lat, lon) for code in codes]) & physical_land
                for name, codes in CONTROL_REGIONS.items()}
    if any(not country_masks[code].any() for code in HOLDOUT_COUNTRIES): raise AssertionError("A holdout country has no CAMS land cells")
    if np.any(holdout & physical_ocean) or np.any(training_candidate & holdout) or np.any(training_candidate & physical_ocean):
        raise AssertionError("Module-2 domains are not disjoint")
    coast_seed = physical_land & np.any(np.stack([np.roll(physical_ocean, shift, axis) for axis in (0, 1) for shift in (-1, 1)]), axis=0)
    distance_coast = nearest_mask_distance_km(lat, lon, coast_seed)
    variables = {"physical_land": physical_land, "physical_ocean": physical_ocean, "geographic_europe_land": europe_land,
                 "uk_ireland_holdout_land": holdout, "training_candidate_land": training_candidate}
    variables.update({f"country_{code}": mask for code, mask in country_masks.items()})
    variables.update({f"control_{name}": mask for name, mask in controls.items()})
    ds_out = xr.Dataset({name: (("lat", "lon"), mask.astype(np.uint8)) for name, mask in variables.items()}, coords={"lat": lat, "lon": lon})
    ds_out["distance_to_coast_km"] = (("lat", "lon"), distance_coast)
    ds_out.attrs.update(holdout_countries=",".join(HOLDOUT_COUNTRIES), domains_disjoint="true", natural_earth_resolution=NATURAL_EARTH_RESOLUTION)
    atomic_netcdf(ds_out, output)
    summary = {"domain_file": str(output), "grid_shape": list(physical_land.shape), "holdout_countries": list(HOLDOUT_COUNTRIES),
               "cells": {name: int(mask.sum()) for name, mask in variables.items()},
               "hashes": {name: hash_array(mask.astype(np.uint8)) for name, mask in variables.items()},
               "natural_earth": {"resolution": NATURAL_EARTH_RESOLUTION, "land": _source_hashes(land_path),
                                 "ocean": _source_hashes(ocean_path), "countries": _source_hashes(country_path)},
               "checks": {"holdout_land_only": True, "train_holdout_disjoint": True, "train_ocean_disjoint": True, "holdout_ocean_disjoint": True}}
    write_json(summary_path, summary); plot_domains(lat, lon, training_candidate, holdout, physical_ocean); return summary


def plot_domains(lat, lon, train, holdout, ocean) -> None:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    field = np.zeros(train.shape, np.uint8); field[ocean] = 1; field[train] = 2; field[holdout] = 3
    fig, ax = plt.subplots(figsize=(12, 7)); image = ax.pcolormesh(lon, lat, field, shading="auto", cmap=ListedColormap(["white", "#9ecae1", "#74c476", "#de2d26"]), vmin=0, vmax=3)
    ax.set(xlabel="Longitude", ylabel="Latitude", title="Module 2 domains: ocean, continental training candidate, UK + Ireland holdout")
    colorbar = fig.colorbar(image, ax=ax, ticks=[0, 1, 2, 3]); colorbar.ax.set_yticklabels(["Other", "Ocean", "Europe train candidate", "UK + Ireland holdout"])
    fig.savefig(FIGURE_DIR / "00_module2_domains.png", dpi=300, bbox_inches="tight"); fig.savefig(FIGURE_DIR / "00_module2_domains.pdf", bbox_inches="tight"); plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--force", action="store_true"); args = parser.parse_args()
    result = build(args.force); setup_logging("build_domains").info("Domains built: %s", result["cells"]); return 0

if __name__ == "__main__": raise SystemExit(main())
