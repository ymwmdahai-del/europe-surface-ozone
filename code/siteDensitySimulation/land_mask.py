#!/usr/bin/env python3
"""Build/cache the Natural Earth geographic-Europe land mask and cell areas."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import xarray as xr

from common import setup_logging, write_json
from config import (CACHE_DIR, EARTH_RADIUS_KM, FIGURE_DIR, MASK_DIR, NATURAL_EARTH_CATEGORY,
                    NATURAL_EARTH_NAME, NATURAL_EARTH_RESOLUTION)


def coordinate_edges(values: np.ndarray, clip: tuple[float, float] | None = None) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or values.size < 2 or np.any(np.diff(values) <= 0): raise ValueError("Coordinates must be increasing 1-D centers")
    edges = np.r_[values[0] - (values[1] - values[0]) / 2, (values[:-1] + values[1:]) / 2, values[-1] + (values[-1] - values[-2]) / 2]
    return np.clip(edges, *clip) if clip else edges


def spherical_cell_areas(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    lat_edges = np.deg2rad(coordinate_edges(lat, (-90, 90))); lon_edges = np.deg2rad(coordinate_edges(lon))
    bands = EARTH_RADIUS_KM ** 2 * np.abs(np.sin(lat_edges[1:]) - np.sin(lat_edges[:-1]))
    return bands[:, None] * np.abs(np.diff(lon_edges))[None, :]


def _natural_earth_geometry():
    try:
        import cartopy.io.shapereader as shpreader
        from shapely.ops import unary_union
    except Exception as exc: raise RuntimeError("Cartopy and Shapely are required; no fallback land mask is allowed") from exc
    source = Path(shpreader.natural_earth(resolution=NATURAL_EARTH_RESOLUTION, category=NATURAL_EARTH_CATEGORY, name=NATURAL_EARTH_NAME))
    records = list(shpreader.Reader(source).records())
    # Natural Earth geographic continent classification intentionally excludes
    # North Africa and Asian countries; western Russia remains in geographic Europe.
    selected = [r for r in records if r.attributes.get("CONTINENT") == "Europe"]
    if not selected: raise RuntimeError("Natural Earth returned no European country polygons")
    return unary_union([r.geometry for r in selected]), source, [r.attributes.get("ADM0_A3") for r in selected]


def geometry_mask(geometry, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    x, y = np.meshgrid(lon, lat)
    try:
        from shapely import intersects_xy
        return np.asarray(intersects_xy(geometry, x, y), dtype=bool)
    except ImportError:
        from shapely.geometry import Point
        from shapely.prepared import prep
        prepared = prep(geometry)
        return np.fromiter((prepared.intersects(Point(a, b)) for a, b in zip(x.ravel(), y.ravel())), bool, x.size).reshape(x.shape)


def build_mask(force: bool = False) -> dict:
    npz_path, nc_path = MASK_DIR / "europe_land_mask.npz", MASK_DIR / "europe_land_mask.nc"
    if npz_path.exists() and not force:
        with np.load(npz_path) as data:
            return {"mask": data["mask"].astype(bool), "area_km2": data["area_km2"], "lat": data["lat"], "lon": data["lon"]}
    with xr.open_dataset(CACHE_DIR / "static_features.nc") as ds:
        lat, lon = np.asarray(ds.lat), np.asarray(ds.lon)
    geometry, source, countries = _natural_earth_geometry()
    mask = geometry_mask(geometry, lat, lon); area = spherical_cell_areas(lat, lon)
    if not mask.any(): raise RuntimeError("European land mask is empty")
    MASK_DIR.mkdir(parents=True, exist_ok=True)
    tmp = npz_path.with_suffix(".npz.tmp")
    with tmp.open("wb") as stream: np.savez_compressed(stream, mask=mask.astype(np.uint8), area_km2=area, lat=lat, lon=lon)
    tmp.replace(npz_path)
    out = xr.Dataset({"europe_land": (("lat", "lon"), mask.astype(np.uint8)), "cell_area_km2": (("lat", "lon"), area.astype(np.float32))}, coords={"lat": lat, "lon": lon})
    out.europe_land.attrs.update(long_name="Natural Earth country land in geographic Europe", flag_values=[0, 1])
    out.cell_area_km2.attrs["units"] = "km2"
    out.attrs.update(source=str(source), resolution=NATURAL_EARTH_RESOLUTION, selection="CONTINENT == Europe", countries=",".join(filter(None, countries)))
    out.to_netcdf(nc_path)
    source_files = sorted(source.parent.glob(source.stem + ".*"))
    provenance = {"source": str(source), "resolution": NATURAL_EARTH_RESOLUTION, "selection": "CONTINENT == Europe",
                  "source_files_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files},
                  "countries": countries, "land_cells": int(mask.sum()), "domain_cells": int(mask.size),
                  "europe_area_km2": float(area[mask].sum())}
    write_json(MASK_DIR / "source_and_qa.json", provenance)
    _plot_qa(lat, lon, mask)
    return {"mask": mask, "area_km2": area, "lat": lat, "lon": lon}


def _plot_qa(lat, lon, mask) -> None:
    import matplotlib.pyplot as plt
    try:
        import cartopy.crs as ccrs
        fig, ax = plt.subplots(figsize=(10, 6), subplot_kw={"projection": ccrs.PlateCarree()}); transform = ccrs.PlateCarree()
        ax.coastlines(resolution=NATURAL_EARTH_RESOLUTION); ax.set_extent([lon.min(), lon.max(), lat.min(), lat.max()], crs=transform)
    except Exception:
        fig, ax = plt.subplots(figsize=(10, 6)); transform = None
    kwargs = {"shading": "auto", "cmap": "Greens"};
    if transform is not None: kwargs["transform"] = transform
    ax.pcolormesh(lon, lat, np.where(mask, 1, np.nan), **kwargs); ax.set_title("European-country land evaluation mask (Natural Earth)")
    fig.tight_layout(); FIGURE_DIR.mkdir(parents=True, exist_ok=True); fig.savefig(FIGURE_DIR / "europe_land_mask_qa.png", dpi=180); plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--force", action="store_true"); args = parser.parse_args()
    logger = setup_logging("land_mask"); result = build_mask(args.force); logger.info("Land cells=%d area=%.0f km2", result["mask"].sum(), result["area_km2"][result["mask"]].sum()); return 0
if __name__ == "__main__": raise SystemExit(main())
