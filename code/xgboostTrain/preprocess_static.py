#!/usr/bin/env python3
"""Aggregate DEM, WorldCover and WorldPop to the CAMS 0.1-degree grid."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import rasterio
import xarray as xr
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.warp import reproject
from rasterio.windows import Window, from_bounds as window_from_bounds

from config import CACHE_DIR, CAMS_COLUMNS, DATA_DIR, WORLD_COVER_GROUPS, ensure_directories
from utils import atomic_netcdf, finite_summary, normalize_lat_lon, setup_logging, write_json


def target_grid() -> tuple[np.ndarray, np.ndarray]:
    folder, _, pattern = CAMS_COLUMNS["CAMS_tc_o3"]
    path = folder / pattern.format(date="2023_01_01")
    with xr.open_dataset(path) as raw:
        ds = normalize_lat_lon(raw)
        return np.asarray(ds.lat.values, dtype=np.float64), np.asarray(ds.lon.values, dtype=np.float64)


def target_indices(bounds, lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y = np.where((lat >= bounds.bottom) & (lat < bounds.top))[0]
    x = np.where((lon >= bounds.left) & (lon < bounds.right))[0]
    return y, x


def aggregate_dem(paths: list[Path], lat: np.ndarray, lon: np.ndarray, logger) -> np.ndarray:
    result = np.full((lat.size, lon.size), np.nan, dtype=np.float32)
    for index, path in enumerate(paths, 1):
        with rasterio.open(path) as src:
            yi, xi = target_indices(src.bounds, lat, lon)
            if yi.size == 0 or xi.size == 0:
                continue
            values = src.read(1, out_shape=(yi.size, xi.size), resampling=Resampling.average, masked=True)
            # Source raster rows run north-to-south; target latitude is ascending.
            result[np.ix_(yi, xi)] = values.filled(np.nan)[::-1].astype(np.float32)
        if index % 250 == 0:
            logger.info("DEM %d/%d", index, len(paths))
    return result


def aggregate_worldcover(paths: list[Path], lat: np.ndarray, lon: np.ndarray, samples_per_cell: int, logger) -> dict[str, np.ndarray]:
    """Estimate area fractions using a regular sub-pixel sample grid.

    Exact 10 m counting over Europe would process hundreds of billions of source
    pixels. The configurable regular sample (default 10x10 per CAMS cell) gives
    reproducible fractions at practical cost and is recorded in output metadata.
    """
    outputs = {name: np.full((lat.size, lon.size), np.nan, dtype=np.float32) for name in WORLD_COVER_GROUPS}
    for index, path in enumerate(paths, 1):
        with rasterio.open(path) as src:
            yi, xi = target_indices(src.bounds, lat, lon)
            if yi.size == 0 or xi.size == 0:
                continue
            rows, cols = yi.size * samples_per_cell, xi.size * samples_per_cell
            sample = src.read(1, out_shape=(rows, cols), resampling=Resampling.nearest)
            sample = sample[::-1]
            sample = sample.reshape(yi.size, samples_per_cell, xi.size, samples_per_cell)
            valid = sample != 0
            denominator = valid.sum(axis=(1, 3)).astype(np.float32)
            for name, classes in WORLD_COVER_GROUPS.items():
                count = np.isin(sample, classes).sum(axis=(1, 3)).astype(np.float32)
                fraction = np.divide(count, denominator, out=np.full_like(count, np.nan), where=denominator > 0)
                outputs[name][np.ix_(yi, xi)] = fraction
        if index % 50 == 0:
            logger.info("WorldCover %d/%d", index, len(paths))
    return outputs


def aggregate_population(path: Path, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    resolution = float(np.median(np.diff(lon)))
    north_up = np.zeros((lat.size, lon.size), dtype=np.float32)
    # Raster rows are north-to-south, while the model grid is ascending latitude.
    north_transform = from_bounds(lon[0] - resolution / 2, lat[0] - resolution / 2, lon[-1] + resolution / 2, lat[-1] + resolution / 2, lon.size, lat.size)
    with rasterio.open(path) as src:
        bounds = (lon[0] - resolution / 2, lat[0] - resolution / 2, lon[-1] + resolution / 2, lat[-1] + resolution / 2)
        raw_window = window_from_bounds(*bounds, transform=src.transform)
        window = Window(
            int(np.floor(raw_window.col_off)), int(np.floor(raw_window.row_off)),
            int(np.ceil(raw_window.width)), int(np.ceil(raw_window.height)),
        ).intersection(Window(0, 0, src.width, src.height))
        source = src.read(1, window=window)
        source_transform = src.window_transform(window)
        source = np.where(source == src.nodata, 0.0, source).astype(np.float32)
        reproject(
            source=source, destination=north_up, src_transform=source_transform, src_crs=src.crs,
            dst_transform=north_transform, dst_crs="EPSG:4326", src_nodata=None, dst_nodata=0.0,
            resampling=Resampling.sum,
        )
    return north_up[::-1].copy()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples-per-cell", type=int, default=10, help="WorldCover samples along each CAMS-cell axis")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    ensure_directories()
    logger = setup_logging("preprocess_static", CACHE_DIR.parent / "outputs/logs")
    output = CACHE_DIR / "static_features.nc"
    if output.exists() and not args.overwrite:
        logger.info("Static cache exists, skipping: %s", output)
        return 0
    if args.samples_per_cell < 2:
        raise ValueError("samples-per-cell must be at least 2")
    lat, lon = target_grid()
    dem_paths = sorted((DATA_DIR / "static_dem_copernicus_glo30/raw").glob("*.tif"))
    wc_paths = sorted((DATA_DIR / "static_worldcover_esa2021/raw").glob("*WorldCover_10m_2021_v200*_map.tif"))
    if not dem_paths or not wc_paths:
        raise FileNotFoundError("DEM or WorldCover inputs are absent")
    logger.info("Aggregating %d DEM and %d WorldCover tiles", len(dem_paths), len(wc_paths))
    values: dict[str, np.ndarray] = {"elevation": aggregate_dem(dem_paths, lat, lon, logger)}
    values.update(aggregate_worldcover(wc_paths, lat, lon, args.samples_per_cell, logger))
    stack = np.stack([values[name] for name in WORLD_COVER_GROUPS])
    any_valid = np.any(np.isfinite(stack), axis=0)
    safe = np.where(np.isfinite(stack), stack, -np.inf)
    dominant = np.argmax(safe, axis=0).astype(np.float32) + 1
    dominant[~any_valid] = np.nan
    values["landCover"] = dominant
    for year in (2023, 2024):
        path = DATA_DIR / f"worldpop_population/raw/global_1km/global_pop_{year}_CN_1km_R2025A_UA_v1.tif"
        values[f"Population_{year}"] = aggregate_population(path, lat, lon)
    ds = xr.Dataset({name: (("lat", "lon"), array) for name, array in values.items()}, coords={"lat": lat, "lon": lon})
    ds.attrs.update({
        "title": "Static predictors aggregated to CAMS Europe grid",
        "worldcover_source": "ESA WorldCover 2021 v200 only (2020 v100 duplicate assets excluded)",
        "worldcover_method": f"regular stratified sampling, {args.samples_per_cell}x{args.samples_per_cell} samples per CAMS cell",
        "worldcover_dominant_codes": ",".join(f"{i + 1}:{name}" for i, name in enumerate(WORLD_COVER_GROUPS)),
        "population_method": "rasterio sum resampling; source documented as population counts per 1 km pixel",
    })
    ds.elevation.attrs.update(units="m", long_name="Copernicus GLO-30 mean elevation")
    for name in WORLD_COVER_GROUPS:
        ds[name].attrs.update(units="1", valid_range=np.array([0.0, 1.0], dtype=np.float32))
    for year in (2023, 2024):
        ds[f"Population_{year}"].attrs.update(units="persons per CAMS grid cell")
    atomic_netcdf(ds, output)
    summary = {name: finite_summary(array) for name, array in values.items()}
    finite_lc = np.isfinite(stack).all(axis=0)
    summary["landcover_fraction_sum"] = finite_summary(stack[:, finite_lc].sum(axis=0)) if finite_lc.any() else {}
    write_json(CACHE_DIR / "static_features_qa.json", summary)
    logger.info("Wrote static cache: %s", output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
