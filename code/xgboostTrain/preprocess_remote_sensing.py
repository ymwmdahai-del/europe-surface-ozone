#!/usr/bin/env python3
"""Preprocess MODIS NDVI and VIIRS night lights to daily CAMS-grid caches."""
from __future__ import annotations

import argparse
import re
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime
from pathlib import Path

import numpy as np
import h5py
import rasterio
import xarray as xr
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.warp import reproject

from config import CACHE_DIR, DATA_DIR, END_DATE, START_DATE, all_dates, ensure_directories, slow_cache
from preprocess_static import target_grid
from utils import atomic_netcdf, finite_summary, setup_logging, write_json

DATE_RE = re.compile(r"A(\d{4})(\d{3})")
CACHE_DATE_RE = re.compile(r"ntl_(\d{4})_(\d{2})_(\d{2})\.nc$")
TILE_RE = re.compile(r"h\d{2}v\d{2}")
NTL_DATASET = "HDFEOS/GRIDS/VIIRS_Grid_DNB_2d/Data Fields/Gap_Filled_DNB_BRDF-Corrected_NTL"
NTL_QUALITY_DATASET = "HDFEOS/GRIDS/VIIRS_Grid_DNB_2d/Data Fields/Mandatory_Quality_Flag"


def parse_date(path: Path) -> date:
    match = DATE_RE.search(path.name)
    if not match:
        raise ValueError(f"Cannot parse acquisition date: {path}")
    return datetime.strptime("".join(match.groups()), "%Y%j").date()


def parse_cache_date(path: Path) -> date:
    match = CACHE_DATE_RE.fullmatch(path.name)
    if not match:
        raise ValueError(f"Cannot parse NTL cache date: {path}")
    return date(*(int(value) for value in match.groups()))


def target_transform(lat: np.ndarray, lon: np.ndarray):
    resolution = float(np.median(np.diff(lon)))
    return from_bounds(lon[0] - resolution / 2, lat[0] - resolution / 2, lon[-1] + resolution / 2, lat[-1] + resolution / 2, lon.size, lat.size)


def reproject_to_grid(source: np.ndarray, transform, crs, lat: np.ndarray, lon: np.ndarray, resampling=Resampling.average) -> np.ndarray:
    destination = np.full((lat.size, lon.size), np.nan, dtype=np.float32)
    reproject(
        source=source.astype(np.float32), destination=destination,
        src_transform=transform, src_crs=crs, src_nodata=np.nan,
        dst_transform=target_transform(lat, lon), dst_crs="EPSG:4326", dst_nodata=np.nan,
        resampling=resampling,
    )
    return destination[::-1].copy()


def newest_by_date(paths: list[Path]) -> dict[date, Path]:
    grouped: dict[date, list[Path]] = defaultdict(list)
    for path in paths:
        grouped[parse_date(path)].append(path)
    return {day: sorted(candidates)[-1] for day, candidates in grouped.items()}


def read_ndvi(path: Path, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    with rasterio.open(path) as container:
        subdatasets = container.subdatasets
    ndvi_name = next(name for name in subdatasets if name.endswith("16 days NDVI"))
    reliability_name = next((name for name in subdatasets if name.endswith("pixel reliability")), None)
    with rasterio.open(ndvi_name) as src:
        raw = src.read(1)
        # MOD13C1 Collection 6.1 stores NDVI as int16 with a fixed 0.0001
        # multiplier. GDAL's HDF4 driver may expose 10000 as ``scales``
        # (the divisor), so that metadata cannot be applied as a multiplier.
        ndvi = raw.astype(np.float32) * np.float32(0.0001)
        ndvi[(raw < -2000) | (raw > 10000)] = np.nan
        transform, crs = src.transform, src.crs
    if reliability_name:
        with rasterio.open(reliability_name) as quality_src:
            quality = quality_src.read(1)
            ndvi[~np.isin(quality, (0, 1))] = np.nan
    return reproject_to_grid(ndvi, transform, crs, lat, lon)


def ntl_subdataset(path: Path, suffix: str) -> str:
    with rasterio.open(path) as container:
        matches = [name for name in container.subdatasets if name.endswith(suffix)]
    if not matches:
        raise KeyError(f"No {suffix} subdataset in {path}")
    return matches[0]


def read_ntl_day(paths: list[Path], lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    output = np.full((lat.size, lon.size), np.nan, dtype=np.float32)
    for path in paths:
        tile_match = TILE_RE.search(path.name)
        if not tile_match:
            continue
        horizontal, vertical = (int(value) for value in re.findall(r"\d+", tile_match.group(0)))
        # The VNP46A2 geographic grid used here maps h15 to 30°W and h22
        # to 40–50°E; v01 is 70–80°N and v06 is 20–30°N.
        left, top = (horizontal - 18) * 10.0, 90.0 - vertical * 10.0
        yi = np.where((lat >= top - 10.0) & (lat < top))[0]
        xi = np.where((lon >= left) & (lon < left + 10.0))[0]
        if yi.size == 0 or xi.size == 0:
            continue
        with h5py.File(path, "r") as src:
            data_ds = src[NTL_DATASET]
            quality_ds = src[NTL_QUALITY_DATASET]
            # Target cells align with 0.1-degree boundaries. Read only the
            # European overlap, then average all 24x24 source pixels per cell.
            source_rows = np.round((top - lat[yi][::-1] - 0.05) * 240).astype(int)
            source_cols = np.round((lon[xi] - left - 0.05) * 240).astype(int)
            row0, row1 = source_rows.min(), source_rows.max() + 24
            col0, col1 = source_cols.min(), source_cols.max() + 24
            data = np.asarray(data_ds[row0:row1, col0:col1], dtype=np.float32)
            quality = np.asarray(quality_ds[row0:row1, col0:col1])
            fill = float(np.asarray(data_ds.attrs.get("_FillValue", 65535)).reshape(-1)[0])
        data[(data == fill) | (data < 0) | (~np.isfinite(data)) | (quality > 1)] = np.nan
        rows, cols = yi.size, xi.size
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            reduced = np.nanmean(data.reshape(rows, 24, cols, 24), axis=(1, 3))
        # Reduced rows are north-to-south; target latitude is ascending.
        output[np.ix_(yi, xi)] = reduced[::-1]
    return output


def write_ntl_source(task) -> tuple[date, int, float]:
    day, paths, lat, lon, path = task
    values = read_ntl_day(paths, lat, lon)
    ds = xr.Dataset({"VIIRS_NTL": (("lat", "lon"), values)}, coords={"lat": lat, "lon": lon})
    ds.attrs.update(
        source_date=day.isoformat(), source_tiles=len(paths),
        missing_fraction=float(np.isnan(values).mean()),
        tile_mapping="VNP46A2 geographic grid: h15=-30..-20E through h22=40..50E",
    )
    ds.VIIRS_NTL.attrs.update(units="nW cm-2 sr-1", long_name="gap-filled BRDF-corrected nighttime lights")
    atomic_netcdf(ds, path)
    return day, len(paths), float(np.isnan(values).mean())


def build_ntl_sources(lat: np.ndarray, lon: np.ndarray, overwrite: bool, workers: int, logger) -> dict[date, Path]:
    grouped: dict[date, dict[str, Path]] = defaultdict(dict)
    for path in (DATA_DIR / "viirs_ntl/raw/VNP46A2_EuropeTiles").glob("*.h5"):
        tile_match = TILE_RE.search(path.name)
        if tile_match:
            # If duplicate productions exist, lexical order keeps the newest timestamp.
            grouped[parse_date(path)][tile_match.group(0)] = max(path, grouped[parse_date(path)].get(tile_match.group(0), path))
    source_dir = CACHE_DIR / "ntl_source"
    source_dir.mkdir(parents=True, exist_ok=True)
    result = {}
    tasks = []
    for day, tiles in sorted(grouped.items()):
        path = source_dir / f"ntl_{day:%Y_%m_%d}.nc"
        result[day] = path
        if path.exists() and not overwrite:
            continue
        tasks.append((day, sorted(tiles.values()), lat, lon, path))
    if tasks:
        logger.info("Building %d VIIRS source dates with %d workers", len(tasks), workers)
        with ProcessPoolExecutor(max_workers=workers) as executor:
            for index, _ in enumerate(executor.map(write_ntl_source, tasks, chunksize=1), 1):
                if index % 10 == 0 or index == len(tasks):
                    logger.info("VIIRS source dates %d/%d", index, len(tasks))
    return result


def load_nearest_ntl(
    day: date, sources: dict[date, Path], required_mask: np.ndarray,
    max_candidates: int = 30, source_values: dict[date, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ordered = sorted(sources, key=lambda source_day: (abs((source_day - day).days), source_day > day, source_day))
    result = distance = source_date = None
    initial = ordered if max_candidates <= 0 else ordered[:max_candidates]
    remaining = [] if max_candidates <= 0 else ordered[max_candidates:]
    for source_day in initial:
        if source_values is None:
            with xr.open_dataset(sources[source_day]) as ds:
                values = np.asarray(ds.VIIRS_NTL.values, dtype=np.float32)
        else:
            values = source_values[source_day]
        if result is None:
            result = np.full_like(values, np.nan)
            distance = np.full_like(values, np.nan)
            source_date = np.full_like(values, np.nan)
        fill = required_mask & ~np.isfinite(result) & np.isfinite(values)
        result[fill] = values[fill]
        distance[fill] = abs((source_day - day).days)
        source_date[fill] = (source_day - date(1970, 1, 1)).days
        if np.isfinite(result[required_mask]).all():
            break
    assert result is not None and distance is not None and source_date is not None
    # The initial bound is only a speed optimization. Continue farther in time
    # wherever local tile gaps remain, preserving exact nearest-valid filling.
    if np.isnan(result[required_mask]).any():
        for source_day in remaining:
            if source_values is None:
                with xr.open_dataset(sources[source_day]) as ds:
                    values = np.asarray(ds.VIIRS_NTL.values, dtype=np.float32)
            else:
                values = source_values[source_day]
            fill = required_mask & ~np.isfinite(result) & np.isfinite(values)
            result[fill] = values[fill]
            distance[fill] = abs((source_day - day).days)
            source_date[fill] = (source_day - date(1970, 1, 1)).days
            if np.isfinite(result[required_mask]).all():
                break
    return result, distance, source_date


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-ntl-source", action="store_true", help="Require existing per-source-date NTL caches")
    parser.add_argument("--ntl-max-candidates", type=int, default=30)
    parser.add_argument("--ntl-workers", type=int, default=8)
    args = parser.parse_args()
    ensure_directories()
    logger = setup_logging("preprocess_remote", CACHE_DIR.parent / "outputs/logs")
    lat, lon = target_grid()
    with xr.open_dataset(CACHE_DIR / "static_features.nc") as static:
        required_ntl = np.isfinite(static.landCover.values)

    ndvi_paths = list((DATA_DIR / "modis_ndvi/raw/MOD13C1_061").glob("*.hdf"))
    ndvi_files = newest_by_date(ndvi_paths)
    ndvi_cache: dict[date, np.ndarray] = {}
    logger.info("Reading %d unique MODIS composites", len(ndvi_files))
    for day, path in sorted(ndvi_files.items()):
        ndvi_cache[day] = read_ndvi(path, lat, lon)

    if args.skip_ntl_source:
        ntl_sources = {parse_cache_date(path): path for path in (CACHE_DIR / "ntl_source").glob("ntl_*.nc")}
    else:
        ntl_sources = build_ntl_sources(lat, lon, args.overwrite, args.ntl_workers, logger)
    if not ntl_sources:
        raise FileNotFoundError("No VIIRS source cache is available")
    logger.info("Loading %d VIIRS source grids into memory for temporal filling", len(ntl_sources))
    ntl_source_values = {}
    for day, path in sorted(ntl_sources.items()):
        with xr.open_dataset(path) as ds:
            ntl_source_values[day] = np.asarray(ds.VIIRS_NTL.values, dtype=np.float32)

    qa = {}
    for year in (2023, 2024):
        output = slow_cache(year)
        if output.exists() and not args.overwrite:
            logger.info("Slow cache exists, skipping: %s", output)
            continue
        days = [day for day in all_dates(START_DATE, END_DATE) if day.year == year]
        ndvi_daily, ntl_daily, distance_daily, source_date_daily = [], [], [], []
        for index, day in enumerate(days, 1):
            eligible = [source_day for source_day in ndvi_cache if source_day <= day]
            if not eligible:
                eligible = list(ndvi_cache)
            ndvi_daily.append(ndvi_cache[max(eligible)])
            ntl, distance, source_date = load_nearest_ntl(
                day, ntl_sources, required_ntl, args.ntl_max_candidates, ntl_source_values,
            )
            ntl_daily.append(ntl)
            distance_daily.append(distance)
            source_date_daily.append(source_date)
            if index % 10 == 0:
                logger.info("Slow features %d: %d/%d", year, index, len(days))
        time = np.asarray([np.datetime64(f"{day.isoformat()}T13:00:00", "ns") for day in days])
        ds = xr.Dataset(
            {
                "MODIS_NDVI": (("time", "lat", "lon"), np.stack(ndvi_daily)),
                "VIIRS_NTL": (("time", "lat", "lon"), np.stack(ntl_daily)),
                "ntl_fill_distance_days": (("time", "lat", "lon"), np.stack(distance_daily)),
                "ntl_source_date_days_since_1970": (("time", "lat", "lon"), np.stack(source_date_daily)),
            }, coords={"time": time, "lat": lat, "lon": lon},
            attrs={
                "NDVI_temporal_method": "latest composite whose start date is not later than target day",
                "NTL_temporal_method": "per-cell nearest valid source date; ties prefer past; no zero filling",
                "NTL_max_candidate_dates": args.ntl_max_candidates,
            },
        )
        ds.MODIS_NDVI.attrs.update(units="1")
        ds.VIIRS_NTL.attrs.update(units="nW cm-2 sr-1")
        ds.ntl_fill_distance_days.attrs.update(units="days")
        ds.ntl_source_date_days_since_1970.attrs.update(
            units="days since 1970-01-01", long_name="VIIRS source date used per target grid cell",
        )
        atomic_netcdf(ds, output)
        qa[str(year)] = {name: finite_summary(ds[name].values) for name in ds.data_vars}
        logger.info("Wrote slow cache: %s", output)
    write_json(CACHE_DIR / "remote_sensing_qa.json", qa)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
