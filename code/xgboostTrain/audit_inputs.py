#!/usr/bin/env python3
"""Audit every required input before expensive preprocessing or training."""
from __future__ import annotations

import argparse
import re
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np
import xarray as xr

from config import (
    CAMS_COLUMNS, DATA_DIR, END_DATE, ERA5_FIELDS, GRID_ATOL, METRIC_DIR,
    PROCESSED_DIR, START_DATE, all_dates, date_token, ensure_directories,
)
from utils import normalize_lat_lon, setup_logging, write_json


def truth_file(year: int, month: int) -> Path:
    product = "validated_reanalysis" if year == 2023 else "interim_reanalysis"
    return DATA_DIR / "cams/cams_europe_o3/cams_O3" / f"cams_europe_o3_{product}_{year}_{month:02d}_level0m_13UTC.nc"


def era_file(key: str, year: int, month: int) -> Path:
    folder, _ = ERA5_FIELDS[key]
    return DATA_DIR / "era5" / folder / "raw" / f"era5_{key}_europe_13utc_{year}_{month:02d}.nc"


def inspect_nc(path: Path) -> dict:
    with xr.open_dataset(path) as source:
        ds = normalize_lat_lon(source)
        return {
            "sizes": dict(ds.sizes),
            "variables": {name: {"dims": list(ds[name].dims), "units": str(ds[name].attrs.get("units", ""))} for name in ds.data_vars},
            "lat_range": [float(ds.lat.min()), float(ds.lat.max())],
            "lon_range": [float(ds.lon.min()), float(ds.lon.max())],
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-date", type=date.fromisoformat, default=START_DATE)
    parser.add_argument("--end-date", type=date.fromisoformat, default=END_DATE)
    args = parser.parse_args()
    ensure_directories()
    logger = setup_logging("audit_inputs", METRIC_DIR.parent / "logs")
    days = list(all_dates(args.start_date, args.end_date))
    expected_times = {np.datetime64(f"{day.isoformat()}T13:00:00", "ns") for day in days}
    errors: list[str] = []
    warnings: list[str] = []
    report: dict = {"date_range": [args.start_date, args.end_date], "expected_days": len(days), "inputs": {}}

    reference_lat = reference_lon = None
    for feature, (folder, variable, pattern) in CAMS_COLUMNS.items():
        paths = [folder / pattern.format(date=date_token(day)) for day in days]
        missing = [str(path) for path in paths if not path.is_file() or path.stat().st_size == 0]
        item = {"expected": len(paths), "present": len(paths) - len(missing), "missing": missing[:20], "variable": variable}
        if missing:
            errors.append(f"{feature}: missing {len(missing)} files")
        elif paths:
            item["sample"] = inspect_nc(paths[0])
            with xr.open_dataset(paths[0]) as raw:
                ds = normalize_lat_lon(raw)
                if variable not in ds:
                    errors.append(f"{feature}: variable {variable} absent")
                if reference_lat is None:
                    reference_lat, reference_lon = ds.lat.values, ds.lon.values
                elif not (np.allclose(ds.lat, reference_lat, atol=GRID_ATOL, rtol=0) and np.allclose(ds.lon, reference_lon, atol=GRID_ATOL, rtol=0)):
                    errors.append(f"{feature}: sample grid differs from O3 grid")
        report["inputs"][feature] = item

    truth_items = []
    truth_seen: set[np.datetime64] = set()
    for year in (2023, 2024):
        for month in range(1, 13):
            path = truth_file(year, month)
            if not path.is_file():
                errors.append(f"truth missing: {path}")
                continue
            with xr.open_dataset(path) as raw:
                ds = normalize_lat_lon(raw)
                if "o3" not in ds:
                    errors.append(f"truth variable o3 absent: {path}")
                units = str(ds.o3.attrs.get("units", ""))
                if units not in {"µg/m3", "μg/m3", "ug/m3", "ug m-3"}:
                    errors.append(f"truth unsupported units {units}: {path}")
                times = set(np.asarray(ds.time.values).astype("datetime64[ns]"))
                if any(str(t).split("T")[1][:2] != "13" for t in times):
                    errors.append(f"truth contains non-13UTC times: {path}")
                truth_seen.update(times)
                if reference_lat is not None and not (np.allclose(ds.lat, reference_lat, atol=GRID_ATOL, rtol=0) and np.allclose(ds.lon, reference_lon, atol=GRID_ATOL, rtol=0)):
                    errors.append(f"truth grid mismatch: {path}")
                truth_items.append({"path": str(path), "days": ds.sizes.get("time"), "units": units})
    missing_truth_times = sorted(expected_times - truth_seen)
    if missing_truth_times:
        errors.append(f"truth misses {len(missing_truth_times)} requested timestamps")
    report["inputs"]["truth"] = {"files": truth_items, "timestamps": len(truth_seen), "missing": [str(x) for x in missing_truth_times[:20]]}

    era_report = {}
    for key, (_, variable) in ERA5_FIELDS.items():
        files = []
        seen: set[np.datetime64] = set()
        for year in (2023, 2024):
            for month in range(1, 13):
                path = era_file(key, year, month)
                if not path.is_file():
                    errors.append(f"ERA5 {key} missing: {path}")
                    continue
                with xr.open_dataset(path) as raw:
                    ds = normalize_lat_lon(raw)
                    if variable not in ds:
                        errors.append(f"ERA5 {key}: {variable} absent in {path}")
                    seen.update(np.asarray(ds.time.values).astype("datetime64[ns]"))
                    files.append(str(path))
        missing = expected_times - seen
        if missing:
            errors.append(f"ERA5 {key} misses {len(missing)} requested timestamps")
        era_report[key] = {"files": len(files), "timestamps": len(seen), "variable": variable, "sample": inspect_nc(Path(files[0])) if files else None}
    report["inputs"]["ERA5"] = era_report

    asset_patterns = {
        "DEM": DATA_DIR / "static_dem_copernicus_glo30/raw",
        "WorldCover": DATA_DIR / "static_worldcover_esa2021/raw",
        "WorldPop": DATA_DIR / "worldpop_population/raw/global_1km",
        "MODIS_NDVI": DATA_DIR / "modis_ndvi/raw/MOD13C1_061",
        "VIIRS_NTL": DATA_DIR / "viirs_ntl/raw/VNP46A2_EuropeTiles",
    }
    report["inputs"]["raw_assets"] = {}
    for name, folder in asset_patterns.items():
        suffix = "*.h5" if name == "VIIRS_NTL" else ("*.hdf" if name == "MODIS_NDVI" else "*.tif")
        paths = list(folder.glob(suffix))
        report["inputs"]["raw_assets"][name] = {"folder": str(folder), "count": len(paths)}
        if not paths:
            errors.append(f"{name}: no input files in {folder}")

    ndvi_dates = Counter()
    for path in asset_patterns["MODIS_NDVI"].glob("*.hdf"):
        match = re.search(r"A(\d{7})", path.name)
        if match:
            ndvi_dates[match.group(1)] += 1
    if ndvi_dates and (min(ndvi_dates) > "2023001" or max(ndvi_dates) < "2024353"):
        errors.append("MODIS NDVI does not cover the requested period")
    duplicates = [key for key, count in ndvi_dates.items() if count > 1]
    if duplicates:
        warnings.append(f"MODIS NDVI has duplicate versions for {len(duplicates)} composite dates; newest production timestamp will be selected")

    ntl_dates = Counter()
    for path in asset_patterns["VIIRS_NTL"].glob("*.h5"):
        match = re.search(r"A(\d{7})", path.name)
        if match:
            ntl_dates[match.group(1)] += 1
    report["inputs"]["raw_assets"]["VIIRS_NTL"].update(unique_dates=len(ntl_dates), tile_count_distribution=dict(Counter(ntl_dates.values())))
    if len(ntl_dates) < len(days):
        warnings.append(f"VIIRS has only {len(ntl_dates)} unique source dates; nearest-date filling is required")

    report["warnings"] = warnings
    report["errors"] = errors
    report["status"] = "passed" if not errors else "failed"
    output = METRIC_DIR / "input_audit.json"
    write_json(output, report)
    for warning in warnings:
        logger.warning(warning)
    if errors:
        for error in errors:
            logger.error(error)
        logger.error("Input audit failed with %d errors; report=%s", len(errors), output)
        return 1
    logger.info("Input audit passed: days=%d; report=%s", len(days), output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
