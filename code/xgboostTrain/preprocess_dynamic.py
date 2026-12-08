#!/usr/bin/env python3
"""Create monthly CAMS-grid caches for CAMS columns, ERA5 and surface-O3 truth."""
from __future__ import annotations

import argparse
from calendar import monthrange
from datetime import date

import numpy as np
import xarray as xr

from audit_inputs import era_file, truth_file
from config import CAMS_COLUMNS, CACHE_DIR, ERA5_FIELDS, month_cache, date_token, ensure_directories
from preprocess_static import target_grid
from utils import atomic_netcdf, finite_summary, normalize_lat_lon, setup_logging, write_json


def read_cams_month(feature: str, year: int, month: int, lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    folder, variable, pattern = CAMS_COLUMNS[feature]
    values, top = [], []
    for day_number in range(1, monthrange(year, month)[1] + 1):
        day = date(year, month, day_number)
        path = folder / pattern.format(date=date_token(day))
        with xr.open_dataset(path) as raw:
            ds = normalize_lat_lon(raw)
            if not (np.allclose(ds.lat, lat, atol=1e-5, rtol=0) and np.allclose(ds.lon, lon, atol=1e-5, rtol=0)):
                raise ValueError(f"CAMS grid mismatch: {path}")
            values.append(np.asarray(ds[variable].isel(time=0).values, dtype=np.float32))
            if feature == "CAMS_tc_o3":
                top.append(np.asarray(ds.tropopause_height_agl.isel(time=0).values, dtype=np.float32))
    return np.stack(values), np.stack(top) if top else None


def preprocess_month(year: int, month: int, overwrite: bool, logger) -> dict:
    output = month_cache(year, month)
    if output.exists() and not overwrite:
        logger.info("Dynamic cache exists, skipping: %s", output)
        with xr.open_dataset(output) as ds:
            return {name: finite_summary(ds[name].values) for name in ds.data_vars}
    output.parent.mkdir(parents=True, exist_ok=True)
    lat, lon = target_grid()
    days = monthrange(year, month)[1]
    time = np.arange(
        np.datetime64(f"{year:04d}-{month:02d}-01T13:00:00"),
        np.datetime64(f"{year:04d}-{month:02d}-01T13:00:00") + np.timedelta64(days, "D"),
        np.timedelta64(1, "D"),
    ).astype("datetime64[ns]")
    data_vars: dict[str, tuple] = {}
    for feature in CAMS_COLUMNS:
        values, top = read_cams_month(feature, year, month, lat, lon)
        data_vars[feature] = (("time", "lat", "lon"), values)
        if top is not None:
            data_vars["tropopause_height_agl"] = (("time", "lat", "lon"), top)

    with xr.open_dataset(truth_file(year, month)) as raw:
        truth = normalize_lat_lon(raw).o3.sel(time=time)
        data_vars["CAMS_o3_sfc"] = (("time", "lat", "lon"), np.asarray(truth.values, dtype=np.float32))

    target_coords = {"lat": lat, "lon": lon}
    for key, (_, variable) in ERA5_FIELDS.items():
        with xr.open_dataset(era_file(key, year, month)) as raw:
            ds = normalize_lat_lon(raw)
            field = ds[variable].sel(time=time).interp(target_coords, method="linear")
            data_vars[key] = (("time", "lat", "lon"), np.asarray(field.values, dtype=np.float32))

    ds = xr.Dataset(data_vars, coords={"time": time, "lat": lat, "lon": lon})
    ds.attrs.update(title="Monthly dynamic predictors and CAMS 0 m O3 truth on CAMS Europe grid", temporal_resolution="daily at 13 UTC")
    for feature in CAMS_COLUMNS:
        ds[feature].attrs.update(units="DU")
    ds.CAMS_o3_sfc.attrs.update(units="ug m-3", long_name="CAMS surface ozone concentration at 0 m AGL (training truth)")
    ds.tropopause_height_agl.attrs.update(units="m")
    units = {"d2m": "K", "t2m": "K", "sp": "Pa", "ssrdc": "J m-2", "u10": "m s-1", "v10": "m s-1"}
    for name, unit in units.items():
        ds[name].attrs.update(units=unit)
    atomic_netcdf(ds, output)
    logger.info("Wrote dynamic cache: %s", output)
    return {name: finite_summary(ds[name].values) for name in ds.data_vars}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2023-01", help="First month YYYY-MM")
    parser.add_argument("--end", default="2024-12", help="Last month YYYY-MM")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    ensure_directories()
    logger = setup_logging("preprocess_dynamic", CACHE_DIR.parent / "outputs/logs")
    start = tuple(map(int, args.start.split("-")))
    end = tuple(map(int, args.end.split("-")))
    qa = {}
    year, month = start
    while (year, month) <= end:
        logger.info("Processing %04d-%02d", year, month)
        qa[f"{year:04d}-{month:02d}"] = preprocess_month(year, month, args.overwrite, logger)
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    write_json(CACHE_DIR / "dynamic_features_qa.json", qa)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
