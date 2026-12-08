#!/usr/bin/env python3
"""Shared utilities for logging, coordinates and atomic NetCDF writes."""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr


def setup_logging(name: str, log_dir: Path) -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    handlers = [logging.StreamHandler(sys.stdout), logging.FileHandler(log_dir / f"{name}_{datetime.now():%Y%m%d_%H%M%S}.log")]
    for handler in handlers:
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def normalize_lat_lon(obj: xr.Dataset | xr.DataArray) -> xr.Dataset | xr.DataArray:
    rename = {}
    if "latitude" in obj.coords:
        rename["latitude"] = "lat"
    if "longitude" in obj.coords:
        rename["longitude"] = "lon"
    if rename:
        obj = obj.rename(rename)
    if "lat" not in obj.coords or "lon" not in obj.coords:
        raise ValueError("Object has no latitude/longitude coordinates")
    if obj.lat.size > 1 and float(obj.lat[1] - obj.lat[0]) < 0:
        obj = obj.sortby("lat")
    if obj.lon.size > 1 and float(obj.lon[1] - obj.lon[0]) < 0:
        obj = obj.sortby("lon")
    return obj


def atomic_netcdf(ds: xr.Dataset, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.unlink(missing_ok=True)
    encoding = {
        name: {"zlib": True, "complevel": 4, "shuffle": True, "dtype": "float32", "_FillValue": np.float32(np.nan)}
        for name in ds.data_vars if np.issubdtype(ds[name].dtype, np.floating)
    }
    try:
        ds.to_netcdf(tmp, engine="netcdf4", encoding=encoding)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def finite_summary(values: np.ndarray) -> dict[str, float | int]:
    values = np.asarray(values)
    valid = np.isfinite(values)
    result: dict[str, float | int] = {"count": int(values.size), "valid": int(valid.sum()), "valid_fraction": float(valid.mean())}
    if valid.any():
        x = values[valid]
        result.update(min=float(x.min()), max=float(x.max()), mean=float(x.mean()))
    return result
