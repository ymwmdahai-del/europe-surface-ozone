#!/usr/bin/env python3
"""Audit baseline features, fixed splits and real monitoring-site input."""
from __future__ import annotations

import json

import numpy as np
import xarray as xr

from common import feature_hash, read_splits, setup_logging, sha256_file, write_json
from config import (ACTUAL_NETWORK_SUMMARY, ACTUAL_SITE_CSV, BASELINE_METADATA, BASELINE_SPLITS, CACHE_DIR, FEATURES, GRID_ATOL,
                    GRID_SHAPE, LAT_RANGE, LON_RANGE, METRIC_DIR, MONITOR_PATH,
                    TARGET_NAME, month_cache, slow_cache)


def audit() -> dict:
    errors, warnings = [], []
    paths = [CACHE_DIR / "static_features.nc", BASELINE_SPLITS, BASELINE_METADATA, MONITOR_PATH,
             ACTUAL_SITE_CSV, ACTUAL_NETWORK_SUMMARY]
    paths += [month_cache(y, m) for y in (2023, 2024) for m in range(1, 13)]
    paths += [slow_cache(y) for y in (2023, 2024)]
    missing = [str(path) for path in paths if not path.is_file()]
    report = {"status": "failed", "read_only_inputs": [str(p) for p in paths], "missing": missing,
              "feature_order": FEATURES, "feature_order_sha256": feature_hash(FEATURES)}
    if missing:
        report["errors"] = [f"Missing {len(missing)} required inputs"]; report["warnings"] = warnings
        write_json(METRIC_DIR / "input_audit.json", report); return report
    metadata = json.loads(BASELINE_METADATA.read_text(encoding="utf-8"))
    if len(FEATURES) != 33: errors.append(f"Expected 33 features, got {len(FEATURES)}")
    if metadata.get("feature_order") != FEATURES: errors.append("Feature order differs from baseline metadata")
    if metadata.get("feature_order_sha256") != feature_hash(FEATURES): errors.append("Feature hash differs from baseline metadata")
    with xr.open_dataset(CACHE_DIR / "static_features.nc") as static, xr.open_dataset(month_cache(2023, 1)) as dynamic:
        lat, lon = np.asarray(static.lat), np.asarray(static.lon)
        report["grid"] = {"shape": [lat.size, lon.size], "lat_range": [float(lat.min()), float(lat.max())], "lon_range": [float(lon.min()), float(lon.max())]}
        if (lat.size, lon.size) != GRID_SHAPE: errors.append("Grid shape is not 420x700")
        if not np.allclose([lat.min(), lat.max()], LAT_RANGE, atol=GRID_ATOL): errors.append("Latitude extent mismatch")
        if not np.allclose([lon.min(), lon.max()], LON_RANGE, atol=GRID_ATOL): errors.append("Longitude extent mismatch")
        if TARGET_NAME not in dynamic: errors.append(f"Target {TARGET_NAME} absent")
    with xr.open_dataset(MONITOR_PATH) as monitor:
        required = {"time", "station", "O3", "station_code", "longitude", "latitude"}
        absent = required - set(monitor.variables)
        if absent: errors.append(f"Monitor schema missing {sorted(absent)}")
        elif monitor.O3.dims != ("station", "time"): errors.append(f"Monitor O3 dimensions are {monitor.O3.dims}")
        report["monitor"] = {"stations": int(monitor.sizes.get("station", 0)), "times": int(monitor.sizes.get("time", 0)), "sha256": sha256_file(MONITOR_PATH)}
    splits = read_splits(); report["split_days"] = {key: len(value) for key, value in splits.items()}
    report["provenance"] = {"splits_sha256": sha256_file(BASELINE_SPLITS), "metadata_sha256": sha256_file(BASELINE_METADATA)}
    report["errors"], report["warnings"] = errors, warnings; report["status"] = "passed" if not errors else "failed"
    write_json(METRIC_DIR / "input_audit.json", report); return report


def main() -> int:
    logger = setup_logging("audit_inputs"); report = audit()
    for error in report["errors"]: logger.error(error)
    logger.info("Input audit %s", report["status"]); return 0 if report["status"] == "passed" else 1


if __name__ == "__main__": raise SystemExit(main())
