#!/usr/bin/env python3
"""Audit the immutable baseline cache and experiment contract."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import xarray as xr

from common import feature_hash, read_splits, setup_logging, sha256_file, write_json
from config import (BASELINE_METADATA, BASELINE_SPLITS, CACHE_DIR, FEATURES, GRID_ATOL,
                    GRID_SHAPE, LAT_RANGE, LON_RANGE, METRIC_DIR, TARGET_NAME,
                    XGBOOST_PARAMS, month_cache, slow_cache)


def audit() -> dict:
    errors, warnings = [], []
    paths = [CACHE_DIR / "static_features.nc", BASELINE_SPLITS, BASELINE_METADATA]
    paths += [month_cache(y, m) for y in (2023, 2024) for m in range(1, 13)]
    paths += [slow_cache(y) for y in (2023, 2024)]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing: errors.append(f"Missing {len(missing)} baseline inputs")
    report = {"status": "failed", "read_only_inputs": [str(p) for p in paths], "missing": missing,
              "feature_order": FEATURES, "feature_order_sha256": feature_hash(FEATURES)}
    if missing:
        report["errors"] = errors; return report
    metadata = json.loads(BASELINE_METADATA.read_text(encoding="utf-8"))
    if len(FEATURES) != 33: errors.append(f"Expected 33 features, got {len(FEATURES)}")
    if metadata.get("feature_order") != FEATURES: errors.append("Feature order differs from baseline metadata")
    if metadata.get("feature_order_sha256") != feature_hash(FEATURES): errors.append("Feature hash differs from baseline metadata")
    if metadata.get("params") != XGBOOST_PARAMS: errors.append("Model parameters differ from baseline metadata")
    if metadata.get("best_iteration") != 2999: errors.append("Baseline best_iteration is not 2999")
    with xr.open_dataset(CACHE_DIR / "static_features.nc") as static, xr.open_dataset(month_cache(2023, 1)) as dynamic:
        lat, lon = np.asarray(static.lat), np.asarray(static.lon)
        report["grid"] = {"shape": [lat.size, lon.size], "lat_range": [float(lat.min()), float(lat.max())], "lon_range": [float(lon.min()), float(lon.max())]}
        if (lat.size, lon.size) != GRID_SHAPE: errors.append("Grid shape is not 420x700")
        if not np.allclose([lat.min(), lat.max()], LAT_RANGE, atol=GRID_ATOL): errors.append("Latitude extent mismatch")
        if not np.allclose([lon.min(), lon.max()], LON_RANGE, atol=GRID_ATOL): errors.append("Longitude extent mismatch")
        if TARGET_NAME not in dynamic: errors.append(f"Target {TARGET_NAME} absent")
        target_units = str(dynamic[TARGET_NAME].attrs.get("units", "")) if TARGET_NAME in dynamic else ""
        tc_units = str(dynamic["CAMS_tc_o3"].attrs.get("units", "")) if "CAMS_tc_o3" in dynamic else ""
        report["units"] = {TARGET_NAME: target_units, "CAMS_tc_o3": tc_units}
        if target_units not in {"ug m-3", "µg m-3", "µg/m3", "ug/m3"}: errors.append(f"Unexpected target units: {target_units}")
        if tc_units != "DU": errors.append(f"CAMS_tc_o3 units are not DU: {tc_units}")
    splits = read_splits()
    report["split_days"] = {k: len(v) for k, v in splits.items()}
    report["provenance"] = {"splits_sha256": sha256_file(BASELINE_SPLITS), "metadata_sha256": sha256_file(BASELINE_METADATA)}
    report["baseline"] = {"best_iteration": metadata.get("best_iteration"), "params": metadata.get("params")}
    report["errors"], report["warnings"] = errors, warnings
    report["status"] = "passed" if not errors else "failed"
    return report


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    logger = setup_logging("audit_inputs")
    report = audit(); write_json(METRIC_DIR / "input_audit.json", report)
    for error in report["errors"]: logger.error(error)
    logger.info("Input audit %s", report["status"])
    return 0 if report["status"] == "passed" else 1

if __name__ == "__main__": raise SystemExit(main())
