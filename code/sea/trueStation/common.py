#!/usr/bin/env python3
"""Atomic I/O, hashes, metrics and baseline feature access for module 2."""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import xarray as xr

from config import BASELINE_SPLITS, LOG_DIR, PROJECT_DIR, ensure_directories


def setup_logging(name: str) -> logging.Logger:
    ensure_directories()
    logger = logging.getLogger(name); logger.setLevel(logging.INFO); logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(LOG_DIR / f"{name}_{datetime.now():%Y%m%d_%H%M%S}.log")):
        handler.setFormatter(formatter); logger.addHandler(handler)
    return logger


def _guard_output(path: Path) -> None:
    resolved = path.resolve()
    if PROJECT_DIR not in resolved.parents and resolved != PROJECT_DIR:
        raise RuntimeError(f"Refusing output outside trueStation: {resolved}")


def write_json(path: Path, value: Any) -> None:
    _guard_output(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str, allow_nan=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    _guard_output(path); rows = list(rows); fieldnames = fieldnames or (list(rows[0]) if rows else [])
    path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames); writer.writeheader(); writer.writerows(rows)
    os.replace(tmp, path)


def atomic_netcdf(ds: xr.Dataset, path: Path) -> None:
    _guard_output(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp"); tmp.unlink(missing_ok=True)
    encoding = {name: {"zlib": True, "complevel": 4, "shuffle": True} for name in ds.data_vars}
    try:
        ds.to_netcdf(tmp, engine="netcdf4", encoding=encoding); os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def sha256_file(path: Path, block: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(block): digest.update(chunk)
    return digest.hexdigest()


def hash_array(values: np.ndarray) -> str:
    array = np.ascontiguousarray(values)
    return hashlib.sha256(array.view(np.uint8)).hexdigest()


def feature_hash(features: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(features).encode()).hexdigest()


def read_splits() -> dict[str, list[date]]:
    result = {"train": [], "valid": [], "test": []}
    with BASELINE_SPLITS.open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream): result[row["split"]].append(date.fromisoformat(row["date"]))
    for values in result.values(): values.sort()
    if any(set(result[a]) & set(result[b]) for a, b in (("train", "valid"), ("train", "test"), ("valid", "test"))):
        raise ValueError("Baseline date splits overlap")
    return result


def load_feature_store():
    from data_access import FeatureStore
    return FeatureStore


class StreamingMetrics:
    def __init__(self):
        self.n = 0; self.sum_y = self.sum_p = self.sum_y2 = self.sum_p2 = self.sum_yp = 0.0
        self.sse = self.sae = self.bias_sum = 0.0

    def update(self, truth, prediction) -> None:
        y = np.asarray(truth, np.float64); p = np.asarray(prediction, np.float64)
        valid = np.isfinite(y) & np.isfinite(p); y, p = y[valid], p[valid]
        if not y.size: return
        residual = p - y; self.n += y.size
        self.sum_y += y.sum(); self.sum_p += p.sum(); self.sum_y2 += np.dot(y, y)
        self.sum_p2 += np.dot(p, p); self.sum_yp += np.dot(y, p)
        self.sse += np.dot(residual, residual); self.sae += np.abs(residual).sum(); self.bias_sum += residual.sum()

    def result(self) -> dict[str, float | int]:
        if not self.n: return {key: float("nan") for key in ("MAE", "RMSE", "bias", "MSE", "R2", "Pearson_r", "calibration_slope", "calibration_intercept")} | {"N": 0}
        sst = self.sum_y2 - self.sum_y ** 2 / self.n; var_p = self.sum_p2 - self.sum_p ** 2 / self.n
        covariance = self.sum_yp - self.sum_y * self.sum_p / self.n
        slope = covariance / sst if sst > 0 else float("nan")
        return {"N": self.n, "MAE": self.sae / self.n, "RMSE": float(np.sqrt(self.sse / self.n)),
                "MSE": self.sse / self.n, "bias": self.bias_sum / self.n,
                "R2": 1 - self.sse / sst if sst > 0 else float("nan"),
                "Pearson_r": covariance / np.sqrt(sst * var_p) if sst > 0 and var_p > 0 else float("nan"),
                "calibration_slope": slope, "calibration_intercept": self.sum_p / self.n - slope * self.sum_y / self.n}
