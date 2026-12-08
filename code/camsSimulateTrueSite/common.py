#!/usr/bin/env python3
"""Shared atomic I/O, provenance, split and metric helpers."""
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

from config import BASELINE_SPLITS, LOG_DIR, ensure_directories


def setup_logging(name: str) -> logging.Logger:
    ensure_directories()
    logger = logging.getLogger(name); logger.setLevel(logging.INFO); logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(LOG_DIR / f"{name}_{datetime.now():%Y%m%d_%H%M%S}.log")):
        handler.setFormatter(fmt); logger.addHandler(handler)
    return logger


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    rows = list(rows); fieldnames = fieldnames or (list(rows[0]) if rows else [])
    path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames); writer.writeheader(); writer.writerows(rows)
    os.replace(tmp, path)


def atomic_netcdf(ds: xr.Dataset, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_suffix(path.suffix + ".tmp"); tmp.unlink(missing_ok=True)
    encoding = {}
    for name, variable in ds.data_vars.items():
        if np.issubdtype(variable.dtype, np.floating):
            encoding[name] = {"zlib": True, "complevel": 4, "shuffle": True, "dtype": "float32", "_FillValue": np.float32(np.nan)}
        elif variable.dtype in (np.dtype("uint8"), np.dtype("int16"), np.dtype("int32")):
            encoding[name] = {"zlib": True, "complevel": 4, "shuffle": True}
    try:
        ds.to_netcdf(tmp, engine="netcdf4", encoding=encoding); os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def sha256_file(path: Path, block: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(block): digest.update(chunk)
    return digest.hexdigest()


def feature_hash(features: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(features).encode()).hexdigest()


def read_splits(path: Path = BASELINE_SPLITS) -> dict[str, list[date]]:
    result = {"train": [], "valid": [], "test": []}
    with path.open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream): result[row["split"]].append(date.fromisoformat(row["date"]))
    for values in result.values(): values.sort()
    if any(set(result[a]) & set(result[b]) for a, b in (("train", "valid"), ("train", "test"), ("valid", "test"))):
        raise ValueError("Baseline date splits overlap")
    return result


class StreamingMetrics:
    def __init__(self):
        self.n = 0; self.sum_y = self.sum_p = self.sum_y2 = self.sum_p2 = self.sum_yp = 0.0
        self.sse = self.sae = self.bias_sum = 0.0

    def update(self, y, prediction) -> None:
        y = np.asarray(y, dtype=np.float64); p = np.asarray(prediction, dtype=np.float64)
        if y.shape != p.shape: raise ValueError("Metric inputs have different shapes")
        residual = p - y; self.n += y.size
        self.sum_y += y.sum(); self.sum_p += p.sum(); self.sum_y2 += np.dot(y, y)
        self.sum_p2 += np.dot(p, p); self.sum_yp += np.dot(y, p)
        self.sse += np.dot(residual, residual); self.sae += np.abs(residual).sum(); self.bias_sum += residual.sum()

    def result(self) -> dict[str, float | int]:
        if not self.n: raise ValueError("No valid predictions")
        sst = self.sum_y2 - self.sum_y ** 2 / self.n
        covariance = self.sum_yp - self.sum_y * self.sum_p / self.n
        var_p = self.sum_p2 - self.sum_p ** 2 / self.n
        return {"N": self.n, "MAE": self.sae / self.n, "RMSE": float(np.sqrt(self.sse / self.n)),
                "bias": self.bias_sum / self.n, "R2": 1.0 - self.sse / sst if sst > 0 else float("nan"),
                "Pearson_r": float(covariance / np.sqrt(sst * var_p)) if sst > 0 and var_p > 0 else float("nan")}


def load_feature_store():
    from data_access import FeatureStore
    return FeatureStore
