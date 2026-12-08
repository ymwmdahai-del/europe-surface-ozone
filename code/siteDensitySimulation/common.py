#!/usr/bin/env python3
"""Shared I/O, provenance, date, scenario and metric helpers."""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import sys
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from config import BASELINE_SPLITS, LOG_DIR, N_DENSITIES, N_REPEATS, ensure_directories


def setup_logging(name: str) -> logging.Logger:
    ensure_directories()
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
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
    rows = list(rows)
    if fieldnames is None:
        fieldnames = list(rows[0]) if rows else []
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader(); writer.writerows(rows)
    os.replace(tmp, path)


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
        for row in csv.DictReader(stream):
            result[row["split"]].append(date.fromisoformat(row["date"]))
    for values in result.values(): values.sort()
    if any(set(result[a]) & set(result[b]) for a, b in (("train", "valid"), ("train", "test"), ("valid", "test"))):
        raise ValueError("Baseline date splits overlap")
    return result


def selected_design(mode: str, level_indices: list[int] | None = None, repeats: list[int] | None = None):
    from config import PILOT_DENSITY_INDICES, PILOT_REPEATS
    ds = list(PILOT_DENSITY_INDICES if mode == "pilot" else range(N_DENSITIES)) if level_indices is None else level_indices
    rs = list(PILOT_REPEATS if mode == "pilot" else range(N_REPEATS)) if repeats is None else repeats
    if not ds or any(x < 0 or x >= N_DENSITIES for x in ds): raise ValueError(f"spacing-level indices must be 0..{N_DENSITIES - 1}")
    if not rs or any(x < 0 or x >= N_REPEATS for x in rs): raise ValueError("repeat indices must be 0..2")
    return [(d, r) for r in rs for d in ds]


class StreamingMetrics:
    def __init__(self):
        self.n = 0; self.sum_y = 0.0; self.sum_y2 = 0.0; self.sse = 0.0; self.sae = 0.0; self.bias_sum = 0.0
    def update(self, y, prediction) -> None:
        y = np.asarray(y, dtype=np.float64); p = np.asarray(prediction, dtype=np.float64)
        if y.shape != p.shape: raise ValueError("metric inputs have different shapes")
        residual = p - y
        self.n += y.size; self.sum_y += y.sum(); self.sum_y2 += np.dot(y, y)
        self.sse += np.dot(residual, residual); self.sae += np.abs(residual).sum(); self.bias_sum += residual.sum()
    def result(self) -> dict[str, float | int]:
        if not self.n: raise ValueError("No valid predictions")
        sst = self.sum_y2 - self.sum_y ** 2 / self.n
        return {"N": self.n, "MAE": self.sae / self.n, "RMSE": float(np.sqrt(self.sse / self.n)),
                "R2": 1.0 - self.sse / sst if sst > 0 else float("nan"), "bias": self.bias_sum / self.n}


def load_feature_store():
    # config.py re-exports all names expected by the baseline module, so its
    # relative `from config` remains pinned to the read-only baseline paths.
    from data_access import FeatureStore
    return FeatureStore


def parse_int_list(value: str | None, one_based: bool = False) -> list[int] | None:
    if not value: return None
    result = [int(x.strip()) - int(one_based) for x in value.split(",") if x.strip()]
    return sorted(set(result))
