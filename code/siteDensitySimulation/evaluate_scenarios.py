#!/usr/bin/env python3
"""Stream fixed test dates over all valid European land cells per model."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from xgboost import XGBRegressor

from common import StreamingMetrics, load_feature_store, parse_int_list, read_splits, selected_design, setup_logging, write_csv, write_json
from config import METRIC_DIR, MODEL_DIR, NETWORK_DIR, PILOT_DAYS_PER_SPLIT, scenario_id
from land_mask import build_mask
from train_scenarios import train_one


def network_row(density: int, repeat: int) -> dict:
    with (NETWORK_DIR / "density_manifest.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if int(row["density_index"]) == density + 1 and int(row["repeat"]) == repeat + 1:
                return {key: (int(value) if key in {"density_index", "repeat", "site_count"} else float(value)) for key, value in row.items()}
    raise KeyError((density, repeat))


def evaluate_one(mode: str, density: int, repeat: int, force: bool = False, days_limit: int | None = None) -> dict:
    sid = scenario_id(density, repeat, mode); output = METRIC_DIR / mode / f"{sid}.json"
    if output.exists() and not force: return json.loads(output.read_text(encoding="utf-8"))
    train_meta = train_one(mode, density, repeat); model = XGBRegressor(); model.load_model(MODEL_DIR / sid / "model.json")
    land = build_mask()["mask"].ravel(); days = read_splits()["test"]
    limit = days_limit if days_limit is not None else (PILOT_DAYS_PER_SPLIT if mode == "pilot" else None)
    if limit: days = days[:limit]
    metrics = StreamingMetrics(); started = time.time(); FeatureStore = load_feature_store()
    with FeatureStore() as store:
        for day in days:
            X, y, valid = store.matrix(day); keep = valid & land
            if keep.any(): metrics.update(y[keep], model.predict(X[keep]))
    result = {"scenario_id": sid, "mode": mode, "density_index": density + 1, "repeat": repeat + 1,
              **network_row(density, repeat), **metrics.result(), "test_days": len(days), "test_dates": [d.isoformat() for d in days],
              "evaluation_domain": "Natural Earth geographic-Europe land and FeatureStore valid", "target_units": "µg m-3",
              "train_samples": train_meta["samples"]["train"], "valid_samples": train_meta["samples"]["valid"],
              "training_seconds": train_meta["training_seconds"], "device": train_meta["device"], "evaluation_seconds": time.time() - started}
    write_json(output, result); return result


def daily_output_path(mode: str, density: int, repeat: int) -> Path:
    return METRIC_DIR / "daily" / mode / f"{scenario_id(density, repeat, mode)}.csv"


def evaluate_daily_one(mode: str, density: int, repeat: int, force: bool = False,
                       days_limit: int | None = None) -> list[dict]:
    """Export one MAE per test date from an existing model without retraining it."""
    sid = scenario_id(density, repeat, mode)
    output = daily_output_path(mode, density, repeat)
    if output.exists() and not force:
        with output.open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))
    model_path = MODEL_DIR / sid / "model.json"
    if not model_path.exists():
        raise FileNotFoundError(f"Existing model required for daily evaluation: {model_path}")
    model = XGBRegressor(); model.load_model(model_path)
    land = build_mask()["mask"].ravel(); days = read_splits()["test"]
    limit = days_limit if days_limit is not None else (PILOT_DAYS_PER_SPLIT if mode == "pilot" else None)
    if limit: days = days[:limit]
    network = network_row(density, repeat)
    rows = []
    FeatureStore = load_feature_store()
    with FeatureStore() as store:
        for day in days:
            X, y, valid = store.matrix(day); keep = valid & land
            if not keep.any():
                raise ValueError(f"No valid European land cells on {day.isoformat()}")
            metrics = StreamingMetrics(); metrics.update(y[keep], model.predict(X[keep]))
            result = metrics.result()
            rows.append({"scenario_id": sid, "mode": mode, "density_index": density + 1,
                         "repeat": repeat + 1, "date": day.isoformat(), **network,
                         "MAE": result["MAE"], "valid_cell_count": result["N"]})
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, rows)
    return rows


def collect_daily(mode: str) -> list[dict]:
    rows = []
    for path in sorted((METRIC_DIR / "daily" / mode).glob("*.csv")):
        with path.open(encoding="utf-8", newline="") as stream:
            rows.extend(csv.DictReader(stream))
    if rows:
        keys = {(row["density_index"], row["repeat"], row["date"]) for row in rows}
        if len(keys) != len(rows):
            raise ValueError("Daily metrics contain duplicate density/repeat/date records")
        write_csv(METRIC_DIR / f"scenario_daily_metrics_{mode}.csv", rows)
    return rows


def collect(mode: str) -> list[dict]:
    rows = []
    for path in sorted((METRIC_DIR / mode).glob("*.json")):
        rows.append(json.loads(path.read_text(encoding="utf-8")))
    if rows: write_csv(METRIC_DIR / f"scenario_metrics_{mode}.csv", rows)
    write_json(METRIC_DIR / f"scenario_metrics_{mode}.json", rows); return rows


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--mode", choices=("pilot", "full"), default="pilot"); p.add_argument("--levels", help="1-based station-spacing level list"); p.add_argument("--densities", help=argparse.SUPPRESS); p.add_argument("--repeats"); p.add_argument("--days", type=int); p.add_argument("--force", action="store_true"); p.add_argument("--daily-metrics", action="store_true", help="export per-test-date MAE from existing models only"); a = p.parse_args(); logger = setup_logging("evaluate_scenarios")
    if a.levels and a.densities: p.error("use only --levels")
    for d, r in selected_design(a.mode, parse_int_list(a.levels or a.densities, True), parse_int_list(a.repeats, True)):
        if a.daily_metrics:
            result = evaluate_daily_one(a.mode, d, r, a.force, a.days)
            logger.info("Exported %s daily MAE records for %s", len(result), scenario_id(d, r, a.mode))
        else:
            result = evaluate_one(a.mode, d, r, a.force, a.days); logger.info("%s MAE=%.4f N=%d", result["scenario_id"], result["MAE"], result["N"])
    if a.daily_metrics: collect_daily(a.mode)
    else: collect(a.mode)
    return 0
if __name__ == "__main__": raise SystemExit(main())
