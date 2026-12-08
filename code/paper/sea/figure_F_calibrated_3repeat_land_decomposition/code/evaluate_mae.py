#!/usr/bin/env python3
"""Compute the calibrated 3-repeat land MAE curves and frozen original MAE curves."""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict

import numpy as np
import xarray as xr
from scipy.spatial import cKDTree
from xgboost import XGBRegressor

from common import load_feature_store, logger, read_splits, write_csv, write_json
from config import (BOOTSTRAP_REPLICATES, DISTANCE_EDGES_KM, DOMAIN_FILE, EARTH_RADIUS_KM,
                    METRIC_DIR, MODEL_DIR, NETWORK_DIR, PILOT_DAYS, PILOT_LEVELS,
                    PILOT_REPEATS, RANDOM_SEED, TRUE_STATION_DIR, scenario_id)
from train_models import design


def unit_sphere(lat, lon):
    lat, lon = np.deg2rad(lat), np.deg2rad(lon)
    cos_lat = np.cos(lat)
    return np.column_stack((cos_lat * np.cos(lon), cos_lat * np.sin(lon), np.sin(lat)))


def distances_to_sites(lat, lon, cells):
    yy, xx = np.meshgrid(lat, lon, indexing="ij")
    chord = cKDTree(unit_sphere(yy.ravel()[cells], xx.ravel()[cells])).query(unit_sphere(yy.ravel(), xx.ravel()), workers=-1)[0]
    return (2 * EARTH_RADIUS_KM * np.arcsin(np.clip(chord / 2, 0, 1))).astype(np.float32)


def scenario_output(mode, level, repeat):
    return METRIC_DIR / "scenarios" / mode / f"{scenario_id(level, repeat, mode)}.json"


def bootstrap(monthly, rng):
    values = np.asarray([value for value in monthly.values() if np.isfinite(value)], dtype=float)
    if not values.size:
        return np.nan, np.nan
    draws = rng.choice(values, size=(BOOTSTRAP_REPLICATES, values.size), replace=True).mean(axis=1)
    return tuple(float(x) for x in np.quantile(draws, [.025, .975]))


def original_curves(mode):
    """Calculate MAE of the original model once; these curves are frozen for recomposition."""
    output = METRIC_DIR / f"original_mae_curves_{mode}.csv"
    if output.exists():
        return list(__import__("csv").DictReader(output.open(encoding="utf-8")))
    model = XGBRegressor()
    model.load_model(TRUE_STATION_DIR / "outputs" / "models" / f"model_uk_0__full_{mode}.json")
    with xr.open_dataset(DOMAIN_FILE) as ds:
        lat, lon = np.asarray(ds.lat, float), np.asarray(ds.lon, float)
        land = np.asarray(ds.training_candidate_land, bool).ravel()
        ocean = np.asarray(ds.physical_ocean, bool).ravel()
    base_sites = np.load(TRUE_STATION_DIR / "cache" / "sites" / "layout_uk_0.npy")
    land[base_sites] = False
    distance = distances_to_sites(lat, lon, base_sites)
    edges = np.asarray(DISTANCE_EDGES_KM, float)
    bins = np.digitize(distance, edges[1:-1])
    days = read_splits()["test"]
    if mode == "pilot":
        days = days[:PILOT_DAYS]
    monthly = {domain: defaultdict(lambda: {"sum": np.zeros(len(edges) - 1), "n": np.zeros(len(edges) - 1, dtype=np.int64)}) for domain in ("land", "ocean")}
    with load_feature_store()() as store:
        for day in days:
            X, y, valid = store.matrix(day)
            prediction = np.full(y.shape, np.nan, np.float32)
            prediction[valid] = model.predict(X[valid])
            absolute_error = np.abs(prediction - y)
            month = f"{day.year:04d}-{day.month:02d}"
            for domain, mask in (("land", land), ("ocean", ocean)):
                selected = valid & mask & (distance < edges[-1])
                ids = bins[selected]
                monthly[domain][month]["sum"] += np.bincount(ids, weights=absolute_error[selected], minlength=len(edges) - 1)[:len(edges) - 1]
                monthly[domain][month]["n"] += np.bincount(ids, minlength=len(edges) - 1)[:len(edges) - 1]
    rng = np.random.default_rng(RANDOM_SEED + 8312)
    rows = []
    for b in range(len(edges) - 1):
        values = {}
        for domain in ("land", "ocean"):
            series = {month: x["sum"][b] / x["n"][b] for month, x in monthly[domain].items() if x["n"][b]}
            point = float(np.mean(list(series.values()))) if series else np.nan
            low, high = bootstrap(series, rng)
            values[domain] = (point, low, high, int(sum(x["n"][b] for x in monthly[domain].values())))
        rows.append({"bin": b, "distance_label_km": f"{edges[b]:g}-{edges[b+1]:g}", "lower_km": edges[b], "upper_km": edges[b+1],
                     "model_base_mae": values["land"][0] if b == 0 else rows[0]["model_base_mae"],
                     "model_base_mae_ci95_low": values["land"][1] if b == 0 else rows[0]["model_base_mae_ci95_low"],
                     "model_base_mae_ci95_high": values["land"][2] if b == 0 else rows[0]["model_base_mae_ci95_high"],
                     "ocean_mae": values["ocean"][0], "ocean_mae_ci95_low": values["ocean"][1], "ocean_mae_ci95_high": values["ocean"][2],
                     "land_N": values["land"][3], "ocean_N": values["ocean"][3]})
    write_csv(output, rows)
    return rows


def aggregate_random_land_mae(mode, selected):
    """Aggregate absolute errors from the already evaluated calibrated random networks."""
    results = [json.loads(scenario_output(mode, level, repeat).read_text()) for level, repeat in selected]
    edges = np.asarray(DISTANCE_EDGES_KM, float)
    rng = np.random.default_rng(RANDOM_SEED + 8802)
    rows = []
    for b in range(len(edges) - 1):
        relevant = [result for result in results if result["target_bin"] == b]
        scenario_monthly = []
        scenario_values = []
        for result in relevant:
            # Existing scenario files contain signed bias only; rerun prediction is required for MAE.
            raise RuntimeError("MAE scenario statistics must be generated with evaluate_random_land_mae().")
    return rows


def evaluate_random_land_mae(mode, selected, force=False):
    """Evaluate all calibrated random-network models using absolute residuals."""
    edges = np.asarray(DISTANCE_EDGES_KM, float)
    days = read_splits()["test"]
    if mode == "pilot":
        days = days[:PILOT_DAYS]
    with xr.open_dataset(DOMAIN_FILE) as ds:
        lat, lon = np.asarray(ds.lat, float), np.asarray(ds.lon, float)
        candidate_land = np.asarray(ds.training_candidate_land, bool).ravel()
    output_dir = METRIC_DIR / "mae_scenarios" / mode
    output_dir.mkdir(parents=True, exist_ok=True)
    for level, repeat in selected:
        out = output_dir / f"{scenario_id(level, repeat, mode)}.json"
        if out.exists() and not force:
            continue
        model_meta = json.loads((MODEL_DIR / scenario_id(level, repeat, mode) / "metadata.json").read_text())
        sites = np.load(NETWORK_DIR / f"repeat_{repeat + 1:02d}_sequence.npy")[:model_meta["site_count"]]
        evaluation = candidate_land.copy(); evaluation[sites] = False
        distance = distances_to_sites(lat, lon, sites)
        bins = np.digitize(distance, edges[1:-1])
        model = XGBRegressor(); model.load_model(MODEL_DIR / scenario_id(level, repeat, mode) / "model.json")
        monthly = defaultdict(lambda: {"sum": np.zeros(len(edges) - 1), "n": np.zeros(len(edges) - 1, dtype=np.int64)})
        started = time.time()
        with load_feature_store()() as store:
            for day in days:
                X, y, valid = store.matrix(day)
                selected_cells = valid & evaluation & (distance < edges[-1])
                prediction = model.predict(X[selected_cells])
                error = np.abs(prediction - y[selected_cells])
                ids = bins[selected_cells]
                month = f"{day.year:04d}-{day.month:02d}"
                monthly[month]["sum"] += np.bincount(ids, weights=error, minlength=len(edges) - 1)[:len(edges) - 1]
                monthly[month]["n"] += np.bincount(ids, minlength=len(edges) - 1)[:len(edges) - 1]
        bins_out = []
        for b in range(len(edges) - 1):
            bins_out.append({"bin": b, "lower_km": edges[b], "upper_km": edges[b+1],
                             "mae": float(sum(x["sum"][b] for x in monthly.values()) / sum(x["n"][b] for x in monthly.values())) if sum(x["n"][b] for x in monthly.values()) else np.nan,
                             "N": int(sum(x["n"][b] for x in monthly.values()))})
        month_rows = [{"month": month, "bin": b,
                       "mae": float(values["sum"][b] / values["n"][b]) if values["n"][b] else np.nan}
                      for month, values in monthly.items() for b in range(len(edges) - 1)]
        write_json(out, {"scenario_id": scenario_id(level, repeat, mode), "level": level, "repeat": repeat,
                         "target_bin": int(model_meta["target_bin"]), "site_count": int(model_meta["site_count"]),
                         "bins": bins_out, "monthly": month_rows, "seconds": time.time() - started})
        logger("evaluate_mae").info("Evaluated %s", scenario_id(level, repeat, mode))
    results = [json.loads((output_dir / f"{scenario_id(level, repeat, mode)}.json").read_text()) for level, repeat in selected]
    rng = np.random.default_rng(RANDOM_SEED + 8803)
    rows, boot_matrix = [], []
    for b in range(len(edges) - 1):
        relevant = [r for r in results if r["target_bin"] == b]
        points = [next(x for x in r["bins"] if x["bin"] == b) for r in relevant]
        points = [x for x in points if np.isfinite(x["mae"])]
        reps = []
        for _ in range(BOOTSTRAP_REPLICATES):
            sampled = rng.choice(relevant, len(relevant), replace=True)
            values = []
            for result in sampled:
                monthly = {x["month"]: x["mae"] for x in result["monthly"] if x["bin"] == b and np.isfinite(x["mae"])}
                if monthly:
                    months = list(monthly)
                    values.append(float(np.mean(rng.choice(list(monthly.values()), len(months), replace=True))))
            reps.append(float(np.mean(values)) if values else np.nan)
        reps = np.asarray(reps)
        finite = reps[np.isfinite(reps)]
        rows.append({"bin": b, "distance_label_km": f"{edges[b]:g}-{edges[b+1]:g}", "lower_km": edges[b], "upper_km": edges[b+1],
                     "land_mae": float(np.mean([x["mae"] for x in points])) if points else np.nan,
                     "land_mae_ci95_low": float(np.quantile(finite, .025)), "land_mae_ci95_high": float(np.quantile(finite, .975)),
                     "calibrated_site_count": relevant[0]["site_count"], "effective_scenarios": len(points), "total_scenarios": len(relevant),
                     "effective_repeats": len({r["repeat"] for r in relevant}), "N": int(sum(x["N"] for x in points)),
                     "common_support": len(points) == 3})
        boot_matrix.append(reps)
    write_csv(METRIC_DIR / f"random_land_mae_{mode}.csv", rows)
    np.save(METRIC_DIR / f"random_land_mae_bootstrap_{mode}.npy", np.asarray(boot_matrix), allow_pickle=False)
    write_json(METRIC_DIR / f"random_land_mae_summary_{mode}.json", {"mode": mode, "scenarios": len(results), "aggregation": "one calibrated density per bin; three random networks equally weighted", "uncertainty": "random-network x month stratified bootstrap", "rows": rows})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("pilot", "full"), default="pilot")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    selected = design(args.mode, PILOT_LEVELS if args.mode == "pilot" else None, PILOT_REPEATS if args.mode == "pilot" else None)
    original_curves(args.mode)
    evaluate_random_land_mae(args.mode, selected, args.force)


if __name__ == "__main__":
    main()
