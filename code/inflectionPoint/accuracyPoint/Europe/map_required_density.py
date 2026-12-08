#!/usr/bin/env python3
"""Map the site density required to reach the fitted European MAE breakpoint."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Iterable

import numpy as np
import xarray as xr

HERE = Path(__file__).resolve().parent
ACCURACY_DIR = HERE.parent
CODE_DIR = HERE.parents[2]
SITE_DIR = CODE_DIR / "siteDensitySimulation"
if str(SITE_DIR) not in sys.path:
    sys.path.insert(0, str(SITE_DIR))

from common import load_feature_store, read_splits, sha256_file  # noqa: E402
from config import FEATURES, GRID_SHAPE, MODEL_DIR, N_DENSITIES, N_REPEATS, scenario_id  # noqa: E402
from land_mask import build_mask, coordinate_edges  # noqa: E402

INFLECTION_PATH = ACCURACY_DIR / "accuracy_inflection_result.json"
DENSITY_PATH = SITE_DIR / "outputs/metrics/density_mae_summary_full.csv"
METRIC_DIR = SITE_DIR / "outputs/metrics/full"
CACHE_DIR = HERE / "cache"
LOG_DIR = HERE / "logs"
STATE_DIR = HERE / "state"
GRID_MAE_PATH = HERE / "grid_mae_by_density.nc"
REQUIRED_PATH = HERE / "required_site_density.nc"
SUMMARY_PATH = HERE / "required_density_summary.json"
RESULTS_PATH = HERE / "RESULTS.md"
FIGURE_STEM = HERE / "required_site_density_europe"
QA_RTOL = 2e-7


def setup_logging() -> logging.Logger:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("required_density")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_DIR / f"required_density_{datetime.now():%Y%m%d_%H%M%S}.log"),
    ):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def atomic_netcdf(ds: xr.Dataset, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.unlink(missing_ok=True)
    encoding = {}
    for name, variable in ds.data_vars.items():
        if np.issubdtype(variable.dtype, np.floating):
            encoding[name] = {"zlib": True, "complevel": 4, "shuffle": True, "dtype": "float32", "_FillValue": np.float32(np.nan)}
        elif variable.dtype == np.uint8:
            encoding[name] = {"zlib": True, "complevel": 4, "shuffle": True, "dtype": "uint8"}
    try:
        ds.to_netcdf(tmp, engine="netcdf4", encoding=encoding)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def read_density_table(path: Path = DENSITY_PATH) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != N_DENSITIES:
        raise ValueError(f"Expected {N_DENSITIES} density rows, found {len(rows)}")
    result = []
    for expected, row in enumerate(rows, 1):
        parsed = {
            "density_index": int(row["density_index"]),
            "site_count": int(row["site_count"]),
            "sites_per_10000_km2": float(row["sites_per_10000_km2"]),
            "n_repeats": int(row["n_repeats"]),
        }
        if parsed["density_index"] != expected or parsed["n_repeats"] != N_REPEATS:
            raise ValueError(f"Invalid density design at row {expected}: {parsed}")
        result.append(parsed)
    densities = np.array([row["sites_per_10000_km2"] for row in result])
    if np.any(~np.isfinite(densities)) or np.any(np.diff(densities) <= 0):
        raise ValueError("Density axis must be finite, positive, and strictly increasing")
    return result


def read_target(path: Path = INFLECTION_PATH) -> tuple[float, float]:
    result = json.loads(path.read_text(encoding="utf-8"))
    best = result["best_breakpoint"]
    target = float(best["breakpoint_fitted_mae"])
    center = float(best["sites_per_10000_km2"])
    if not np.isfinite(target) or target <= 0 or not np.isfinite(center) or center <= 0:
        raise ValueError("Invalid breakpoint target")
    return target, center


def _array_hash(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        values = np.ascontiguousarray(array)
        digest.update(str(values.dtype).encode())
        digest.update(str(values.shape).encode())
        digest.update(values.tobytes())
    return digest.hexdigest()


def validate_inputs() -> dict:
    rows = read_density_table()
    target, center = read_target()
    days = read_splits()["test"]
    if len(days) != 146:
        raise ValueError(f"Formal map requires exactly 146 fixed test dates, found {len(days)}")
    mask_data = build_mask()
    mask = np.asarray(mask_data["mask"], dtype=bool)
    lat = np.asarray(mask_data["lat"], dtype=np.float64)
    lon = np.asarray(mask_data["lon"], dtype=np.float64)
    if mask.shape != GRID_SHAPE or (lat.size, lon.size) != GRID_SHAPE:
        raise ValueError(f"Expected grid {GRID_SHAPE}, found {mask.shape}")
    if not (np.allclose(np.diff(lat), 0.1) and np.allclose(np.diff(lon), 0.1)):
        raise ValueError("Formal map requires a 0.1-degree regular grid")

    model_hashes: dict[str, str] = {}
    metric_hashes: dict[str, str] = {}
    expected_features = hashlib.sha256("\n".join(FEATURES).encode()).hexdigest()
    for density in range(N_DENSITIES):
        for repeat in range(N_REPEATS):
            sid = scenario_id(density, repeat, "full")
            model_path = MODEL_DIR / sid / "model.json"
            complete_path = MODEL_DIR / sid / "complete.json"
            metric_path = METRIC_DIR / f"{sid}.json"
            for path in (model_path, complete_path, metric_path):
                if not path.is_file():
                    raise FileNotFoundError(path)
            complete = json.loads(complete_path.read_text(encoding="utf-8"))
            metric = json.loads(metric_path.read_text(encoding="utf-8"))
            if complete.get("feature_order_sha256") != expected_features:
                raise ValueError(f"Feature order mismatch for {sid}")
            if int(metric.get("test_days", -1)) != len(days):
                raise ValueError(f"Test-day mismatch for {sid}")
            if metric.get("test_dates") != [day.isoformat() for day in days]:
                raise ValueError(f"Test-date sequence mismatch for {sid}")
            model_hashes[sid] = sha256_file(model_path)
            metric_hashes[sid] = sha256_file(metric_path)

    contract = {
        "version": 1,
        "target_mae": target,
        "breakpoint_density": center,
        "test_dates": [day.isoformat() for day in days],
        "density_table_sha256": sha256_file(DENSITY_PATH),
        "inflection_sha256": sha256_file(INFLECTION_PATH),
        "grid_and_mask_sha256": _array_hash(lat, lon, mask.astype(np.uint8)),
        "model_sha256": model_hashes,
        "metric_sha256": metric_hashes,
    }
    contract_hash = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    return {"rows": rows, "target": target, "center": center, "days": days,
            "mask_data": mask_data, "contract": contract, "contract_hash": contract_hash}


def cache_path(density_index: int, debug: bool = False) -> Path:
    folder = HERE / "debug" if debug else CACHE_DIR
    return folder / f"grid_mae_d{density_index:02d}.npz"


def _load_cache(path: Path, contract_hash: str, density_index: int) -> dict | None:
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as data:
        if str(data["contract_hash"].item()) != contract_hash or int(data["density_index"].item()) != density_index:
            raise ValueError(f"Stale or incompatible cache: {path}")
        return {name: np.array(data[name]) for name in data.files}


def _write_cache(path: Path, **values) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **values)
    os.replace(tmp, path)


def compute_density(
    density_zero_based: int,
    days: list,
    mask_data: dict,
    contract_hash: str,
    logger: logging.Logger,
    debug: bool = False,
    force: bool = False,
) -> Path:
    density_index = density_zero_based + 1
    output = cache_path(density_index, debug)
    if output.exists() and not force:
        _load_cache(output, contract_hash, density_index)
        logger.info("Density %02d cache valid; skipping", density_index)
        return output

    from xgboost import XGBRegressor

    models = []
    metric_records = []
    for repeat in range(N_REPEATS):
        sid = scenario_id(density_zero_based, repeat, "full")
        model = XGBRegressor()
        model.load_model(MODEL_DIR / sid / "model.json")
        models.append(model)
        metric_records.append(json.loads((METRIC_DIR / f"{sid}.json").read_text(encoding="utf-8")))

    mask = np.asarray(mask_data["mask"], dtype=bool).ravel()
    shape = np.asarray(mask_data["mask"]).shape
    absolute_error_sum = np.zeros((N_REPEATS, mask.size), dtype=np.float64)
    valid_count = np.zeros(mask.size, dtype=np.uint16)
    scalar_sae = np.zeros(N_REPEATS, dtype=np.float64)
    scalar_n = np.zeros(N_REPEATS, dtype=np.int64)
    FeatureStore = load_feature_store()
    started = time.time()
    with FeatureStore() as store:
        if not (np.array_equal(np.asarray(store.lat), np.asarray(mask_data["lat"])) and
                np.array_equal(np.asarray(store.lon), np.asarray(mask_data["lon"]))):
            raise ValueError("FeatureStore coordinates do not match the European mask")
        for day_number, day in enumerate(days, 1):
            X, y, valid = store.matrix(day)
            keep = np.asarray(valid, dtype=bool) & mask
            positions = np.flatnonzero(keep)
            if positions.size:
                truth = np.asarray(y[keep], dtype=np.float64)
                valid_count[positions] += 1
                for repeat, model in enumerate(models):
                    prediction = np.asarray(model.predict(X[keep]), dtype=np.float64)
                    errors = np.abs(prediction - truth)
                    absolute_error_sum[repeat, positions] += errors
                    scalar_sae[repeat] += errors.sum(dtype=np.float64)
                    scalar_n[repeat] += errors.size
            if day_number % 10 == 0 or day_number == len(days):
                logger.info("Density %02d days %d/%d elapsed %.1f min", density_index, day_number, len(days), (time.time() - started) / 60)

    grid_mae = np.divide(
        absolute_error_sum,
        valid_count[None, :],
        out=np.full_like(absolute_error_sum, np.nan),
        where=valid_count[None, :] > 0,
    ).reshape((N_REPEATS,) + shape)
    calculated_mae = scalar_sae / scalar_n
    expected_mae = np.array([float(record["MAE"]) for record in metric_records])
    expected_n = np.array([int(record["N"]) for record in metric_records])
    reconstructed_mae = absolute_error_sum.sum(axis=1) / valid_count.sum(dtype=np.int64)
    if not np.allclose(calculated_mae, reconstructed_mae, rtol=0, atol=1e-12):
        raise RuntimeError(f"Grid-to-global MAE reconstruction failed for density {density_index}")
    if not debug and (not np.array_equal(scalar_n, expected_n) or
                      not np.allclose(calculated_mae, expected_mae, rtol=QA_RTOL, atol=1e-9)):
        raise RuntimeError(
            f"Formal metric QA failed for density {density_index}: calculated={calculated_mae}, "
            f"expected={expected_mae}, N={scalar_n}, expected_N={expected_n}"
        )
    # All repeats share the same FeatureStore validity mask, so ordinary
    # aggregation preserves outside-domain NaNs without empty-slice warnings.
    repeat_mean = np.mean(grid_mae, axis=0)
    repeat_sd = np.std(grid_mae, axis=0, ddof=1)
    _write_cache(
        output,
        density_index=np.int16(density_index),
        contract_hash=np.array(contract_hash),
        test_days=np.int16(len(days)),
        grid_mae=grid_mae.astype(np.float32),
        grid_mae_mean=repeat_mean.astype(np.float32),
        grid_mae_sd=repeat_sd.astype(np.float32),
        valid_test_days=valid_count.reshape(shape),
        calculated_global_mae=calculated_mae,
        expected_global_mae=expected_mae if not debug else np.full(N_REPEATS, np.nan),
        global_n=scalar_n,
    )
    logger.info("Density %02d complete: repeat MAE %s", density_index, np.array2string(calculated_mae, precision=6))
    return output


def decreasing_isotonic(curve: np.ndarray) -> np.ndarray:
    """Equal-weight decreasing isotonic fit for one finite curve."""
    values = np.asarray(curve, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Isotonic input must be a non-empty finite 1-D curve")
    means: list[float] = []
    weights: list[int] = []
    starts: list[int] = []
    for index, value in enumerate(values):
        means.append(float(value)); weights.append(1); starts.append(index)
        while len(means) >= 2 and means[-2] < means[-1]:
            weight = weights[-2] + weights[-1]
            mean = (means[-2] * weights[-2] + means[-1] * weights[-1]) / weight
            means[-2:] = [mean]; weights[-2:] = [weight]; starts[-2:] = [starts[-2]]
    fitted = np.empty_like(values)
    for block, start in enumerate(starts):
        end = starts[block + 1] if block + 1 < len(starts) else values.size
        fitted[start:end] = means[block]
    return fitted


def required_density(
    densities: np.ndarray,
    mae_by_density: np.ndarray,
    target_mae: float,
) -> dict[str, np.ndarray]:
    """Invert per-cell MAE curves after decreasing isotonic regression."""
    densities = np.asarray(densities, dtype=np.float64)
    curves = np.asarray(mae_by_density, dtype=np.float64)
    if curves.ndim < 2 or curves.shape[0] != densities.size:
        raise ValueError("MAE input must have density as its first dimension")
    if np.any(~np.isfinite(densities)) or np.any(densities <= 0) or np.any(np.diff(densities) <= 0):
        raise ValueError("Densities must be finite, positive, and increasing")
    spatial_shape = curves.shape[1:]
    flat = curves.reshape(densities.size, -1)
    fitted = np.full_like(flat, np.nan)
    required = np.full(flat.shape[1], np.nan, dtype=np.float64)
    crossing = np.zeros(flat.shape[1], dtype=np.uint8)
    minimum_reached = np.zeros(flat.shape[1], dtype=np.uint8)
    unreachable = np.zeros(flat.shape[1], dtype=np.uint8)
    log_density = np.log10(densities)
    for cell in range(flat.shape[1]):
        curve = flat[:, cell]
        if not np.isfinite(curve).all():
            continue
        smooth = decreasing_isotonic(curve)
        fitted[:, cell] = smooth
        if smooth[0] <= target_mae:
            required[cell] = densities[0]
            crossing[cell] = 1
            minimum_reached[cell] = 1
        elif smooth[-1] > target_mae:
            required[cell] = densities[-1]
            unreachable[cell] = 1
        else:
            current = int(np.flatnonzero(smooth <= target_mae)[0])
            previous = current - 1
            fraction = (target_mae - smooth[previous]) / (smooth[current] - smooth[previous])
            required[cell] = 10.0 ** (log_density[previous] + fraction * (log_density[current] - log_density[previous]))
            crossing[cell] = current + 1
    return {
        "required_density": required.reshape(spatial_shape),
        "fitted_mae": fitted.reshape((densities.size,) + spatial_shape),
        "crossing_density_index": crossing.reshape(spatial_shape),
        "minimum_density_reached": minimum_reached.reshape(spatial_shape),
        "unreachable": unreachable.reshape(spatial_shape),
    }


def load_compatible_legacy_grid(rows: list[dict], contract: dict, logger: logging.Logger) -> dict[int, dict]:
    """Read validated leading density levels from an older aggregate file.

    Adding density levels changes the aggregate contract hash, but it does not
    change the models, dates, grid, or density design of the existing leading
    levels.  Reuse is allowed only after reconstructing every repeat's global
    MAE and sample count and matching the immutable formal metric files.
    """
    if not GRID_MAE_PATH.exists():
        return {}
    with xr.open_dataset(GRID_MAE_PATH) as source:
        available = int(source.sizes.get("density", 0))
        reusable = min(available, len(rows))
        required = {"grid_mae", "grid_mae_mean", "grid_mae_repeat_sd", "valid_test_days",
                    "site_count", "sites_per_10000_km2"}
        if reusable == 0 or not required.issubset(source.variables):
            return {}
        if int(source.attrs.get("test_days", -1)) != len(contract["days"]):
            return {}
        for name in ("lat", "lon"):
            if not np.array_equal(np.asarray(source[name]), np.asarray(contract["mask_data"][name])):
                return {}
        saved_counts = np.asarray(source.site_count.values[:reusable])
        saved_densities = np.asarray(source.sites_per_10000_km2.values[:reusable])
        expected_counts = np.array([row["site_count"] for row in rows[:reusable]])
        expected_densities = np.array([row["sites_per_10000_km2"] for row in rows[:reusable]])
        if not (np.array_equal(saved_counts, expected_counts) and
                np.allclose(saved_densities, expected_densities, rtol=0, atol=0)):
            return {}

        result: dict[int, dict] = {}
        for density_index in range(1, reusable + 1):
            grid_mae = np.asarray(source.grid_mae.isel(density=density_index - 1).values, dtype=np.float32)
            valid_days = np.asarray(source.valid_test_days.isel(density=density_index - 1).values)
            global_n = int(valid_days.sum(dtype=np.int64))
            reconstructed = np.nansum(
                np.asarray(grid_mae, dtype=np.float64) * valid_days[None, :, :], axis=(1, 2)
            ) / global_n
            expected_mae = []
            expected_n = []
            for repeat in range(N_REPEATS):
                sid = scenario_id(density_index - 1, repeat, "full")
                metric = json.loads((METRIC_DIR / f"{sid}.json").read_text(encoding="utf-8"))
                expected_mae.append(float(metric["MAE"]))
                expected_n.append(int(metric["N"]))
            if (not np.allclose(reconstructed, expected_mae, rtol=QA_RTOL, atol=1e-9) or
                    any(item != global_n for item in expected_n)):
                raise RuntimeError(f"Legacy grid QA failed for density {density_index}")
            result[density_index] = {
                "grid_mae": grid_mae,
                "grid_mae_mean": np.asarray(source.grid_mae_mean.isel(density=density_index - 1).values, dtype=np.float32),
                "grid_mae_sd": np.asarray(source.grid_mae_repeat_sd.isel(density=density_index - 1).values, dtype=np.float32),
                "valid_test_days": valid_days,
            }
    logger.info("Reused %d legacy density levels after formal metric QA", len(result))
    return result


def write_grid_mae(contract: dict, logger: logging.Logger) -> xr.Dataset:
    rows = contract["rows"]
    legacy = load_compatible_legacy_grid(rows, contract, logger)
    caches = []
    for index in range(1, N_DENSITIES + 1):
        try:
            item = _load_cache(cache_path(index), contract["contract_hash"], index)
        except ValueError:
            item = None
        caches.append(item if item is not None else legacy.get(index))
    if any(item is None for item in caches):
        missing = [index for index, item in enumerate(caches, 1) if item is None]
        raise FileNotFoundError(f"Missing formal density caches: {missing}")
    mask_data = contract["mask_data"]
    repeat_mae = np.stack([item["grid_mae"] for item in caches])
    mean_mae = np.stack([item["grid_mae_mean"] for item in caches])
    sd_mae = np.stack([item["grid_mae_sd"] for item in caches])
    counts = np.stack([item["valid_test_days"] for item in caches])
    ds = xr.Dataset(
        {
            "grid_mae": (("density", "repeat", "lat", "lon"), repeat_mae),
            "grid_mae_mean": (("density", "lat", "lon"), mean_mae),
            "grid_mae_repeat_sd": (("density", "lat", "lon"), sd_mae),
            "valid_test_days": (("density", "lat", "lon"), counts),
            "europe_land": (("lat", "lon"), np.asarray(mask_data["mask"], dtype=np.uint8)),
            "cell_area_km2": (("lat", "lon"), np.asarray(mask_data["area_km2"], dtype=np.float32)),
        },
        coords={
            "density": np.arange(1, N_DENSITIES + 1, dtype=np.int16),
            "repeat": np.arange(1, N_REPEATS + 1, dtype=np.int8),
            "lat": mask_data["lat"], "lon": mask_data["lon"],
            "site_count": ("density", [row["site_count"] for row in rows]),
            "sites_per_10000_km2": ("density", [row["sites_per_10000_km2"] for row in rows]),
        },
    )
    for name in ("grid_mae", "grid_mae_mean", "grid_mae_repeat_sd"):
        ds[name].attrs["units"] = "µg m-3"
    ds.valid_test_days.attrs.update(long_name="valid independent test dates per cell")
    ds.cell_area_km2.attrs["units"] = "km2"
    ds.sites_per_10000_km2.attrs["units"] = "sites per 10,000 km2"
    ds.attrs.update(
        title="Per-grid-cell independent-test MAE for simulated European site densities",
        test_days=len(contract["days"]), target_mae=contract["target"],
        target_units="µg m-3", repeat_aggregation="arithmetic mean of three per-cell temporal MAEs",
        spatial_domain="Natural Earth CONTINENT == Europe country land and FeatureStore valid",
        contract_sha256=contract["contract_hash"], created_utc=datetime.utcnow().isoformat() + "Z",
    )
    atomic_netcdf(ds, GRID_MAE_PATH)
    logger.info("Wrote %s", GRID_MAE_PATH)
    return ds


def weighted_quantile(values: np.ndarray, weights: np.ndarray, quantiles: Iterable[float]) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not valid.any():
        return np.full(len(list(quantiles)), np.nan)
    order = np.argsort(values[valid])
    x, w = values[valid][order], weights[valid][order]
    cumulative = np.cumsum(w) - 0.5 * w
    cumulative /= w.sum()
    return np.interp(np.asarray(list(quantiles)), cumulative, x)


def derive_outputs(contract: dict, logger: logging.Logger) -> tuple[xr.Dataset, dict]:
    if GRID_MAE_PATH.exists():
        with xr.open_dataset(GRID_MAE_PATH) as source:
            current = source.attrs.get("contract_sha256") == contract["contract_hash"]
            mean_mae = np.asarray(source.grid_mae_mean.values, dtype=np.float64) if current else None
        if not current:
            logger.info("Rebuilding aggregate file for the current 44-level contract")
            source = write_grid_mae(contract, logger)
            mean_mae = np.asarray(source.grid_mae_mean.values, dtype=np.float64)
    else:
        source = write_grid_mae(contract, logger)
        mean_mae = np.asarray(source.grid_mae_mean.values, dtype=np.float64)
    rows = contract["rows"]
    densities = np.array([row["sites_per_10000_km2"] for row in rows], dtype=np.float64)
    result = required_density(densities, mean_mae, contract["target"])
    mask_data = contract["mask_data"]
    land = np.asarray(mask_data["mask"], dtype=bool)
    valid = land & np.isfinite(result["required_density"])
    unreachable = valid & result["unreachable"].astype(bool)
    minimum = valid & result["minimum_density_reached"].astype(bool)
    reachable = valid & ~unreachable
    required = np.where(valid, result["required_density"], np.nan).astype(np.float32)
    log_required = np.log10(required)
    crossing = np.where(valid, result["crossing_density_index"], 0).astype(np.uint8)

    ds = xr.Dataset(
        {
            "required_site_density": (("lat", "lon"), required),
            "log10_required_site_density": (("lat", "lon"), log_required.astype(np.float32)),
            "unreachable_within_tested_range": (("lat", "lon"), unreachable.astype(np.uint8)),
            "minimum_density_already_reaches_target": (("lat", "lon"), minimum.astype(np.uint8)),
            "crossing_density_index": (("lat", "lon"), crossing),
            "mae_at_maximum_density": (("lat", "lon"), np.where(land, mean_mae[-1], np.nan).astype(np.float32)),
            "europe_land": (("lat", "lon"), land.astype(np.uint8)),
            "valid_for_inversion": (("lat", "lon"), valid.astype(np.uint8)),
            "cell_area_km2": (("lat", "lon"), np.asarray(mask_data["area_km2"], dtype=np.float32)),
        },
        coords={"lat": mask_data["lat"], "lon": mask_data["lon"]},
    )
    ds.required_site_density.attrs.update(units="sites per 10,000 km2", long_name="minimum site density required to reach target MAE after decreasing isotonic regression")
    ds.log10_required_site_density.attrs["units"] = "log10(sites per 10,000 km2)"
    ds.mae_at_maximum_density.attrs["units"] = "µg m-3"
    for name in ("unreachable_within_tested_range", "minimum_density_already_reaches_target", "valid_for_inversion"):
        ds[name].attrs.update(flag_values=np.array([0, 1], dtype=np.uint8), flag_meanings="false true")
    ds.crossing_density_index.attrs.update(long_name="first density index at or below target after isotonic fit; 0 means invalid or unreachable")
    ds.attrs.update(
        title="European grid-cell site density required to reach the fitted MAE breakpoint",
        target_mae=contract["target"], target_units="µg m-3",
        breakpoint_density=contract["center"], density_units="sites per 10,000 km2",
        minimum_tested_density=densities[0], maximum_tested_density=densities[-1],
        method="three-repeat mean per-cell test MAE; equal-weight decreasing isotonic regression; linear threshold interpolation in log10 density",
        unreachable_definition="target is not reached at the maximum density within the tested range; no extrapolation",
        test_days=len(contract["days"]), grid_resolution_degrees=0.1,
        contract_sha256=contract["contract_hash"], created_utc=datetime.utcnow().isoformat() + "Z",
    )
    atomic_netcdf(ds, REQUIRED_PATH)

    quantiles = [0.05, 0.25, 0.5, 0.75, 0.95]
    reachable_values = required[reachable]
    areas = np.asarray(mask_data["area_km2"], dtype=np.float64)
    area_values = areas[reachable]
    summary = {
        "target_mae": contract["target"], "target_units": "µg m-3",
        "breakpoint_density": contract["center"], "density_units": "sites per 10,000 km2",
        "minimum_tested_density": float(densities[0]), "maximum_tested_density": float(densities[-1]),
        "density_levels": [int(row["density_index"]) for row in rows],
        "grid": {"shape": list(land.shape), "resolution_degrees": 0.1},
        "cells": {
            "europe_land": int(land.sum()), "valid": int(valid.sum()), "invalid": int((land & ~valid).sum()),
            "minimum_density_already_reaches_target": int(minimum.sum()),
            "reachable_within_tested_range": int(reachable.sum()), "unreachable_within_tested_range": int(unreachable.sum()),
            "minimum_density_fraction_of_valid": float(minimum.sum() / valid.sum()) if valid.any() else None,
            "reachable_fraction_of_valid": float(reachable.sum() / valid.sum()) if valid.any() else None,
            "unreachable_fraction_of_valid": float(unreachable.sum() / valid.sum()) if valid.any() else None,
        },
        "reachable_density_quantiles": {str(q): float(value) for q, value in zip(quantiles, np.quantile(reachable_values, quantiles))} if reachable_values.size else {},
        "reachable_density_area_weighted_quantiles": {str(q): float(value) for q, value in zip(quantiles, weighted_quantile(reachable_values, area_values, quantiles))} if reachable_values.size else {},
        "method": ds.attrs["method"], "contract_sha256": contract["contract_hash"],
        "outputs": {"grid_mae": str(GRID_MAE_PATH), "required_density": str(REQUIRED_PATH),
                    "png": str(FIGURE_STEM.with_suffix(".png")), "pdf": str(FIGURE_STEM.with_suffix(".pdf"))},
    }
    atomic_json(SUMMARY_PATH, summary)
    write_results(summary)
    plot_map(ds, contract["center"])
    logger.info("Wrote derived NetCDF, summary, report, PNG, and PDF")
    return ds, summary


def plot_map(ds: xr.Dataset, breakpoint_density: float) -> None:
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    from matplotlib.colors import ListedColormap, TwoSlopeNorm
    from matplotlib.patches import Patch
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    minimum = float(ds.attrs["minimum_tested_density"])
    maximum = float(ds.attrs["maximum_tested_density"])
    norm = TwoSlopeNorm(vmin=np.log10(minimum), vcenter=np.log10(breakpoint_density), vmax=np.log10(maximum))
    if not np.isclose(norm(np.log10(breakpoint_density)), 0.5, rtol=0, atol=1e-12):
        raise RuntimeError("Color normalization does not center the breakpoint density")
    field = np.asarray(ds.log10_required_site_density.values)
    unreachable = np.asarray(ds.unreachable_within_tested_range.values, dtype=bool)
    reachable_field = np.ma.masked_where(unreachable | ~np.isfinite(field), field)
    unreachable_color = "#5a0000"
    projection = ccrs.PlateCarree()
    fig, ax = plt.subplots(figsize=(12.5, 8.2), subplot_kw={"projection": projection})
    # RdYlGn_r maps low density to green and high density to red. TwoSlopeNorm
    # guarantees that its exact middle (yellow) is the breakpoint density.
    mesh = ax.pcolormesh(ds.lon, ds.lat, reachable_field, shading="auto", cmap="RdYlGn_r", norm=norm, transform=projection)
    if unreachable.any():
        unreachable_field = np.ma.masked_where(~unreachable, np.ones(unreachable.shape))
        ax.pcolormesh(ds.lon, ds.lat, unreachable_field, shading="auto",
                      cmap=ListedColormap([unreachable_color]), vmin=0, vmax=1, transform=projection)
        ax.legend(handles=[Patch(facecolor=unreachable_color, edgecolor="0.25",
                                 label="Target not reached within tested range")],
                  loc="lower left", frameon=True, framealpha=0.95, fontsize=9)
    ax.add_feature(cfeature.BORDERS.with_scale("110m"), linewidth=0.45, edgecolor="0.25")
    ax.coastlines(resolution="110m", linewidth=0.65)
    ax.set_extent([float(ds.lon.min()) - 0.05, float(ds.lon.max()) + 0.05,
                   float(ds.lat.min()) - 0.05, float(ds.lat.max()) + 0.05], crs=projection)
    gridlines = ax.gridlines(draw_labels=True, linewidth=0.25, color="0.5", alpha=0.5, linestyle=":")
    gridlines.top_labels = False; gridlines.right_labels = False
    target_mae = float(ds.attrs["target_mae"])
    ax.set_title(f"European site density required to reach MAE {target_mae:.6f} µg m⁻³", fontsize=14, pad=12)
    ticks = np.unique(np.r_[np.log10([minimum, 0.1, breakpoint_density, 1.0, 10.0, maximum])])
    colorbar = fig.colorbar(mesh, ax=ax, pad=0.025, shrink=0.88, ticks=ticks)
    colorbar.ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda value, _: f"{10 ** value:.3g}"))
    colorbar.set_label(
        "Required sites per 10,000 km² (log scale)\n"
        f"center color = breakpoint density {breakpoint_density:.6f}"
    )
    fig.text(0.5, 0.025,
             "146 independent test days; mean of three repeats; decreasing isotonic fit and log-density interpolation.\n"
             "Dark red (not on the colorbar): target not reached within the tested range; no extrapolation.",
             ha="center", va="bottom", fontsize=9)
    fig.subplots_adjust(left=0.06, right=0.91, top=0.91, bottom=0.13)
    fig.savefig(FIGURE_STEM.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(FIGURE_STEM.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def write_results(summary: dict) -> None:
    cells = summary["cells"]
    quantiles = summary["reachable_density_quantiles"]
    weighted = summary["reachable_density_area_weighted_quantiles"]
    density_levels = len(summary["density_levels"])
    text = f"""# 欧洲网格目标 MAE 所需站点密度

## 方法

- 目标 MAE：**{summary['target_mae']:.6f} µg m⁻³**（连续分段回归的拟合拐点）。
- 色标中心密度：**{summary['breakpoint_density']:.6f} 站 / 10,000 km²**。
- 对{density_levels}档、每档3个正式模型，在146个独立测试日的欧洲陆地有效网格计算时间 MAE。
- 每档先平均三个重复的逐格 MAE，再进行等权单调递减 isotonic regression，并在 log10 密度上插值首次达到目标的位置。
- 测试密度范围：{summary['minimum_tested_density']:.6f}–{summary['maximum_tested_density']:.6f} 站 / 10,000 km²；不作范围外外推。

## 网格统计

- 欧洲陆地格点：{cells['europe_land']:,}
- 有效反演格点：{cells['valid']:,}
- 最低密度已经达标：{cells['minimum_density_already_reaches_target']:,}（{cells['minimum_density_fraction_of_valid']:.2%}）
- 测试范围内可达：{cells['reachable_within_tested_range']:,}（{cells['reachable_fraction_of_valid']:.2%}）
- 最高测试密度仍不可达：{cells['unreachable_within_tested_range']:,}（{cells['unreachable_fraction_of_valid']:.2%}）

可达格点所需密度的非加权 5/25/50/75/95% 分位数为：{', '.join(f'{quantiles[str(q)]:.4f}' for q in (0.05, 0.25, 0.5, 0.75, 0.95))}。

面积加权 5/25/50/75/95% 分位数为：{', '.join(f'{weighted[str(q)]:.4f}' for q in (0.05, 0.25, 0.5, 0.75, 0.95))} 站 / 10,000 km²。

## 输出

- `grid_mae_by_density.nc`：{density_levels}档×3重复逐格测试 MAE、重复均值和标准差。
- `required_site_density.nc`：逐格所需密度、不可达标记、跨越档位和 QA 字段。
- `required_site_density_europe.png` / `.pdf`：欧洲地图；低密度为绿色、高密度为红色，色标中间颜色严格对应拐点密度；不可达格点使用色标之外的独立深红色。
- `required_density_summary.json`：结构化统计和来源契约哈希。

## 限制

“不可达”仅表示在最高测试密度 {summary['maximum_tested_density']:.6f} 站 / 10,000 km² 下仍未达到目标，不表示无限增加站点后永远无法达到。逐格结果反映当前模型、固定日期拆分、三套模拟站网和 Natural Earth 欧洲国家定义。
"""
    RESULTS_PATH.write_text(text, encoding="utf-8")


def parse_density_selection(value: str | None) -> list[int]:
    if not value:
        return list(range(N_DENSITIES))
    selected = sorted({int(item.strip()) for item in value.split(",") if item.strip()})
    if not selected or any(item < 1 or item > N_DENSITIES for item in selected):
        raise ValueError(f"--densities must contain one-based indices from 1 to {N_DENSITIES}")
    return [item - 1 for item in selected]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("compute", "derive", "all"), default="all")
    parser.add_argument("--densities", help=f"comma-separated one-based density indices; formal default is all {N_DENSITIES}")
    parser.add_argument("--days", type=int, help="debug-only leading test-date count")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.days is not None and (args.days < 1 or args.phase == "derive"):
        parser.error("--days must be positive and can only be used for compute/all debug runs")
    logger = setup_logging()
    contract = validate_inputs()
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    (STATE_DIR / "required_density.pid").write_text(f"{os.getpid()}\n", encoding="utf-8")
    try:
        if args.phase in ("compute", "all"):
            selected = parse_density_selection(args.densities)
            debug = args.days is not None
            days = contract["days"][:args.days] if debug else contract["days"]
            run_hash = contract["contract_hash"] if not debug else hashlib.sha256(
                (contract["contract_hash"] + "|debug|" + ",".join(day.isoformat() for day in days)).encode()
            ).hexdigest()
            for density in selected:
                compute_density(density, days, contract["mask_data"], run_hash, logger, debug=debug, force=args.force)
            if debug:
                logger.info("Debug computation complete; no formal aggregate or map was written")
                return 0
        if args.phase in ("derive", "all"):
            if args.densities:
                parser.error("derive/all formal output cannot use a density subset")
            write_grid_mae(contract, logger)
            derive_outputs(contract, logger)
        return 0
    finally:
        (STATE_DIR / "required_density.pid").unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())