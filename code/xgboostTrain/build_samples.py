#!/usr/bin/env python3
"""Split by whole dates and build spatially stratified XGBoost samples."""
from __future__ import annotations

import argparse
import csv
from datetime import date

import numpy as np

from config import (
    END_DATE, FEATURES, RANDOM_SEED, SAMPLE_DIR, SPLIT_DIR, START_DATE,
    TARGET_TRAIN_SAMPLES, TARGET_VALID_SAMPLES, all_dates, ensure_directories,
)
from data_access import FeatureStore
from utils import setup_logging, write_json


def create_splits(seed: int) -> dict[str, list[date]]:
    # First two dates cannot have all requested lag features.
    days = np.asarray(list(all_dates(START_DATE, END_DATE))[2:], dtype=object)
    rng = np.random.default_rng(seed)
    shuffled = days[rng.permutation(days.size)]
    test_count = int(round(days.size * 0.20))
    test = sorted(shuffled[:test_count].tolist())
    development = shuffled[test_count:]
    valid_count = int(round(development.size * 0.10))
    valid = sorted(development[:valid_count].tolist())
    train = sorted(development[valid_count:].tolist())
    return {"train": train, "valid": valid, "test": test}


def write_splits(splits: dict[str, list[date]], seed: int) -> None:
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    with (SPLIT_DIR / "date_splits.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["date", "split", "seed"])
        for split, days in splits.items():
            for day in days:
                writer.writerow([day.isoformat(), split, seed])


def stratified_indices(valid: np.ndarray, rows: int, cols: int, quota: int, rng: np.random.Generator, block_size: int = 20) -> np.ndarray:
    mask = valid.reshape(rows, cols)
    blocks = []
    for y0 in range(0, rows, block_size):
        for x0 in range(0, cols, block_size):
            y, x = np.where(mask[y0:y0 + block_size, x0:x0 + block_size])
            if y.size:
                blocks.append((y + y0) * cols + (x + x0))
    if not blocks:
        return np.empty(0, dtype=np.int64)
    base, remainder = divmod(quota, len(blocks))
    chosen = []
    for index, candidates in enumerate(blocks):
        count = min(candidates.size, base + (index < remainder))
        if count:
            chosen.append(rng.choice(candidates, size=count, replace=False))
    result = np.concatenate(chosen) if chosen else np.empty(0, dtype=np.int64)
    if result.size < quota:
        candidates = np.flatnonzero(valid)
        remaining = np.setdiff1d(candidates, result, assume_unique=False)
        extra = min(quota - result.size, remaining.size)
        if extra:
            result = np.concatenate([result, rng.choice(remaining, size=extra, replace=False)])
    rng.shuffle(result)
    return result


def build_split(name: str, days: list[date], target_count: int, seed: int, logger) -> dict:
    quota = int(np.ceil(target_count / len(days)))
    rng = np.random.default_rng(seed)
    x_parts, y_parts, date_parts, cell_parts = [], [], [], []
    with FeatureStore() as store:
        rows, cols = store.lat.size, store.lon.size
        for index, day in enumerate(days, 1):
            matrix, target, valid = store.matrix(day)
            selected = stratified_indices(valid, rows, cols, quota, rng)
            if selected.size:
                x_parts.append(matrix[selected])
                y_parts.append(target[selected])
                date_parts.append(np.full(selected.size, np.datetime64(day.isoformat(), "D"), dtype="datetime64[D]"))
                cell_parts.append(selected.astype(np.int32))
            if index % 10 == 0:
                logger.info("Sampling %s: %d/%d dates, accumulated=%d", name, index, len(days), sum(len(x) for x in y_parts))
    X = np.concatenate(x_parts)[:target_count]
    y = np.concatenate(y_parts)[:target_count]
    dates = np.concatenate(date_parts)[:target_count]
    cells = np.concatenate(cell_parts)[:target_count]
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(SAMPLE_DIR / f"X_{name}.npy", X, allow_pickle=False)
    np.save(SAMPLE_DIR / f"y_{name}.npy", y, allow_pickle=False)
    np.save(SAMPLE_DIR / f"dates_{name}.npy", dates, allow_pickle=False)
    np.save(SAMPLE_DIR / f"cells_{name}.npy", cells, allow_pickle=False)
    return {"samples": int(y.size), "features": int(X.shape[1]), "target_min": float(y.min()), "target_max": float(y.max()), "target_mean": float(y.mean())}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-samples", type=int, default=TARGET_TRAIN_SAMPLES)
    parser.add_argument("--valid-samples", type=int, default=TARGET_VALID_SAMPLES)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--overwrite-splits", action="store_true")
    args = parser.parse_args()
    ensure_directories()
    logger = setup_logging("build_samples", SAMPLE_DIR.parents[1] / "outputs/logs")
    splits = create_splits(args.seed)
    sets = [set(days) for days in splits.values()]
    if any(sets[i] & sets[j] for i in range(3) for j in range(i + 1, 3)):
        raise AssertionError("Date splits overlap")
    write_splits(splits, args.seed)
    summary = {
        "seed": args.seed, "feature_order": FEATURES,
        "split_days": {name: len(days) for name, days in splits.items()},
        "train": build_split("train", splits["train"], args.train_samples, args.seed + 1, logger),
        "valid": build_split("valid", splits["valid"], args.valid_samples, args.seed + 2, logger),
    }
    write_json(SAMPLE_DIR / "sample_manifest.json", summary)
    logger.info("Sample build complete: %s", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
