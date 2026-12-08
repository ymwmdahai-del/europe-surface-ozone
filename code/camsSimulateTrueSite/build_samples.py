#!/usr/bin/env python3
"""Build fixed-layout CAMS pseudo-observations on real-site grid cells."""
from __future__ import annotations

import argparse
import json
import shutil

import numpy as np

from common import load_feature_store, read_splits, setup_logging, sha256_file, write_json
from config import FEATURES, PILOT_DAYS_PER_SPLIT, SAMPLE_DIR, SITE_DIR
from map_real_sites import build_site_mapping


def build_samples(mode: str = "pilot", force: bool = False, days_per_split: int | None = None) -> dict:
    build_site_mapping(); layout_path = SITE_DIR / "unique_grid_indices.npy"; cells = np.load(layout_path)
    out_dir = SAMPLE_DIR / mode; manifest_path = out_dir / "manifest.json"
    limit = days_per_split if days_per_split is not None else (PILOT_DAYS_PER_SPLIT if mode == "pilot" else None)
    if manifest_path.exists() and not force:
        cached = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (cached.get("layout_sha256") == sha256_file(layout_path)
                and cached.get("days_per_split") == limit): return cached
        shutil.rmtree(out_dir)
    summary = {"mode": mode, "days_per_split": limit, "layout_sha256": sha256_file(layout_path), "unique_cells": int(cells.size), "features": FEATURES, "splits": {}}
    FeatureStore = load_feature_store()
    with FeatureStore() as store:
        for split in ("train", "valid"):
            days = read_splits()[split]; days = days[:limit] if limit else days
            split_dir = out_dir / split; split_dir.mkdir(parents=True, exist_ok=True); chunks = []; total = excluded = 0
            for day in days:
                path = split_dir / f"{day.isoformat()}.npz"
                if path.exists() and not force:
                    with np.load(path) as old: count = int(old["y"].size)
                else:
                    X, y, valid = store.matrix(day); selected = cells[valid[cells]]; count = selected.size
                    tmp = path.with_suffix(".npz.tmp")
                    with tmp.open("wb") as stream:
                        np.savez_compressed(stream, X=X[selected].astype(np.float32, copy=False), y=y[selected].astype(np.float32, copy=False), cells=selected, date=np.datetime64(day.isoformat(), "D"))
                    tmp.replace(path)
                total += count; excluded += cells.size - count; chunks.append({"date": day.isoformat(), "path": str(path), "samples": count})
            summary["splits"][split] = {"days": len(days), "samples": total, "excluded_invalid": int(excluded), "chunks": chunks}
    write_json(manifest_path, summary); return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--mode", choices=("pilot", "full"), default="pilot"); parser.add_argument("--days-per-split", type=int); parser.add_argument("--force", action="store_true"); args = parser.parse_args()
    if args.mode == "full" and args.days_per_split is not None: parser.error("full mode cannot limit dates")
    logger = setup_logging("build_samples"); result = build_samples(args.mode, args.force, args.days_per_split); logger.info("Samples: %s", {k:v["samples"] for k,v in result["splits"].items()}); return 0


if __name__ == "__main__": raise SystemExit(main())
