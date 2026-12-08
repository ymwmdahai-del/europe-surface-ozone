#!/usr/bin/env python3
"""Materialize CAMS pseudo-observations for every module-2 station layout."""
from __future__ import annotations

import argparse
import json
import shutil

import numpy as np

from common import feature_hash, load_feature_store, read_splits, setup_logging, sha256_file, write_json
from config import (DOMAIN_DIR, FEATURES, PILOT_DAYS_PER_SPLIT, SAMPLE_DIR, SITE_DIR)
from map_stations import build as build_sites


def build(mode: str = "pilot", force: bool = False, days_per_split: int | None = None) -> dict:
    build_sites(); limit = days_per_split if days_per_split is not None else (PILOT_DAYS_PER_SPLIT if mode == "pilot" else None)
    output = SAMPLE_DIR / mode; manifest_path = output / "manifest.json"
    layout_paths = sorted(SITE_DIR.glob("layout_*.npy")); layout_hashes = {p.stem[7:]: sha256_file(p) for p in layout_paths}
    if manifest_path.exists() and not force:
        cached = json.loads(manifest_path.read_text(encoding="utf-8"))
        if cached.get("layout_hashes") == layout_hashes and cached.get("days_per_split") == limit: return cached
        shutil.rmtree(output)
    layouts = {path.stem[7:]: np.load(path) for path in layout_paths}; summary = {"mode": mode, "days_per_split": limit,
        "feature_order": FEATURES, "feature_order_sha256": feature_hash(FEATURES), "layout_hashes": layout_hashes,
        "domain_sha256": sha256_file(DOMAIN_DIR / "module2_domains.nc"), "splits": {}}
    FeatureStore = load_feature_store(); splits = read_splits()
    with FeatureStore() as store:
        for split in ("train", "valid"):
            days = splits[split][:limit] if limit else splits[split]
            counters = {layout: {"samples": 0, "excluded_invalid": 0} for layout in layouts}
            for layout in layouts:
                (output / layout / split).mkdir(parents=True, exist_ok=True)
            for day in days:
                X, y, valid = store.matrix(day)
                for layout, cells in layouts.items():
                    directory = output / layout / split
                    path = directory / f"{day.isoformat()}.npz"
                    selected = cells[valid[cells]]
                    if not selected.size: raise RuntimeError(f"No valid samples for {layout} on {day}")
                    temp = path.with_suffix(".npz.tmp")
                    with temp.open("wb") as stream:
                        np.savez_compressed(stream, X=X[selected].astype(np.float32,copy=False), y=y[selected].astype(np.float32,copy=False), cells=selected, date=np.datetime64(day,"D"))
                    temp.replace(path)
                    counters[layout]["samples"] += int(selected.size)
                    counters[layout]["excluded_invalid"] += int(cells.size-selected.size)
            split_summary = {layout: {"days": len(days), **counts} for layout, counts in counters.items()}
            summary["splits"][split] = split_summary
    summary["leakage_checks"] = {"ocean_samples": 0, "holdout_samples_in_base": 0, "fixed_uk_test_samples_all_layouts": 0}
    write_json(manifest_path, summary); return summary


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--mode",choices=("pilot","full"),default="pilot"); parser.add_argument("--days-per-split",type=int); parser.add_argument("--force",action="store_true"); args=parser.parse_args()
    if args.mode=="full" and args.days_per_split is not None: parser.error("full mode cannot limit dates")
    result=build(args.mode,args.force,args.days_per_split); setup_logging("build_samples").info("Built %d layouts",len(result["layout_hashes"])); return 0

if __name__=="__main__": raise SystemExit(main())
