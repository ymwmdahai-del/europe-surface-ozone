#!/usr/bin/env python3
"""Staged, resumable entry point for the real-site reconstruction experiment."""
from __future__ import annotations

import argparse

from common import setup_logging

STAGES = ("audit", "sites", "samples", "train", "evaluate")


def run(mode: str, stages: list[str], device: str = "auto", force: bool = False,
        days: int | None = None, estimators: int | None = None) -> None:
    logger = setup_logging("run_pipeline")
    if "audit" in stages:
        from audit_inputs import audit
        report = audit()
        if report["status"] != "passed": raise RuntimeError(f"Input audit failed: {report['errors']}")
    if "sites" in stages:
        from map_real_sites import build_site_mapping
        build_site_mapping(force=force)
    if "samples" in stages:
        from build_samples import build_samples
        build_samples(mode=mode, force=force, days_per_split=days)
    if "train" in stages:
        from train_model import train_model
        train_model(mode=mode, device=device, force=force, n_estimators=estimators, days_per_split=days)
    if "evaluate" in stages:
        from evaluate_and_plot import evaluate
        evaluate(mode=mode, force=force, max_days=days, n_estimators=estimators, device=device)
    logger.info("Pipeline complete mode=%s stages=%s", mode, stages)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("pilot", "full"), default="pilot")
    parser.add_argument("--stages", default=",".join(STAGES), help="comma list: " + ",".join(STAGES))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--days", type=int, help="limit dates per split (pilot only)")
    parser.add_argument("--n-estimators", type=int, help="override trees (pilot only)")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(); stages = [x.strip() for x in args.stages.split(",") if x.strip()]
    unknown = set(stages) - set(STAGES)
    if unknown: parser.error(f"unknown stages: {sorted(unknown)}")
    if args.mode == "full" and (args.days is not None or args.n_estimators is not None):
        parser.error("full mode forbids --days and --n-estimators")
    run(args.mode, stages, args.device, args.force, args.days, args.n_estimators); return 0


if __name__ == "__main__": raise SystemExit(main())
