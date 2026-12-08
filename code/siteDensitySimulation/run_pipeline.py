#!/usr/bin/env python3
"""Unified staged/resumable entry point for the station-spacing experiment."""
from __future__ import annotations

import argparse

from common import parse_int_list, selected_design, setup_logging

STAGES = ("audit", "mask", "networks", "samples", "train", "evaluate", "plot", "maps")


def run(mode: str, stages: list[str], levels=None, repeats=None, device="auto", force=False, days=None, estimators=None) -> None:
    logger = setup_logging("run_pipeline"); design = selected_design(mode, levels, repeats)
    if "audit" in stages:
        from audit_inputs import audit
        from common import write_json
        from config import METRIC_DIR
        report = audit(); write_json(METRIC_DIR / "input_audit.json", report)
        if report["status"] != "passed": raise RuntimeError(f"Input audit failed: {report['errors']}")
    if "mask" in stages:
        from land_mask import build_mask
        build_mask(force)
    if "networks" in stages:
        from generate_networks import generate
        generate(force)
    if "samples" in stages:
        from build_scenario_samples import build_repeat
        for repeat in sorted({r for _, r in design}): build_repeat(repeat, mode, force, days)
    if "train" in stages:
        from train_scenarios import train_one
        for d, r in design: train_one(mode, d, r, device, force, estimators)
    if "evaluate" in stages:
        from evaluate_scenarios import collect, evaluate_one
        for d, r in design: evaluate_one(mode, d, r, force, days)
        collect(mode)
    if "plot" in stages:
        from plot_density_mae import plot
        plot(mode)
    if "maps" in stages:
        from plot_representative_maps import create_maps
        create_maps(mode, days)
    logger.info("Pipeline complete mode=%s stages=%s", mode, stages)


def main() -> int:
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--mode",choices=("pilot","full"),default="pilot"); p.add_argument("--stages",default=",".join(STAGES),help="comma list: "+",".join(STAGES)); p.add_argument("--levels",help="1-based station-spacing level list"); p.add_argument("--densities",help=argparse.SUPPRESS); p.add_argument("--repeats",help="1-based comma list"); p.add_argument("--device",choices=("auto","cpu","cuda"),default="auto"); p.add_argument("--days",type=int,help="limit dates per split (pilot/debug only)"); p.add_argument("--n-estimators",type=int,help="override trees (pilot/debug only)"); p.add_argument("--force",action="store_true"); a=p.parse_args()
    stages=[x.strip() for x in a.stages.split(",") if x.strip()]
    unknown=set(stages)-set(STAGES)
    if unknown: p.error(f"unknown stages: {sorted(unknown)}")
    if a.mode == "full" and (a.days is not None or a.n_estimators is not None): p.error("full mode fixes all split dates and exactly 3000 estimators; debug overrides are forbidden")
    if a.levels and a.densities: p.error("use only --levels")
    run(a.mode,stages,parse_int_list(a.levels or a.densities,True),parse_int_list(a.repeats,True),a.device,a.force,a.days,a.n_estimators); return 0
if __name__ == "__main__": raise SystemExit(main())
