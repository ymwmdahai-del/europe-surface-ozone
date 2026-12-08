#!/usr/bin/env python3
"""Staged, resumable module-2 pipeline; all outputs remain inside trueStation."""
from __future__ import annotations

import argparse

from common import setup_logging

STAGES=("audit","domains","sites","samples","train","evaluate","plot","validate")


def run(mode,stages,device="cpu",force=False,days=None,estimators=None):
    logger=setup_logging("run_pipeline")
    if "audit" in stages:
        from audit_inputs import audit
        result=audit()
        if result["status"]!="passed":raise RuntimeError(f"Input audit failed: {result['missing']}")
    if "domains" in stages:
        from build_domains import build
        build(force)
    if "sites" in stages:
        from map_stations import build
        build(force)
    if "samples" in stages:
        from build_samples import build
        build(mode,force,days)
    if "train" in stages:
        from train_models import train
        train(mode,device,force,estimators,days)
    if "evaluate" in stages:
        from evaluate_module2 import evaluate
        evaluate(mode,days,force,estimators,device)
    if "plot" in stages:
        from plot_module2 import main as plot_main
        import sys
        old=sys.argv; sys.argv=["plot_module2.py","--mode",mode]
        try:plot_main()
        finally:sys.argv=old
    if "validate" in stages:
        from validate_outputs import validate
        validate(mode)
    logger.info("Module 2 complete: mode=%s stages=%s",mode,stages)


def main()->int:
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--mode",choices=("pilot","full"),default="pilot"); parser.add_argument("--stages",default=",".join(STAGES)); parser.add_argument("--device",choices=("cpu","cuda"),default="cpu"); parser.add_argument("--days",type=int); parser.add_argument("--n-estimators",type=int); parser.add_argument("--force",action="store_true"); args=parser.parse_args()
    stages=[x.strip() for x in args.stages.split(",") if x.strip()]; unknown=set(stages)-set(STAGES)
    if unknown:parser.error(f"unknown stages: {sorted(unknown)}")
    if args.mode=="full" and (args.days is not None or args.n_estimators is not None):parser.error("full mode forbids limits")
    run(args.mode,stages,args.device,args.force,args.days,args.n_estimators); return 0

if __name__=="__main__": raise SystemExit(main())
