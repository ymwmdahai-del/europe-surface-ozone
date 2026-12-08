#!/usr/bin/env python3
"""Run the real-station TROPOMI experiment in dependency order."""
from __future__ import annotations
import argparse, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
SCRIPTS={"audit":"audit_inputs.py","collocate":"collocate_tropomi.py","samples":"build_samples.py","train":"train_model.py","evaluate":"evaluate_and_plot.py"}
def main():
    p=argparse.ArgumentParser();p.add_argument("--mode",choices=("pilot","full"),default="pilot");p.add_argument("--stages",default=",".join(SCRIPTS));p.add_argument("--workers",type=int,default=4);p.add_argument("--days",type=int);p.add_argument("--n-estimators",type=int);p.add_argument("--device",choices=("auto","cpu","cuda"),default="auto");p.add_argument("--force",action="store_true");a=p.parse_args()
    if a.mode=="full" and (a.days or a.n_estimators):p.error("full mode forbids --days and --n-estimators")
    for stage in a.stages.split(","):
        if stage not in SCRIPTS:p.error(f"unknown stage: {stage}")
        cmd=[sys.executable,str(ROOT/SCRIPTS[stage])]
        if stage!="audit":cmd += ["--mode",a.mode]
        if stage in {"collocate","samples","train","evaluate"}:cmd += ["--workers",str(a.workers)]
        if a.days and stage in {"collocate","samples","train","evaluate"}:cmd += ["--days",str(a.days)]
        if a.n_estimators and stage in {"train","evaluate"}:cmd += ["--n-estimators",str(a.n_estimators)]
        if stage in {"train","evaluate"}:cmd += ["--device",a.device]
        if a.force and stage!="audit":cmd.append("--force")
        print(f"=== {stage} ===",flush=True);subprocess.run(cmd,cwd=ROOT,check=True)
    return 0
if __name__=="__main__":raise SystemExit(main())
