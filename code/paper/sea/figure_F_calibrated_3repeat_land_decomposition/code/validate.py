#!/usr/bin/env python3
"""Validate isolation, frozen quantities, algebra and output completeness."""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path
import numpy as np
from common import sha256_file,write_json
from config import FIGURE_DIR,METRIC_DIR,MODEL_DIR,N_LEVELS,N_REPEATS,ORIGINAL_CURVES,ORIGINAL_FIGURE_DIR,PILOT_LEVELS,PROJECT_DIR,STATE_DIR,scenario_id

def rows(path):
    with path.open(encoding="utf-8") as f:return list(csv.DictReader(f))
def ff(row,key):return float(row[key])

def validate(mode):
    failures=[];new=rows(METRIC_DIR/f"bias_decomposition_random_land_{mode}.csv");old=[r for r in rows(ORIGINAL_CURVES) if r["model"]=="full"]
    frozen=("ocean_bias","ocean_bias_ci95_low","ocean_bias_ci95_high","model_base_bias","model_base_bias_ci95_low","model_base_bias_ci95_high")
    for a,b in zip(new,old):
        if a["distance_label_km"]!=b["distance_label_km"] or ff(a,"lower_km")!=ff(b,"lower_km") or ff(a,"upper_km")!=ff(b,"upper_km"):failures.append(f"distance contract mismatch bin={a['bin']}")
        for key in frozen:
            if not np.isclose(ff(a,key),ff(b,key),rtol=0,atol=0,equal_nan=True):failures.append(f"frozen mismatch bin={a['bin']} field={key}")
        if not np.isclose(ff(a,"pure_distance_decay"),ff(a,"land_bias")-ff(a,"model_base_bias"),equal_nan=True):failures.append(f"distance algebra bin={a['bin']}")
        if not np.isclose(ff(a,"domain_transfer_penalty"),ff(a,"ocean_bias")-ff(a,"land_bias"),equal_nan=True):failures.append(f"transfer algebra bin={a['bin']}")
    expected=[FIGURE_DIR/f"figure_{letter}_{stem}.{ext}" for letter,stem in (("E","land_ocean_bias_curves"),("F","three_bias_components")) for ext in ("png","pdf")]
    expected += [METRIC_DIR/f"random_land_bias_{mode}.csv",METRIC_DIR/f"bias_decomposition_random_land_{mode}.csv"]
    missing=[str(p) for p in expected if not p.is_file() or p.stat().st_size==0]
    levels=PILOT_LEVELS if mode=="pilot" else range(N_LEVELS)
    expected_models=sum((MODEL_DIR/scenario_id(level,repeat,mode)/"complete.json").is_file() for repeat in range(N_REPEATS) for level in levels)
    required_models=len(PILOT_LEVELS)*N_REPEATS if mode=="pilot" else N_LEVELS*N_REPEATS
    if expected_models!=required_models:failures.append(f"models {expected_models}/{required_models}")
    if len(new)!=N_LEVELS:failures.append(f"distance bins {len(new)}/{N_LEVELS}")
    if mode=="full":
        for row in new:
            if str(row["common_support"]).lower()!="true":failures.append(f"incomplete 3-repeat support bin={row['bin']}")
        if not np.isclose(ff(new[-1],"lower_km"),1500) or not np.isclose(ff(new[-1],"upper_km"),2500):failures.append("final distance bin is not 1500-2500 km")
    report={"status":"passed" if not failures and not missing else "failed","mode":mode,"failures":failures,"missing":missing,"models":expected_models,"required_models":required_models,"original_curves_sha256":sha256_file(ORIGINAL_CURVES),"original_figure_hashes":{p.name:sha256_file(p) for p in ORIGINAL_FIGURE_DIR.glob("figure_[EF]_*")},"new_outputs":[str(p) for p in expected]};write_json(STATE_DIR/f"validation_{mode}.json",report)
    if report["status"]!="passed":
        raise RuntimeError(json.dumps(report,indent=2))
    return report

def main():
    p=argparse.ArgumentParser();p.add_argument("--mode",choices=("pilot","full"),default="pilot");a=p.parse_args();print(validate(a.mode))
if __name__=="__main__":main()
