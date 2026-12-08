#!/usr/bin/env python3
"""Fail unless every module-2 numeric artifact and required figure E-H exists."""
from __future__ import annotations

import argparse
import json

from PIL import Image

from common import write_json
from config import FIGURE_DIR, METRIC_DIR, STATE_DIR


def validate(mode: str) -> dict:
    required_metrics=[METRIC_DIR/f"module2_summary_{mode}.json",METRIC_DIR/f"bias_decomposition_curves_{mode}.csv",METRIC_DIR/f"transfer_experiments_{mode}.csv",METRIC_DIR/f"module2_spatial_fields_{mode}.nc"]
    stems=["figure_E_land_ocean_bias_curves","figure_F_three_bias_components","figure_G_grid_domain_transfer_residual","figure_H_british_isles_adaptation_and_controls"]
    required_figures=[FIGURE_DIR/f"{stem}.{suffix}" for stem in stems for suffix in ("png","pdf")]; missing=[str(p) for p in required_metrics+required_figures if not p.is_file() or p.stat().st_size==0]; corrupt=[]
    for path in [p for p in required_figures if p.suffix==".png" and p.exists()]:
        try:
            with Image.open(path) as image: image.verify()
        except Exception as exc: corrupt.append({"path":str(path),"error":str(exc)})
    result={"status":"passed" if not missing and not corrupt else "failed","mode":mode,"required_numeric_outputs":len(required_metrics),"required_figure_files":len(required_figures),"missing":missing,"corrupt":corrupt,
            "document_figures":{"E":stems[0],"F":stems[1],"G":stems[2],"H":stems[3]}}
    write_json(STATE_DIR/f"output_validation_{mode}.json",result)
    if result["status"]!="passed": raise RuntimeError(f"Module-2 output validation failed: {json.dumps(result,ensure_ascii=False)}")
    return result


def main()->int:
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--mode",choices=("pilot","full"),default="pilot"); args=parser.parse_args(); validate(args.mode); return 0

if __name__=="__main__": raise SystemExit(main())
