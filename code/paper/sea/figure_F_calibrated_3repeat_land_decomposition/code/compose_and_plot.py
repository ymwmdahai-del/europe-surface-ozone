#!/usr/bin/env python3
"""Freeze original ocean/base quantities, compose new decomposition and plot E/F."""
from __future__ import annotations
import argparse,csv,json
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from common import sha256_file,write_csv,write_json
from config import FIGURE_DIR,METRIC_DIR,ORIGINAL_CURVES,ORIGINAL_FIGURE_DIR,STATE_DIR,ensure_directories


def read_rows(path):
    with path.open(encoding="utf-8") as f:return list(csv.DictReader(f))
def ff(row,key):
    try:return float(row[key])
    except:return np.nan

def compose(mode):
    land=read_rows(METRIC_DIR/f"random_land_bias_{mode}.csv");original=[r for r in read_rows(ORIGINAL_CURVES) if r["model"]=="full"]
    if len(land)!=len(original):raise ValueError("Random-land and original distance bins differ")
    out=[]
    for new,old in zip(land,original):
        if (ff(new,"lower_km"),ff(new,"upper_km"))!=(ff(old,"lower_km"),ff(old,"upper_km")):raise ValueError("Distance-bin mismatch")
        base=ff(old,"model_base_bias");base_low=ff(old,"model_base_bias_ci95_low");base_high=ff(old,"model_base_bias_ci95_high")
        lb,ll,lh=ff(new,"land_bias"),ff(new,"land_bias_ci95_low"),ff(new,"land_bias_ci95_high");ob,ol,oh=ff(old,"ocean_bias"),ff(old,"ocean_bias_ci95_low"),ff(old,"ocean_bias_ci95_high")
        out.append({"model":"full_random_land","bin":int(old["bin"]),"distance_label_km":old["distance_label_km"],"lower_km":ff(old,"lower_km"),"upper_km":ff(old,"upper_km"),"common_support":new["common_support"],"land_bias":lb,"land_bias_ci95_low":ll,"land_bias_ci95_high":lh,"ocean_bias":ob,"ocean_bias_ci95_low":ol,"ocean_bias_ci95_high":oh,"model_base_bias":base,"model_base_bias_ci95_low":base_low,"model_base_bias_ci95_high":base_high,"pure_distance_decay":lb-base,"pure_distance_decay_ci95_low":ll-base_high,"pure_distance_decay_ci95_high":lh-base_low,"domain_transfer_penalty":ob-lb,"domain_transfer_penalty_ci95_low":ol-lh,"domain_transfer_penalty_ci95_high":oh-ll,"land_N":int(new["N"]),"ocean_N":int(float(old["ocean_N"])),"effective_scenarios":int(new["effective_scenarios"]),"total_scenarios":int(new["total_scenarios"]),"effective_repeats":int(new["effective_repeats"])})
    path=METRIC_DIR/f"bias_decomposition_random_land_{mode}.csv";write_csv(path,out);write_json(STATE_DIR/f"composition_{mode}.json",{"original_curves":str(ORIGINAL_CURVES),"original_sha256":sha256_file(ORIGINAL_CURVES),"frozen_fields":["ocean_bias","ocean_bias_ci95_low","ocean_bias_ci95_high","model_base_bias","model_base_bias_ci95_low","model_base_bias_ci95_high"],"changed_fields":["land_bias","pure_distance_decay","domain_transfer_penalty"],"ci_method":"conservative endpoint propagation; original ocean/base and random-land intervals are not joint bootstrap replicates"});return out

def save(fig,stem):
    fig.tight_layout()
    for suffix in ("png","pdf"):fig.savefig(FIGURE_DIR/f"{stem}.{suffix}",dpi=300,bbox_inches="tight")
    plt.close(fig)

def plot(mode,rows):
    x=np.array([(r["lower_km"]+r["upper_km"])/2 for r in rows]);support=np.array([str(r["common_support"]).lower()=="true" for r in rows])
    fig,ax=plt.subplots(figsize=(9,5.8))
    for key,color,label in (("land","#238b45",r"$B_L^{rand}(d)$ calibrated density, 3 random networks"),("ocean","#2171b5",r"$B_O(d)$ original ocean (frozen)")):
        y=np.array([r[f"{key}_bias"] for r in rows]);lo=np.array([r[f"{key}_bias_ci95_low"] for r in rows]);hi=np.array([r[f"{key}_bias_ci95_high"] for r in rows]);finite=np.isfinite(y);inside=finite&(support if key=="land" else np.ones_like(support,bool));ax.plot(x[inside],y[inside],"o-",color=color,label=label);ci=inside&np.isfinite(lo)&np.isfinite(hi);ax.fill_between(x[ci],lo[ci],hi[ci],color=color,alpha=.18);outside=finite&~inside
        if outside.any():ax.plot(x[outside],y[outside],"o--",color=color,alpha=.55)
    ax.axhline(0,color="k",lw=.8);ax.set(xlabel="Distance to nearest training station (km)",ylabel="Mean signed error (µg m⁻³)",title="Figure E — Calibrated 3-repeat land Bias and frozen original ocean Bias",xlim=(-20,2050));ax.legend(fontsize=8);ax.grid(alpha=.2);save(fig,"figure_E_land_ocean_bias_curves")
    fig,ax=plt.subplots(figsize=(9,5.8));specs=(("model_base_bias","#636363","Original model baseline bias (frozen)"),("pure_distance_decay","#31a354","Random-network pure distance decay"),("domain_transfer_penalty","#de2d26","Recomposed domain-transfer penalty"))
    for key,color,label in specs:
        y=np.array([r[key] for r in rows]);lo=np.array([r[key+"_ci95_low"] for r in rows]);hi=np.array([r[key+"_ci95_high"] for r in rows]);ax.plot(x,y,"o-",color=color,label=label);ci=np.isfinite(lo)&np.isfinite(hi);ax.fill_between(x[ci],lo[ci],hi[ci],color=color,alpha=.17)
    ax.axhline(0,color="k",lw=.8);ax.set(xlabel="Distance to nearest training station (km)",ylabel="Bias component (µg m⁻³)",title="Figure F — Calibrated 3-repeat land decomposition; ocean/base frozen",xlim=(-20,2050));ax.legend(fontsize=8);ax.grid(alpha=.2);save(fig,"figure_F_three_bias_components")

def main():
    p=argparse.ArgumentParser();p.add_argument("--mode",choices=("pilot","full"),default="pilot");a=p.parse_args();ensure_directories();rows=compose(a.mode);plot(a.mode,rows)
if __name__=="__main__":main()
