#!/usr/bin/env python3
"""Evaluate held-out real stations and plot scatter and error-distance curves."""
from __future__ import annotations
import argparse, csv, gzip, json
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree
from xgboost import XGBRegressor
from config import *
from common import StreamingMetrics, chord_to_km, setup_logging, unit_sphere, write_csv, write_json
from train_model import train_model
from station_splits import create_station_splits

def sample_scatter(y,p,n,rng):
    if len(y)<=n:return y,p
    edges=np.quantile(y,np.linspace(0,1,11)); chosen=[]
    for i,(a,b) in enumerate(zip(edges[:-1],edges[1:])):
        idx=np.flatnonzero((y>=a)&((y<=b) if i==9 else (y<b)))
        if len(idx):chosen.append(rng.choice(idx,min(len(idx),max(1,n//10)),replace=False))
    idx=np.concatenate(chosen)[:n];return y[idx],p[idx]
def save(fig,name):
    fig.tight_layout()
    for ext in ("png","pdf"):fig.savefig(FIGURE_DIR/f"{name}.{ext}",dpi=300,bbox_inches="tight")
    plt.close(fig)
def bootstrap_errors(y,p,stations,repetitions=300):
    unique=np.unique(stations)
    if len(unique)<2:return {f"{key}_{side}":float("nan") for key in ("MAE","RMSE","abs_bias") for side in ("low","high")}
    groups=[np.flatnonzero(stations==station) for station in unique];rng=np.random.default_rng(RANDOM_SEED+91);samples={"MAE":[],"RMSE":[],"abs_bias":[]}
    for _ in range(repetitions):
        idx=np.concatenate([groups[i] for i in rng.integers(0,len(groups),len(groups))]);residual=p[idx]-y[idx];samples["MAE"].append(np.mean(np.abs(residual)));samples["RMSE"].append(np.sqrt(np.mean(residual**2)));samples["abs_bias"].append(abs(np.mean(residual)))
    return {f"{key}_{side}":float(np.quantile(values,q)) for key,values in samples.items() for side,q in (("low",.025),("high",.975))}
def plot_scatter(y,p,m):
    fig,ax=plt.subplots(figsize=(7.6,7));hb=ax.hexbin(y,p,gridsize=130,bins="log",mincnt=1,cmap="viridis");lo=min(y.min(),p.min());hi=max(y.max(),p.max());ax.plot([lo,hi],[lo,hi],"k--",label="1:1");s,b=np.polyfit(y,p,1);ax.plot([lo,hi],[s*lo+b,s*hi+b],color="crimson",label="Linear fit");text="\n".join([f"R² = {m['R2']:.3f}",f"r = {m['Pearson_r']:.3f}",f"RMSE = {m['RMSE']:.2f}",f"MAE = {m['MAE']:.2f}",f"Bias = {m['bias']:.2f}",f"N = {m['N']:,}"]);ax.text(.03,.97,text,transform=ax.transAxes,va="top",bbox=dict(facecolor="white",alpha=.9));ax.set(xlabel="Observed surface O₃ (µg m⁻³)",ylabel="Predicted surface O₃ (µg m⁻³)",title="TROPOMI 33-feature model at held-out real stations",xlim=(lo,hi),ylim=(lo,hi));ax.legend(loc="lower right");fig.colorbar(hb,ax=ax,label="log₁₀(sample count)");save(fig,"01_prediction_vs_observation")
def plot_distance(rows):
    x=np.array([(r["lower_km"]+r["upper_km"])/2 for r in rows]);fig,ax=plt.subplots(figsize=(9,5.8))
    for key,color,label in (("MAE","#d95f02","MAE"),("RMSE","#7570b3","RMSE"),("abs_bias","#1b9e77","|Bias|")):
        y=np.array([r[key] for r in rows],float);low=np.array([r[f"{key}_low"] for r in rows],float);high=np.array([r[f"{key}_high"] for r in rows],float);ax.plot(x,y,"o-",color=color,label=label);ax.fill_between(x,low,high,color=color,alpha=.14)
    ax.set(xlabel="Held-out station distance to nearest training station (km)",ylabel="Error (µg m⁻³)",title="Prediction error versus distance from training network");ax.grid(alpha=.25);ax.legend();save(fig,"02_error_vs_distance")
def plot_importance(model):
    order=np.argsort(model.feature_importances_);fig,ax=plt.subplots(figsize=(8,9));ax.barh(np.asarray(FEATURES)[order],model.feature_importances_[order],color="#4daf4a");ax.set(xlabel="Gain-based importance",title="TROPOMI real-station model feature importance");save(fig,"03_feature_importance")

def evaluate(mode="pilot",force=False,device="auto",estimators=None,days=None,workers=4):
    summary_path=METRIC_DIR/f"evaluation_summary_{mode}.json"
    if summary_path.exists() and not force:return json.loads(summary_path.read_text())
    train_model(mode,device,estimators,False,days,workers);root=SAMPLE_DIR/mode;X=np.load(root/"test/X.npy",mmap_mode="r");y=np.load(root/"test/y.npy");stations=np.load(root/"test/station.npy");dates=np.load(root/"test/date.npy");model=XGBRegressor();model.load_model(MODEL_DIR/f"tropomi_real_station_{mode}.json");p=model.predict(X).astype(np.float32)
    metric=StreamingMetrics();metric.update(y,p);overall=metric.result();splits=create_station_splits();train=np.array([[float(r["latitude"]),float(r["longitude"])] for r in splits if r["split"]=="train"]);allpos=np.array([[float(r["latitude"]),float(r["longitude"])] for r in splits]);chord=cKDTree(unit_sphere(train[:,0],train[:,1])).query(unit_sphere(allpos[:,0],allpos[:,1]))[0];station_distance=chord_to_km(chord);dist=station_distance[stations];edges=np.asarray(DISTANCE_EDGES_KM,float);bid=np.digitize(dist,edges[1:-1]);rows=[]
    for i,(a,b) in enumerate(zip(edges[:-1],edges[1:])):
        selected=bid==i;m=StreamingMetrics();m.update(y[selected],p[selected]);r=m.result();intervals=bootstrap_errors(y[selected],p[selected],stations[selected]);rows.append({"bin":i,"lower_km":float(a),"upper_km":float(b),"distance_mid_km":float((a+b)/2),"station_count":int(len(np.unique(stations[selected]))),**r,"abs_bias":abs(r["bias"]),**intervals})
    write_csv(METRIC_DIR/f"error_by_distance_{mode}.csv",rows)
    detail=METRIC_DIR/f"test_predictions_{mode}.csv.gz";detail.parent.mkdir(parents=True,exist_ok=True)
    with gzip.open(detail,"wt",newline="",encoding="utf-8") as f:
        w=csv.writer(f);w.writerow(["date","station_index","station_id","distance_to_training_km","observed_o3","predicted_o3","residual"])
        for d,s,dd,yy,pp in zip(dates,stations,dist,y,p):w.writerow([str(d),int(s),splits[int(s)]["station_id"],float(dd),float(yy),float(pp),float(pp-yy)])
    sy,sp=sample_scatter(y,p,SCATTER_SAMPLES,np.random.default_rng(RANDOM_SEED+90));np.savez_compressed(METRIC_DIR/f"scatter_sample_{mode}.npz",observation=sy,prediction=sp);plot_scatter(sy,sp,overall);plot_distance(rows);plot_importance(model)
    summary={"mode":mode,"target":"real monitoring-station O3 at 13 UTC","target_units":"ug m-3","residual_definition":"prediction - observation","overall_metrics":overall,"test_station_count":len(set(map(int,stations))),"distance_bins":rows,"prediction_file":str(detail)};write_json(summary_path,summary);return summary

def main():
    p=argparse.ArgumentParser();p.add_argument("--mode",choices=("pilot","full"),default="pilot");p.add_argument("--device",choices=("auto","cpu","cuda"),default="auto");p.add_argument("--n-estimators",type=int);p.add_argument("--days",type=int);p.add_argument("--workers",type=int,default=4);p.add_argument("--force",action="store_true");a=p.parse_args();r=evaluate(a.mode,a.force,a.device,a.n_estimators,a.days,a.workers);setup_logging("evaluate").info("%s",r["overall_metrics"])
if __name__=="__main__":main()
