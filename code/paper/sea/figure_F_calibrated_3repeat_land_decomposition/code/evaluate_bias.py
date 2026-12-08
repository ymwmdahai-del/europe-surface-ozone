#!/usr/bin/env python3
"""Estimate land Bias by distance from balanced random continental networks."""
from __future__ import annotations
import argparse,csv,json,time
from collections import defaultdict
from datetime import date
import numpy as np
import xarray as xr
from scipy.spatial import cKDTree
from xgboost import XGBRegressor
from common import load_feature_store,logger,read_splits,write_csv,write_json
from config import (BOOTSTRAP_REPLICATES,DISTANCE_EDGES_KM,DOMAIN_FILE,EARTH_RADIUS_KM,
                    METRIC_DIR,MODEL_DIR,NETWORK_DIR,PILOT_DAYS,PILOT_LEVELS,
                    PILOT_REPEATS,RANDOM_SEED,scenario_id)
from train_models import design,train_one


def unit_sphere(lat,lon):
    p,l=np.deg2rad(lat),np.deg2rad(lon);c=np.cos(p);return np.column_stack((c*np.cos(l),c*np.sin(l),np.sin(p)))


def distances_to_sites(lat,lon,cells):
    yy,xx=np.meshgrid(lat,lon,indexing="ij");xyz=unit_sphere(yy.ravel(),xx.ravel());chord=cKDTree(xyz[cells]).query(xyz,workers=-1)[0]
    return (2*EARTH_RADIUS_KM*np.arcsin(np.clip(chord/2,0,1))).astype(np.float32)


def scenario_output(mode,level,repeat):return METRIC_DIR/"scenarios"/mode/f"{scenario_id(level,repeat,mode)}.json"


def evaluate_one(mode,level,repeat,device="auto",force=False,days_limit=None,estimators=None):
    output=scenario_output(mode,level,repeat)
    if output.exists() and not force:return json.loads(output.read_text())
    meta=train_one(mode,level,repeat,device,force,estimators);model=XGBRegressor();model.load_model(MODEL_DIR/meta["scenario_id"]/"model.json")
    with xr.open_dataset(DOMAIN_FILE) as ds:lat=np.asarray(ds.lat,float);lon=np.asarray(ds.lon,float);land=np.asarray(ds.training_candidate_land,bool).ravel()
    sequence=np.load(NETWORK_DIR/f"repeat_{repeat+1:02d}_sequence.npy")[:meta["site_count"]];evaluation=land.copy();evaluation[sequence]=False
    if np.any(evaluation[sequence]):raise AssertionError("Training sites leaked into evaluation")
    distance=distances_to_sites(lat,lon,sequence);edges=np.asarray(DISTANCE_EDGES_KM,float);bins=np.digitize(distance,edges[1:-1]);days=read_splits()["test"];limit=days_limit if days_limit is not None else (PILOT_DAYS if mode=="pilot" else None);days=days[:limit] if limit else days
    monthly=defaultdict(lambda:{"sum":np.zeros(len(edges)-1,float),"N":np.zeros(len(edges)-1,np.int64)});total_sum=np.zeros(len(edges)-1,float);total_n=np.zeros(len(edges)-1,np.int64);Store=load_feature_store();started=time.time()
    with Store() as store:
        for day in days:
            X,y,valid=store.matrix(day);keep=valid&evaluation&(distance<edges[-1]);idx=np.flatnonzero(keep);prediction=model.predict(X[idx]);residual=prediction-y[idx];bid=bins[idx];s=np.bincount(bid,weights=residual,minlength=len(total_sum))[:len(total_sum)];n=np.bincount(bid,minlength=len(total_n))[:len(total_n)];key=f"{day.year:04d}-{day.month:02d}";monthly[key]["sum"]+=s;monthly[key]["N"]+=n;total_sum+=s;total_n+=n
    rows=[]
    for month,values in sorted(monthly.items()):
        for b in range(len(total_sum)):
            rows.append({"scenario_id":meta["scenario_id"],"mode":mode,"level":level+1,"repeat":repeat+1,"site_count":meta["site_count"],"month":month,"bin":b,"lower_km":edges[b],"upper_km":edges[b+1],"bias":float(values["sum"][b]/values["N"][b]) if values["N"][b] else np.nan,"N":int(values["N"][b])})
    result={"scenario_id":meta["scenario_id"],"mode":mode,"level":level+1,"target_bin":meta["target_bin"],"distance_label_km":meta["distance_label_km"],"repeat":repeat+1,"site_count":meta["site_count"],"test_days":len(days),"evaluation_cells":int(evaluation.sum()),"max_distance_km":float(distance[evaluation].max()),"in_range_evaluation_cells":int((evaluation&(distance<edges[-1])).sum()),"training_evaluation_overlap":0,"evaluation_seconds":time.time()-started,"bins":[{"bin":b,"lower_km":edges[b],"upper_km":edges[b+1],"bias":float(total_sum[b]/total_n[b]) if total_n[b] else np.nan,"N":int(total_n[b])} for b in range(len(total_sum))],"monthly":rows}
    write_json(output,result);return result


def aggregate(mode,selected):
    results=[json.loads(scenario_output(mode,l,r).read_text()) for l,r in selected];edges=np.asarray(DISTANCE_EDGES_KM,float);rng=np.random.default_rng(RANDOM_SEED+8801);rows=[];boot_matrix=[]
    for b in range(len(edges)-1):
        relevant=[result for result in results if result.get("target_bin")==b]
        scene=[next(x for x in result["bins"] if x["bin"]==b) for result in relevant]
        scene=[x for x in scene if np.isfinite(x["bias"])]
        point=float(np.mean([x["bias"] for x in scene])) if scene else np.nan
        reps=[]
        for _ in range(BOOTSTRAP_REPLICATES):
            sampled=rng.choice(relevant,len(relevant),replace=True) if relevant else [];values=[]
            for result in sampled:
                month_map={row["month"]:row["bias"] for row in result["monthly"] if row["bin"]==b and np.isfinite(row["bias"])}
                months=list(month_map)
                if months:
                    sampled_months=rng.choice(months,len(months),replace=True);values.append(float(np.mean([month_map[m] for m in sampled_months])))
            reps.append(float(np.mean(values)) if values else np.nan)
        reps=np.asarray(reps,float);boot_matrix.append(reps);finite=reps[np.isfinite(reps)];valid_repeats=len({result["repeat"] for result in relevant if any(x["bin"]==b and np.isfinite(x["bias"]) for x in result["bins"])});site_counts=sorted({result["site_count"] for result in relevant})
        rows.append({"bin":b,"distance_label_km":f"{edges[b]:g}-{edges[b+1]:g}","lower_km":edges[b],"upper_km":edges[b+1],"land_bias":point,"land_bias_ci95_low":float(np.quantile(finite,.025)) if finite.size else np.nan,"land_bias_ci95_high":float(np.quantile(finite,.975)) if finite.size else np.nan,"calibrated_site_count":site_counts[0] if len(site_counts)==1 else np.nan,"effective_scenarios":len(scene),"total_scenarios":len(relevant),"effective_repeats":valid_repeats,"N":int(sum(x["N"] for x in scene)),"max_distance_km":max((result["max_distance_km"] for result in relevant),default=np.nan),"common_support":valid_repeats==3 and len(scene)==3})
    write_csv(METRIC_DIR/f"random_land_bias_{mode}.csv",rows);np.save(METRIC_DIR/f"random_land_bias_bootstrap_{mode}.npy",np.asarray(boot_matrix),allow_pickle=False);write_json(METRIC_DIR/f"random_land_bias_summary_{mode}.json",{"mode":mode,"scenarios":len(results),"aggregation":"one calibrated density per bin; three random networks equally weighted","uncertainty":"random-network x month stratified bootstrap","bootstrap_replicates":BOOTSTRAP_REPLICATES,"rows":rows});return rows


def main():
    p=argparse.ArgumentParser();p.add_argument("--mode",choices=("pilot","full"),default="pilot");p.add_argument("--levels");p.add_argument("--repeats");p.add_argument("--device",choices=("auto","cpu","cuda"),default="auto");p.add_argument("--days",type=int);p.add_argument("--n-estimators",type=int);p.add_argument("--force",action="store_true");a=p.parse_args();levels=[int(x)-1 for x in a.levels.split(",")] if a.levels else None;repeats=[int(x)-1 for x in a.repeats.split(",")] if a.repeats else None;selected=design(a.mode,levels,repeats);log=logger("evaluate_bias")
    for l,r in selected:result=evaluate_one(a.mode,l,r,a.device,a.force,a.days,a.n_estimators);log.info("Evaluated %s",result["scenario_id"])
    aggregate(a.mode,selected)
if __name__=="__main__":main()
