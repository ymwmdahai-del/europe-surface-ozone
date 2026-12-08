#!/usr/bin/env python3
"""Compute module-2 decomposition, support diagnostics and transfer experiments."""
from __future__ import annotations

import argparse
import json
from datetime import date

import numpy as np
import xarray as xr
from xgboost import XGBRegressor

from common import StreamingMetrics, atomic_netcdf, load_feature_store, read_splits, setup_logging, write_csv, write_json
from config import (ADAPTATION_LEVELS, BOOTSTRAP_REPLICATES, BUFFER_KM, DISTANCE_EDGES_KM,
                    DOMAIN_DIR, FEATURES, METRIC_DIR, MODEL_DIR, RANDOM_SEED, SAMPLE_DIR,
                    SHARED_FEATURES, SITE_DIR)
from map_stations import haversine_km
from train_models import train


def load_model(mode: str, layout: str, feature_set: str="full") -> XGBRegressor:
    model=XGBRegressor(); model.load_model(MODEL_DIR/f"model_{layout}__{feature_set}_{mode}.json"); return model


def distance_to_cells(lat: np.ndarray,lon: np.ndarray,cells: np.ndarray)->np.ndarray:
    from scipy.spatial import cKDTree
    yy,xx=np.meshgrid(lat,lon,indexing="ij")
    def xyz(a,b):
        a,b=np.deg2rad(a),np.deg2rad(b); c=np.cos(a); return np.column_stack((c*np.cos(b),c*np.sin(b),np.sin(a)))
    source=xyz(yy.ravel()[cells],xx.ravel()[cells]); chord,_=cKDTree(source).query(xyz(yy.ravel(),xx.ravel()),workers=-1)
    return (6371.0088*2*np.arcsin(np.clip(chord/2,0,1))).reshape(yy.shape).astype(np.float32)


def bootstrap_blocks(values: np.ndarray,dates:list[date],rng)->tuple[float,float]:
    values=np.asarray(values,float); months=np.array([f"{d.year:04d}-{d.month:02d}" for d in dates]); keys=np.unique(months)
    block=np.array([np.nanmean(values[months==key]) for key in keys]); block=block[np.isfinite(block)]
    if block.size<2:return float("nan"),float("nan")
    estimates=rng.choice(block,(BOOTSTRAP_REPLICATES,block.size),replace=True).mean(1); return tuple(map(float,np.quantile(estimates,[.025,.975])))


def training_feature_support(mode:str,feature_names:list[str])->tuple[np.ndarray,np.ndarray,float]:
    columns=[FEATURES.index(x) for x in feature_names]; chunks=[]
    for path in sorted((SAMPLE_DIR/mode/"uk_0"/"train").glob("*.npz")):
        with np.load(path) as data: chunks.append(data["X"][:,columns])
    X=np.concatenate(chunks); mean=np.nanmean(X,0); std=np.nanstd(X,0); std=np.where(std>1e-6,std,1)
    radii=np.sqrt(np.nanmean(((X-mean)/std)**2,axis=1)); return mean,std,float(np.nanquantile(radii,.95))


def evaluate(mode:str="pilot",max_days:int|None=None,force:bool=False,n_estimators:int|None=None,device:str="cpu")->dict:
    logger=setup_logging("evaluate_module2"); summary_path=METRIC_DIR/f"module2_summary_{mode}.json"
    if summary_path.exists() and not force:return json.loads(summary_path.read_text())
    train(mode,device=device,n_estimators=n_estimators,days_per_split=max_days)
    days=read_splits()["test"]; days=days[:(max_days or (2 if mode=="pilot" else len(days)))]
    with xr.open_dataset(DOMAIN_DIR/"module2_domains.nc") as ds:
        lat,lon=np.asarray(ds.lat),np.asarray(ds.lon); land=np.asarray(ds.training_candidate_land,bool).ravel(); ocean=np.asarray(ds.physical_ocean,bool).ravel(); holdout=np.asarray(ds.uk_ireland_holdout_land,bool).ravel()
        gbr=np.asarray(ds.country_GBR,bool).ravel(); irl=np.asarray(ds.country_IRL,bool).ravel(); coast=np.asarray(ds.distance_to_coast_km,float).ravel()
        controls={name[8:]:np.asarray(ds[name],bool).ravel() for name in ds.data_vars if name.startswith("control_")}
    base_cells=np.load(SITE_DIR/"layout_uk_0.npy"); fixed=np.load(SITE_DIR/"uk_fixed_test_cells.npy"); land[base_cells]=False
    distance=distance_to_cells(lat,lon,base_cells).ravel(); land_p95=float(np.quantile(distance[land],.95)); edges=np.asarray(DISTANCE_EDGES_KM,float); labels=[f"{a:g}-{b:g}" for a,b in zip(edges[:-1],edges[1:])]
    bin_id=np.digitize(distance,edges[1:-1]); models={"full":load_model(mode,"uk_0","full"),"shared":load_model(mode,"uk_0","shared")}
    supports={name:training_feature_support(mode,FEATURES if name=="full" else SHARED_FEATURES) for name in models}
    curves={name:{domain:[StreamingMetrics() for _ in labels] for domain in ("land","ocean")} for name in models}
    daily={name:{domain:np.full((len(days),len(labels)),np.nan,np.float32) for domain in ("land","ocean")} for name in models}
    overall={name:{domain:StreamingMetrics() for domain in ("land","ocean","holdout","GBR","IRL")} for name in models}
    shape=(lat.size,lon.size); sums={key:np.zeros(shape,np.float64) for key in ("truth","prediction","residual","domain_residual","di")}; counts=np.zeros(shape,np.int32); aoa_count=np.zeros(shape,np.int32)
    FeatureStore=load_feature_store()
    with FeatureStore() as store:
        for day_i,day in enumerate(days):
            X,y,valid=store.matrix(day)
            for model_name,model in models.items():
                names=FEATURES if model_name=="full" else SHARED_FEATURES; columns=[FEATURES.index(x) for x in names]; prediction=np.full(y.shape,np.nan,np.float32); prediction[valid]=model.predict(X[valid][:,columns])
                for domain_name,mask in (("land",land),("ocean",ocean),("holdout",holdout),("GBR",gbr),("IRL",irl)):
                    selected=valid&mask; overall[model_name][domain_name].update(y[selected],prediction[selected])
                for domain_name,mask in (("land",land),("ocean",ocean)):
                    for j in range(len(labels)):
                        selected=valid&mask&(bin_id==j); curves[model_name][domain_name][j].update(y[selected],prediction[selected])
                        if selected.any(): daily[model_name][domain_name][day_i,j]=np.mean(prediction[selected]-y[selected])
                if model_name=="full":
                    residual=prediction-y; mean,std,threshold=supports[model_name]; z=(X[:,columns]-mean)/std; di=np.sqrt(np.nanmean(z*z,axis=1)); aoa=di<=threshold
                    for key,values in (("truth",y),("prediction",prediction),("residual",residual),("di",di)):
                        field=values.reshape(shape); ok=valid.reshape(shape); sums[key][ok]+=field[ok]
                    counts[valid.reshape(shape)]+=1; aoa_count[(valid&aoa).reshape(shape)]+=1
            logger.info("Base inference %d/%d %s",day_i+1,len(days),day)
    means={key:np.divide(value,counts,out=np.full(shape,np.nan),where=counts>0).astype(np.float32) for key,value in sums.items()}
    rng=np.random.default_rng(RANDOM_SEED+220); curve_rows=[]; decomposition={}
    for model_name in models:
        land_bias=np.array([m.result()["bias"] for m in curves[model_name]["land"]],float); ocean_bias=np.array([m.result()["bias"] for m in curves[model_name]["ocean"]],float)
        base_index=0; base=float(land_bias[base_index]); decomposition[model_name]=[]
        for j,label in enumerate(labels):
            lci=bootstrap_blocks(daily[model_name]["land"][:,j],days,rng); oci=bootstrap_blocks(daily[model_name]["ocean"][:,j],days,rng)
            base_ci=bootstrap_blocks(daily[model_name]["land"][:,base_index],days,rng)
            distance_ci=bootstrap_blocks(daily[model_name]["land"][:,j]-daily[model_name]["land"][:,base_index],days,rng)
            domain_ci=bootstrap_blocks(daily[model_name]["ocean"][:,j]-daily[model_name]["land"][:,j],days,rng)
            common=edges[j]<land_p95; row={"model":model_name,"bin":j,"distance_label_km":label,"lower_km":edges[j],"upper_km":edges[j+1],"common_support":common,
                 "land_bias":land_bias[j],"land_bias_ci95_low":lci[0],"land_bias_ci95_high":lci[1],"ocean_bias":ocean_bias[j],"ocean_bias_ci95_low":oci[0],"ocean_bias_ci95_high":oci[1],
                 "model_base_bias":base,"model_base_bias_ci95_low":base_ci[0],"model_base_bias_ci95_high":base_ci[1],
                 "pure_distance_decay":land_bias[j]-base,"pure_distance_decay_ci95_low":distance_ci[0],"pure_distance_decay_ci95_high":distance_ci[1],
                 "domain_transfer_penalty":ocean_bias[j]-land_bias[j],"domain_transfer_penalty_ci95_low":domain_ci[0],"domain_transfer_penalty_ci95_high":domain_ci[1],
                 "land_N":curves[model_name]["land"][j].result()["N"],"ocean_N":curves[model_name]["ocean"][j].result()["N"]}
            curve_rows.append(row); decomposition[model_name].append(row)
    write_csv(METRIC_DIR/f"bias_decomposition_curves_{mode}.csv",curve_rows)
    centers=(edges[:-1]+edges[1:])/2; full_land=np.array([x["land_bias"] for x in decomposition["full"]]); expected=np.interp(distance,centers,full_land,left=full_land[0],right=full_land[-1])
    domain_residual=means["residual"].ravel()-expected; means["domain_residual"]=domain_residual.reshape(shape).astype(np.float32)
    # Adaptation, distance-buffer, and regional zero-shot experiments all use fixed, never-trained evaluation cells.
    experiment_rows=[]
    experiment_layouts=[f"uk_{x}" for x in ADAPTATION_LEVELS]+[f"uk_buffer_{x}km" for x in BUFFER_KM]+[f"control_{x}_0" for x in controls]
    with FeatureStore() as store:
        for layout in experiment_layouts:
            model=load_model(mode,layout); metric=StreamingMetrics(); daily_bias=[]
            target_cells=fixed if layout.startswith("uk_") else np.flatnonzero(controls[layout[len("control_"):-2]])
            training_cells=np.load(SITE_DIR/f"layout_{layout}.npy"); target_cells=np.setdiff1d(target_cells,training_cells)
            for day in days:
                X,y,valid=store.matrix(day); selected=target_cells[valid[target_cells]]; prediction=model.predict(X[selected]); metric.update(y[selected],prediction); daily_bias.append(float(np.mean(prediction-y[selected])) if selected.size else np.nan)
            result=metric.result(); ci=bootstrap_blocks(np.asarray(daily_bias),days,rng); experiment_rows.append({"experiment":layout,"evaluation_cells":int(target_cells.size),**result,"bias_ci95_low":ci[0],"bias_ci95_high":ci[1]})
    write_csv(METRIC_DIR/f"transfer_experiments_{mode}.csv",experiment_rows)
    out=xr.Dataset({"cams_truth_mean":(("lat","lon"),means["truth"]),"prediction_mean":(("lat","lon"),means["prediction"]),"signed_error_mean":(("lat","lon"),means["residual"]),
                    "domain_transfer_residual":(("lat","lon"),means["domain_residual"]),"DI":(("lat","lon"),means["di"]),"AOA_fraction":(("lat","lon"),np.divide(aoa_count,counts,out=np.full(shape,np.nan),where=counts>0).astype(np.float32)),
                    "distance_to_training_station_km":(("lat","lon"),distance.reshape(shape)),"distance_to_coast_km":(("lat","lon"),coast.reshape(shape)),"valid_test_days":(("lat","lon"),counts)},coords={"lat":lat,"lon":lon})
    out.attrs.update(residual_definition="prediction - CAMS truth",land_common_support_p95_km=land_p95,test_days=len(days),run_mode=mode); atomic_netcdf(out,METRIC_DIR/f"module2_spatial_fields_{mode}.nc")
    summary={"mode":mode,"test_days":len(days),"residual_definition":"prediction - CAMS truth","land_distance_support_p95_km":land_p95,
             "overall":{name:{domain:metric.result() for domain,metric in domains.items()} for name,domains in overall.items()},
             "DI_AOA":{"definition":"RMS standardized multivariate feature distance; AOA threshold is training 95th percentile","thresholds":{k:v[2] for k,v in supports.items()}},
             "decomposition_csv":str(METRIC_DIR/f"bias_decomposition_curves_{mode}.csv"),"transfer_experiments_csv":str(METRIC_DIR/f"transfer_experiments_{mode}.csv")}
    write_json(summary_path,summary); return summary


def main()->int:
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--mode",choices=("pilot","full"),default="pilot"); parser.add_argument("--max-days",type=int); parser.add_argument("--n-estimators",type=int); parser.add_argument("--device",choices=("cpu","cuda"),default="cpu"); parser.add_argument("--force",action="store_true"); args=parser.parse_args()
    if args.mode=="full" and (args.max_days or args.n_estimators):parser.error("full mode forbids limits")
    evaluate(args.mode,args.max_days,args.force,args.n_estimators,args.device); return 0

if __name__=="__main__": raise SystemExit(main())
