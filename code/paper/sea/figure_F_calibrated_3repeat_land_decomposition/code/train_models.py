#!/usr/bin/env python3
"""Materialize nested random-network samples and train resumable XGBoost models."""
from __future__ import annotations
import argparse,csv,json,shutil,time,traceback
import numpy as np
from numpy.lib.format import open_memmap
from xgboost import XGBRegressor
from build_samples import build_repeat
from common import hash_array,logger,write_json
from config import (FEATURES,FULL_ESTIMATORS,MATERIALIZED_DIR,MODEL_DIR,NETWORK_DIR,
                    N_LEVELS,N_REPEATS,PILOT_ESTIMATORS,PILOT_LEVELS,PILOT_REPEATS,RANDOM_SEED,SAMPLE_DIR,
                    XGBOOST_PARAMS,scenario_id)
from generate_networks import generate


def design(mode,levels=None,repeats=None):
    ls=list(PILOT_LEVELS if mode=="pilot" else range(N_LEVELS)) if levels is None else levels; rs=list(PILOT_REPEATS if mode=="pilot" else range(N_REPEATS)) if repeats is None else repeats
    return [(l,r) for r in rs for l in ls]


def count_for(level,repeat):
    generate()
    with (NETWORK_DIR/"density_manifest.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if int(row["level"])==level+1 and int(row["repeat"])==repeat+1:return int(row["site_count"])
    raise KeyError((level,repeat))


def design_row(level,repeat):
    generate()
    with (NETWORK_DIR/"density_manifest.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if int(row["level"])==level+1 and int(row["repeat"])==repeat+1:return row
    raise KeyError((level,repeat))


def materialize(mode,level,repeat,force=False):
    sid=scenario_id(level,repeat,mode);root=MATERIALIZED_DIR/sid;marker=root/"complete.json";count=count_for(level,repeat);sequence=np.load(NETWORK_DIR/f"repeat_{repeat+1:02d}_sequence.npy")[:count];signature=hash_array(sequence)
    paths={f"{name}_{split}":root/f"{name}_{split}.npy" for split in ("train","valid") for name in ("X","y")}
    if marker.exists() and all(p.exists() for p in paths.values()) and not force:
        meta=json.loads(marker.read_text());
        if meta.get("layout_sha256")==signature:return paths,meta["samples"]
    build_repeat(repeat,mode);root.mkdir(parents=True,exist_ok=True);selected=np.zeros(420*700,bool);selected[sequence]=True;samples={}
    for split in ("train","valid"):
        chunks=sorted((SAMPLE_DIR/mode/f"repeat_{repeat+1:02d}"/split).glob("*.npz"));n=0
        for p in chunks:
            with np.load(p) as d:n+=int(selected[d["cells"]].sum())
        Xo=open_memmap(paths[f"X_{split}"],mode="w+",dtype=np.float32,shape=(n,len(FEATURES)));yo=open_memmap(paths[f"y_{split}"],mode="w+",dtype=np.float32,shape=(n,));offset=0
        for p in chunks:
            with np.load(p) as d:
                keep=selected[d["cells"]];m=int(keep.sum());Xo[offset:offset+m]=d["X"][keep];yo[offset:offset+m]=d["y"][keep];offset+=m
        Xo.flush();yo.flush();del Xo,yo;samples[split]=n
    write_json(marker,{"scenario_id":sid,"site_count":count,"layout_sha256":signature,"samples":samples});return paths,samples


def cuda_available():
    try:
        X=np.arange(8,dtype=np.float32).reshape(-1,1);XGBRegressor(n_estimators=1,max_depth=1,tree_method="hist",device="cuda",n_jobs=1).fit(X,X.ravel());return True
    except Exception:return False


def train_one(mode,level,repeat,device_request="auto",force=False,estimators=None):
    sid=scenario_id(level,repeat,mode);out=MODEL_DIR/sid;complete=out/"complete.json"
    if complete.exists() and not force:return json.loads(complete.read_text())
    paths,samples=materialize(mode,level,repeat,force);Xtr=np.load(paths["X_train"],mmap_mode="r");ytr=np.load(paths["y_train"],mmap_mode="r");Xva=np.load(paths["X_valid"],mmap_mode="r");yva=np.load(paths["y_valid"],mmap_mode="r")
    params=dict(XGBOOST_PARAMS);params["n_estimators"]=estimators or (PILOT_ESTIMATORS if mode=="pilot" else FULL_ESTIMATORS);params["random_state"]=RANDOM_SEED;device=("cuda" if cuda_available() else "cpu") if device_request=="auto" else device_request;started=time.time();fallback=None
    def fit(dev):
        m=XGBRegressor(**params,device=dev);m.fit(Xtr,ytr,eval_set=[(Xva,yva)],verbose=False);return m
    try:model=fit(device)
    except Exception as exc:
        if device!="cuda":raise
        fallback={"reason":str(exc),"traceback":traceback.format_exc()};device="cpu";model=fit(device)
    target=design_row(level,repeat);out.mkdir(parents=True,exist_ok=True);model.save_model(out/"model.json");meta={"scenario_id":sid,"mode":mode,"level":level+1,"target_bin":int(target["target_bin"]),"distance_label_km":target["distance_label_km"],"repeat":repeat+1,"site_count":count_for(level,repeat),"samples":samples,"device":device,"fallback":fallback,"params":params,"features":FEATURES,"layout_sha256":target["layout_sha256"],"training_seconds":time.time()-started,"model":str(out/"model.json")};write_json(out/"metadata.json",meta);write_json(complete,meta);return meta


def main():
    p=argparse.ArgumentParser();p.add_argument("--mode",choices=("pilot","full"),default="pilot");p.add_argument("--levels");p.add_argument("--repeats");p.add_argument("--device",choices=("auto","cpu","cuda"),default="auto");p.add_argument("--n-estimators",type=int);p.add_argument("--force",action="store_true");a=p.parse_args();levels=[int(x)-1 for x in a.levels.split(",")] if a.levels else None;repeats=[int(x)-1 for x in a.repeats.split(",")] if a.repeats else None;log=logger("train_models")
    for l,r in design(a.mode,levels,repeats):log.info("Completed %s",train_one(a.mode,l,r,a.device,a.force,a.n_estimators)["scenario_id"])
if __name__=="__main__":main()
