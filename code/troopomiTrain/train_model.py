#!/usr/bin/env python3
"""Train the real-station TROPOMI XGBoost model."""
from __future__ import annotations
import argparse, importlib.metadata, traceback
import numpy as np
from xgboost import XGBRegressor
from config import *
from common import feature_hash, setup_logging, write_json
from build_samples import build_samples

def cuda_available():
    try:
        x=np.arange(8,dtype=np.float32).reshape(-1,1);XGBRegressor(n_estimators=1,max_depth=1,tree_method="hist",device="cuda",n_jobs=1).fit(x,x.ravel());return True
    except Exception:return False

def train_model(mode="pilot",device="auto",estimators=None,force=False,days=None,workers=4):
    meta_path=MODEL_DIR/f"metadata_{mode}.json";model_path=MODEL_DIR/f"tropomi_real_station_{mode}.json"
    if meta_path.exists() and model_path.exists() and not force:return __import__("json").loads(meta_path.read_text())
    manifest=build_samples(mode,False,days,workers);root=SAMPLE_DIR/mode;Xtr=np.load(root/"train/X.npy",mmap_mode="r");ytr=np.load(root/"train/y.npy",mmap_mode="r");Xva=np.load(root/"valid/X.npy",mmap_mode="r");yva=np.load(root/"valid/y.npy",mmap_mode="r")
    params=dict(XGBOOST_PARAMS);params["n_estimators"]=estimators or (PILOT_ESTIMATORS if mode=="pilot" else FULL_ESTIMATORS);dev=("cuda" if cuda_available() else "cpu") if device=="auto" else device;fallback=None
    try:model=XGBRegressor(**params,device=dev,early_stopping_rounds=100).fit(Xtr,ytr,eval_set=[(Xva,yva)],verbose=False)
    except Exception as exc:
        if dev!="cuda":raise
        fallback={"reason":str(exc),"traceback":traceback.format_exc()};dev="cpu";model=XGBRegressor(**params,device=dev,early_stopping_rounds=100).fit(Xtr,ytr,eval_set=[(Xva,yva)],verbose=False)
    model.save_model(model_path);meta={"model":str(model_path),"mode":mode,"device":dev,"fallback":fallback,"params":params,"best_iteration":getattr(model,"best_iteration",None),"best_score":getattr(model,"best_score",None),"feature_order":FEATURES,"feature_order_sha256":feature_hash(FEATURES),"train_shape":list(Xtr.shape),"valid_shape":list(Xva.shape),"sample_manifest":manifest,"versions":{x:importlib.metadata.version(x) for x in ("xgboost","numpy","scikit-learn")}};write_json(meta_path,meta);return meta

def main():
    p=argparse.ArgumentParser();p.add_argument("--mode",choices=("pilot","full"),default="pilot");p.add_argument("--device",choices=("auto","cpu","cuda"),default="auto");p.add_argument("--n-estimators",type=int);p.add_argument("--days",type=int);p.add_argument("--workers",type=int,default=4);p.add_argument("--force",action="store_true");a=p.parse_args();m=train_model(a.mode,a.device,a.n_estimators,a.force,a.days,a.workers);setup_logging("train").info("best=%s",m["best_iteration"])
if __name__=="__main__":main()
