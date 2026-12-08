#!/usr/bin/env python3
"""Train base, shared-feature, adaptation, buffer and regional-control XGBoost models."""
from __future__ import annotations

import argparse
import json

import numpy as np
from xgboost import XGBRegressor

from build_samples import build as build_samples
from common import feature_hash, setup_logging, sha256_file, write_json
from config import (FEATURES, FULL_ESTIMATORS, MODEL_DIR, PILOT_ESTIMATORS,
                    SAMPLE_DIR, SHARED_FEATURES, SITE_DIR, XGBOOST_PARAMS)


def load_split(mode: str, layout: str, split: str, columns: list[int]) -> tuple[np.ndarray,np.ndarray]:
    paths=sorted((SAMPLE_DIR/mode/layout/split).glob("*.npz")); xs=[]; ys=[]
    if not paths: raise FileNotFoundError(f"No samples: {mode}/{layout}/{split}")
    for path in paths:
        with np.load(path) as data: xs.append(data["X"][:,columns]); ys.append(data["y"])
    return np.concatenate(xs),np.concatenate(ys)


def train(mode: str="pilot", device: str="cpu", force: bool=False, n_estimators: int|None=None, days_per_split: int|None=None) -> dict:
    logger=setup_logging("train_models"); build_samples(mode,days_per_split=days_per_split)
    estimators=n_estimators or (PILOT_ESTIMATORS if mode=="pilot" else FULL_ESTIMATORS)
    layouts=sorted(path.stem[7:] for path in SITE_DIR.glob("layout_*.npy")); specs=[(layout,"full",FEATURES) for layout in layouts]+[("uk_0","shared",SHARED_FEATURES)]
    manifest=SAMPLE_DIR/mode/"manifest.json"; manifest_hash=sha256_file(manifest); results={}
    for layout,feature_set,names in specs:
        key=f"{layout}__{feature_set}"; model_path=MODEL_DIR/f"model_{key}_{mode}.json"; meta_path=MODEL_DIR/f"metadata_{key}_{mode}.json"
        if model_path.exists() and meta_path.exists() and not force:
            cached=json.loads(meta_path.read_text());
            if cached.get("sample_manifest_sha256")==manifest_hash and cached.get("n_estimators")==estimators: results[key]=cached; continue
        columns=[FEATURES.index(name) for name in names]; X_train,y_train=load_split(mode,layout,"train",columns); X_valid,y_valid=load_split(mode,layout,"valid",columns)
        params=dict(XGBOOST_PARAMS); params["n_estimators"]=estimators; params["device"]=device
        model=XGBRegressor(**params,early_stopping_rounds=min(100,max(5,estimators//5)))
        model.fit(X_train,y_train,eval_set=[(X_valid,y_valid)],verbose=False); model.save_model(model_path)
        metadata={"layout":layout,"feature_set":feature_set,"feature_names":names,"feature_order_sha256":feature_hash(names),
                  "layout_sha256":sha256_file(SITE_DIR/f"layout_{layout}.npy"),"sample_manifest_sha256":manifest_hash,
                  "n_estimators":estimators,"best_iteration":getattr(model,"best_iteration",None),"best_score":getattr(model,"best_score",None),
                  "train_shape":list(X_train.shape),"valid_shape":list(X_valid.shape),"model":str(model_path),
                  "training_contract":"CAMS 0 m O3 at mapped real-station cells; fixed UK tests excluded"}
        write_json(meta_path,metadata); results[key]=metadata; logger.info("Trained %s",key)
    write_json(MODEL_DIR/f"model_index_{mode}.json",results); return results


def main()->int:
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--mode",choices=("pilot","full"),default="pilot"); parser.add_argument("--device",choices=("cpu","cuda"),default="cpu"); parser.add_argument("--n-estimators",type=int); parser.add_argument("--force",action="store_true"); args=parser.parse_args()
    if args.mode=="full" and args.n_estimators is not None: parser.error("full mode fixes estimator count")
    train(args.mode,args.device,args.force,args.n_estimators); return 0

if __name__=="__main__": raise SystemExit(main())
