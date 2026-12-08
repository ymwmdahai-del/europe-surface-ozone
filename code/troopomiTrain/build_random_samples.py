#!/usr/bin/env python3
"""Build reproducible random station-day record splits for ordinary O3 imputation."""
from __future__ import annotations
import argparse, json, shutil
from pathlib import Path
import numpy as np
from config import *
from common import feature_hash, read_date_splits, setup_logging, write_json
from build_samples import StationFeatureStore
from collocate_tropomi import collocate

SPLITS=("train","valid","test")
def all_days(limit=None):
    values=sorted(set().union(*read_date_splits().values()))
    return values[:limit] if limit else values
def build_samples(mode="pilot",force=False,days=None,workers=4):
    ensure_directories(); limit=days if days is not None else (PILOT_DAYS if mode=="pilot" else None); selected_days=all_days(limit)
    collocate("full",workers,False,limit)
    root=IMPUTATION_SAMPLE_DIR/mode; manifest=root/"manifest.json"
    if manifest.exists() and not force:return json.loads(manifest.read_text(encoding="utf-8"))
    if root.exists():shutil.rmtree(root)
    parts={name:{"X":[],"y":[],"station":[],"date":[]} for name in SPLITS}; rng=np.random.default_rng(RANDOM_SEED+401)
    with StationFeatureStore() as store:
        for number,day in enumerate(selected_days,1):
            X,y,valid=store.matrix(day); index=np.flatnonzero(valid); draws=rng.random(index.size); labels=np.where(draws<RANDOM_SPLIT_FRACTIONS[0],"train",np.where(draws<RANDOM_SPLIT_FRACTIONS[0]+RANDOM_SPLIT_FRACTIONS[1],"valid","test"))
            for name in SPLITS:
                take=index[labels==name]
                if take.size:
                    parts[name]["X"].append(X[take]);parts[name]["y"].append(y[take]);parts[name]["station"].append(take.astype(np.int32));parts[name]["date"].append(np.full(take.size,np.datetime64(day,"D"),dtype="datetime64[D]"))
            if number%30==0:setup_logging("random_samples").info("processed %d/%d days",number,len(selected_days))
    summary={"mode":mode,"split_strategy":"random independent station-date records","seed":RANDOM_SEED+401,"fractions":dict(zip(SPLITS,RANDOM_SPLIT_FRACTIONS)),"feature_order":FEATURES,"feature_order_sha256":feature_hash(FEATURES),"splits":{}}
    for name in SPLITS:
        out=root/name;out.mkdir(parents=True); data=parts[name]
        for key in data:np.save(out/f"{key}.npy",np.concatenate(data[key]),allow_pickle=False)
        summary["splits"][name]={"samples":int(sum(len(x) for x in data["y"])),"days":len(selected_days),"stations":int(np.unique(np.concatenate(data["station"])).size)}
    write_json(manifest,summary);return summary

def main():
    p=argparse.ArgumentParser();p.add_argument("--mode",choices=("pilot","full"),default="pilot");p.add_argument("--days",type=int);p.add_argument("--workers",type=int,default=4);p.add_argument("--force",action="store_true");a=p.parse_args();print(build_samples(a.mode,a.force,a.days,a.workers))
if __name__=="__main__":main()
