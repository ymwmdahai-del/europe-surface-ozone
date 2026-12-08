#!/usr/bin/env python3
"""Cache maximum-network train/valid samples for each random repeat."""
from __future__ import annotations
import argparse, json, shutil
import numpy as np
from common import hash_array, load_feature_store, logger, read_splits, write_json
from config import FEATURES, NETWORK_DIR, N_REPEATS, PILOT_DAYS, PILOT_LEVELS, SAMPLE_DIR
from generate_networks import generate


def build_repeat(repeat:int,mode:str,force=False,days_limit=None):
    generate(); sequence=np.load(NETWORK_DIR/f"repeat_{repeat+1:02d}_sequence.npy")
    import csv
    with (NETWORK_DIR/"density_manifest.csv").open(encoding="utf-8") as f: rows=list(csv.DictReader(f))
    levels=PILOT_LEVELS if mode=="pilot" else range(len({int(r["level"]) for r in rows}))
    maximum=max(int(r["site_count"]) for r in rows if int(r["repeat"])==repeat+1 and int(r["level"])-1 in levels);sequence=sequence[:maximum]
    root=SAMPLE_DIR/mode/f"repeat_{repeat+1:02d}"; manifest=root/"manifest.json"; signature=hash_array(sequence); limit=days_limit if days_limit is not None else (PILOT_DAYS if mode=="pilot" else None)
    if manifest.exists() and not force:
        old=json.loads(manifest.read_text());
        if old.get("network_sha256")==signature and old.get("days_limit")==limit:return old
    if force and root.exists(): shutil.rmtree(root)
    lookup=np.zeros(420*700,bool);lookup[sequence]=True; splits=read_splits(); summary={"mode":mode,"repeat":repeat+1,"maximum_sites":int(sequence.size),"network_sha256":signature,"days_limit":limit,"features":FEATURES,"splits":{}}
    Store=load_feature_store()
    with Store() as store:
        for split in ("train","valid"):
            days=splits[split][:limit] if limit else splits[split]; out=root/split;out.mkdir(parents=True,exist_ok=True);total=0
            for day in days:
                path=out/f"{day.isoformat()}.npz"
                X,y,valid=store.matrix(day);cells=np.flatnonzero(valid&lookup);tmp=path.with_suffix(".npz.tmp")
                with tmp.open("wb") as f:np.savez(f,X=X[cells].astype(np.float32,copy=False),y=y[cells].astype(np.float32,copy=False),cells=cells.astype(np.int32))
                tmp.replace(path);total+=cells.size
            summary["splits"][split]={"days":len(days),"samples":int(total)}
    write_json(manifest,summary);return summary


def main():
    p=argparse.ArgumentParser();p.add_argument("--mode",choices=("pilot","full"),default="pilot");p.add_argument("--repeats");p.add_argument("--days",type=int);p.add_argument("--force",action="store_true");a=p.parse_args(); repeats=[int(x)-1 for x in a.repeats.split(",")] if a.repeats else ([0] if a.mode=="pilot" else range(N_REPEATS));log=logger("build_samples")
    for r in repeats:log.info("repeat=%d %s",r+1,build_repeat(r,a.mode,a.force,a.days)["splits"])
if __name__=="__main__":main()
