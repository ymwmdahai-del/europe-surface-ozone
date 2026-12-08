#!/usr/bin/env python3
"""Create deterministic country-stratified spatial station splits."""
from __future__ import annotations
import csv
from collections import defaultdict
import numpy as np
from config import RANDOM_SEED, SITE_FILE, STATE_DIR, ensure_directories
from common import write_csv, write_json

def create_station_splits(force=False):
    ensure_directories(); out=STATE_DIR/"station_splits.csv"; rows=list(csv.DictReader(SITE_FILE.open(encoding="utf-8")))
    if out.exists() and not force:return list(csv.DictReader(out.open(encoding="utf-8")))
    groups=defaultdict(list)
    for i,r in enumerate(rows):groups[r["natural_earth_country_a3"]].append(i)
    rng=np.random.default_rng(RANDOM_SEED+31); labels=np.full(len(rows),"train",object)
    for indices in groups.values():
        indices=np.asarray(indices); rng.shuffle(indices); nt=max(1,round(len(indices)*.2)) if len(indices)>=5 else 0; nv=max(1,round(len(indices)*.1)) if len(indices)>=10 else 0
        labels[indices[:nt]]="test"; labels[indices[nt:nt+nv]]="valid"
    result=[{"station_index":i,"station_id":r["station_id"],"country_a3":r["natural_earth_country_a3"],"split":labels[i],"latitude":r["latitude"],"longitude":r["longitude"]} for i,r in enumerate(rows)]
    write_csv(out,result); write_json(STATE_DIR/"station_split_summary.json",{k:int(np.sum(labels==k)) for k in ("train","valid","test")});return result
if __name__=="__main__":create_station_splits()
