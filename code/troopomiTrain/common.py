#!/usr/bin/env python3
"""Shared I/O, metrics, dates and geodesic helpers."""
from __future__ import annotations
import csv, hashlib, json, logging, os, sys
from datetime import date, datetime
from pathlib import Path
from typing import Any
import numpy as np
from config import BASELINE_SPLITS, LOG_DIR, ensure_directories

def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True); tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str, allow_nan=True)+"\n", encoding="utf-8"); os.replace(tmp,path)
def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True); tmp=path.with_suffix(path.suffix+".tmp"); fields=list(rows[0]) if rows else []
    with tmp.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    os.replace(tmp,path)
def feature_hash(names) -> str: return hashlib.sha256("\n".join(names).encode()).hexdigest()
def setup_logging(name: str):
    ensure_directories(); log=logging.getLogger(name); log.setLevel(logging.INFO); log.handlers.clear(); fmt=logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for h in (logging.StreamHandler(sys.stdout),logging.FileHandler(LOG_DIR/f"{name}_{datetime.now():%Y%m%d_%H%M%S}.log")):
        h.setFormatter(fmt); log.addHandler(h)
    return log
def read_date_splits() -> dict[str,list[date]]:
    out={"train":[],"valid":[],"test":[]}
    with BASELINE_SPLITS.open(encoding="utf-8") as f:
        for r in csv.DictReader(f): out[r["split"]].append(date.fromisoformat(r["date"]))
    for v in out.values(): v.sort()
    return out
def unit_sphere(lat,lon):
    p,l=np.deg2rad(lat),np.deg2rad(lon); c=np.cos(p); return np.column_stack((c*np.cos(l),c*np.sin(l),np.sin(p)))
def chord_to_km(chord): return 2*6371.0088*np.arcsin(np.clip(np.asarray(chord)/2,0,1))
def haversine_km(lat1,lon1,lat2,lon2):
    return chord_to_km(np.linalg.norm(unit_sphere(np.asarray(lat1),np.asarray(lon1))-unit_sphere(np.asarray(lat2),np.asarray(lon2)),axis=1))
class StreamingMetrics:
    def __init__(self): self.n=0; self.sy=self.sp=self.sy2=self.sp2=self.syp=self.sse=self.sae=self.sb=0.0
    def update(self,y,p):
        y,p=np.asarray(y,float),np.asarray(p,float); ok=np.isfinite(y)&np.isfinite(p); y,p=y[ok],p[ok]
        if not y.size:return
        e=p-y; self.n+=y.size; self.sy+=y.sum(); self.sp+=p.sum(); self.sy2+=np.dot(y,y); self.sp2+=np.dot(p,p); self.syp+=np.dot(y,p); self.sse+=np.dot(e,e); self.sae+=np.abs(e).sum(); self.sb+=e.sum()
    def result(self):
        if not self.n:return {"N":0,**{k:float("nan") for k in ("MAE","RMSE","bias","R2","Pearson_r")}}
        sst=self.sy2-self.sy*self.sy/self.n; vp=self.sp2-self.sp*self.sp/self.n; cov=self.syp-self.sy*self.sp/self.n
        return {"N":self.n,"MAE":self.sae/self.n,"RMSE":float(np.sqrt(self.sse/self.n)),"bias":self.sb/self.n,"R2":1-self.sse/sst if sst>0 else np.nan,"Pearson_r":cov/np.sqrt(sst*vp) if sst>0 and vp>0 else np.nan}
