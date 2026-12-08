#!/usr/bin/env python3
"""QA-filter and collocate daily TROPOMI L2 pixels to real O3 stations."""
from __future__ import annotations
import argparse, csv, json, re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
import netCDF4
import numpy as np
from scipy.spatial import cKDTree
from config import *
from common import chord_to_km, setup_logging, unit_sphere, write_json

DATE_RE=re.compile(r"_(20\d{6})T")
def station_table():
    rows=list(csv.DictReader(SITE_FILE.open(encoding="utf-8")))
    return rows,np.array([float(x["latitude"]) for x in rows]),np.array([float(x["longitude"]) for x in rows])
def grouped_files(folder):
    out=defaultdict(list)
    for p in (TROPOMI_DIR/folder).glob("*.nc"):
        m=DATE_RE.search(p.name)
        if m: out[m.group(1)].append(p)
    return out

def read_orbit(path,spec,station_tree):
    with netCDF4.Dataset(path) as root:
        p=root.groups["PRODUCT"]; lat=np.asarray(p["latitude"][0],np.float32); lon=np.asarray(p["longitude"][0],np.float32)
        # Restrict before loading the science field; the source orbit is much larger than Europe.
        box=np.isfinite(lat)&np.isfinite(lon)&(lat>=29.5)&(lat<=72.5)&(lon>=-25.5)&(lon<=45.5)
        rows=np.flatnonzero(box.any(axis=1))
        if not rows.size:return None
        lo,hi=int(rows[0]),int(rows[-1])+1; lat=lat[lo:hi]; lon=lon[lo:hi]; box=box[lo:hi]
        qa=np.asarray(p["qa_value"][0,lo:hi],np.float32); val=np.asarray(p[spec["variable"]][0,lo:hi],np.float32)
    ok=box&np.isfinite(qa)&(qa>=spec["qa"])&np.isfinite(val)&(val>=0)
    if not ok.any():return None
    xyz=unit_sphere(lat[ok],lon[ok]); dist,index=station_tree.query(xyz,k=1); km=chord_to_km(dist); keep=km<=COLLOCATION_RADIUS_KM
    return index[keep],km[keep],val[ok][keep]/DU_MOL_M2

def process_day(task):
    token,feature,spec,paths,station_xyz=task; tree=cKDTree(station_xyz); n=len(station_xyz); best=np.full(n,np.inf,np.float32); values=np.full(n,np.nan,np.float32); accepted=0; unreadable=[]
    for path in paths:
        try: result=read_orbit(path,spec,tree)
        except (OSError, KeyError, ValueError) as exc:
            unreadable.append({"path":str(path),"error":repr(exc)}); continue
        if result is None:continue
        idx,km,val=result; accepted+=len(idx)
        # Sort by distance so the first occurrence per station is its nearest pixel.
        order=np.argsort(km); idx,km,val=idx[order],km[order],val[order]; unique,pos=np.unique(idx,return_index=True); nearer=km[pos]<best[unique]; chosen=unique[nearer]; source=pos[nearer]; best[chosen]=km[source]; values[chosen]=val[source]
    out=COLLOCATION_DIR/f"{feature}_{token}.npz"; tmp=out.with_suffix(".npz.tmp")
    with tmp.open("wb") as f:np.savez_compressed(f,value=values,distance_km=np.where(np.isfinite(best),best,np.nan),source_files=len(paths),accepted_pixels=accepted)
    tmp.replace(out); return token,feature,int(np.isfinite(values).sum()),unreadable

def collocate(mode="pilot",workers=4,force=False,days=None):
    ensure_directories(); rows,lat,lon=station_table(); xyz=unit_sphere(lat,lon); wanted={d.strftime("%Y%m%d") for d in read_days(mode,days)}; tasks=[]
    for feature,spec in TROPOMI_PRODUCTS.items():
        groups=grouped_files(spec["folder"])
        for token in sorted(wanted):
            out=COLLOCATION_DIR/f"{feature}_{token}.npz"
            if not out.exists() or force: tasks.append((token,feature,spec,groups.get(token,[]),xyz))
    state_path=STATE_DIR/f"collocation_{mode}.json"
    if not tasks and state_path.exists():return json.loads(state_path.read_text(encoding="utf-8"))
    log=setup_logging("collocate"); results=[]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i,r in enumerate(ex.map(process_day,tasks,chunksize=1),1):
            results.append(r)
            if i%20==0 or i==len(tasks):log.info("collocation %d/%d",i,len(tasks))
    summary={"mode":mode,"stations":len(rows),"radius_km":COLLOCATION_RADIUS_KM,"tasks":len(tasks),"results":[{"date":a,"feature":b,"stations":c,"unreadable_files":bad} for a,b,c,bad in results],"unreadable_file_count":sum(len(r[3]) for r in results)}; write_json(state_path,summary); return summary

def read_days(mode,limit=None):
    from common import read_date_splits
    n=limit if limit is not None else (PILOT_DAYS if mode=="pilot" else None); selected=set()
    for values in read_date_splits().values(): selected.update(values[:n] if n else values)
    selected.update(day-timedelta(days=1) for day in list(selected))
    return sorted(selected)

def main():
    p=argparse.ArgumentParser();p.add_argument("--mode",choices=("pilot","full"),default="pilot");p.add_argument("--workers",type=int,default=4);p.add_argument("--days",type=int);p.add_argument("--force",action="store_true");a=p.parse_args();collocate(a.mode,a.workers,a.force,a.days)
if __name__=="__main__":main()
