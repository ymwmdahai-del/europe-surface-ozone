#!/usr/bin/env python3
"""Map QA-filtered daily TROPOMI L2 columns to the baseline 420x700 grid."""
from __future__ import annotations
import argparse, re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import netCDF4, numpy as np, xarray as xr
from scipy.spatial import cKDTree
from config import *
from common import chord_to_km, setup_logging, unit_sphere, write_json
from collocate_tropomi import read_days
DATE_RE=re.compile(r"_(20\d{6})T")
def groups(folder):
    out=defaultdict(list)
    for p in (TROPOMI_DIR/folder).glob("*.nc"):
        if m:=DATE_RE.search(p.name):out[m.group(1)].append(p)
    return out
def orbit(path,spec,tree):
    with netCDF4.Dataset(path) as root:
        p=root.groups["PRODUCT"];lat=np.asarray(p["latitude"][0],np.float32);lon=np.asarray(p["longitude"][0],np.float32);box=np.isfinite(lat)&np.isfinite(lon)&(lat>=29.5)&(lat<=72.5)&(lon>=-25.5)&(lon<=45.5);rows=np.flatnonzero(box.any(1))
        if not rows.size:return None
        lo,hi=int(rows[0]),int(rows[-1])+1;lat,lon,box=lat[lo:hi],lon[lo:hi],box[lo:hi];qa=np.asarray(p["qa_value"][0,lo:hi],np.float32);val=np.asarray(p[spec["variable"]][0,lo:hi],np.float32)
    ok=box&np.isfinite(qa)&(qa>=spec["qa"])&np.isfinite(val)&(val>=0)
    if not ok.any():return None
    distance,index=tree.query(unit_sphere(lat[ok],lon[ok]),k=1);distance=chord_to_km(distance);keep=distance<=COLLOCATION_RADIUS_KM
    return index[keep],distance[keep],val[ok][keep]/DU_MOL_M2
def process(task):
    token,name,spec,paths,xyz,shape=task;tree=cKDTree(xyz);value=np.full(xyz.shape[0],np.nan,np.float32);distance=np.full(xyz.shape[0],np.nan,np.float32);unreadable=[]
    for path in paths:
        try:result=orbit(path,spec,tree)
        except (OSError,KeyError,ValueError) as exc:unreadable.append({"path":str(path),"error":repr(exc)});continue
        if result is None:continue
        idx,dist,val=result;order=np.argsort(dist);idx,dist,val=idx[order],dist[order],val[order];unique,pos=np.unique(idx,return_index=True);better=~np.isfinite(distance[unique])|(dist[pos]<distance[unique]);chosen=unique[better];source=pos[better];value[chosen]=val[source];distance[chosen]=dist[source]
    out=GRID_COLLOCATION_DIR/f"{name}_{token}.npz";tmp=out.with_suffix(".npz.tmp")
    with tmp.open("wb") as f:np.savez_compressed(f,value=value.reshape(shape),distance_km=distance.reshape(shape),source_files=len(paths))
    tmp.replace(out);return token,name,int(np.isfinite(value).sum()),unreadable
def collocate_grid(mode="pilot",workers=4,force=False,days=None):
    ensure_directories();static=xr.open_dataset(BASELINE_CACHE/"static_features.nc");lat,lon=np.asarray(static.lat),np.asarray(static.lon);static.close();shape=(len(lat),len(lon));glat,glon=np.meshgrid(lat,lon,indexing="ij");xyz=unit_sphere(glat.ravel(),glon.ravel());wanted={d.strftime("%Y%m%d") for d in read_days(mode,days)};tasks=[]
    for name,spec in TROPOMI_PRODUCTS.items():
        files=groups(spec["folder"])
        for token in sorted(wanted):
            out=GRID_COLLOCATION_DIR/f"{name}_{token}.npz"
            if force or not out.exists():tasks.append((token,name,spec,files.get(token,[]),xyz,shape))
    log=setup_logging("grid_collocate");results=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,result in enumerate(pool.map(process,tasks,chunksize=1),1):
            results.append(result)
            if i%10==0 or i==len(tasks):log.info("grid collocation %d/%d",i,len(tasks))
    summary={"mode":mode,"grid_shape":list(shape),"radius_km":COLLOCATION_RADIUS_KM,"tasks":len(tasks),"results":[{"date":d,"feature":f,"cells":n,"unreadable_files":bad} for d,f,n,bad in results],"unreadable_file_count":sum(len(x[3]) for x in results)};write_json(STATE_DIR/f"grid_collocation_{mode}.json",summary);return summary
def main():
 p=argparse.ArgumentParser();p.add_argument("--mode",choices=("pilot","full"),default="pilot");p.add_argument("--days",type=int);p.add_argument("--workers",type=int,default=4);p.add_argument("--force",action="store_true");a=p.parse_args();collocate_grid(a.mode,a.workers,a.force,a.days)
if __name__=="__main__":main()
