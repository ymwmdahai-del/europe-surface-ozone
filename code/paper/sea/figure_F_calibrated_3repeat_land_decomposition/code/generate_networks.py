#!/usr/bin/env python3
"""Calibrate one network density per distance bin and generate three repeats."""
from __future__ import annotations
import argparse,csv,json
import numpy as np
import xarray as xr
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from common import hash_array,logger,sha256_file,write_csv,write_json
from config import (CALIBRATION_CANDIDATES,CALIBRATION_MAX_FRACTION,DISTANCE_EDGES_KM,
                    DOMAIN_FILE,EARTH_RADIUS_KM,MIN_CALIBRATION_CELLS,NETWORK_DIR,
                    N_LEVELS,N_REPEATS,RANDOM_SEED,ensure_directories)
CALIBRATION_VERSION=2

def unit_sphere(lat,lon):
    phi,lam=np.deg2rad(lat),np.deg2rad(lon);c=np.cos(phi)
    return np.column_stack((c*np.cos(lam),c*np.sin(lam),np.sin(phi)))

def balanced_nested_sequence(lat,lon,maximum,seed):
    xyz=unit_sphere(lat,lon);n=len(lat);rng=np.random.default_rng(seed);selected=np.empty(maximum,np.int64);used=np.zeros(n,bool)
    selected[0]=int(rng.integers(n));used[selected[0]]=True;size=1;pool_target=min(n,max(4096,int(np.sqrt(n)*16)))
    while size<maximum:
        available=np.flatnonzero(~used);pool_size=min(pool_target,available.size);pool=available if pool_size==available.size else rng.choice(available,pool_size,replace=False)
        nearest=cKDTree(xyz[selected[:size]]).query(xyz[pool],workers=-1)[0]**2;take=min(64,maximum-size,pool.size)
        for _ in range(take):
            k=min(8,nearest.size);top=np.argpartition(nearest,-k)[-k:];cutoff=nearest[top].max()*.98;choices=top[nearest[top]>=cutoff];pos=int(rng.choice(choices));candidate=int(pool[pos])
            selected[size]=candidate;used[candidate]=True;size+=1;np.minimum(nearest,np.sum((xyz[pool]-xyz[candidate])**2,axis=1),out=nearest);nearest[used[pool]]=-1
    return selected

def calibration_counts(n_candidates):
    maximum=max(N_LEVELS,int(np.floor(n_candidates*CALIBRATION_MAX_FRACTION)));geometric=np.rint(np.geomspace(1,maximum,CALIBRATION_CANDIDATES)).astype(int)
    anchors=np.array([1,2,3,4,5,7,10,15,20,30,50,80,120,200,400,800,1600,3200,6400,12000,24000,maximum])
    return np.unique(np.clip(np.r_[geometric,anchors],1,maximum))

def station_counts(n):
    counts=calibration_counts(n)
    if counts.size<N_LEVELS:raise AssertionError("Not enough calibration candidates")
    return counts

def distances_to_sites(xyz,cells):
    chord=cKDTree(xyz[cells]).query(xyz,workers=-1)[0]
    return 2*EARTH_RADIUS_KM*np.arcsin(np.clip(chord/2,0,1))

def nearest_stats(xyz):
    if len(xyz)<2:return {k:np.nan for k in ("nn_mean_km","nn_median_km","nn_q05_km","nn_q95_km")}
    chord=cKDTree(xyz).query(xyz,k=2)[0][:,1];d=2*EARTH_RADIUS_KM*np.arcsin(np.clip(chord/2,0,1))
    return {"nn_mean_km":float(d.mean()),"nn_median_km":float(np.median(d)),"nn_q05_km":float(np.quantile(d,.05)),"nn_q95_km":float(np.quantile(d,.95))}

def load_domain():
    with xr.open_dataset(DOMAIN_FILE) as ds:lat=np.asarray(ds.lat,float);lon=np.asarray(ds.lon,float);mask=np.asarray(ds.training_candidate_land,bool)
    return lat,lon,mask

def select_bin_densities(candidate_counts,support):
    n_bins=len(DISTANCE_EDGES_KM)-1;score=np.full((n_bins,len(candidate_counts)),-1e12,float)
    for b in range(n_bins):
        for j,count in enumerate(candidate_counts):
            values=np.array([support[(r,int(count))][b] for r in range(N_REPEATS)],float)
            if np.all(values>=MIN_CALIBRATION_CELLS):
                totals=np.array([support[(r,int(count))]["evaluation_cells"] for r in range(N_REPEATS)]);fractions=values/totals
                score[b,j]=np.log(np.median(fractions)+1e-15)-.05*np.std(fractions)/(np.mean(fractions)+1e-15)
    missing=np.flatnonzero(np.max(score,axis=1)<-1e11)
    if missing.size:
        labels=[f"{DISTANCE_EDGES_KM[b]:g}-{DISTANCE_EDGES_KM[b+1]:g}" for b in missing];raise RuntimeError(f"No 3/3-repeat support for bins: {labels}")
    rows,cols=linear_sum_assignment(-score)
    if len(rows)!=n_bins or np.any(score[rows,cols]<-1e11):raise RuntimeError("Cannot assign unique supported density to every bin")
    return {int(b):int(candidate_counts[j]) for b,j in zip(rows,cols)}

def generate(force=False):
    ensure_directories();design_path=NETWORK_DIR/"design.json";manifest_path=NETWORK_DIR/"density_manifest.csv";candidate_path=NETWORK_DIR/"calibration_candidates.csv"
    lat,lon,mask=load_domain();flat=np.flatnonzero(mask.ravel());edges=np.asarray(DISTANCE_EDGES_KM,float);xyz=unit_sphere(lat[flat//lon.size],lon[flat%lon.size]);candidates=calibration_counts(flat.size);signature=sha256_file(DOMAIN_FILE)
    contract={"version":CALIBRATION_VERSION,"domain_sha256":signature,"candidate_cells":int(flat.size),"distance_edges_km":list(DISTANCE_EDGES_KM),"repeats":N_REPEATS,"candidate_counts":candidates.tolist()}
    if design_path.exists() and manifest_path.exists() and candidate_path.exists() and not force:
        old=json.loads(design_path.read_text())
        if all(old.get(k)==v for k,v in contract.items()):
            with manifest_path.open(encoding="utf-8") as f:return list(csv.DictReader(f))
    support={};candidate_rows=[];sequences=[]
    for repeat in range(N_REPEATS):
        local=balanced_nested_sequence(lat[flat//lon.size],lon[flat%lon.size],int(candidates[-1]),RANDOM_SEED+1009*repeat);cells=flat[local];sequences.append(cells);np.save(NETWORK_DIR/f"repeat_{repeat+1:02d}_sequence.npy",cells,allow_pickle=False)
        for count in candidates:
            chosen=local[:count];evaluation=np.ones(flat.size,bool);evaluation[chosen]=False;distance=distances_to_sites(xyz,chosen);valid=distance[evaluation];in_range=valid<edges[-1];bin_ids=np.digitize(valid[in_range],edges[1:-1]);counts=np.bincount(bin_ids,minlength=len(edges)-1)[:len(edges)-1]
            support[(repeat,int(count))]={**{b:int(counts[b]) for b in range(len(counts))},"evaluation_cells":int(evaluation.sum()),"max_distance_km":float(valid.max()),"q995_distance_km":float(np.quantile(valid,.995))}
            for b,n_cells in enumerate(counts):candidate_rows.append({"repeat":repeat+1,"site_count":int(count),"bin":b,"lower_km":edges[b],"upper_km":edges[b+1],"cells":int(n_cells),"evaluation_cells":int(evaluation.sum()),"fraction":float(n_cells/evaluation.sum()),"max_distance_km":float(valid.max()),"q995_distance_km":float(np.quantile(valid,.995))})
    selected=select_bin_densities(candidates,support);manifest=[]
    for b in range(len(edges)-1):
        count=selected[b]
        for repeat,cells in enumerate(sequences):
            values=support[(repeat,count)];chosen=cells[:count]
            chosen_xyz=unit_sphere(lat[chosen//lon.size],lon[chosen%lon.size])
            manifest.append({"level":b+1,"target_bin":b,"distance_label_km":f"{edges[b]:g}-{edges[b+1]:g}","lower_km":edges[b],"upper_km":edges[b+1],"repeat":repeat+1,"site_count":count,"land_fraction":float(count/flat.size),"target_cells":values[b],"evaluation_cells":values["evaluation_cells"],"max_distance_km":values["max_distance_km"],"q995_distance_km":values["q995_distance_km"],**nearest_stats(chosen_xyz),"layout_sha256":hash_array(chosen)})
    write_csv(candidate_path,candidate_rows);write_csv(manifest_path,manifest);write_json(design_path,{**contract,"method":"distance-bin support calibration with randomized balanced nested networks","domain":"module2 training_candidate_land (GBR/IRL excluded)","minimum_cells_per_repeat":MIN_CALIBRATION_CELLS,"target_bin_site_counts":{str(b):selected[b] for b in sorted(selected)},"models_required":N_LEVELS*N_REPEATS,"nested":True});return manifest

def main():
    p=argparse.ArgumentParser();p.add_argument("--force",action="store_true");a=p.parse_args();rows=generate(a.force);logger("generate_networks").info("Generated %d calibrated bin/repeat records",len(rows))
if __name__=="__main__":main()
