#!/usr/bin/env python3
"""Create daily 0.1-degree European O3 imputation fields from the final model."""
from __future__ import annotations
import argparse, json, time
from collections import OrderedDict
from datetime import timedelta
import numpy as np, xarray as xr
from xgboost import XGBRegressor
from config import *
from common import read_date_splits, setup_logging, write_json
from grid_collocate_tropomi import collocate_grid
from train_random_imputation import train
class GridStore:
 def __init__(self):
  self.static=xr.open_dataset(BASELINE_CACHE/"static_features.nc");self.slow={y:xr.open_dataset(baseline_slow(y)) for y in (2023,2024)};self.months=OrderedDict();self.lat=np.asarray(self.static.lat);self.lon=np.asarray(self.static.lon);self.shape=(len(self.lat),len(self.lon))
 def close(self):
  self.static.close();[d.close() for d in self.slow.values()];[d.close() for d in self.months.values()]
 def month(self,day):
  key=(day.year,day.month)
  if key not in self.months:
   self.months[key]=xr.open_dataset(baseline_month(*key))
   while len(self.months)>4:self.months.popitem(last=False)[1].close()
  return self.months[key]
 def time(self,day):return np.datetime64(f"{day.isoformat()}T{OBSERVATION_HOUR_UTC:02d}:00:00","ns")
 def baseline(self,day,name):return np.asarray(self.month(day)[name].sel(time=self.time(day)).values,np.float32)
 def satellite(self,day,name):
  path=GRID_COLLOCATION_DIR/f"{name}_{day:%Y%m%d}.npz"
  if not path.exists():return np.full(self.shape,np.nan,np.float32)
  with np.load(path) as d:return np.asarray(d["value"],np.float32)
 def matrix(self,day):
  g={name:self.satellite(day,name) for name in TROPOMI_PRODUCTS}
  for name in METEO_FEATURES:g[name]=self.baseline(day,name)
  for name in STATIC_FEATURES:g[name]=np.asarray(self.static[name],np.float32)
  g["Population"]=np.asarray(self.static[f"Population_{day.year}"],np.float32)
  for name in ("MODIS_NDVI","VIIRS_NTL"):g[name]=np.asarray(self.slow[day.year][name].sel(time=self.time(day)),np.float32)
  doy=day.timetuple().tm_yday;angle=2*np.pi*doy/365.2425
  g.update(doy=np.full(self.shape,doy,np.float32),sin_doy=np.full(self.shape,np.sin(angle),np.float32),cos_doy=np.full(self.shape,np.cos(angle),np.float32),t2m_lag1=self.baseline(day-timedelta(days=1),"t2m"),t2m_lag2=self.baseline(day-timedelta(days=2),"t2m"),ssrdc_lag1=self.baseline(day-timedelta(days=1),"ssrdc"),ssrdc_lag2=self.baseline(day-timedelta(days=2),"ssrdc"),NO2_tropomi_lag1=self.satellite(day-timedelta(days=1),"TROPOMI_tcno2"),HCHO_tropomi_lag1=self.satellite(day-timedelta(days=1),"TROPOMI_tchcho"))
  X=np.column_stack([g[name].ravel() for name in FEATURES]).astype(np.float32);required=[FEATURES.index(n) for n in [*METEO_FEATURES,"t2m_lag1","t2m_lag2","ssrdc_lag1","ssrdc_lag2"]];return X,np.isfinite(X[:,required]).all(1),g
 def __enter__(self):return self
 def __exit__(self,*_):self.close()
def infer(mode="pilot",force=False,days=None,workers=4,device="auto"):
   limit=days if days is not None else (PILOT_DAYS if mode=="pilot" else None)
   all_days=sorted(set().union(*read_date_splits().values()))
   all_days=all_days[:limit] if limit else all_days
   collocate_grid(mode,workers,False,limit)
   meta=train(mode,False,limit,workers,device)
   model=XGBRegressor();model.load_model(meta["final_model"]);model.set_params(device="cpu")
   daily_dir=GRID_PREDICTION_DIR/f"daily_{mode}";daily_dir.mkdir(parents=True,exist_ok=True)
   logger=setup_logging("grid_infer")
   coverage={name:[] for name in TROPOMI_PRODUCTS};prediction_cells=0
   with GridStore() as store:
      np.savez_compressed(GRID_PREDICTION_DIR/f"grid_coordinates_{mode}.npz",lat=store.lat,lon=store.lon)
      for number,day in enumerate(all_days,1):
         path=daily_dir/f"{day:%Y%m%d}.npz"
         if path.exists() and not force:
            with np.load(path) as saved:
               prediction_cells += int(np.isfinite(saved["surface_o3_13utc"]).sum())
               for name in coverage:coverage[name].append(np.asarray(saved[f"{name}_available"],bool))
            logger.info("inference %d/%d %s cached",number,len(all_days),day)
            continue
         started=time.monotonic();X,valid,g=store.matrix(day)
         prediction=np.full(X.shape[0],np.nan,np.float32); indices=np.flatnonzero(valid)
         for chunk in np.array_split(indices,max(1,int(np.ceil(indices.size/50_000)))):
            if chunk.size:prediction[chunk]=model.predict(X[chunk]).astype(np.float32)
         available={name:np.isfinite(g[name]).reshape(store.shape).astype(np.uint8) for name in coverage}
         tmp=path.with_suffix(".npz.tmp")
         with tmp.open("wb") as stream:np.savez_compressed(stream,surface_o3_13utc=prediction.reshape(store.shape),valid_prediction=valid.reshape(store.shape).astype(np.uint8),**{f"{name}_available":value for name,value in available.items()})
         tmp.replace(path);prediction_cells += int(valid.sum())
         for name,value in available.items():coverage[name].append(value)
         logger.info("inference %d/%d %s %.1fs",number,len(all_days),day,time.monotonic()-started)
      shape=list(store.shape)
   summary={"mode":mode,"format":"one compressed NPZ per date; coordinates stored separately","daily_directory":str(daily_dir),"coordinates":str(GRID_PREDICTION_DIR/f"grid_coordinates_{mode}.npz"),"days":len(all_days),"completed_days":len(list(daily_dir.glob("*.npz"))),"grid_shape":shape,"prediction_cells":prediction_cells,"coverage":{name:float(np.mean(value)) for name,value in coverage.items()},"model":str(meta["final_model"]),"feature_count":33,"units":"ug m-3","evaluation":"random station-date imputation test"}
   write_json(GRID_PREDICTION_DIR/f"summary_{mode}.json",summary)
   return summary
def main():
 p=argparse.ArgumentParser();p.add_argument("--mode",choices=("pilot","full"),default="pilot");p.add_argument("--days",type=int);p.add_argument("--workers",type=int,default=4);p.add_argument("--device",choices=("auto","cpu","cuda"),default="auto");p.add_argument("--force",action="store_true");a=p.parse_args();print(infer(a.mode,a.force,a.days,a.workers,a.device))
if __name__=="__main__":main()
