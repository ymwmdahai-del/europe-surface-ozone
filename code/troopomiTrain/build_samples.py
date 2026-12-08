#!/usr/bin/env python3
"""Build station/date-isolated 33-feature samples with real O3 targets."""
from __future__ import annotations
import argparse, csv, json, shutil
from collections import OrderedDict
from datetime import timedelta
import numpy as np
import xarray as xr
from config import *
from common import feature_hash, read_date_splits, setup_logging, write_json
from collocate_tropomi import collocate
from station_splits import create_station_splits

class StationFeatureStore:
    def __init__(self):
        self.site_rows=list(csv.DictReader(SITE_FILE.open(encoding="utf-8"))); self.codes=np.array([r["station_id"] for r in self.site_rows]); self.months=OrderedDict()
        self.static=xr.open_dataset(BASELINE_CACHE/"static_features.nc"); self.slow={y:xr.open_dataset(baseline_slow(y)) for y in (2023,2024)}; self.monitor=xr.open_dataset(MONITOR_FILE)
        monitor_codes=np.asarray(self.monitor.station_code.values).astype(str); lookup={v:i for i,v in enumerate(monitor_codes)}; self.monitor_index=np.array([lookup.get(x,-1) for x in self.codes])
        lat=np.asarray(self.static.lat);lon=np.asarray(self.static.lon); slat=np.array([float(r["latitude"]) for r in self.site_rows]);slon=np.array([float(r["longitude"]) for r in self.site_rows])
        self.rows=np.abs(lat[:,None]-slat).argmin(0);self.cols=np.abs(lon[:,None]-slon).argmin(0)
    def close(self):
        self.static.close();self.monitor.close();[x.close() for x in self.slow.values()];[x.close() for x in self.months.values()]
    def month(self,day):
        key=(day.year,day.month)
        if key not in self.months:
            self.months[key]=xr.open_dataset(baseline_month(*key))
            while len(self.months)>4:self.months.popitem(last=False)[1].close()
        self.months.move_to_end(key);return self.months[key]
    @staticmethod
    def timestamp(day):return np.datetime64(f"{day.isoformat()}T{OBSERVATION_HOUR_UTC:02d}:00:00","ns")
    def baseline(self,day,name):return np.asarray(self.month(day)[name].sel(time=self.timestamp(day)).values,np.float32)[self.rows,self.cols]
    def satellite(self,day,name):
        path=COLLOCATION_DIR/f"{name}_{day:%Y%m%d}.npz"
        if not path.exists():return np.full(len(self.codes),np.nan,np.float32)
        with np.load(path) as d:return np.asarray(d["value"],np.float32)
    def matrix(self,day):
        g={name:self.satellite(day,name) for name in TROPOMI_PRODUCTS}
        for name in METEO_FEATURES:g[name]=self.baseline(day,name)
        for name in STATIC_FEATURES:g[name]=np.asarray(self.static[name].values,np.float32)[self.rows,self.cols]
        g["Population"]=np.asarray(self.static[f"Population_{day.year}"].values,np.float32)[self.rows,self.cols]
        for name in ("MODIS_NDVI","VIIRS_NTL"):g[name]=np.asarray(self.slow[day.year][name].sel(time=self.timestamp(day)).values,np.float32)[self.rows,self.cols]
        doy=day.timetuple().tm_yday;angle=2*np.pi*doy/365.2425;g.update(doy=np.full(len(self.codes),doy,np.float32),sin_doy=np.full(len(self.codes),np.sin(angle),np.float32),cos_doy=np.full(len(self.codes),np.cos(angle),np.float32))
        g["t2m_lag1"]=self.baseline(day-timedelta(days=1),"t2m");g["t2m_lag2"]=self.baseline(day-timedelta(days=2),"t2m");g["ssrdc_lag1"]=self.baseline(day-timedelta(days=1),"ssrdc");g["ssrdc_lag2"]=self.baseline(day-timedelta(days=2),"ssrdc")
        g["NO2_tropomi_lag1"]=self.satellite(day-timedelta(days=1),"TROPOMI_tcno2");g["HCHO_tropomi_lag1"]=self.satellite(day-timedelta(days=1),"TROPOMI_tchcho")
        X=np.column_stack([g[n] for n in FEATURES]).astype(np.float32)
        y=np.full(len(self.codes),np.nan,np.float32); valid_monitor=self.monitor_index>=0
        values=np.asarray(self.monitor.O3.sel(time=self.timestamp(day)).values,np.float32);y[valid_monitor]=values[self.monitor_index[valid_monitor]]
        required=[FEATURES.index(x) for x in ["TROPOMI_tc_o3",*METEO_FEATURES,"t2m_lag1","t2m_lag2","ssrdc_lag1","ssrdc_lag2"]]
        valid=np.isfinite(y)&(y>=OBS_MIN)&(y<=OBS_MAX)&np.isfinite(X[:,required]).all(1);return X,y,valid
    def __enter__(self):return self
    def __exit__(self,*_):self.close()

def build_samples(mode="pilot",force=False,days_limit=None,workers=4):
    collocate(mode,workers,False,days_limit); station_rows=create_station_splits(); station_split=np.array([r["split"] for r in station_rows]); root=SAMPLE_DIR/mode; manifest=root/"manifest.json"
    if manifest.exists() and not force:return json.loads(manifest.read_text())
    if force and root.exists():shutil.rmtree(root)
    splits=read_date_splits(); limit=days_limit if days_limit is not None else (PILOT_DAYS if mode=="pilot" else None); summary={"mode":mode,"feature_order":FEATURES,"feature_order_sha256":feature_hash(FEATURES),"station_split":"country-stratified spatial holdout","date_split":"baseline whole-day split","splits":{}}
    with StationFeatureStore() as store:
        for split in ("train","valid","test"):
            days=splits[split][:limit] if limit else splits[split]; xp=[];yp=[];sp=[];dp=[]
            for i,day in enumerate(days,1):
                X,y,valid=store.matrix(day); selected=np.flatnonzero(valid&(station_split==split));xp.append(X[selected]);yp.append(y[selected]);sp.append(selected.astype(np.int32));dp.append(np.full(len(selected),np.datetime64(day),dtype="datetime64[D]"))
            if not xp or not sum(len(x) for x in yp):raise RuntimeError(f"No valid {split} samples; check TROPOMI coverage")
            out=root/split;out.mkdir(parents=True,exist_ok=True);np.save(out/"X.npy",np.concatenate(xp),allow_pickle=False);np.save(out/"y.npy",np.concatenate(yp),allow_pickle=False);np.save(out/"station.npy",np.concatenate(sp),allow_pickle=False);np.save(out/"date.npy",np.concatenate(dp),allow_pickle=False)
            summary["splits"][split]={"days":len(days),"stations":int(np.sum(station_split==split)),"samples":int(sum(len(x) for x in yp))}
    write_json(manifest,summary);return summary

def main():
    p=argparse.ArgumentParser();p.add_argument("--mode",choices=("pilot","full"),default="pilot");p.add_argument("--days",type=int);p.add_argument("--workers",type=int,default=4);p.add_argument("--force",action="store_true");a=p.parse_args();r=build_samples(a.mode,a.force,a.days,a.workers);setup_logging("samples").info("%s",r["splits"])
if __name__=="__main__":main()
