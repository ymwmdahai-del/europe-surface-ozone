#!/usr/bin/env python3
"""Audit TROPOMI products, monitoring observations and immutable baseline caches."""
from __future__ import annotations
import re
from collections import Counter
import netCDF4
import xarray as xr
from config import *
from common import setup_logging, write_json

def audit():
    errors=[]; products={}
    for feature,spec in TROPOMI_PRODUCTS.items():
        paths=list((TROPOMI_DIR/spec["folder"]).glob("*.nc")); dates=Counter()
        for p in paths:
            m=re.search(r"_(20\d{6})T",p.name)
            if m: dates[m.group(1)]+=1
        item={"folder":str(TROPOMI_DIR/spec["folder"]),"files":len(paths),"days":len(dates),"first":min(dates,default=None),"last":max(dates,default=None),"variable":spec["variable"],"qa_threshold":spec["qa"]}
        if not paths: errors.append(f"{feature}: no files")
        else:
            with netCDF4.Dataset(paths[0]) as ds:
                product=ds.groups.get("PRODUCT"); item["sample_variable_present"]=bool(product and spec["variable"] in product.variables)
                if not item["sample_variable_present"]: errors.append(f"{feature}: variable absent")
        products[feature]=item
    required=[MONITOR_FILE,SITE_FILE,BASELINE_SPLITS,BASELINE_CACHE/"static_features.nc"]+[baseline_month(y,m) for y in (2023,2024) for m in range(1,13)]+[baseline_slow(y) for y in (2023,2024)]
    missing=[str(p) for p in required if not p.is_file()]
    if missing: errors.append(f"missing {len(missing)} baseline/monitor files")
    monitor={}
    if MONITOR_FILE.is_file():
        with xr.open_dataset(MONITOR_FILE) as ds:
            absent={"O3","station_code","latitude","longitude","time"}-set(ds.variables)
            if absent: errors.append(f"monitor variables absent: {sorted(absent)}")
            monitor={"stations":ds.sizes.get("station",0),"times":ds.sizes.get("time",0),"first":str(ds.time.values[0]),"last":str(ds.time.values[-1])}
    report={"status":"passed" if not errors else "failed","feature_count":len(FEATURES),"feature_order":FEATURES,"products":products,"monitor":monitor,"missing":missing,"errors":errors}
    write_json(METRIC_DIR/"input_audit.json",report); return report

def main():
    log=setup_logging("audit"); r=audit(); log.info("audit=%s",r["status"]); return 0 if r["status"]=="passed" else 1
if __name__=="__main__": raise SystemExit(main())
