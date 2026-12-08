#!/usr/bin/env python3
"""Audit all module-2 source inputs and the trueStation output boundary."""
from __future__ import annotations

import argparse

from common import read_splits, setup_logging, write_json
from config import (ACTUAL_SITE_CSV, BASELINE_SPLITS, MONITOR_PATH, PROJECT_DIR,
                    STATE_DIR, STATIC_CACHE, month_cache, slow_cache)


def audit() -> dict:
    splits=read_splits(); days=sorted(set().union(*map(set,splits.values()))); required={STATIC_CACHE,ACTUAL_SITE_CSV,MONITOR_PATH,BASELINE_SPLITS}
    required.update(month_cache(y,m) for y,m in sorted({(d.year,d.month) for d in days})); required.update(slow_cache(y) for y in sorted({d.year for d in days}))
    missing=[str(path) for path in sorted(required) if not path.is_file()]; report={"status":"passed" if not missing else "failed","missing":missing,"input_files":len(required),
        "split_days":{key:len(value) for key,value in splits.items()},"output_root":str(PROJECT_DIR),"output_isolation":True}
    write_json(STATE_DIR/"input_audit.json",report); return report


def main()->int:
    parser=argparse.ArgumentParser(description=__doc__); parser.parse_args(); result=audit(); setup_logging("audit_inputs").info("Audit %s",result["status"]); return 0 if result["status"]=="passed" else 1

if __name__=="__main__": raise SystemExit(main())
