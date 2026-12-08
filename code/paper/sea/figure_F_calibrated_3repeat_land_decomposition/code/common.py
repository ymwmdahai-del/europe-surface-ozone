#!/usr/bin/env python3
"""I/O, hashing, dates and FeatureStore access for the isolated experiment."""
from __future__ import annotations
import csv, hashlib, json, logging, os, sys
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable
from config import BASELINE_SPLITS, LOG_DIR, PROJECT_DIR, ensure_directories


def _guard(path: Path) -> None:
    resolved = path.resolve()
    if PROJECT_DIR not in resolved.parents and resolved != PROJECT_DIR:
        raise RuntimeError(f"Refusing write outside landRandomStation: {resolved}")


def write_json(path: Path, value: Any) -> None:
    _guard(path); path.parent.mkdir(parents=True, exist_ok=True); tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,default=str,allow_nan=True)+"\n",encoding="utf-8"); os.replace(tmp,path)


def write_csv(path: Path, rows: Iterable[dict], fieldnames=None) -> None:
    _guard(path); rows=list(rows); fieldnames=fieldnames or (list(rows[0]) if rows else [])
    path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix(path.suffix+".tmp")
    with tmp.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fieldnames); w.writeheader(); w.writerows(rows)
    os.replace(tmp,path)


def sha256_file(path: Path, block=1024*1024) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        while chunk:=f.read(block): h.update(chunk)
    return h.hexdigest()


def hash_array(values) -> str:
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(values).view(np.uint8)).hexdigest()


def read_splits() -> dict[str,list[date]]:
    out={"train":[],"valid":[],"test":[]}
    with BASELINE_SPLITS.open(encoding="utf-8") as f:
        for row in csv.DictReader(f): out[row["split"]].append(date.fromisoformat(row["date"]))
    for values in out.values(): values.sort()
    if any(set(out[a])&set(out[b]) for a,b in (("train","valid"),("train","test"),("valid","test"))): raise ValueError("Date splits overlap")
    return out


def load_feature_store():
    from data_access import FeatureStore
    return FeatureStore


def logger(name):
    ensure_directories(); log=logging.getLogger(name); log.setLevel(logging.INFO); log.handlers.clear(); fmt=logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for h in (logging.StreamHandler(sys.stdout),logging.FileHandler(LOG_DIR/f"{name}_{datetime.now():%Y%m%d_%H%M%S}.log")):
        h.setFormatter(fmt); log.addHandler(h)
    return log
