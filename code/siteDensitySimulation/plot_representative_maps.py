#!/usr/bin/env python3
"""Select representative models and create full-domain annual maps."""
from __future__ import annotations

import argparse
import json

import numpy as np
import xarray as xr
from matplotlib.colors import TwoSlopeNorm
from xgboost import XGBRegressor

from common import load_feature_store, read_splits, write_json
from config import (MAP_DIR, METRIC_DIR, MODEL_DIR, N_DENSITIES, N_REPEATS,
                    PILOT_DAYS_PER_SPLIT, REPRESENTATIVE_INDICES,
                    REPRESENTATIVE_LABELS, scenario_id)
from evaluate_scenarios import collect


def select_representatives(rows: list[dict]) -> dict[int, dict]:
    selected = {}
    for index in REPRESENTATIVE_INDICES:
        group = [r for r in rows if int(r["density_index"]) == index + 1]
        if not group: continue
        mean = float(np.mean([float(r["MAE"]) for r in group])); selected[index] = min(group, key=lambda r: (abs(float(r["MAE"]) - mean), int(r["repeat"])))
    return selected


def annual_fields(model, days, store):
    shape = (store.lat.size, store.lon.size); sums = [np.zeros(shape, np.float64) for _ in range(3)]; counts = [np.zeros(shape, np.int32) for _ in range(3)]
    for day in days:
        X, y, valid = store.matrix(day); p = np.full(y.shape, np.nan, np.float32); p[valid] = model.predict(X[valid]); fields = (p.reshape(shape), y.reshape(shape), (p-y).reshape(shape))
        for i, field in enumerate(fields):
            ok = np.isfinite(field); sums[i][ok] += field[ok]; counts[i][ok] += 1
    return [np.divide(s, c, out=np.full(shape, np.nan), where=c > 0).astype(np.float32) for s, c in zip(sums, counts)], counts[0]


def create_maps(mode: str, days_limit: int | None = None) -> list[dict]:
    rows = collect(mode); selected = select_representatives(rows)
    if not selected: raise ValueError("No representative station-spacing metrics are available")
    if mode == "full":
        keys = {(int(row["density_index"]), int(row["repeat"])) for row in rows}
        expected = {(density, repeat) for density in range(1, N_DENSITIES + 1)
                    for repeat in range(1, N_REPEATS + 1)}
        if keys != expected or len(rows) != len(expected):
            raise ValueError(f"Full representative maps require all {N_DENSITIES * N_REPEATS} unique scenario metrics")
    # Existing maps identify the former 40th level as "high".  Remove all
    # prior representative-map artifacts only after completeness is verified,
    # so a partial run never destroys the last complete set of maps.
    for path in MAP_DIR.glob("*_full_d*.*"):
        path.unlink()
    (MAP_DIR / f"representative_maps_{mode}.json").unlink(missing_ok=True)
    splits = read_splits()
    # Formal annual maps use every leakage-safe modeling day. Metrics and model
    # selection remain based only on the independent test dates. Pilot keeps a
    # tiny test-date subset so the end-to-end smoke test stays inexpensive.
    days = (sorted(splits["train"] + splits["valid"] + splits["test"])
            if mode == "full" else splits["test"])
    limit = days_limit if days_limit is not None else (PILOT_DAYS_PER_SPLIT if mode == "pilot" else None)
    if limit: days = days[:limit]
    outputs = []; FeatureStore = load_feature_store()
    with FeatureStore() as store:
        for index, label in zip(REPRESENTATIVE_INDICES, REPRESENTATIVE_LABELS):
            if index not in selected: continue
            record = selected[index]; repeat = int(record["repeat"]) - 1; sid = scenario_id(index, repeat, mode); model = XGBRegressor(); model.load_model(MODEL_DIR / sid / "model.json")
            for year in (2023, 2024):
                year_days = [d for d in days if d.year == year]
                if not year_days:
                    continue
                fields, count = annual_fields(model, year_days, store)
                ds = xr.Dataset({"predicted_o3": (("lat","lon"), fields[0]), "true_cams_o3_0m": (("lat","lon"), fields[1]), "residual": (("lat","lon"), fields[2]), "valid_test_days": (("lat","lon"), count)}, coords={"lat": store.lat, "lon": store.lon})
                for name in ("predicted_o3", "true_cams_o3_0m", "residual"): ds[name].attrs["units"] = "µg m-3"
                ds.attrs.update(scenario_id=sid, spacing_label=label,
                                map_domain="full CAMS grid including ocean",
                                metric_domain="Natural Earth geographic-Europe land test dates only",
                                temporal_domain="all leakage-safe modeling dates" if mode == "full" else "pilot test-date subset",
                                aggregation_days=len(year_days))
                path = MAP_DIR / f"{label}_{sid}_{year}.nc"; tmp = path.with_suffix(".nc.tmp"); ds.to_netcdf(tmp); tmp.replace(path); _plot(ds, label, year, sid); outputs.append({"label":label,"scenario_id":sid,"year":year,"netcdf":str(path)})
    write_json(MAP_DIR / f"representative_maps_{mode}.json", outputs); return outputs


def _plot(ds, label, year, sid):
    import matplotlib.pyplot as plt
    try:
        import cartopy.crs as ccrs
        projection=ccrs.PlateCarree(); fig, axes=plt.subplots(1,3,figsize=(16,5.8),subplot_kw={"projection":projection}); transform=projection
    except Exception: fig,axes=plt.subplots(1,3,figsize=(16,5.8)); transform=None
    pred, truth, resid = (ds[x].values for x in ("predicted_o3","true_cams_o3_0m","residual")); common=np.r_[pred[np.isfinite(pred)],truth[np.isfinite(truth)]]; vmin,vmax=np.quantile(common,[.02,.98]); limit=float(np.nanquantile(np.abs(resid),.98)) or 1
    for ax,field,title in zip(axes,(pred,truth,resid),("Predicted","CAMS 0 m truth","Residual (predicted − true)")):
        kwargs={"shading":"auto"};
        if transform is not None: kwargs["transform"]=transform
        im=ax.pcolormesh(ds.lon,ds.lat,field,cmap="RdBu_r" if title.startswith("Residual") else "turbo",norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit) if title.startswith("Residual") else None,vmin=None if title.startswith("Residual") else vmin,vmax=None if title.startswith("Residual") else vmax,**kwargs); fig.colorbar(im,ax=ax,shrink=.75,label="µg m⁻³"); ax.set_title(title)
        if transform is not None: ax.coastlines(resolution="110m",linewidth=.6)
    fig.suptitle(f"{label} station spacing — {year} annual mean — {sid}\nMaps include ocean; reported MAE uses European-land test dates only"); fig.tight_layout(); fig.savefig(MAP_DIR/f"{label}_{sid}_{year}.png",dpi=240); plt.close(fig)


def main() -> int:
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--mode",choices=("pilot","full"),default="full"); p.add_argument("--days", type=int, help="pilot/debug test-date limit"); a=p.parse_args()
    if a.mode == "full" and a.days is not None: p.error("full mode always uses every fixed test date")
    create_maps(a.mode, a.days); return 0
if __name__ == "__main__": raise SystemExit(main())
