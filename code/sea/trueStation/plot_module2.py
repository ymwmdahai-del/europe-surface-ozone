#!/usr/bin/env python3
"""Render every required module-2 result figure (E-H) in PNG and PDF."""
from __future__ import annotations

import argparse
import csv

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
import cartopy.crs as ccrs
from matplotlib.colors import TwoSlopeNorm

from config import FIGURE_DIR, METRIC_DIR, ensure_directories


def save(fig,stem):
    fig.tight_layout()
    for suffix in ("png","pdf"): fig.savefig(FIGURE_DIR/f"{stem}.{suffix}",dpi=300,bbox_inches="tight")
    plt.close(fig)


def rows(path):
    with path.open(encoding="utf-8") as stream:return list(csv.DictReader(stream))


def finite_float(row,key):
    try:return float(row[key])
    except (ValueError,KeyError):return np.nan


def spatial_map(title, lat, lon):
    projection=ccrs.PlateCarree()
    fig,ax=plt.subplots(figsize=(12,7),subplot_kw={"projection":projection})
    ax.set_extent([float(lon.min()),float(lon.max()),float(lat.min()),float(lat.max())],crs=projection)
    ax.coastlines("110m",linewidth=.55,color="0.2",zorder=3)
    ax.set(xlabel="Longitude",ylabel="Latitude",title=title)
    return fig,ax,projection


def plot_e(mode):
    data=[r for r in rows(METRIC_DIR/f"bias_decomposition_curves_{mode}.csv") if r["model"]=="full"]
    x=np.array([(float(r["lower_km"])+float(r["upper_km"]))/2 for r in data]); support=np.array([r["common_support"]=="True" for r in data])
    fig,ax=plt.subplots(figsize=(9,5.8))
    for domain,color,label in (("land","#238b45",r"$B_L(d)$ land counterfactual"),("ocean","#2171b5",r"$B_O(d)$ ocean")):
        y=np.array([finite_float(r,f"{domain}_bias") for r in data]); low=np.array([finite_float(r,f"{domain}_bias_ci95_low") for r in data]); high=np.array([finite_float(r,f"{domain}_bias_ci95_high") for r in data])
        ax.plot(x[support],y[support],"o-",color=color,label=label)
        ci=support&np.isfinite(low)&np.isfinite(high); ax.fill_between(x[ci],low[ci],high[ci],color=color,alpha=.18)
        ax.plot(x[~support],y[~support],"o--",color=color,alpha=.55)
    if (~support).any(): ax.axvspan(x[~support].min(),x.max(),color="0.85",alpha=.6,label="Beyond land 95% distance support")
    ax.axhline(0,color="k",lw=.8); ax.set(xlabel="Distance to nearest training station (km)",ylabel="Mean signed error (µg m⁻³)",title="Figure E — Land and ocean signed-bias response"); ax.legend(); ax.grid(alpha=.2); save(fig,"figure_E_land_ocean_bias_curves")


def plot_f(mode):
    data=[r for r in rows(METRIC_DIR/f"bias_decomposition_curves_{mode}.csv") if r["model"]=="full"]
    x=np.array([(float(r["lower_km"])+float(r["upper_km"]))/2 for r in data]); fig,ax=plt.subplots(figsize=(9,5.8))
    specs=(("model_base_bias","#636363","Model baseline bias"),("pure_distance_decay","#31a354","Pure distance decay"),("domain_transfer_penalty","#de2d26","Domain-transfer penalty"))
    for key,color,label in specs:
        y=np.array([finite_float(r,key) for r in data]); low=np.array([finite_float(r,key+"_ci95_low") for r in data]); high=np.array([finite_float(r,key+"_ci95_high") for r in data])
        ax.plot(x,y,"o-",color=color,label=label); ci=np.isfinite(low)&np.isfinite(high); ax.fill_between(x[ci],low[ci],high[ci],color=color,alpha=.17)
    ax.axhline(0,color="k",lw=.8); ax.set(xlabel="Distance to nearest training station (km)",ylabel="Bias component (µg m⁻³)",title="Figure F — Three-component ocean-bias decomposition (95% monthly-block CI)"); ax.legend(); ax.grid(alpha=.2); save(fig,"figure_F_three_bias_components")


def plot_g(mode):
    with xr.open_dataset(METRIC_DIR/f"module2_spatial_fields_{mode}.nc") as ds: lat,lon=np.asarray(ds.lat),np.asarray(ds.lon); field=np.asarray(ds.domain_transfer_residual)
    title=r"Figure G — Grid domain-transfer residual: $e_{ocean}-B_L(d,X)$"; limit=max(float(np.nanquantile(np.abs(field),.98)),1e-6); fig,ax,projection=spatial_map(title,lat,lon); image=ax.pcolormesh(lon,lat,field,cmap="RdBu_r",norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit),shading="auto",transform=projection)
    fig.colorbar(image,ax=ax,label="Domain-transfer residual (µg m⁻³)"); save(fig,"figure_G_grid_domain_transfer_residual")


def plot_h(mode):
    data=rows(METRIC_DIR/f"transfer_experiments_{mode}.csv"); by={r["experiment"]:r for r in data}; labels=["0","1","2","5","10","20","50pct","100pct"]
    x=np.arange(len(labels)); y=np.array([finite_float(by[f"uk_{v}"],"MAE") for v in labels]); bias=np.array([finite_float(by[f"uk_{v}"],"bias") for v in labels])
    fig,axes=plt.subplots(1,2,figsize=(13,5.2)); axes[0].plot(x,y,"o-",label="UK fixed tests: MAE"); axes[0].plot(x,np.abs(bias),"s--",label="UK fixed tests: |Bias|")
    controls=[key for key in by if key.startswith("control_")];
    for key in controls: axes[0].axhline(finite_float(by[key],"MAE"),ls=":",label=f"{key[8:-2]} zero-shot MAE")
    axes[0].set_xticks(x,labels); axes[0].set(xlabel="UK local stations added",ylabel="Error (µg m⁻³)",title="Zero-/few-shot local adaptation"); axes[0].legend(fontsize=8); axes[0].grid(alpha=.2)
    buffers=["uk_0","uk_buffer_100km","uk_buffer_200km","uk_buffer_300km"]; bx=np.arange(len(buffers)); bmae=[finite_float(by[k],"MAE") for k in buffers]; bbias=[finite_float(by[k],"bias") for k in buffers]
    axes[1].plot(bx,bmae,"o-",label="MAE"); axes[1].plot(bx,np.abs(bbias),"s--",label="|Bias|"); axes[1].set_xticks(bx,["No extra buffer","100 km","200 km","300 km"],rotation=20); axes[1].set(ylabel="Error (µg m⁻³)",title="Continental-station distance-buffer test"); axes[1].legend(); axes[1].grid(alpha=.2)
    fig.suptitle("Figure H — British Isles transfer, few-shot adaptation and continental controls"); save(fig,"figure_H_british_isles_adaptation_and_controls")


def plot_diagnostics(mode):
    with xr.open_dataset(METRIC_DIR/f"module2_spatial_fields_{mode}.nc") as ds:
        lat,lon=np.asarray(ds.lat),np.asarray(ds.lon); fields=(("cams_truth_mean","CAMS 0 m O₃ truth","02_cams_truth"),("prediction_mean","Continental-model prediction","03_model_prediction"),("signed_error_mean","Signed error: prediction − truth","04_signed_error"),("DI","Feature-space dissimilarity index","05_DI"),("AOA_fraction","Fraction of test days inside AOA","06_AOA_fraction"))
        for name,title,stem in fields:
            field=np.asarray(ds[name]); fig,ax,projection=spatial_map(title,lat,lon); kwargs={"cmap":"RdBu_r","norm":TwoSlopeNorm(vmin=-max(float(np.nanquantile(abs(field),.98)),1e-6),vcenter=0,vmax=max(float(np.nanquantile(abs(field),.98)),1e-6))} if name=="signed_error_mean" else {"cmap":"viridis"}
            image=ax.pcolormesh(lon,lat,field,shading="auto",transform=projection,**kwargs); fig.colorbar(image,ax=ax,label=ds[name].attrs.get("units",name)); save(fig,stem)


def main()->int:
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--mode",choices=("pilot","full"),default="pilot"); args=parser.parse_args(); ensure_directories()
    plot_e(args.mode); plot_f(args.mode); plot_g(args.mode); plot_h(args.mode); plot_diagnostics(args.mode); return 0

if __name__=="__main__": raise SystemExit(main())
