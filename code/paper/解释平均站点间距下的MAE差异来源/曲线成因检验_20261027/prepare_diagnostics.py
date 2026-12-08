"""Read-only source audit and mechanism diagnostics for the observed curves."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.ndimage import uniform_filter
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[4]
BASE = ROOT/'code/paper/解释平均站点间距下的MAE差异来源'
OUT = BASE/'曲线成因检验_20261027'
OUT.mkdir(exist_ok=True)
Z = np.load(BASE/'GAM/gam_analysis_grid.npz')
N = len(Z['y'])
ROW, COL = Z['row'], Z['column']
LAT, LON = Z['lat'], Z['lon']
RAW = Z['raw']
data = pd.DataFrame(dict(lat=LAT, lon=LON, row=ROW, column=COL,
    area_km2=Z['area'], frequency_pct=Z['y']*100,
    NOx=RAW[:,0], population=RAW[:,1], elevation=RAW[:,2],
    block2=Z['block2'], block4=Z['block4'], block8=Z['block8']))
for j, name in enumerate(['NOx','population','elevation']):
    data[name+'_decile'] = pd.qcut(RAW[:,j],10,labels=False,duplicates='drop')+1
with xr.open_dataset(BASE/'persistent_high_error_frequency_top10.nc') as d:
    assert np.array_equal(d.high_error_count.values[ROW,COL]/132, Z['y'])
with xr.open_dataset(BASE/'SHAP_extended_factors/explanatory_fields.nc') as d:
    np.testing.assert_allclose(d.lat.values[ROW],LAT,atol=1e-8)
    np.testing.assert_allclose(d.lon.values[COL],LON,atol=1e-8)
    np.testing.assert_allclose(d.elevation.values[ROW,COL],RAW[:,2])
    np.testing.assert_allclose(d.population.values[ROW,COL],RAW[:,1],rtol=1e-5)
    for k in ['relief','coast','urban','forest','cropland','entropy','radiation','ndvi']:
        data[k] = d[k].values[ROW,COL]
with xr.open_dataset(ROOT/'code/xgboostTrain/cache/static_features.nc') as d:
    data['water_fraction'] = d.LC_water.values[ROW,COL]
print('Aligned original frequency, EDGAR NOx and existing environmental fields.',flush=True)

splits=pd.read_csv(ROOT/'code/xgboostTrain/outputs/splits/date_splits.csv')
dates=np.array(splits.loc[splits.split=='test','date'],dtype='datetime64[D]')
assert len(dates)==146
shape=(420,700)
land=np.zeros(shape,bool);land[ROW,COL]=True
land_counts=uniform_filter(land.astype(float),size=3,mode='nearest')*9

def spatial_sd(values, land_only=False):
    valid=np.isfinite(values)
    if land_only:valid &= land
    x=np.where(valid,values,0)
    cnt=uniform_filter(valid.astype(float),size=3,mode='nearest')*9
    mean=uniform_filter(x,size=3,mode='nearest')*9/np.maximum(cnt,1)
    square=uniform_filter(x*x,size=3,mode='nearest')*9/np.maximum(cnt,1)
    return np.sqrt(np.maximum(square-mean*mean,0))

sums={k:np.zeros(shape) for k in ['o3','t2m','wind']}
squares={k:np.zeros(shape) for k in sums}
counts={k:np.zeros(shape,int) for k in sums}
spatial_sum=np.zeros(shape);spatial_land_sum=np.zeros(shape)
within_month_ss=np.zeros(shape);files=[];used=[]
for path in sorted((ROOT/'code/xgboostTrain/cache/dynamic').glob('dynamic_features_*.nc')):
    with xr.open_dataset(path) as ds:
        available=ds.time.values.astype('datetime64[D]')
        pos=np.flatnonzero(np.isin(available,dates))
        if not len(pos):continue
        np.testing.assert_allclose(ds.lat.values[ROW],LAT,atol=1e-8)
        arrays={k:np.asarray(ds[v].isel(time=pos).values,dtype=float)
                for k,v in [('o3','CAMS_o3_sfc'),('t2m','t2m')]}
        u=np.asarray(ds.u10.isel(time=pos).values,dtype=float)
        v=np.asarray(ds.v10.isel(time=pos).values,dtype=float)
        arrays['wind']=np.hypot(u,v)
        for k,a in arrays.items():
            valid=np.isfinite(a)
            sums[k]+=np.where(valid,a,0).sum(axis=0)
            squares[k]+=np.where(valid,a*a,0).sum(axis=0)
            counts[k]+=valid.sum(axis=0)
        o=arrays['o3']
        within_month_ss+=np.nansum((o-np.nanmean(o,axis=0))**2,axis=0)
        for day in o:
            spatial_sum+=spatial_sd(day)
            spatial_land_sum+=spatial_sd(day,True)
        used.extend(available[pos].tolist())
        files.append(dict(path=str(path),bytes=path.stat().st_size,mtime_ns=path.stat().st_mtime_ns,dates=list(map(str,available[pos]))))
        print('Reference and meteorology',path.name,len(pos),'test dates',flush=True)
assert set(map(str,dates))==set(map(str,np.asarray(used,dtype='datetime64[D]')))
for k in sums:
    assert (counts[k][land]==146).all()
    mean=sums[k]/counts[k]
    sd=np.sqrt(np.maximum(squares[k]/counts[k]-mean*mean,0))
    data[k+'_mean']=mean[ROW,COL]
    data[k+'_sd']=sd[ROW,COL]
data['o3_within_month_sd']=np.sqrt(within_month_ss/146)[ROW,COL]
data['o3_spatial_sd']=spatial_sum[ROW,COL]/146
data['o3_land_spatial_sd']=spatial_land_sum[ROW,COL]/146
data['land_neighbor_count']=land_counts[ROW,COL]
for j,name in enumerate(['NOx','population']):
    g=np.full(shape,np.nan);g[ROW,COL]=np.log1p(RAW[:,j])
    data[name+'_local_log_sd']=spatial_sd(g,True)[ROW,COL]
print('Reference-target temporal and spatial complexity complete.',flush=True)

mae_path=ROOT/'code/inflectionPoint/accuracyPoint/Europe/grid_mae_by_density.nc'
with xr.open_dataset(mae_path) as ds:
    assert ds.attrs['test_days']==146
    assert np.array_equal(ds.europe_land.values.astype(bool),land)
    mae=ds.grid_mae.values[:,:,ROW,COL].astype(float)
    site_counts=ds.site_count.values.astype(int)
assert mae.shape==(44,3,N) and np.isfinite(mae).all()

def xyz(lat,lon):
    a,b=np.deg2rad(lat),np.deg2rad(lon)
    return np.column_stack([np.cos(a)*np.cos(b),np.cos(a)*np.sin(b),np.sin(a)])

grid_xyz=xyz(LAT,LON)
sequences=[np.load(ROOT/f'code/siteDensitySimulation/cache/networks/repeat_{r:02d}_sequence.npy') for r in [1,2,3]]
flat=ROW*700+COL
assert all(set(s)==set(flat) for s in sequences)
flags=np.zeros((44,3,N),bool);tied_flags=np.zeros_like(flags)
normalized_flags=np.zeros_like(flags)
sum_distance=np.zeros(N);sum_height_difference=np.zeros(N)
sum_NOx_difference=np.zeros(N);sum_population_difference=np.zeros(N)
network_rows=[]
distance_groups=np.empty(N,dtype=np.int16)
for di,number in enumerate(site_counts):
    for ri,seq in enumerate(sequences):
        station_indices=np.searchsorted(flat,seq[:number])
        tree=cKDTree(grid_xyz[station_indices])
        chord,nearest=tree.query(grid_xyz,workers=4)
        distance=6371.0088*2*np.arcsin(np.clip(chord/2,0,1))
        nearest=station_indices[nearest]
        height=np.abs(RAW[:,2]-RAW[nearest,2])
        nx=np.abs(np.log1p(RAW[:,0])-np.log1p(RAW[nearest,0]))
        pp=np.abs(np.log1p(RAW[:,1])-np.log1p(RAW[nearest,1]))
        order=np.argsort(distance,kind='stable')
        distance_groups[order]=np.arange(N)*20//N
        # Original equal-count algorithm reproduced exactly.
        m=mae[di,ri]
        for g in range(20):
            u=distance_groups==g
            flags[di,ri,u]=m[u]>=np.quantile(m[u],.9)
            scaled=m[u]/data.o3_sd.to_numpy()[u]
            normalized_flags[di,ri,u]=scaled>=np.quantile(scaled,.9)
        # Sensitivity: all station cells share one zero-distance stratum;
        # positive distances use value quantiles, never splitting exact ties.
        zero=distance<1e-6
        if zero.any():tied_flags[di,ri,zero]=m[zero]>=np.quantile(m[zero],.9)
        if (~zero).any():
            cuts=np.unique(np.quantile(distance[~zero],np.linspace(0,1,21)))
            groups=np.searchsorted(cuts[1:-1],distance[~zero],side='right')
            ix=np.flatnonzero(~zero)
            for g in np.unique(groups):
                u=ix[groups==g]
                tied_flags[di,ri,u]=m[u]>=np.quantile(m[u],.9)
        sum_distance+=distance;sum_height_difference+=height
        sum_NOx_difference+=nx;sum_population_difference+=pp
        for g in [1,5,6,10]:
            u=data.elevation_decile.to_numpy()==g
            network_rows.append(dict(density=di+1,repeat=ri+1,site_count=int(number),elevation_decile=g,
                high_error_pct=float(flags[di,ri,u].mean()*100),tie_safe_pct=float(tied_flags[di,ri,u].mean()*100),
                mae_mean=float(m[u].mean()),mae_over_target_sd_mean=float((m[u]/data.o3_sd.to_numpy()[u]).mean()),
                nearest_distance_median_km=float(np.median(distance[u])),nearest_height_gap_median_m=float(np.median(height[u]))))
    print('Networks',di+1,'/44',int(number),'sites',flush=True)
assert np.array_equal(flags.sum(axis=(0,1)),np.rint(Z['y']*132).astype(int))
data['nearest_distance_mean_km']=sum_distance/132
data['nearest_height_gap_mean_m']=sum_height_difference/132
data['nearest_NOx_log_gap_mean']=sum_NOx_difference/132
data['nearest_population_log_gap_mean']=sum_population_difference/132
data['tie_safe_frequency_pct']=tied_flags.mean(axis=(0,1))*100
data['normalized_mae_frequency_pct']=normalized_flags.mean(axis=(0,1))*100
data['mean_mae']=mae.mean(axis=(0,1))
data['mean_mae_over_target_sd']=data.mean_mae/data.o3_sd
data['full_coverage_mae']=mae[-1].mean(axis=0)
data['full_coverage_frequency_pct']=flags[-1].mean(axis=0)*100
data['full_coverage_tie_safe_pct']=tied_flags[-1].mean(axis=0)*100
for lo,hi in [(0,11),(11,22),(22,33),(33,44),(0,40)]:
    data[f'frequency_d{lo+1:02d}_d{hi:02d}']=flags[lo:hi].mean(axis=(0,1))*100
pd.DataFrame(network_rows).to_csv(OUT/'network_density_diagnostics.csv',index=False)
data.to_csv(OUT/'mechanism_grid.csv',index=False)
np.savez_compressed(OUT/'scenario_diagnostics.npz',flags=flags,tie_safe_flags=tied_flags,
                    normalized_flags=normalized_flags,site_counts=site_counts,mae=mae.astype('float32'))
sources=[BASE/'GAM/gam_analysis_grid.npz',BASE/'persistent_high_error_frequency_top10.nc',
         BASE/'SHAP_extended_factors/explanatory_fields.nc',mae_path,
         ROOT/'code/xgboostTrain/outputs/splits/date_splits.csv']
provenance=dict(created_utc=pd.Timestamp.now(tz='UTC').isoformat(),n_cells=N,test_dates=146,
    reference='CAMS 0m AGL ozone, 13UTC; errors measure reconstruction of CAMS, not validation against monitoring observations',
    station_design='nested spatially balanced simulated sites at land grid centers; density44 contains all109835 land grids',
    NOx='EDGAR v8.1 2022 inventory kg/km2/year only; NO2 proxy not included',
    relief='SD of 3x3 neighboring grid mean elevations; not within-grid GLO30 DEM SD',
    coastline='Existing SHAP fields: distance to Natural Earth marine coastline, km',
    reference_complexity='146 fixed independent test dates; population SD; local3x3 SD averaged over dates; within-month SD removes24 year-month means',
    uncertainty='environmental diagnostic associations, not causal mediation or physical process attribution',
    original_frequency_exactly_reproduced=True,
    input_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},dynamic_sources=files)
(OUT/'data_provenance.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2))
print('PREPARATION COMPLETE',OUT,flush=True)
