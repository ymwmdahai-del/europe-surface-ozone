"""Continuous-caliper sensitivity to coarse exposure strata; all tests reported."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

OUT=Path(__file__).resolve().parents[4] / 'code/paper/解释平均站点间距下的MAE差异来源/曲线成因检验_20261027'
# Reuse the explicitly defined fixed-weight spatial-bootstrap calculation only.
source=(OUT/'analyze_diagnostics.py').read_text()
exec(source[:source.index('BALANCE=[]')])
E=D.elevation_decile.to_numpy()
mid=np.isin(E,[5,6])
tests=[('elevation_low_vs_mid',E==1,mid,False),('elevation_high_vs_mid',E==10,mid,False)]
for band,mask in [('low',E==1),('high',E==10)]:
    for feature in ['coast','relief','o3_land_spatial_sd','nearest_height_gap_mean_m','o3_sd']:
        lo,hi=np.quantile(D.loc[mask,feature],[1/3,2/3])
        a=mask&(D[feature].to_numpy()>=hi);b=mask&(D[feature].to_numpy()<=lo)
        if feature=='coast':a,b=b,a
        tests.append((band+'_'+feature,a,b,True))

results,balance,pair_rows=[],[],[]
for name,a,b,control_elevation in tests:
    a=np.asarray(a);b=np.asarray(b)
    keys=['NOx','population']+(['elevation'] if control_elevation else [])
    values=np.column_stack([np.log1p(D.NOx),np.log1p(D.population)]+
        ([np.arcsinh(D.elevation/100)] if control_elevation else []))
    scale=np.sqrt((np.var(values[a],axis=0)+np.var(values[b],axis=0))/2)
    standardized=values/np.maximum(scale,1e-12)
    chosen_a=[];chosen_b=[];km=[]
    for block in np.intersect1d(D.loc[a,'block4'].unique(),D.loc[b,'block4'].unique()):
        aa=np.flatnonzero(a&(D.block4.to_numpy()==block))
        bb=np.flatnonzero(b&(D.block4.to_numpy()==block))
        if not len(aa) or not len(bb):continue
        cosine=np.cos(np.deg2rad(D.loc[np.r_[aa,bb],'lat'].mean()))
        xy=np.column_stack([D.lat.to_numpy()*111.195,D.lon.to_numpy()*111.195*cosine])
        x=np.column_stack([standardized,xy/100])
        k=min(128,len(bb))
        dist,index=cKDTree(x[bb]).query(x[aa],k=k,workers=2)
        if k==1:dist=dist[:,None];index=index[:,None]
        candidates=bb[index]
        cov_diff=np.max(abs(standardized[aa,None,:]-standardized[candidates]),axis=2)
        spatial=np.linalg.norm(xy[aa,None,:]-xy[candidates],axis=2)
        valid=(cov_diff<=.2)&(spatial<=100)
        score=np.where(valid,dist,np.inf)
        best=score.argmin(axis=1);keep=np.isfinite(score[np.arange(len(aa)),best])
        matched=candidates[np.arange(len(aa)),best]
        chosen_a.extend(aa[keep].tolist());chosen_b.extend(matched[keep].tolist())
        km.extend(spatial[np.arange(len(aa)),best][keep].tolist())
    ia=np.asarray(chosen_a,int);ib=np.asarray(chosen_b,int)
    r=dict(comparison=name,method='nearest_neighbor_with_replacement',
        caliper='each log exposure and within-band transformed elevation<=0.2pooledSD; separation<=100km; same4degreeblock',
        matched_pairs=len(ia),n_a_total=int(a.sum()),coverage_a_pct=len(ia)/a.sum()*100,
        n_unique_controls=len(np.unique(ib)),n_blocks=int(D.loc[ia,'block4'].nunique()) if len(ia) else 0)
    if len(ia):
        wa=np.bincount(ia,minlength=N).astype(float);wb=np.bincount(ib,minlength=N).astype(float)
        r.update(interval_difference(D.frequency_pct.to_numpy(),wa,wb))
        r['ess_b']=float(wb.sum()**2/(wb@wb));r['median_separation_km']=float(np.median(km))
        for key in ['NOx','population','lat','lon']+(['elevation'] if control_elevation else []):
            x=np.arcsinh(D[key]/100).to_numpy() if key=='elevation' else np.log1p(D[key]).to_numpy() if key in ['NOx','population'] else D[key].to_numpy()
            sd=np.sqrt((np.var(x[a])+np.var(x[b]))/2)
            balance.append(dict(comparison=name,covariate=key,smd_after=(np.mean(x[ia])-np.mean(x[ib]))/sd))
        pair_rows.extend(dict(comparison=name,treated_grid=int(i),control_grid=int(j),separation_km=float(k)) for i,j,k in zip(ia,ib,km))
    results.append(r)
    print(name,'pairs',len(ia),'difference',round(r.get('difference_pp',np.nan),3),flush=True)
pd.DataFrame(results).to_csv(OUT/'continuous_caliper_contrasts.csv',index=False)
pd.DataFrame(balance).to_csv(OUT/'continuous_caliper_balance.csv',index=False)
pd.DataFrame(pair_rows).to_csv(OUT/'continuous_matched_pairs.csv',index=False)
print('CONTINUOUS CALIPER VALIDATION COMPLETE',flush=True)
