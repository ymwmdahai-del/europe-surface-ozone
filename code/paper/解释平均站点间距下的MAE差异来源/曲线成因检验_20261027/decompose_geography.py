"""Exact descriptive decomposition: regional composition versus within-region differences."""
import numpy as np
import pandas as pd
from pathlib import Path

OUT=Path(__file__).resolve().parents[4] / 'code/paper/解释平均站点间距下的MAE差异来源/曲线成因检验_20261027'
s=(OUT/'analyze_diagnostics.py').read_text()
exec(s[:s.index('BALANCE=[]')])
E=D.elevation_decile.to_numpy()
records=[]
for name,a in [('low',E==1),('high',E==10)]:
    b=np.isin(E,[5,6])
    for controls in [['block4'],['block4','NOx','population']]:
        code=pd.MultiIndex.from_arrays([D[k].to_numpy() if k=='block4' else bins[k] for k in controls]).factorize()[0]
        counts_a=np.bincount(code,weights=a.astype(float));counts_b=np.bincount(code,weights=b.astype(float))
        shared=(counts_a>=2)&(counts_b>=2)
        ids=np.flatnonzero(shared)
        na,nb=counts_a[ids],counts_b[ids]
        ua=np.bincount(code,weights=a*D.frequency_pct.to_numpy())[ids]/na
        ub=np.bincount(code,weights=b*D.frequency_pct.to_numpy())[ids]/nb
        pa,pb=na/na.sum(),nb/nb.sum()
        composition=np.sum((pa-pb)*(ua+ub)/2)
        within=np.sum((pa+pb)*(ua-ub)/2)
        raw=np.sum(pa*ua)-np.sum(pb*ub)
        assert abs(composition+within-raw)<1e-10
        r=dict(elevation_band=name,strata=';'.join(controls),n_shared_strata=len(ids),
            n_a=int(na.sum()),n_b=int(nb.sum()),coverage_a_pct=na.sum()/a.sum()*100,
            coverage_b_pct=nb.sum()/b.sum()*100,raw_difference_shared_pp=raw,
            composition_component_pp=composition,within_stratum_component_pp=within)
        for degree,(ix,nblocks,draws) in BOOT.items():
            # Each stratum belongs entirely to its4/8degree parent block.
            first=np.full(len(counts_a),-1,int)
            _,locations=np.unique(code,return_index=True)
            first[code[locations]]=locations
            block=ix[first[ids]]
            mult=draws[:,block]
            na_b=mult*na;nb_b=mult*nb
            wa=na_b/na_b.sum(axis=1,keepdims=True);wb=nb_b/nb_b.sum(axis=1,keepdims=True)
            comp=((wa-wb)*(ua+ub)/2).sum(axis=1)
            intr=((wa+wb)*(ua-ub)/2).sum(axis=1)
            for key,value in [('composition',comp),('within',intr)]:
                r[f'{key}_ci{degree}_low_pp'],r[f'{key}_ci{degree}_high_pp']=np.percentile(value,[2.5,97.5])
        records.append(r)
pd.DataFrame(records).to_csv(OUT/'regional_composition_decomposition.csv',index=False)
print(pd.DataFrame(records).round(3).to_string(index=False))
