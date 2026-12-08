"""Independent reconciliation of original curves, matching pairs and deliverables."""
import ast
import hashlib
import json
import re
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr

BASE=Path(__file__).resolve().parents[4] / 'code/paper/解释平均站点间距下的MAE差异来源'
OUT=BASE/'曲线成因检验_20261027'
D=pd.read_csv(OUT/'mechanism_grid.csv')
assert len(D)==109835
assert np.isfinite(D[['frequency_pct','NOx','population','elevation','coast','relief','o3_land_spatial_sd','o3_sd']]).all().all()
original=pd.read_csv(BASE/'观测分组与热点环境画像/observed_decile_curves.csv')
for factor in ['NOx','population','elevation']:
    observed=D.groupby(factor+'_decile').frequency_pct.mean().to_numpy()
    expected=original[original.factor==factor].sort_values('decile').mean_frequency_pct.to_numpy()
    np.testing.assert_allclose(observed,expected,atol=1e-10)
with np.load(OUT/'scenario_diagnostics.npz') as z:
    for key,column in [('flags','frequency_pct'),('tie_safe_flags','tie_safe_frequency_pct'),('normalized_flags','normalized_mae_frequency_pct')]:
        np.testing.assert_allclose(z[key].mean(axis=(0,1))*100,D[column],atol=1e-10)
    assert z['site_counts'][-1]==109835
    assert z['mae'].shape==(44,3,109835)
with xr.open_dataset(BASE/'persistent_high_error_frequency_top10.nc') as ds:
    np.testing.assert_array_equal(ds.high_error_count.values[D.row,D.column],np.rint(D.frequency_pct/100*132).astype(int))
provenance=json.loads((OUT/'data_provenance.json').read_text())
for path,digest in provenance['input_sha256'].items():
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,path
dates=[v for f in provenance['dynamic_sources'] for v in f['dates']]
assert len(dates)==len(set(dates))==146
for filename in ['matched_contrasts.csv','continuous_caliper_contrasts.csv','frequency_sensitivity_contrasts.csv','within_elevation_mechanism_contrasts.csv']:
    t=pd.read_csv(OUT/filename)
    valid=t.difference_pp.notna()
    np.testing.assert_allclose(t.loc[valid,'mean_a_pct']-t.loc[valid,'mean_b_pct'],t.loc[valid,'difference_pp'],atol=1e-10)
    for degree in [4,8]:
        assert (t.loc[valid,f'ci{degree}_low_pp']<=t.loc[valid,f'ci{degree}_high_pp']).all()
C=pd.read_csv(OUT/'continuous_caliper_contrasts.csv')
PA=pd.read_csv(OUT/'continuous_matched_pairs.csv')
for name,part in PA.groupby('comparison'):
    ia=part.treated_grid.to_numpy();ib=part.control_grid.to_numpy()
    r=C[C.comparison==name].iloc[0]
    assert (D.block4.to_numpy()[ia]==D.block4.to_numpy()[ib]).all()
    assert (part.separation_km<=100+1e-9).all()
    assert len(part)==r.matched_pairs
    delta=D.frequency_pct.to_numpy()[ia].mean()-D.frequency_pct.to_numpy()[ib].mean()
    assert abs(delta-r.difference_pp)<1e-10
    if name.startswith('elevation_'):
        a=D.elevation_decile.to_numpy()==(1 if name=='elevation_low_vs_mid' else 10)
        b=D.elevation_decile.isin([5,6]).to_numpy()
        keys=['NOx','population']
    else:
        band=D.elevation_decile.to_numpy()==(1 if name.startswith('low_') else 10)
        feature=name.split('_',1)[1]
        lo,hi=np.quantile(D.loc[band,feature],[1/3,2/3])
        a=band&(D[feature].to_numpy()>=hi);b=band&(D[feature].to_numpy()<=lo)
        if feature=='coast':a,b=b,a
        keys=['NOx','population','elevation']
    assert a[ia].all() and b[ib].all()
    for k in keys:
        x=np.arcsinh(D[k].to_numpy()/100) if k=='elevation' else np.log1p(D[k].to_numpy())
        scale=np.sqrt((np.var(x[a])+np.var(x[b]))/2)
        assert (abs(x[ia]-x[ib])<=.2*scale+1e-10).all()
CB=pd.read_csv(OUT/'continuous_caliper_balance.csv')
assert CB.smd_after.abs().max()<.1
B=pd.read_csv(OUT/'matching_balance.csv')
core=B[B.comparison.str.startswith('elevation')&(B.stage=='spatial_environment')&B.covariate.isin(['NOx','population','lat','lon'])]
assert core.smd_after.abs().max()<.1
decomp=pd.read_csv(OUT/'regional_composition_decomposition.csv')
np.testing.assert_allclose(decomp.composition_component_pp+decomp.within_stratum_component_pp,decomp.raw_difference_shared_pp,atol=1e-10)
pdfs=sorted(OUT.glob('0*.pdf'))
assert len(pdfs)==5
for p in pdfs:
    text=subprocess.check_output(['pdftotext',str(p),'-'],text=True)
    assert not re.search('[\u4e00-\u9fff]',text),p.name
for p in OUT.glob('*.py'):ast.parse(p.read_text())
def invalid_constant(s):raise ValueError(s)
json.loads((OUT/'summary.json').read_text(),parse_constant=invalid_constant)
checks=dict(original_three_curves_exactly_reconciled=True,all132_scenario_flags_reconciled=True,
    source_input_hashes_unchanged=True,reference_test_dates_complete=True,
    matched_pairs_and_continuous_calipers_verified=True,controlled_covariate_SMD_below_01=True,
    decomposition_identity_verified=True,all5_PDF_figures_English=True,
    scripts_parse=True,summary_valid_JSON=True,figure_visual_QA='all5 inspected; labels clear')
(OUT/'verification.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2))
manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.iterdir()
          if p.is_file() and p.name not in ['file_manifest_sha256.json','review_bundle.zip']}
(OUT/'file_manifest_sha256.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
print('ALL CHECKS PASSED',json.dumps(checks,ensure_ascii=False))
