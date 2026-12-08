"""Observed MAE persistence gradients and environmental profiles; no model fit."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
import pandas as pd
import xarray as xr
from rasterio.features import rasterize
from rasterio.transform import from_origin
from scipy.ndimage import label
from scipy.stats import rankdata

BASE = Path(__file__).resolve().parents[4] / 'code/paper/解释平均站点间距下的MAE差异来源'
OUT = BASE / '观测分组与热点环境画像'
GEO = Path(__file__).resolve().parents[4] / 'data/ne_50m_admin_0_countries.geojson'
OUT.mkdir(exist_ok=True)
SEED, REPS = 20261020, 2000
NAMES = ['NOx', 'population', 'elevation']
LABELS = ['NOₓ 排放强度', '人口密度', '平均海拔']
UNITS = ['kg/km²/年', '人/km²', 'm']
PLOT_LABELS = ['NOₓ emission intensity', 'Population density', 'Mean elevation']
PLOT_UNITS = ['kg km⁻² yr⁻¹', 'people km⁻²', 'm']
COLORS = ['#b84a31', '#167b99', '#65529d']
plt.rcParams.update({'font.family': 'DejaVu Sans',
                     'font.size': 10, 'axes.unicode_minus': False,
                     'pdf.fonttype': 42, 'axes.spines.top': False,
                     'axes.spines.right': False, 'savefig.facecolor': 'white'})

z = np.load(BASE / 'GAM/gam_analysis_grid.npz')
y, raw, area = z['y'] * 100, z['raw'], z['area'].astype(float)
row, col, lat, lon = [z[k] for k in ['row', 'column', 'lat', 'lon']]
n = len(y)
with xr.open_dataset(BASE / 'persistent_high_error_frequency_top10.nc') as ds:
    assert ds.sizes == {'lat': 420, 'lon': 700}
    assert n == int(ds.europe_land.values.sum()) == 109835
    assert np.array_equal(ds.high_error_count.values[row, col] / 132 * 100, y)
    assert np.max(abs(ds.lat.values[row] - lat)) < 1e-8
    assert np.max(abs(ds.lon.values[col] - lon)) < 1e-8
assert np.isfinite(raw).all() and np.isfinite(y).all()
assert (raw[:, :2] >= 0).all() and ((y >= 0) & (y <= 100)).all()
grid = np.full((420, 700), np.nan)
grid[row, col] = y
ranks = np.column_stack([(rankdata(raw[:, j], method='average') - .5) / n * 100
                         for j in range(3)])

# Resample entire spatial blocks; fixed full-sample exposure cutpoints.
bootstrap = {}
for degree in [4, 8]:
    blocks, block_index = np.unique(z[f'block{degree}'], return_inverse=True)
    draws = np.random.default_rng(SEED + degree).multinomial(
        len(blocks), np.full(len(blocks), 1 / len(blocks)), size=REPS)
    bootstrap[degree] = (block_index, len(blocks), draws)

def boot_means(values, groups, degree, weights=None):
    block_index, nb, draws = bootstrap[degree]
    ng = int(groups.max()) + 1
    weight = np.ones(n) if weights is None else weights
    sums, counts = np.zeros((nb, ng)), np.zeros((nb, ng))
    np.add.at(sums, (block_index, groups), values * weight)
    np.add.at(counts, (block_index, groups), weight)
    denominator = draws @ counts
    result = np.divide(draws @ sums, denominator,
                       out=np.full_like(denominator, np.nan), where=denominator > 0)
    return result, (counts > 0).sum(axis=0)

bin_rows, contrast_rows, plot_data = [], [], []
for j, name in enumerate(NAMES):
    groups, edges = pd.qcut(raw[:, j], 10, labels=False, retbins=True, duplicates='drop')
    assert len(edges) == 11  # Do not split equal exposure values across bins.
    draws4, nb4 = boot_means(y, groups, 4)
    draws8, nb8 = boot_means(y, groups, 8)
    for g in range(10):
        mask = groups == g
        r = dict(factor=name, decile=g + 1, lower=float(edges[g]), upper=float(edges[g+1]),
                 n_cells=int(mask.sum()), median_exposure=float(np.median(raw[mask, j])),
                 mean_frequency_pct=float(y[mask].mean()),
                 median_frequency_pct=float(np.median(y[mask])),
                 area_weighted_mean_pct=float(np.average(y[mask], weights=area[mask])),
                 n_blocks_4deg=int(nb4[g]), n_blocks_8deg=int(nb8[g]))
        for degree, draws in [(4, draws4), (8, draws8)]:
            r[f'ci{degree}_low_pct'], r[f'ci{degree}_high_pct'] = np.nanpercentile(draws[:, g], [2.5, 97.5])
        bin_rows.append(r)
    means = np.array([y[groups == g].mean() for g in range(10)])
    cr = dict(factor=name, comparison='highest decile minus lowest decile',
              difference_pp=float(means[-1] - means[0]),
              high_to_low_ratio=float(means[-1] / means[0]))
    for degree, draws in [(4, draws4), (8, draws8)]:
        cr[f'ci{degree}_low_pp'], cr[f'ci{degree}_high_pp'] = np.nanpercentile(draws[:, -1] - draws[:, 0], [2.5, 97.5])
    contrast_rows.append(cr)
    plot_data.append((means, np.nanpercentile(draws4, [2.5, 97.5], axis=0), edges))
bins = pd.DataFrame(bin_rows)
contrasts = pd.DataFrame(contrast_rows)
bins.to_csv(OUT / 'observed_decile_curves.csv', index=False)
contrasts.to_csv(OUT / 'decile_contrasts_spatial_bootstrap.csv', index=False)
print('Observed curves and spatial intervals complete.', flush=True)

features = json.loads(GEO.read_text())['features']
country = rasterize([(f['geometry'], i+1) for i, f in enumerate(features)],
                    out_shape=(420, 700), transform=from_origin(-25, 72, .1, .1),
                    dtype='int16')[::-1][row, col]

def country_description(mask, chinese=False):
    weights = np.bincount(country[mask], weights=area[mask])
    order = np.argsort(weights)[::-1]
    names = []
    for k in order:
        if weights[k] <= 0:
            continue
        prop = features[k-1]['properties'] if k else {}
        name = prop.get('NAME_ZH' if chinese else 'NAME_EN', '未分配' if chinese else 'unassigned')
        names.append(f'{name} {weights[k]/weights.sum()*100:.1f}%')
    return '; '.join(names)

component_rows, sensitivity_rows, labels_by_threshold = [], [], {}
for threshold in [40, 50, 60]:
    mask = np.zeros(grid.shape, bool)
    mask[row, col] = y >= threshold
    labels, nc = label(mask, np.ones((3, 3), dtype=int))
    ids = labels[row, col]
    counts = np.bincount(ids, minlength=nc+1)
    sizes = np.bincount(ids, weights=area, minlength=nc+1)
    order = np.argsort(sizes[1:])[::-1] + 1
    labels_by_threshold[threshold] = (labels, ids, order)
    hm = y >= threshold
    sr = dict(threshold_pct=threshold, n_cells=int(hm.sum()),
              cell_fraction_pct=float(hm.mean()*100), area_km2=float(area[hm].sum()),
              land_area_fraction_pct=float(area[hm].sum()/area.sum()*100),
              n_components=nc, top8_area_fraction_of_hotspots_pct=float(sizes[order[:8]].sum()/sizes[1:].sum()*100))
    for j, name in enumerate(NAMES):
        sr[f'{name}_median'] = float(np.median(raw[hm, j]))
    sensitivity_rows.append(sr)
    # Save every component; select the displayed eight by area, without manual exclusions.
    for rank, cid in enumerate(order, 1):
        cm = ids == cid
        cr = dict(threshold_pct=threshold, area_rank=rank, component_id=int(cid),
                  n_cells=int(counts[cid]), area_km2=float(sizes[cid]),
                  mean_frequency_pct=float(y[cm].mean()),
                  centroid_lat=float(np.average(lat[cm], weights=area[cm])),
                  centroid_lon=float(np.average(lon[cm], weights=area[cm])),
                  country_area_shares=country_description(cm),
                  country_area_shares_zh=country_description(cm, True))
        for j, name in enumerate(NAMES):
            cr[f'{name}_median'] = float(np.median(raw[cm, j]))
        component_rows.append(cr)
components = pd.DataFrame(component_rows)
sensitivity = pd.DataFrame(sensitivity_rows)
components.to_csv(OUT / 'all_connected_regions.csv', index=False)
sensitivity.to_csv(OUT / 'threshold_sensitivity.csv', index=False)
labels50, ids50, order50 = labels_by_threshold[50]
selected = order50[:8]
selected_id = np.zeros(n, dtype=np.int16)
profile_rows = []
for i, cid in enumerate(selected, 1):
    cm = ids50 == cid
    selected_id[cm] = i
    pr = components.query('threshold_pct == 50 and component_id == @cid').iloc[0].to_dict()
    pr['region'] = f'H{i}'
    pr['fraction_retained_at_60_pct'] = float((y[cm] >= 60).mean()*100)
    for degree in [4, 8]:
        pr[f'n_blocks_{degree}deg'] = int(len(np.unique(z[f'block{degree}'][cm])))
    for j, name in enumerate(NAMES):
        pr[f'{name}_q25'], pr[f'{name}_q75'] = np.percentile(raw[cm, j], [25, 75])
        pr[f'{name}_median_europe_percentile'] = float(np.median(ranks[cm, j]))
    profile_rows.append(pr)
profiles = pd.DataFrame(profile_rows)
profiles.to_csv(OUT / 'top8_region_environment_profiles.csv', index=False)

# Environmental distributions and enrichment in all high-frequency cells, not only top eight.
hot = y >= 50
environment_rows = []
enrichment_rows = []
for group_name, mask in [('Europe', np.ones(n, bool)), ('hot_ge50', hot), ('other_lt50', ~hot)]:
    for j, name in enumerate(NAMES):
        q25, median, q75 = np.percentile(raw[mask, j], [25, 50, 75])
        environment_rows.append(dict(group=group_name, factor=name, n_cells=int(mask.sum()),
            q25=q25, median=median, q75=q75, median_europe_percentile=float(np.median(ranks[mask, j]))))
for j, name in enumerate(NAMES):
    cutoff = np.percentile(raw[:, j], 75)
    exposed = (raw[:, j] >= cutoff).astype(float)*100
    means4, _ = boot_means(exposed, hot.astype(int), 4)
    means8, _ = boot_means(exposed, hot.astype(int), 8)
    p_hot, p_other = exposed[hot].mean(), exposed[~hot].mean()
    er = dict(factor=name, high_exposure_cutoff_q75=float(cutoff),
              high_exposure_pct_hot=float(p_hot), high_exposure_pct_other=float(p_other),
              difference_pp=float(p_hot-p_other), prevalence_ratio=float(p_hot/p_other))
    for degree, samples in [(4, means4), (8, means8)]:
        er[f'ci{degree}_low_pp'], er[f'ci{degree}_high_pp'] = np.nanpercentile(samples[:, 1]-samples[:, 0], [2.5, 97.5])
    enrichment_rows.append(er)
environment = pd.DataFrame(environment_rows)
enrichment = pd.DataFrame(enrichment_rows)
environment.to_csv(OUT / 'hotspots_vs_other_environment.csv', index=False)
enrichment.to_csv(OUT / 'high_exposure_enrichment.csv', index=False)
region_grid = np.zeros(grid.shape, dtype=np.int16)
region_grid[row, col] = selected_id
xr.Dataset({'frequency_pct': (('lat','lon'), grid.astype('float32')),
            'display_region_id': (('lat','lon'), region_grid),
            'component_id_at_50pct': (('lat','lon'), labels50.astype('int16'))},
           coords={'lat': np.arange(30.05, 72, .1), 'lon': np.arange(-24.95, 45, .1)},
           attrs={'region_selection': 'largest 8 components by area; eight-neighbor adjacency; frequency >=50%',
                  'response': 'MAE top10 within 20 distance strata, 44 densities x 3 repeats',
                  'outside_land': 'frequency NaN; region and component IDs 0'}).to_netcdf(
                      OUT/'hotspot_region_labels.nc', encoding={k:{'zlib':True} for k in ['frequency_pct','display_region_id','component_id_at_50pct']})
print('Connected regions, profiles and sensitivity complete.', flush=True)

def save(fig, name):
    fig.savefig(OUT/f'{name}.png', dpi=240, bbox_inches='tight')
    fig.savefig(OUT/f'{name}.pdf', bbox_inches='tight')
    plt.close(fig)

def draw_curves(axes):
    for j, ax in enumerate(axes):
        means, interval, edges = plot_data[j]
        x = np.arange(1, 11)
        ax.fill_between(x, interval[0], interval[1], color=COLORS[j], alpha=.16, lw=0)
        ax.plot(x, means, 'o-', lw=2, color=COLORS[j], ms=4)
        low = '≈0' if abs(edges[1]) < 1e-6 else f'≤{edges[1]:,.1f}'
        ax.set(xticks=x, xlabel=f'Environmental decile (low → high)\nQ1 {low}; Q10 >{edges[-2]:,.1f} {PLOT_UNITS[j]}', ylim=(0, 40),
               title=f'{chr(97+j)}) {PLOT_LABELS[j]}')
        ax.grid(axis='y', alpha=.18)
        ax.text(.02, .96, f'Q1: {means[0]:.1f}%   Q10: {means[-1]:.1f}%',
                transform=ax.transAxes, va='top', fontsize=9)
        ax.xaxis.label.set_fontsize(9)
    axes[0].set_ylabel('Mean observed high-error frequency (%)')

def rings(geometry):
    if geometry['type'] == 'Polygon':
        yield geometry['coordinates'][0]
    elif geometry['type'] == 'MultiPolygon':
        for polygon in geometry['coordinates']:
            yield polygon[0]

def draw_map(fig, ax, panel='a'):
    im = ax.imshow(grid, origin='lower', extent=(-25,45,30,72), cmap='magma_r', vmin=0, vmax=100,
                   interpolation='nearest', aspect=1/np.cos(np.deg2rad(51)))
    for f in features:
        for ring in rings(f['geometry']):
            xy=np.array(ring)
            for seg in np.split(xy, np.flatnonzero(abs(np.diff(xy[:,0]))>5)+1):
                ax.plot(seg[:,0],seg[:,1],color='#747474',lw=.35,alpha=.7)
    for i, cid in enumerate(selected, 1):
        cm=ids50==cid
        outline=(labels50==cid).astype(float)
        ax.contour(np.arange(-24.95,45,.1),np.arange(30.05,72,.1),outline,
                   levels=[.5],colors=['#00b5c8'],linewidths=.8)
        cx, cy = np.average(lon[cm], weights=area[cm]), np.average(lat[cm], weights=area[cm])
        offsets={1:(-5,4),2:(-2,4),3:(5,2),4:(5,-3),5:(-6,4),6:(5,4),7:(-3,6),8:(-5,-4)}
        dx,dy=offsets[i]
        ax.annotate(f'H{i}',(cx,cy),(cx+dx,cy+dy),color='#006b78',fontsize=10,fontweight='bold',
                    ha='center',bbox=dict(boxstyle='round,pad=.18',fc='white',ec='#00a3b5',lw=.7),
                    arrowprops=dict(arrowstyle='-',color='#008a9b',lw=.8))
    ax.set(xlim=(-25,45),ylim=(30,72),xlabel='Longitude',ylabel='Latitude',title=f'{panel}) High-error frequency and major contiguous regions')
    ax.grid(alpha=.12)
    ax.set_facecolor('#f2f4f6')
    cb=fig.colorbar(im,ax=ax,fraction=.035,pad=.025)
    cb.set_label('High-error frequency (%)')

def draw_profiles(fig, ax, panel='b'):
    cols=[f'{k}_median_europe_percentile' for k in NAMES]
    matrix=profiles[cols].to_numpy()
    im=ax.imshow(matrix,vmin=0,vmax=100,cmap='YlGnBu',aspect='auto')
    ax.set_xticks(range(3),['NOₓ emission\nintensity', 'Population\ndensity', 'Mean\nelevation'])
    ax.set_yticks(range(8),profiles.region.tolist())
    ax.set_title(f'{panel}) Environmental profiles (European percentiles)',pad=14)
    for i in range(8):
        for j in range(3):
            median=profiles.iloc[i][f'{NAMES[j]}_median']
            ax.text(j,i,f'P{matrix[i,j]:.0f}\n{median:,.0f} {PLOT_UNITS[j]}',
                    ha='center',va='center',fontsize=8,color='white' if matrix[i,j]>68 else '#18242a')
    ax.tick_params(axis='both',length=0)
    for edge in np.arange(.5,8,1):
        ax.axhline(edge,color='white',lw=1.5)
    for edge in [.5,1.5]:
        ax.axvline(edge,color='white',lw=1.5)
    cb=fig.colorbar(im,ax=ax,fraction=.04,pad=.035)
    cb.set_label('Median Europe-wide environmental percentile')

fig,axes=plt.subplots(1,3,figsize=(13.8,4.8),sharey=True)
draw_curves(axes)
fig.suptitle('Observed environmental associations with persistent high MAE',fontsize=15,y=1.02)
fig.text(.5,.01,'10,983–10,984 grid cells per decile. Shading: 95% intervals from a 4° spatial-block bootstrap (2,000 resamples).\nEach variable is grouped separately; associations are unadjusted.',ha='center',va='bottom',fontsize=8.5,linespacing=1.4)
fig.tight_layout(rect=(0,.10,1,1))
save(fig,'01_observed_decile_curves')

fig,(ax1,ax2)=plt.subplots(1,2,figsize=(14.2,7.4),gridspec_kw={'width_ratios':[1.25,1]})
draw_map(fig,ax1)
draw_profiles(fig,ax2)
fig.subplots_adjust(wspace=.30,bottom=.15,top=.9)
fig.suptitle('Persistent high-MAE regions and environmental profiles',fontsize=16,y=.98)
fig.text(.5,.055,'Cyan outlines: eight largest 8-connected regions with frequency ≥50%; all high-frequency cells enter the overall statistics.\nColor: median Europe-wide percentile (P); second line: median in original units. Mean elevation does not measure terrain relief.',ha='center',fontsize=9,linespacing=1.7)
save(fig,'02_hotspot_map_environment_profiles')

fig,ax=plt.subplots(figsize=(10.5,4.8))
x=np.arange(3)
ax.bar(x-.18,enrichment.high_exposure_pct_other,.34,color='#b5bec7',label='Other cells (frequency <50%)')
ax.bar(x+.18,enrichment.high_exposure_pct_hot,.34,color='#b84a31',label='Persistent high-error cells (frequency ≥50%)')
for i,r in enrichment.iterrows():
    ax.text(i-.18,r.high_exposure_pct_other+1,f'{r.high_exposure_pct_other:.1f}%',ha='center',fontsize=10)
    ax.text(i+.18,r.high_exposure_pct_hot+1,f'{r.high_exposure_pct_hot:.1f}%',ha='center',fontsize=10)
ax.set(xticks=x,xticklabels=PLOT_LABELS,ylim=(0,85),ylabel="Cells at or above Europe's 75th percentile (%)",
       title='Environmental enrichment in persistent high-error regions')
ax.legend(frameon=False,loc='upper right')
ax.grid(axis='y',alpha=.15)
fig.text(.5,.015,"High values use each variable's Europe-wide 75th percentile. Enrichment indicates association, not causation.",ha='center',fontsize=9)
fig.tight_layout(rect=(0,.04,1,1))
save(fig,'03_hotspot_environment_enrichment')

fig,axes=plt.subplots(1,3,figsize=(13,4))
for j,ax in enumerate(axes):
    vals=sensitivity[f'{NAMES[j]}_median'].to_numpy()
    ax.plot(sensitivity.threshold_pct,vals,'o-',color=COLORS[j],lw=2)
    ax.set(xticks=[40,50,60],xlabel='High-frequency threshold (%)',ylabel=f'Median in high-frequency cells\n({PLOT_UNITS[j]})',title=PLOT_LABELS[j])
    ax.grid(alpha=.2)
    ax.set_ylim(0,max(vals)*1.35)
    for x0,v in zip([40,50,60],vals):
        ax.annotate(f'{v:,.1f}',(x0,v),xytext=(0,8),textcoords='offset points',ha='center')
fig.suptitle('Threshold sensitivity of environmental profiles',fontsize=14,y=1.03)
fig.tight_layout()
save(fig,'04_threshold_sensitivity')

def table(frame):
    # Avoid an optional tabulate dependency.
    return '| ' + ' | '.join(frame.columns) + ' |\n| ' + ' | '.join(['---']*len(frame.columns)) + ' |\n' + '\n'.join('| ' + ' | '.join(map(str, r)) + ' |' for r in frame.itertuples(index=False,name=None))

hot_area=area[hot].sum()
top_area=area[selected_id>0].sum()
ct=[]
for j,r in contrasts.iterrows():
    q=bins[bins.factor==NAMES[j]]
    ct.append([LABELS[j],f'{q.iloc[0].mean_frequency_pct:.2f}%',f'{q.iloc[-1].mean_frequency_pct:.2f}%',
               f'{r.difference_pp:.2f}',f'[{r.ci4_low_pp:.2f}, {r.ci4_high_pp:.2f}]',f'[{r.ci8_low_pp:.2f}, {r.ci8_high_pp:.2f}]'])
profile_table=[]
for _,r in profiles.iterrows():
    shares=r.country_area_shares_zh.split('; ')
    profile_table.append([r.region,'；'.join(shares[:2]),str(int(r.n_cells)),f'{r.area_km2/1000:.1f}',
                          f'{r.mean_frequency_pct:.1f}',f'{r.NOx_median:.1f}',
                          f'{r.population_median:.1f}',f'{r.elevation_median:.1f}'])
erows=[]
for j,r in enrichment.iterrows():
    erows.append([LABELS[j],f'{r.high_exposure_cutoff_q75:.2f} {UNITS[j]}',
                  f'{r.high_exposure_pct_hot:.1f}%',f'{r.high_exposure_pct_other:.1f}%',
                  f'{r.prevalence_ratio:.2f}',f'[{r.ci4_low_pp:.1f}, {r.ci4_high_pp:.1f}]'])
sr=sensitivity.copy()
sr=sr[['threshold_pct','n_cells','cell_fraction_pct','area_km2','NOx_median','population_median','elevation_median']]
sr.columns=['频率阈值%','网格数','网格占比%','面积km²','NOx中位数','人口密度中位数','海拔中位数']
sr=sr.round(2)
report=f'''# 观测分组曲线与持续高误差区域的环境画像

## 分析对象与范围

使用已有 MAE 持续高误差频率，未重新训练预测模型，也未把 MAPE 混入分析。共有 {n:,} 个欧洲陆地网格；每个网格的频率，是在 44 档站点密度 × 3 次重复、共 132 次实验中，在相近距站距离的 20 组内进入 MAE 最高 10% 的次数/132。这里的“高”是同实验、相近距站距离条件下的相对高误差，不能直接等同于绝对 MAE 大小。

环境变量为 EDGAR v8.1 2022 年 NOₓ 排放强度（kg/km²/年）、2023/2024 测试日期加权人口密度（人/km²）与 Copernicus GLO-30 平均海拔（m）。NOₓ 不是单独 NO₂ 排放量，平均海拔也不代表地形起伏。三项均沿用已核验的 GAM 对齐网格。NOₓ 与误差研究期有年份差异。

## 1. 观测分组曲线：主结果

每个变量各自按欧洲网格分为 10 个等频组，相同数值保持在同组；每组约 10,983–10,984 个网格。纵轴是该组**实际平均高误差频率**，没有 GAM 拟合，也没有控制其他环境变量或经纬度。以网格等权为主，CSV 同时提供按网格面积加权的结果。

{table(pd.DataFrame(ct,columns=['变量','最低十分位组','最高十分位组','差值/百分点','4°分块95%区间','8°分块95%区间']))}

NOₓ 和人口密度的观测分组曲线整体向上：高排放、高人口密度环境中，网格更经常出现相对高 MAE。人口密度最低两组之间并非严格单调。海拔曲线呈非单调关系：最低海拔组频率较高，中等海拔较低，较高海拔组又升高。因此不能概括为“海拔越高，误差越高”，也不能把海拔的最高/最低组差值当作完整曲线结论。

阴影与区间为固定十分位边界下的空间分块自助法（4°主分析、8°敏感性，各 {REPS:,} 次）。每次抽取整个空间块，保留块内网格；差值使用同一次抽样中最高组与最低组的均值之差。块数分别为 {bootstrap[4][1]}、{bootstrap[8][1]}。区间反映这种空间重抽样下的稳定性，不是 132 次独立实验的二项分布置信区间，也不能消除全部空间相关。

## 2. 持续高误差区域的环境画像

以频率 ≥50%（至少 66/132 次）识别高频网格，八邻接定义连续区域，不平滑、不填补空洞、不跨空白连接。共有 {int(hot.sum()):,} 个网格，占全部网格 {hot.mean()*100:.2f}%；面积约 {hot_area:,.0f} km²，占分析陆地面积 {hot_area/area.sum()*100:.2f}%。按面积展示前八个连续区域，覆盖全部高频网格面积的 {top_area/hot_area*100:.1f}%；其余区域均保留在总体统计与完整表中。这是阈值定义的高频区域，不是经过局部空间显著性检验的统计热点。

{table(pd.DataFrame(profile_table,columns=['区域','主要国家及区域面积占比','网格数','面积/千km²','平均频率%','NOx中位数','人口密度中位数','海拔中位数/m']))}

地图与画像使用相同 H1–H8 编号。热图颜色是区域内各网格环境变量在欧洲全部网格中的百分位位置的中位数；第二行是原始单位中位数。分位数用于比较三种不同量纲，颜色不是“解释贡献”。国家归属采用 Natural Earth 网格中心点，全部网格中有 {int((country==0).sum()):,} 个不能分配，主要为海岸/边界掩膜差异；国家份额包含未分配部分，不强行补齐。完整国家份额见 CSV。

区域间环境画像有差异。H1 的 NOₓ 和人口密度中位数均高于其余七个展示区域；其他区域可以在较低排放或人口密度水平下仍持续出现高误差。不能以一个“城市高排放”因素概括全部高频区域。区域内若仅覆盖少数空间块，局部统计稳定性有限，因此不对每个区域单独报告显著性检验；区域覆盖的块数保存在画像表中。

## 3. 高频区域是否富集某类环境？

以下比较全部 ≥50% 高频网格与其余网格。将每个环境变量达到欧洲第 75 百分位及以上定义为“高值”，比较两类地区中高值环境出现的比例。“比例比”是环境构成比例之比，不是 NOₓ 导致高误差的风险比。

{table(pd.DataFrame(erows,columns=['高值环境','阈值','高频区域中比例','其他区域中比例','环境比例比','比例差4°95%区间/百分点']))}

富集图显示高频区域的环境组成，不能区分 NOₓ 与人口密度之间的共同变化。两者在原数据中高度相关，单因素曲线也可能反映区域背景、其他环境条件和观测网络等共同差异。

## 4. 阈值敏感性

{table(sr)}

40%、50%、60% 阈值下分别重新识别区域；比较的是各阈值下所有高频网格的环境中位数。热点画像表另提供 H1–H8 固定 50% 足迹中达到 60% 的网格比例。阈值敏感性有助于判断环境画像是否依赖单一门槛，不代表最优阈值选择。

## 可以支持与不能支持的结论

这组图直观回答“持续高误差通常出现在什么环境、不同区域有什么共同点或差异”。结果支持观测层面的相关环境描述，不能据此认定排放、人口或海拔造成了误差。它与 GAM 并不矛盾：这里展示未经调整的实际差异，GAM 试图区分其他变量与空间背景之后的条件关联。论文宜同时说明二者的口径，避免把观测差值写成独立效应或因果效应。

## 文件

- `01_observed_decile_curves.png/.pdf`：三因素观测分组曲线，主图。
- `02_hotspot_map_environment_profiles.png/.pdf`：连续频率地图、前八区域与环境画像，主图。
- `03_hotspot_environment_enrichment.png/.pdf`：全部高频区域的环境富集。
- `04_threshold_sensitivity.png/.pdf`：阈值敏感性。
- `observed_decile_curves.csv`：完整十分位边界、均值、4°/8°区间、面积加权均值与块数。
- `decile_contrasts_spatial_bootstrap.csv`：最高/最低十分位组差值与空间区间。
- `all_connected_regions.csv`：三个阈值下的全部连续区域。
- `top8_region_environment_profiles.csv`：前八区域的原始中位数、四分位数、环境分位位置和保留率。
- `hotspots_vs_other_environment.csv`、`high_exposure_enrichment.csv`：环境分布与富集。
- `threshold_sensitivity.csv`、`hotspot_region_labels.nc`、`summary.json`、`data_provenance.json`：敏感性、空间标签与溯源。
'''
(OUT/'结果说明.md').write_text(report,encoding='utf-8')
source_provenance=json.loads((BASE/'GAM/data_provenance.json').read_text())
hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [BASE/'GAM/gam_analysis_grid.npz',BASE/'persistent_high_error_frequency_top10.nc',GEO,Path(__file__)]}
provenance=dict(upstream=source_provenance,inputs_sha256=hashes,seed=SEED,bootstrap_replicates=REPS,
    grouping='univariate equal-count deciles; fixed cutpoints; tied values never split',
    uncertainty='resample whole 4/8 degree blocks; percentile intervals; not model adjusted',
    hotspot='frequency>=50%; eight-neighbor adjacency; top8 by physical area; sensitivities40/60',
    response_grid_verified_against_source=True)
(OUT/'data_provenance.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2),encoding='utf-8')
summary=dict(n_cells=n,mean_frequency_pct=float(y.mean()),hot_n=int(hot.sum()),
    hot_cell_pct=float(hot.mean()*100),hot_area_km2=float(hot_area),
    hot_area_pct=float(hot_area/area.sum()*100),top8_hot_area_pct=float(top_area/hot_area*100),
    contrasts=contrasts.to_dict('records'),enrichment=enrichment.to_dict('records'),
    sensitivity=sensitivity.to_dict('records'),all_checks_passed=True)
(OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
print('FINISHED',OUT,flush=True)
