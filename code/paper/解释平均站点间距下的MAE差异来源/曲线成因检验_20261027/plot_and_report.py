"""English diagnostic figures and a Chinese paper paragraph with evidence limits."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parents[4] / 'code/paper/解释平均站点间距下的MAE差异来源'
OUT=BASE/'曲线成因检验_20261027'
D=pd.read_csv(OUT/'mechanism_grid.csv')
P=pd.read_csv(OUT/'elevation_environment_profiles.csv')
band_records=[]
for name,mask in [('low',D.elevation_decile==1),('middle',D.elevation_decile.isin([5,6])),('high',D.elevation_decile==10)]:
    r=dict(band=name,n=int(mask.sum()))
    for key in ['elevation','NOx','population','coast','relief','o3_land_spatial_sd','o3_sd','o3_within_month_sd','lat','nearest_height_gap_mean_m']:
        r[key]=float(D.loc[mask,key].median())
    r['frequency_pct']=float(D.loc[mask,'frequency_pct'].mean())
    r['coastal30_pct']=float((D.loc[mask,'coast']<=30).mean()*100)
    band_records.append(r)
pd.DataFrame(band_records).to_csv(OUT/'three_elevation_band_summary.csv',index=False)
G=pd.DataFrame(band_records).set_index('band')
M=pd.read_csv(OUT/'matched_contrasts.csv')
C=pd.read_csv(OUT/'continuous_caliper_contrasts.csv')
K=pd.read_csv(OUT/'within_elevation_mechanism_contrasts.csv')
S=pd.read_csv(OUT/'frequency_sensitivity_contrasts.csv')
B=pd.read_csv(OUT/'matching_balance.csv')
CB=pd.read_csv(OUT/'continuous_caliper_balance.csv')
ND=pd.read_csv(OUT/'network_density_diagnostics.csv')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,
                     'axes.spines.top':False,'axes.spines.right':False})
COLORS=['#b24c36','#2a7894','#66539c']

def save(fig,name):
    fig.savefig(OUT/f'{name}.png',dpi=240,bbox_inches='tight')
    fig.savefig(OUT/f'{name}.pdf',bbox_inches='tight')
    plt.close(fig)

def table(frame):
    return '| '+' | '.join(frame.columns)+' |\n| '+' | '.join(['---']*len(frame.columns))+' |\n'+'\n'.join('| '+' | '.join(map(str,r))+' |' for r in frame.itertuples(index=False,name=None))

original=pd.read_csv(BASE/'观测分组与热点环境画像/observed_decile_curves.csv')
e=original[original.factor=='elevation'].sort_values('decile')
fig,axes=plt.subplots(2,3,figsize=(13.7,7.6))
x=np.arange(1,11)
axes[0,0].fill_between(x,e.ci4_low_pct,e.ci4_high_pct,color=COLORS[2],alpha=.18)
axes[0,0].plot(x,e.mean_frequency_pct,'o-',color=COLORS[2],ms=4)
axes[0,0].set(title='a) Observed high-error frequency',ylabel='Mean frequency (%)',ylim=(0,30))
spec=[('coast_median','b) Proximity to the coast','Median distance (km)',COLORS[0]),
      ('relief_median','c) Local terrain heterogeneity','Median 3 × 3 elevation SD (m)',COLORS[2]),
      ('o3_land_spatial_sd_median','d) O₃ spatial heterogeneity','Median local O₃ SD (µg m⁻³)',COLORS[1]),
      ('o3_sd_median','e) O₃ temporal variability','Median temporal O₃ SD (µg m⁻³)',COLORS[1]),
      ('lat_median','f) Geographic composition','Median latitude (°N)',COLORS[0])]
for ax,(key,title,ylabel,color) in zip(axes.flat[1:],spec):
    ax.plot(x,P[key],'o-',color=color,ms=4)
    ax.set(title=title,ylabel=ylabel)
for ax in axes.flat:
    ax.set(xticks=x,xlabel='Elevation decile (low → high)')
    ax.grid(axis='y',alpha=.18)
fig.suptitle('Environmental and reference-field contrasts along the elevation curve',fontsize=14)
fig.text(.5,.01,'O₃ spatial SD: land-only 3 × 3 neighborhood SD averaged over 146 test dates. Temporal SD: variation across the same dates.\nEnvironmental profiles use medians; frequency uses the grid-cell mean. These diagnostics do not identify causal processes.',ha='center',fontsize=8.5)
fig.tight_layout(rect=(0,.065,1,.97))
save(fig,'01_elevation_diagnostic_profiles')

fig,axes=plt.subplots(1,2,figsize=(13,4.9),sharex=True)
stage_names=[('raw','Unadjusted'),('environment','Exposure strata'),('spatial_environment','Exposure + region strata'),('continuous','Continuous calipers')]
for ax,comparison,title in zip(axes,['elevation_low_vs_mid','elevation_high_vs_mid'],['a) Low vs. middle elevation','b) High vs. middle elevation']):
    for i,(stage,label) in enumerate(stage_names):
        r=(C[C.comparison==comparison] if stage=='continuous' else M[(M.comparison==comparison)&(M.stage==stage)]).iloc[0]
        lo,hi=r.ci4_low_pp,r.ci4_high_pp
        ax.errorbar(r.difference_pp,i,xerr=[[r.difference_pp-lo],[hi-r.difference_pp]],fmt='o',color=COLORS[0] if i==0 else COLORS[1],capsize=3)
        coverage=r.coverage_a_pct
        ax.annotate(f'{r.difference_pp:+.1f} pp; coverage {coverage:.0f}%',(r.difference_pp,i),xytext=(0,11),textcoords='offset points',ha='center',fontsize=8)
    ax.axvline(0,color='#808080',lw=.8)
    ax.set(yticks=range(4),yticklabels=[r[1] for r in stage_names],title=title,
           xlabel='High-error frequency contrast (percentage points)',ylim=(3.55,-.6),xlim=(-28,20))
    ax.grid(axis='x',alpha=.15)
fig.suptitle('Does the elevation contrast persist in comparable environments?',fontsize=14)
fig.text(.5,.015,'Middle reference: elevation deciles 5–6 (146–208 m). Bars: 95% intervals from 4° spatial blocks.\nCoverage refers to low/high cells retained. Matching designs target different overlap populations; contrasts are not a causal decomposition.',ha='center',fontsize=8.5)
fig.tight_layout(rect=(0,.09,1,.96))
save(fig,'02_environment_and_region_matched_contrasts')

fig,axes=plt.subplots(1,2,figsize=(13.2,5),sharex=True)
for ax,band,title in zip(axes,['low','high'],['a) Within low-elevation cells','b) Within high-elevation cells']):
    for i,(feature,label) in enumerate([('coast','Near vs. far coast'),('relief','High vs. low terrain SD'),('o3_land_spatial_sd','High vs. low O₃ spatial SD')]):
        name=band+'_'+feature
        for offset,method,frame,color,marker in [(-.10,'Strata',K,COLORS[1],'o'),(.10,'Calipers',C,COLORS[0],'s')]:
            subset=frame[frame.comparison==name]
            if 'stage' in subset:subset=subset[subset.stage=='spatial_environment']
            r=subset.iloc[0]
            if not np.isfinite(r.get('difference_pp',np.nan)):continue
            ax.errorbar(r.difference_pp,i+offset,xerr=[[r.difference_pp-r.ci4_low_pp],[r.ci4_high_pp-r.difference_pp]],fmt=marker,color=color,capsize=2,label=method if i==0 else None)
    ax.axvline(0,color='#808080',lw=.8)
    ax.set(yticks=range(3),yticklabels=['Near vs. far coast','High vs. low terrain SD','High vs. low O₃ spatial SD'],
           title=title,xlabel='High-error frequency contrast (percentage points)',ylim=(2.7,-.6))
    ax.grid(axis='x',alpha=.15)
axes[0].legend(frameon=False,loc='lower right',fontsize=9)
fig.suptitle('Exploratory environmental contrasts within elevation bands',fontsize=14)
fig.text(.5,.01,'Tails are the within-band lower/upper tertiles. Matching includes NOₓ, population, elevation and geography. Bars: 4° spatial-block 95% intervals.\nStrict calipers retain only 120 coastal pairs, 381 high-terrain pairs and 46 high-O₃-gradient pairs; extrapolation beyond these subsets is unsupported.',ha='center',fontsize=8.2)
fig.tight_layout(rect=(0,.09,1,.96))
save(fig,'03_within_band_mechanism_checks')

fig,axes=plt.subplots(1,2,figsize=(12.6,4.8),sharey=True)
for ax,outcome,title in zip(axes,['high_error_pct','tie_safe_pct'],['a) Original distance strata','b) Zero-distance ties kept together']):
    for g,label,color in [(1,'Low: Q1',COLORS[0]),(5,'Middle: Q5–Q6',COLORS[1]),(10,'High: Q10',COLORS[2])]:
        m=ND.elevation_decile.isin([5,6]) if g==5 else ND.elevation_decile==g
        yy=ND[m].groupby('site_count')[outcome].mean()
        ax.plot(yy.index,yy.values,label=label,color=color,lw=1.6)
    ax.set(xscale='log',xlabel='Number of simulated sites',title=title)
    ax.axvline(21967,color='#999999',ls=':',lw=1)
    ax.grid(alpha=.15)
axes[0].set_ylabel('Mean high-error frequency (%)')
axes[0].legend(frameon=False,fontsize=9)
fig.suptitle('Station-network and distance-tie sensitivity',fontsize=14)
fig.text(.5,.01,'Original curves average all 44 densities × 3 repeats. The vertical dotted line marks the end of the legacy 40 densities.\nThe final network covers all 109,835 land grids. Its zero-distance strata are sensitive to tie handling.',ha='center',fontsize=8.5)
fig.tight_layout(rect=(0,.085,1,.96))
save(fig,'04_network_and_distance_tie_sensitivity')

factor_rows=[]
for factor in ['NOx','population']:
    for decile,part in D.groupby(factor+'_decile'):
        factor_rows.append(dict(factor=factor,decile=int(decile),n_cells=len(part),
            frequency_pct=part.frequency_pct.mean(),o3_spatial_sd_median=part.o3_land_spatial_sd.median(),
            NOx_median=part.NOx.median(),population_median=part.population.median(),coast_median=part.coast.median()))
F=pd.DataFrame(factor_rows)
F.to_csv(OUT/'NOx_population_complexity_profiles.csv',index=False)
fig,axes=plt.subplots(1,3,figsize=(13.5,4.3))
for ax,factor,title,color in zip(axes[:2],['NOx','population'],['a) NOₓ deciles','b) Population deciles'],COLORS):
    part=F[F.factor==factor]
    ax.plot(part.decile,part.o3_spatial_sd_median,'o-',color=color)
    ax.set(xticks=range(1,11),xlabel='Environmental decile (low → high)',ylabel='Median local O₃ SD (µg m⁻³)',title=title)
    ax.grid(alpha=.15)
J=pd.read_csv(OUT/'joint_NOx_population_quintiles.csv')
matrix=J.pivot(index='population',columns='NOx',values='mean_frequency_pct').reindex(index=range(5),columns=range(5)).to_numpy()
cell_counts=J.pivot(index='population',columns='NOx',values='n_cells').reindex(index=range(5),columns=range(5)).to_numpy()
im=axes[2].imshow(matrix,origin='lower',vmin=0,vmax=30,cmap='YlOrRd',aspect='auto')
axes[2].set(xticks=range(5),xticklabels=range(1,6),yticks=range(5),yticklabels=range(1,6),
            xlabel='NOₓ quintile',ylabel='Population quintile',title='c) Joint environmental association')
for i in range(5):
    for j in range(5):
        if np.isfinite(matrix[i,j]):axes[2].text(j,i,f'{matrix[i,j]:.1f}\nn={int(cell_counts[i,j]):,}',ha='center',va='center',fontsize=6.5)
fig.colorbar(im,ax=axes[2],fraction=.04,pad=.03,label='Mean frequency (%)')
fig.suptitle('Emission, population and reference O₃ spatial heterogeneity',fontsize=14)
fig.text(.5,.01,'Spatial heterogeneity is measured on the CAMS reference field. Empty joint bins indicate absent combinations; sparse bins are descriptive only.\nNOₓ and population are strongly correlated (Spearman ρ = 0.854); the two curves do not establish separate causal effects.',ha='center',fontsize=8.5)
fig.tight_layout(rect=(0,.11,1,.96))
save(fig,'05_emissions_population_and_spatial_heterogeneity')

paper='''高误差频率随NOₓ排放强度和人口密度升高而整体增加，而随平均海拔呈两端偏高的非单调变化。高排放和人口密集环境同时具有更大的参考臭氧空间异质性，提示局地空间结构的重建困难可能参与形成前两条曲线的上升。海拔曲线则更符合不同区域环境组合的差异：最低海拔组（≤42.3 m）有63.4%的网格距海岸不足30 km，且排放和人口密度均高于中间海拔组（146–208 m）；其全域高误差频率差异为11.62个百分点，在排放、人口和地区分层匹配的可比样本中仍为4.89个百分点（4°空间分块95%区间：2.72–7.21），提示近海环境可能参与形成低海拔端的高频误差。最高海拔组（>728.8 m）具有更大的局地地形起伏和参考臭氧空间差异，但在同地区可比样本中未保留稳定的正向海拔关联；高海拔组内部较大地形起伏仍与较高误差频率相伴。因此，海拔曲线更可能反映海岸、地形及地理背景的共同变化，排放与人口曲线也不能分别归因为二者的独立作用。这些解释针对CAMS近地面臭氧的重建误差，尚不构成具体化学或输送过程的因果归因。'''
(OUT/'论文解释段落.md').write_text(paper+'\n',encoding='utf-8')

core=M[M.stage.isin(['raw','environment','spatial_environment'])&M.comparison.str.startswith('elevation')].copy()
core['对比']=core.comparison.map({'elevation_low_vs_mid':'低—中','elevation_high_vs_mid':'高—中'})
core['设计']=core.stage.map({'raw':'全域未调整','environment':'排放+人口分层','spatial_environment':'排放+人口+4°地区匹配'})
core['差值/百分点']=core.difference_pp.map(lambda x:f'{x:.2f}')
core['4°95%区间']=core.apply(lambda r:f'[{r.ci4_low_pp:.2f}, {r.ci4_high_pp:.2f}]',axis=1)
core['8°95%区间']=core.apply(lambda r:f'[{r.ci8_low_pp:.2f}, {r.ci8_high_pp:.2f}]',axis=1)
core['前组保留%']=core.coverage_a_pct.round(1)
core['参考组保留%']=core.coverage_b_pct.round(1)
band=G[['frequency_pct','NOx','population','coast','coastal30_pct','relief','o3_land_spatial_sd','o3_sd','lat']].reset_index().round(2)
band.columns=['海拔组','平均频率%','NOx中位数','人口中位数','距岸中位数/km','距岸≤30km占比%','地形SD中位数/m','臭氧空间SD中位数','臭氧时间SD中位数','纬度中位数']
mechan=K[K.stage=='spatial_environment'].copy()
mechan['4°区间']=mechan.apply(lambda r:f'[{r.ci4_low_pp:.2f}, {r.ci4_high_pp:.2f}]',axis=1)
mechan['8°区间']=mechan.apply(lambda r:f'[{r.ci8_low_pp:.2f}, {r.ci8_high_pp:.2f}]',axis=1)
strict=C.copy()
strict['4°区间']=strict.apply(lambda r:f'[{r.ci4_low_pp:.2f}, {r.ci4_high_pp:.2f}]' if pd.notna(r.difference_pp) else '无可比样本',axis=1)
strict['8°区间']=strict.apply(lambda r:f'[{r.ci8_low_pp:.2f}, {r.ci8_high_pp:.2f}]' if pd.notna(r.difference_pp) else '无可比样本',axis=1)
rho=D[['NOx','population']].corr(method='spearman').iloc[0,1]
report=f'''# 三条观测分组曲线的成因检验（2026-10-27）

## 首要发现

原图的海拔“两端偏高”不能直接解释为海拔两端具有统一的独立致误作用。低海拔端与排放/人口、近海条件共同出现；最高海拔端对地理区域构成极为敏感，在同地区可比样本中没有稳定的正向海拔关联。高海拔内部的地形起伏关联比“海拔本身越高越难预测”更有证据。具体海陆环流、NO滴定或垂直输送只能作为物理解释线索，未在此获得过程因果识别。

## 论文解释段落

{paper}

## 研究对象与重要边界

- 逐项重算44档密度×3次重复；132个情景的逐网格高误差计数与原图文件完全一致。20个距站组内MAE最高10%定义保持原样。
- 参考值为146个独立测试日期13UTC的CAMS近地面0m AGL臭氧，单位µg/m³。这里不是对真实监测观测的误差归因，CAMS自身的观测偏差没有被本实验评估。
- 训练站是陆地网格中心的空间均衡模拟站网；第44档网络覆盖全部109,835个陆地网格。不能把高海拔高误差直接写成“真实山区监测站不足”。
- 仅使用EDGAR v8.1 2022年NOₓ排放清单，不将CAMS NO₂柱浓度或NO₂空间变率加入本次解释变量。人口密度沿用按测试日期加权2023/2024人数/面积。排放年份与测试期存在差异。
- 低海拔=Q1≤42.28m，中间参考=Q5–Q6的146.08–207.75m，高海拔=Q10>728.82m。这些是原图的十分位范围，不能把146–208m称为一般意义的“中高山”。参考改为Q4–Q7也作了敏感性检验。

## 1. 海拔组的实际环境差异

{table(band)}

臭氧空间SD：在每天的参考臭氧场上计算3×3陆地邻域SD，再跨146天平均，最后取海拔组内中位数。它描述附近格点浓度差异，不是模型误差，也不是时间波动。地形SD为3×3格点平均高程的SD（0.3°邻域），不是30m DEM的像元内部起伏。臭氧时间SD按同146天计算，包含季节变化；另保存去除24个年-月均值后的组内时间SD。

高海拔组臭氧时间SD中位数14.48，低于中间组18.77；去月均值后的时间SD也更低。将MAE除以各格点参考臭氧时间SD后，重新标记距站组内最高10%，高海拔端仍偏高。因此不能将高海拔端回升解释为“臭氧时间波动更大导致MAE更大”。

## 2. 在相近环境与地区内比较

使用粗化精确匹配：排放、人口分别取全域五分位，与4°地理块联合分层；只保留两组各至少2格的层。采用层内重叠权重nA×nB/(nA+nB)，两组获得相同层权重。报告同一重叠人群中的加权频率差。置信区间来自固定匹配权重下4°/8°空间整块重抽样各2,000次，不把132个嵌套站网当作独立二项试验。

{table(core[['对比','设计','差值/百分点','4°95%区间','8°95%区间','前组保留%','参考组保留%']])}

主匹配中，排放和人口的连续对数值以及经纬度SMD绝对值均小于0.1，平衡优于全域直接比较。低海拔差异仍为正。最高海拔的差异不再为正，8°地理匹配时接近0。这与原始高海拔曲线包含明显地区构成差异相容，但不同匹配设计保留的样本不同，不能把差值缩减比例称为某因素的解释贡献，也不能反过来宣称高海拔具有保护作用。

改用2°/8°地区、三/十分位环境分层、Q4–Q7参考组，结果全部保存在`matched_contrasts.csv`。加入海岸/起伏粗分箱后，部分连续变量仍不平衡，不将这类过度分层结果视为机制贡献估计。全部SMD保存在`matching_balance.csv`。

## 3. 更严格的连续卡尺匹配

同4°地理块内，每个环境对数变量差异≤0.2个合并SD，距离≤100km；高低机制比较另要求变换后的海拔差异≤0.2SD。在最多128个最近候选中选一个合格对照，允许重复使用对照，报告唯一对照数和有效样本量。全部匹配对已保存，便于复核；这不是最优匹配或覆盖全域的效应估计。

{table(strict[['comparison','matched_pairs','n_unique_controls','ess_b','coverage_a_pct','n_blocks','difference_pp','4°区间','8°区间']].round(2))}

低海拔—参考组保留3,253对，差异+3.57个百分点；高海拔—参考组仅保留982对，差异-15.25。连续变量平衡较好，但高海拔覆盖仅8.94%，不宜用此负值代表整个欧洲的海拔效应。

## 4. 低、高海拔内部的机制线索

分别在低海拔Q1、高海拔Q10内，将每个候选指标分为下/上三分位。近岸比较为较近对较远，其他为较高对较低。粗分层匹配控制地区、排放、人口和带内海拔，全部预设机制（海岸、起伏、臭氧空间SD、最近站高差、臭氧时间SD）均报告；以下区间为探索性名义区间，没有进行多重比较校正。

{table(mechan[['comparison','difference_pp','4°区间','8°区间','coverage_a_pct','coverage_b_pct','ess_a','ess_b']].round(2))}

- 低海拔近岸端≤7.36km、较远端≥35.94km，粗匹配差异+11.09个百分点，严格匹配为+16.86。但严格匹配只有120对，覆盖近岸候选网格3.28%，所以结论限于可比子样本，适宜表述为“近海环境线索”。
- 高海拔大起伏端≥219.23m、小起伏端≤125.44m（均为3×3高程SD），粗匹配+7.05个百分点；严格连续匹配381对为+4.32，4°/8°区间均在0之上。这支持在高海拔内部，地形异质性与高频误差相伴，但未识别具体环流过程。
- 高海拔臭氧空间异质性粗匹配+18.99个百分点；严格匹配方向相同，但仅46对，不能将数值作为全域贡献量。低海拔空间异质性在严格匹配下区间跨0，证据较弱。
- 最近模拟站高差在严格匹配后区间跨0，不能据此确认“高差/缺站”为主因。高海拔时间SD的严格匹配仅87对，低海拔仅4对，不宜作全域机制结论。

## 5. 排放与人口两条上升曲线

NOₓ与人口密度Spearmanρ={rho:.3f}。二者各自十分位曲线随环境强度整体上升，并与更大的参考臭氧空间异质性共同变化（见`NOx_population_complexity_profiles.csv`和图05）。这与局地排放背景和臭氧空间结构更难重建的解释相容，不是“人口本身造成误差”。

最高/最低十分位之间进行排放—人口相互控制并限制同地区后，可比样本极少（最高排放组保留0.44%，最低人口组保留0.83%），无法可靠分离独立作用。扩大到上下30%尾部后，排放差约+0.69个百分点、人口差约-0.18，4°区间均跨0。不能据此否认全域观测关联，也不能把人口负差写为保护效应；它们表明独立归因受共线性与共同支持不足限制。

## 6. 站点密度、时间尺度与距离并列值敏感性

低海拔较参考组的正差在四个密度区间均存在；高海拔差异在最密11档减弱至+1.85个百分点（4°区间[-1.77,6.30]），不再稳定。原算法按格点顺序把相同距离分配进20个等数量组；全覆盖时所有距离为0，此时分组具有排序依赖。敏感性算法将零距离点放在同一层，正距离按数值分位处理。

这一更改使132次总体海拔曲线各组均值最大变化仅0.49个百分点，两端偏高的总体图形保留；但全覆盖单档的高海拔—参考组差由-0.28变为+5.68，其8°区间[-1.34,12.50]仍跨0。因此全覆盖情景不能用来声称普遍、稳定的海拔正效应。原图及原频率文件均保持原样，新的敏感性结果单独保存。

## 7. 区域构成的描述性分解

`regional_composition_decomposition.csv`将共同支持地区内的均值差精确分为“地区权重不同”项和“地区内部差异”项，二者相加等于共同样本原始差。最高海拔Q10几乎全部位于有中间海拔样本的4°块，但这些块只覆盖中间参考组的19.4%；原始中间组多数分布在其他地区。这进一步说明全域比较的地理背景不同。此分解不覆盖缺少另一组的地区，也不是因果中介分析，不能直接报告全域“地理因素解释了多少百分比”。

## 文献与物理解释的边界

Fenech等（2018）显示欧洲臭氧模拟对排放分辨率、海陆掩膜、地形和边界层表达均有敏感性，可作为海岸/地形解释的物理背景；本次匹配没有单独识别海陆风、滴定或混合的贡献。[论文原文](https://acp.copernicus.org/articles/18/5765/2018/)

Betancourt等（2022）的臭氧机器学习制图研究讨论了局地地形、输入环境适用性及网格内高程差异的不确定性；其具体模型与本项目不同，不能将其影响数值移植到本研究。[论文原文](https://gmd.copernicus.org/articles/15/4331/2022/)

## 输出与复现

图01：海拔组的环境、参考场和纬度画像；图02：分层与连续匹配的海拔对比；图03：带内机制检查；图04：站网与零距离并列值敏感性；图05：排放、人口与臭氧空间异质性。均为英文PNG/PDF。

程序依次执行`prepare_diagnostics.py`、`analyze_diagnostics.py`、`validate_continuous_matches.py`、`decompose_geography.py`、`plot_and_report.py`。只读原始输入；新的参考场统计、逐情景结果、分组表、匹配对、平衡表、区间及方法记录保存在本目录。未重新训练原臭氧模型。
'''
(OUT/'分析方法与结果.md').write_text(report,encoding='utf-8')
summary=dict(n_cells=len(D),reference='CAMS 0m AGL13UTC ozone',
    low_band='<=42.28m',reference_band='146.08–207.75m',high_band='>728.82m',
    band_statistics=G.reset_index().to_dict('records'),
    core_matched=core.drop(columns=['对比','设计','差值/百分点','4°95%区间','8°95%区间','前组保留%','参考组保留%']).replace({np.nan:None}).to_dict('records'),
    strict_caliper=C.astype(object).where(pd.notna(C),None).to_dict('records'),NOx_population_spearman=float(rho),
    maximum_decile_tie_sensitivity_pp=float((D.groupby('elevation_decile').frequency_pct.mean()-D.groupby('elevation_decile').tie_safe_frequency_pct.mean()).abs().max()),
    interpretation='environmental/geographic composition and terrain/coastal associations; not causal attribution')
(OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
print('FIGURES AND PAPER PARAGRAPH READY',OUT,flush=True)
print('NOx/population spatial-complexity profiles',F.groupby('factor').apply(lambda q:q.iloc[[0,-1]][['decile','o3_spatial_sd_median']].to_dict('records')).to_dict(),flush=True)
