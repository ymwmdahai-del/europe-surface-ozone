"""Assess hotspot enrichment and regional rank agreement on common coverage."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata


FIELDS = ['lon', 'lat', 'x_km', 'y_km', 'cams_period', 'frequency', 'alps_km', 'balkans_km']
SCORES = ['cams', 'cams_period', 'frequency']
TARGETS = ['random', 'whole', 'spatial']
RNG = np.random.default_rng(20261115)


def block_keys(frame, km, offset=(0, 0)):
    x = np.floor(frame.x_km / km + offset[0]).astype(int)
    y = np.floor(frame.y_km / km + offset[1]).astype(int)
    return x, y


def bootstrap_indices(frame, size):
    groups = list(frame.groupby(list(block_keys(frame, size))).indices.values())
    selections = RNG.integers(len(groups), size=(2000, len(groups)))
    return len(groups), [np.concatenate([groups[i] for i in selection]) for selection in selections]


def correlation(x, y):
    return np.corrcoef(x, y)[0, 1] if np.ptp(x) and np.ptp(y) else np.nan


def spearman(x, y):
    return correlation(rankdata(x), rankdata(y))


def estimates(x, y, hot, observed_hot):
    positive, negative = observed_hot.sum(), (~observed_hot).sum()
    ranks = rankdata(x)
    auc = (ranks[observed_hot].sum() - positive * (positive + 1) / 2) / (positive * negative) if positive and negative else np.nan
    prevalence = observed_hot.mean()
    overlap = (hot & observed_hot).sum()
    precision = overlap / hot.sum() if hot.any() else np.nan
    lift = precision / prevalence if prevalence else np.nan
    mae_diff = y[hot].mean() - y[~hot].mean() if hot.any() and (~hot).any() else np.nan
    return np.array([correlation(x, y), spearman(x, y), auc, lift, mae_diff])


def describe_grid(frame, sample, targets):
    results = []
    blocks, indices = bootstrap_indices(frame, 400)
    for source in SCORES:
        for target in targets:
            x, y = frame[source].to_numpy(), frame[target].to_numpy()
            for q in (.90, .80):
                x_cut, y_cut = np.quantile(x, q), np.quantile(y, q)
                hot, observed_hot = x >= x_cut, y >= y_cut
                values = estimates(x, y, hot, observed_hot)
                draws = np.stack([estimates(x[i], y[i], hot[i], observed_hot[i]) for i in indices])
                low, high = np.nanquantile(draws, [.025, .975], axis=0)
                overlap = (hot & observed_hot).sum()
                row = dict(sample=sample, source=source, target=target, cells=len(frame), blocks=blocks,
                           quantile=q, cams_threshold=x_cut, obs_threshold=y_cut, cams_high=hot.sum(),
                           obs_high=observed_hot.sum(), overlap=overlap, precision=overlap/hot.sum(),
                           recall=overlap/observed_hot.sum(), jaccard=overlap/(hot | observed_hot).sum(),
                           expected_overlap_independent=hot.sum()*observed_hot.mean(),
                           mae_hot=y[hot].mean(), mae_other=y[~hot].mean())
                for name, value, lo, hi in zip(['pearson', 'spearman', 'auc', 'lift', 'mae_diff'], values, low, high):
                    row.update({name: value, name + '_lo': lo, name + '_hi': hi})
                results.append(row)
    return results


def describe_regions(frame, sample, targets):
    results = []
    for km in (100, 200, 400):
        for offset in [(0, 0), (.5, 0), (0, .5), (.5, .5)]:
            groups = frame.groupby(list(block_keys(frame, km, offset)))
            means = groups[SCORES + targets + ['x_km', 'y_km']].mean().loc[groups.size().ge(4)]
            if offset == (0, 0):
                blocks, indices = bootstrap_indices(means, 2 * km if km > 200 else 400)
            for source in SCORES:
                for target in targets:
                    x, y = means[source].to_numpy(), means[target].to_numpy()
                    rho = spearman(x, y)
                    lo, hi = np.nan, np.nan
                    if offset == (0, 0):
                        lo, hi = np.nanquantile([spearman(x[i], y[i]) for i in indices], [.025, .975])
                    results.append(dict(sample=sample, source=source, target=target, km=km, x_offset=offset[0],
                                        y_offset=offset[1], regions=len(means), cells=groups.size()[groups.size().ge(4)].sum(),
                                        spearman=rho, spearman_lo=lo, spearman_hi=hi))
    return results


def describe_hotspots(frame, sample, targets):
    results = []
    for region in ['alps', 'balkans']:
        distance = frame[region + '_km']
        for radius in (0, 50):
            core = frame.loc[distance.le(radius)]
            ring = frame.loc[distance.gt(50) & distance.le(150)]
            for target in targets:
                results.append(dict(sample=sample, target=target, region=region, radius_km=radius,
                                    hotspot_cells=len(core), nearby_cells=len(ring),
                                    hotspot_mae=core[target].mean(), nearby_mae=ring[target].mean(),
                                    mae_diff=core[target].mean()-ring[target].mean()))
    return results


def describe_local_contrasts(frame, sample, targets):
    results = []
    for source in ['cams_period', 'frequency']:
        for q in (.90, .80):
            membership = frame[source] >= frame[source].quantile(q)
            local = frame.assign(hot=membership).groupby(list(block_keys(frame, 200)))
            for target in targets:
                rows = []
                for key, block in local:
                    hot, other = block.loc[block.hot, target], block.loc[~block.hot, target]
                    if min(len(hot), len(other)) >= 2:
                        rows.append(dict(x_km=key[0]*200+100, y_km=key[1]*200+100,
                                         difference=hot.mean()-other.mean(), high=len(hot), other=len(other)))
                contrasts = pd.DataFrame(rows)
                blocks, indices = bootstrap_indices(contrasts, 400)
                diff = contrasts.difference.to_numpy()
                lo, hi = np.quantile([diff[i].mean() for i in indices], [.025, .975])
                results.append(dict(sample=sample, source=source, target=target, quantile=q,
                                    regions=len(diff), blocks=blocks, high_cells=contrasts.high.sum(),
                                    other_cells=contrasts.other.sum(), mae_diff=diff.mean(),
                                    mae_diff_lo=lo, mae_diff_hi=hi, positive_regions=(diff > 0).sum()))
    return results


def describe_heldout_sensitivity(days):
    targets = TARGETS[1:]
    sources = ['frequency', 'cams_period']
    days = days.dropna(subset=targets + sources).copy()
    days['year'] = days.date.str[:4]
    grouped = days.groupby('cell')
    cells = grouped[targets + sources + ['alps_km', 'balkans_km']].mean().loc[grouped.size().ge(10)]
    outside = cells.loc[cells.alps_km.gt(150) & cells.balkans_km.gt(150)]
    yearly_counts = days.groupby(['cell', 'year']).size().unstack(fill_value=0)
    stable_cells = yearly_counts.index[yearly_counts.ge(10).all(axis=1)]
    scopes = [('all_heldout', cells), ('outside_both_150km_buffers', outside)]
    for year, rows in days.loc[days.cell.isin(stable_cells)].groupby('year'):
        scopes.append((year, rows.groupby('cell')[sources + targets].mean()))
    return [dict(sample=scope, source=source, target=target, cells=len(frame),
                 spearman=spearman(frame[source].to_numpy(), frame[target].to_numpy()))
            for scope, frame in scopes for source in sources for target in targets]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='Matched grid-day CSV path')
    parser.add_argument('--output-dir', type=Path, required=True, help='Directory for results tables')
    args = parser.parse_args()

    days = pd.read_csv(args.input, encoding='utf-8-sig')
    assert not days.duplicated(['cell', 'date']).any() and days.cams.notna().all()
    samples = [('random_all', days.dropna(subset=['random']), TARGETS[:1], 1),
               ('common_ge10', days.dropna(subset=TARGETS), TARGETS, 10),
               ('held_out_ge10', days.dropna(subset=['whole', 'spatial']), TARGETS[1:], 10)]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    grid_tables, regional_tables, hotspot_tables, local_tables = [], [], [], []
    for sample, subset, targets, min_days in samples:
        g = subset.groupby('cell')
        cells = g[['cams'] + targets].mean().join(g[FIELDS].first()).assign(days=g.size())
        if sample == 'random_all':
            assert len(cells) == 1758 and len(subset) == 30777
            assert abs(correlation(cells.cams.to_numpy(), cells.random.to_numpy()) + 3.0441071053360328e-5) < 1e-6
        cells = cells.loc[cells.days.ge(min_days)].dropna(subset=['frequency'])
        print(sample, len(cells), cells.days.sum(), flush=True)
        grid_tables.extend(describe_grid(cells, sample, targets))
        regional_tables.extend(describe_regions(cells, sample, targets))
        hotspot_tables.extend(describe_hotspots(cells, sample, targets))
        local_tables.extend(describe_local_contrasts(cells, sample, targets))
        cells.to_csv(args.output_dir / (sample + '_cell_mae.csv'), index_label='cell')
    for name, rows in [('grid_metrics', grid_tables), ('regional_metrics', regional_tables),
                       ('named_hotspots', hotspot_tables), ('local_contrasts', local_tables),
                       ('heldout_sensitivity', describe_heldout_sensitivity(days))]:
        pd.DataFrame(rows).to_csv(args.output_dir / (name + '.csv'), index=False)


if __name__ == '__main__':
    main()
