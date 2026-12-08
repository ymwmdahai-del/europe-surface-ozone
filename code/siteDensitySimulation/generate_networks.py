#!/usr/bin/env python3
"""Generate nested, spatially balanced European-land station networks."""
from __future__ import annotations

import argparse
import csv
import json

import numpy as np
from scipy.spatial import cKDTree

from common import setup_logging, write_csv, write_json
from config import (ADDITIONAL_LAND_FRACTIONS, EARTH_RADIUS_KM, FIGURE_DIR,
                    LEGACY_MAX_SITE_FRACTION, LEGACY_N_DENSITIES, MAX_SITE_FRACTION,
                    MIN_SITES, N_DENSITIES, NETWORK_DIR, N_REPEATS, RANDOM_SEED,
                    REPRESENTATIVE_INDICES)
from land_mask import build_mask


def unique_log_counts(minimum: int, maximum: int, count: int = N_DENSITIES) -> np.ndarray:
    if minimum < 1 or maximum < minimum or maximum - minimum + 1 < count: raise ValueError("Range cannot contain requested unique integer densities")
    raw = np.geomspace(minimum, maximum, count)
    values = np.rint(raw).astype(int); values[0], values[-1] = minimum, maximum
    for i in range(1, count): values[i] = max(values[i], values[i - 1] + 1)
    for i in range(count - 2, -1, -1): values[i] = min(values[i], values[i + 1] - 1)
    if values[0] < minimum or values[-1] > maximum or np.any(np.diff(values) <= 0): raise AssertionError("Could not create strictly increasing density axis")
    return values


def station_counts(land_cells: int) -> np.ndarray:
    """Return the legacy 40 levels plus four full-land coverage extensions.

    Keeping the legacy prefix byte-for-byte equivalent in count guarantees that
    existing completed scenario IDs still refer to the same nested prefixes.
    """
    legacy_maximum = int(np.floor(land_cells * LEGACY_MAX_SITE_FRACTION))
    legacy = unique_log_counts(MIN_SITES, legacy_maximum, LEGACY_N_DENSITIES)
    added = np.asarray([int(round(land_cells * fraction)) for fraction in ADDITIONAL_LAND_FRACTIONS], dtype=int)
    counts = np.r_[legacy, added]
    if len(counts) != N_DENSITIES or counts[-1] != land_cells or np.any(np.diff(counts) <= 0):
        raise AssertionError("Station-spacing levels must be strictly increasing and end at full land coverage")
    return counts


def unit_sphere(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    phi, lam = np.deg2rad(lat), np.deg2rad(lon)
    return np.column_stack((np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi)))


def balanced_nested_sequence(lat: np.ndarray, lon: np.ndarray, maximum: int, seed: int,
                             prefix: np.ndarray | None = None) -> np.ndarray:
    """Approximate farthest-point sequence using rotating pools and a KD-tree.

    A batch queries its candidate pool against all previously selected sites,
    then updates exact within-pool distances as sites are added. Rebuilding the
    tree once per batch avoids the quadratic all-cell scan of exact FPS while
    retaining nested, reproducible and spatially balanced prefixes.
    """
    xyz = unit_sphere(lat, lon); n = len(lat)
    if maximum > n: raise ValueError("More sites requested than land cells")
    rng = np.random.default_rng(seed); selected = np.empty(maximum, dtype=np.int64); used = np.zeros(n, bool)
    if prefix is not None:
        prefix = np.asarray(prefix, dtype=np.int64)
        if prefix.ndim != 1 or not len(prefix) or len(prefix) > maximum or prefix.min() < 0 or prefix.max() >= n or len(np.unique(prefix)) != len(prefix):
            raise ValueError("Existing station prefix is not a valid unique sequence")
        selected[:len(prefix)] = prefix; used[prefix] = True; size = len(prefix)
    else:
        selected[0] = int(rng.integers(n)); used[selected[0]] = True; size = 1
    pool_target = min(n, max(4096, int(np.sqrt(n) * 16))); batch_size = 64
    while size < maximum:
        available = np.flatnonzero(~used); pool_size = min(pool_target, available.size)
        pool = available if pool_size == available.size else rng.choice(available, pool_size, replace=False)
        nearest = cKDTree(xyz[selected[:size]]).query(xyz[pool], k=1, workers=-1)[0] ** 2
        take = min(batch_size, maximum - size, pool.size)
        for _ in range(take):
            position = int(np.argmax(nearest)); candidate = int(pool[position])
            selected[size] = candidate; used[candidate] = True; size += 1
            distance = np.sum((xyz[pool] - xyz[candidate]) ** 2, axis=1)
            np.minimum(nearest, distance, out=nearest); nearest[used[pool]] = -1
    return selected


def nearest_neighbor_stats(lat: np.ndarray, lon: np.ndarray) -> dict[str, float]:
    if len(lat) < 2: return {k: float("nan") for k in ("nn_mean_km", "nn_median_km", "nn_min_km", "nn_q05_km", "nn_q95_km")}
    xyz = unit_sphere(lat, lon); chord = cKDTree(xyz).query(xyz, k=2)[0][:, 1]
    distance = 2 * EARTH_RADIUS_KM * np.arcsin(np.clip(chord / 2, 0, 1))
    return {"nn_mean_km": float(distance.mean()), "nn_median_km": float(np.median(distance)), "nn_min_km": float(distance.min()),
            "nn_q05_km": float(np.quantile(distance, .05)), "nn_q95_km": float(np.quantile(distance, .95))}


def generate(force: bool = False) -> list[dict]:
    manifest_path = NETWORK_DIR / "density_manifest.csv"
    land = build_mask(); flat = np.flatnonzero(land["mask"].ravel()); max_sites = int(np.floor(flat.size * MAX_SITE_FRACTION))
    counts = station_counts(flat.size); total_area = float(land["area_km2"][land["mask"]].sum())
    design_path = NETWORK_DIR / "design.json"
    if manifest_path.exists() and design_path.exists() and not force:
        existing = json.loads(design_path.read_text(encoding="utf-8"))
        if existing.get("site_counts") == counts.tolist() and existing.get("maximum_sites") == max_sites:
            with manifest_path.open(encoding="utf-8") as f: return list(csv.DictReader(f))
    legacy_prefixes = {}
    if manifest_path.exists() and not force:
        # A pre-extension cache has 40 levels and 20% maximum coverage.  Its
        # sequences define the completed model prefixes and must be retained.
        with manifest_path.open(encoding="utf-8") as f:
            old_rows = list(csv.DictReader(f))
        old_counts = sorted({int(row["site_count"]) for row in old_rows})
        if old_counts == counts[:LEGACY_N_DENSITIES].tolist():
            legacy_size = int(counts[LEGACY_N_DENSITIES - 1])
            for repeat in range(N_REPEATS):
                path = NETWORK_DIR / f"repeat_{repeat + 1:02d}_sequence.npy"
                if path.exists():
                    cells = np.load(path)[:legacy_size]
                    local = np.searchsorted(flat, cells)
                    if np.any(local >= flat.size) or not np.array_equal(flat[local], cells):
                        raise ValueError(f"Cached repeat {repeat + 1} sequence contains non-land cells")
                    legacy_prefixes[repeat] = local
    rows = []
    for repeat in range(N_REPEATS):
        sequence_local = balanced_nested_sequence(land["lat"][flat // land["lon"].size], land["lon"][flat % land["lon"].size], max_sites, RANDOM_SEED + 1009 * repeat, legacy_prefixes.get(repeat))
        cells = flat[sequence_local]; np.save(NETWORK_DIR / f"repeat_{repeat + 1:02d}_sequence.npy", cells, allow_pickle=False)
        site_rows = []
        ranks = np.arange(1, max_sites + 1)
        for rank, cell in zip(ranks, cells):
            r, c = divmod(int(cell), land["lon"].size)
            site_rows.append({"repeat": repeat + 1, "rank": int(rank), "cell_index": int(cell), "lat": float(land["lat"][r]), "lon": float(land["lon"][c]), "cell_area_km2": float(land["area_km2"][r, c])})
        write_csv(NETWORK_DIR / f"repeat_{repeat + 1:02d}_sites.csv", site_rows)
        for d, number in enumerate(counts):
            chosen = cells[:number]; rr, cc = chosen // land["lon"].size, chosen % land["lon"].size
            rows.append({"density_index": d + 1, "repeat": repeat + 1, "site_count": int(number), "land_fraction": number / flat.size,
                         "sites_per_10000_km2": number * 10000 / total_area, **nearest_neighbor_stats(land["lat"][rr], land["lon"][cc])})
        _plot_representatives(repeat, cells, counts, land)
    write_csv(manifest_path, rows)
    write_json(design_path, {"version": 2, "site_counts": counts.tolist(), "maximum_sites": max_sites,
                             "repeats": N_REPEATS, "nested": True,
                             "method": "batched approximate farthest point", "seed": RANDOM_SEED,
                             "station_domain": "Natural Earth geographic-Europe land only",
                             "legacy_prefixes_preserved": len(legacy_prefixes) == N_REPEATS})
    return rows


def _plot_representatives(repeat, cells, counts, land):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
    for ax, idx in zip(axes.ravel(), REPRESENTATIVE_INDICES):
        selected = cells[:counts[idx]]; r, c = selected // land["lon"].size, selected % land["lon"].size
        ax.scatter(land["lon"][c], land["lat"][r], s=max(.1, 12 / np.sqrt(counts[idx])), alpha=.65); ax.set_title(f"Spacing level {idx + 1}: {counts[idx]:,} sites")
    fig.suptitle(f"Nested spatially balanced station networks, repeat {repeat + 1}"); fig.tight_layout(); fig.savefig(FIGURE_DIR / f"network_representatives_r{repeat + 1:02d}.png", dpi=180); plt.close(fig)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--force", action="store_true"); a = p.parse_args(); logger = setup_logging("generate_networks"); rows = generate(a.force); logger.info("Generated %d scenario network records", len(rows)); return 0
if __name__ == "__main__": raise SystemExit(main())
