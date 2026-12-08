#!/usr/bin/env python3
"""Find the accuracy breakpoint with continuous segmented regression."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_INPUT = HERE.parents[1] / "siteDensitySimulation/outputs/metrics/density_mae_summary_full.csv"
DEFAULT_SEED = 20260719
DEFAULT_BOOTSTRAP = 1000
CANDIDATE_FIRST = 5
CANDIDATE_LAST = 35


@dataclass(frozen=True)
class FitResult:
    density_index: int
    site_count: int
    sites_per_10000_km2: float
    log10_density: float
    intercept: float
    slope_before: float
    slope_after: float
    slope_change: float
    slope_growth_factor: float
    breakpoint_fitted_mae: float
    sse: float
    rmse: float
    r2: float


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def read_input(path: Path) -> dict[str, np.ndarray]:
    required = {
        "density_index", "site_count", "sites_per_10000_km2", "nn_mean_km", "n_repeats",
        "MAE_mean", "MAE_sd", "MAE_repeat_1", "MAE_repeat_2", "MAE_repeat_3",
    }
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Input is missing columns: {sorted(missing)}")
        rows = list(reader)
    if len(rows) < CANDIDATE_LAST:
        raise ValueError(
            f"Full analysis requires at least {CANDIDATE_LAST} density rows, got {len(rows)}"
        )

    density_index = np.array([int(r["density_index"]) for r in rows])
    site_count = np.array([int(r["site_count"]) for r in rows])
    density = np.array([float(r["sites_per_10000_km2"]) for r in rows])
    spacing = np.array([float(r["nn_mean_km"]) for r in rows])
    repeats = np.array([int(r["n_repeats"]) for r in rows])
    reported_mean = np.array([float(r["MAE_mean"]) for r in rows])
    reported_sd = np.array([float(r["MAE_sd"]) for r in rows])
    mae = np.array([[float(r[f"MAE_repeat_{i}"]) for i in range(1, 4)] for r in rows])

    numeric = np.column_stack((density_index, site_count, density, spacing, repeats, reported_mean, reported_sd, mae))
    if not np.isfinite(numeric).all():
        raise ValueError("Input contains non-finite numeric values")
    if not np.array_equal(density_index, np.arange(1, len(rows) + 1)):
        raise ValueError(f"density_index must be exactly 1..{len(rows)}")
    if np.any(repeats != 3):
        raise ValueError("Every density must contain exactly three repeats")
    if np.any(site_count <= 0) or np.any(density <= 0) or np.any(spacing <= 0):
        raise ValueError("Site counts, densities, and spacings must be positive")
    if np.any(np.diff(site_count) <= 0) or np.any(np.diff(density) <= 0):
        raise ValueError("Site counts and densities must be strictly increasing")
    if np.any(np.diff(spacing) >= 0):
        raise ValueError("Average nearest-neighbor spacings must be strictly decreasing")
    if not np.allclose(mae.mean(axis=1), reported_mean, rtol=0, atol=1e-10):
        raise ValueError("Reported MAE means do not match the three repeats")
    if not np.allclose(mae.std(axis=1, ddof=1), reported_sd, rtol=0, atol=1e-10):
        raise ValueError("Reported MAE SD values do not match the three repeats")
    return {
        "density_index": density_index, "site_count": site_count, "density": density, "spacing": spacing,
        "log_density": np.log10(density), "mae": mae, "mean": reported_mean, "sd": reported_sd,
    }


def segmented_design(x: np.ndarray, breakpoint: float) -> np.ndarray:
    """Design for y=a+b1*min(x,c)+b2*max(x-c,0), continuous at c."""
    return np.column_stack((np.ones_like(x), np.minimum(x, breakpoint), np.maximum(x - breakpoint, 0.0)))


def fit_at_candidate(x: np.ndarray, y: np.ndarray, candidate_position: int,
                     density_index: np.ndarray, site_count: np.ndarray,
                     density: np.ndarray) -> FitResult:
    c = float(x[candidate_position])
    design = segmented_design(x, c)
    beta, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    if rank != 3:
        raise ValueError(f"Rank-deficient fit at density index {density_index[candidate_position]}")
    fitted = design @ beta
    residual = y - fitted
    sse = float(residual @ residual)
    centered = y - y.mean()
    sst = float(centered @ centered)
    b1, b2 = float(beta[1]), float(beta[2])
    factor = math.inf if abs(b2) <= np.finfo(float).eps else abs(b1) / abs(b2)
    return FitResult(
        density_index=int(density_index[candidate_position]),
        site_count=int(site_count[candidate_position]),
        sites_per_10000_km2=float(density[candidate_position]),
        log10_density=c,
        intercept=float(beta[0]),
        slope_before=b1,
        slope_after=b2,
        slope_change=b2 - b1,
        slope_growth_factor=factor,
        breakpoint_fitted_mae=float(beta[0] + b1 * c),
        sse=sse,
        rmse=float(np.sqrt(sse / len(y))),
        r2=float(1.0 - sse / sst) if sst > 0 else math.nan,
    )


def search_breakpoint(x: np.ndarray, y: np.ndarray, density_index: np.ndarray,
                      site_count: np.ndarray, density: np.ndarray,
                      first: int = CANDIDATE_FIRST, last: int = CANDIDATE_LAST) -> tuple[FitResult, list[FitResult]]:
    if not (1 <= first <= last <= len(x)):
        raise ValueError("Invalid candidate range")
    candidates = [fit_at_candidate(x, y, i - 1, density_index, site_count, density)
                  for i in range(first, last + 1)]
    # min is stable, so an exact tie deterministically selects the lower density index.
    return min(candidates, key=lambda fit: fit.sse), candidates


def predict_segmented(x: np.ndarray, fit: FitResult) -> np.ndarray:
    return segmented_design(np.asarray(x), fit.log10_density) @ np.array(
        [fit.intercept, fit.slope_before, fit.slope_after]
    )


def run_bootstrap(data: dict[str, np.ndarray], iterations: int, seed: int) -> list[dict]:
    if iterations < 1:
        raise ValueError("Bootstrap iterations must be positive")
    rng = np.random.default_rng(seed)
    n_densities = len(data["density_index"])
    rows = []
    for iteration in range(1, iterations + 1):
        chosen = rng.integers(0, 3, size=n_densities)
        y = data["mae"][np.arange(n_densities), chosen]
        best, _ = search_breakpoint(data["log_density"], y, data["density_index"],
                                    data["site_count"], data["density"])
        row = asdict(best)
        row.update({"bootstrap_iteration": iteration,
                    "sampled_repeat_indices": " ".join(str(i + 1) for i in chosen)})
        rows.append(row)
    return rows


def write_csv(path: Path, rows: Iterable[dict]) -> None:
    rows = list(rows)
    if not rows:
        raise ValueError(f"Cannot write empty table: {path}")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def percentile_summary(values: np.ndarray) -> dict[str, float]:
    low, median, high = np.percentile(values, [2.5, 50, 97.5])
    return {"median": float(median), "ci95_low": float(low), "ci95_high": float(high)}


def bootstrap_summary(rows: list[dict]) -> dict:
    indices = np.array([r["density_index"] for r in rows], dtype=float)
    counts = Counter(int(v) for v in indices)
    mode_index, mode_count = min(counts.items(), key=lambda item: (-item[1], item[0]))
    return {
        "iterations": len(rows),
        "density_index": percentile_summary(indices),
        "site_count": percentile_summary(np.array([r["site_count"] for r in rows], dtype=float)),
        "sites_per_10000_km2": percentile_summary(np.array([r["sites_per_10000_km2"] for r in rows])),
        "breakpoint_fitted_mae": percentile_summary(np.array([r["breakpoint_fitted_mae"] for r in rows])),
        "slope_growth_factor": percentile_summary(np.array([r["slope_growth_factor"] for r in rows])),
        "modal_density_index": mode_index,
        "modal_count": mode_count,
        "modal_fraction": mode_count / len(rows),
        "frequency_by_density_index": {str(k): v for k, v in sorted(counts.items())},
    }


def configure_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 120, "savefig.bbox": "tight", "axes.grid": True,
                         "grid.alpha": 0.22, "font.size": 10})
    return plt


def save_figure(fig, output: Path, stem: str) -> None:
    fig.savefig(output / f"{stem}.png", dpi=300)
    fig.savefig(output / f"{stem}.pdf")


def plot_accuracy_curve(data: dict[str, np.ndarray], best: FitResult, output: Path) -> None:
    plt = configure_matplotlib()
    fig, ax = plt.subplots(figsize=(10, 6.5))
    x, mean, sd = data["spacing"], data["mean"], data["sd"]
    # Multiplicative offsets are symmetric in log10 space and are only visual jitter.
    offsets = 10 ** np.array([-0.012, 0.0, 0.012])
    colors = ("#9ecae1", "#a1d99b", "#fdae6b")
    for repeat in range(3):
        ax.scatter(x * offsets[repeat], data["mae"][:, repeat], s=21, alpha=0.62,
                   color=colors[repeat], edgecolors="none", label=f"Repeat {repeat + 1}", zorder=3)
    ax.fill_between(x, mean - sd, mean + sd, color="#4c78a8", alpha=0.18,
                    label="Mean ± 1 SD", zorder=1)
    ax.plot(x, mean, color="#1f4e79", lw=1.8, marker="o", ms=3.2, label="Mean MAE", zorder=4)

    left_log_density = np.linspace(data["log_density"].min(), best.log10_density, 250)
    right_log_density = np.linspace(best.log10_density, data["log_density"].max(), 250)
    spacing_at_fit = lambda log_density: np.interp(log_density, data["log_density"], data["spacing"])
    ax.plot(spacing_at_fit(left_log_density), predict_segmented(left_log_density, best), color="#d62728", lw=2.4,
            label="Segmented fit (before)", zorder=5)
    ax.plot(spacing_at_fit(right_log_density), predict_segmented(right_log_density, best), color="#ff7f0e", lw=2.4,
            label="Segmented fit (after)", zorder=5)
    breakpoint_spacing = data["spacing"][best.density_index - 1]
    ax.axvline(breakpoint_spacing, color="black", ls="--", lw=1.5, label="Breakpoint")
    ax.annotate(
        f"Density {best.density_index}\n{best.site_count:,} sites\n"
        f"mean spacing {breakpoint_spacing:.3g} km\nfit MAE={best.breakpoint_fitted_mae:.3f}",
        xy=(breakpoint_spacing, best.breakpoint_fitted_mae), xytext=(14, 28),
        textcoords="offset points", arrowprops={"arrowstyle": "->", "color": "black"},
        bbox={"boxstyle": "round,pad=0.35", "fc": "white", "alpha": 0.9}, fontsize=9,
    )
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("Average nearest-neighbor station spacing (km; log scale, reversed)")
    ax.set_ylabel("All-European-land MAE (µg m⁻³)")
    ax.set_title("Accuracy breakpoint: continuous segmented regression")
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    save_figure(fig, output, "accuracy_inflection_curve")
    plt.close(fig)


def plot_accuracy_vs_spacing(data: dict[str, np.ndarray], output: Path) -> None:
    """Plot observed MAE against station spacing without breakpoint analysis."""
    plt = configure_matplotlib()
    fig, ax = plt.subplots(figsize=(10, 6.5))
    spacing, mean, sd = data["spacing"], data["mean"], data["sd"]
    offsets = 10 ** np.array([-0.012, 0.0, 0.012])
    colors = ("#9ecae1", "#a1d99b", "#fdae6b")
    for repeat in range(3):
        ax.scatter(spacing * offsets[repeat], data["mae"][:, repeat], s=21, alpha=0.62,
                   color=colors[repeat], edgecolors="none", label=f"Repeat {repeat + 1}", zorder=3)
    ax.fill_between(spacing, mean - sd, mean + sd, color="#4c78a8", alpha=0.18,
                    label="Mean ± 1 SD", zorder=1)
    ax.plot(spacing, mean, color="#1f4e79", lw=1.8, marker="o", ms=3.2,
            label="Mean MAE", zorder=4)
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("Average nearest-neighbor station spacing (km; log scale, reversed)")
    ax.set_ylabel("All-European-land MAE (µg m⁻³)")
    ax.set_title("Prediction accuracy versus station spacing")
    ax.legend(ncol=2, fontsize=9)
    fig.tight_layout()
    save_figure(fig, output, "accuracy_vs_station_spacing")
    plt.close(fig)


def plot_slope_growth(candidates: list[FitResult], best: FitResult, output: Path) -> None:
    plt = configure_matplotlib()
    fig, ax = plt.subplots(figsize=(10, 5.8))
    x = np.array([r.density_index for r in candidates])
    y = np.array([r.slope_growth_factor for r in candidates])
    finite = np.isfinite(y)
    ax.plot(x[finite], y[finite], "o-", color="#4c78a8", ms=4, lw=1.5,
            label=r"$|b_1|/|b_2|$")
    ax.scatter([best.density_index], [best.slope_growth_factor], s=90, color="#d62728",
               edgecolor="black", zorder=5, label="Minimum-SSE breakpoint")
    if (~finite).any():
        top = float(y[finite].max()) if finite.any() else 1.0
        ax.scatter(x[~finite], np.full((~finite).sum(), top * 1.05), marker="^", color="black",
                   label="Infinite (post-slope ≈ 0)")
    ax.axvline(best.density_index, color="black", ls="--", lw=1)
    ax.annotate(f"Density {best.density_index}: {best.slope_growth_factor:.2f}×",
                (best.density_index, best.slope_growth_factor), xytext=(8, 10),
                textcoords="offset points", fontsize=9)
    ax.set_xlabel("Candidate breakpoint density index (5–35)")
    ax.set_ylabel(r"Slope growth factor $|b_1|/|b_2|$")
    ax.set_title("Slope growth factor for every candidate breakpoint")
    ax.set_xticks(np.arange(CANDIDATE_FIRST, CANDIDATE_LAST + 1, 2))
    ax.legend(fontsize=9)
    fig.tight_layout()
    save_figure(fig, output, "slope_growth_by_candidate")
    plt.close(fig)


def plot_bootstrap(rows: list[dict], best: FitResult, summary: dict, output: Path) -> None:
    plt = configure_matplotlib()
    fig, ax = plt.subplots(figsize=(10, 5.8))
    frequencies = Counter(int(r["density_index"]) for r in rows)
    x = np.arange(CANDIDATE_FIRST, CANDIDATE_LAST + 1)
    y = np.array([frequencies.get(int(i), 0) for i in x])
    ax.bar(x, y, color="#72b7b2", edgecolor="white", width=0.9)
    low = summary["density_index"]["ci95_low"]
    high = summary["density_index"]["ci95_high"]
    ax.axvspan(low, high, color="#f2cf5b", alpha=0.25, label="Bootstrap percentile 95% interval")
    ax.axvline(best.density_index, color="#d62728", ls="--", lw=2,
               label=f"Original-data breakpoint: {best.density_index}")
    ax.set_xlabel("Selected breakpoint density index")
    ax.set_ylabel("Bootstrap frequency")
    ax.set_title(f"Breakpoint stability ({len(rows):,} stratified bootstrap resamples)")
    ax.set_xticks(np.arange(CANDIDATE_FIRST, CANDIDATE_LAST + 1, 2))
    ax.legend(fontsize=9)
    fig.tight_layout()
    save_figure(fig, output, "bootstrap_breakpoint_distribution")
    plt.close(fig)


def fmt_interval(item: dict, digits: int = 3) -> str:
    return f"{item['median']:.{digits}f} ({item['ci95_low']:.{digits}f}–{item['ci95_high']:.{digits}f})"


def write_report(output: Path, input_path: Path, best: FitResult, data: dict[str, np.ndarray],
                 summary: dict, iterations: int, seed: int) -> None:
    i = best.density_index - 1
    report = rf"""# 精度拐点：连续分段回归结果

## 核心结果

- **最佳拐点：第 {best.density_index} 档**
- **站点数：{best.site_count:,}**
- **站点密度：{best.sites_per_10000_km2:.6f} 站 / 10,000 km²**
- **平均最近邻站点间距：{data['spacing'][i]:.6f} km**
- **拐点处拟合 MAE：{best.breakpoint_fitted_mae:.6f} µg m⁻³**
- **该档观测平均 MAE ± SD：{data['mean'][i]:.6f} ± {data['sd'][i]:.6f} µg m⁻³**
- **拐点前斜率：{best.slope_before:.6f} µg m⁻³ / log10(站点密度)**
- **拐点后斜率：{best.slope_after:.6f} µg m⁻³ / log10(站点密度)**
- **斜率增长倍数：{best.slope_growth_factor:.3f} 倍**，定义为 $|b_1|/|b_2|$，表示拐点后边际精度改善速度比拐点前减弱的倍数。
- 拟合诊断：SSE={best.sse:.6f}，RMSE={best.rmse:.6f}，$R^2$={best.r2:.6f}。

## 方法

正式输入来自 `{input_path.resolve()}`，包含 {len(data['density_index'])} 个密度、每个密度 3 次独立站网重复。回归横轴为
$x=\log_{{10}}(\mathrm{{sites}}/10,000\,\mathrm{{km}}^2)$。对第 5–35 档逐一作为候选断点 $c$，拟合严格连续模型：

$$
\widehat{{MAE}} = a + b_1\min(x,c) + b_2\max(x-c,0).
$$

{len(data['density_index'])} 个平均 MAE 等权参与普通最小二乘拟合，以残差平方和 SSE 最小的候选作为拐点。候选范围外的数据仍参与拟合。

## Bootstrap 稳定性

使用固定随机种子 `{seed}` 进行 {iterations:,} 次分层 Bootstrap。每次在每个密度的 3 个原始 MAE 中独立等概率抽取一个值，组成一条 {len(data['density_index'])} 点曲线，再完整搜索第 5–35 档。

- 拐点档位中位数（95% 百分位区间）：**{fmt_interval(summary['density_index'], 1)}**
- 站点数中位数（95% 百分位区间）：**{fmt_interval(summary['site_count'], 0)}**
- 站点密度中位数（95% 百分位区间）：**{fmt_interval(summary['sites_per_10000_km2'], 4)} 站 / 10,000 km²**
- 拐点拟合 MAE 中位数（95% 百分位区间）：**{fmt_interval(summary['breakpoint_fitted_mae'], 4)} µg m⁻³**
- 斜率增长倍数中位数（95% 百分位区间）：**{fmt_interval(summary['slope_growth_factor'], 2)}**
- 最常出现断点：**第 {summary['modal_density_index']} 档**，出现 {summary['modal_count']}/{iterations} 次（{summary['modal_fraction']:.1%}）。

## 输出文件

- [accuracy_inflection_curve.png](accuracy_inflection_curve.png) / [PDF](accuracy_inflection_curve.pdf)：原始 MAE、平均值、SD、分段拟合线与拐点。
- [slope_growth_by_candidate.png](slope_growth_by_candidate.png) / [PDF](slope_growth_by_candidate.pdf)：所有候选断点的斜率增长倍数。
- [bootstrap_breakpoint_distribution.png](bootstrap_breakpoint_distribution.png) / [PDF](bootstrap_breakpoint_distribution.pdf)：Bootstrap 断点频数。
- [candidate_breakpoints.csv](candidate_breakpoints.csv)：第 5–35 档全部候选拟合结果。
- [bootstrap_breakpoints.csv](bootstrap_breakpoints.csv)：{iterations:,} 次 Bootstrap 明细。
- [accuracy_inflection_result.json](accuracy_inflection_result.json)：结构化最佳结果、方法参数和稳定性摘要。

## 复现

使用相邻 XGBoost 工程的 Python 环境执行 `analyze_accuracy_inflection.py --bootstrap {iterations} --seed {seed}`。

## 限制

每个密度仅有 3 次站网重复，Bootstrap 是有限经验分布上的离散重采样；95% 区间反映站网重复带来的不确定性，不包含模型设定、日期划分或空间自相关等其他不确定性。候选断点被限制在已有离散密度档位，不能解释为连续密度上的无限精度估计。
"""
    (output / "RESULTS.md").write_text(report, encoding="utf-8")


def analyze(input_path: Path, output: Path, iterations: int, seed: int) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    data = read_input(input_path)
    best, candidates = search_breakpoint(data["log_density"], data["mean"],
                                         data["density_index"], data["site_count"], data["density"])
    candidate_rows = [asdict(fit) for fit in candidates]
    write_csv(output / "candidate_breakpoints.csv", candidate_rows)

    bootstrap_rows = run_bootstrap(data, iterations, seed)
    # Put iteration first for readability without altering the statistical fields.
    bootstrap_rows = [{"bootstrap_iteration": row.pop("bootstrap_iteration"), **row} for row in bootstrap_rows]
    write_csv(output / "bootstrap_breakpoints.csv", bootstrap_rows)
    stability = bootstrap_summary(bootstrap_rows)
    result = {
        "method": {
            "model": "continuous two-segment ordinary least squares",
            "x_transform": "log10(sites_per_10000_km2)",
            "candidate_density_indices": [CANDIDATE_FIRST, CANDIDATE_LAST],
            "selection": "minimum SSE; lower density index breaks exact ties",
            "slope_growth_factor": "abs(slope_before) / abs(slope_after)",
            "bootstrap_scheme": "independently select one of three repeat MAEs at each density",
            "bootstrap_iterations": iterations,
            "random_seed": seed,
        },
        "input": {"path": str(input_path.resolve()), "sha256": sha256_file(input_path),
              "density_rows": len(data["density_index"]), "repeats_per_density": 3},
        "best_breakpoint": asdict(best),
        "observed_at_breakpoint": {"MAE_mean": float(data["mean"][best.density_index - 1]),
                                   "MAE_sd": float(data["sd"][best.density_index - 1]),
                                   "MAE_repeats": data["mae"][best.density_index - 1].tolist()},
        "bootstrap": stability,
    }
    (output / "accuracy_inflection_result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    plot_accuracy_curve(data, best, output)
    plot_slope_growth(candidates, best, output)
    plot_bootstrap(bootstrap_rows, best, stability, output)
    write_report(output, input_path, best, data, stability, iterations, seed)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="full density MAE summary CSV")
    parser.add_argument("--output", type=Path, default=HERE, help="output directory")
    parser.add_argument("--bootstrap", type=int, default=DEFAULT_BOOTSTRAP)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--accuracy-only", action="store_true",
                        help="write only the observed MAE-versus-station-spacing PNG and PDF")
    args = parser.parse_args()
    if args.accuracy_only:
        args.output.mkdir(parents=True, exist_ok=True)
        plot_accuracy_vs_spacing(read_input(args.input), args.output)
        print(f"Outputs: {args.output.resolve()}")
        return 0
    result = analyze(args.input, args.output, args.bootstrap, args.seed)
    best = result["best_breakpoint"]
    print(f"Breakpoint: density {best['density_index']}, {best['site_count']} sites, "
          f"{best['sites_per_10000_km2']:.6f} sites/10,000 km², "
          f"fitted MAE={best['breakpoint_fitted_mae']:.6f}, "
          f"slope factor={best['slope_growth_factor']:.3f}")
    print(f"Outputs: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
