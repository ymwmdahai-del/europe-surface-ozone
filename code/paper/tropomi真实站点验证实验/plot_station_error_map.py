#!/usr/bin/env python3
"""Redraw the real-station MAE/Bias map with country boundaries."""
from __future__ import annotations

from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TABLE = HERE / "outputs/tables/station_whole_holdout_metrics.csv"
OUT = HERE / "outputs/figures"


def main() -> None:
    station = pd.read_csv(TABLE)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), subplot_kw={"projection": ccrs.PlateCarree()})
    for ax, key, cmap, title in zip(axes, ["MAE", "Bias"], ["magma_r", "coolwarm"], ["Held-station MAE", "Held-station bias (prediction − observation)"]):
        limit = np.nanmax(abs(station.Bias)) if key == "Bias" else None
        ax.add_feature(cfeature.BORDERS.with_scale("50m"), edgecolor="#4a4a4a", linewidth=.55, zorder=2)
        ax.coastlines(resolution="50m", color="#4a4a4a", linewidth=.5, zorder=2)
        points = ax.scatter(station.longitude, station.latitude, c=station[key], s=18 + 1.5 * np.sqrt(station.valid_test_days), cmap=cmap, vmin=-limit if key == "Bias" else None, vmax=limit, edgecolor="k", linewidth=.15, transform=ccrs.PlateCarree(), zorder=3)
        ax.set_extent([-24, 34, 31, 71.2], crs=ccrs.PlateCarree())
        ax.set(title=title, xlabel="Longitude (°)", ylabel="Latitude (°)")
        ax.gridlines(draw_labels=True, x_inline=False, y_inline=False, linewidth=.45, color="#b0b0b0", alpha=.45)
        fig.colorbar(points, ax=ax, label=f"{key} (µg m⁻³)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"02_real_station_mae_bias_map.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()