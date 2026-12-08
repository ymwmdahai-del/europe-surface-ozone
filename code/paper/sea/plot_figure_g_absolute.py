#!/usr/bin/env python3
"""Plot Figure G with absolute grid-cell domain-transfer residuals."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
import cartopy.crs as ccrs
from matplotlib.colors import Normalize
from cmocean import cm
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter


SEA_DIR = Path(__file__).resolve().parent
INPUT = SEA_DIR.parent.parent / "sea" / "trueStation" / "outputs" / "metrics" / "module2_spatial_fields_full.nc"


def main() -> None:
    if not INPUT.is_file():
        raise FileNotFoundError(f"Required full spatial fields not found: {INPUT}")

    with xr.open_dataset(INPUT) as dataset:
        lat = np.asarray(dataset.lat)
        lon = np.asarray(dataset.lon)
        residual = np.asarray(dataset.domain_transfer_residual)

    absolute_residual = np.abs(residual)
    limit = max(float(np.nanmax(absolute_residual)), 1e-6)
    projection = ccrs.PlateCarree()
    fig, ax = plt.subplots(figsize=(12, 7), subplot_kw={"projection": projection})
    ax.set_extent(
        [float(lon.min()), float(lon.max()), float(lat.min()), float(lat.max())],
        crs=projection,
    )
    ax.set_xticks(np.arange(-20, 41, 10), crs=projection)
    ax.set_yticks(np.arange(35, 71, 5), crs=projection)
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(axis="both", labelsize=10, top=True, right=True)
    ax.coastlines("110m", linewidth=.55, color="0.2", zorder=3)
    image = ax.pcolormesh(
        lon,
        lat,
        absolute_residual,
        cmap=cm.tempo,
        norm=Normalize(vmin=0, vmax=limit),
        shading="auto",
        transform=projection,
        rasterized=True,
    )
    ax.set(
        xlabel="Longitude",
        ylabel="Latitude",
        title=r"Figure G — Absolute grid domain-transfer residual: $|e_{ocean}-B_L(d,X)|$",
    )
    fig.colorbar(image, ax=ax, label="Absolute domain-transfer residual (µg m⁻³)")
    fig.tight_layout()
    for extension in ("png", "pdf"):
        fig.savefig(
            SEA_DIR / f"figure_G_grid_domain_transfer_absolute_residual.{extension}",
            dpi=300,
            bbox_inches="tight",
        )
    plt.close(fig)


if __name__ == "__main__":
    main()
