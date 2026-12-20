"""Shared normalized reconstructed-direction maps for mono and stereo plots."""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from matplotlib.colors import LogNorm
from matplotlib.transforms import Bbox

from .plotting import CTAO_CMAP_NO_BW, TEXTWIDTH


DEFAULT_FOV_RANGE = 3.0
DEFAULT_FOV_BINS = 40


def plot_reco_fov_grid(
    panels,
    *,
    true_lon,
    true_lat,
    n_rows,
    n_cols,
    fov_range=DEFAULT_FOV_RANGE,
    n_bins=DEFAULT_FOV_BINS,
    title_fontsize=None,
):
    """Plot row-major panels of FoV coordinates in degrees.

    Each panel supplies finite ``lon``/``lat`` arrays, a ``title`` and an
    ``annotation``. Fractions include all selected events in the denominator,
    including those outside the displayed FoV. All panels share a log scale.
    """
    finite_truth = np.isfinite(true_lon) & np.isfinite(true_lat)
    if not finite_truth.any():
        raise ValueError("No finite true FoV coordinates found.")

    source_lon = np.nanmedian(true_lon[finite_truth])
    source_lat = np.nanmedian(true_lat[finite_truth])
    lon_edges = np.linspace(source_lon - fov_range, source_lon + fov_range, n_bins + 1)
    lat_edges = np.linspace(source_lat - fov_range, source_lat + fov_range, n_bins + 1)

    histograms = []
    positive_values = []
    for panel in panels:
        counts, _, _ = np.histogram2d(
            panel["lon"], panel["lat"], bins=(lon_edges, lat_edges)
        )
        n_total = len(panel["lon"])
        histogram = counts / n_total if n_total else counts
        histogram[histogram == 0] = np.nan
        histograms.append(histogram)
        positive_values.append(histogram[np.isfinite(histogram)])

    positive_values = np.concatenate(positive_values)
    if not positive_values.size:
        raise ValueError("No events found in the configured FoV panels.")
    norm = LogNorm(vmin=positive_values.min(), vmax=positive_values.max())

    # Keep one-column plots at the same height as the LST/MST grid so the
    # thesis height limit does not shrink their text and colorbar further.
    # Compressed layout keeps the panels square when a column is absent.
    height = n_rows * (TEXTWIDTH - 1.3) / max(n_cols, 2) + 0.9
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(TEXTWIDTH, height),
        sharex=True,
        sharey=True,
        squeeze=False,
        layout="compressed",
        gridspec_kw={"hspace": 0.0, "wspace": 0.02},
    )
    fig.get_layout_engine().set(h_pad=0.02, w_pad=0.02)

    for ax, panel, histogram in zip(axes.flat, panels, histograms):
        mesh = ax.pcolormesh(
            lon_edges, lat_edges, histogram.T,
            shading="auto", cmap=CTAO_CMAP_NO_BW, norm=norm, rasterized=False,
        )
        ax.plot(
            source_lon, source_lat, marker="+", markersize=10,
            markeredgewidth=1.5, color="black",
        )
        if panel["title"]:
            ax.set_title(panel["title"], fontsize=title_fontsize)
        # Point offsets keep the rounded box clear of both subplot borders.
        ax.annotate(
            panel["annotation"], xy=(0, 1), xycoords="axes fraction",
            xytext=(6, -6), textcoords="offset points", ha="left", va="top",
            fontsize=mpl.rcParams["legend.fontsize"],
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white",
                  "edgecolor": "none", "alpha": 0.9},
        )
        ax.set_aspect("equal")

    for ax in list(axes.flat)[len(panels):]:
        ax.set_visible(False)

    labelsize = mpl.rcParams["axes.labelsize"]
    fig.supxlabel(r"FoV longitude $/\,\mathrm{deg}$")
    if n_cols == 1:
        # A normal axis label follows the centered, compressed single column.
        axes[n_rows // 2, 0].set_ylabel(
            r"FoV latitude $/\,\mathrm{deg}$", fontsize=labelsize,
        )
    else:
        fig.supylabel(r"FoV latitude $/\,\mathrm{deg}$")
    cbar = fig.colorbar(mesh, ax=axes, pad=0.02, fraction=0.035, aspect=35)
    cbar.set_label(
        "Fraction of events per bin", fontsize=labelsize,
        rotation=270, va="bottom",
    )

    def colorbar_position(cax, renderer):
        # Use actual square-panel bounds after layout, excluding titles/ticks.
        bounds = Bbox.union([ax.get_position() for ax in axes.flat if ax.get_visible()])
        position = cax.get_position(original=True)
        # Keep the physical width of the LST/MST colorbar for single columns.
        width = 0.14 / fig.get_figwidth()
        return Bbox.from_extents(position.x0, bounds.y0, position.x0 + width, bounds.y1)

    # Resolve compressed layout before tying the colorbar to the panel edges.
    # Otherwise the layout engine compresses the colorbar a second time.
    fig.draw_without_rendering()
    fig.draw_without_rendering()
    fig.set_layout_engine("none")
    cbar.ax.set_box_aspect(None)
    cbar.ax.set_aspect("auto")
    cbar.ax.set_axes_locator(colorbar_position)
    cbar.solids.set_rasterized(False)
    cbar.solids.set_edgecolor("face")
    cbar.solids.set_linewidth(0.5)
    return fig, axes
