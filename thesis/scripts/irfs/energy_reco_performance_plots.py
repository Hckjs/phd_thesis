import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np

from gammapy.irf import EnergyDispersion2D
from matplotlib.colors import LogNorm
from matplotlib.transforms import Bbox
from pyirf.benchmarks import energy_bias_resolution_from_energy_dispersion

from ..plotting import CTAO_CMAP_NO_BW, CTAO_COLOR_CYCLE, FIGSIZE
from .eventdisplay import (
    PROD6_STYLES,
    read_eventdisplay_histogram,
    select_prod6_references,
)


def compute_energy_performance(edisp):
    """
    Calculate energy bias and resolution from an on-axis energy dispersion.

    The IRF is expected to contain exactly one FoV-offset bin. The offset
    dimension is retained because pyirf expects an energy dispersion with
    shape (n_energy_true, n_migra, n_offset).
    """
    n_offset_bins = edisp.axes["offset"].nbin

    if n_offset_bins != 1:
        raise ValueError(
            "Expected exactly one FoV-offset bin for the on-axis IRF, "
            f"got {n_offset_bins}."
        )

    migration_edges = edisp.axes["migra"].edges.to_value(u.one)

    bias, resolution = energy_bias_resolution_from_energy_dispersion(
        np.asarray(edisp.data, dtype=float),
        migration_edges,
    )

    return (
        np.asarray(bias).squeeze(),
        np.asarray(resolution).squeeze(),
    )


def load_energy_irf(irf_path):
    """
    Load the on-axis energy dispersion and calculate the quantities
    required for the performance plots.
    """
    edisp = EnergyDispersion2D.read(
        irf_path,
        hdu="ENERGY DISPERSION",
    )

    if edisp.axes["offset"].nbin != 1:
        raise ValueError(
            f"Expected exactly one offset bin in {irf_path}, "
            f"got {edisp.axes['offset'].nbin}."
        )

    bias, resolution = compute_energy_performance(edisp)

    # The offset coordinate is only used internally to select the single
    # available offset bin. It does not represent the physical source offset.
    offset = edisp.axes["offset"].center[0]

    kernel = edisp.to_edisp_kernel(
        offset=offset,
    )

    return {
        "path": irf_path,
        "kernel": kernel,
        "energy_true_low": edisp.axes["energy_true"].edges[:-1].to(u.TeV),
        "energy_true_high": edisp.axes["energy_true"].edges[1:].to(u.TeV),
        "bias": bias,
        "resolution": resolution,
    }


def load_energy_irfs(
    irf_files,
    labels,
):
    """
    Load several on-axis IRF files for comparison.
    """
    if len(irf_files) != len(labels):
        raise ValueError("irf_files and labels must have the same length.")

    return {
        label: load_energy_irf(irf_file)
        for label, irf_file in zip(
            labels,
            irf_files,
            strict=True,
        )
    }


def plot_energy_migration_matrices(results, *, subarrays=False):
    """
    Plot one energy migration matrix per input IRF.

    At most two subplot columns are used.
    All panels use the same color normalization and shared axes.
    """
    n_plots = len(results)

    if n_plots == 0:
        raise ValueError("No energy-dispersion results supplied.")

    n_columns = min(2, n_plots)
    n_rows = int(np.ceil(n_plots / n_columns))

    positive_values = []

    for result in results.values():
        matrix = np.asarray(
            result["kernel"].pdf_matrix,
            dtype=float,
        )

        positive = matrix[np.isfinite(matrix) & (matrix > 0)]

        if len(positive) > 0:
            positive_values.append(positive)

    if not positive_values:
        raise ValueError("No positive migration probabilities found.")

    positive_values = np.concatenate(positive_values)

    norm = LogNorm(
        vmin=positive_values.min(),
        vmax=positive_values.max(),
    )

    width, row_height = FIGSIZE["compact"]
    height_scale = 0.9 if subarrays else 1.0
    figsize = (width, height_scale * n_rows * row_height)

    fig, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=figsize,
        squeeze=False,
        sharex=True,
        sharey=True,
        **({"layout": "compressed"} if subarrays else {}),
    )

    if subarrays:
        fig.get_layout_engine().set(hspace=0.02, h_pad=0.025)
        # Include empty cells so compressed layout aligns the colorbar with
        # the actual panel edges across the complete grid.
        for ax in axes.flat:
            ax.set_box_aspect(1.15)

    used_axes = []
    mesh = None

    for i, (ax, (label, result)) in enumerate(
        zip(
            axes.flat,
            results.items(),
            strict=False,
        )
    ):
        kernel = result["kernel"]

        matrix = np.asarray(
            kernel.pdf_matrix,
            dtype=float,
        ).copy()

        matrix[matrix <= 0] = np.nan

        true_edges = kernel.axes["energy_true"].edges.to_value(u.TeV)
        reco_edges = kernel.axes["energy"].edges.to_value(u.TeV)

        mesh = ax.pcolormesh(
            true_edges,
            reco_edges,
            matrix.T,
            shading="auto",
            cmap=CTAO_CMAP_NO_BW,
            norm=norm,
            rasterized=False,
        )

        energy_min = max(
            true_edges[0],
            reco_edges[0],
        )
        energy_max = min(
            true_edges[-1],
            reco_edges[-1],
        )

        ax.plot(
            [energy_min, energy_max],
            [energy_min, energy_max],
            color="black",
            linestyle="--",
        )

        ax.set_xscale("log")
        ax.set_yscale("log")

        if not subarrays:
            column = i % n_columns

            if column == 0:
                ax.set_ylabel(r"$E_{\mathrm{reco}}\,/\,\mathrm{TeV}$")
            else:
                ax.tick_params(
                    axis="y",
                    labelleft=False,
                )

        ax.text(
            0.03,
            0.97,
            label,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize="smaller",
            bbox={
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.8,
                "pad": 2,
            },
        )

        used_axes.append(ax)

    for ax in axes.flat[n_plots:]:
        ax.set_visible(False)

    fig.supxlabel(r"$E_{\mathrm{true}}\,/\,\mathrm{TeV}$")
    if subarrays:
        fig.supylabel(r"$E_{\mathrm{reco}}\,/\,\mathrm{TeV}$")

    cbar = fig.colorbar(
        mesh,
        ax=used_axes,
        aspect=20 * n_rows,
    )
    cbar.set_label(r"$P(E_{\mathrm{reco}}\mid E_{\mathrm{true}})$")

    if subarrays:
        def colorbar_position(cax, renderer):
            position = cax.get_position(original=True)
            panels = [ax.get_position() for ax in used_axes]
            return Bbox.from_extents(
                position.x0,
                min(panel.y0 for panel in panels),
                position.x1,
                max(panel.y1 for panel in panels),
            )

        cbar.ax.set_box_aspect(None)
        cbar.ax.set_axes_locator(colorbar_position)

    if cbar.solids is not None:
        cbar.solids.set_rasterized(False)
        cbar.solids.set_edgecolor("face")
        cbar.solids.set_linewidth(0.5)

    return fig, axes


def plot_energy_bias(results, prod6_roots=None, azimuths=(), colors=None):
    """
    Compare energy bias for all input IRFs.
    """
    fig, ax = plt.subplots(
        figsize=FIGSIZE["default"],
    )

    for i, (label, result) in enumerate(results.items()):
        bias = np.asarray(
            result["bias"],
            dtype=float,
        )

        energy_low = result["energy_true_low"]
        energy_high = result["energy_true_high"]
        energy = np.sqrt(energy_low * energy_high)

        xerr = (
            energy - energy_low,
            energy_high - energy,
        )

        valid = np.isfinite(bias)

        ax.errorbar(
            energy[valid],
            bias[valid],
            xerr=(
                xerr[0][valid],
                xerr[1][valid],
            ),
            ls="",
            marker="o",
            markersize=4,
            color=(
                colors[i]
                if colors is not None
                else CTAO_COLOR_CYCLE[i % len(CTAO_COLOR_CYCLE)]
            ),
            label=label,
        )

    for azimuth, prod6_root, label in select_prod6_references(prod6_roots, azimuths):
        prod6 = read_eventdisplay_histogram(prod6_root, "Ebias")

        # EventDisplay stores <E_reco / E_MC>; pyirf uses that ratio minus one.
        bias = prod6.values - 1
        valid = np.isfinite(bias)

        ax.errorbar(
            prod6.energy[valid],
            bias[valid],
            xerr=(prod6.xerr[0][valid], prod6.xerr[1][valid]),
            marker="",
            label=label,
            **PROD6_STYLES[azimuth],
        )

    ax.axhline(
        0,
        color="black",
        linestyle="--",
    )

    ax.set_xscale("log")

    ax.set_xlabel(r"$E_{\mathrm{true}}\,/\,\mathrm{TeV}$")
    ax.set_ylabel("Energy Bias")

    ax.grid(
        which="both",
    )
    ax.legend(
        loc="best",
    )

    return fig, ax


def plot_energy_resolution(results, prod6_roots=None, azimuths=(), colors=None):
    """
    Compare energy resolution for all input IRFs.
    """
    fig, ax = plt.subplots(
        figsize=FIGSIZE["default"],
    )

    for i, (label, result) in enumerate(results.items()):
        resolution = np.asarray(
            result["resolution"],
            dtype=float,
        )

        energy_low = result["energy_true_low"]
        energy_high = result["energy_true_high"]
        energy = np.sqrt(energy_low * energy_high)

        xerr = (
            energy - energy_low,
            energy_high - energy,
        )

        valid = np.isfinite(resolution)

        ax.errorbar(
            energy[valid],
            resolution[valid],
            xerr=(
                xerr[0][valid],
                xerr[1][valid],
            ),
            ls="",
            marker="o",
            markersize=4,
            color=(
                colors[i]
                if colors is not None
                else CTAO_COLOR_CYCLE[i % len(CTAO_COLOR_CYCLE)]
            ),
            label=label,
        )

    for azimuth, prod6_root, label in select_prod6_references(prod6_roots, azimuths):
        prod6 = read_eventdisplay_histogram(prod6_root, "ERes")

        valid = np.isfinite(prod6.values) & (prod6.values > 0)

        ax.errorbar(
            prod6.energy[valid],
            prod6.values[valid],
            xerr=(prod6.xerr[0][valid], prod6.xerr[1][valid]),
            marker="",
            label=label,
            **PROD6_STYLES[azimuth],
        )

    ax.set_xscale("log")

    ax.set_xlabel(r"$E_{\mathrm{true}}\,/\,\mathrm{TeV}$")
    ax.set_ylabel("Energy Resolution")

    ax.grid(
        which="both",
    )
    ax.legend(
        loc="best",
    )

    return fig, ax
