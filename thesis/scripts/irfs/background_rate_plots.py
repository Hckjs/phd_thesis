import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np

from gammapy.irf import Background2D

from ..plotting import CTAO_COLORS, FIGSIZE
from .eventdisplay import (
    PROD6_STYLES,
    read_eventdisplay_histogram,
    select_prod6_references,
)


BACKGROUND_RATE_UNIT = 1 / (u.s * u.MeV * u.sr)


def read_background_rate(irf_file):
    """
    Read the residual background rate from an IRF file.

    The IRFs used here contain exactly one FoV-offset bin spanning the
    complete simulated field of view. Therefore, no offset dependence
    is considered.

    Parameters
    ----------
    irf_file : pathlib.Path
        IRF FITS file produced by ctapipe's IRFTool.

    Returns
    -------
    energy_edges : astropy.units.Quantity
        Reconstructed-energy bin edges.
    background_rate : astropy.units.Quantity
        Differential residual background rate in each reconstructed-energy
        bin.
    """
    background = Background2D.read(
        irf_file,
        hdu="BACKGROUND",
    )

    energy_axis = background.axes["energy"]
    offset_axis = background.axes["offset"]

    if offset_axis.nbin != 1:
        raise ValueError(
            f"Expected exactly one FoV-offset bin in {irf_file}, "
            f"found {offset_axis.nbin}."
        )

    energy = energy_axis.center

    # The single offset bin spans the complete FoV.
    # Evaluating at its center simply extracts this one available bin
    # and must not be interpreted as an actual source offset.
    background_rate = background.evaluate(
        energy=energy,
        offset=offset_axis.center[0],
    ).to(BACKGROUND_RATE_UNIT)

    return (
        energy_axis.edges.to(u.TeV),
        background_rate,
    )


def plot_background_rate(
    results,
    labels,
    prod6_roots=None,
    azimuths=(),
    colors=None,
):
    """
    Plot residual background rates for several IRF files.

    Parameters
    ----------
    results : sequence
        Sequence of ``(energy_edges, background_rate)`` tuples as returned
        by ``read_background_rate``.
    labels : sequence of str
        Labels for the input IRFs.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure containing the background comparison.
    ax : matplotlib.axes.Axes
        Matplotlib axes.
    """
    if len(results) != len(labels):
        raise ValueError("The number of background results and labels must match.")

    fig, ax = plt.subplots(figsize=FIGSIZE["default"])

    if colors is None:
        colors = [
            CTAO_COLORS["cherenkov_blue"],
            CTAO_COLORS["cherenkov_cyan"],
            CTAO_COLORS["cosmic_azure"],
            CTAO_COLORS["interstellar_indigo"],
        ]

    for i, ((energy_edges, background_rate), label) in enumerate(
        zip(results, labels, strict=True)
    ):
        rate = background_rate.to_value(BACKGROUND_RATE_UNIT)

        energy = np.sqrt(energy_edges[:-1] * energy_edges[1:])
        xerr = (
            energy - energy_edges[:-1],
            energy_edges[1:] - energy,
        )

        valid = np.isfinite(rate) & (rate > 0)

        ax.errorbar(
            energy[valid],
            rate[valid],
            xerr=(xerr[0][valid], xerr[1][valid]),
            ls="",
            marker="o",
            markersize=4,
            color=colors[i % len(colors)],
            label=label,
        )

    for azimuth, prod6_root, label in select_prod6_references(prod6_roots, azimuths):
        # BGRatePerSqDeg is an integral rate in each EventDisplay energy bin,
        # per square degree.  Since 1 deg^-2 = (180 / pi)^2 sr^-1, divide by
        # the *linear* bin width to obtain the differential rate used here.
        prod6 = read_eventdisplay_histogram(prod6_root, "BGRatePerSqDeg")
        delta_energy = (prod6.xerr[0] + prod6.xerr[1]).to(u.MeV)
        rate = (prod6.values * (180 / np.pi) ** 2 / u.s / u.sr / delta_energy).to(
            BACKGROUND_RATE_UNIT
        )
        valid = np.isfinite(rate.value) & (rate > 0 * BACKGROUND_RATE_UNIT)
        ax.errorbar(
            prod6.energy[valid],
            rate[valid],
            xerr=(prod6.xerr[0][valid], prod6.xerr[1][valid]),
            marker="",
            label=label,
            **PROD6_STYLES[azimuth],
        )

    energy_min = min(energy_edges[0].to_value(u.TeV) for energy_edges, _ in results)
    energy_max = max(energy_edges[-1].to_value(u.TeV) for energy_edges, _ in results)

    ax.set_xlim(energy_min, energy_max)

    ax.set_xscale("log")
    ax.set_yscale("log")

    ax.set_xlabel(r"$E_{\mathrm{reco}}\,/\,\mathrm{TeV}$")
    ax.set_ylabel(
        r"Background rate "
        r"$/\,(\mathrm{s}^{-1}\,\mathrm{MeV}^{-1}\,\mathrm{sr}^{-1})$"
    )

    ax.grid(which="both")
    ax.legend(loc="best")
    return fig, ax
