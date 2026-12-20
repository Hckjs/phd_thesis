import astropy.units as u
import matplotlib.pyplot as plt

from ..plotting import FIGSIZE, CTAO_COLOR_CYCLE
import numpy as np

from gammapy.irf import EffectiveAreaTable2D

from .eventdisplay import (
    PROD6_STYLES,
    read_eventdisplay_histogram,
    select_prod6_references,
)


def plot_effective_area(
    irf_files,
    prod6_roots=None,
    azimuths=(),
    colors=None,
):
    """
    Compare on-axis effective areas from multiple IRF files.

    Parameters
    ----------
    irf_files : dict[str, Path]
        Mapping from legend labels to IRF files.
    title : str
        Figure title.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure.
    ax : matplotlib.axes.Axes
        Axes.
    """
    if len(irf_files) == 0:
        raise ValueError("At least one IRF file is required.")

    fig, ax = plt.subplots(figsize=FIGSIZE["default"])

    energy_min = []
    energy_max = []

    for i, (label, irf_file) in enumerate(irf_files.items()):
        aeff = EffectiveAreaTable2D.read(
            irf_file,
            hdu="EFFECTIVE AREA",
        )

        offset_axis = aeff.axes["offset"]

        if offset_axis.nbin != 1:
            raise ValueError(
                f"Expected exactly one offset bin for '{label}', "
                f"got {offset_axis.nbin}."
            )

        energy_edges = aeff.axes["energy_true"].edges.to(u.TeV)
        energy = aeff.axes["energy_true"].center

        area = aeff.data[:, 0] * aeff.unit

        valid = np.isfinite(area.to_value(u.m**2)) & (area > 0 * u.m**2)

        xerr = (
            energy - energy_edges[:-1],
            energy_edges[1:] - energy,
        )

        ax.errorbar(
            energy[valid].to_value(u.TeV),
            area[valid].to_value(u.m**2),
            xerr=(
                xerr[0][valid].to_value(u.TeV),
                xerr[1][valid].to_value(u.TeV),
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

        energy_min.append(energy_edges[0].to_value(u.TeV))
        energy_max.append(energy_edges[-1].to_value(u.TeV))

    for azimuth, prod6_root, label in select_prod6_references(prod6_roots, azimuths):
        prod6 = read_eventdisplay_histogram(
            prod6_root, "EffectiveAreaEtrue", positive=True
        )
        ax.errorbar(
            prod6.energy,
            prod6.values * u.m**2,
            xerr=prod6.xerr,
            label=label,
            **PROD6_STYLES[azimuth],
            marker="",
        )

    ax.set_xscale("log")
    ax.set_yscale("log")

    ax.set_xlim(
        min(energy_min),
        max(energy_max),
    )

    ax.set_xlabel(r"$E_{\mathrm{true}}\,/\,\mathrm{TeV}$")
    ax.set_ylabel(r"Effective Area $/\,\mathrm{m}^2$")

    ax.grid(which="both")
    ax.legend()
    return fig, ax
