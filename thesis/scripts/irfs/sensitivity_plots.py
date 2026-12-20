import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np

from pyirf.spectral import CRAB_MAGIC_JHEAP2015
from astropy.table import QTable

from ctapipe.irf.spectra import Spectra, SPECTRA, ENERGY_FLUX_UNIT

from ..plotting import CTAO_COLORS, CTAO_COLOR_CYCLE, FIGSIZE
from .eventdisplay import (
    PROD6_STYLES,
    read_eventdisplay_histogram,
    select_prod6_references,
)


def read_eventdisplay_sensitivity(root_path):
    """Read the differential sensitivity histogram from an EventDisplay file."""
    histogram = read_eventdisplay_histogram(root_path, "DiffSens", positive=True)
    return (
        histogram.energy,
        histogram.xerr,
        histogram.values * ENERGY_FLUX_UNIT,
    )


def read_sensitivity(benchmark_file):
    """
    Read the on-axis differential point-source sensitivity from a
    ctapipe IRFTool benchmark file.

    The benchmark files contain one formal FoV-offset bin. Since the
    gamma-ray simulations are point-like and located at the FoV center,
    this represents the on-axis sensitivity.
    """
    sensitivity = QTable.read(
        benchmark_file,
        hdu="SENSITIVITY",
    )

    required_columns = {
        "ENERG_LO",
        "ENERG_HI",
        "ENERGY_FLUX_SENSITIVITY",
    }

    missing = required_columns - set(sensitivity.colnames)

    if missing:
        raise ValueError(
            f"Required columns are missing in {benchmark_file}: "
            + ", ".join(sorted(missing))
        )

    energy_low = u.Quantity(sensitivity["ENERG_LO"]).flatten().to(u.TeV)
    energy_high = u.Quantity(sensitivity["ENERG_HI"]).flatten().to(u.TeV)
    energy_flux_sensitivity = (
        u.Quantity(sensitivity["ENERGY_FLUX_SENSITIVITY"])
        .flatten()
        .to(ENERGY_FLUX_UNIT)
    )

    energy_center = 0.5 * (energy_low + energy_high)

    valid = (
        np.isfinite(energy_center.to_value(u.TeV))
        & np.isfinite(energy_flux_sensitivity.to_value(ENERGY_FLUX_UNIT))
        & (energy_flux_sensitivity > 0 * ENERGY_FLUX_UNIT)
    )

    return {
        "energy_low": energy_low[valid],
        "energy_high": energy_high[valid],
        "energy_center": energy_center[valid],
        "sensitivity": energy_flux_sensitivity[valid],
    }


def plot_sensitivity(
    benchmark_files,
    labels,
    resources_path,
    add_prod6=True,
    prod6_roots=None,
    azimuths=(),
    colors=None,
):
    """
    Plot differential point-source sensitivities from multiple benchmark files.
    """
    benchmark_files = list(benchmark_files)
    labels = list(labels)

    if len(benchmark_files) == 0:
        raise ValueError("At least one benchmark file is required.")

    if len(benchmark_files) != len(labels):
        raise ValueError("The number of benchmark files and labels must match.")

    fig, ax = plt.subplots(figsize=FIGSIZE["default"])

    for i, (benchmark_file, label) in enumerate(
        zip(
            benchmark_files,
            labels,
            strict=True,
        )
    ):
        result = read_sensitivity(benchmark_file)

        energy_low = result["energy_low"]
        energy_high = result["energy_high"]
        energy_center = result["energy_center"]
        sensitivity = result["sensitivity"]

        if len(energy_center) == 0:
            continue

        color = (
            colors[i]
            if colors is not None
            else CTAO_COLOR_CYCLE[i % len(CTAO_COLOR_CYCLE)]
        )

        ax.errorbar(
            energy_center.to_value(u.TeV),
            sensitivity.to_value(ENERGY_FLUX_UNIT),
            xerr=(
                (energy_center - energy_low).to_value(u.TeV),
                (energy_high - energy_center).to_value(u.TeV),
            ),
            ls="",
            marker="o",
            markersize=4,
            color=color,
            label=label,
        )

    ax.set_xscale("log")
    ax.set_yscale("log")

    energy_min = 1e-2
    energy_max = 3e2
    ax.set_xlim(energy_min, energy_max)
    ax.set_ylim(3e-14, 1e-9)

    add_sensitivity_comparisons(
        ax,
        energy_limits=[energy_min, energy_max],
        resources_path=resources_path,
        add_prod6=add_prod6,
        prod6_roots=prod6_roots,
        azimuths=azimuths,
    )

    ax.set_xlabel(r"$E_{\mathrm{reco}}\,/\,\mathrm{TeV}$")
    ax.set_ylabel(
        r"$E^2 \times \mathrm{Flux\ Sensitivity}"
        r"\,/\,(\mathrm{erg}\,\mathrm{cm}^{-2}\,\mathrm{s}^{-1})$"
    )

    ax.grid(which="both", linestyle=":")
    ax.legend(
        loc="upper right",
        ncols=2,
        fontsize="x-small",
    )
    return fig, ax


def add_sensitivity_comparisons(
    ax,
    energy_limits,
    resources_path,
    add_crab=True,
    add_requirements=True,
    add_prod6=True,
    prod6_roots=None,
    azimuths=(),
    add_veritas=True,
    add_magic=True,
):

    if add_crab:
        # Plot Crab SED
        plot_Crab_SED(
            energy_limits[0] * u.TeV,
            energy_limits[1] * u.TeV,
            percentage=100,
            ax=ax,
            label="100% Crab",
            alpha=0.5,
        )
        plot_Crab_SED(
            energy_limits[0] * u.TeV,
            energy_limits[1] * u.TeV,
            percentage=10,
            ax=ax,
            linestyle="--",
            label="10% Crab",
            alpha=0.5,
        )
        plot_Crab_SED(
            energy_limits[0] * u.TeV,
            energy_limits[1] * u.TeV,
            percentage=1,
            ax=ax,
            linestyle=":",
            label="1% Crab",
            alpha=0.5,
        )

    if add_requirements:
        ctao_req_e, ctao_req_sens = np.loadtxt(
            resources_path / "CTAO/CTA_Requirements/cta_requirements_North-50h.dat",
            unpack=True,
        )
        ax.plot(
            ctao_req_e,
            ctao_req_sens,
            color=CTAO_COLORS["interstellar_indigo"],
            label="CTAO-N Req. (50h)",
            alpha=0.8,
        )

    if add_prod6:
        for azimuth, prod6_root, label in select_prod6_references(
            prod6_roots, azimuths
        ):
            prod6_energy, prod6_energy_width, prod6_sensitivity = (
                read_eventdisplay_sensitivity(prod6_root)
            )
            ax.errorbar(
                prod6_energy,
                prod6_sensitivity,
                xerr=prod6_energy_width,
                label=f"{label} (50h)",
                marker="",
                **PROD6_STYLES[azimuth],
            )

    if add_veritas:
        veritas_data = np.loadtxt(
            resources_path
            / "VERITAS/VERITAS_V6_std_50hr_5sigma_VERITAS2014_DiffSens.dat",
        )
        veritas_e = veritas_data[:, 0]
        veritas_rel_flux = veritas_data[:, 1]
        ax.plot(
            veritas_e,
            (
                veritas_rel_flux
                * SPECTRA[Spectra.CRAB_HEGRA](veritas_e * u.TeV)
                * (veritas_e * u.TeV) ** 2
            ).to(ENERGY_FLUX_UNIT),
            color=CTAO_COLORS["cosmic_azure"],
            label="VERITAS (50h)",
            linestyle="dashed",
            alpha=0.8,
        )

    if add_magic:
        magic_e, magic_flux = np.genfromtxt(
            resources_path / "MAGIC/MAGIC_differential_sensitivity_50hr_2025.csv",
            unpack=True,
            skip_header=2,
        )
        ax.plot(
            (magic_e * u.GeV).to(u.TeV).value,
            magic_flux * u.Unit("TeV cm-2 s-1").to(ENERGY_FLUX_UNIT),
            color=CTAO_COLORS["cosmic_azure"],
            label="MAGIC (50h)",
            linestyle="dotted",
            alpha=0.8,
        )


def plot_Crab_SED(emin, emax, percentage=100, ax=None, **kwargs):
    """
    Plot a percentage of the Crab SED

    Parameters
    ----------
    emin: `astropy.units.quantity.Quantity` compatible with energies
    emax:  astropy.units.quantity.Quantity compatible with energies
    percentage:  `float`  percentage of the Crab Nebula to be plotted
    ax:    `matplotlib.pyplot.axis`
    kwargs: kwargs for `matplotlib.pyplot.plot`

    Returns
    -------
    ax:    `matplotlib.pyplot.axis`
    """
    ax = plt.gca() if ax is None else ax

    energy = np.geomspace(emin.to(u.TeV), emax.to(u.TeV), 40)

    if percentage == 100:
        kwargs.setdefault("label", "Crab (MAGIC JHEAP 2015)")
    else:
        kwargs.setdefault("label", f"{percentage}% Crab (MAGIC JHEAP 2015)")

    kwargs.setdefault("color", "gray")

    ax.plot(
        energy.value,
        (percentage / 100.0 * (energy**2 * CRAB_MAGIC_JHEAP2015(energy)))
        .to(u.erg / (u.s * u.cm**2))
        .value,
        **kwargs,
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Energy / TeV")
    ax.set_ylabel(r"E$^2$ $\frac{\mathrm{dN}}{\mathrm{dE}}$ / erg cm$^{-2}$ s$^{-1}$")
    ax.legend()
    return ax
