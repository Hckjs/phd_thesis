from dataclasses import dataclass
from pathlib import Path

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.table import QTable

from ..plotting import CTAO_COLORS, FIGSIZE, subarray_colors
from .eventdisplay import (
    PROD6_STYLES,
    read_eventdisplay_histogram,
    select_prod6_references,
)


@dataclass(slots=True)
class AngularResolutionResult:
    label: str
    source_file: Path
    energy_low: u.Quantity
    energy_high: u.Quantity
    energy: u.Quantity
    angular_resolution: u.Quantity
    energy_type: str
    containment: int


def load_angular_resolution(
    benchmark_file,
    label,
    containment=68,
):
    """
    Load the angular resolution from an IRFTool benchmark file.

    The benchmark files are assumed to contain exactly one technical FoV
    offset bin. The underlying point-like gamma-ray simulations are on-axis,
    so no FoV-offset dependence is evaluated.
    """
    benchmark_file = Path(benchmark_file)
    column = f"ANGULAR_RESOLUTION_{containment}"

    with fits.open(benchmark_file) as hdul:
        if "ANGULAR RESOLUTION" not in hdul:
            raise ValueError(f"HDU 'ANGULAR RESOLUTION' not found in {benchmark_file}.")

        energy_type = hdul["ANGULAR RESOLUTION"].header.get(
            "E_TYPE",
            "true",
        )

    table = QTable.read(
        benchmark_file,
        hdu="ANGULAR RESOLUTION",
    )

    if column not in table.colnames:
        available = [
            name for name in table.colnames if name.startswith("ANGULAR_RESOLUTION_")
        ]

        raise ValueError(
            f"Column '{column}' not found in {benchmark_file}. "
            f"Available angular-resolution columns: {available}"
        )

    theta_centers = (0.5 * (table["THETA_LO"] + table["THETA_HI"])).flatten()

    if len(theta_centers) != 1:
        raise ValueError(
            f"Expected exactly one FoV-offset bin in {benchmark_file}, "
            f"found {len(theta_centers)}."
        )

    energy_low = u.Quantity(table["ENERG_LO"]).flatten().to(u.TeV)
    energy_high = u.Quantity(table["ENERG_HI"]).flatten().to(u.TeV)
    energy = 0.5 * (energy_low + energy_high)

    angular_resolution = u.Quantity(table[column][:, 0, :]).flatten().to(u.deg)

    if len(energy) != len(angular_resolution):
        raise ValueError(
            "Energy and angular-resolution arrays have incompatible "
            f"lengths in {benchmark_file}: "
            f"{len(energy)} and {len(angular_resolution)}."
        )

    finite = (
        np.isfinite(energy.to_value(u.TeV))
        & np.isfinite(angular_resolution.to_value(u.deg))
        & (energy > 0 * u.TeV)
        & (angular_resolution >= 0 * u.deg)
    )

    return AngularResolutionResult(
        label=label,
        source_file=benchmark_file,
        energy_low=energy_low[finite],
        energy_high=energy_high[finite],
        energy=energy[finite],
        angular_resolution=angular_resolution[finite],
        energy_type=str(energy_type).lower(),
        containment=containment,
    )


def _validate_results(results):
    """
    Check that all benchmark results can be compared directly.
    """
    if not results:
        raise ValueError("At least one angular-resolution result is required.")

    reference = results[0]

    for result in results[1:]:
        if result.containment != reference.containment:
            raise ValueError("All inputs must use the same containment fraction.")

        if result.energy_type != reference.energy_type:
            raise ValueError(
                "All inputs must use the same benchmark energy type, "
                f"got '{reference.energy_type}' and "
                f"'{result.energy_type}'."
            )


def _energy_axis_label(energy_type):
    """
    Return the x-axis label corresponding to the benchmark energy type.
    """
    if energy_type == "true":
        return r"$E_{\mathrm{true}}\,/\,\mathrm{TeV}$"

    if energy_type in {"reco", "reconstructed"}:
        return r"$E_{\mathrm{reco}}\,/\,\mathrm{TeV}$"

    return (
        rf"$E_{{\mathrm{{{energy_type}}}}}"
        rf"\,/\,\mathrm{{TeV}}$"
    )


def plot_angular_resolution_comparison(
    results,
    *,
    colors=None,
    y_max=None,
    prod6_roots=None,
    azimuths=(),
):
    """
    Plot angular-resolution curves from several benchmark files.
    """
    results = list(results)

    _validate_results(results)

    if colors is None:
        colors = subarray_colors(len(results))

    fig, ax = plt.subplots(figsize=FIGSIZE["default"])

    for result, color in zip(
        results,
        colors,
        strict=True,
    ):
        xerr = (
            result.energy - result.energy_low,
            result.energy_high - result.energy,
        )

        ax.errorbar(
            result.energy,
            result.angular_resolution,
            xerr=xerr,
            ls="",
            marker="o",
            markersize=4,
            color=color,
            label=result.label,
        )

    for azimuth, prod6_root, label in select_prod6_references(prod6_roots, azimuths):
        prod6 = read_eventdisplay_histogram(prod6_root, "AngResEtrue")
        valid = prod6.values >= 0
        ax.errorbar(
            prod6.energy[valid],
            prod6.values[valid] * u.deg,
            xerr=(prod6.xerr[0][valid], prod6.xerr[1][valid]),
            marker="",
            label=label,
            **PROD6_STYLES[azimuth],
        )

    reference = results[0]

    energy_min = min(result.energy_low[0].to_value(u.TeV) for result in results)
    energy_max = max(result.energy_high[-1].to_value(u.TeV) for result in results)

    ax.set_xscale("log")
    ax.set_xlim(
        energy_min,
        energy_max,
    )

    if y_max is not None:
        ax.set_ylim(
            0,
            y_max,
        )

    ax.set_xlabel(
        _energy_axis_label(
            reference.energy_type,
        )
    )

    ax.set_ylabel(
        rf"\SI{{{reference.containment}}}{{\percent}} Angular Resolution / "
        rf"\si{{\degree}}"
    )

    ax.grid(which="both")
    ax.legend(loc="best")
    return fig, ax


def plot_azimuth_comparison(
    benchmark_files,
    labels,
    *,
    containment=68,
    y_max=None,
    prod6_roots=None,
    azimuths=(0, 180),
):
    """
    Compare angular resolution for north and south pointing.
    """
    benchmark_files = list(benchmark_files)
    labels = list(labels)

    if len(benchmark_files) != 2:
        raise ValueError("Azimuth comparison requires exactly two benchmark files.")

    if len(labels) != 2:
        raise ValueError("Azimuth comparison requires exactly two labels.")

    results = [
        load_angular_resolution(
            benchmark_file,
            label=label,
            containment=containment,
        )
        for benchmark_file, label in zip(
            benchmark_files,
            labels,
            strict=True,
        )
    ]

    colors = [
        CTAO_COLORS["cherenkov_blue"],  # Az 0
        CTAO_COLORS["cherenkov_cyan"],  # Az 180
    ]

    return plot_angular_resolution_comparison(
        results,
        colors=colors,
        y_max=y_max,
        prod6_roots=prod6_roots,
        azimuths=azimuths,
    )


def plot_subarray_comparison(
    benchmark_files,
    labels,
    *,
    containment=68,
    y_max=None,
    prod6_roots=None,
    azimuths=(),
):
    """
    Compare angular resolution for multiple subarray configurations.
    """
    benchmark_files = list(benchmark_files)
    labels = list(labels)

    if len(benchmark_files) != len(labels):
        raise ValueError(
            "The number of benchmark files must match the number of labels."
        )

    results = [
        load_angular_resolution(
            benchmark_file,
            label=label,
            containment=containment,
        )
        for benchmark_file, label in zip(
            benchmark_files,
            labels,
            strict=True,
        )
    ]

    colors = subarray_colors(len(results))

    return plot_angular_resolution_comparison(
        results,
        colors=colors,
        y_max=y_max,
        prod6_roots=prod6_roots,
        azimuths=azimuths,
    )
