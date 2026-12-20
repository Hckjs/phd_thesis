from dataclasses import dataclass
from pathlib import Path
from collections.abc import Sequence

import astropy.units as u
import matplotlib.pyplot as plt

from ..plotting import FIGSIZE, CTAO_COLOR_CYCLE, CTAO_COLORS, CTAO_CMAP_NO_BW
from matplotlib.colors import BoundaryNorm

import numpy as np
from astropy.table import QTable
from matplotlib.ticker import MaxNLocator


@dataclass(slots=True)
class CutTables:
    gh: QTable
    theta: QTable
    multiplicity: QTable


def read_cuts(path: str | Path) -> CutTables:
    """Read optimized event-selection cuts from a ctapipe FITS file."""
    path = Path(path)

    return CutTables(
        gh=QTable.read(path, hdu="GH_CUTS"),
        theta=QTable.read(path, hdu="RAD_MAX"),
        multiplicity=QTable.read(path, hdu="MULTIPLICITY_CUTS"),
    )


def _energy_bin_edges(table: QTable) -> tuple[np.ndarray, np.ndarray]:
    """Return lower and upper reconstructed-energy bin edges in TeV."""
    low = u.Quantity(table["low"]).to_value(u.TeV)
    high = u.Quantity(table["high"]).to_value(u.TeV)

    if len(low) == 0:
        raise ValueError("Cut table is empty")

    return low, high


def _cut_values(
    table: QTable,
    unit: u.UnitBase | None = None,
) -> np.ndarray:
    cut = table["cut"]

    if unit is not None:
        return u.Quantity(cut).to_value(unit)

    return np.asarray(cut)


def _plot_cuts(
    ax,
    tables: Sequence[QTable],
    labels: Sequence[str],
    *,
    unit: u.UnitBase | None = None,
    colors=None,
) -> None:

    for i, (table, label) in enumerate(zip(tables, labels, strict=True)):
        energy_low, energy_high = _energy_bin_edges(table)

        ax.hlines(
            _cut_values(table, unit=unit),
            energy_low,
            energy_high,
            color=(
                colors[i]
                if colors is not None
                else CTAO_COLOR_CYCLE[i % len(CTAO_COLOR_CYCLE)]
            ),
            label=label,
        )

    ax.set_xscale("log")
    ax.set_xlabel(r"$E_{\mathrm{reco}}\,/\,\mathrm{TeV}$")
    ax.grid()
    ax.legend()


def plot_gammaness_cuts(
    cuts: Sequence[CutTables],
    labels: Sequence[str],
    colors=None,
):
    """Plot optimized gammaness cuts in reconstructed-energy bins."""
    fig, ax = plt.subplots(figsize=FIGSIZE["compact"])

    _plot_cuts(
        ax,
        [cut.gh for cut in cuts],
        labels,
        colors=colors,
    )

    ax.set_ylabel("Gammaness cut")
    ax.set_ylim(0, 1)
    ax.legend(loc="lower center")
    return fig


def plot_theta_cuts(
    cuts: Sequence[CutTables],
    labels: Sequence[str],
    colors=None,
):
    """Plot optimized theta cuts in reconstructed-energy bins."""
    fig, ax = plt.subplots(figsize=FIGSIZE["compact"])

    _plot_cuts(
        ax,
        [cut.theta for cut in cuts],
        labels,
        unit=u.deg,
        colors=colors,
    )

    ax.set_ylabel(r"$\theta_{\mathrm{cut}}\,/\,\si{\degree}$")
    return fig


def plot_multiplicity_cuts(
    cuts: Sequence[CutTables],
    labels: Sequence[str],
    colors=None,
):
    """Plot optimized event-multiplicity cuts in reconstructed-energy bins."""
    fig, ax = plt.subplots(figsize=FIGSIZE["compact"])

    tables = [cut.multiplicity for cut in cuts]
    normalized_labels = [label.lower() for label in labels]

    is_azimuth_comparison = (
        len(labels) == 2
        and any("north" in label for label in normalized_labels)
        and any("south" in label for label in normalized_labels)
    )

    if is_azimuth_comparison:
        for table, label in zip(tables, labels, strict=True):
            energy_low, energy_high = _energy_bin_edges(table)

            if "north" in label.lower():
                color = CTAO_COLORS["cherenkov_blue"]
            else:
                color = CTAO_COLORS["cherenkov_cyan"]

            ax.hlines(
                _cut_values(table),
                energy_low,
                energy_high,
                color=color,
                label=label,
            )

        ax.set_ylabel("Multiplicity cut")
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend()

    else:
        energy_low, energy_high = _energy_bin_edges(tables[0])
        energy_edges = np.concatenate([energy_low, [energy_high[-1]]])

        values = np.asarray(
            [_cut_values(table) for table in tables],
            dtype=float,
        )

        vmin = int(np.nanmin(values))
        vmax = int(np.nanmax(values))

        bounds = np.arange(vmin - 0.5, vmax + 1.5, 1)
        norm = BoundaryNorm(bounds, CTAO_CMAP_NO_BW.N)

        mesh = ax.pcolormesh(
            energy_edges,
            np.arange(len(labels) + 1),
            values,
            cmap=CTAO_CMAP_NO_BW,
            norm=norm,
            shading="flat",
        )

        ax.set_yticks(
            np.arange(len(labels)) + 0.5,
            labels=labels,
        )
        ax.set_ylim(len(labels), 0)

        cbar = fig.colorbar(
            mesh,
            ax=ax,
            ticks=np.arange(vmin, vmax + 1),
        )
        cbar.set_label("Multiplicity cut")

        ax.set_ylabel("Subarray configuration")

    ax.set_xscale("log")
    ax.set_xlabel(r"$E_{\mathrm{reco}}\,/\,\mathrm{TeV}$")
    ax.grid(axis="x")

    return fig
