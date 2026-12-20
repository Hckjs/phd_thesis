"""Utilities for reading reference histograms from EventDisplay ROOT files."""

from dataclasses import dataclass
from pathlib import Path

import astropy.units as u
import numpy as np
import uproot

from ..plotting import CTAO_COLORS

# PROD6 EventDisplay ROOT files for 50h CTAO-N full alpha array

PROD6_EVENTDISPLAY_BASE_PATH = Path(
    "CTAO/PROD6/CTAO-Performance-Prod6-CTAO-North-20deg-dark-v1.0.ROOT"
)

PROD6_EVENTDISPLAY_ROOTS = {
    0: PROD6_EVENTDISPLAY_BASE_PATH
    / "Prod6-CTAO-North-20deg-NorthAz-4LSTs09MSTs-dark-180000s-v1.0.root",
    180: PROD6_EVENTDISPLAY_BASE_PATH
    / "Prod6-CTAO-North-20deg-SouthAz-4LSTs09MSTs-dark-180000s-v1.0.root",
}

PROD6_LABELS = {
    0: "PROD6 ED North Pointing",
    180: "PROD6 ED South Pointing",
}

PROD6_STYLES = {
    0: {
        "color": CTAO_COLORS["cherenkov_blue"],
        "linestyle": "--",
        "alpha": 0.6,
    },
    180: {
        "color": CTAO_COLORS["cherenkov_cyan"],
        "linestyle": ":",
        "alpha": 0.6,
    },
}


@dataclass(slots=True)
class EventDisplayHistogram:
    """A one-dimensional EventDisplay histogram on an energy axis."""

    values: np.ndarray
    energy_edges: u.Quantity
    energy: u.Quantity
    xerr: tuple[u.Quantity, u.Quantity]


def get_prod6_root_paths(resources, *, compare_azimuths):
    """Return the PROD6 roots needed by the selected thesis plot mode."""
    if resources is None:
        return None

    resources = Path(resources)
    azimuths = (0, 180) if compare_azimuths else (180,)
    return {
        azimuth: resources / PROD6_EVENTDISPLAY_ROOTS[azimuth] for azimuth in azimuths
    }


def select_prod6_references(prod6_roots, azimuths):
    """Select exactly one explicitly supplied reference per plotted azimuth."""
    if prod6_roots is None:
        return []

    requested = set(azimuths)
    unsupported = requested - PROD6_LABELS.keys()
    if unsupported:
        raise ValueError(f"No PROD6 pointing mapping for azimuth(s): {unsupported}")
    missing = requested - prod6_roots.keys()
    if missing:
        raise ValueError(
            "PROD6 comparison was requested, but no ROOT file was supplied for "
            f"azimuth(s): {sorted(missing)}"
        )

    return [
        (azimuth, prod6_roots[azimuth], PROD6_LABELS[azimuth])
        for azimuth in (0, 180)
        if azimuth in requested
    ]


def read_eventdisplay_histogram(root_path, key, *, positive=False):
    """Read a 1D EventDisplay histogram and convert its log-energy axis.

    EventDisplay stores histogram abscissae as ``log10(E / TeV)``.  Values
    with non-finite coordinates or ordinates are removed; ``positive=True``
    additionally removes ordinates unsuitable for logarithmic y axes.
    """
    root_path = Path(root_path)
    try:
        with uproot.open(root_path) as root_file:
            if key not in root_file:
                available = ", ".join(root_file.keys(cycle=False))
                raise KeyError(
                    f"EventDisplay histogram '{key}' not found in {root_path}. "
                    f"Available keys: {available}"
                )
            histogram = root_file[key]
            try:
                values, log10_energy_edges = histogram.to_numpy(flow=False)
            except (AttributeError, TypeError, ValueError) as error:
                raise TypeError(
                    f"EventDisplay object '{key}' in {root_path} is not a "
                    "supported one-dimensional histogram."
                ) from error
    except OSError as error:
        raise OSError(f"Could not open EventDisplay ROOT file {root_path}") from error

    values = np.asarray(values, dtype=float)
    log10_energy_edges = np.asarray(log10_energy_edges, dtype=float)
    if values.ndim != 1 or log10_energy_edges.ndim != 1:
        raise TypeError(f"EventDisplay histogram '{key}' must be one-dimensional.")
    if len(log10_energy_edges) != len(values) + 1:
        raise ValueError(
            f"EventDisplay histogram '{key}' has {len(values)} values but "
            f"{len(log10_energy_edges)} bin edges."
        )

    energy_edges = 10**log10_energy_edges * u.TeV
    energy = np.sqrt(energy_edges[:-1] * energy_edges[1:])
    valid = (
        np.isfinite(values)
        & np.isfinite(energy_edges[:-1].to_value(u.TeV))
        & np.isfinite(energy_edges[1:].to_value(u.TeV))
        & (energy_edges[:-1] > 0 * u.TeV)
        & (energy_edges[1:] > energy_edges[:-1])
    )
    if positive:
        valid &= values > 0

    return EventDisplayHistogram(
        values=values[valid],
        energy_edges=energy_edges,
        energy=energy[valid],
        xerr=(
            (energy - energy_edges[:-1])[valid],
            (energy_edges[1:] - energy)[valid],
        ),
    )
