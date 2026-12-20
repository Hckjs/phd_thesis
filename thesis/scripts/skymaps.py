"""Shared helpers for Galactic all-sky maps."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
from astropy.coordinates import Angle, SkyCoord

from .plotting import FIGSIZE


SKYMAP_PROJECTIONS = ("mollweide", "hammer")
LONGITUDE_TICKS = (-120, -60, 0, 60, 120)
LATITUDE_TICKS = (-60, -30, 0, 30, 60)


def _degree_label(value):
    return rf"${value:g}^\circ$"


def galactic_to_skymap_coordinates(longitude, latitude):
    """Return Galactic longitude and latitude in projection coordinates.

    Parameters are interpreted as degrees when they do not carry an Astropy
    unit. Galactic longitude is wrapped at 180 degrees and reversed so that it
    increases towards the left, following the astronomical convention.
    """
    longitude = Angle(longitude, unit=u.deg).wrap_at(180 * u.deg)
    latitude = Angle(latitude, unit=u.deg)

    return -longitude.to_value(u.rad), latitude.to_value(u.rad)


def skycoord_to_galactic_skymap_coordinates(coordinates: SkyCoord):
    """Transform sky coordinates to Galactic all-sky plot coordinates."""
    galactic = coordinates.galactic
    return galactic_to_skymap_coordinates(galactic.l, galactic.b)


def configure_galactic_skymap(
    ax,
    *,
    xlabel=r"Galactic longitude $l$",
    ylabel=r"Galactic latitude $b$",
    longitude_ticks: Sequence[float] = LONGITUDE_TICKS,
    latitude_ticks: Sequence[float] = LATITUDE_TICKS,
    labelsize=None,
    tick_labelsize=None,
    grid=True,
    grid_kwargs: Mapping | None = None,
):
    """Apply the common labels, ticks, fonts and grid to a sky-map axis."""
    longitude_ticks = np.asarray(longitude_ticks)
    latitude_ticks = np.asarray(latitude_ticks)

    ax.set_xticks(np.deg2rad(longitude_ticks))
    ax.set_xticklabels(
        [_degree_label((-tick) % 360) for tick in longitude_ticks]
    )
    ax.set_yticks(np.deg2rad(latitude_ticks))
    ax.set_yticklabels([_degree_label(tick) for tick in latitude_ticks])

    ax.set_xlabel(xlabel, fontsize=labelsize)
    ax.set_ylabel(ylabel, fontsize=labelsize)

    if tick_labelsize is not None:
        ax.tick_params(axis="both", labelsize=tick_labelsize)

    if grid:
        options = {"alpha": 0.4}
        if grid_kwargs is not None:
            options.update(grid_kwargs)
        ax.grid(True, **options)
    else:
        ax.grid(False)

    return ax


def create_galactic_skymap(
    *,
    projection="mollweide",
    figsize=FIGSIZE["default"],
    xlabel=r"Galactic longitude $l$",
    ylabel=r"Galactic latitude $b$",
    longitude_ticks: Sequence[float] = LONGITUDE_TICKS,
    latitude_ticks: Sequence[float] = LATITUDE_TICKS,
    labelsize=None,
    tick_labelsize=None,
    grid=True,
    grid_kwargs: Mapping | None = None,
):
    """Create a consistently formatted Galactic all-sky figure and axis."""
    if projection not in SKYMAP_PROJECTIONS:
        choices = ", ".join(SKYMAP_PROJECTIONS)
        raise ValueError(f"Unknown sky-map projection {projection!r}; choose {choices}.")

    fig, ax = plt.subplots(
        figsize=figsize,
        subplot_kw={"projection": projection},
    )
    configure_galactic_skymap(
        ax,
        xlabel=xlabel,
        ylabel=ylabel,
        longitude_ticks=longitude_ticks,
        latitude_ticks=latitude_ticks,
        labelsize=labelsize,
        tick_labelsize=tick_labelsize,
        grid=grid,
        grid_kwargs=grid_kwargs,
    )
    return fig, ax
