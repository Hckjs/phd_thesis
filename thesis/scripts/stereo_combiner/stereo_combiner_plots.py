import textwrap

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np

from astropy.coordinates import angular_separation

from ctapipe.reco.preprocessing import horizontal_to_telescope

from ..plotting import FIGSIZE, subarray_colors
from ..reco_fov_plots import DEFAULT_FOV_BINS, DEFAULT_FOV_RANGE, plot_reco_fov_grid


def _compute_theta2(table, reco_alt_column, reco_az_column):
    true_alt = u.Quantity(table["true_alt"]).to(u.rad)
    true_az = u.Quantity(table["true_az"]).to(u.rad)
    reco_alt = u.Quantity(table[reco_alt_column]).to(u.rad)
    reco_az = u.Quantity(table[reco_az_column]).to(u.rad)

    theta = angular_separation(
        reco_az,
        reco_alt,
        true_az,
        true_alt,
    ).to(u.deg)

    return theta.to_value(u.deg) ** 2


def _horizontal_to_fov(table, alt_column, az_column):

    return horizontal_to_telescope(
        alt=table[alt_column],
        az=table[az_column],
        pointing_alt=table["subarray_pointing_lat"],
        pointing_az=table["subarray_pointing_lon"],
    )


def _compute_true_fov_coordinates(table):
    return _horizontal_to_fov(
        table,
        alt_column="true_alt",
        az_column="true_az",
    )


def _compute_reco_fov_coordinates(table, reco_alt_column, reco_az_column):
    return _horizontal_to_fov(
        table,
        alt_column=reco_alt_column,
        az_column=reco_az_column,
    )


def _format_panel_title(label, width=20):
    if label == "Hillas Reconstructor":
        return "Hillas\nReconstructor"

    if label == "StereoDispCombinerAngCut":
        return "StereoDispCombiner\nAngCut"

    return textwrap.fill(label, width=width)


def plot_stereo_theta2(
    reconstructions,
    theta2_max=None,
    n_bins=20,
):
    """
    Plot normalized stereo theta^2 distributions for all reconstructions.
    """
    bins = np.linspace(0, theta2_max, n_bins + 1)

    fig, ax = plt.subplots(figsize=FIGSIZE["compact"])

    color_cycle = subarray_colors(len(reconstructions))
    last_nonempty_bin_index = -1

    for i, (label, reconstruction) in enumerate(reconstructions.items()):
        theta2 = _compute_theta2(
            reconstruction["events"],
            reco_alt_column=reconstruction["reco_alt_column"],
            reco_az_column=reconstruction["reco_az_column"],
        )

        finite = np.isfinite(theta2)
        n_total = finite.sum()

        if n_total == 0:
            continue

        counts, _ = np.histogram(
            theta2[finite],
            bins=bins,
        )
        fraction = counts / n_total

        nonempty_bins = np.flatnonzero(counts > 0)
        if len(nonempty_bins) > 0:
            last_nonempty_bin_index = max(
                last_nonempty_bin_index,
                nonempty_bins[-1],
            )

        ax.stairs(
            fraction,
            bins,
            baseline=None,
            linewidth=1.8,
            color=color_cycle[i % len(color_cycle)],
            label=label,
        )

    if theta2_max is not None:
        x_max = theta2_max
    elif last_nonempty_bin_index >= 0:
        x_max = bins[last_nonempty_bin_index + 1]
    else:
        x_max = 1.0

    ax.set_xlabel(r"$\theta^2\,/\,\mathrm{deg}^2$")
    ax.set_ylabel("Fraction of events per bin")
    ax.set_yscale("log")
    ax.set_xlim(0, x_max)
    ax.legend(
        loc="best",
        fontsize=9,
        ncol=2,
    )
    return fig, ax


def plot_stereo_reco_fov(
    reconstructions,
    fov_range=DEFAULT_FOV_RANGE,
    n_bins=DEFAULT_FOV_BINS,
):
    """
    Plot reconstructed stereo directions in FoV coordinates for all
    reconstructions. The layout is intended for Hillas + up to 5 combiners.
    """
    if len(reconstructions) > 6:
        raise ValueError(
            "This plot supports at most 6 reconstructions "
            "(Hillas + 5 stereo combiners)."
        )

    reference = next(iter(reconstructions.values()))
    true_fov_lon, true_fov_lat = _compute_true_fov_coordinates(reference["events"])

    true_lon = u.Quantity(true_fov_lon).to_value(u.deg)
    true_lat = u.Quantity(true_fov_lat).to_value(u.deg)

    panels = []
    for label, reconstruction in reconstructions.items():
        reco_fov_lon, reco_fov_lat = _compute_reco_fov_coordinates(
            reconstruction["events"],
            reco_alt_column=reconstruction["reco_alt_column"],
            reco_az_column=reconstruction["reco_az_column"],
        )
        reco_lon = u.Quantity(reco_fov_lon).to_value(u.deg)
        reco_lat = u.Quantity(reco_fov_lat).to_value(u.deg)
        selection = np.isfinite(reco_lon) & np.isfinite(reco_lat)
        panels.append({
            "lon": reco_lon[selection],
            "lat": reco_lat[selection],
            "title": _format_panel_title(label),
            "annotation": f"N = {selection.sum()}",
        })

    fig, axes = plot_reco_fov_grid(
        panels,
        true_lon=true_lon,
        true_lat=true_lat,
        n_rows=3,
        n_cols=2,
        fov_range=fov_range,
        n_bins=n_bins,
        title_fontsize=10,
    )
    return fig, axes.ravel()
