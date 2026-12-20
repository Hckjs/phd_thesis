from __future__ import annotations

import argparse
from pathlib import Path

import astropy.units as u

import matplotlib.pyplot as plt

from scripts.plotting import FIGSIZE
import numpy as np
from matplotlib.patches import Arc, Ellipse

from ctapipe.image import hillas_parameters
from ctapipe.image.cleaning import nsb_image_cleaning
from ctapipe.image.hillas import HillasParameterizationError
from ctapipe.image.toymodel import Gaussian, obtain_time_image
from ctapipe.instrument import SubarrayDescription
from ctapipe.visualization import CameraDisplay

from ..plotting import CTAO_CMAP_CAMERA


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create a PDF with a Gaussian toy image, clean it with "
            "nsb_image_cleaning, compute Hillas parameters, and draw the "
            "Hillas geometry on the cleaned image."
        )
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Path to the output PDF.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--intensity",
        type=float,
        default=12000.0,
        help="Total shower intensity in arbitrary units.",
    )
    parser.add_argument(
        "--nsb-level",
        type=float,
        default=5.0,
        help="NSB level used by the toy model.",
    )
    return parser.parse_args()


def load_geometry():
    subarray = SubarrayDescription.read("dataset://gamma_prod5.simtel.zst")
    geom = subarray.tel[1].camera.geometry
    return geom


def make_toy_images(
    geom,
    rng: np.random.Generator,
    intensity: float,
    nsb_level: float,
) -> tuple[np.ndarray, np.ndarray]:
    model = Gaussian(
        x=0.2 * u.m,
        y=0.2 * u.m,
        length=0.42 * u.m,
        width=0.1 * u.m,
        psi=25.0 * u.deg,
    )

    image, signal, _noise = model.generate_image(
        geom,
        intensity=intensity,
        nsb_level_pe=nsb_level,
        rng=rng,
    )

    time_intercept = 18.0 * u.ns
    time_gradient = 35.0 * u.ns / u.m

    peak_time = obtain_time_image(
        x=geom.pix_x,
        y=geom.pix_y,
        centroid_x=model.x,
        centroid_y=model.y,
        psi=model.psi,
        time_gradient=time_gradient,
        time_intercept=time_intercept,
    )

    peak_time = np.asarray(peak_time, dtype=float)
    peak_time += rng.normal(loc=0.0, scale=0.6, size=peak_time.shape)

    nsb_dominated = signal < 1.0
    peak_time[nsb_dominated] = rng.normal(
        loc=time_intercept.to_value(u.ns),
        scale=6.0,
        size=np.count_nonzero(nsb_dominated),
    )

    return np.asarray(image, dtype=float), peak_time


def clean_image(
    geom,
    image: np.ndarray,
    peak_time: np.ndarray,
) -> np.ndarray:
    return nsb_image_cleaning(
        geom,
        image,
        peak_time,
        picture_thresh_min=8.0,
        boundary_thresh=4.0,
        min_number_picture_neighbors=2,
        keep_isolated_pixels=False,
        time_limit=2.0,
        time_num_neighbors=1,
        bright_cleaning_n_pixels=3,
        bright_cleaning_fraction=0.03,
        bright_cleaning_threshold=None,
        largest_island_only=True,
        pedestal_factor=2.5,
        pedestal_std=None,
    )


def make_masked_display_values(
    values: np.ndarray,
    mask: np.ndarray,
    vmin: float,
):
    plot_values = np.asarray(values, dtype=float).copy()
    plot_values[~mask] = vmin - 1.0

    cmap = CTAO_CMAP_CAMERA
    cmap.set_under("black")
    return plot_values, cmap


def compute_hillas(geom, image: np.ndarray, mask: np.ndarray):
    clean_geom = geom[mask]
    clean_image = image[mask]

    if clean_image.size == 0 or np.sum(clean_image) <= 0:
        raise RuntimeError(
            "Cleaning removed all pixels. No Hillas parameters can be computed."
        )

    try:
        return hillas_parameters(clean_geom, clean_image)
    except HillasParameterizationError as err:
        raise RuntimeError(f"Could not compute Hillas parameters: {err}") from err


def draw_hillas_overlay(ax, hillas, geom_unit: u.UnitBase) -> None:
    cog_x = hillas.x.to_value(geom_unit)
    cog_y = hillas.y.to_value(geom_unit)
    length = hillas.length.to_value(geom_unit)
    width = hillas.width.to_value(geom_unit)
    psi = hillas.psi.to_value(u.rad)
    psi_deg = np.degrees(psi)

    u_major = np.array([np.cos(psi), np.sin(psi)])
    u_minor = np.array([-np.sin(psi), np.cos(psi)])

    major_start = np.array([cog_x, cog_y])
    major_end = np.array([cog_x, cog_y]) + length * u_major

    minor_start = np.array([cog_x, cog_y])
    minor_end = np.array([cog_x, cog_y]) + width * u_minor

    xlim = ax.get_xlim()
    ylim = ax.get_ylim()

    color = "darkorchid"
    horizontal_y = cog_y
    ax.plot(
        [xlim[0], xlim[1]],
        [horizontal_y, horizontal_y],
        ls="--",
        lw=1.2,
        color="white",
        alpha=0.9,
        zorder=20,
    )

    ax.plot(
        [major_start[0], major_end[0]],
        [major_start[1], major_end[1]],
        color=color,
        lw=2.0,
        zorder=21,
    )

    ax.plot(
        [minor_start[0], minor_end[0]],
        [minor_start[1], minor_end[1]],
        color=color,
        lw=2.0,
        zorder=21,
    )

    ellipse = Ellipse(
        xy=(cog_x, cog_y),
        width=2.0 * length,
        height=2.0 * width,
        angle=psi_deg,
        fill=False,
        lw=2.0,
        edgecolor=color,
        zorder=22,
    )
    ax.add_patch(ellipse)

    psi_radius = 0.6 * length
    theta1 = min(0.0, psi_deg)
    theta2 = max(0.0, psi_deg)

    arc = Arc(
        (cog_x, cog_y),
        width=2.0 * psi_radius,
        height=2.0 * psi_radius,
        angle=0.0,
        theta1=theta1,
        theta2=theta2,
        lw=1.8,
        color=color,
        zorder=22,
    )
    ax.add_patch(arc)

    ax.scatter(
        [cog_x],
        [cog_y],
        marker=".",
        s=80,
        linewidths=2.0,
        color=color,
        zorder=23,
    )

    psi_text_angle = 0.5 * psi
    psi_text_pos = np.array([cog_x, cog_y]) + 0.78 * psi_radius * np.array(
        [np.cos(psi_text_angle), np.sin(psi_text_angle)]
    )

    # ax.text(
    #    major_end[0] + 0.04,
    #    major_end[1] + 0.04,
    #    "length",
    #    color="deepskyblue",
    #    fontsize=12,
    #    ha="left",
    #    va="bottom",
    #    zorder=24,
    # )

    # ax.text(
    #    minor_end[0] + 0.04,
    #    minor_end[1] + 0.02,
    #    "width",
    #    color="orange",
    #    fontsize=12,
    #    ha="left",
    #    va="bottom",
    #    zorder=24,
    # )

    # ax.text(
    #    cog_x + 0.03,
    #    cog_y - 0.03,
    #    "CoG",
    #    color="red",
    #    fontsize=12,
    #    ha="left",
    #    va="top",
    #    zorder=24,
    # )
    #
    # ax.text(
    #    xlim[1] - 0.02 * (xlim[1] - xlim[0]),
    #    horizontal_y + 0.03 * (ylim[1] - ylim[0]),
    #    "camera horizontal",
    #    color="white",
    #    fontsize=11,
    #    ha="right",
    #    va="bottom",
    #    zorder=24,
    # )

    # ax.text(
    #    cog_x + 0.03,
    #    cog_y + 0.18 * (ylim[1] - ylim[0]),
    #    "ellipse",
    #    color="lime",
    #    fontsize=12,
    #    ha="left",
    #    va="bottom",
    #    zorder=24,
    # )

    ax.text(
        psi_text_pos[0],
        psi_text_pos[1],
        r"$\psi$",
        color=color,
        fontsize=13,
        ha="center",
        va="center",
        zorder=24,
    )


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)

    geom = load_geometry()
    image, peak_time = make_toy_images(
        geom=geom,
        rng=rng,
        intensity=args.intensity,
        nsb_level=args.nsb_level,
    )
    mask = clean_image(geom=geom, image=image, peak_time=peak_time)
    hillas = compute_hillas(geom, image, mask)

    charge_vmin = float(np.nanpercentile(image[mask], 1))
    charge_vmax = float(np.nanpercentile(image[mask], 99.5))

    plot_values, plot_cmap = make_masked_display_values(
        image,
        mask,
        vmin=charge_vmin,
    )

    fig, ax = plt.subplots(figsize=FIGSIZE["square"])

    disp = CameraDisplay(
        geom,
        image=plot_values,
        ax=ax,
        cmap=plot_cmap,
        norm="lin",
        show_frame=False,
        title="",
    )

    disp.pixels.set_edgecolor("none")
    disp.pixels.set_linewidth(0)
    disp.set_limits_minmax(charge_vmin, charge_vmax)

    # cbar = fig.colorbar(disp.pixels, ax=ax, fraction=0.046, pad=0.04)
    # cbar.set_ticks([])
    # cbar.set_label(
    #    "Photons / a.u.",
    #    rotation=270,
    #    labelpad=18,
    #    va="bottom",
    #    fontsize=13,
    # )

    draw_hillas_overlay(ax, hillas, geom.pix_x.unit)

    ax.set_title("")
    ax.set_axis_off()
    for spine in ax.spines.values():
        spine.set_visible(False)

    fig.canvas.draw()
    fig.savefig(args.output)
    plt.close(fig)


if __name__ == "__main__":
    main()
