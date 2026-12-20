"""Shared toy camera data, NSB cleaning, and camera rendering helpers."""
from __future__ import annotations

from copy import copy

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
from ctapipe.image.cleaning import nsb_image_cleaning
from ctapipe.image.toymodel import Gaussian, obtain_time_image
from ctapipe.instrument import SubarrayDescription
from ctapipe.visualization import CameraDisplay


def load_geometry():
    """
    Load a real example camera geometry from ctapipe example data.
    """
    subarray = SubarrayDescription.read("dataset://gamma_prod5.simtel.zst")
    geom = subarray.tel[1].camera.geometry
    return geom


def make_toy_images(
    geom,
    rng: np.random.Generator,
    intensity: float,
    nsb_level: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Create a toy charge image and a corresponding peak-time image.
    """
    model = Gaussian(
        x=0.08 * u.m,
        y=-0.03 * u.m,
        length=0.18 * u.m,
        width=0.04 * u.m,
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

    # Small shower-wide time jitter.
    peak_time += rng.normal(loc=0.0, scale=0.6, size=peak_time.shape)

    # Broader random timing for NSB-dominated pixels.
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
    """
    Return the NSB cleaning mask.
    """
    mask = nsb_image_cleaning(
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
    return mask


def _expand_pixel_rgba(array: np.ndarray, n_pix: int, name: str) -> np.ndarray:
    """
    Expand a matplotlib RGBA array to shape (n_pix, 4).
    """
    if array.shape[0] == 0:
        raise RuntimeError(f"Matplotlib returned no {name} for CameraDisplay")
    if array.shape[0] == 1:
        return np.repeat(array, n_pix, axis=0)
    if array.shape[0] != n_pix:
        raise RuntimeError(
            f"Unexpected number of {name}: {array.shape[0]} for {n_pix} pixels"
        )
    return array.copy()


def _expand_linewidths(linewidths: np.ndarray, n_pix: int) -> np.ndarray:
    """
    Expand linewidths to one value per pixel.
    """
    if linewidths.size == 0:
        return np.zeros(n_pix, dtype=float)
    if linewidths.size == 1:
        return np.repeat(linewidths, n_pix)
    if linewidths.size != n_pix:
        raise RuntimeError(
            f"Unexpected number of linewidths: {linewidths.size} for {n_pix} pixels"
        )
    return linewidths.copy()


def draw_camera(
    ax,
    geom,
    values,
    *,
    cmap,
    norm,
    vmin=None,
    vmax=None,
    visible_mask=None,
    masked_color=None,
):
    """
    Draw a camera image.

    If visible_mask is given:
    - masked_color=None: pixels outside the mask are made invisible.
    - masked_color=(r, g, b, a): pixels outside the mask are shown in that color
      by using the colormap 'under' value.
    """
    values = np.asarray(values, dtype=float).copy()
    n_pix = len(values)

    plot_cmap = cmap
    hide_unselected = visible_mask is not None and masked_color is None

    if visible_mask is not None:
        visible_mask = np.asarray(visible_mask, dtype=bool)

        if visible_mask.shape != (n_pix,):
            raise ValueError(
                f"visible_mask has shape {visible_mask.shape}, expected {(n_pix,)}"
            )

        if not np.any(visible_mask):
            raise ValueError("visible_mask contains no True pixels")

        if masked_color is not None:
            if vmin is None:
                raise ValueError("masked_color requires a finite vmin")

            plot_cmap = copy(plt.get_cmap(cmap) if isinstance(cmap, str) else cmap)
            plot_cmap.set_under(masked_color)

            # Push masked pixels below vmin so they are rendered with the 'under' color.
            values[~visible_mask] = float(vmin) - 1.0
        else:
            filler = (
                float(vmin)
                if vmin is not None
                else float(np.nanmin(values[visible_mask]))
            )
            values[~visible_mask] = filler

    disp = CameraDisplay(
        geom,
        image=values,
        ax=ax,
        cmap=plot_cmap,
        norm=norm,
        show_frame=False,
        title="",
    )

    if vmin is not None and vmax is not None:
        disp.set_limits_minmax(vmin, vmax)

    disp.pixels.update_scalarmappable()

    if hide_unselected:
        facecolors = np.asarray(disp.pixels.get_facecolors(), dtype=float)
        edgecolors = np.asarray(disp.pixels.get_edgecolors(), dtype=float)
        linewidths = np.asarray(disp.pixels.get_linewidths(), dtype=float)

        facecolors = _expand_pixel_rgba(facecolors, n_pix, "facecolors")

        if edgecolors.shape[0] == 0:
            edgecolors = facecolors.copy()
        else:
            edgecolors = _expand_pixel_rgba(edgecolors, n_pix, "edgecolors")

        linewidths = _expand_linewidths(linewidths, n_pix)

        facecolors[~visible_mask, -1] = 0.0
        edgecolors[~visible_mask, -1] = 0.0
        linewidths[~visible_mask] = 0.0

        disp.pixels.set_facecolors(facecolors)
        disp.pixels.set_edgecolors(edgecolors)
        disp.pixels.set_linewidths(linewidths)

    ax.set_title("")
    ax.set_aspect("equal")
    ax.set_axis_off()

    for spine in ax.spines.values():
        spine.set_visible(False)

    return disp


