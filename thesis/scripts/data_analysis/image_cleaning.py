#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from scripts.plotting import (
    CAMERA_PAIR_COLORBAR_WIDTH,
    CAMERA_PAIR_ROW_HEIGHT,
    CTAO_CMAP_CAMERA,
    FIGSIZE,
    add_camera_pair_colorbars,
    create_camera_pair_layout,
)
import numpy as np
from .toy_camera import clean_image, draw_camera, load_geometry, make_toy_images


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create a PDF showing a Gaussian ctapipe toy image, its peak-time image, "
            "and the corresponding NSB-cleaned versions."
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
        default=3000.0,
        help="Total shower intensity in arbitrary units.",
    )
    parser.add_argument(
        "--nsb-level",
        type=float,
        default=5.0,
        help="NSB level used by the toy model.",
    )
    return parser.parse_args()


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

    mask = clean_image(
        geom=geom,
        image=image,
        peak_time=peak_time,
    )

    charge_vmin = float(np.nanpercentile(image, 1))
    charge_vmax = float(np.nanpercentile(image, 99.5))
    time_vmin = float(np.nanpercentile(peak_time, 2))
    time_vmax = float(np.nanpercentile(peak_time, 98))

    fig = plt.figure(
        figsize=(FIGSIZE["square"][0], 2 * CAMERA_PAIR_ROW_HEIGHT),
    )

    layout = create_camera_pair_layout(
        fig,
        nrows=2,
        colorbar_rows=slice(0, 2),
        colorbar_width=CAMERA_PAIR_COLORBAR_WIDTH,
    )
    axes = layout.camera_axes

    charge_cmap = CTAO_CMAP_CAMERA
    time_cmap = "viridis"

    disp_charge_raw = draw_camera(
        axes[0, 0],
        geom,
        image,
        cmap=charge_cmap,
        norm="lin",
        vmin=charge_vmin,
        vmax=charge_vmax,
    )

    disp_time_raw = draw_camera(
        axes[0, 1],
        geom,
        peak_time,
        cmap=time_cmap,
        norm="lin",
        vmin=time_vmin,
        vmax=time_vmax,
    )

    draw_camera(
        axes[1, 0],
        geom,
        image,
        cmap=charge_cmap,
        norm="lin",
        vmin=0.0,
        vmax=charge_vmax,
        visible_mask=mask,
        masked_color=(0.0, 0.0, 0.0, 1.0),
    )

    draw_camera(
        axes[1, 1],
        geom,
        peak_time,
        cmap=time_cmap,
        norm="lin",
        vmin=time_vmin,
        vmax=time_vmax,
        visible_mask=mask,
        masked_color=(0.0, 0.0, 0.0, 1.0),
    )

    add_camera_pair_colorbars(
        fig,
        layout,
        charge_mappable=disp_charge_raw.pixels,
        time_mappable=disp_time_raw.pixels,
    )

    fig.canvas.draw()
    fig.savefig(
        args.output,
        bbox_inches="tight",
        pad_inches=0.02,
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
