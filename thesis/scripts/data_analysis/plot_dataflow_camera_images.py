#!/usr/bin/env python3
"""Create a two-page camera-pair PDF for the R0--DL2 data-flow overview.

Page 1 shows pixels selected by three dilations of the NSB cleaning mask;
page 2 shows the cleaned image. Both use the same illustrative event as
image_cleaning.py, with charge on the left and peak time on the right.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from ctapipe.image.cleaning import dilate

from scripts.plotting import (
    CTAO_CMAP_CAMERA,
    FIGSIZE,
    add_camera_pair_colorbars,
    create_camera_pair_layout,
)
from .toy_camera import clean_image, draw_camera, load_geometry, make_toy_images


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--intensity", type=float, default=3000.0)
    parser.add_argument("--nsb-level", type=float, default=5.0)
    args = parser.parse_args()

    geom = load_geometry()
    image, peak_time = make_toy_images(
        geom,
        rng=np.random.default_rng(args.seed),
        intensity=args.intensity,
        nsb_level=args.nsb_level,
    )
    cleaned_mask = clean_image(geom, image, peak_time)
    reduced_mask = cleaned_mask.copy()
    for _ in range(3):
        reduced_mask = dilate(geom, reduced_mask)

    # Match the cleaned panels in image_cleaning.py, including their limits.
    charge_vmax = float(np.nanpercentile(image, 99.5))
    time_vmin = float(np.nanpercentile(peak_time, 2))
    time_vmax = float(np.nanpercentile(peak_time, 98))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(args.output) as pdf:
        for mask in (reduced_mask, cleaned_mask):
            fig = plt.figure(figsize=FIGSIZE["compact"], layout="constrained")
            layout = create_camera_pair_layout(
                fig, nrows=1, colorbar_rows=slice(0, 1)
            )
            charge = draw_camera(
                layout.camera_axes[0, 0],
                geom,
                image,
                cmap=CTAO_CMAP_CAMERA,
                norm="lin",
                vmin=0.0,
                vmax=charge_vmax,
                visible_mask=mask,
                masked_color=(0.0, 0.0, 0.0, 1.0),
            )
            time = draw_camera(
                layout.camera_axes[0, 1],
                geom,
                peak_time,
                cmap="viridis",
                norm="lin",
                vmin=time_vmin,
                vmax=time_vmax,
                visible_mask=mask,
                masked_color=(0.0, 0.0, 0.0, 1.0),
            )
            add_camera_pair_colorbars(
                fig,
                layout,
                charge_mappable=charge.pixels,
                time_mappable=time.pixels,
            )
            fig.canvas.draw()
            pdf.savefig(fig, bbox_inches="tight", pad_inches=0.02)
            plt.close(fig)


if __name__ == "__main__":
    main()
