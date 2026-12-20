#!/usr/bin/env python3
"""
Plot current TeVCat sources on a Mollweide or Hammer projection (Galactic l,b),
color-coding the 3 most frequent source classes; everything else -> "Others".
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from astropy.coordinates import SkyCoord

from scripts.fermi.tevcat import (
    DEFAULT_TEVCAT_PATH,
    TEVCAT_SAMPLES,
    ensure_tevcat_snapshot,
    read_tevcat_catalog,
    tevcat_position,
)
from scripts.skymaps import (
    SKYMAP_PROJECTIONS,
    create_galactic_skymap,
    skycoord_to_galactic_skymap_coordinates,
)
from scripts.plotting import CTAO_COLORS


def build_categories(source_types):
    types = np.asarray(source_types, dtype=str)
    counts = Counter(types)
    top3 = [t for t, _ in counts.most_common(3)]
    cats = np.array([t if t in top3 else "Others" for t in types], dtype=str)
    ordered = top3 + ["Others"]
    return cats, ordered


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "-o",
        "--output",
        default="tevcat_sky.png",
        help="Output filename (e.g. tevcat.png / tevcat.pdf).",
    )
    p.add_argument(
        "--sample",
        choices=TEVCAT_SAMPLES,
        default="all",
        help='Which TEVCAT sample: "default" (well-established), "new", or "all".',
    )
    p.add_argument(
        "--tevcat",
        type=Path,
        default=DEFAULT_TEVCAT_PATH,
        help="TeVCat snapshot to read or download if missing.",
    )
    p.add_argument(
        "--count-output",
        type=Path,
        help="Optional LaTeX macro for the number of sources plotted.",
    )
    p.add_argument(
        "--projection",
        choices=SKYMAP_PROJECTIONS,
        default="hammer",
        help='Sky projection for plotting: "mollweide" or "hammer".',
    )
    args = p.parse_args()

    ensure_tevcat_snapshot(args.tevcat)
    coords = []
    types = []
    for row in read_tevcat_catalog(args.tevcat, args.sample):
        try:
            coord = tevcat_position(row)
        except ValueError:
            continue
        if coord is not None:
            coords.append(coord)
            types.append(row["source_type_name"])

    if not coords:
        raise ValueError(f"{args.tevcat}: no plottable sources in sample {args.sample!r}")
    cats, ordered_cats = build_categories(types)
    cat_counts = Counter(cats)
    lon, lat = skycoord_to_galactic_skymap_coordinates(SkyCoord(coords))

    styles = {
        "Others": {
            "facecolors": "#C2C2C2",
            "edgecolors": "#787878",
            "linewidths": 0.4,
            "s": 6,
        },
        "UNID": {"color": CTAO_COLORS["cherenkov_blue"], "s": 10, "alpha": 0.8},
        "HBL": {"color": CTAO_COLORS["cherenkov_cyan"], "s": 10, "alpha": 0.8},
        "PWN": {
            "color": CTAO_COLORS["interstellar_indigo"],
            "s": 10,
            "alpha": 0.8,
        },
    }

    fig, ax = create_galactic_skymap(projection=args.projection)

    plot_order = ["Others"] + [c for c in ordered_cats if c != "Others"]
    for c in plot_order:
        m = cats == c
        style = styles.get(
            c,
            {"color": CTAO_COLORS["cosmic_azure"], "s": 10, "alpha": 0.8},
        )
        ax.scatter(
            lon[m],
            lat[m],
            label=f"{c} ({cat_counts[c]})",
            zorder=2 if c != "Others" else 1,
            **{"linewidths": 0, **style},
        )

    longitude_ticks = ax.get_xticks()
    longitude_labels = [label.get_text() for label in ax.get_xticklabels()]
    for label in ax.get_xticklabels():
        label.set_visible(False)
    for tick, label in zip(longitude_ticks, longitude_labels, strict=True):
        display_x = ax.transData.transform((tick, 0))[0]
        axes_x = ax.transAxes.inverted().transform((display_x, 0))[0]
        ax.text(
            axes_x,
            -0.04,
            label,
            transform=ax.transAxes,
            ha="center",
            va="top",
            clip_on=False,
        )
    ax.xaxis.set_label_coords(0.5, -0.11)

    # title_sample = {
    #    "all": "default + newly announced",
    #    "default": "default",
    #    "new": "newly announced",
    # }[args.sample]
    # ax.set_title(
    #    f"TeVCat sources (sample: {title_sample}; projection: {args.projection})"
    # )
    # ax.legend(
    #    loc="upper right",
    #    ncol=1,
    #    frameon=False,
    # )
    legend = ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.21),
        ncol=4,
        frameon=False,
    )
    for category, handle in zip(plot_order, legend.legend_handles, strict=True):
        handle.set_alpha(1)
        handle.set_sizes([30])
        if category == "Others":
            handle.set_facecolors(CTAO_COLORS["light_gray"])
            handle.set_edgecolors("0.6")
            handle.set_linewidths([0.8])

    fig.savefig(args.output)
    plt.close(fig)
    if args.count_output is not None:
        args.count_output.write_text(
            rf"\newcommand{{\tevcatplotcount}}{{{len(coords)}}}" + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
