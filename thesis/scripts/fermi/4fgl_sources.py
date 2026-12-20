#!/usr/bin/env python3
"""
Plot all sources of a Fermi-LAT 4FGL(-DR4) FITS catalog in an all-sky projection
(Galactic coordinates), highlighting the 4 most frequent source classes and
grouping all remaining classes into "other".

Usage:
  python 4fgl_sources.py /path/to/fermi_4fgl_dr4.fit /path/to/output.pdf

"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

import matplotlib.pyplot as plt

from scripts.skymaps import (
    SKYMAP_PROJECTIONS,
    create_galactic_skymap,
    galactic_to_skymap_coordinates,
)
from scripts.plotting import CTAO_COLORS

from astropy.table import Table
from astropy.coordinates import SkyCoord
import astropy.units as u


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Plot a Fermi-LAT 4FGL FITS catalog in an all-sky projection."
    )
    p.add_argument(
        "--projection",
        choices=SKYMAP_PROJECTIONS,
        default="hammer",
        help='Sky projection for plotting: "mollweide" or "hammer".',
    )
    p.add_argument(
        "--catalog",
        type=Path,
        help="Path to the 4FGL FITS catalog file (e.g. gll_psc_v35.fit).",
    )
    p.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Output PDF path (parent directories will be created).",
    )
    p.add_argument(
        "--k",
        type=int,
        default=4,
        help="Number of most frequent classes to highlight (default: 4).",
    )
    return p.parse_args()


def ensure_parent_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def read_table(fits_path: Path) -> Table:
    if not fits_path.exists():
        raise FileNotFoundError(f"Catalog FITS not found: {fits_path}")
    return Table.read(str(fits_path))


def pick_lon_lat_columns(tab: Table) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return (l_deg, b_deg) in Galactic coordinates.
    Tries GLON/GLAT, otherwise converts from RA/DEC.
    """
    cols = {c.upper(): c for c in tab.colnames}

    if "GLON" in cols and "GLAT" in cols:
        l = np.asarray(tab[cols["GLON"]], dtype=float)
        b = np.asarray(tab[cols["GLAT"]], dtype=float)
        return l, b

    ra_key = None
    dec_key = None
    for cand in ["RAJ2000", "RA", "RAJ2000_DEG"]:
        if cand in cols:
            ra_key = cols[cand]
            break
    for cand in ["DEJ2000", "DEC", "DEJ2000_DEG"]:
        if cand in cols:
            dec_key = cols[cand]
            break

    if ra_key is None or dec_key is None:
        raise KeyError(
            "Could not find GLON/GLAT or suitable RA/DEC columns in the FITS table."
        )

    ra = np.asarray(tab[ra_key], dtype=float)
    dec = np.asarray(tab[dec_key], dtype=float)
    sc = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs").galactic
    return sc.l.deg, sc.b.deg


def get_class1(tab: Table) -> np.ndarray:
    """
    Get normalized class labels from CLASS1 (lowercase, stripped).
    Missing/blank values become 'unid'.
    """
    cols = {c.upper(): c for c in tab.colnames}
    if "CLASS1" not in cols:
        raise KeyError("FITS table does not contain CLASS1 column.")

    raw = tab[cols["CLASS1"]]
    out = []
    for v in raw:
        if v is None:
            s = ""
        elif isinstance(v, (bytes, np.bytes_)):
            s = v.decode("utf-8", errors="ignore")
        else:
            s = str(v)
        s = s.strip()
        if not s or s.lower() in {"nan", "none"}:
            s = "unid"
        out.append(s.lower())
    return np.asarray(out, dtype=object)


def top_k_classes(labels: np.ndarray, k: int) -> Tuple[np.ndarray, Dict[str, int]]:
    counts: Dict[str, int] = {}
    for s in labels:
        ss = str(s)
        counts[ss] = counts.get(ss, 0) + 1
    ordered = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
    top = [c for c, _ in ordered[:k]]
    return np.asarray(top, dtype=object), counts


def plot_skymap(
    l_deg: np.ndarray,
    b_deg: np.ndarray,
    classes: np.ndarray,
    out_pdf: Path,
    k: int,
    projection: str,
) -> None:
    topk, counts = top_k_classes(classes, k=k)
    top_set = set(map(str, topk.tolist()))

    lon, lat = galactic_to_skymap_coordinates(l_deg, b_deg)

    fig, ax = create_galactic_skymap(projection=projection)

    unclassified = {"--", "unid"}
    groups = (
        [g for g in topk.tolist() if str(g) in unclassified]
        + ["other"]
        + [g for g in topk.tolist() if str(g) not in unclassified]
    )
    styles = {
        "unclassified": {"color": "0.5", "s": 2, "alpha": 0.25},
        "other": {"color": "#B85C32", "s": 3, "alpha": 0.4},
        "bcu": {"color": CTAO_COLORS["cosmic_azure"], "s": 4, "alpha": 0.75},
        "bll": {
            "color": CTAO_COLORS["cherenkov_cyan"],
            "s": 4,
            "alpha": 0.75,
        },
        "fsrq": {
            "color": CTAO_COLORS["interstellar_indigo"],
            "s": 4,
            "alpha": 0.75,
        },
    }
    display_names = {
        "unclassified": "Unclassified",
        "other": "Other",
        "bcu": "BCU",
        "bll": "BL Lac",
        "fsrq": "FSRQ",
    }

    for g in groups:
        if g == "other":
            m = np.array([str(x) not in top_set for x in classes], dtype=bool)
            style_key = "other"
        else:
            m = np.array([str(x) == str(g) for x in classes], dtype=bool)
            style_key = "unclassified" if str(g) in unclassified else str(g)

        if m.sum() == 0:
            continue

        style = styles.get(
            style_key,
            {"color": CTAO_COLORS["cherenkov_blue"], "s": 4, "alpha": 0.75},
        )
        ax.scatter(
            lon[m],
            lat[m],
            linewidths=0,
            label=f"{display_names.get(style_key, str(g))} ({int(m.sum())})",
            **style,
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

    # ax.set_title(
    #    "Fermi-LAT 4FGL sources (Galactic coordinates) — Hammer projection", pad=14
    # )
    # ax.legend(
    #    loc="upper right",
    #    ncol=1,
    #    frameon=False,
    # )
    legend = ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.21),
        ncol=3,
        frameon=False,
    )
    for handle in legend.legend_handles:
        handle.set_alpha(1)
        handle.set_sizes([20])
    fig.savefig(out_pdf)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    cat_path = args.catalog.expanduser().resolve()
    out_pdf = args.output.expanduser().resolve()

    ensure_parent_dir(out_pdf)

    tab = read_table(cat_path)
    l_deg, b_deg = pick_lon_lat_columns(tab)
    classes = get_class1(tab)

    plot_skymap(
        l_deg=l_deg,
        b_deg=b_deg,
        classes=classes,
        out_pdf=out_pdf,
        k=args.k,
        projection=args.projection,
    )


if __name__ == "__main__":
    main()
