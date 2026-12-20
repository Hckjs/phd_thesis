import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from matplotlib.backends.backend_pgf import PdfPages

from .background_rate_plots import (
    plot_background_rate,
    read_background_rate,
)
from .eventdisplay import get_prod6_root_paths
from ..plotting import order_subarray_data, subarray_colors


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Create residual-background performance plots from IRF files "
            "produced by ctapipe's IRFTool."
        )
    )

    parser.add_argument(
        "irf_files",
        nargs="+",
        type=Path,
        help="IRF FITS files containing a BACKGROUND HDU.",
    )

    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Output PDF containing the background comparison.",
    )

    comparison = parser.add_mutually_exclusive_group(required=True)

    comparison.add_argument(
        "--subarrays",
        action="store_true",
        help="Compare background rates from multiple subarray configurations.",
    )

    comparison.add_argument(
        "--azimuths",
        action="store_true",
        help="Compare exactly two IRF files for north/south pointing.",
    )

    parser.add_argument(
        "--labels",
        nargs="+",
        help=(
            "Legend labels in the same order as the input files. "
            "If omitted, labels are derived from the filenames."
        ),
    )
    parser.add_argument(
        "--resources",
        type=Path,
        help=(
            "Resources directory. If supplied, the mode-appropriate PROD6 "
            "EventDisplay references are added."
        ),
    )

    return parser.parse_args()


def infer_label(irf_file):
    """
    Derive a simple label from an IRF filename.
    """
    name = irf_file.name

    if name.endswith(".fits.gz"):
        name = name[:-8]
    elif name.endswith(".fits"):
        name = name[:-5]

    return name


def get_labels(irf_files, labels):
    if labels is not None:
        if len(labels) != len(irf_files):
            raise ValueError(
                "The number of --labels must match the number of input files."
            )

        return labels

    return [infer_label(irf_file) for irf_file in irf_files]


def main():
    args = parse_args()
    prod6_roots = get_prod6_root_paths(args.resources, compare_azimuths=args.azimuths)

    if args.azimuths and len(args.irf_files) != 2:
        raise ValueError("--azimuths requires exactly two IRF files.")

    if args.subarrays and len(args.irf_files) < 2:
        raise ValueError("--subarrays requires at least two IRF files.")

    labels = get_labels(args.irf_files, args.labels)

    if args.subarrays:
        labels, args.irf_files = order_subarray_data(labels, args.irf_files)

    results = [read_background_rate(irf_file) for irf_file in args.irf_files]

    args.output.parent.mkdir(parents=True, exist_ok=True)

    with PdfPages(args.output) as pdf:
        fig, _ = plot_background_rate(
            results,
            labels=labels,
            prod6_roots=prod6_roots,
            azimuths=(0, 180) if args.azimuths else (180,),
            colors=subarray_colors(len(labels)) if args.subarrays else None,
        )
        pdf.savefig(fig)
        plt.close(fig)


if __name__ == "__main__":
    main()
