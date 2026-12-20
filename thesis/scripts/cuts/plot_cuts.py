import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pgf import PdfPages

from .cuts_plots import (
    plot_gammaness_cuts,
    plot_multiplicity_cuts,
    plot_theta_cuts,
    read_cuts,
)
from ..plotting import order_subarray_data, subarray_colors


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot optimized ctapipe event-selection cuts and store the "
            "figures in a multi-page PDF."
        )
    )

    parser.add_argument(
        "cuts",
        nargs="+",
        type=Path,
        help="Input cuts.fits or cuts.fits.gz files.",
    )

    comparison = parser.add_mutually_exclusive_group(required=True)
    comparison.add_argument(
        "--subarrays",
        action="store_true",
        help="Compare cuts from multiple subarray configurations.",
    )
    comparison.add_argument(
        "--azimuths",
        action="store_true",
        help="Compare exactly two cuts files for north/south pointing.",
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
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Output PDF file.",
    )

    return parser.parse_args()


def default_label(path: Path) -> str:
    name = path.name
    for suffix in (".fits.gz", ".fits"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return path.stem


def validate_args(args: argparse.Namespace) -> list[str]:
    if args.subarrays and len(args.cuts) < 2:
        raise ValueError("--subarrays requires at least two cuts files")

    if args.azimuths and len(args.cuts) != 2:
        raise ValueError("--azimuths requires exactly two cuts files")

    if args.labels is None:
        return [default_label(path) for path in args.cuts]

    if len(args.labels) != len(args.cuts):
        raise ValueError(
            "The number of --labels must match the number of input cuts files"
        )

    return args.labels


def main() -> None:
    args = parse_args()
    labels = validate_args(args)

    if args.subarrays:
        labels, args.cuts = order_subarray_data(labels, args.cuts)

    cuts = [read_cuts(path) for path in args.cuts]
    colors = subarray_colors(len(cuts)) if args.subarrays else None

    args.output.parent.mkdir(parents=True, exist_ok=True)

    plot_functions = (
        plot_multiplicity_cuts,
        plot_theta_cuts,
        plot_gammaness_cuts,
    )

    with PdfPages(args.output) as pdf:
        for plot_function in plot_functions:
            fig = plot_function(cuts, labels, colors=colors)
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    main()
