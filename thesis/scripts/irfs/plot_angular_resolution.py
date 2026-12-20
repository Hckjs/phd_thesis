import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pgf import PdfPages

from .angular_resolution_plots import (
    plot_azimuth_comparison,
    plot_subarray_comparison,
)
from .eventdisplay import get_prod6_root_paths
from ..plotting import order_subarray_data


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Compare angular-resolution benchmarks produced by the ctapipe IRFTool."
        )
    )

    parser.add_argument(
        "benchmark_files",
        nargs="+",
        type=Path,
        help=("IRFTool benchmark FITS files to compare."),
    )

    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help=("Output PDF containing the angular-resolution comparison."),
    )

    comparison = parser.add_mutually_exclusive_group(
        required=True,
    )

    comparison.add_argument(
        "--subarrays",
        action="store_true",
        help=("Compare angular resolution from multiple subarray configurations."),
    )

    comparison.add_argument(
        "--azimuths",
        action="store_true",
        help=("Compare exactly two benchmark files for north/south pointing."),
    )

    parser.add_argument(
        "--labels",
        nargs="+",
        help=(
            "Legend labels in the same order as the input files. "
            "For --azimuths, the default labels are "
            "'North pointing' and 'South pointing'. "
            "For --subarrays, labels are derived from the filenames "
            "if omitted."
        ),
    )

    parser.add_argument(
        "--containment",
        type=int,
        default=68,
        help=(
            "Containment fraction to plot. The corresponding benchmark "
            "column ANGULAR_RESOLUTION_<containment> must exist. "
            "Default: 68."
        ),
    )

    parser.add_argument(
        "--y-max",
        type=float,
        default=None,
        help=("Upper y-axis limit in degrees. Default: 0.3."),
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


def derive_label(path):
    """
    Derive a simple legend label from an input filename.
    """
    name = path.name

    for suffix in (
        ".fits.gz",
        ".fits",
        ".gz",
    ):
        if name.endswith(suffix):
            name = name.removesuffix(suffix)
            break

    return name


def get_labels(args):
    """
    Resolve legend labels for the selected comparison mode.
    """
    n_files = len(args.benchmark_files)

    if args.labels is not None:
        if len(args.labels) != n_files:
            raise ValueError(
                "The number of labels must match the number of benchmark files."
            )

        return args.labels

    if args.azimuths:
        return [
            "North pointing",
            "South pointing",
        ]

    return [derive_label(path) for path in args.benchmark_files]


def main():
    args = parse_args()
    prod6_roots = get_prod6_root_paths(args.resources, compare_azimuths=args.azimuths)

    if args.azimuths and len(args.benchmark_files) != 2:
        raise ValueError(
            "--azimuths requires exactly two benchmark files: "
            "north pointing first, south pointing second."
        )

    labels = get_labels(args)

    if args.subarrays:
        labels, args.benchmark_files = order_subarray_data(labels, args.benchmark_files)

    if args.azimuths:
        fig, _ = plot_azimuth_comparison(
            benchmark_files=args.benchmark_files,
            labels=labels,
            containment=args.containment,
            y_max=args.y_max,
            prod6_roots=prod6_roots,
            azimuths=(0, 180) if args.azimuths else (180,),
        )

    else:
        fig, _ = plot_subarray_comparison(
            benchmark_files=args.benchmark_files,
            labels=labels,
            containment=args.containment,
            y_max=args.y_max,
            prod6_roots=prod6_roots,
            azimuths=(0, 180) if args.azimuths else (180,),
        )

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with PdfPages(args.output) as pdf:
        pdf.savefig(fig)

    plt.close(fig)


if __name__ == "__main__":
    main()
