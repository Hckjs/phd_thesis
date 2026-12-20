import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from matplotlib.backends.backend_pgf import PdfPages

from .eventdisplay import get_prod6_root_paths
from ..plotting import order_subarray_data, subarray_colors
from .sensitivity_plots import (
    plot_sensitivity,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Compare differential point-source sensitivities from "
            "ctapipe IRFTool benchmark files."
        )
    )

    parser.add_argument(
        "benchmark_files",
        nargs="+",
        type=Path,
        help=("ctapipe IRFTool benchmark FITS files containing the SENSITIVITY HDU."),
    )

    comparison = parser.add_mutually_exclusive_group(required=True)

    comparison.add_argument(
        "--subarrays",
        action="store_true",
        help=("Compare sensitivities from multiple subarray configurations."),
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
            "If omitted, labels are derived from the filenames."
        ),
    )
    parser.add_argument(
        "--resources",
        type=Path,
        required=True,
        help="Path to the resources directory from sandsnake_dpps.",
    )

    parser.add_argument(
        "--no-prod6",
        action="store_true",
        help="Do not add the PROD6 EventDisplay reference curves.",
    )

    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Output PDF.",
    )

    return parser.parse_args()


def derive_label(path):
    """
    Derive a compact legend label from a benchmark filename.
    """
    name = path.name

    for suffix in (
        ".fits.gz",
        ".fits",
    ):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break

    return name.replace("_", " ")


def get_labels(
    benchmark_files,
    labels,
):
    """
    Return user-provided labels or derive them from filenames.
    """
    if labels is None:
        return [derive_label(path) for path in benchmark_files]

    if len(labels) != len(benchmark_files):
        raise ValueError(
            "The number of --labels entries must match the number of benchmark files."
        )

    return labels


def main():
    args = parse_args()

    benchmark_files = args.benchmark_files
    prod6_roots = None
    if not args.no_prod6:
        prod6_roots = get_prod6_root_paths(
            args.resources,
            compare_azimuths=args.azimuths,
        )

    if args.azimuths and len(benchmark_files) != 2:
        raise ValueError("--azimuths requires exactly two benchmark files.")

    if args.subarrays and len(benchmark_files) < 2:
        raise ValueError("--subarrays requires at least two benchmark files.")

    labels = get_labels(
        benchmark_files,
        args.labels,
    )

    if args.subarrays:
        labels, benchmark_files = order_subarray_data(labels, benchmark_files)

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with PdfPages(args.output) as pdf:
        fig, _ = plot_sensitivity(
            benchmark_files,
            labels,
            args.resources,
            add_prod6=not args.no_prod6,
            prod6_roots=prod6_roots,
            azimuths=(0, 180) if args.azimuths else (180,),
            colors=subarray_colors(len(labels)) if args.subarrays else None,
        )

        pdf.savefig(
            fig,
        )

        plt.close(fig)


if __name__ == "__main__":
    main()
