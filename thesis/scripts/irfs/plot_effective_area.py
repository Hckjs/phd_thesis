import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from matplotlib.backends.backend_pgf import PdfPages

from .effective_area_plots import plot_effective_area
from .eventdisplay import get_prod6_root_paths
from ..plotting import order_subarray_data, subarray_colors


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Compare effective areas from ctapipe IrfTool output files "
            "for different subarray configurations or azimuth pointings."
        )
    )

    parser.add_argument(
        "irf_files",
        nargs="+",
        type=Path,
        help="IRF FITS files to compare.",
    )

    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Output PDF.",
    )

    comparison = parser.add_mutually_exclusive_group(required=True)

    comparison.add_argument(
        "--subarrays",
        action="store_true",
        help="Compare effective areas from multiple subarray configurations.",
    )

    comparison.add_argument(
        "--azimuths",
        action="store_true",
        help=("Compare exactly two IRF files for north/south pointing."),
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


def validate_args(args):
    if args.subarrays and len(args.irf_files) < 2:
        raise ValueError("--subarrays requires at least two IRF files.")

    if args.azimuths and len(args.irf_files) != 2:
        raise ValueError("--azimuths requires exactly two IRF files.")

    if args.labels is not None:
        if len(args.labels) != len(args.irf_files):
            raise ValueError(
                "The number of --labels must match the number of input IRF files."
            )

        if len(set(args.labels)) != len(args.labels):
            raise ValueError("Labels must be unique.")


def get_file_label(path):
    """
    Derive a plot label from an IRF filename.
    """
    name = path.name

    if name.endswith(".fits.gz"):
        return name.removesuffix(".fits.gz")

    if name.endswith(".fits"):
        return name.removesuffix(".fits")

    return path.stem


def get_irf_files(args):
    """
    Map plot labels to IRF files.
    """
    if args.labels is None:
        labels = [get_file_label(path) for path in args.irf_files]
    else:
        labels = args.labels

    if args.subarrays:
        labels, args.irf_files = order_subarray_data(labels, args.irf_files)

    return dict(
        zip(
            labels,
            args.irf_files,
            strict=True,
        )
    )


def main():
    args = parse_args()
    validate_args(args)
    prod6_roots = get_prod6_root_paths(args.resources, compare_azimuths=args.azimuths)

    irf_files = get_irf_files(args)

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig, _ = plot_effective_area(
        irf_files,
        prod6_roots=prod6_roots,
        azimuths=(0, 180) if args.azimuths else (180,),
        colors=subarray_colors(len(irf_files)) if args.subarrays else None,
    )

    with PdfPages(args.output) as pdf:
        pdf.savefig(
            fig,
        )

    plt.close(fig)


if __name__ == "__main__":
    main()
