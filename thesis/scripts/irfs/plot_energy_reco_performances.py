import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from matplotlib.backends.backend_pgf import PdfPages

from .energy_reco_performance_plots import (
    load_energy_irfs,
    plot_energy_bias,
    plot_energy_migration_matrices,
    plot_energy_resolution,
)
from .eventdisplay import get_prod6_root_paths
from ..plotting import order_subarray_data, subarray_colors


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Create energy-dispersion performance plots from ctapipe IrfTool IRF files."
        )
    )

    parser.add_argument(
        "irf_files",
        nargs="+",
        type=Path,
        help=("Input IRF FITS files containing an ENERGY DISPERSION HDU."),
    )

    comparison = parser.add_mutually_exclusive_group(
        required=True,
    )

    comparison.add_argument(
        "--subarrays",
        action="store_true",
        help=(
            "Compare energy reconstruction performances "
            "from multiple subarray configurations."
        ),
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
        "-o",
        "--output",
        type=Path,
        required=True,
        help=("Output PDF containing one figure per page."),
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


def get_labels(
    irf_files,
    labels,
):
    if labels is not None:
        if len(labels) != len(irf_files):
            raise ValueError(
                "--labels must contain exactly one label for each input IRF file."
            )

        return labels

    return [
        path.name.removesuffix(".fits.gz").removesuffix(".fits") for path in irf_files
    ]


def main():
    args = parse_args()
    prod6_roots = get_prod6_root_paths(args.resources, compare_azimuths=args.azimuths)

    if args.azimuths and len(args.irf_files) != 2:
        raise ValueError("--azimuths requires exactly two IRF files.")

    labels = get_labels(
        irf_files=args.irf_files,
        labels=args.labels,
    )

    if args.subarrays:
        labels, args.irf_files = order_subarray_data(labels, args.irf_files)

    results = load_energy_irfs(
        irf_files=args.irf_files,
        labels=labels,
    )
    colors = subarray_colors(len(results)) if args.subarrays else None

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with PdfPages(args.output) as pdf:
        fig, _ = plot_energy_migration_matrices(
            results,
            subarrays=args.subarrays,
        )
        pdf.savefig(fig)
        plt.close(fig)

        fig, _ = plot_energy_bias(
            results,
            prod6_roots=prod6_roots,
            azimuths=(0, 180) if args.azimuths else (180,),
            colors=colors,
        )
        pdf.savefig(fig)
        plt.close(fig)

        fig, _ = plot_energy_resolution(
            results,
            prod6_roots=prod6_roots,
            azimuths=(0, 180) if args.azimuths else (180,),
            colors=colors,
        )
        pdf.savefig(fig)
        plt.close(fig)


if __name__ == "__main__":
    main()
