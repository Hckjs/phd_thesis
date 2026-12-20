import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from ..plotting import FIGSIZE
from .redshift_distribution_plots import (
    plot_redshift_distribution,
    read_catalog,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Plot redshift distributions for 4LAC, 3FHL, and 4FHL, including "
            "the BLL and FSRQ samples used to construct empirical "
            "redshift priors."
        )
    )

    parser.add_argument(
        "--lac",
        type=Path,
        required=True,
        help="4LAC FITS catalog.",
    )

    parser.add_argument(
        "--fhl3",
        type=Path,
        required=True,
        help="3FHL FITS catalog.",
    )

    parser.add_argument(
        "--fhl4",
        type=Path,
        required=True,
        help="4FHL FITS catalog.",
    )

    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Output PDF.",
    )

    parser.add_argument(
        "--bins",
        type=int,
        default=30,
        help="Number of redshift bins. Default: 30.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    lac_table, lac_class_column, lac_redshift_column = read_catalog(args.lac)

    fhl3_table, fhl3_class_column, fhl3_redshift_column = read_catalog(args.fhl3)

    fhl4_table, fhl4_class_column, fhl4_redshift_column = read_catalog(args.fhl4)

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    catalogs = (
        (lac_table, lac_class_column, lac_redshift_column, "4LAC"),
        (fhl3_table, fhl3_class_column, fhl3_redshift_column, "3FHL"),
        (fhl4_table, fhl4_class_column, fhl4_redshift_column, "4FHL"),
    )
    width, height = FIGSIZE["flat"]
    fig, axes = plt.subplots(
        len(catalogs),
        1,
        sharex=True,
        figsize=(width, height * len(catalogs)),
    )
    for ax, (table, class_column, redshift_column, label) in zip(axes, catalogs):
        plot_redshift_distribution(
            table,
            class_column=class_column,
            redshift_column=redshift_column,
            catalog_label=label,
            bins=args.bins,
            ax=ax,
        )
        ax.tick_params(axis="x", which="both", bottom=True)

    axes[-1].set_xlim(0, max(ax.dataLim.xmax for ax in axes))
    fig.supxlabel("Redshift $z$")
    fig.supylabel("Number of sources")
    fig.savefig(args.output)
    plt.close(fig)


if __name__ == "__main__":
    main()
