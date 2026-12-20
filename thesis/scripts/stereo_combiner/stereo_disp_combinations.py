import argparse
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pgf import PdfPages

from .stereo_combiner_illustration import stereo_disp_plot


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Create stereo DISP illustration plots for all 2-telescope "
            "combinations and store them in a PDF."
        )
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        help="Output PDF file name.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    output_path = Path(args.output)

    if output_path.suffix.lower() != ".pdf":
        output_path = output_path.with_suffix(".pdf")

    telescope_indices = [0, 1, 2, 3]
    two_tel_combinations = list(combinations(telescope_indices, 2))

    figures = []

    for combo in two_tel_combinations:
        fig = stereo_disp_plot(
            n=4,
            highlight=list(combo),
            hidden_telescopes=None,
            show_signs=True,
            show_geometric_mean=True,
            chosen_signs={0: 0, 1: 0, 2: 0, 3: 0},
            reference_signs={0: 0, 1: 0, 2: 0, 3: 0},
            show_reference_geometric_mean=False,
            show_source=True,
        )

        figures.append(fig)

    with PdfPages(output_path) as pdf:
        for fig in figures:
            pdf.savefig(fig)

    for fig in figures:
        plt.close(fig)


if __name__ == "__main__":
    main()
