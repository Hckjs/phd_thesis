import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pgf import PdfPages

from .stereo_combiner_illustration import stereo_disp_plot


def parse_args():
    parser = argparse.ArgumentParser(
        description="Create stereo DISP illustration plots and store them in a PDF."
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

    fig_wrong_sign = stereo_disp_plot(
        n=4,
        highlight=[0, 1, 2, 3],
        hidden_telescopes=[3],
        show_signs=True,
        show_geometric_mean=True,
        chosen_signs={0: 0, 1: 0, 2: 1},
        reference_signs={0: 0, 1: 0, 2: 0},
        show_reference_geometric_mean=False,
        show_source=True,
    )

    fig_correct_sign = stereo_disp_plot(
        n=4,
        highlight=[0, 1, 2, 3],
        hidden_telescopes=[3],
        show_signs=True,
        show_geometric_mean=True,
        chosen_signs={0: 0, 1: 0, 2: 0},
        reference_signs={0: 0, 1: 0, 2: 0},
        show_reference_geometric_mean=False,
        show_source=True,
    )

    with PdfPages(output_path) as pdf:
        pdf.savefig(fig_wrong_sign)
        pdf.savefig(fig_correct_sign)

    plt.close(fig_wrong_sign)
    plt.close(fig_correct_sign)


if __name__ == "__main__":
    main()
