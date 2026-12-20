import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from ..plotting import CTAO_COLORS, FIGSIZE



def parse_args():
    parser = argparse.ArgumentParser(
        description="Create a DL0 waveform plot and save it to the given output path."
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Ensure output directory exists
    args.output.parent.mkdir(parents=True, exist_ok=True)

    # Sample positions
    samples = np.arange(30)

    # Waveform values tuned to visually match the uploaded figure
    waveform = np.array(
        [
            -0.1,
            -0.1,
            -0.05,
            -0.1,
            0.0,
            0.1,
            0.2,
            0.6,
            3.2,
            18.5,
            56.0,
            107.0,
            127.5,
            102.0,
            67.0,
            44.5,
            30.5,
            22.0,
            14.0,
            9.5,
            6.0,
            3.2,
            1.5,
            0.7,
            0.2,
            0.1,
            0.0,
            0.01,
            0.0,
            -0.1,
        ]
    )

    # Plot parameters
    pedestal = 0.0
    peak_index = 12.5
    window_start = 9.5
    window_end = 16.5
    window_height = 130

    fig, ax = plt.subplots(figsize=FIGSIZE["default"])

    # Integration window as finite-height rectangle
    integration_patch = Rectangle(
        (window_start, 0),
        window_end - window_start,
        window_height,
        facecolor=CTAO_COLORS["cherenkov_cyan"],
        edgecolor=CTAO_COLORS["cherenkov_cyan"],
        alpha=0.25,
        label="Integration window",
        zorder=1,
    )
    ax.add_patch(integration_patch)

    # Pedestal and peak marker
    pedestal_line = ax.axhline(
        pedestal,
        color="black",
        linestyle="--",
        linewidth=2.2,
        label="Pedestal",
        zorder=3,
    )

    peak_line = ax.axvline(
        peak_index,
        color="red",
        linestyle="--",
        linewidth=2.2,
        label="Peak index",
        zorder=3,
    )

    # Waveform
    (waveform_line,) = ax.step(
        samples,
        waveform,
        where="mid",
        color=CTAO_COLORS["cosmic_azure"],
        linewidth=2.4,
        label="Waveform",
        zorder=4,
    )

    # Axes styling
    ax.set_xlabel("Sample Number")
    ax.set_ylabel("Charge [a.u.]")

    ax.set_xlim(-0.5, 30.5)
    ax.set_ylim(-5, 140)
    ax.set_xticks(np.arange(0, 31, 5))
    ax.set_yticks(np.arange(0, 141, 20))

    ax.grid(True, alpha=0.3)

    # Match legend order from the image
    handles = [pedestal_line, peak_line, waveform_line, integration_patch]
    labels = ["Pedestal", "Peak index", "Waveform", "Integration window"]
    ax.legend(
        handles, labels, loc="upper right", frameon=True, fancybox=True, framealpha=0.95
    )

    plt.savefig(args.output)
    plt.close(fig)


if __name__ == "__main__":
    main()
