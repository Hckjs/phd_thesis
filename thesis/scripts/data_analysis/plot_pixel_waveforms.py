#!/usr/bin/env python3
"""Plot illustrative R0, R1, and DL0 pixel waveforms.

Outputs
-------
- A three-page, vector PDF (one data level per page).

The deterministic illustrative waveforms are not measurements or
digitizations of the reference figure.

Examples
--------
python -m scripts.data_analysis.plot_pixel_waveforms --output waveforms_3pages.pdf
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from ..plotting import CTAO_COLORS, FIGSIZE



def asymmetric_pulse(
    t: np.ndarray, peak: float, amplitude: float, rise: float, decay: float
) -> np.ndarray:
    """Fast Gaussian-like rising edge with an exponential tail."""
    before = np.exp(-0.5 * (np.minimum(t - peak, 0.0) / rise) ** 2)
    after = np.exp(-np.maximum(t - peak, 0.0) / decay)
    return amplitude * before * after


def illustrative_data() -> dict[str, np.ndarray]:
    """Deterministic synthetic waveforms roughly matching the visual example."""
    rng = np.random.default_rng(31442)
    t = np.arange(0.0, 96.0, 0.5)

    # Calibrated R1 waveforms; the pixels have distinct pulse times and amplitudes.
    r1_42 = asymmetric_pulse(
        t, peak=27.0, amplitude=0.61, rise=2.2, decay=8.2
    ) + rng.normal(0, 0.012, len(t))
    r1_314 = asymmetric_pulse(
        t, peak=32.5, amplitude=1.05, rise=1.55, decay=7.6
    ) + rng.normal(0, 0.012, len(t))

    # Illustrative R0: electronics baseline and increased uncalibrated fluctuations.
    # Deliberately not a mathematical calibration model.
    r0_42 = (
        0.10
        + asymmetric_pulse(t, peak=27.0, amplitude=0.63, rise=2.4, decay=16.0)
        + 0.045 * np.sin(0.28 * t)
        + rng.normal(0, 0.022, len(t))
    )
    r0_314 = (
        0.085
        + asymmetric_pulse(t, peak=32.5, amplitude=1.15, rise=1.7, decay=11.5)
        + 0.060 * np.sin(0.31 * t + 1.0)
        + rng.normal(0, 0.042, len(t))
    )

    # DL0 keeps only the selected, calibrated waveform as in the reference.
    return {
        "sample": t,
        "r0_pixel42": r0_42,
        "r0_pixel314": r0_314,
        "r1_pixel42": r1_42,
        "r1_pixel314": r1_314,
        "dl0_pixel314": r1_314.copy(),
    }


def plot_panel(
    sample: np.ndarray,
    pixel42: np.ndarray | None,
    pixel314: np.ndarray,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=FIGSIZE["compact"])

    # Reserve space for axis labels in the small thesis panels.
    fig.subplots_adjust(left=0.13, right=0.99, bottom=0.22, top=0.955)

    if pixel42 is not None:
        ax.plot(
            sample,
            pixel42,
            color=CTAO_COLORS["interstellar_indigo"],
            linewidth=0.85,
            label="Pixel 42",
            solid_capstyle="round",
        )
    ax.plot(
        sample,
        pixel314,
        color=CTAO_COLORS["cherenkov_cyan"],
        linewidth=0.85,
        label="Pixel 314",
        solid_capstyle="round",
    )

    ax.set_xlim(sample[0], sample[-1])
    y = pixel314 if pixel42 is None else np.concatenate([pixel42, pixel314])
    y_min, y_max = float(y.min()), float(y.max())
    span = max(y_max - y_min, 1e-12)
    ax.set_ylim(y_min - 0.035 * span, y_max + 0.085 * span)

    # The surrounding TikZ figure provides R0/R1/DL0 badges and process labels.
    # Keep axis numbers hidden for the schematic waveforms.
    ax.set_xlabel("Time", fontsize=32)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(CTAO_COLORS["cherenkov_blue"])
    ax.spines["bottom"].set_color(CTAO_COLORS["cherenkov_blue"])

    ax.legend(
        fontsize=28,
        loc="upper right",
        bbox_to_anchor=(0.99, 0.995),
        borderaxespad=0.0,
        frameon=False,
        labelcolor=CTAO_COLORS["cherenkov_blue"],
        handlelength=1.45,
        handletextpad=0.45,
        labelspacing=0.10,
    )
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("waveforms_3pages.pdf"),
        help="Three-page PDF (default: waveforms_3pages.pdf)",
    )
    args = parser.parse_args()

    data = illustrative_data()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    panels = (
        (data["r0_pixel42"], data["r0_pixel314"]),
        (data["r1_pixel42"], data["r1_pixel314"]),
        (None, data["dl0_pixel314"]),
    )

    with PdfPages(args.output) as pdf:
        for pix42, pix314 in panels:
            fig = plot_panel(data["sample"], pix42, pix314)
            pdf.savefig(fig)
            plt.close(fig)

    print(f"Three-page PDF: {args.output}")
    print("NOTE: Curves are synthetic examples, not observational data.")


if __name__ == "__main__":
    main()
