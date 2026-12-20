import argparse
from pathlib import Path

import astropy.units as u

import matplotlib.pyplot as plt
import numpy as np

from matplotlib.backends.backend_pgf import PdfPages

from ctapipe.io import TableLoader
from ctapipe.reco import EnergyRegressor

from .rf_energy_plots import (
    plot_energy_bias,
    plot_energy_feature_importance,
    plot_energy_migration_matrix,
    plot_energy_resolution,
    compute_energy_bias_resolution,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Create mono energy-regression performance plots from "
            "reconstructed point-like gamma-ray simulations."
        )
    )

    parser.add_argument(
        "--gamma-file",
        type=Path,
        help="Point-like gamma-ray ctapipe DL2 HDF5 file.",
    )
    parser.add_argument(
        "--energy-regressor",
        type=Path,
        help="Pickled ctapipe EnergyRegressor.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Output PDF containing one figure per page.",
    )
    parser.add_argument(
        "--energy-min",
        type=float,
        default=None,
        help="Minimum true energy in TeV. Default: determined from the data.",
    )
    parser.add_argument(
        "--energy-max",
        type=float,
        default=None,
        help="Maximum true energy in TeV. Default: determined from the data.",
    )
    parser.add_argument(
        "--bins-per-decade",
        type=int,
        default=5,
        help=(
            "Number of logarithmic energy bins per decade "
            "used for all energy performance plots. Default: 5."
        ),
    )
    parser.add_argument(
        "--min-events",
        type=int,
        default=20,
        help=(
            "Minimum number of events per true-energy bin for "
            "bias and resolution. Default: 20."
        ),
    )

    return parser.parse_args()


def get_energy_bins(
    events,
    energy_min,
    energy_max,
    bins_per_decade,
):
    """Create logarithmic energy bins with a fixed number of bins per decade."""
    true_energy = u.Quantity(events["true_energy"]).to_value(u.TeV)

    valid = np.isfinite(true_energy) & (true_energy > 0)
    true_energy = true_energy[valid]

    if len(true_energy) == 0:
        raise ValueError("No finite positive true energies found.")

    if energy_min is None:
        energy_min = true_energy.min()

    if energy_max is None:
        energy_max = true_energy.max()

    if energy_min <= 0:
        raise ValueError("energy_min must be larger than zero.")

    if energy_max <= energy_min:
        raise ValueError("energy_max must be larger than energy_min.")

    if bins_per_decade <= 0:
        raise ValueError("bins_per_decade must be larger than zero.")

    step = 1 / bins_per_decade

    log_min = np.log10(energy_min)
    log_max = np.log10(energy_max)

    log_edges = np.arange(
        log_min,
        log_max + step,
        step,
    )

    return 10**log_edges * u.TeV


def load_data(gamma_file, energy_regressor_file):
    """
    Load the reconstructed telescope events and the trained energy regressor.
    """
    with TableLoader(gamma_file) as loader:
        energy_regressor = EnergyRegressor.read(
            energy_regressor_file,
            subarray=loader.subarray,
        )

        events = loader.read_telescope_events(
            dl1_images=False,
            dl1_parameters=False,
            dl1_muons=False,
            dl2=True,
            simulated=True,
            true_images=False,
            true_parameters=False,
            instrument=False,
            observation_info=False,
            pointing=False,
        )

    return events, energy_regressor


def main():
    args = parse_args()

    events, energy_regressor = load_data(
        args.gamma_file,
        args.energy_regressor,
    )

    reco_energy_column = f"{energy_regressor.prefix}_tel_energy"
    valid_column = f"{energy_regressor.prefix}_tel_is_valid"

    required_columns = {
        "tel_id",
        "true_energy",
        reco_energy_column,
    }

    missing = required_columns - set(events.colnames)

    if missing:
        raise ValueError(
            "Required columns are missing from the input file: "
            + ", ".join(sorted(missing))
        )

    # Restrict the analysis to valid telescope-wise mono reconstructions.
    if valid_column in events.colnames:
        valid = np.asarray(events[valid_column], dtype=bool)
        events = events[valid]

    if len(events) == 0:
        raise ValueError("No valid mono energy reconstructions found.")

    energy_bins = get_energy_bins(
        events,
        energy_min=args.energy_min,
        energy_max=args.energy_max,
        bins_per_decade=args.bins_per_decade,
    )

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with PdfPages(args.output) as pdf:
        # Energy migration matrix
        ax = plot_energy_migration_matrix(
            events,
            reco_energy_column=reco_energy_column,
            energy_bins=energy_bins,
        )
        fig = ax.figure
        pdf.savefig(fig)
        plt.close(fig)

        bias_resolution = compute_energy_bias_resolution(
            events,
            energy_regressor,
            reco_energy_column=reco_energy_column,
            energy_bins=energy_bins,
            min_events=args.min_events,
        )
        # Energy bias
        fig, _ = plot_energy_bias(bias_resolution)
        pdf.savefig(fig)
        plt.close(fig)

        # Energy resolution
        fig, _ = plot_energy_resolution(bias_resolution)
        pdf.savefig(fig)
        plt.close(fig)

        # Feature importance
        feature_importance_figures = plot_energy_feature_importance(
            energy_regressor,
            max_features=7,
        )

        for telescope_type in ("LST", "MST"):
            if telescope_type not in feature_importance_figures:
                continue

            fig, _ = feature_importance_figures[telescope_type]
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    main()
