import argparse
from pathlib import Path

import astropy.units as u

import matplotlib.pyplot as plt
import numpy as np

from matplotlib.backends.backend_pgf import PdfPages

from ctapipe.io import TableLoader
from ctapipe.reco import DispReconstructor
from ctapipe.reco.disp import compute_true_disp

from ..reco_fov_plots import DEFAULT_FOV_BINS, DEFAULT_FOV_RANGE

from .rf_disp_plots import (
    compute_disp_performance,
    plot_disp_feature_importance,
    plot_disp_performance,
    plot_reco_fov,
    plot_theta2,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Create telescope-wise mono DISP-reconstruction performance plots "
            "from reconstructed point-like gamma-ray simulations."
        )
    )

    parser.add_argument(
        "--gamma-file",
        type=Path,
        required=True,
        help="Point-like gamma-ray ctapipe DL2 HDF5 file.",
    )
    parser.add_argument(
        "--disp-reconstructor",
        type=Path,
        required=True,
        help="Pickled ctapipe DispReconstructor.",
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
            "Number of logarithmic energy bins per decade used for the "
            "SIGN-accuracy and DISP-R2 plot. Default: 5."
        ),
    )
    parser.add_argument(
        "--min-events",
        type=int,
        default=50,
        help=(
            "Minimum number of events per telescope family and true-energy "
            "bin for SIGN accuracy and DISP R2. Default: 20."
        ),
    )
    parser.add_argument(
        "--project-disp",
        action="store_true",
        help=(
            "Compute the true DISP norm after projecting the true source "
            "position onto the reconstructed Hillas axis. The default is "
            "False, matching ctapipe-train-disp-reconstructor."
        ),
    )
    parser.add_argument(
        "--theta2-max",
        type=float,
        default=1.0,
        help="Maximum theta^2 shown in deg^2. Default: 1.0.",
    )
    parser.add_argument(
        "--theta2-bins",
        type=int,
        default=40,
        help="Number of theta^2 bins. Default: 50.",
    )
    parser.add_argument(
        "--fov-range",
        type=float,
        default=DEFAULT_FOV_RANGE,
        help=(
            "Half-width of the reconstructed FoV maps around the true "
            f"point-source position in degrees. Default: {DEFAULT_FOV_RANGE}."
        ),
    )
    parser.add_argument(
        "--fov-bins",
        type=int,
        default=DEFAULT_FOV_BINS,
        help=f"Number of bins per FoV axis. Default: {DEFAULT_FOV_BINS}.",
    )
    parser.add_argument(
        "--max-features",
        type=int,
        default=7,
        help="Maximum number of features shown per importance plot. Default: 7.",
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


def load_data(gamma_file, disp_reconstructor_file):
    """
    Load reconstructed telescope events and the trained DISP reconstructor.
    """
    with TableLoader(gamma_file) as loader:
        disp_reconstructor = DispReconstructor.read(
            disp_reconstructor_file,
            subarray=loader.subarray,
        )

        events = loader.read_telescope_events(
            dl1_images=False,
            dl1_parameters=True,
            dl1_muons=False,
            dl2=True,
            simulated=True,
            true_images=False,
            true_parameters=False,
            instrument=False,
            observation_info=False,
            pointing=True,
        )

    return events, disp_reconstructor


def main():
    args = parse_args()

    events, disp_reconstructor = load_data(
        args.gamma_file,
        args.disp_reconstructor,
    )

    prefix = disp_reconstructor.prefix

    reco_disp_column = f"{prefix}_tel_parameter"
    sign_score_column = f"{prefix}_tel_sign_score"
    reco_alt_column = f"{prefix}_tel_alt"
    reco_az_column = f"{prefix}_tel_az"
    valid_column = f"{prefix}_tel_is_valid"

    required_columns = {
        "tel_id",
        "true_energy",
        "true_alt",
        "true_az",
        "hillas_fov_lon",
        "hillas_fov_lat",
        "hillas_psi",
        reco_disp_column,
        sign_score_column,
        reco_alt_column,
        reco_az_column,
    }

    missing = required_columns - set(events.colnames)

    if missing:
        raise ValueError(
            "Required columns are missing from the input file: "
            + ", ".join(sorted(missing))
        )

    # Restrict all plots to valid telescope-wise mono DISP predictions.
    if valid_column in events.colnames:
        valid = np.asarray(events[valid_column], dtype=bool)
        events = events[valid]

    if len(events) == 0:
        raise ValueError("No valid mono DISP reconstructions found.")

    # Recreate the training target from the MC truth information.
    events["true_disp"] = compute_true_disp(
        events,
        project_disp=args.project_disp,
    )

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
        # SIGN accuracy and |DISP| R^2 versus true energy.
        performance = compute_disp_performance(
            events,
            disp_reconstructor,
            reco_disp_column=reco_disp_column,
            energy_bins=energy_bins,
            min_events=args.min_events,
        )
        fig, _ = plot_disp_performance(
            performance,
            energy_bins=energy_bins,
        )
        pdf.savefig(fig)
        plt.close(fig)

        # Telescope-wise mono theta^2 distribution.
        fig, _ = plot_theta2(
            events,
            disp_reconstructor,
            reco_alt_column=reco_alt_column,
            reco_az_column=reco_az_column,
            theta2_max=args.theta2_max,
            n_bins=args.theta2_bins,
        )
        pdf.savefig(fig)
        plt.close(fig)

        # Reconstructed FoV longitude/latitude in three true-energy intervals.
        fig, _ = plot_reco_fov(
            events,
            disp_reconstructor,
            reco_disp_column=reco_disp_column,
            fov_range=args.fov_range,
            n_bins=args.fov_bins,
        )
        pdf.savefig(fig)
        plt.close(fig)

        # Four feature-importance pages: DISP/SIGN for LST/MST.
        feature_importance_figures = plot_disp_feature_importance(
            disp_reconstructor,
            max_features=args.max_features,
        )

        for family in ("LST", "MST"):
            for model_name in ("DISP", "SIGN"):
                key = (family, model_name)
                if key not in feature_importance_figures:
                    continue

                fig, _ = feature_importance_figures[key]
                pdf.savefig(fig)
                plt.close(fig)


if __name__ == "__main__":
    main()
