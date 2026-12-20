import argparse
from pathlib import Path

import astropy.units as u

import matplotlib.pyplot as plt
import numpy as np

from astropy.coordinates import angular_separation
from matplotlib.backends.backend_pgf import PdfPages

from ctapipe.io import TableLoader
from ctapipe.reco import ParticleClassifier

from .rf_particle_type_plots import (
    plot_particle_feature_importance,
    plot_particle_roc_curves,
    plot_particle_score_distribution,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Create mono particle-classification performance plots from "
            "reconstructed point-like gamma-ray and diffuse proton simulations."
        )
    )

    parser.add_argument(
        "--gamma-file",
        type=Path,
        required=True,
        help="Point-like gamma-ray ctapipe DL2 HDF5 file.",
    )
    parser.add_argument(
        "--proton-file",
        type=Path,
        required=True,
        help="Diffuse proton ctapipe DL2 HDF5 file.",
    )
    parser.add_argument(
        "--particle-classifier",
        type=Path,
        required=True,
        help="Pickled ctapipe ParticleClassifier.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Output PDF containing one figure per page.",
    )
    parser.add_argument(
        "--score-bins",
        type=int,
        default=50,
        help=("Number of bins for the gammaness-score distributions. Default: 50."),
    )
    parser.add_argument(
        "--max-features",
        type=int,
        default=7,
        help=(
            "Maximum number of features shown in the feature-importance "
            "plots. Default: 7."
        ),
    )
    parser.add_argument(
        "--max-proton-fov-offset",
        type=float,
        default=1.0,
        help=("Maximum true FoV offset of proton events in degrees. Default: 1.0."),
    )

    return parser.parse_args()


def read_telescope_events(path):
    """Read reconstructed telescope-wise DL2 events."""
    with TableLoader(path) as loader:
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
            pointing=True,
        )

        subarray = loader.subarray

    return events, subarray


def load_data(
    gamma_file,
    proton_file,
    particle_classifier_file,
):
    """
    Load gamma and proton telescope events and the trained particle classifier.
    """
    gamma_events, subarray = read_telescope_events(gamma_file)
    proton_events, _ = read_telescope_events(proton_file)

    particle_classifier = ParticleClassifier.read(
        particle_classifier_file,
        subarray=subarray,
    )

    return gamma_events, proton_events, particle_classifier


def select_valid_predictions(
    events,
    score_column,
    valid_column,
):
    """Restrict a telescope-event table to finite, valid mono predictions."""
    required_columns = {
        "tel_id",
        score_column,
    }

    missing = required_columns - set(events.colnames)

    if missing:
        raise ValueError(
            "Required columns are missing from the input file: "
            + ", ".join(sorted(missing))
        )

    score = np.asarray(
        events[score_column],
        dtype=float,
    )

    valid = np.isfinite(score)

    if valid_column in events.colnames:
        valid &= np.asarray(
            events[valid_column],
            dtype=bool,
        )

    return events[valid]


def select_true_fov_offset(
    events,
    max_offset,
):
    """
    Select events by their true angular distance from the telescope pointing.

    Parameters
    ----------
    events : astropy.table.Table
        Telescope-wise simulated event table.
    max_offset : astropy.units.Quantity
        Maximum allowed true FoV offset.

    Returns
    -------
    astropy.table.Table
        Events with true FoV offset smaller than or equal to max_offset.
    """
    required_columns = {
        "true_alt",
        "true_az",
        "telescope_pointing_altitude",
        "telescope_pointing_azimuth",
    }

    missing = required_columns - set(events.colnames)

    if missing:
        raise ValueError(
            "Required columns for FoV-offset selection are missing: "
            + ", ".join(sorted(missing))
        )

    true_alt = u.Quantity(
        events["true_alt"],
    )
    true_az = u.Quantity(
        events["true_az"],
    )

    pointing_alt = u.Quantity(
        events["telescope_pointing_altitude"],
    )
    pointing_az = u.Quantity(
        events["telescope_pointing_azimuth"],
    )

    offset = angular_separation(
        true_az,
        true_alt,
        pointing_az,
        pointing_alt,
    )

    return events[offset <= max_offset]


def main():
    args = parse_args()

    gamma_events, proton_events, particle_classifier = load_data(
        args.gamma_file,
        args.proton_file,
        args.particle_classifier,
    )

    # ParticleClassifier scores correspond to the configured positive class.
    # For a gammaness score, the positive class must be gamma
    # (SimTel particle ID 0).
    if particle_classifier.positive_class != 0:
        raise ValueError(
            "The ParticleClassifier positive_class is not 0. "
            "The stored prediction therefore does not represent gammaness."
        )

    score_column = f"{particle_classifier.prefix}_tel_prediction"
    valid_column = f"{particle_classifier.prefix}_tel_is_valid"

    gamma_events = select_valid_predictions(
        gamma_events,
        score_column=score_column,
        valid_column=valid_column,
    )

    n_protons_before_fov_cut = len(proton_events)
    proton_events = select_valid_predictions(
        proton_events,
        score_column=score_column,
        valid_column=valid_column,
    )

    # Restrict diffuse proton simulations to the FoV region relevant
    # for the point-source analysis.
    proton_events = select_true_fov_offset(
        proton_events,
        max_offset=args.max_proton_fov_offset * u.deg,
    )

    if len(gamma_events) == 0:
        raise ValueError("No valid gamma-ray mono predictions found.")

    if len(proton_events) == 0:
        raise ValueError(
            "No valid proton mono predictions remain after the FoV-offset selection."
        )

    n_protons_after_fov_cut = len(proton_events)
    n_protons_removed = n_protons_before_fov_cut - n_protons_after_fov_cut
    removed_fraction = n_protons_removed / n_protons_before_fov_cut
    print(
        f"Using {len(gamma_events)} gamma-ray telescope events "
        f"and {n_protons_after_fov_cut} proton telescope events "
        f"with true proton FoV offset <= "
        f"{args.max_proton_fov_offset:.2f} deg. "
        f"The FoV cut removed {n_protons_removed} proton telescope events "
        f"({removed_fraction:.1%})."
    )

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with PdfPages(args.output) as pdf:
        # Gammaness-score distributions
        fig, _ = plot_particle_score_distribution(
            gamma_events,
            proton_events,
            particle_classifier,
            score_column=score_column,
            n_bins=args.score_bins,
        )
        pdf.savefig(
            fig,
        )
        plt.close(fig)

        # ROC curves for LST and MST in one plot
        fig, _ = plot_particle_roc_curves(
            gamma_events,
            proton_events,
            particle_classifier,
            score_column=score_column,
        )
        pdf.savefig(
            fig,
        )
        plt.close(fig)

        # Feature importance
        feature_importance_figures = plot_particle_feature_importance(
            particle_classifier,
            max_features=args.max_features,
        )

        for telescope_type in ("LST", "MST"):
            if telescope_type not in feature_importance_figures:
                continue

            fig, _ = feature_importance_figures[telescope_type]

            pdf.savefig(
                fig,
            )
            plt.close(fig)


if __name__ == "__main__":
    main()
