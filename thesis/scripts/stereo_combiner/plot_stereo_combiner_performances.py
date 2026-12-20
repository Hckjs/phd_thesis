import argparse
import re
from pathlib import Path

import astropy.units as u

import matplotlib.pyplot as plt
import numpy as np

from matplotlib.backends.backend_pgf import PdfPages

from ctapipe.io import TableLoader

from ..reco_fov_plots import DEFAULT_FOV_BINS, DEFAULT_FOV_RANGE

from .stereo_combiner_plots import (
    plot_stereo_reco_fov,
    plot_stereo_theta2,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Create stereo-reconstruction performance plots for several "
            "stereo combiner DL2 files. The output PDF contains a theta^2 "
            "comparison page and a reconstructed FoV lon/lat comparison page."
        )
    )

    parser.add_argument(
        "stereo_dl2_files",
        nargs="+",
        type=Path,
        help=(
            "DL2 HDF5 files created with different stereo combiners, e.g. "
            "'gamma_zen_20_az_180_test_irfs_comb_StereoDispCombiner.DL2.h5'."
        ),
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Output PDF containing one figure per page.",
    )
    parser.add_argument(
        "--hillas-prefix",
        type=str,
        default=None,
        help=(
            "Prefix of the Hillas stereo reconstruction stored in the DL2 files. "
            "If omitted, the Hillas reconstruction is not included."
        ),
    )
    parser.add_argument(
        "--theta2-max",
        type=float,
        default=0.4,
        help="Maximum theta^2 shown in deg^2. Default: 1.0.",
    )
    parser.add_argument(
        "--theta2-bins",
        type=int,
        default=40,
        help="Number of theta^2 bins. Default: 20.",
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

    return parser.parse_args()


def infer_combiner_prefix(dl2_file):
    """
    Infer the stereo combiner prefix from file names like
    '..._comb_StereoDispCombiner.DL2.h5'.
    """
    match = re.search(r"_comb_(.+)\.DL2\.h5$", dl2_file.name)

    if match is not None:
        return match.group(1)

    stem = dl2_file.stem
    if "_comb_" in stem:
        return stem.split("_comb_", 1)[1].replace(".DL2", "")

    raise ValueError(f"Could not infer combiner prefix from file name: {dl2_file}")


def read_subarray_events(dl2_file):
    with TableLoader(dl2_file) as loader:
        events = loader.read_subarray_events(
            dl2=True,
            simulated=True,
            observation_info=True,
        )

    return events


def prepare_reconstruction(events, prefix, label, source_file):
    reco_alt_column = f"{prefix}_alt"
    reco_az_column = f"{prefix}_az"
    valid_column = f"{prefix}_is_valid"

    required_columns = {
        "true_alt",
        "true_az",
        reco_alt_column,
        reco_az_column,
    }

    missing = required_columns - set(events.colnames)
    if missing:
        raise ValueError(
            f"Required columns for '{label}' are missing in {source_file}: "
            + ", ".join(sorted(missing))
        )

    if valid_column in events.colnames:
        valid = np.asarray(events[valid_column], dtype=bool)
    else:
        reco_alt = u.Quantity(events[reco_alt_column]).to_value(u.deg)
        reco_az = u.Quantity(events[reco_az_column]).to_value(u.deg)
        valid = np.isfinite(reco_alt) & np.isfinite(reco_az)

    events = events[valid]

    if len(events) == 0:
        raise ValueError(
            f"No valid stereo reconstructions found for '{label}' in {source_file}."
        )

    return {
        "label": label,
        "prefix": prefix,
        "events": events,
        "reco_alt_column": reco_alt_column,
        "reco_az_column": reco_az_column,
        "valid_column": valid_column,
        "source_file": source_file,
    }


def load_reconstructions(stereo_dl2_files, hillas_prefix):
    stereo_dl2_files = list(stereo_dl2_files)

    if len(stereo_dl2_files) == 0:
        raise ValueError("At least one stereo combiner DL2 file is required.")

    if len(stereo_dl2_files) > 5:
        raise ValueError(
            "At most 5 stereo combiner files are supported here, since the "
            "plot layout is intended for 5 combiners plus 1 Hillas reconstructor."
        )

    reconstructions = {}

    if hillas_prefix is not None:
        first_file = stereo_dl2_files[0]
        first_events = read_subarray_events(first_file)

        reconstructions["Hillas Reconstructor"] = prepare_reconstruction(
            first_events,
            prefix=hillas_prefix,
            label="Hillas Reconstructor",
            source_file=first_file,
        )

    # Gave them all the "disp" prefix in the analysis
    prefix = "disp"

    for dl2_file in stereo_dl2_files:
        # Normalize the display name while preserving the input path and columns.
        label = infer_combiner_prefix(dl2_file).replace("DBScan", "DBSCAN")
        events = read_subarray_events(dl2_file)

        if label in reconstructions:
            raise ValueError(
                f"Duplicate reconstruction label/prefix encountered: {label}"
            )

        reconstructions[label] = prepare_reconstruction(
            events,
            prefix=prefix,
            label=label,
            source_file=dl2_file,
        )

    return reconstructions


def main():
    args = parse_args()

    reconstructions = load_reconstructions(
        stereo_dl2_files=args.stereo_dl2_files,
        hillas_prefix=args.hillas_prefix,
    )

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with PdfPages(args.output) as pdf:
        fig, _ = plot_stereo_theta2(
            reconstructions,
            theta2_max=args.theta2_max,
            n_bins=args.theta2_bins,
        )
        pdf.savefig(fig)
        plt.close(fig)

        fig, _ = plot_stereo_reco_fov(
            reconstructions,
            fov_range=args.fov_range,
            n_bins=args.fov_bins,
        )
        pdf.savefig(fig)
        plt.close(fig)


if __name__ == "__main__":
    main()
