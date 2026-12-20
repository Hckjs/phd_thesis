import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from ..plotting import (
    CAMERA_PAIR_COLORBAR_WIDTH,
    CAMERA_PAIR_ROW_HEIGHT,
    CTAO_CMAP_CAMERA,
    FIGSIZE,
    add_camera_pair_colorbars,
    create_camera_pair_layout,
)
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from ctapipe.image import nsb_image_cleaning, tailcuts_clean
from ctapipe.image.modifications import ImageModifier
from ctapipe.io import TableLoader
from ctapipe.visualization import CameraDisplay


# ---------------------------------------------------------------------------
# Cleaning configuration
# ---------------------------------------------------------------------------

PICTURE_THRESHOLD = 10
BOUNDARY_THRESHOLD = 5
MIN_PICTURE_NEIGHBORS = 2
KEEP_ISOLATED_PIXELS = False

# Additional NSBImageCleaner steps
TIME_LIMIT = 2
TIME_NUM_NEIGHBORS = 2

BRIGHT_CLEANING_N_PIXELS = 3
BRIGHT_CLEANING_FRACTION = 0.03
BRIGHT_CLEANING_THRESHOLD = 267

LARGEST_ISLAND_ONLY = False


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Compare tailcuts_clean and nsb_image_cleaning for a selected "
            "telescope image."
        )
    )

    parser.add_argument(
        "--input-file",
        "-i",
        type=Path,
        help="Gamma HDF5 file containing DL1 images and peak times.",
    )

    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        help="Output PDF.",
    )

    parser.add_argument(
        "--event-id",
        type=int,
        required=True,
        help="Event ID to plot.",
    )

    parser.add_argument(
        "--tel-id",
        type=int,
        required=True,
        help="Telescope ID to plot.",
    )

    return parser.parse_args()


def load_image(
    input_file: Path,
    event_id: int,
    tel_id: int,
):
    """
    Load one telescope image and its peak-time image.

    Only the selected telescope is read from the HDF5 file.
    """
    with TableLoader(input_file) as loader:
        events = loader.read_telescope_events(
            telescopes=[tel_id],
            dl1_images=True,
            dl1_parameters=False,
            dl1_muons=False,
            dl2=False,
            simulated=False,
            true_images=False,
            true_parameters=False,
            instrument=False,
            observation_info=False,
            pointing=False,
        )

        subarray = loader.subarray

    required_columns = {
        "event_id",
        "tel_id",
        "image",
        "peak_time",
    }

    missing = required_columns - set(events.colnames)

    if missing:
        raise ValueError(
            "Required columns are missing from the input file: "
            + ", ".join(sorted(missing))
        )

    selection = events["event_id"] == event_id
    selected = events[selection]

    if len(selected) == 0:
        raise ValueError(f"No image found for event_id={event_id} and tel_id={tel_id}.")

    if len(selected) > 1:
        raise ValueError(
            f"More than one image found for event_id={event_id} "
            f"and tel_id={tel_id}. The event ID is not unique."
        )

    row = selected[0]

    image = np.asarray(row["image"], dtype=float)
    peak_time = np.asarray(row["peak_time"], dtype=float)

    geometry = subarray.tel[tel_id].camera.geometry

    return subarray, geometry, image, peak_time


def modify_image(
    subarray,
    tel_id: int,
    image: np.ndarray,
):
    """
    Add artificial charge noise to the selected image.

    Peak times are intentionally not modified. The modified image is used
    identically for the tailcuts and NSB-cleaning comparison.
    """
    image_modifier = ImageModifier(
        subarray=subarray,
        psf_smear_factor=[
            ("type", "*", 0.0),
        ],
        noise_level_dim_pixels=[
            ("type", "*", 10),
        ],
        noise_level_bright_pixels=[
            ("type", "*", 10),
        ],
        noise_transition_charge=[
            ("type", "*", 2.0),
        ],
        noise_bias_dim_pixels=[
            ("type", "*", 6.0),
        ],
        noise_correct_bias=[
            ("type", "*", True),
        ],
        rng_seed=2,
    )

    return image_modifier(
        tel_id,
        image.copy(),
    )


def clean_image(
    geometry,
    image,
    peak_time,
):
    """
    Apply conventional tailcuts cleaning and the extended NSB cleaning.

    Both algorithms use the same initial tailcuts configuration.
    """
    tailcuts_mask = tailcuts_clean(
        geom=geometry,
        image=image,
        picture_thresh=PICTURE_THRESHOLD,
        boundary_thresh=BOUNDARY_THRESHOLD,
        min_number_picture_neighbors=MIN_PICTURE_NEIGHBORS,
        keep_isolated_pixels=KEEP_ISOLATED_PIXELS,
    )

    nsb_mask = nsb_image_cleaning(
        geom=geometry,
        image=image,
        arrival_times=peak_time,
        # Initial tailcuts cleaning
        picture_thresh_min=PICTURE_THRESHOLD,
        boundary_thresh=BOUNDARY_THRESHOLD,
        min_number_picture_neighbors=MIN_PICTURE_NEIGHBORS,
        keep_isolated_pixels=KEEP_ISOLATED_PIXELS,
        # Time-delta cleaning
        time_limit=TIME_LIMIT,
        time_num_neighbors=TIME_NUM_NEIGHBORS,
        # Bright-image cleaning
        bright_cleaning_n_pixels=BRIGHT_CLEANING_N_PIXELS,
        bright_cleaning_fraction=BRIGHT_CLEANING_FRACTION,
        bright_cleaning_threshold=BRIGHT_CLEANING_THRESHOLD,
        # Do not restrict the result to the largest island
        largest_island_only=LARGEST_ISLAND_ONLY,
        # No dynamic pedestal-based picture threshold
        pedestal_std=None,
    )

    return tailcuts_mask, nsb_mask


def get_norm(*arrays):
    """
    Return one common linear normalization for several arrays.
    """
    values = np.concatenate(
        [np.asarray(array, dtype=float).ravel() for array in arrays]
    )

    values = values[np.isfinite(values)]

    if len(values) == 0:
        return Normalize(vmin=0, vmax=1)

    vmin = np.min(values)
    vmax = np.max(values)

    if np.isclose(vmin, vmax):
        vmax = vmin + 1

    return Normalize(
        vmin=vmin,
        vmax=vmax,
    )


def plot_camera(
    ax,
    geometry,
    image,
    norm,
    cmap,
    mask=None,
    highlight_color="black",
):
    """
    Plot one CameraDisplay without frame, axes or ticks.
    """
    display = CameraDisplay(
        geometry,
        image=image,
        ax=ax,
        cmap=cmap,
        norm=norm,
        show_frame=False,
    )

    if mask is not None:
        display.highlight_pixels(
            mask,
            color=highlight_color,
            linewidth=0.225 if highlight_color == "white" else 0.9,
            alpha=1.0,
        )

    ax.set_axis_off()

    for spine in ax.spines.values():
        spine.set_visible(False)

    return display


def create_figure(
    geometry,
    original_image,
    modified_image,
    peak_time,
    tailcuts_mask,
    nsb_mask,
    output,
):
    """
    Create the 3 x 2 camera-display comparison.

    Rows
    ----
    1. Original image
    2. Modified image with tailcuts mask
    3. Modified image with NSB-cleaning mask

    Columns
    -------
    1. Charge
    2. Peak time
    """
    charge_cmap = CTAO_CMAP_CAMERA
    time_cmap = "viridis"

    # One common normalization for all charge panels
    charge_norm = get_norm(
        original_image,
        modified_image,
    )

    # One common normalization for all peak-time panels
    time_norm = get_norm(
        peak_time,
    )

    fig = plt.figure(
        figsize=(FIGSIZE["tall_2"][0], 3 * CAMERA_PAIR_ROW_HEIGHT),
    )
    layout = create_camera_pair_layout(
        fig,
        nrows=3,
        colorbar_rows=slice(1, 3),
        colorbar_width=CAMERA_PAIR_COLORBAR_WIDTH,
    )
    axes = layout.camera_axes

    # ------------------------------------------------------------------
    # First row: original DL1 image
    # ------------------------------------------------------------------

    plot_camera(
        ax=axes[0, 0],
        geometry=geometry,
        image=original_image,
        norm=charge_norm,
        cmap=charge_cmap,
    )

    plot_camera(
        ax=axes[0, 1],
        geometry=geometry,
        image=modified_image,
        norm=charge_norm,
        cmap=charge_cmap,
    )

    # ------------------------------------------------------------------
    # Second row: ImageModifier + conventional tailcuts
    # ------------------------------------------------------------------

    plot_camera(
        ax=axes[1, 0],
        geometry=geometry,
        image=modified_image,
        norm=charge_norm,
        cmap=charge_cmap,
        mask=tailcuts_mask,
        highlight_color="white",
    )

    plot_camera(
        ax=axes[1, 1],
        geometry=geometry,
        image=peak_time,
        norm=time_norm,
        cmap=time_cmap,
        mask=tailcuts_mask,
    )

    # ------------------------------------------------------------------
    # Third row: ImageModifier + nsb_image_cleaning
    # ------------------------------------------------------------------

    plot_camera(
        ax=axes[2, 0],
        geometry=geometry,
        image=modified_image,
        norm=charge_norm,
        cmap=charge_cmap,
        mask=nsb_mask,
        highlight_color="white",
    )

    plot_camera(
        ax=axes[2, 1],
        geometry=geometry,
        image=peak_time,
        norm=time_norm,
        cmap=time_cmap,
        mask=nsb_mask,
    )

    # ------------------------------------------------------------------
    # Panel titles
    # ------------------------------------------------------------------

    axes[0, 0].set_title("Original Charge", fontsize=13, pad=-12)
    axes[0, 1].set_title("Modified Charge", fontsize=13, pad=-12)

    axes[1, 0].set_title("Charge", fontsize=13, pad=-12)
    axes[1, 1].set_title("Peak Time", fontsize=13, pad=-12)

    axes[2, 0].set_title("")
    axes[2, 1].set_title("")

    # ------------------------------------------------------------------
    # Colorbars spanning exactly rows 2 and 3
    # ------------------------------------------------------------------

    charge_mappable = ScalarMappable(
        norm=charge_norm,
        cmap=charge_cmap,
    )
    charge_mappable.set_array([])

    time_mappable = ScalarMappable(
        norm=time_norm,
        cmap=time_cmap,
    )
    time_mappable.set_array([])

    add_camera_pair_colorbars(
        fig,
        layout,
        charge_mappable=charge_mappable,
        time_mappable=time_mappable,
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        output,
    )

    plt.close(fig)


def main():
    args = parse_args()

    (
        subarray,
        geometry,
        original_image,
        peak_time,
    ) = load_image(
        input_file=args.input_file,
        event_id=args.event_id,
        tel_id=args.tel_id,
    )

    modified_image = modify_image(
        subarray=subarray,
        tel_id=args.tel_id,
        image=original_image,
    )

    tailcuts_mask, nsb_mask = clean_image(
        geometry=geometry,
        image=modified_image,
        peak_time=peak_time,
    )

    create_figure(
        geometry=geometry,
        original_image=original_image,
        modified_image=modified_image,
        peak_time=peak_time,
        tailcuts_mask=tailcuts_mask,
        nsb_mask=nsb_mask,
        output=args.output,
    )


if __name__ == "__main__":
    main()
