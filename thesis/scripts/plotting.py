from dataclasses import dataclass

from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
import numpy as np


SUBARRAY_ORDER = (
    "full_array",
    "lst_4_mst_1",
    "lst_4_mst_0",
    "lst_3_mst_0",
    "lst_2_mst_0",
)

SUBARRAY_LABELS = {
    "full_array": "Full array",
    "lst_4_mst_1": "4 LSTs + 1 MST",
    "lst_4_mst_0": "4 LSTs",
    "lst_3_mst_0": "3 LSTs",
    "lst_2_mst_0": "2 LSTs",
}


def subarray_order_key(value):
    """Return the semantic plotting order for a subarray identifier or label."""
    text = str(value).lower().replace(" ", "_")

    for rank, identifier in enumerate(SUBARRAY_ORDER):
        label = SUBARRAY_LABELS[identifier].lower().replace(" ", "_")
        if identifier in text or label in text:
            return rank

    # Keep non-subarray comparisons (and unknown future configurations) stable.
    return len(SUBARRAY_ORDER)


def order_subarray_data(labels, *aligned):
    """Sort labels and aligned sequences without disturbing unknown entries."""
    sequences = (labels, *aligned)
    lengths = {len(sequence) for sequence in sequences}
    if len(lengths) != 1:
        raise ValueError("All subarray data sequences must have the same length.")

    indices = sorted(range(len(labels)), key=lambda i: subarray_order_key(labels[i]))
    return tuple([sequence[i] for i in indices] for sequence in sequences)


CTAO_COLORS = {
    # Primary colors
    "cherenkov_blue": "#00004A",
    "cherenkov_cyan": "#00E4D8",
    "light_gray": "#F5F5F5",
    # Secondary colors
    "white": "#FFFFFF",
    "black": "#000000",
    "cosmic_azure": "#007AFF",
    "interstellar_indigo": "#00009C",
}

CTAO_COLOR_CYCLE = [
    CTAO_COLORS["cherenkov_blue"],
    CTAO_COLORS["cherenkov_cyan"],
    CTAO_COLORS["cosmic_azure"],
    CTAO_COLORS["interstellar_indigo"],
    "darkviolet",
]

CTAO_CMAP = LinearSegmentedColormap.from_list(
    "ctao_cmap",
    [
        (0.00, CTAO_COLORS["black"]),
        (0.15, CTAO_COLORS["cherenkov_blue"]),
        (0.70, CTAO_COLORS["cherenkov_cyan"]),
        (1.00, CTAO_COLORS["white"]),
    ],
    N=256,
)

CTAO_CMAP_NO_BW = LinearSegmentedColormap.from_list(
    "ctao_cmap_no_bw",
    [
        (0.00, CTAO_COLORS["cherenkov_blue"]),
        (1.00, CTAO_COLORS["cherenkov_cyan"]),
    ],
    N=256,
)

CTAO_CMAP_NO_BW_2 = LinearSegmentedColormap.from_list(
    "ctao_cmap_no_bw_2",
    [
        (0.00, CTAO_COLORS["cherenkov_blue"]),
        (0.45, CTAO_COLORS["interstellar_indigo"]),
        (1.00, CTAO_COLORS["cherenkov_cyan"]),
    ],
    N=256,
)

CTAO_CMAP_CAMERA = LinearSegmentedColormap.from_list(
    "ctao_cmap",
    [
        (0.00, CTAO_COLORS["black"]),
        (0.10, CTAO_COLORS["cherenkov_blue"]),
        # (0.20, CTAO_COLORS["interstellar_indigo"]),
        (1.00, CTAO_COLORS["cherenkov_cyan"]),
    ],
    N=256,
)


def subarray_colors(n_colors):
    """Return the shared colors for ordered subarray comparisons.

    Subarrays are ordered from the full array to the smallest configuration,
    so sampling the reversed map assigns cyan to the full array and dark blue
    to the two-LST configuration.
    """
    if n_colors < 1:
        raise ValueError("At least one subarray color is required.")

    return CTAO_CMAP_NO_BW_2.reversed()(np.linspace(0, 1, n_colors))


CTAO_CMAP_NO_BW_3 = LinearSegmentedColormap.from_list(
    "ctao_cmap_no_bw_3",
    [
        (0.00, CTAO_COLORS["cherenkov_blue"]),
        (0.33, CTAO_COLORS["interstellar_indigo"]),
        (0.66, CTAO_COLORS["cosmic_azure"]),
        (1.00, CTAO_COLORS["cherenkov_cyan"]),
    ],
    N=256,
)

TEXTWIDTH = 5.45

# Normal thesis figures share a physical width so their fonts remain visually
# consistent when included at width=\textwidth; only the content-driven height
# changes. The landscape size is for large skymaps occupying a rotated A4 page.
A4_LANDSCAPE = (11.69, 8.27)
FIGSIZE = {
    "flat": (TEXTWIDTH, 0.40 * TEXTWIDTH),
    "compact": (TEXTWIDTH, 0.50 * TEXTWIDTH),
    "default": (TEXTWIDTH, 2 / 3 * TEXTWIDTH),
    "tall": (TEXTWIDTH, 0.85 * TEXTWIDTH),
    "tall_2": (TEXTWIDTH, 1.5 * TEXTWIDTH),
    "tall_3": (TEXTWIDTH, 3 * TEXTWIDTH),
    "square": (TEXTWIDTH, TEXTWIDTH),
    "half_square": (0.5 * TEXTWIDTH, 0.5 * TEXTWIDTH),
    "wide": (TEXTWIDTH, 3.0),
    "a4_landscape": A4_LANDSCAPE,
}


# Shared dimensions for the multi-row image-cleaning figures (height in inches).
CAMERA_PAIR_ROW_HEIGHT = 2.0
CAMERA_PAIR_COLORBAR_WIDTH = 0.128


@dataclass(frozen=True)
class CameraPairLayout:
    """Axes belonging to the shared two-column camera layout."""

    camera_axes: np.ndarray
    charge_colorbar_axis: Axes
    time_colorbar_axis: Axes
    charge_label_axis: Axes
    time_label_axis: Axes


def create_camera_pair_layout(
    fig: Figure,
    *,
    nrows: int,
    colorbar_rows: slice,
    colorbar_width: float = 0.08,
) -> CameraPairLayout:
    """Create aligned camera columns with centered colorbars and label columns."""
    if nrows < 1:
        raise ValueError("nrows must be at least one")

    start, stop, step = colorbar_rows.indices(nrows)
    if step != 1 or start >= stop:
        raise ValueError("colorbar_rows must select consecutive rows")

    colorbar_rows = slice(start, stop)
    grid = fig.add_gridspec(
        nrows,
        6,
        # Camera | charge cbar | label | Camera | time cbar | label
        width_ratios=[1.0, colorbar_width, 0.14, 1.0, colorbar_width, 0.16],
        wspace=0.02,
        hspace=0.02,
    )

    camera_axes = np.array(
        [
            [fig.add_subplot(grid[row, 0]), fig.add_subplot(grid[row, 3])]
            for row in range(nrows)
        ]
    )

    # The central cells make each colorbar half as tall as its camera-row span.
    charge_colorbar_grid = grid[colorbar_rows, 1].subgridspec(
        3,
        1,
        height_ratios=[1.0, 2.0, 1.0],
        hspace=0.0,
    )
    time_colorbar_grid = grid[colorbar_rows, 4].subgridspec(
        3,
        1,
        height_ratios=[1.0, 2.0, 1.0],
        hspace=0.0,
    )

    charge_label_axis = fig.add_subplot(grid[colorbar_rows, 2])
    time_label_axis = fig.add_subplot(grid[colorbar_rows, 5])
    charge_label_axis.set_axis_off()
    time_label_axis.set_axis_off()

    return CameraPairLayout(
        camera_axes=camera_axes,
        charge_colorbar_axis=fig.add_subplot(charge_colorbar_grid[1, 0]),
        time_colorbar_axis=fig.add_subplot(time_colorbar_grid[1, 0]),
        charge_label_axis=charge_label_axis,
        time_label_axis=time_label_axis,
    )


def add_camera_pair_colorbars(
    fig: Figure,
    layout: CameraPairLayout,
    *,
    charge_mappable,
    time_mappable,
    charge_label: str = "Charge / p.e.",
    time_label: str = "Peak Time / ns",
):
    """Add tickless colorbars and vertical labels to a camera-pair layout."""
    charge_colorbar = fig.colorbar(
        charge_mappable,
        cax=layout.charge_colorbar_axis,
    )
    time_colorbar = fig.colorbar(
        time_mappable,
        cax=layout.time_colorbar_axis,
    )

    charge_colorbar.set_ticks([])
    time_colorbar.set_ticks([])

    for axis, label in (
        (layout.charge_label_axis, charge_label),
        (layout.time_label_axis, time_label),
    ):
        axis.text(
            0.5,
            0.5,
            label,
            transform=axis.transAxes,
            rotation=270,
            ha="center",
            va="center",
            fontsize=14,
        )

    return charge_colorbar, time_colorbar
