import numpy as np
import matplotlib.pyplot as plt

from astropy.table import QTable

from ..plotting import CTAO_COLORS, FIGSIZE


LOWER_QUANTILE = 0.16
MEDIAN_QUANTILE = 0.50
UPPER_QUANTILE = 0.84


def normalize_label(value):
    """Normalize catalog source-class strings."""
    if np.ma.is_masked(value):
        return ""

    if isinstance(value, bytes):
        value = value.decode()

    text = str(value).strip().lower()

    if text in {"", "--", "nan", "none", "masked"}:
        return ""

    return text


def find_column(table, candidates):
    """Return the first existing column from candidates."""
    for column in candidates:
        if column in table.colnames:
            return column

    raise ValueError(
        "Could not find any of the expected columns: " + ", ".join(candidates)
    )


def read_catalog(path):
    """
    Read a Fermi catalog and determine the source-class and redshift columns.
    """
    table = QTable.read(path, hdu=1)

    class_column = find_column(
        table,
        (
            "CLASS1",
            "CLASS",
            "Source_Class",
        ),
    )

    redshift_column = find_column(
        table,
        (
            "Redshift",
            "REDSHIFT",
        ),
    )

    return table, class_column, redshift_column


def get_redshift_samples(
    table,
    class_column,
    redshift_column,
):
    """
    Extract redshift samples.

    The BLL and FSRQ samples follow the construction of the empirical
    redshift priors in catalog_priors.py:

    - all: all finite positive catalog redshifts
    - prior_bll: measured redshifts of sources classified as BLL
    - prior_fsrq: measured redshifts of sources classified as FSRQ

    BCUs are not included in the construction of the empirical priors.
    """
    source_classes = np.array([normalize_label(value) for value in table[class_column]])

    redshift = np.asarray(
        table[redshift_column],
        dtype=float,
    )

    valid_redshift = np.isfinite(redshift) & (redshift > 0)

    return {
        "All sources": redshift[valid_redshift],
        "prior_bll": redshift[valid_redshift & (source_classes == "bll")],
        "prior_fsrq": redshift[valid_redshift & (source_classes == "fsrq")],
    }


def compute_quantiles(values):
    """Compute the 16th, 50th, and 84th percentiles."""
    if len(values) == 0:
        return np.nan, np.nan, np.nan

    return np.quantile(
        values,
        (
            LOWER_QUANTILE,
            MEDIAN_QUANTILE,
            UPPER_QUANTILE,
        ),
    )


def plot_redshift_distribution(
    table,
    class_column,
    redshift_column,
    catalog_label,
    bins=30,
    ax=None,
):
    """
    Plot the redshift distributions of all sources, BLLs, and FSRQs.

    The median and the 16th/84th percentiles are indicated by vertical
    lines for each distribution.
    """
    samples = get_redshift_samples(
        table,
        class_column=class_column,
        redshift_column=redshift_column,
    )

    all_redshifts = samples["All sources"]

    if len(all_redshifts) == 0:
        raise ValueError(f"No finite positive redshifts found for {catalog_label}.")

    bin_edges = np.linspace(
        0,
        np.max(all_redshifts),
        bins + 1,
    )

    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=FIGSIZE["flat"])
    else:
        fig = ax.figure

    colors = {
        "All sources": CTAO_COLORS["cherenkov_blue"],
        "prior_bll": CTAO_COLORS["cherenkov_cyan"],
        "prior_fsrq": CTAO_COLORS["cosmic_azure"],
    }

    for label, values in samples.items():
        if len(values) == 0:
            continue

        color = colors[label]

        ax.hist(
            values,
            bins=bin_edges,
            histtype="step",
            linewidth=1.8,
            color=color,
            label=f"{label} ($N={len(values)}$)",
        )

        z_low, z_med, z_high = compute_quantiles(values)

        # 16th percentile
        ax.axvline(
            z_low,
            color=color,
            linestyle=":",
            linewidth=1.3,
        )

        # Median
        ax.axvline(
            z_med,
            color=color,
            linestyle="-",
            linewidth=1.5,
        )

        # 84th percentile
        ax.axvline(
            z_high,
            color=color,
            linestyle=":",
            linewidth=1.3,
        )

        print(
            f"{catalog_label:6s} | "
            f"{label:12s} | "
            f"N = {len(values):4d} | "
            f"z16 = {z_low:.3f} | "
            f"z50 = {z_med:.3f} | "
            f"z84 = {z_high:.3f}"
        )

    if standalone:
        ax.set_xlim(bin_edges[0], bin_edges[-1])
        ax.set_xlabel("Redshift $z$")
        ax.set_ylabel("Number of sources")
    ax.set_title(catalog_label)

    ax.grid(axis="y")
    ax.legend()
    return fig, ax
