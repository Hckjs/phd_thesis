import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.table import QTable

from ..plotting import CTAO_COLOR_CYCLE, FIGSIZE


PRIOR_REDSHIFT_SOURCES = {
    "prior_bll",
    "prior_fsrq",
}


def normalize_string(value):
    if np.ma.is_masked(value):
        return ""

    if isinstance(value, bytes):
        value = value.decode()

    text = str(value).strip().lower()

    if text in {"", "--", "nan", "none", "masked"}:
        return ""

    return text


def read_catalog(path, group):
    """
    Read one catalog table from a merged HDF5 source file.
    """
    return QTable.read(
        path,
        path=f"/{group}",
        format="hdf5",
    )


def get_obstime_5sigma(
    table,
    redshift_scenario="med",
):
    """
    Return one estimated 5-sigma observation time per successfully
    analyzed source.

    Galactic sources and extragalactic sources with a measured redshift use
    `obstime_5s`.

    Extragalactic sources using a redshift prior use the selected scenario,
    e.g. `obstime_5s_z_med`. These estimates scale the 50 h Asimov significance
    with sqrt(T), keeping the 50 h IRF and its optimized cuts fixed.
    """
    if "obstime_5s" not in table.colnames:
        raise ValueError("Column 'obstime_5s' is missing.")

    obstime = np.asarray(
        np.ma.filled(table["obstime_5s"], np.nan),
        dtype=float,
    )

    if "z_source" in table.colnames:
        z_source = np.array([normalize_string(value) for value in table["z_source"]])

        prior_mask = np.isin(
            z_source,
            list(PRIOR_REDSHIFT_SOURCES),
        )

        scenario_column = f"obstime_5s_z_{redshift_scenario}"

        if prior_mask.any():
            if scenario_column not in table.colnames:
                raise ValueError(f"Column {scenario_column!r} is missing.")

            scenario_obstime = np.asarray(
                np.ma.filled(
                    table[scenario_column],
                    np.nan,
                ),
                dtype=float,
            )

            obstime[prior_mask] = scenario_obstime[prior_mask]

    # Only include sources for which the analysis finished successfully.
    if "status" in table.colnames:
        status = np.array([normalize_string(value) for value in table["status"]])
        success = status == "success"
    else:
        success = np.ones(len(table), dtype=bool)

    valid = success & np.isfinite(obstime) & (obstime > 0)

    return obstime[valid]


def plot_obstime_histograms(
    inputs,
    output,
    labels,
    catalog_groups,
    catalog_labels,
    redshift_scenario="med",
    min_obstime=0.01,
    max_obstime=100.0,
    bins_per_decade=4,
):
    """
    Plot one vertically stacked panel per array configuration in a single PDF.
    """
    if not inputs or len(inputs) != len(labels):
        raise ValueError("Supply one label per input and at least one input.")

    if len(catalog_groups) != len(catalog_labels):
        raise ValueError("The number of catalog groups and catalog labels must match.")

    if min_obstime <= 0:
        raise ValueError("min_obstime must be larger than zero.")

    if max_obstime <= min_obstime:
        raise ValueError("max_obstime must be larger than min_obstime.")

    if bins_per_decade <= 0:
        raise ValueError("bins_per_decade must be larger than zero.")

    log_min = np.log10(min_obstime)
    log_max = np.log10(max_obstime)

    n_bins = int(np.ceil((log_max - log_min) * bins_per_decade))

    bin_edges = np.geomspace(
        min_obstime,
        max_obstime,
        n_bins + 1,
    )

    width, height = FIGSIZE["flat"]
    fig, axes = plt.subplots(
        nrows=len(inputs),
        figsize=(width, height * len(inputs)),
        sharex=True,
        sharey=True,
        squeeze=False,
        layout="constrained",
    )

    for ax, input_file, label in zip(axes[:, 0], inputs, labels, strict=True):
        for i, (group, catalog_label) in enumerate(
            zip(
                catalog_groups,
                catalog_labels,
                strict=True,
            )
        ):
            table = read_catalog(
                input_file,
                group,
            )

            obstime = get_obstime_5sigma(
                table,
                redshift_scenario=redshift_scenario,
            )

            # The plot is intentionally restricted to the configured range.
            in_range = (obstime >= min_obstime) & (obstime <= max_obstime)
            obstime_plot = obstime[in_range]

            counts, _ = np.histogram(
                obstime_plot,
                bins=bin_edges,
            )

            ax.stairs(
                counts,
                bin_edges,
                baseline=None,
                label=f"{catalog_label} ({len(obstime_plot)})",
                color=CTAO_COLOR_CYCLE[i % len(CTAO_COLOR_CYCLE)],
            )

        ax.set_xscale("log")
        ax.set_xlim(
            min_obstime,
            max_obstime,
        )

        ax.set_title(label)
        ax.grid(which="both", axis="both")
        ax.legend(loc="upper left")

    fig.supxlabel(
        r"Estimated $t_{\mathrm{obs}}$ for $5\sigma$ detection / \si{\hour}",
    )
    fig.supylabel("Number of sources")
    output = Path(output)
    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        output,
    )
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Plot distributions of estimated 5-sigma observation times "
            "for several Fermi-LAT catalogs and CTAO-North array "
            "configurations."
        )
    )

    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help=("Merged HDF5 source files, one per array configuration."),
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help=("Output PDF containing one subplot per input file."),
    )

    parser.add_argument(
        "--labels",
        nargs="+",
        required=True,
        help=("Array-configuration labels corresponding to the input files."),
    )

    parser.add_argument(
        "--catalog-groups",
        nargs="+",
        default=[
            "4FGL",
            "3FHL",
            "4FHL",
        ],
        help=("HDF5 group names of the catalogs. Default: 4FGL 3FHL 4FHL."),
    )

    parser.add_argument(
        "--catalog-labels",
        nargs="+",
        default=[
            "4FGL-DR4 + 4LAC",
            "3FHL",
            "4FHL",
        ],
        help=("Display labels corresponding to --catalog-groups."),
    )

    parser.add_argument(
        "--redshift-scenario",
        choices=[
            "low",
            "med",
            "high",
        ],
        default="med",
        help=(
            "Redshift-prior scenario used for sources without a measured "
            "redshift. Default: med."
        ),
    )

    parser.add_argument(
        "--min-obstime",
        type=float,
        default=0.01,
        help=("Minimum observation time shown in hours. Default: 0.01."),
    )

    parser.add_argument(
        "--max-obstime",
        type=float,
        default=100.0,
        help=("Maximum observation time shown in hours. Default: 100."),
    )

    parser.add_argument(
        "--bins-per-decade",
        type=int,
        default=4,
        help=("Number of logarithmic bins per decade. Default: 4."),
    )

    return parser.parse_args()


def main():
    args = parse_args()

    plot_obstime_histograms(
        inputs=args.inputs,
        output=args.output,
        labels=args.labels,
        catalog_groups=args.catalog_groups,
        catalog_labels=args.catalog_labels,
        redshift_scenario=args.redshift_scenario,
        min_obstime=args.min_obstime,
        max_obstime=args.max_obstime,
        bins_per_decade=args.bins_per_decade,
    )


if __name__ == "__main__":
    main()
