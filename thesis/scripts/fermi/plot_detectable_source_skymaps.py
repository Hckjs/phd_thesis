import argparse
from pathlib import Path

import astropy.units as u

import matplotlib.pyplot as plt

from ..plotting import TEXTWIDTH, subarray_colors, subarray_order_key
from ..skymaps import (
    create_galactic_skymap,
    skycoord_to_galactic_skymap_coordinates,
)
import numpy as np

from astropy.coordinates import SkyCoord
from astropy.table import QTable
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


PRIOR_REDSHIFT_SOURCES = {
    "prior_bll",
    "prior_fsrq",
}


def normalize_string(value):
    if np.ma.is_masked(value):
        return ""

    if isinstance(value, bytes):
        value = value.decode()

    text = str(value).strip()

    if text.lower() in {
        "",
        "--",
        "nan",
        "none",
        "masked",
    }:
        return ""

    return text


def normalize_label(value):
    return normalize_string(value).lower()


def read_catalog(path, group):
    return QTable.read(
        path,
        path=f"/{group}",
        format="hdf5",
    )


def get_source_names(table):
    if "Source_Name" not in table.colnames:
        raise ValueError("Column 'Source_Name' is missing.")

    names = np.array([normalize_string(value) for value in table["Source_Name"]])

    if len(set(names)) != len(names):
        raise ValueError("Source_Name is not unique within the catalog table.")

    return names


def get_effective_obstime(
    table,
    redshift_scenario="med",
):
    """
    Return the estimated 5-sigma observation time for each source.

    Galactic sources and extragalactic sources with measured redshift use
    obstime_5s.

    Sources using a redshift prior use the requested scenario, e.g.
    obstime_5s_z_med. These estimates scale the 50 h Asimov significance with
    sqrt(T), keeping the 50 h IRF and its optimized cuts fixed.
    """
    if "obstime_5s" not in table.colnames:
        raise ValueError("Column 'obstime_5s' is missing.")

    obstime = np.asarray(
        np.ma.filled(
            table["obstime_5s"],
            np.nan,
        ),
        dtype=float,
    )

    if "z_source" in table.colnames:
        z_source = np.array([normalize_label(value) for value in table["z_source"]])

        has_prior = np.isin(
            z_source,
            list(PRIOR_REDSHIFT_SOURCES),
        )

        scenario_column = f"obstime_5s_z_{redshift_scenario}"

        if has_prior.any():
            if scenario_column not in table.colnames:
                raise ValueError(f"Column {scenario_column!r} is missing.")

            prior_obstime = np.asarray(
                np.ma.filled(
                    table[scenario_column],
                    np.nan,
                ),
                dtype=float,
            )

            obstime[has_prior] = prior_obstime[has_prior]

    # Sources for which the analysis did not succeed should never be
    # classified as detectable.
    if "status" in table.colnames:
        status = np.array([normalize_label(value) for value in table["status"]])

        obstime[status != "success"] = np.nan

    return obstime


def build_catalog_data(
    input_files,
    array_configs,
    catalog_group,
    redshift_scenario,
):
    """
    Load one catalog from all array configurations.

    Returns
    -------
    tables : dict
        Mapping from array configuration to QTable.

    obstimes : dict
        Mapping from array configuration to
        {Source_Name: t_5sigma}.
    """
    tables = {}
    obstimes = {}

    reference_names = None

    for config, input_file in zip(
        array_configs,
        input_files,
        strict=True,
    ):
        table = read_catalog(
            input_file,
            catalog_group,
        )

        names = get_source_names(table)

        if reference_names is None:
            reference_names = set(names)
        elif set(names) != reference_names:
            missing = sorted(reference_names - set(names))
            additional = sorted(set(names) - reference_names)

            raise ValueError(
                f"Source population differs for {catalog_group!r} "
                f"in configuration {config!r}.\n"
                f"Missing: {missing[:10]}\n"
                f"Additional: {additional[:10]}"
            )

        t_5sigma = get_effective_obstime(
            table,
            redshift_scenario=redshift_scenario,
        )

        tables[config] = table

        obstimes[config] = dict(
            zip(
                names,
                t_5sigma,
                strict=True,
            )
        )

    return tables, obstimes


def classify_sources(
    tables,
    obstimes,
    hierarchy,
    full_array,
    max_obstime,
):
    """
    Select sources detectable with the full array and determine the
    smallest investigated array also capable of detecting each source.
    """
    if full_array not in hierarchy:
        raise ValueError(f"Full array {full_array!r} is not contained in hierarchy.")

    reference_table = tables[full_array]
    source_names = get_source_names(reference_table)

    detectable_full = []

    for source_name in source_names:
        t_full = obstimes[full_array][source_name]

        if np.isfinite(t_full) and t_full > 0 and t_full <= max_obstime:
            detectable_full.append(source_name)

    categories = {config: [] for config in hierarchy}

    for source_name in detectable_full:
        selected_config = None

        for config in hierarchy:
            t_5sigma = obstimes[config][source_name]

            if np.isfinite(t_5sigma) and t_5sigma > 0 and t_5sigma <= max_obstime:
                selected_config = config
                break

        if selected_config is None:
            # This should be impossible because the source was selected
            # using the full-array observation time.
            raise RuntimeError(
                f"{source_name} is detectable with the full array "
                "but no array configuration was assigned."
            )

        categories[selected_config].append(source_name)

    return reference_table, categories


def get_source_coordinates(table):
    if "RAJ2000" not in table.colnames:
        raise ValueError("Column 'RAJ2000' is missing.")

    if "DEJ2000" not in table.colnames:
        raise ValueError("Column 'DEJ2000' is missing.")

    ra = u.Quantity(
        table["RAJ2000"],
        u.deg,
    )

    dec = u.Quantity(
        table["DEJ2000"],
        u.deg,
    )

    return SkyCoord(
        ra=ra,
        dec=dec,
        frame="icrs",
    )


def shade_zenith_accessible_region(
    ax,
    site_latitude,
    max_zenith,
):
    """
    Shade positions that can reach z <= max_zenith at culmination.

    For a source of declination delta observed from latitude phi,

        z_min = |delta - phi|.

    The resulting constant-declination band becomes curved when shown
    in Galactic coordinates.
    """
    n_lon = 721
    n_lat = 361

    # x is the longitude coordinate used by the sky-map projection.
    # Galactic longitude is -x so that longitude increases to the left.
    x = np.linspace(
        -np.pi,
        np.pi,
        n_lon,
    )

    y = np.linspace(
        -0.5 * np.pi,
        0.5 * np.pi,
        n_lat,
    )

    xx, yy = np.meshgrid(
        x,
        y,
    )

    longitude = -xx * u.rad
    latitude = yy * u.rad

    coords = SkyCoord(
        l=longitude.ravel(),
        b=latitude.ravel(),
        frame="galactic",
    )

    declination = coords.icrs.dec.to_value(u.deg).reshape(xx.shape)

    dec_min = (site_latitude - max_zenith).to_value(u.deg)

    dec_max = (site_latitude + max_zenith).to_value(u.deg)

    accessible = (declination >= dec_min) & (declination <= dec_max)

    ax.contourf(
        xx,
        yy,
        accessible.astype(float),
        levels=[0.5, 1.5],
        colors=["0.5"],
        alpha=0.13,
        zorder=0,
    )


def plot_catalog_skymap(
    reference_table,
    categories,
    hierarchy,
    array_labels,
    catalog_label,
    output,
    max_obstime,
    site_latitude,
    max_zenith,
):
    """Create one text-width all-sky map in the catalog-map format."""
    fig, ax = create_galactic_skymap(
        projection="hammer", figsize=(TEXTWIDTH, 3.35)
    )

    shade_zenith_accessible_region(
        ax,
        site_latitude=site_latitude,
        max_zenith=max_zenith,
    )

    source_names = get_source_names(reference_table)

    source_index = {name: i for i, name in enumerate(source_names)}

    coordinates = get_source_coordinates(reference_table)

    plot_order = sorted(hierarchy, key=subarray_order_key)
    colors = dict(zip(plot_order, subarray_colors(len(plot_order))[::-1], strict=True))

    # Plot larger-array categories first so that sources requiring only
    # small arrays remain visually prominent in crowded regions.
    for config in plot_order:
        names = categories[config]

        if not names:
            continue

        indices = np.array(
            [source_index[name] for name in names],
            dtype=int,
        )

        coords = coordinates[indices]

        x, y = skycoord_to_galactic_skymap_coordinates(coords)

        ax.scatter(
            x,
            y,
            s=32,
            marker="o",
            facecolor=colors[config],
            edgecolor="black",
            linewidth=0.35,
            alpha=0.9,
            zorder=3,
        )

    legend_handles = []

    for config in plot_order:
        n_sources = len(categories[config])

        legend_handles.append(
            Line2D(
                [],
                [],
                marker="o",
                linestyle="",
                markerfacecolor=colors[config],
                markeredgecolor="black",
                markeredgewidth=0.35,
                markersize=7,
                label=(f"{array_labels[config]} ($N={n_sources}$)"),
            )
        )

    legend_handles.append(
        Patch(
            facecolor="0.5",
            edgecolor="none",
            alpha=0.13,
            label=(
                rf"$z < {max_zenith.to_value(u.deg):g}^\circ$ at culmination"
            ),
        )
    )

    ax.text(
        0.99,
        0.97,
        catalog_label,
        transform=ax.transAxes,
        ha="right",
        va="top",
    )

    ax.xaxis.set_label_coords(0.5, -0.11)
    fig.legend(
        handles=legend_handles,
        loc="outside lower center",
        ncol=3,
        columnspacing=1.0,
        frameon=False,
    )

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
            "Create Galactic all-sky maps of Fermi-LAT sources "
            "detectable within a specified observation time. "
            "The marker color indicates the smallest investigated "
            "CTAO-North array configuration capable of detection."
        )
    )

    parser.add_argument(
        "--inputs",
        nargs="+",
        type=Path,
        required=True,
        help=("Merged HDF5 source files, one per array configuration."),
    )

    parser.add_argument(
        "--array-configs",
        nargs="+",
        required=True,
        help=("Internal names corresponding to --inputs."),
    )

    parser.add_argument(
        "--array-labels",
        nargs="+",
        required=True,
        help=("Display labels corresponding to --array-configs."),
    )

    parser.add_argument(
        "--hierarchy",
        nargs="+",
        required=True,
        help=("Array configurations ordered from smallest to largest."),
    )

    parser.add_argument(
        "--full-array",
        required=True,
        help=(
            "Name of the full-array configuration. Sources are included "
            "only if this configuration reaches the detection threshold "
            "within --max-obstime."
        ),
    )

    parser.add_argument(
        "--catalog-groups",
        nargs="+",
        required=True,
        help=("HDF5 group names of the catalogs."),
    )

    parser.add_argument(
        "--catalog-labels",
        nargs="+",
        required=True,
        help=("Display labels corresponding to --catalog-groups."),
    )

    parser.add_argument(
        "--outputs",
        nargs="+",
        type=Path,
        required=True,
        help=("Output PDF files, one per catalog."),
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
            "Redshift-prior scenario used for sources without "
            "measured redshift. Default: med."
        ),
    )

    parser.add_argument(
        "--max-obstime",
        type=float,
        default=50.0,
        help=(
            "Maximum estimated observation time for a 5-sigma "
            "detection in hours. Default: 50."
        ),
    )

    parser.add_argument(
        "--site-latitude",
        type=float,
        default=28.761647,
        help=(
            "Geographic latitude of the CTAO-North site in degrees. Default: 28.761647."
        ),
    )

    parser.add_argument(
        "--max-zenith",
        type=float,
        default=30.0,
        help=(
            "Maximum zenith angle shown by the shaded geometric "
            "accessibility region in degrees. Default: 30."
        ),
    )

    return parser.parse_args()


def main():
    args = parse_args()

    n_arrays = len(args.array_configs)

    if len(args.inputs) != n_arrays:
        raise ValueError("The number of --inputs and --array-configs must match.")

    if len(args.array_labels) != n_arrays:
        raise ValueError("The number of --array-labels and --array-configs must match.")

    if set(args.hierarchy) != set(args.array_configs):
        raise ValueError(
            "--hierarchy must contain exactly the configurations "
            "given with --array-configs."
        )

    if args.full_array not in args.array_configs:
        raise ValueError("--full-array must be one of --array-configs.")

    n_catalogs = len(args.catalog_groups)

    if len(args.catalog_labels) != n_catalogs:
        raise ValueError(
            "The number of --catalog-labels and --catalog-groups must match."
        )

    if len(args.outputs) != n_catalogs:
        raise ValueError("The number of --outputs and --catalog-groups must match.")

    array_labels = dict(
        zip(
            args.array_configs,
            args.array_labels,
            strict=True,
        )
    )

    site_latitude = args.site_latitude * u.deg

    max_zenith = args.max_zenith * u.deg

    for catalog_group, catalog_label, output in zip(
        args.catalog_groups,
        args.catalog_labels,
        args.outputs,
        strict=True,
    ):
        tables, obstimes = build_catalog_data(
            input_files=args.inputs,
            array_configs=args.array_configs,
            catalog_group=catalog_group,
            redshift_scenario=args.redshift_scenario,
        )

        reference_table, categories = classify_sources(
            tables=tables,
            obstimes=obstimes,
            hierarchy=args.hierarchy,
            full_array=args.full_array,
            max_obstime=args.max_obstime,
        )

        plot_catalog_skymap(
            reference_table=reference_table,
            categories=categories,
            hierarchy=args.hierarchy,
            array_labels=array_labels,
            catalog_label=catalog_label,
            output=output,
            max_obstime=args.max_obstime,
            site_latitude=site_latitude,
            max_zenith=max_zenith,
        )


if __name__ == "__main__":
    main()
