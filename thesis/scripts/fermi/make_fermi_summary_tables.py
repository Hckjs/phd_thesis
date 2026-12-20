#!/usr/bin/env python3

import argparse
from pathlib import Path

import astropy.units as u
import h5py
import numpy as np
from astropy.table import QTable

if __package__:
    from .latex_table_labels import glossary_table_label
else:
    from latex_table_labels import glossary_table_label


DEFAULT_CATALOG_LABELS = {
    "4FGL": "4FGL-DR4 + 4LAC",
    "3FHL": "3FHL",
    "4FHL": "4FHL",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Create LaTeX summary tables for the Fermi-LAT source "
            "detectability analysis."
        )
    )

    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help=("Merged HDF5 source tables. Supply one file per subarray configuration."),
    )

    parser.add_argument(
        "--subarray-labels",
        nargs="+",
        default=None,
        help=(
            "Labels corresponding to the input files, e.g. '2 LSTs' '3 LSTs' '4 LSTs'."
        ),
    )

    parser.add_argument(
        "--catalog-label",
        action="append",
        default=[],
        metavar="GROUP=LABEL",
        help=(
            "Override the display label for an HDF5 catalog group, e.g. "
            "--catalog-label 4FGL='4FGL-DR4 + 4LAC'. "
            "Can be supplied multiple times."
        ),
    )

    parser.add_argument(
        "--redshift-scenario",
        choices=["low", "med", "high"],
        default="med",
        help=(
            "Redshift scenario used for prior-based extragalactic sources "
            "in the detectability table. Default: med."
        ),
    )

    parser.add_argument(
        "--sigma-threshold",
        type=float,
        default=5.0,
        help="Detection threshold in sigma. Default: 5.",
    )

    parser.add_argument(
        "--obstime",
        type=float,
        default=50.0,
        help="Observation time used for the detectability table in hours. Default: 50.",
    )

    parser.add_argument(
        "--output-prefix",
        type=Path,
        required=True,
        help=(
            "Output prefix. For example 'tables/fermi_summary' produces "
            "'tables/fermi_summary_composition.tex' and "
            "'tables/fermi_summary_detectability.tex'."
        ),
    )

    return parser.parse_args()


def normalize_string(value):
    if np.ma.is_masked(value):
        return ""

    if isinstance(value, bytes):
        value = value.decode()

    text = str(value).strip().lower()

    if text in {"", "--", "nan", "none", "masked"}:
        return ""

    return text


def parse_catalog_labels(entries):
    labels = DEFAULT_CATALOG_LABELS.copy()

    for entry in entries:
        if "=" not in entry:
            raise ValueError(
                f"Invalid --catalog-label value {entry!r}. Expected GROUP=LABEL."
            )

        group, label = entry.split("=", 1)
        labels[group.strip()] = label.strip()

    return labels


def get_hdf5_table_names(path):
    """
    Return Astropy table paths stored at the HDF5 root.

    Astropy may additionally create metadata datasets such as
    '<name>.__table_column_meta__'; these are ignored.
    """
    with h5py.File(path, "r") as f:
        names = []

        for name in f.keys():
            if ".__table_column_meta__" in name:
                continue

            try:
                QTable.read(path, path=f"/{name}", format="hdf5")
            except Exception:
                continue

            names.append(name)

    if not names:
        raise ValueError(f"No readable Astropy tables found in {path}")

    return names


def read_catalogs(path):
    catalogs = {}

    for name in get_hdf5_table_names(path):
        catalogs[name] = QTable.read(
            path,
            path=f"/{name}",
            format="hdf5",
        )

    return catalogs


def quantity_to_value(column, unit=None):
    quantity = u.Quantity(column)

    if unit is not None and quantity.unit != u.dimensionless_unscaled:
        return np.asarray(quantity.to_value(unit), dtype=float)

    return np.asarray(quantity.value, dtype=float)


def percent_string(numerator, denominator):
    if denominator <= 0:
        return f"{numerator}"

    percentage = 100.0 * numerator / denominator
    return rf"{numerator} ({percentage:.1f}\%)"


def count_values(values, accepted):
    accepted = set(accepted)
    return sum(value in accepted for value in values)


def get_observable_mask(table):
    if "max_obstime" not in table.colnames:
        raise ValueError("Column 'max_obstime' is missing.")

    max_obstime = quantity_to_value(table["max_obstime"], u.h)

    return np.isfinite(max_obstime) & (max_obstime > 0)


def summarize_catalog(table):
    n_total = len(table)

    observable = get_observable_mask(table)
    n_observable = int(observable.sum())

    if "z_class" not in table.colnames:
        raise ValueError("Column 'z_class' is missing.")

    z_class = np.array([normalize_string(value) for value in table["z_class"]])

    galactic = observable & (z_class == "gal")
    extragalactic = observable & (z_class == "egal")
    unknown = observable & (z_class == "unk")

    n_galactic = int(galactic.sum())
    n_extragalactic = int(extragalactic.sum())
    n_unknown = int(unknown.sum())

    if "CLASS1" not in table.colnames:
        raise ValueError("Column 'CLASS1' is missing.")

    source_class = np.array([normalize_string(value) for value in table["CLASS1"]])

    bll = extragalactic & (source_class == "bll")
    fsrq = extragalactic & (source_class == "fsrq")
    other_egal = extragalactic & ~((source_class == "bll") | (source_class == "fsrq"))

    n_bll = int(bll.sum())
    n_fsrq = int(fsrq.sum())
    n_other_egal = int(other_egal.sum())

    if "z_source" not in table.colnames:
        raise ValueError("Column 'z_source' is missing.")

    z_source = np.array([normalize_string(value) for value in table["z_source"]])

    measured = extragalactic & (z_source == "measured")
    prior = extragalactic & np.isin(
        z_source,
        ["prior_bll", "prior_fsrq"],
    )
    no_redshift = extragalactic & (z_source == "no_prior")

    n_measured = int(measured.sum())
    n_prior = int(prior.sum())
    n_no_redshift = int(no_redshift.sum())

    classified_redshift = n_measured + n_prior + n_no_redshift

    if classified_redshift != n_extragalactic:
        unknown_redshift_labels = sorted(
            set(z_source[extragalactic])
            - {
                "measured",
                "prior_bll",
                "prior_fsrq",
                "no_prior",
            }
        )

        raise ValueError(
            "Not all observable extragalactic sources are covered by the "
            "redshift categories. Unknown z_source values: "
            f"{unknown_redshift_labels}"
        )

    return {
        "n_total": n_total,
        "n_observable": n_observable,
        "n_galactic": n_galactic,
        "n_extragalactic": n_extragalactic,
        "n_unknown": n_unknown,
        "n_bll": n_bll,
        "n_fsrq": n_fsrq,
        "n_other_egal": n_other_egal,
        "n_measured": n_measured,
        "n_prior": n_prior,
        "n_no_redshift": n_no_redshift,
    }


def sigma_column_name(scenario=None):
    if scenario is None:
        return "sigma_asimov_50h"

    return f"sigma_asimov_50h_z_{scenario}"


def get_detection_sigma(table, obstime, scenario):
    """
    Return one significance per source.

    Galactic sources and extragalactic sources with measured redshift use the
    50 h Asimov significance.

    Sources using an empirical redshift prior use the requested
    low / med / high Asimov significance column. For observation times other
    than 50 h, significance is scaled with sqrt(T), keeping the 50 h IRF and
    its optimized cuts fixed.
    """
    if obstime <= 0:
        raise ValueError("obstime must be larger than zero.")

    base_column = sigma_column_name()
    prior_column = sigma_column_name(scenario)

    if base_column not in table.colnames:
        raise ValueError(f"Required significance column {base_column!r} is missing.")

    if prior_column not in table.colnames:
        raise ValueError(
            f"Required prior significance column {prior_column!r} is missing."
        )

    sigma = np.asarray(
        np.ma.filled(table[base_column], np.nan),
        dtype=float,
    )

    z_source = np.array([normalize_string(value) for value in table["z_source"]])

    has_prior = np.isin(
        z_source,
        ["prior_bll", "prior_fsrq"],
    )

    prior_sigma = np.asarray(
        np.ma.filled(table[prior_column], np.nan),
        dtype=float,
    )

    sigma[has_prior] = prior_sigma[has_prior]

    return sigma * np.sqrt(float(obstime) / 50.0)


def get_success_mask(table, sigma):
    """
    Prefer the explicit analysis status. Fall back to finite significance if
    no status column exists.
    """
    if "status" not in table.colnames:
        return np.isfinite(sigma)

    status = np.array([normalize_string(value) for value in table["status"]])

    return status == "success"


def summarize_detectability(
    table,
    obstime,
    sigma_threshold,
    redshift_scenario,
):
    sigma = get_detection_sigma(
        table,
        obstime=obstime,
        scenario=redshift_scenario,
    )

    success = get_success_mask(table, sigma)

    n_analyzed = int(success.sum())

    detected = success & np.isfinite(sigma) & (sigma >= sigma_threshold)

    n_detected = int(detected.sum())

    return n_analyzed, n_detected


def check_catalog_compatibility(reference, other, reference_path, other_path):
    reference_names = set(reference)
    other_names = set(other)

    if reference_names != other_names:
        raise ValueError(
            "Catalog groups differ between input files:\n"
            f"{reference_path}: {sorted(reference_names)}\n"
            f"{other_path}: {sorted(other_names)}"
        )

    for catalog in reference_names:
        ref_table = reference[catalog]
        other_table = other[catalog]

        if "Source_Name" not in ref_table.colnames:
            continue

        ref_sources = set(str(v) for v in ref_table["Source_Name"])
        other_sources = set(str(v) for v in other_table["Source_Name"])

        if ref_sources != other_sources:
            raise ValueError(
                f"Source population for catalog {catalog!r} differs between "
                f"{reference_path} and {other_path}."
            )


def write_composition_table(
    output,
    catalogs,
    catalog_labels,
):
    summaries = {name: summarize_catalog(table) for name, table in catalogs.items()}

    catalog_order = {"4FGL": 0, "3FHL": 1, "4FHL": 2}
    names = sorted(catalogs, key=lambda name: catalog_order.get(name, 3))

    labels = {**catalog_labels, "4FGL": "4FGL-DR4"}
    header = " & ".join(
        rf"\textbf{{{glossary_table_label(label)}}}"
        for label in ["Catalog"] + [labels.get(name, name) for name in names]
    )

    def row(label, key, denominator_key=None):
        values = []

        for name in names:
            summary = summaries[name]
            n = summary[key]

            if denominator_key is None:
                values.append(str(n))
            else:
                values.append(percent_string(n, summary[denominator_key]))

        if label.startswith(r"\quad"):
            row_end = r" \\[-2pt]"
        else:
            label = rf"\textbf{{{label}}}"
            row_end = r" \\"

        return "        " + label + " & " + " & ".join(values) + row_end

    lines = [
        r"\begin{table}",
        r"    \centering",
        r"    \caption{",
        r"        Composition of the analyzed Fermi-\acrshort{lat} source catalogs after",
        r"        applying the \acrshort{ctao}-North visibility selection. Percentages for",
        r"        observable sources refer to the complete catalog. Source-origin",
        r"        fractions refer to the observable subset. Extragalactic",
        r"        source-class and redshift fractions refer to the observable",
        r"        extragalactic population.",
        r"    }",
        r"    \label{tab:fermi_catalog_composition}",
        r"    \renewcommand{\arraystretch}{0.9}",
        rf"    \begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}l{'r' * len(names)}@{{}}}}",
        r"        \toprule",
        f"        {header} \\\\",
        r"        \midrule",
        row(r"$\boldsymbol{N}_{\mathbf{src}}$", "n_total"),
        row(
            r"Observable from \glsentryshort{ctao}-North",
            "n_observable",
            "n_total",
        ),
        r"        \addlinespace[2pt]",
        rf"        \multicolumn{{{len(names) + 1}}}{{@{{}}l@{{}}}}{{\textbf{{Source origin}}}} \\",
        row(
            r"\quad Galactic",
            "n_galactic",
            "n_observable",
        ),
        row(
            r"\quad Extragalactic",
            "n_extragalactic",
            "n_observable",
        ),
        row(
            r"\quad Unknown",
            "n_unknown",
            "n_observable",
        ),
        r"        \addlinespace[2pt]",
        rf"        \multicolumn{{{len(names) + 1}}}{{@{{}}l@{{}}}}{{\textbf{{Observable extragalactic source classes}}}} \\",
        row(
            r"\quad \glsentryshort{bllac}",
            "n_bll",
            "n_extragalactic",
        ),
        row(
            r"\quad \glsentryshort{fsrq}",
            "n_fsrq",
            "n_extragalactic",
        ),
        row(
            r"\quad Other",
            "n_other_egal",
            "n_extragalactic",
        ),
        r"        \addlinespace[2pt]",
        rf"        \multicolumn{{{len(names) + 1}}}{{@{{}}l@{{}}}}{{\textbf{{Observable extragalactic redshift information}}}} \\",
        row(
            r"\quad Measured redshift",
            "n_measured",
            "n_extragalactic",
        ),
        row(
            r"\quad Redshift prior",
            "n_prior",
            "n_extragalactic",
        ),
        row(
            r"\quad No usable redshift",
            "n_no_redshift",
            "n_extragalactic",
        ),
        r"        \bottomrule",
        r"    \end{tabular*}",
        r"\end{table}",
        "",
    ]

    output.write_text("\n".join(lines))


def write_detectability_table(
    output,
    catalog_names,
    catalog_labels,
    analyses,
    subarray_labels,
    obstime,
    sigma_threshold,
    redshift_scenario,
):
    catalog_labels = {**catalog_labels, "4FGL": "4FGL"}
    header = " & ".join(
        [r"\textbf{Array configuration}"]
        + [
            rf"\textbf{{{glossary_table_label(catalog_labels.get(name, name))}}}"
            for name in catalog_names
        ]
    )

    lines = [
        r"\begin{table}",
        r"    \centering",
        r"    \caption{",
        r"        Number of successfully analyzed Fermi-\acrshort{lat} sources reaching "
        rf"        an expected Asimov significance of at least ${sigma_threshold:g}\sigma$ after "
        rf"        \SI{{{obstime:g}}}{{\hour}} for the investigated \acrshort{{ctao}}-North "
        rf"        array configurations. Percentages refer to the successfully "
        rf"        analyzed sources of the respective catalog. For sources "
        rf"        without a measured redshift, the $z_{{\mathrm{{{redshift_scenario}}}}}$ "
        rf"        redshift-prior scenario is used. Values at observation times "
        rf"        other than \SI{{50}}{{\hour}} are obtained by scaling the "
        rf"        \SI{{50}}{{\hour}} Asimov significance with $\sqrt{{T}}$ while "
        r"        keeping the \SI{50}{\hour} \acrshort{irf} and optimized cuts fixed.",
        r"    }",
        r"    \label{tab:fermi_catalog_detectability}",
        rf"    \begin{{tabular}}{{l{'r' * len(catalog_names)}}}",
        r"        \toprule",
        f"        {header} \\\\",
        r"        \midrule",
    ]

    for label, catalogs in zip(subarray_labels, analyses, strict=True):
        values = []

        for catalog in catalog_names:
            n_analyzed, n_detected = summarize_detectability(
                catalogs[catalog],
                obstime=obstime,
                sigma_threshold=sigma_threshold,
                redshift_scenario=redshift_scenario,
            )

            values.append(percent_string(n_detected, n_analyzed))

        lines.append(
            rf"        \textbf{{{glossary_table_label(label)}}} & "
            + " & ".join(values)
            + r" \\"
        )

    lines.extend(
        [
            r"        \bottomrule",
            r"    \end{tabular}",
            r"\end{table}",
            "",
        ]
    )

    output.write_text("\n".join(lines))


def main():
    args = parse_args()

    if args.subarray_labels is None:
        subarray_labels = [path.stem.replace("_", r"\_") for path in args.inputs]
    else:
        if len(args.subarray_labels) != len(args.inputs):
            raise ValueError(
                "The number of --subarray-labels must match the number "
                "of input HDF5 files."
            )

        subarray_labels = args.subarray_labels

    catalog_labels = parse_catalog_labels(args.catalog_label)

    analyses = [read_catalogs(path) for path in args.inputs]

    reference = analyses[0]

    for path, catalogs in zip(
        args.inputs[1:],
        analyses[1:],
        strict=True,
    ):
        check_catalog_compatibility(
            reference,
            catalogs,
            args.inputs[0],
            path,
        )

    catalog_names = list(reference)

    output_prefix = args.output_prefix
    output_prefix.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    composition_output = output_prefix.with_name(
        output_prefix.name + "_composition.tex"
    )

    detectability_output = output_prefix.with_name(
        output_prefix.name + "_detectability.tex"
    )

    # Catalog composition is independent of the subarray, so use the first file.
    write_composition_table(
        composition_output,
        catalogs=reference,
        catalog_labels=catalog_labels,
    )

    write_detectability_table(
        detectability_output,
        catalog_names=catalog_names,
        catalog_labels=catalog_labels,
        analyses=analyses,
        subarray_labels=subarray_labels,
        obstime=args.obstime,
        sigma_threshold=args.sigma_threshold,
        redshift_scenario=args.redshift_scenario,
    )

    print(f"Wrote {composition_output}")
    print(f"Wrote {detectability_output}")


if __name__ == "__main__":
    main()
