import argparse
import re
from collections import defaultdict
from dataclasses import dataclass, field
from html import unescape
from itertools import combinations
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord, search_around_sky
from astropy.table import QTable

from scripts.fermi.latex_table_labels import glossary_table_label
from scripts.fermi.tevcat import read_tevcat_catalog, tevcat_position


PRIOR_REDSHIFT_SOURCES = {"prior_bll", "prior_fsrq"}


@dataclass(slots=True)
class FitRecord:
    catalog: str
    catalog_label: str
    source_name: str
    row: object
    coord: SkyCoord
    t5_by_array: dict[str, float]
    t5_scenarios_by_array: dict[str, dict[str, float]] = field(default_factory=dict)


@dataclass(slots=True)
class TeVCatSource:
    name: str
    names: set[str]
    coord: SkyCoord | None
    extension_deg: float
    tolerance_deg: float


@dataclass(slots=True)
class TeVCatMatch:
    record: FitRecord
    source: TeVCatSource
    separation_deg: float
    score: float
    priority: int

    @property
    def method(self):
        return ("Association", "Name", "Position")[self.priority]


def normalize_string(value) -> str:
    if np.ma.is_masked(value):
        return ""
    if isinstance(value, bytes):
        value = value.decode()
    text = str(value).strip()
    if text.lower() in {"", "--", "nan", "none", "masked"}:
        return ""
    return text


def normalize_name(value) -> str:
    text = normalize_string(value).lower()
    text = text.translate(str.maketrans("−–—", "---"))
    text = re.sub(r"(?<![0-9])\.|\.(?![0-9])", "", text)
    return re.sub(r"[^a-z0-9.+-]+", "", text)


def latex_escape(text) -> str:
    text = str(text)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def find_column(table, candidates, *, required=True):
    lookup = {name.lower(): name for name in table.colnames}
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    if required:
        raise ValueError(
            f"Could not find any of columns {candidates!r} in {table.colnames!r}"
        )
    return None


def row_value(row, candidates, default=None):
    lookup = {name.lower(): name for name in row.colnames}
    for candidate in candidates:
        name = lookup.get(candidate.lower())
        if name is not None:
            value = row[name]
            if not np.ma.is_masked(value):
                return value
    return default


def scalar_float(value, unit=None):
    if value is None or np.ma.is_masked(value):
        return np.nan

    try:
        quantity = u.Quantity(value)
    except Exception:
        try:
            return float(value)
        except (TypeError, ValueError):
            return np.nan

    filled = np.ma.filled(quantity.value, np.nan)
    arr = np.asarray(filled)
    if arr.size != 1:
        return np.nan

    if unit is not None:
        unit = u.Unit(unit)
        if quantity.unit == u.dimensionless_unscaled:
            return float(arr.item())
        try:
            return float(quantity.to_value(unit))
        except u.UnitConversionError:
            return np.nan

    return float(arr.item())


def source_position(row):
    ra = scalar_float(row_value(row, ["RAJ2000", "RA", "ra_deg"]), u.deg)
    dec = scalar_float(row_value(row, ["DEJ2000", "DEC", "dec_deg"]), u.deg)
    if not np.isfinite(ra) or not np.isfinite(dec):
        raise ValueError("Source row has no finite RA/Dec position")
    return SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs")


def effective_obstime(row, scenario="med"):
    status = normalize_string(row_value(row, ["status"], default="success")).lower()
    if status and status != "success":
        return np.nan

    z_source = normalize_string(row_value(row, ["z_source"], default="")).lower()
    if z_source in PRIOR_REDSHIFT_SOURCES:
        value = row_value(row, [f"obstime_5s_z_{scenario}"])
    else:
        value = row_value(row, ["obstime_5s"])

    result = scalar_float(value, u.h)
    if np.isfinite(result) and result > 0:
        return result
    return np.nan


def index_by_source_name(table):
    source_col = find_column(table, ["Source_Name"])
    result = {}
    for row in table:
        source_name = normalize_string(row[source_col])
        if source_name in result:
            raise ValueError(f"Duplicate Source_Name in table: {source_name}")
        result[source_name] = row
    return result


def load_fermi_records(
    input_files,
    array_configs,
    catalog_groups,
    catalog_labels,
    full_array,
    redshift_scenario,
):
    tables = {}
    for config, path in zip(array_configs, input_files, strict=True):
        tables[config] = {}
        for group in catalog_groups:
            tables[config][group] = QTable.read(
                path,
                path=f"/{group}",
                format="hdf5",
            )

    if full_array not in tables:
        raise ValueError(f"Unknown full-array configuration: {full_array}")

    records = []
    for group, label in zip(catalog_groups, catalog_labels, strict=True):
        reference = tables[full_array][group]
        reference_index = index_by_source_name(reference)
        indexes = {
            config: index_by_source_name(tables[config][group])
            for config in array_configs
        }

        reference_names = set(reference_index)
        for config, index in indexes.items():
            if set(index) != reference_names:
                raise ValueError(
                    f"Source population for catalog {group!r} differs in {config!r}"
                )

        for source_name, row in reference_index.items():
            t5_scenarios = {
                config: {
                    scenario: effective_obstime(
                        indexes[config][source_name], scenario=scenario
                    )
                    for scenario in ("low", "med", "high")
                }
                for config in array_configs
            }
            t5 = {
                config: scenarios[redshift_scenario]
                for config, scenarios in t5_scenarios.items()
            }
            records.append(
                FitRecord(
                    catalog=group,
                    catalog_label=label,
                    source_name=source_name,
                    row=row,
                    coord=source_position(row),
                    t5_by_array=t5,
                    t5_scenarios_by_array=t5_scenarios,
                )
            )

    return records


FERMI_COUNTERPART_COLUMNS = {
    "4FGL": ("ASSOC1", "ASSOC2"),
    "3FHL": ("ASSOC1", "ASSOC2"),
    "4FHL": ("ASSOC",),
}
FERMI_CROSS_REFERENCE_COLUMNS = {
    "4FGL": {"3FHL": ("ASSOC_FHL",)},
    "3FHL": {},
    "4FHL": {"4FGL": ("4FGL",), "3FHL": ("3FHL",)},
}
FERMI_LOCALIZATION_COLUMNS = {
    "4FGL": "Conf_95_SemiMajor",
    "3FHL": "Conf_95_SemiMajor",
    "4FHL": "Pos_err_95",
}
TEVCAT_ASSOCIATION_COLUMNS = {
    "4FGL": ("ASSOC_TEV",),
    "3FHL": ("ASSOC_TEV", "TeVCat_Name"),
    "4FHL": ("TeV",),
}


def split_names(value):
    text = normalize_string(value)
    return {
        name for part in re.split(r"[,;|\n]", text)
        if (name := normalize_name(part))
    }


def association_names(record, columns):
    return set().union(
        *(split_names(row_value(record.row, [column])) for column in columns)
    )


def lat_r95(record):
    column = FERMI_LOCALIZATION_COLUMNS[record.catalog]
    radius = scalar_float(row_value(record.row, [column]), u.deg)
    return radius if np.isfinite(radius) and radius > 0 else np.nan


def group_candidate_records(records, full_array, max_obstime):
    """Match the full LAT population before applying the exposure selection."""
    records = sorted(records, key=lambda record: (record.catalog, record.source_name))
    by_catalog = defaultdict(list)
    by_name = {}
    by_counterpart = defaultdict(list)
    cross_references = []
    counterparts = []
    radii = np.array([lat_r95(record) for record in records])

    for index, record in enumerate(records):
        by_catalog[record.catalog].append(index)
        key = (record.catalog, normalize_name(record.source_name))
        if key in by_name:
            raise ValueError(f"Duplicate normalized LAT source name: {record.source_name}")
        by_name[key] = index
        counterparts.append(
            association_names(record, FERMI_COUNTERPART_COLUMNS[record.catalog])
        )
        for name in counterparts[-1]:
            by_counterpart[name].append(index)
        cross_references.append({
            catalog: {
                name for name in association_names(record, columns)
                if name.startswith(f"{catalog.lower()}j")
            }
            for catalog, columns in FERMI_CROSS_REFERENCE_COLUMNS[record.catalog].items()
        })

    explicit = set()
    for index, references in enumerate(cross_references):
        for catalog, names in references.items():
            for name in names:
                target = by_name.get((catalog, name))
                if target is not None:
                    explicit.add(tuple(sorted((index, target))))

    shared = {
        (left, right)
        for indices in by_counterpart.values()
        for left, right in combinations(indices, 2)
        if records[left].catalog != records[right].catalog
    }

    positional = set()
    for left, right in combinations(by_catalog.values(), 2):
        left = np.array(left)[np.isfinite(radii[left])]
        right = np.array(right)[np.isfinite(radii[right])]
        if not len(left) or not len(right):
            continue
        max_radius = np.hypot(radii[left].max(), radii[right].max())
        neighbors = search_around_sky(
            SkyCoord([records[i].coord for i in left]),
            SkyCoord([records[i].coord for i in right]),
            max_radius * u.deg,
        )
        for i, j, separation in zip(
            left[neighbors[0]], right[neighbors[1]], neighbors[2].deg, strict=True
        ):
            radius = np.hypot(radii[i], radii[j])
            if separation <= radius and not (
                counterparts[i] and counterparts[j]
                and counterparts[i].isdisjoint(counterparts[j])
            ):
                positional.add((i, j))

    def conflicts(i, j):
        for source, target in ((i, j), (j, i)):
            record = records[target]
            references = cross_references[source].get(record.catalog)
            if references and references != {normalize_name(record.source_name)}:
                return True
        return False

    explicit = {(i, j) for i, j in explicit if not conflicts(i, j)}
    corroborated = {
        (source, records[target].catalog)
        for i, j in explicit & shared
        for source, target in ((i, j), (j, i))
    }
    pairs = {}
    for i, j in explicit | shared | positional:
        if conflicts(i, j):
            continue
        # A shared counterpart can resolve a catalog reference used for
        # several components, such as the Crab pulsar and nebula.
        if (
            (i, j) in explicit
            and counterparts[i]
            and counterparts[j]
            and counterparts[i].isdisjoint(counterparts[j])
            and (
                (i, records[j].catalog) in corroborated
                or (j, records[i].catalog) in corroborated
            )
        ):
            continue
        if (i, j) in explicit:
            priority = 0
        elif (i, j) in shared:
            priority = 1
        else:
            priority = 2
        radius = np.hypot(radii[i], radii[j])
        separation = records[i].coord.separation(records[j].coord).deg
        score = separation / radius if np.isfinite(radius) else np.inf
        pairs[i, j] = (priority, score)

    groups = {i: [i] for i in range(len(records))}
    membership = list(groups)
    for i, j in sorted(pairs, key=lambda pair: (*pairs[pair], pair)):
        left, right = membership[i], membership[j]
        if left == right:
            continue
        # Every cross-pair must have compatible evidence. Same-catalog pairs
        # have no edge, so chains cannot give a group two fits from one catalog.
        if all(
            tuple(sorted((a, b))) in pairs for a in groups[left] for b in groups[right]
        ):
            for member in groups[right]:
                membership[member] = left
            groups[left].extend(groups.pop(right))

    return [
        [records[i] for i in members]
        for members in groups.values()
        if any(0 < records[i].t5_by_array[full_array] <= max_obstime for i in members)
    ]


# Crimea denotes GT-48, Durham denotes Mark 6, and Telescope Array
# denotes the Utah Seven Telescope Array in TeVCat's discovery records.
IACT_DISCOVERERS = {
    "cangaroo", "crimea", "durham", "fact", "hegra", "hess", "lst1", "magic",
    "telescopearray", "veritas", "whipple",
}
EAS_DISCOVERERS = {"argoybj", "hawc", "lhaaso", "milagro", "tibet", "tibetasgamma"}
DIFFUSE_TEVCAT_ENTRIES = {"galacticcentreridge", "milagrodiffuse"}
# Historical names used in the LAT catalogs and documented on the
# corresponding TeVCat source pages (74 and 228).
TEVCAT_ALIASES = {
    "crab": "Crab Nebula",
    "verj2016+371": "VER J2016+372",
}


def tevcat_tolerance(discoverer):
    name = re.sub(r"[^a-z0-9]", "", normalize_string(discoverer).lower())
    if name in IACT_DISCOVERERS:
        return 0.05
    if name in EAS_DISCOVERERS:
        return 0.30
    return np.nan


def load_tevcat(path):
    """Load the TeVCat sources used for LAT cross-matching."""
    sources = []
    for row in read_tevcat_catalog(path):
        name = normalize_string(row["canonical_name"])
        if normalize_name(name) in DIFFUSE_TEVCAT_ENTRIES:
            continue
        if not name:
            raise ValueError(f"{path}: TeVCat source {row['id']} has no canonical name")

        names = {normalize_name(name), normalize_name(row["catalog_name"])}
        names.update(split_names(re.sub(
            r"<br\s*/?>", "\n", unescape(normalize_string(row.get("other_names"))),
            flags=re.IGNORECASE,
        )))
        names.update(split_names(TEVCAT_ALIASES.get(normalize_name(name))))
        names.discard("")
        try:
            coord = tevcat_position(row)
        except ValueError:
            coord = None
            print(f"TeVCat {name}: invalid coordinates; name matching only")

        sizes = [scalar_float(row.get(key), u.deg) for key in ("size_x", "size_y")]
        ext = normalize_string(row.get("ext"))
        extension = np.nan
        if ext == "0":
            extension = 0.0
        elif ext == "1":
            # Use the larger reported angular scale in degrees. TeVCat mixes
            # radial model parameters (e.g. disk radii and Gaussian widths).
            extension = max(
                (size for size in sizes if np.isfinite(size) and size > 0),
                default=np.nan,
            )

        tolerance = tevcat_tolerance(row.get("observatory_name"))
        sources.append(TeVCatSource(name, names, coord, extension, tolerance))

    if not sources:
        raise ValueError(f"{path}: no sources in the adopted TeVCat samples")
    print(
        f"Loaded {len(sources)} TeVCat sources; "
        f"{sum(source.coord is None for source in sources)} without coordinates, "
        f"{sum(not np.isfinite(source.extension_deg) for source in sources)} "
        "without a usable extension, "
        f"{sum(not np.isfinite(source.tolerance_deg) for source in sources)} "
        "without a classified discovery instrument"
    )
    return sources


def match_tevcat(record, sources, separations):
    explicit_names = association_names(record, TEVCAT_ASSOCIATION_COLUMNS[record.catalog])
    other_names = association_names(record, FERMI_COUNTERPART_COLUMNS[record.catalog])
    other_names.add(normalize_name(record.source_name))
    r95 = lat_r95(record)
    by_evidence = defaultdict(list)
    for source, separation in zip(sources, separations, strict=True):
        radius = source.extension_deg + np.hypot(r95, source.tolerance_deg)
        score = (
            separation / radius
            if np.isfinite(radius) and np.isfinite(separation)
            else np.inf
        )
        if explicit_names & source.names:
            by_evidence[0].append((source, separation, score))
        if other_names & source.names:
            by_evidence[1].append((source, separation, score))
        if score <= 1:
            by_evidence[2].append((source, separation, score))

    if explicit_names and 0 not in by_evidence:
        print(f"TeVCat association unavailable for {record.source_name}; using fallback")
    for priority, matches in sorted(by_evidence.items()):
        if len(matches) == 1:
            source, separation, score = matches[0]
            return [TeVCatMatch(record, source, separation, score, priority)]

        best = min(match[2] for match in matches)
        # Shared names can designate several TeV components. Resolve them
        # only with a unique, admissible positional match.
        ranked = [
            match for match in matches
            if match[2] <= 1 and np.isclose(match[2], best, rtol=0, atol=1e-12)
        ]
        if len(ranked) != 1:
            names = ", ".join(sorted(source.name for source, _, _ in matches))
            print(f"Ambiguous TeVCat match for {record.source_name}: {names}")
        if len(ranked) == 1 or priority == 2:
            return [
                TeVCatMatch(record, source, separation, score, priority)
                for source, separation, score in ranked
            ]
    return []


def filter_tevcat_unmatched(groups, sources):
    kept = []
    excluded = []
    has_coord = np.array([source.coord is not None for source in sources])
    coords = None
    if has_coord.any():
        coords = SkyCoord([source.coord for source in sources if source.coord is not None])
    separations = np.full(len(sources), np.nan)
    for group in groups:
        matches = []
        for record in group:
            if coords is not None:
                separations[has_coord] = record.coord.separation(coords).deg
            matches.extend(match_tevcat(record, sources, separations))
        if matches:
            excluded.append((group, matches))
        else:
            kept.append(group)
    return kept, excluded


def preferred_record(group, catalog_priority):
    priority = {catalog: i for i, catalog in enumerate(catalog_priority)}
    return min(group, key=lambda record: priority.get(record.catalog, 999))


def source_class(record):
    return (
        normalize_string(row_value(record.row, ["CLASS1", "CLASS"], default="--"))
        or "--"
    ).lower()


def redshift_text(record):
    z_source = normalize_string(row_value(record.row, ["z_source"], default="")).lower()

    if z_source == "galactic_zero":
        return "$0$"

    if z_source == "measured":
        z = scalar_float(row_value(record.row, ["z_measured", "Redshift"]))
        return f"${z:.3f}$" if np.isfinite(z) else "--"

    if z_source in PRIOR_REDSHIFT_SOURCES:
        low = scalar_float(row_value(record.row, ["z_q_low"]))
        med = scalar_float(row_value(record.row, ["z_q_med"]))
        high = scalar_float(row_value(record.row, ["z_q_high"]))
        if all(np.isfinite(value) for value in [low, med, high]):
            return rf"${med:.3f}\,[{low:.3f},{high:.3f}]^{{\dagger}}$"

    return "--"


def max_visible_hours(record):
    return scalar_float(row_value(record.row, ["max_obstime"]), u.h)


def format_number(value, digits=1):
    if not np.isfinite(value):
        return "--"
    if abs(value) < 1:
        return f"{value:.2f}"
    return f"{value:.{digits}f}"


def format_t5(value, threshold=None):
    if not np.isfinite(value):
        return "--"
    text = r"\textless{}0.005" if 0 < value < 0.005 else format_number(value)
    if threshold is not None and value <= threshold:
        return rf"\textbf{{{text}}}"
    return text


def observation_time_text(record, config, threshold):
    central = format_t5(record.t5_by_array[config], threshold)
    z_source = normalize_string(row_value(record.row, ["z_source"], default="")).lower()
    if z_source not in PRIOR_REDSHIFT_SOURCES:
        return central

    scenarios = record.t5_scenarios_by_array.get(config, {})
    low = format_t5(scenarios.get("low", np.nan), threshold)
    high = format_t5(scenarios.get("high", np.nan), threshold)
    return rf"\shortstack[r]{{{central}\\[-0.2ex]{{\scriptsize [{low}, {high}]}}}}"


def mean_full_array_obstime(group, full_array):
    """Average finite central-scenario times across the available catalog fits."""
    values = [
        record.t5_by_array[full_array]
        for record in group
        if np.isfinite(record.t5_by_array[full_array])
    ]
    return float(np.mean(values)) if values else np.inf


def group_sort_key(group, full_array):
    values = [
        record.t5_by_array[full_array]
        for record in group
        if np.isfinite(record.t5_by_array[full_array])
    ]
    return min(values, default=np.inf)


def write_candidate_ecsv(
    candidates,
    excluded,
    output,
    catalog_groups,
    catalog_priority,
    full_array,
):
    """Write the detectable pool and identify the groups matched to TeVCat."""
    pool = [(group, False) for group in candidates]
    pool.extend((group, True) for group, _ in excluded)
    catalog_order = {catalog: i for i, catalog in enumerate(catalog_groups)}
    rows = []
    for group, in_tevcat in sorted(
        pool, key=lambda item: mean_full_array_obstime(item[0], full_array)
    ):
        preferred = preferred_record(group, catalog_priority)
        records = sorted(
            group, key=lambda record: catalog_order.get(record.catalog, 999)
        )
        names = {record.catalog: record.source_name for record in records}
        z_sources = sorted(
            {
                normalize_string(
                    row_value(record.row, ["z_source"], default="")
                ).lower()
                for record in records
                if normalize_string(
                    row_value(record.row, ["z_source"], default="")
                )
            }
        )
        row = {
            "source_name": preferred.source_name,
            "catalogs": ",".join(record.catalog for record in records),
            "ra": preferred.coord.ra.to_value(u.deg),
            "dec": preferred.coord.dec.to_value(u.deg),
            "z_source": ",".join(z_sources),
            "has_redshift_prior": any(
                source in PRIOR_REDSHIFT_SOURCES for source in z_sources
            ),
            "in_tevcat": in_tevcat,
            "min_obstime_full_array": group_sort_key(group, full_array),
            "mean_obstime_full_array": mean_full_array_obstime(group, full_array),
        }
        for catalog in catalog_groups:
            row[f"source_name_{catalog}"] = names.get(catalog, "")
            record = next(
                (record for record in records if record.catalog == catalog), None
            )
            row[f"status_{catalog}"] = (
                normalize_string(
                    row_value(record.row, ["status"], default="")
                ).lower()
                if record is not None
                else ""
            )
        rows.append(row)

    if rows:
        table = QTable(rows=rows)
    else:
        table = QTable(
            {
                "source_name": np.array([], dtype="U1"),
                "catalogs": np.array([], dtype="U1"),
                "ra": np.array([], dtype=float),
                "dec": np.array([], dtype=float),
                "z_source": np.array([], dtype="U1"),
                "has_redshift_prior": np.array([], dtype=bool),
                "in_tevcat": np.array([], dtype=bool),
                "min_obstime_full_array": np.array([], dtype=float),
                "mean_obstime_full_array": np.array([], dtype=float),
                **{
                    f"source_name_{catalog}": np.array([], dtype="U1")
                    for catalog in catalog_groups
                },
                **{
                    f"status_{catalog}": np.array([], dtype="U1")
                    for catalog in catalog_groups
                },
            }
        )
    table["ra"].unit = u.deg
    table["dec"].unit = u.deg
    table["min_obstime_full_array"].unit = u.h
    table["mean_obstime_full_array"].unit = u.h
    table.meta["description"] = (
        "One row per grouped Fermi-LAT source satisfying the full-array "
        "detectability criterion before TeVCat filtering."
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    table.write(output, format="ascii.ecsv", overwrite=True)


def write_latex_table(
    groups,
    output,
    catalog_groups,
    catalog_priority,
    array_configs,
    array_labels,
    full_array,
    max_obstime,
    redshift_scenario,
):
    catalog_order = {catalog: i for i, catalog in enumerate(catalog_priority)}
    groups = sorted(
        groups, key=lambda group: mean_full_array_obstime(group, full_array)
    )

    header_arrays = " & ".join(
        glossary_table_label(latex_escape(label)) for label in array_labels
    )

    n_columns = 4 + len(array_configs)

    column_spec = "lllr" + "r" * len(array_configs)
    header = [
        rf"\multicolumn{{4}}{{c}}{{}} & \multicolumn{{{len(array_configs)}}}{{c}}{{$T_{{\mathrm{{obs}}}}(5\sigma)$ / h}} \\",
        rf"\cmidrule(lr){{5-{n_columns}}}",
        r"Source & Class & Redshift & \shortstack[r]{$T_{\mathrm{vis,yr}}$\\ / h} & "
        + header_arrays
        + r" \\",
    ]

    lines = [
        r"\begin{landscape}",
        r"\small",
        r"\setlength{\tabcolsep}{3.5pt}",
        # Use longtable's measured column widths from the previous LaTeX pass.
        # The landscape environment keeps the caption override local.
        r"\makeatletter",
        r"\setlength{\LTcapwidth}{\linewidth}",
        r"\@ifundefined{LT@\romannumeral\numexpr\c@LT@tables+1\relax}{}{",
        r"  \setlength{\LTcapwidth}{0pt}",
        r"  \let\fermiSavedLTentry\LT@entry",
        r"  \def\LT@entry#1#2{\addtolength{\LTcapwidth}{#2}}",
        r"  \csname LT@\romannumeral\numexpr\c@LT@tables+1\relax\endcsname",
        r"  \let\LT@entry\fermiSavedLTentry",
        r"}",
        r"\makeatother",
        r"\setlength{\LTcapwidth}{0.85\LTcapwidth}",
        r"\captionsetup{width=\LTcapwidth}",
        rf"\begin{{longtable}}{{{column_spec}}}",
        r"\caption{Candidate Fermi-\acrshort{lat} sources without an identified TeVCat counterpart. A source is included if at least one available Fermi spectral fit predicts a $5\sigma$ detection with the full \acrshort{ctao}-North array within "
        + rf"\SI{{{max_obstime:g}}}{{\hour}}. "
        + rf"For sources using an empirical redshift prior, the central observation time uses $z_{{\mathrm{{{redshift_scenario}}}}}$; bracketed times below it correspond to $z_{{\mathrm{{low}}}}$ and $z_{{\mathrm{{high}}}}$, respectively, and are scenario predictions rather than confidence bounds. These estimates scale the \SI{{50}}{{\hour}} Asimov significance with $\sqrt{{T}}$, keeping the \SI{{50}}{{\hour}} \acrshort{{irf}} and its optimized cuts fixed. $^\dagger$ denotes the median redshift with the adopted low/high prior quantiles. Bold observation times satisfy the \SI{{{max_obstime:g}}}{{\hour}} criterion. "
        + r"Source blocks are sorted by the arithmetic mean of the finite central-scenario full-array times across their available catalog fits. Within each block, catalog entries follow the order "
        + ", ".join(
            glossary_table_label(latex_escape(catalog), link=True)
            for catalog in catalog_priority
        )
        + r"; subsequent source names are indented and alternating shading distinguishes source blocks. Class labels are displayed in lowercase without distinguishing catalog identification from association status. $T_{\mathrm{vis,yr}}$ is the total time in one year during which the Sun is below $-18^{\circ}$ and the source is above $60^{\circ}$ in altitude at \acrshort{ctao}-North."
        + r"}\label{tab:fermi_candidate_sources}\\",
        r"\toprule",
        *header,
        r"\midrule",
        r"\endfirsthead",
        rf"\multicolumn{{{n_columns}}}{{c}}{{\tablename\ \thetable{{}} -- continued}}\\",
        r"\toprule",
        *header,
        r"\midrule",
        r"\endhead",
        r"\midrule",
        rf"\multicolumn{{{n_columns}}}{{r}}{{Continued on next page}}\\",
        r"\endfoot",
        r"\bottomrule",
        r"\endlastfoot",
    ]

    for group_index, group in enumerate(groups):
        group = sorted(group, key=lambda record: catalog_order.get(record.catalog, 999))
        for i, record in enumerate(group):
            source_cell = latex_escape(record.source_name.replace("_", " "))
            if i > 0:
                source_cell = r"\hspace*{1em}" + source_cell
            class_cell = latex_escape(source_class(record))
            z_cell = redshift_text(record)
            vis_cell = format_number(max_visible_hours(record))
            t_cells = [
                observation_time_text(record, config, max_obstime)
                for config in array_configs
            ]

            if group_index % 2 == 0:
                lines.append(r"\rowcolor{black!5}")
            lines.append(
                " & ".join(
                    [source_cell, class_cell, z_cell, vis_cell, *t_cells]
                )
                + r" \\"
            )

        lines.append(r"\addlinespace")

    lines.extend(
        [
            r"\end{longtable}",
            r"\normalsize",
            r"\end{landscape}",
            "",
        ]
    )

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines))


def write_excluded_latex_table(
    excluded,
    output,
    catalog_groups,
    catalog_priority,
    full_array,
    max_obstime,
):
    """Document source groups matched to TeVCat."""
    catalog_order = {catalog: i for i, catalog in enumerate(catalog_groups)}
    excluded = sorted(excluded, key=lambda item: group_sort_key(item[0], full_array))

    n_columns = 7
    lines = [
        r"\begin{landscape}",
        r"\small",
        r"\setlength{\tabcolsep}{3.5pt}",
        # Use the same caption width as the candidate table, relative to the
        # column widths measured by longtable on the previous LaTeX pass.
        r"\makeatletter",
        r"\setlength{\LTcapwidth}{\linewidth}",
        r"\@ifundefined{LT@\romannumeral\numexpr\c@LT@tables+1\relax}{}{",
        r"  \setlength{\LTcapwidth}{0pt}",
        r"  \let\fermiSavedLTentry\LT@entry",
        r"  \def\LT@entry#1#2{\addtolength{\LTcapwidth}{#2}}",
        r"  \csname LT@\romannumeral\numexpr\c@LT@tables+1\relax\endcsname",
        r"  \let\LT@entry\fermiSavedLTentry",
        r"}",
        r"\makeatother",
        r"\setlength{\LTcapwidth}{0.85\LTcapwidth}",
        r"\captionsetup{width=\LTcapwidth}",
        r"\begin{longtable}{llllrlr}",
        r"\caption{Fermi-\acrshort{lat} source groups excluded from the candidate sample "
        r"because at least one member matched a TeVCat source. "
        r"All listed groups contain at least one Fermi spectral fit predicting "
        r"a $5\sigma$ detection with the full \acrshort{ctao}-North array within "
        + rf"\SI{{{max_obstime:g}}}{{\hour}}. "
        + r"The minimum observation time is taken over the available Fermi fits. "
        r"The table shows the highest-priority match for each \acrshort{lat} fit that matched. "
        r"The match type indicates an explicit association, a shared name, "
        r"or positional agreement. Equally ranked positional counterparts are listed.}"
        r"\label{tab:fermi_excluded_sources}\\",
        r"\toprule",
        r"Fermi source & Fermi fits & Matched fit & "
        r"TeVCat source & $\Delta\theta$ / deg & Match & $T_{5\sigma}^{\min}$ / h \\",
        r"\midrule",
        r"\endfirsthead",
        rf"\multicolumn{{{n_columns}}}{{c}}{{\tablename\ \thetable{{}} -- continued}}\\",
        r"\toprule",
        r"Fermi source & Fermi fits & Matched fit & "
        r"TeVCat source & $\Delta\theta$ / deg & Match & $T_{5\sigma}^{\min}$ / h \\",
        r"\midrule",
        r"\endhead",
        r"\midrule",
        rf"\multicolumn{{{n_columns}}}{{r}}{{Continued on next page}}\\",
        r"\endfoot",
        r"\bottomrule",
        r"\endlastfoot",
    ]

    for group, matches in excluded:
        preferred = preferred_record(group, catalog_priority)
        group_fits = sorted(
            group, key=lambda record: catalog_order.get(record.catalog, 999)
        )
        group_name = latex_escape(preferred.source_name.replace("_", " "))
        fit_catalogs = ", ".join(
            glossary_table_label(latex_escape(record.catalog)) for record in group_fits
        )
        min_obstime = format_t5(group_sort_key(group, full_array))
        ordered_matches = sorted(
            matches, key=lambda match: (match.priority, match.score, match.source.name)
        )
        for number, match in enumerate(ordered_matches):
            separation = match.separation_deg
            cells = [
                group_name if number == 0 else "",
                fit_catalogs if number == 0 else "",
                glossary_table_label(latex_escape(match.record.catalog)),
                latex_escape(match.source.name),
                f"{separation:.3f}" if np.isfinite(separation) else "--",
                match.method,
                min_obstime if number == 0 else "",
            ]
            lines.append(" & ".join(cells) + r" \\")

    lines.extend([r"\end{longtable}", r"\normalsize", r"\end{landscape}", ""])

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines))


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Create a LaTeX candidate table for Fermi sources detectable by "
            "CTAO-North without an identified TeVCat counterpart."
        )
    )

    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--array-configs", nargs="+", required=True)
    parser.add_argument("--array-labels", nargs="+", required=True)
    parser.add_argument("--catalog-groups", nargs="+", required=True)
    parser.add_argument("--catalog-labels", nargs="+", required=True)
    parser.add_argument("--catalog-priority", nargs="+", required=True)
    parser.add_argument(
        "--display-catalog-priority",
        nargs="+",
        help="Catalog order for display and naming; defaults to --catalog-priority. "
        "Does not change cross-catalog matching order.",
    )
    parser.add_argument("--full-array", required=True)

    parser.add_argument(
        "--tevcat", type=Path, required=True, help="Saved TeVCat catalog page."
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--ecsv-output",
        type=Path,
        help=(
            "Optional machine-readable candidate pool with one row per grouped "
            "source and a TeVCat match flag."
        ),
    )
    parser.add_argument(
        "--excluded-output",
        type=Path,
        help="Optional output LaTeX table documenting excluded source groups.",
    )
    parser.add_argument(
        "--count-output", type=Path, help="Optional LaTeX macro for the candidate count."
    )
    parser.add_argument("--max-obstime", type=float, default=50.0)
    parser.add_argument(
        "--redshift-scenario", choices=["low", "med", "high"], default="med"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if len(args.inputs) != len(args.array_configs):
        raise ValueError("--inputs and --array-configs must have the same length")
    if len(args.array_labels) != len(args.array_configs):
        raise ValueError("--array-labels and --array-configs must have the same length")
    if len(args.catalog_labels) != len(args.catalog_groups):
        raise ValueError(
            "--catalog-labels and --catalog-groups must have the same length"
        )
    if set(args.catalog_priority) != set(args.catalog_groups):
        raise ValueError("--catalog-priority must contain exactly --catalog-groups")
    display_catalog_priority = args.display_catalog_priority or args.catalog_priority
    if (
        len(display_catalog_priority) != len(args.catalog_groups)
        or set(display_catalog_priority) != set(args.catalog_groups)
    ):
        raise ValueError(
            "--display-catalog-priority must contain exactly --catalog-groups"
        )

    records = load_fermi_records(
        input_files=args.inputs,
        array_configs=args.array_configs,
        catalog_groups=args.catalog_groups,
        catalog_labels=args.catalog_labels,
        full_array=args.full_array,
        redshift_scenario=args.redshift_scenario,
    )

    groups = group_candidate_records(
        records=records,
        full_array=args.full_array,
        max_obstime=args.max_obstime,
    )
    sources = load_tevcat(args.tevcat)
    candidates, excluded = filter_tevcat_unmatched(groups, sources)

    if args.ecsv_output is not None:
        write_candidate_ecsv(
            candidates=candidates,
            excluded=excluded,
            output=args.ecsv_output,
            catalog_groups=args.catalog_groups,
            catalog_priority=display_catalog_priority,
            full_array=args.full_array,
        )
        print(f"Wrote {args.ecsv_output}")

    print(f"Candidate source groups before TeVCat filtering: {len(groups)}")
    print(f"Excluded due to a TeVCat match: {len(excluded)}")
    print(f"Remaining candidate source groups: {len(candidates)}")

    for group, matches in excluded:
        preferred = preferred_record(group, display_catalog_priority)
        for match in matches:
            print(
                f"  EXCLUDE {preferred.source_name}: {match.record.source_name} "
                f"matches {match.source.name} "
                f"({match.method}, sep={match.separation_deg:.3f} deg)"
            )

    write_latex_table(
        groups=candidates,
        output=args.output,
        catalog_groups=args.catalog_groups,
        catalog_priority=display_catalog_priority,
        array_configs=args.array_configs,
        array_labels=args.array_labels,
        full_array=args.full_array,
        max_obstime=args.max_obstime,
        redshift_scenario=args.redshift_scenario,
    )

    print(f"Wrote {args.output}")

    if args.excluded_output is not None:
        write_excluded_latex_table(
            excluded=excluded,
            output=args.excluded_output,
            catalog_groups=args.catalog_groups,
            catalog_priority=display_catalog_priority,
            full_array=args.full_array,
            max_obstime=args.max_obstime,
        )
        print(f"Wrote {args.excluded_output}")

    if args.count_output is not None:
        args.count_output.parent.mkdir(parents=True, exist_ok=True)
        args.count_output.write_text(
            rf"\newcommand{{\fermicandidatecount}}{{{len(candidates)}}}" + "\n"
        )
        print(f"Wrote {args.count_output}")


if __name__ == "__main__":
    main()
