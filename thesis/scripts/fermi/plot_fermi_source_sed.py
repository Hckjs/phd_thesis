#!/usr/bin/env python3
"""Plot a Fermi-LAT source SED and sensitivity references from finished outputs.

This script is independent of the sandsnake_dpps Python package. It reproduces
its Fermi source-model, EBL, flux-point, and sensitivity-plot conventions using
an already generated ``merged_source_catalogs.h5`` and 50 h benchmark FITS.
It neither runs the simulation/significance calculation nor changes input files.

Example
-------
python plot_fermi_source_sed.py \
    --catalog-source 4FGL '4FGL J0957.6+5523' \
    --analysis-dir /path/to/build/full_array \
    --resources-dir /path/to/sandsnake_dpps/resources \
    --output figures/4fgl_j0957_6p5523_sed.pdf

Requirements: numpy, astropy, matplotlib, gammapy, pyirf (and astropy's HDF5
support; ordinarily provided by h5py). For extragalactic sources, Gammapy's
EBL tables must be installed under resources/gammapy-data/ebl or configured
with --gammapy-data / GAMMAPY_DATA.
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import astropy.units as u

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch
from astropy.table import QTable
from gammapy.modeling.models import (
    EBLAbsorptionNormSpectralModel,
    ExpCutoffPowerLawNormSpectralModel,
    LogParabolaSpectralModel,
    PowerLawSpectralModel,
    SuperExpCutoffPowerLaw4FGLDR3SpectralModel,
)
from ..irfs.sensitivity_plots import (
    add_sensitivity_comparisons,
    read_sensitivity,
)
from ..plotting import CTAO_COLORS, FIGSIZE, SUBARRAY_LABELS

LOGGER = logging.getLogger("plot_fermi_source_sed")

CATALOGS = ("4FGL", "3FHL", "4FHL")
CATALOG_COLORS = {
    "4FHL": CTAO_COLORS["cherenkov_blue"],
    "3FHL": CTAO_COLORS["cosmic_azure"],
    "4FGL": CTAO_COLORS["cherenkov_cyan"],
}
SED_UNIT = u.Unit("erg cm-2 s-1")
REFERENCE_OBSTIME = 50  # hours; corresponds to the cuts and benchmarks used
INFOBOX_FONT_SIZE = "xx-small"
INFOBOX_LINE_SPACING = 1.25
INFOBOX_FONT_HEIGHT_FACTOR = 1.2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--catalog-source",
        action="append",
        nargs=2,
        required=True,
        metavar=("CATALOG", "SOURCE"),
        help=(
            "Catalog and its exact Source_Name. Repeat for additional catalogs; "
            "spaces or underscores are accepted in SOURCE."
        ),
    )
    parser.add_argument(
        "--info-parameters",
        nargs="+",
        default=None,
        metavar="PARAMETER",
        help=(
            "Merged-catalog columns shown in a two-column information box below "
            "the SED. Use 'standard' for the predefined source and fit summary. "
            "By default no information box is created."
        ),
    )
    parser.add_argument(
        "--catalog-color",
        choices=CTAO_COLORS,
        help="Override the color of the selected catalog spectra and flux points.",
    )
    parser.add_argument(
        "--analysis-dir",
        type=Path,
        required=True,
        help="Subarray build directory, e.g. build/full_array. Used to locate the merged HDF5 and benchmarks.",
    )
    parser.add_argument(
        "--merged",
        type=Path,
        help="Override: location of merged_source_catalogs.h5 (otherwise resolved relative to --analysis-dir).",
    )
    parser.add_argument(
        "--benchmarks-dir",
        type=Path,
        help="Override: benchmark root with zen_*/az_* folders (defaults to ANALYSIS_DIR/irfs).",
    )
    parser.add_argument(
        "--array-configs",
        choices=SUBARRAY_LABELS,
        nargs="+",
        default=["full_array"],
        help=(
            "Array configurations whose sensitivity curves are shown. Additional "
            "configurations are resolved as siblings of ANALYSIS_DIR."
        ),
    )
    parser.add_argument(
        "--resources-dir",
        type=Path,
        required=True,
        help="The existing sandsnake_dpps/resources directory (only data files are read).",
    )
    parser.add_argument(
        "--gammapy-data",
        type=Path,
        help="Override: directory with Gammapy EBL tables. Defaults to RESOURCES_DIR/gammapy-data.",
    )
    parser.add_argument("--ebl-model", default="saldana-lopez21")
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output figure, e.g. figures/source_sed.pdf.",
    )
    parser.add_argument(
        "--subarray-label",
        help="Override the label of the first selected array configuration.",
    )
    parser.add_argument(
        "--energy-min", type=float, help="Minimum plotted/model energy, in TeV."
    )
    parser.add_argument(
        "--energy-max", type=float, help="Maximum plotted/model energy, in TeV."
    )
    parser.add_argument(
        "--no-crab", action="store_true", help="Omit Crab comparison spectra."
    )
    parser.add_argument(
        "--no-requirements", action="store_true", help="Omit CTAO-N 50 h requirement."
    )
    parser.add_argument(
        "--no-magic", action="store_true", help="Omit MAGIC 50 h sensitivity."
    )
    parser.add_argument(
        "--no-veritas", action="store_true", help="Omit VERITAS 50 h sensitivity."
    )
    return parser.parse_args()


def _string(value) -> str:
    if value is None or np.ma.is_masked(value):
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8").strip()
    return str(value).strip()


def _normalized_name(name: str) -> str:
    return "".join(name.split()).replace("_", "").casefold()


def read_catalog_table(merged_path: Path, catalog: str) -> QTable:
    """Read and validate one catalog group from the merged analysis output."""
    if not merged_path.is_file():
        raise FileNotFoundError(f"Merged catalog not found: {merged_path}")

    group = catalog
    try:
        table = QTable.read(merged_path, path=f"/{group}", format="hdf5")
    except (KeyError, OSError, ValueError) as exc:
        raise ValueError(
            f"Cannot read group /{group} from {merged_path}: {exc}"
        ) from exc

    required = {
        "Source_Name",
        "catalog",
        "status",
        "matched_node_zen",
        "matched_node_az",
    }
    missing = required - set(table.colnames)
    if missing:
        raise ValueError(f"Missing columns in /{group}: {sorted(missing)}")
    return table


def _row_for_name(table: QTable, source: str):
    names = np.asarray(
        [_normalized_name(_string(name)) for name in table["Source_Name"]]
    )
    matches = np.flatnonzero(names == _normalized_name(source))
    if len(matches) > 1:
        raise ValueError(f"Source name {source!r} occurs multiple times in one group.")
    return table[int(matches[0])] if len(matches) == 1 else None


def _validate_source_row(row, catalog: str) -> None:
    actual_catalog = _string(row["catalog"]).partition("_")[0]
    if actual_catalog != catalog:
        raise ValueError(
            f"Catalog mismatch for {_string(row['Source_Name'])}: "
            f"expected {catalog!r}, found {actual_catalog!r}."
        )

    status = _string(row["status"]).casefold()
    if status != "success":
        raise ValueError(
            f"Cannot plot {_string(row['Source_Name'])} ({catalog}): "
            f"analysis status is {status!r}, expected 'success'."
        )


def read_sources(merged_path: Path, catalog_sources: list[tuple[str, str]]) -> dict:
    """Read one explicitly selected source row from each requested catalog."""
    invalid_catalogs = sorted(
        {catalog for catalog, _ in catalog_sources} - set(CATALOGS)
    )
    if invalid_catalogs:
        raise ValueError(
            f"Unknown catalog(s) in --catalog-source: {invalid_catalogs}. "
            f"Choose from {list(CATALOGS)}."
        )

    catalogs = [catalog for catalog, _ in catalog_sources]
    if len(set(catalogs)) != len(catalogs):
        raise ValueError("Each catalog may be selected only once.")

    tables = {catalog: read_catalog_table(merged_path, catalog) for catalog in catalogs}
    rows = {}
    for catalog, source in catalog_sources:
        row = _row_for_name(tables[catalog], source)
        if row is None:
            raise ValueError(
                f"Source {source!r} was not found in catalog group /{catalog} "
                f"of {merged_path}."
            )
        rows[catalog] = row

    for catalog, row in rows.items():
        _validate_source_row(row, catalog)
    return rows


def _degree_from_column(row, key: str) -> int:
    if np.ma.is_masked(row[key]):
        raise ValueError(f"{key} is masked despite status='success'.")
    value = u.Quantity(row[key])
    if value.unit == u.dimensionless_unscaled:
        degree = float(value.value)
    else:
        degree = float(value.to_value(u.deg))
    if not np.isfinite(degree) or not np.isclose(degree, round(degree), atol=1e-5):
        raise ValueError(f"Unexpected {key} in merged catalog: {value}")
    return int(round(degree))


def find_benchmark(benchmarks_dir: Path, row) -> Path:
    zen = _degree_from_column(row, "matched_node_zen")
    az = _degree_from_column(row, "matched_node_az")
    result = (
        benchmarks_dir
        / f"zen_{zen}"
        / f"az_{az}"
        / f"benchmarks_zen_{zen}_az_{az}_obs_{REFERENCE_OBSTIME}_hours.fits.gz"
    )
    if not result.is_file():
        raise FileNotFoundError(
            f"The benchmark corresponding to the source's matched IRF node "
            f"(zen={zen} deg, az={az} deg) is missing:\n{result}"
        )
    return result


def setup_gammapy_data(resources: Path, override: Path | None, needs_ebl: bool) -> None:
    if not needs_ebl:
        return
    if override is not None:
        target = override
    elif (resources / "gammapy-data" / "ebl").is_dir():
        target = resources / "gammapy-data"
    elif os.environ.get("GAMMAPY_DATA"):
        target = Path(os.environ["GAMMAPY_DATA"])
    else:
        raise FileNotFoundError(
            "EBL tables not found. Provide --gammapy-data or set GAMMAPY_DATA. "
            f"Expected resources/gammapy-data/ebl under {resources}."
        )
    if not (target / "ebl").is_dir():
        raise FileNotFoundError(f"Missing Gammapy EBL directory: {target / 'ebl'}")
    os.environ["GAMMAPY_DATA"] = str(target.resolve())


def _valid_float(row, key: str) -> float:
    if key not in row.colnames:
        raise ValueError(f"Required model parameter {key!r} is missing.")
    if np.ma.is_masked(row[key]):
        raise ValueError(f"Model parameter {key!r} is masked.")
    value = float(u.Quantity(row[key]).value)
    if not np.isfinite(value):
        raise ValueError(f"Model parameter {key!r} is non-finite: {value}")
    return value


def create_base_model(row, catalog: str):
    """Reproduce Source._create_base_spectral_model from calc_significances.py."""
    if catalog == "3FHL":
        spec_type = _string(row["SpectrumType"])
        if spec_type == "PowerLaw":
            return PowerLawSpectralModel(
                amplitude=row["Flux_Density"] / u.ph,
                reference=row["Pivot_Energy"],
                index=row["PowerLaw_Index"],
            )
        if spec_type == "LogParabola":
            return LogParabolaSpectralModel(
                amplitude=row["Flux_Density"] / u.ph,
                reference=row["Pivot_Energy"],
                alpha=row["Spectral_Index"],
                beta=row["beta"],
            )
        raise ValueError(f"Unsupported 3FHL spectrum type: {spec_type!r}")

    if catalog == "4FGL":
        spec_type = _string(row["SpectrumType"])
        extragalactic = _string(row["z_class"]) == "egal"
        if spec_type == "PowerLaw":
            return PowerLawSpectralModel(
                amplitude=row["PL_Flux_Density"] / u.ph,
                reference=row["Pivot_Energy"],
                index=row["PL_Index"],
            )
        if spec_type == "LogParabola" or (
            spec_type == "PLSuperExpCutoff" and extragalactic
        ):
            return LogParabolaSpectralModel(
                amplitude=row["LP_Flux_Density"] / u.ph,
                reference=row["Pivot_Energy"],
                alpha=row["LP_Index"],
                beta=row["LP_beta"],
            )
        if spec_type == "PLSuperExpCutoff":
            return SuperExpCutoffPowerLaw4FGLDR3SpectralModel(
                amplitude=row["PLEC_Flux_Density"] / u.ph,
                reference=row["Pivot_Energy"],
                index_1=row["PLEC_IndexS"],
                index_2=row["PLEC_Exp_Index"],
                expfactor=row["PLEC_ExpfactorS"],
            )
        raise ValueError(f"Unsupported 4FGL spectrum type: {spec_type!r}")

    if catalog == "4FHL":
        index = _valid_float(row, "PL_Index")
        integral_flux = u.Quantity(row["Flux50"])
        catalog_unit = u.ph / (u.cm**2 * u.s)
        if integral_flux.unit == u.dimensionless_unscaled:
            integral_flux = integral_flux.value * catalog_unit
        integral_flux = integral_flux.to_value(catalog_unit) * u.Unit("cm-2 s-1")
        if not np.isfinite(integral_flux.value) or integral_flux.value <= 0:
            raise ValueError("4FHL Flux50 must be finite and positive.")

        model = PowerLawSpectralModel(
            amplitude=1 * u.Unit("cm-2 s-1 TeV-1"),
            reference=0.1 * u.TeV,
            index=index,
        )
        scale = (integral_flux / model.integral(0.05 * u.TeV, 2.0 * u.TeV)).to_value("")
        model.amplitude.value *= scale
        if not u.isclose(
            model.integral(0.05 * u.TeV, 2 * u.TeV), integral_flux, rtol=1e-8
        ):
            raise ValueError("4FHL normalization consistency check failed.")
        return model

    raise ValueError(f"Unknown catalog: {catalog}")


def create_models(row, catalog: str, ebl_model: str):
    """Return model dict and redshifts, identical in physics to the analysis."""
    base = create_base_model(row, catalog)
    origin = _string(row["z_class"])
    z_source = _string(row["z_source"])
    if origin == "gal":
        return {"gal": base}, {}, False
    if origin != "egal":
        raise ValueError(f"No supported origin for this source: {origin!r}")

    has_prior = z_source in {"prior_bll", "prior_fsrq"}
    if has_prior:
        scenario_redshifts = {
            "z_low": _valid_float(row, "z_q_low"),
            "z_med": _valid_float(row, "z_q_med"),
            "z_high": _valid_float(row, "z_q_high"),
        }
    elif z_source == "measured":
        scenario_redshifts = {"z_measured": _valid_float(row, "z_measured")}
    else:
        raise ValueError(f"Unsupported extragalactic redshift source: {z_source!r}")

    models = {}
    for label, redshift in scenario_redshifts.items():
        if redshift < 0:
            raise ValueError(f"Negative redshift for {label}: {redshift}")
        ebl = EBLAbsorptionNormSpectralModel.read_builtin(ebl_model, redshift=redshift)
        cutoff_energy = 10 * u.TeV / (1 + redshift)
        cutoff = ExpCutoffPowerLawNormSpectralModel(
            norm=1.0,
            index=0.0,
            lambda_=1 / cutoff_energy,
            alpha=1.0,
            reference=cutoff_energy / 10.0,
        )
        models[label] = base * ebl * cutoff
    return models, scenario_redshifts, has_prior


def _row_quantity(row, column: str, default_unit: str) -> u.Quantity:
    quantity = u.Quantity(row[column])
    values = np.ma.filled(quantity.value, np.nan)
    unit = (
        quantity.unit
        if quantity.unit != u.dimensionless_unscaled
        else u.Unit(default_unit)
    )
    return u.Quantity(values, unit).to(default_unit)


def fermi_energy_edges(catalog: str, n_bins: int) -> u.Quantity:
    if catalog == "4FGL":
        edges = [50, 100, 300, 1000, 3000, 10000, 30000, 100000, 1_000_000] * u.MeV
    elif catalog == "3FHL":
        edges = [10, 20, 50, 150, 500, 2000] * u.GeV
    elif catalog == "4FHL":
        edges = [50, 171, 585, 2000] * u.GeV
    else:
        raise ValueError(f"Unknown catalog {catalog}")
    if len(edges) != n_bins + 1:
        raise ValueError(
            f"{catalog}: expected {len(edges) - 1} Fermi energy bins, got {n_bins}."
        )
    return edges.to(u.TeV)


def fermi_flux_points(row, catalog: str) -> dict | None:
    """Reproduce the Fermi-LAT SED-point and upper-limit conversion."""
    if catalog == "4FHL":
        flux_cols = ("Flux50_171GeV", "Flux171_585GeV", "Flux585_2000GeV")
        err_cols = ("Unc_Flux50_171GeV", "Unc_Flux171_585GeV", "Unc_Flux585_2000GeV")
        sqrt_cols = ("Sqrt_TS50_171GeV", "Sqrt_TS171_585GeV", "Sqrt_TS585_2000GeV")
        if not set(flux_cols + err_cols + sqrt_cols).issubset(row.colnames):
            return None
        flux = u.Quantity([u.Quantity(row[c]).value for c in flux_cols], "cm-2 s-1")
        errors = u.Quantity([u.Quantity(row[c]).value for c in err_cols], "cm-2 s-1")
        sqrt_ts = np.asarray([row[c] for c in sqrt_cols], dtype=float)
        edges = fermi_energy_edges(catalog, len(flux))
        e_lo, e_hi = edges[:-1], edges[1:]
        e_ref = np.sqrt(e_lo * e_hi)
        model = PowerLawSpectralModel(
            amplitude=1 * u.Unit("cm-2 s-1 TeV-1"),
            reference=100 * u.GeV,
            index=_valid_float(row, "PL_Index"),
        )
        factor = (e_ref**2 * model(e_ref) / model.integral(e_lo, e_hi)).to(u.erg)
        sed = (flux * factor).to(SED_UNIT)
        err_minus = (errors * factor).to(SED_UNIT)
        err_plus = err_minus.copy()
        upper_limits = (
            ~np.isfinite(sed.value) | ~np.isfinite(err_minus.value) | (sqrt_ts < 1.0)
        )
        sed_ul = sed + 2.0 * err_plus
        label = "4FHL"
    else:
        required = {"Flux_Band", "Unc_Flux_Band", "Sqrt_TS_Band"}
        if not required.issubset(row.colnames):
            return None
        sed_col = "nuFnu_Band" if "nuFnu_Band" in row.colnames else "nuFnu"
        if sed_col not in row.colnames:
            return None
        flux = _row_quantity(row, "Flux_Band", "ph cm-2 s-1")
        errors = _row_quantity(row, "Unc_Flux_Band", "ph cm-2 s-1")
        sed = _row_quantity(row, sed_col, "erg cm-2 s-1")
        sqrt_ts = np.asarray(np.ma.filled(row["Sqrt_TS_Band"], np.nan), dtype=float)
        edges = fermi_energy_edges(catalog, len(sed))
        e_lo, e_hi = edges[:-1], edges[1:]
        e_ref = np.sqrt(e_lo * e_hi)
        with np.errstate(divide="ignore", invalid="ignore"):
            flux_value = flux.to_value("ph cm-2 s-1")
            error_value = errors.to_value("ph cm-2 s-1")
            sed_value = sed.to_value(SED_UNIT)
            err_minus = (np.abs(sed_value * error_value[:, 0] / flux_value)) * SED_UNIT
            err_plus = (sed_value * error_value[:, 1] / flux_value) * SED_UNIT
        upper_limits = ~np.isfinite(err_minus.value) | (sqrt_ts < 1.0)
        sed_ul = sed + 2.0 * err_plus
        invalid_ul = ~np.isfinite(sed_ul.value)
        sed_ul[invalid_ul] = sed[invalid_ul]
        label = catalog

    xerr = u.Quantity(
        [(e_ref - e_lo).to_value(u.TeV), (e_hi - e_ref).to_value(u.TeV)], u.TeV
    )
    return {
        "label": label,
        "energy": e_ref,
        "xerr": xerr,
        "sed": sed,
        "err_minus": err_minus,
        "err_plus": err_plus,
        "upper_limit": sed_ul,
        "is_upper_limit": upper_limits,
    }


def plot_fermi_points(ax, points: dict | None, name: str, color: str) -> None:
    if points is None:
        LOGGER.warning(
            "%s: no catalog SED points available; plotting the model only", name
        )
        return
    energy = points["energy"].to_value(u.TeV)
    xerr = points["xerr"].to_value(u.TeV)
    flux = points["sed"].to_value(SED_UNIT)
    err_minus = points["err_minus"].to_value(SED_UNIT)
    err_plus = points["err_plus"].to_value(SED_UNIT)
    ul_flux = points["upper_limit"].to_value(SED_UNIT)
    is_ul = points["is_upper_limit"]
    valid = (
        ~is_ul
        & np.isfinite(flux)
        & np.isfinite(err_minus)
        & np.isfinite(err_plus)
        & (flux > 0)
    )
    ul_valid = is_ul & np.isfinite(ul_flux) & (ul_flux > 0)
    if np.any(valid):
        ax.errorbar(
            energy[valid],
            flux[valid],
            xerr=xerr[:, valid],
            yerr=np.stack([err_minus[valid], err_plus[valid]]),
            fmt="o",
            ls="",
            markersize=4,
            capsize=2,
            zorder=5,
            color=color,
            label=f"{points['label']} flux points",
        )
    if np.any(ul_valid):
        ax.errorbar(
            energy[ul_valid],
            ul_flux[ul_valid],
            xerr=xerr[:, ul_valid],
            yerr=0.35 * ul_flux[ul_valid],
            uplims=True,
            fmt="v",
            ls="",
            markersize=4,
            capsize=2,
            zorder=5,
            color=color,
            alpha=0.5,
            label=f"{points['label']} upper limits",
        )


def _sed(model, energy: u.Quantity) -> u.Quantity:
    return (energy**2 * model(energy)).to(SED_UNIT)


def plot_models(
    ax,
    models: dict,
    redshifts: dict,
    has_prior: bool,
    name: str,
    energy_limits: tuple[float, float],
    color: str,
) -> None:
    energy = np.geomspace(*energy_limits, 256) * u.TeV
    if has_prior:
        low = _sed(models["z_low"], energy).value
        high = _sed(models["z_high"], energy).value
        ax.fill_between(
            energy.value,
            np.minimum(low, high),
            np.maximum(low, high),
            color=color,
            alpha=0.15,
        )
        for label, style in (("z_low", ":"), ("z_med", "-"), ("z_high", "--")):
            ax.plot(
                energy.value,
                _sed(models[label], energy).value,
                color=color,
                linestyle=style,
                label=f"{name}: {label}={redshifts[label]:.3g}",
            )
    else:
        model = next(iter(models.values()))
        ax.plot(
            energy.value,
            _sed(model, energy).value,
            color=color,
            label=name,
        )


def _require_columns(row, columns: set[str], context: str) -> None:
    missing = columns - set(row.colnames)
    if missing:
        raise ValueError(
            f"Information-box parameters missing for {context}: {sorted(missing)}"
        )


def _plain_value(value):
    if value is None or np.ma.is_masked(value):
        return None
    if isinstance(value, u.Quantity):
        raw = np.ma.filled(value.value, np.nan)
        if np.size(raw) == 1 and not np.isfinite(float(raw)):
            return None
        return value
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    text = _string(value)
    if text.casefold() in {"", "nan", "none", "--"}:
        return None
    return value


def _format_value(value) -> str:
    value = _plain_value(value)
    if value is None:
        return "—"
    if isinstance(value, u.Quantity):
        raw = np.asarray(np.ma.filled(value.value, np.nan))
        unit = f" {value.unit:latex_inline}" if value.unit else ""
        if raw.ndim == 0:
            return f"{float(raw):.3g}{unit}"
        return np.array2string(raw, precision=3, threshold=8) + unit
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.3g}"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, np.ndarray):
        return np.array2string(value, precision=3, threshold=8)
    return _string(value)


def _value_with_uncertainty(row, value_column: str, uncertainty_column: str) -> str:
    _require_columns(
        row,
        {value_column, uncertainty_column},
        f"{_string(row['Source_Name'])} fit",
    )
    value = _plain_value(row[value_column])
    uncertainty = _plain_value(row[uncertainty_column])
    if value is None:
        return "—"
    if uncertainty is None:
        return _format_value(value)
    return f"{_format_value(value)} ± {_format_value(uncertainty)}"


def _spectrum_summary(row, catalog: str) -> tuple[str, str, str | None]:
    if catalog == "4FHL":
        spectrum_type = "PowerLaw"
        index = _value_with_uncertainty(row, "PL_Index", "Unc_PL_Index")
        return spectrum_type, index, None

    _require_columns(row, {"SpectrumType"}, f"{catalog} fit")
    spectrum_type = _string(row["SpectrumType"])
    if catalog == "4FGL":
        use_log_parabola = spectrum_type == "LogParabola" or (
            spectrum_type == "PLSuperExpCutoff" and _string(row["z_class"]) == "egal"
        )
        if use_log_parabola:
            index = _value_with_uncertainty(row, "LP_Index", "Unc_LP_Index")
            curvature = _value_with_uncertainty(row, "LP_beta", "Unc_LP_beta")
            return spectrum_type, index, curvature
        if spectrum_type == "PowerLaw":
            index = _value_with_uncertainty(row, "PL_Index", "Unc_PL_Index")
            return spectrum_type, index, None
        index = _value_with_uncertainty(row, "PLEC_IndexS", "Unc_PLEC_IndexS")
        return spectrum_type, index, None

    if spectrum_type == "LogParabola":
        index = _value_with_uncertainty(row, "Spectral_Index", "Unc_Spectral_Index")
        curvature = _value_with_uncertainty(row, "beta", "Unc_beta")
        return spectrum_type, index, curvature
    if spectrum_type == "PowerLaw":
        index = _value_with_uncertainty(row, "PowerLaw_Index", "Unc_PowerLaw_Index")
        return spectrum_type, index, None
    raise ValueError(f"Unsupported {catalog} spectrum type: {spectrum_type!r}")


def _significant_bins(row, catalog: str) -> int:
    if catalog == "4FHL":
        columns = {
            "Sqrt_TS50_171GeV",
            "Sqrt_TS171_585GeV",
            "Sqrt_TS585_2000GeV",
        }
        _require_columns(row, columns, "4FHL spectral bins")
        sqrt_ts = np.asarray([row[column] for column in sorted(columns)], dtype=float)
    else:
        _require_columns(row, {"Sqrt_TS_Band"}, f"{catalog} spectral bins")
        sqrt_ts = np.asarray(np.ma.filled(row["Sqrt_TS_Band"], np.nan), dtype=float)
    return int(np.count_nonzero(np.isfinite(sqrt_ts) & (sqrt_ts >= 1.0)))


def _redshift_lines(row) -> list[str]:
    _require_columns(
        row,
        {"z_source", "z_measured", "z_q_low", "z_q_med", "z_q_high"},
        "source redshift",
    )
    if (
        _string(row["z_source"]) == "measured"
        and _plain_value(row["z_measured"]) is not None
    ):
        return [f"Redshift: {_format_value(row['z_measured'])} (measured)"]
    prior_values = [row[name] for name in ("z_q_low", "z_q_med", "z_q_high")]
    if all(_plain_value(value) is not None for value in prior_values):
        return [
            "Redshift prior (low / med / high):",
            "    " + " / ".join(_format_value(value) for value in prior_values),
        ]
    return ["Redshift: —"]


def _standard_information(rows: dict) -> list[tuple[str, list[str]]]:
    source_row = next(iter(rows.values()))
    _require_columns(
        source_row,
        {"CLASS1", "SED_class", "max_obstime"},
        "source information",
    )
    sections = [
        (
            "Source information",
            [
                f"CLASS1: {_format_value(source_row['CLASS1'])}",
                f"SED_class: {_format_value(source_row['SED_class'])}",
                *_redshift_lines(source_row),
                f"max_obstime: {_format_value(source_row['max_obstime'])}",
            ],
        )
    ]

    for catalog, row in rows.items():
        fit_values = _standard_fit_values(row, catalog)
        lines = [
            f"catalog: {catalog}",
            f"SpectrumType: {fit_values['SpectrumType']}",
            f"Spectral index: {fit_values['Spectral index']}",
        ]
        if fit_values["Curvature"] != "—":
            lines.append(f"Curvature: {fit_values['Curvature']}")
        lines.extend(
            [
                f"Npred: {fit_values['Npred']}",
                f"Significant spectral bins: {fit_values['Significant bins']}",
                f"T_5sigma: {fit_values['T_5sigma']} h",
            ]
        )
        sections.append((f"{catalog} fit", lines))
    return sections


def _standard_fit_values(row, catalog: str) -> dict[str, str]:
    """Return consistently named fit values for the standard comparison table."""
    _require_columns(row, {"catalog", "Npred"}, f"{catalog} fit")
    spectrum_type, index, curvature = _spectrum_summary(row, catalog)
    z_source = _string(row["z_source"])
    t5_column = (
        "obstime_5s_z_med"
        if z_source in {"prior_bll", "prior_fsrq"}
        else "obstime_5s"
    )
    _require_columns(row, {t5_column}, f"{catalog} T_5sigma")
    return {
        "SpectrumType": spectrum_type,
        "Spectral index": index,
        "Curvature": curvature if curvature is not None else "—",
        "Npred": _format_value(row["Npred"]),
        "Significant bins": str(_significant_bins(row, catalog)),
        "T_5sigma": _format_value(row[t5_column]),
    }


def _custom_information(
    rows: dict, parameters: list[str]
) -> list[tuple[str, list[str]]]:
    available = {
        parameter: [
            catalog for catalog, row in rows.items() if parameter in row.colnames
        ]
        for parameter in parameters
    }
    missing = [parameter for parameter, catalogs in available.items() if not catalogs]
    if missing:
        raise ValueError(
            "Requested information-box parameter(s) do not exist in any selected "
            f"group of the merged catalog: {missing}"
        )

    sections = []
    for catalog, row in rows.items():
        lines = [
            f"{parameter}: "
            f"{catalog if parameter == 'catalog' else _format_value(row[parameter])}"
            for parameter in parameters
            if parameter in row.colnames
        ]
        if lines:
            sections.append((catalog, lines))
    return sections


def information_sections(
    rows: dict, parameters: list[str] | None
) -> list[tuple[str, list[str]]] | None:
    if parameters is None:
        return None
    if any(value.casefold() == "standard" for value in parameters):
        if len(parameters) != 1:
            raise ValueError("'standard' cannot be combined with column names.")
        return _standard_information(rows)
    return _custom_information(rows, parameters)


def _split_information_columns(
    sections: list[tuple[str, list[str]]],
) -> tuple[list[str], list[str]]:
    columns = [[], []]
    lengths = [0, 0]
    for heading, lines in sections:
        index = int(lengths[1] < lengths[0])
        block = [heading, *lines]
        if columns[index]:
            columns[index].append("")
            lengths[index] += 1
        columns[index].extend(block)
        lengths[index] += len(block)
    return columns[0], columns[1]


def _add_information_frame(ax) -> None:
    ax.set_axis_off()
    ax.add_patch(
        FancyBboxPatch(
            (0.005, 0.005),
            0.99,
            0.99,
            transform=ax.transAxes,
            boxstyle="round,pad=0.005",
            facecolor="white",
            edgecolor="0.8",
            linewidth=1.0,
            alpha=0.8,
            zorder=0,
            clip_on=False,
        )
    )


def add_information_box(ax, sections: list[tuple[str, list[str]]]) -> None:
    """Render arbitrary requested columns in the flexible two-column layout."""
    left, right = _split_information_columns(sections)
    _add_information_frame(ax)
    for x, lines in ((0.02, left), (0.51, right)):
        ax.text(
            x,
            0.95,
            "\n".join(lines),
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=INFOBOX_FONT_SIZE,
            linespacing=INFOBOX_LINE_SPACING,
        )


def add_standard_information_table(ax, rows: dict) -> None:
    """Render source metadata beside a catalog-by-catalog fit comparison."""
    sections = _standard_information(rows)
    source_heading, source_lines = sections[0]
    _add_information_frame(ax)
    ax.text(
        0.025,
        0.91,
        source_heading,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=INFOBOX_FONT_SIZE,
        fontweight="bold",
    )
    ax.text(
        0.025,
        0.77,
        "\n".join(source_lines),
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=INFOBOX_FONT_SIZE,
        linespacing=INFOBOX_LINE_SPACING,
    )

    parameter_keys = (
        "SpectrumType",
        "Spectral index",
        "Curvature",
        "Npred",
        "Significant bins",
        "T_5sigma",
    )
    parameter_labels = (
        "SpectrumType",
        "Spectral index",
        "Curvature",
        "Npred",
        "Significant bins",
        r"$T_{5\sigma}$ / h",
    )
    fit_values = {
        catalog: _standard_fit_values(row, catalog)
        for catalog, row in rows.items()
    }
    table = ax.table(
        cellText=[
            [fit_values[catalog][parameter] for catalog in rows]
            for parameter in parameter_keys
        ],
        rowLabels=parameter_labels,
        colLabels=list(rows),
        cellLoc="center",
        rowLoc="left",
        bbox=(0.56, 0.08, 0.415, 0.84),
    )
    table.set_zorder(2)
    table.auto_set_font_size(False)
    table.set_fontsize(INFOBOX_FONT_SIZE)
    for (row_index, column_index), cell in table.get_celld().items():
        cell.set_edgecolor("0.8")
        cell.set_linewidth(0.5)
        cell.set_facecolor("white")
        cell.PAD = 0.04
        if row_index == 0:
            cell.set_text_props(fontweight="bold")
            cell.set_facecolor("0.95")
        elif column_index == -1:
            cell.set_facecolor("0.97")


def plot_benchmark(
    ax, benchmark_path: Path, subarray_label: str, *, alpha: float
) -> None:
    sensitivity = read_sensitivity(benchmark_path)
    low = sensitivity["energy_low"]
    high = sensitivity["energy_high"]
    center = sensitivity["energy_center"]
    flux = sensitivity["sensitivity"]
    if len(center) == 0:
        raise ValueError(
            f"No valid differential sensitivity values in {benchmark_path}"
        )
    ax.errorbar(
        center.to_value(u.TeV),
        flux.to_value(SED_UNIT),
        xerr=(
            (center - low).to_value(u.TeV),
            (high - center).to_value(u.TeV),
        ),
        fmt="none",
        color=CTAO_COLORS["interstellar_indigo"],
        alpha=alpha,
        label=f"{subarray_label} ({REFERENCE_OBSTIME} h)",
    )


def plot_references(
    ax,
    resources: Path,
    energy_limits: tuple[float, float],
    *,
    show_crab: bool,
    show_requirements: bool,
    show_magic: bool,
    show_veritas: bool,
) -> None:
    add_sensitivity_comparisons(
        ax,
        energy_limits=energy_limits,
        resources_path=resources,
        add_crab=show_crab,
        add_requirements=show_requirements,
        add_prod6=False,
        add_veritas=show_veritas,
        add_magic=show_magic,
    )


def main() -> None:
    args = parse_args()
    analysis_dir = args.analysis_dir.expanduser().resolve()
    merged = (
        (args.merged or analysis_dir / "plugins/fermi/merged_source_catalogs.h5")
        .expanduser()
        .resolve()
    )
    benchmarks_dir = (
        (args.benchmarks_dir or analysis_dir / "irfs").expanduser().resolve()
    )
    resources = args.resources_dir.expanduser().resolve()
    if not resources.is_dir():
        raise FileNotFoundError(f"Resources directory not found: {resources}")

    # Deliberately check all requested source rows, statuses, and information
    # parameters before building models or attempting to save any plot.
    catalog_sources = [tuple(pair) for pair in args.catalog_source]
    rows = read_sources(merged, catalog_sources)
    info_sections = information_sections(rows, args.info_parameters)
    standard_info = (
        args.info_parameters is not None
        and len(args.info_parameters) == 1
        and args.info_parameters[0].casefold() == "standard"
    )
    source_name = _string(next(iter(rows.values()))["Source_Name"]).replace("_", " ")
    if len(set(args.array_configs)) != len(args.array_configs):
        raise ValueError("Each array configuration may be selected only once.")
    if args.benchmarks_dir is not None and len(args.array_configs) > 1:
        raise ValueError(
            "--benchmarks-dir can only be used with one array configuration."
        )

    array_configs = list(args.array_configs)
    if "full_array" in array_configs:
        array_configs.remove("full_array")
        array_configs.insert(0, "full_array")

    source_row = next(iter(rows.values()))
    benchmarks = []
    for index, array_config in enumerate(array_configs):
        if args.benchmarks_dir is not None:
            config_benchmarks_dir = benchmarks_dir
        elif analysis_dir.name == array_config:
            config_benchmarks_dir = analysis_dir / "irfs"
        else:
            config_benchmarks_dir = analysis_dir.parent / array_config / "irfs"
        label = SUBARRAY_LABELS[array_config]
        if index == 0 and args.subarray_label is not None:
            label = args.subarray_label
        benchmarks.append((find_benchmark(config_benchmarks_dir, source_row), label))
    setup_gammapy_data(
        resources,
        args.gammapy_data,
        needs_ebl=any(_string(row["z_class"]) == "egal" for row in rows.values()),
    )

    catalog_data = {}
    for catalog, row in rows.items():
        models, redshifts, has_prior = create_models(row, catalog, args.ebl_model)
        catalog_data[catalog] = {
            "models": models,
            "redshifts": redshifts,
            "has_prior": has_prior,
            "flux_points": fermi_flux_points(row, catalog),
        }

    if "4FGL" in rows:
        default_xlim = (5e-5, 1e3)
        default_model_range = (5e-5, 100)
    else:
        default_xlim = (5e-3, 1e3)
        default_model_range = (5e-3, 100)
    xlim = (
        args.energy_min if args.energy_min is not None else default_xlim[0],
        args.energy_max if args.energy_max is not None else default_xlim[1],
    )
    model_limits = (
        args.energy_min if args.energy_min is not None else default_model_range[0],
        args.energy_max if args.energy_max is not None else default_model_range[1],
    )
    if xlim[0] <= 0 or xlim[1] <= xlim[0]:
        raise ValueError("Energy limits must be positive and energy-max > energy-min.")

    if info_sections is None:
        fig, ax = plt.subplots(figsize=FIGSIZE["default"])
        info_ax = None
    else:
        if standard_info:
            n_info_lines = 7  # column header plus six parameter rows
        else:
            left, right = _split_information_columns(info_sections)
            n_info_lines = max(len(left), len(right))
        info_font_size = FontProperties(size=INFOBOX_FONT_SIZE).get_size_in_points()
        text_height = (
            n_info_lines
            * info_font_size
            * INFOBOX_LINE_SPACING
            * INFOBOX_FONT_HEIGHT_FACTOR
            / 72
        )
        info_height = max(1.0, text_height + 0.2)
        fig = plt.figure(
            figsize=(FIGSIZE["default"][0], FIGSIZE["default"][1] + info_height)
        )
        grid = fig.add_gridspec(
            2,
            1,
            height_ratios=[FIGSIZE["default"][1], info_height],
            hspace=0.0,
        )
        ax = fig.add_subplot(grid[0])
        info_ax = fig.add_subplot(grid[1])
    try:
        for index, (benchmark, label) in enumerate(benchmarks):
            plot_benchmark(ax, benchmark, label, alpha=1.0 / (index + 1))
        for catalog, data in catalog_data.items():
            if args.catalog_color is not None:
                color = CTAO_COLORS[args.catalog_color]
            elif len(catalog_data) == 1 and data["has_prior"]:
                color = CTAO_COLORS["cherenkov_cyan"]
            else:
                color = CATALOG_COLORS[catalog]
            label = catalog
            plot_fermi_points(ax, data["flux_points"], label, color)
            plot_models(
                ax,
                data["models"],
                data["redshifts"],
                data["has_prior"],
                label,
                model_limits,
                color,
            )
        plot_references(
            ax,
            resources,
            xlim,
            show_crab=not args.no_crab,
            show_requirements=not args.no_requirements,
            show_magic=not args.no_magic,
            show_veritas=not args.no_veritas,
        )
        ax.set(xscale="log", yscale="log", xlim=xlim, ylim=(3e-14, 1e-9))
        ax.set_title(source_name)
        ax.set_xlabel(r"Energy $E$ / TeV")
        ax.set_ylabel(r"$E^2\,\mathrm{d}N/\mathrm{d}E$ / (erg cm$^{-2}$ s$^{-1}$)")
        ax.grid(which="both", linestyle=":", alpha=0.6)
        ax.legend(loc="upper right", fontsize="x-small", ncol=3)
        if info_ax is not None:
            if standard_info:
                add_standard_information_table(info_ax, rows)
            else:
                add_information_box(info_ax, info_sections)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.output, bbox_inches="tight")
        LOGGER.info(
            "Saved %s for %s using %s from %s",
            args.output,
            source_name,
            ", ".join(rows),
            ", ".join(str(benchmark) for benchmark, _ in benchmarks),
        )
    finally:
        plt.close(fig)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    main()
