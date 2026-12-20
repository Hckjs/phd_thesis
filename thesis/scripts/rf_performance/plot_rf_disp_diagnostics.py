import argparse
from pathlib import Path

import astropy.units as u

import matplotlib.pyplot as plt
import numpy as np

from matplotlib.backends.backend_pgf import PdfPages
from matplotlib.colors import Normalize
from sklearn.metrics import r2_score

from ctapipe.io import TableLoader
from ctapipe.reco import DispReconstructor
from ctapipe.reco.disp import compute_true_disp

from ..plotting import CTAO_COLORS, CTAO_CMAP_NO_BW, FIGSIZE


HIGH_ENERGY_THRESHOLD = 10 * u.TeV

COLORS = {
    "LST": CTAO_COLORS["cherenkov_blue"],
    "MST": CTAO_COLORS["cherenkov_cyan"],
}


# Optional columns used for diagnostics. Missing columns are simply skipped.
DIAGNOSTIC_COLUMNS = (
    ("leakage_intensity_width_2", "Leakage intensity width 2", None, False),
    ("true_impact_distance", "True impact distance", u.m, False),
    ("tel_impact_distance", "Reconstructed impact distance", u.m, False),
    ("hillas_intensity", "Image intensity", None, True),
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Create diagnostic plots for telescope-wise mono DISP reconstruction "
            "from reconstructed point-like gamma-ray simulations."
        )
    )

    parser.add_argument(
        "--gamma-file",
        type=Path,
        required=True,
        help="Point-like gamma-ray ctapipe DL2 HDF5 file.",
    )
    parser.add_argument(
        "--disp-reconstructor",
        type=Path,
        required=True,
        help="Pickled ctapipe DispReconstructor.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Output PDF containing one diagnostic figure per page.",
    )
    parser.add_argument(
        "--energy-min",
        type=float,
        default=None,
        help="Minimum true energy in TeV. Default: determined from the data.",
    )
    parser.add_argument(
        "--energy-max",
        type=float,
        default=None,
        help="Maximum true energy in TeV. Default: determined from the data.",
    )
    parser.add_argument(
        "--bins-per-decade",
        type=int,
        default=5,
        help="Number of logarithmic true-energy bins per decade. Default: 5.",
    )
    parser.add_argument(
        "--min-events",
        type=int,
        default=50,
        help="Minimum number of events required for a binned metric. Default: 50.",
    )
    parser.add_argument(
        "--project-disp",
        action="store_true",
        help=(
            "Compute the true DISP norm after projecting the true source position "
            "onto the reconstructed Hillas axis. Default: False, matching the "
            "default of ctapipe-train-disp-reconstructor."
        ),
    )

    return parser.parse_args()


def get_energy_bins(events, energy_min, energy_max, bins_per_decade):
    true_energy = u.Quantity(events["true_energy"]).to_value(u.TeV)
    valid = np.isfinite(true_energy) & (true_energy > 0)
    true_energy = true_energy[valid]

    if len(true_energy) == 0:
        raise ValueError("No finite positive true energies found.")

    if energy_min is None:
        energy_min = true_energy.min()
    if energy_max is None:
        energy_max = true_energy.max()

    if energy_min <= 0:
        raise ValueError("energy_min must be larger than zero.")
    if energy_max <= energy_min:
        raise ValueError("energy_max must be larger than energy_min.")
    if bins_per_decade <= 0:
        raise ValueError("bins_per_decade must be larger than zero.")

    step = 1 / bins_per_decade
    log_edges = np.arange(
        np.log10(energy_min),
        np.log10(energy_max) + step,
        step,
    )
    return 10**log_edges * u.TeV


def load_data(gamma_file, disp_reconstructor_file):
    with TableLoader(gamma_file) as loader:
        disp_reconstructor = DispReconstructor.read(
            disp_reconstructor_file,
            subarray=loader.subarray,
        )

        events = loader.read_telescope_events(
            dl1_images=False,
            dl1_parameters=True,
            dl1_muons=False,
            dl2=True,
            simulated=True,
            true_images=False,
            true_parameters=False,
            instrument=False,
            observation_info=False,
            pointing=True,
        )

    return events, disp_reconstructor


def get_telescope_family(tel_description):
    name = str(tel_description).upper()
    if "LST" in name:
        return "LST"
    if "MST" in name:
        return "MST"
    raise ValueError(f"Unsupported telescope type: {tel_description}")


def get_telescope_families(table, subarray):
    return np.array(
        [get_telescope_family(subarray.tel[tel_id]) for tel_id in table["tel_id"]]
    )


def get_values(table, column, unit=None):
    values = table[column]
    if unit is not None:
        return u.Quantity(values).to_value(unit)

    if getattr(values, "unit", None) is not None:
        return u.Quantity(values).value

    return np.asarray(values, dtype=float)


def horizontal_segments(ax, values, bins, *, color, label=None, linewidth=2):
    ax.hlines(
        values,
        bins[:-1],
        bins[1:],
        color=color,
        label=label,
        linewidth=linewidth,
    )


def compute_binned_metrics(
    table,
    families,
    reco_disp_column,
    energy_bins,
    min_events,
    selection_extra=None,
):
    energy = u.Quantity(table["true_energy"]).to_value(u.TeV)
    true_disp = u.Quantity(table["true_disp"]).to_value(u.deg)
    reco_disp = u.Quantity(table[reco_disp_column]).to_value(u.deg)
    bins = energy_bins.to_value(u.TeV)

    finite = (
        np.isfinite(energy)
        & np.isfinite(true_disp)
        & np.isfinite(reco_disp)
        & (energy > 0)
        & (true_disp != 0)
        & (reco_disp != 0)
    )
    if selection_extra is not None:
        finite &= selection_extra

    result = {}
    for family in ("LST", "MST"):
        accuracy = np.full(len(bins) - 1, np.nan)
        r2 = np.full(len(bins) - 1, np.nan)
        counts = np.zeros(len(bins) - 1, dtype=int)

        family_mask = finite & (families == family)
        for i, (low, high) in enumerate(zip(bins[:-1], bins[1:], strict=True)):
            mask = family_mask & (energy >= low) & (energy < high)
            counts[i] = mask.sum()
            if counts[i] < min_events:
                continue

            accuracy[i] = np.mean(np.sign(true_disp[mask]) == np.sign(reco_disp[mask]))

            true_norm = np.abs(true_disp[mask])
            reco_norm = np.abs(reco_disp[mask])
            if np.ptp(true_norm) > 0:
                r2[i] = r2_score(true_norm, reco_norm)

        result[family] = {
            "accuracy": accuracy,
            "r2": r2,
            "counts": counts,
        }

    return result


def plot_overview(table, disp_reconstructor, reco_disp_column, energy_bins, min_events):
    families = get_telescope_families(table, disp_reconstructor.subarray)
    metrics = compute_binned_metrics(
        table,
        families,
        reco_disp_column,
        energy_bins,
        min_events,
    )
    bins = energy_bins.to_value(u.TeV)

    fig, axes = plt.subplots(
        3,
        1,
        figsize=FIGSIZE["tall"],
        sharex=True,
        gridspec_kw={"hspace": 0.06},
    )

    for family, color in COLORS.items():
        horizontal_segments(
            axes[0],
            metrics[family]["accuracy"],
            bins,
            color=color,
            label=family,
        )
        horizontal_segments(
            axes[1],
            metrics[family]["r2"],
            bins,
            color=color,
            label=family,
        )

        centers = np.sqrt(bins[:-1] * bins[1:])
        axes[2].plot(
            centers,
            metrics[family]["counts"],
            marker="o",
            linestyle="",
            color=color,
            label=family,
        )

    axes[0].axvline(HIGH_ENERGY_THRESHOLD.to_value(u.TeV), color="black", ls="--")
    axes[1].axvline(HIGH_ENERGY_THRESHOLD.to_value(u.TeV), color="black", ls="--")
    axes[2].axvline(HIGH_ENERGY_THRESHOLD.to_value(u.TeV), color="black", ls="--")

    axes[0].set_ylabel(r"SIGN accuracy")
    axes[0].set_ylim(0, 1.02)
    axes[0].legend()

    axes[1].axhline(0, color="black", ls=":")
    axes[1].set_ylabel(r"$R^2$ for $|\mathrm{DISP}|$")
    axes[1].set_ylim(top=1.02)

    axes[2].axhline(min_events, color="black", ls=":", label="minimum")
    axes[2].set_yscale("log")
    axes[2].set_ylabel("Events per bin")
    axes[2].set_xlabel(r"$E_{\mathrm{true}}\,/\,\mathrm{TeV}$")
    axes[2].set_xscale("log")

    fig.suptitle("DISP performance and available statistics")
    return fig


def plot_per_telescope_metrics(
    table,
    disp_reconstructor,
    reco_disp_column,
    energy_bins,
    min_events,
):
    energy = u.Quantity(table["true_energy"]).to_value(u.TeV)
    bins = energy_bins.to_value(u.TeV)
    tel_ids = np.asarray(table["tel_id"])

    fig, axes = plt.subplots(
        2,
        2,
        figsize=FIGSIZE["tall"],
        sharex=True,
        sharey="row",
    )

    for column, family in enumerate(("LST", "MST")):
        family_tel_ids = sorted(
            tel_id
            for tel_id in np.unique(tel_ids)
            if get_telescope_family(disp_reconstructor.subarray.tel[tel_id]) == family
        )

        colors = plt.get_cmap("tab10")(np.linspace(0, 1, len(family_tel_ids)))

        for tel_id, color in zip(family_tel_ids, colors, strict=True):
            selection = tel_ids == tel_id
            fake_families = np.full(len(table), family)

            result = compute_binned_metrics(
                table,
                fake_families,
                reco_disp_column,
                energy_bins,
                min_events,
                selection_extra=selection,
            )[family]

            axes[0, column].hlines(
                result["accuracy"],
                bins[:-1],
                bins[1:],
                color=color,
                label=f"Tel {tel_id}",
            )

            axes[1, column].hlines(
                result["r2"],
                bins[:-1],
                bins[1:],
                color=color,
            )

        axes[0, column].set_title(family)
        axes[0, column].set_ylim(0, 1.02)
        axes[0, column].axvline(
            HIGH_ENERGY_THRESHOLD.to_value(u.TeV), color="black", ls="--"
        )
        axes[1, column].axvline(
            HIGH_ENERGY_THRESHOLD.to_value(u.TeV), color="black", ls="--"
        )
        axes[1, column].axhline(0, color="black", ls=":")
        axes[1, column].set_ylim(top=1.02)
        axes[1, column].set_xscale("log")
        axes[1, column].set_xlabel(r"$E_{\mathrm{true}}\,/\,\mathrm{TeV}$")
        axes[0, column].legend(fontsize="small", ncol=2)

    axes[0, 0].set_ylabel("SIGN accuracy")
    axes[1, 0].set_ylabel(r"$R^2$ for $|\mathrm{DISP}|$")
    fig.suptitle("Performance split by individual telescope")
    return fig


def get_sign_masks(table, reco_disp_column):
    true_disp = u.Quantity(table["true_disp"]).to_value(u.deg)
    reco_disp = u.Quantity(table[reco_disp_column]).to_value(u.deg)

    valid = (
        np.isfinite(true_disp)
        & np.isfinite(reco_disp)
        & (true_disp != 0)
        & (reco_disp != 0)
    )
    correct = valid & (np.sign(true_disp) == np.sign(reco_disp))
    wrong = valid & ~correct
    return valid, correct, wrong


def plot_sign_score_diagnostics(
    table,
    disp_reconstructor,
    reco_disp_column,
    sign_score_column,
):
    families = get_telescope_families(table, disp_reconstructor.subarray)
    energy = u.Quantity(table["true_energy"]).to_value(u.TeV)
    score = np.asarray(table[sign_score_column], dtype=float)
    _, correct, wrong = get_sign_masks(table, reco_disp_column)

    high_energy = energy >= HIGH_ENERGY_THRESHOLD.to_value(u.TeV)
    score_bins = np.linspace(0, 1, 21)

    fig, axes = plt.subplots(
        2,
        2,
        figsize=FIGSIZE["tall"],
    )

    for row, family in enumerate(("LST", "MST")):
        family_mask = (families == family) & high_energy & np.isfinite(score)

        axes[row, 0].hist(
            score[family_mask & correct],
            bins=score_bins,
            density=True,
            histtype="step",
            linewidth=2,
            label="correct SIGN",
        )
        axes[row, 0].hist(
            score[family_mask & wrong],
            bins=score_bins,
            density=True,
            histtype="step",
            linewidth=2,
            label="wrong SIGN",
        )
        axes[row, 0].set_ylabel(f"{family}\nDensity")
        axes[row, 0].legend()

        total, _ = np.histogram(score[family_mask], bins=score_bins)
        n_wrong, _ = np.histogram(score[family_mask & wrong], bins=score_bins)
        with np.errstate(divide="ignore", invalid="ignore"):
            wrong_fraction = n_wrong / total
        wrong_fraction[total == 0] = np.nan

        axes[row, 1].hlines(
            wrong_fraction,
            score_bins[:-1],
            score_bins[1:],
            color=COLORS[family],
        )
        axes[row, 1].set_ylim(0, 1)
        axes[row, 1].set_ylabel("Wrong-SIGN fraction")

    axes[0, 0].set_title(
        rf"SIGN-score distribution for $E_{{\rm true}} \geq {HIGH_ENERGY_THRESHOLD.to_value(u.TeV):g}\,$TeV"
    )
    axes[0, 1].set_title("Failure rate versus SIGN confidence")
    axes[1, 0].set_xlabel("SIGN score")
    axes[1, 1].set_xlabel("SIGN score")

    return fig


def compute_camera_cog_radius(table):
    lon = u.Quantity(table["hillas_fov_lon"]).to_value(u.deg)
    lat = u.Quantity(table["hillas_fov_lat"]).to_value(u.deg)
    return np.hypot(lon, lat)


def wrong_fraction_binned(values, wrong, selection, n_bins=12, log=False):
    finite = selection & np.isfinite(values)
    if finite.sum() == 0:
        return None, None

    selected = values[finite]
    low, high = np.nanquantile(selected, [0.01, 0.99])
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        return None, None

    if log and low > 0:
        bins = np.geomspace(low, high, n_bins + 1)
    else:
        bins = np.linspace(low, high, n_bins + 1)

    total, _ = np.histogram(values[finite], bins=bins)
    n_wrong, _ = np.histogram(values[finite & wrong], bins=bins)
    with np.errstate(divide="ignore", invalid="ignore"):
        fraction = n_wrong / total
    fraction[total == 0] = np.nan
    return bins, fraction


def plot_wrong_fraction_vs_event_properties(
    table,
    disp_reconstructor,
    reco_disp_column,
):
    families = get_telescope_families(table, disp_reconstructor.subarray)
    energy = u.Quantity(table["true_energy"]).to_value(u.TeV)
    _, _, wrong = get_sign_masks(table, reco_disp_column)
    high_energy = energy >= HIGH_ENERGY_THRESHOLD.to_value(u.TeV)

    diagnostics = [
        (
            "camera_cog_radius",
            compute_camera_cog_radius(table),
            r"Hillas CoG distance from camera center $/\,\mathrm{deg}$",
            False,
        )
    ]

    for column, label, unit, log in DIAGNOSTIC_COLUMNS:
        if column not in table.colnames:
            continue
        diagnostics.append(
            (
                column,
                get_values(table, column, unit=unit),
                label + (f" / {unit}" if unit is not None else ""),
                log,
            )
        )

    diagnostics = diagnostics[:4]
    if not diagnostics:
        raise ValueError("No diagnostic event properties available.")

    fig, axes = plt.subplots(
        2,
        2,
        figsize=FIGSIZE["tall"],
    )
    axes = axes.ravel()

    for ax, (_, values, label, log) in zip(axes, diagnostics, strict=False):
        for family, color in COLORS.items():
            selection = high_energy & (families == family)
            bins, fraction = wrong_fraction_binned(
                values,
                wrong,
                selection,
                log=log,
            )
            if bins is None:
                continue

            ax.hlines(
                fraction,
                bins[:-1],
                bins[1:],
                color=color,
                label=family,
            )
            if log:
                ax.set_xscale("log")

        ax.set_ylim(0, 1)
        ax.set_xlabel(label)
        ax.set_ylabel("Wrong-SIGN fraction")
        ax.legend()

    for ax in axes[len(diagnostics) :]:
        ax.set_visible(False)

    fig.suptitle(
        rf"High-energy SIGN failures: $E_{{\rm true}} \geq {HIGH_ENERGY_THRESHOLD.to_value(u.TeV):g}\,$TeV"
    )
    return fig


def plot_wrong_fraction_energy_camera_radius(
    table,
    disp_reconstructor,
    reco_disp_column,
    energy_bins,
):
    families = get_telescope_families(table, disp_reconstructor.subarray)
    energy = u.Quantity(table["true_energy"]).to_value(u.TeV)
    radius = compute_camera_cog_radius(table)
    _, _, wrong = get_sign_masks(table, reco_disp_column)

    finite_radius = np.isfinite(radius)
    radius_max = np.nanquantile(radius[finite_radius], 0.995)
    radius_bins = np.linspace(0, radius_max, 21)
    e_bins = energy_bins.to_value(u.TeV)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=FIGSIZE["default"],
        sharex=True,
        sharey=True,
    )

    mesh = None
    for ax, family in zip(axes, ("LST", "MST"), strict=True):
        selection = (
            (families == family)
            & np.isfinite(energy)
            & np.isfinite(radius)
            & (energy > 0)
        )

        total, _, _ = np.histogram2d(
            energy[selection],
            radius[selection],
            bins=(e_bins, radius_bins),
        )
        n_wrong, _, _ = np.histogram2d(
            energy[selection & wrong],
            radius[selection & wrong],
            bins=(e_bins, radius_bins),
        )

        with np.errstate(divide="ignore", invalid="ignore"):
            fraction = n_wrong / total
        fraction[total < 10] = np.nan

        mesh = ax.pcolormesh(
            e_bins,
            radius_bins,
            fraction.T,
            shading="auto",
            cmap=CTAO_CMAP_NO_BW,
            norm=Normalize(0, 1),
            rasterized=False,
        )
        ax.axvline(HIGH_ENERGY_THRESHOLD.to_value(u.TeV), color="black", ls="--")
        ax.set_xscale("log")
        ax.set_title(family)
        ax.set_xlabel(r"$E_{\mathrm{true}}\,/\,\mathrm{TeV}$")

    axes[0].set_ylabel(r"Hillas CoG distance from camera center $/\,\mathrm{deg}$")
    cbar = fig.colorbar(mesh, ax=axes, pad=0.02)
    cbar.set_label("Wrong-SIGN fraction")
    if cbar.solids is not None:
        cbar.solids.set_rasterized(False)
        cbar.solids.set_edgecolor("face")
        cbar.solids.set_linewidth(0.5)
    fig.suptitle("Where in energy and camera position do SIGN failures occur?")
    return fig


def plot_high_energy_disp_truth_vs_prediction(
    table,
    disp_reconstructor,
    reco_disp_column,
):
    families = get_telescope_families(table, disp_reconstructor.subarray)
    energy = u.Quantity(table["true_energy"]).to_value(u.TeV)
    true_norm = np.abs(u.Quantity(table["true_disp"]).to_value(u.deg))
    reco_norm = np.abs(u.Quantity(table[reco_disp_column]).to_value(u.deg))

    high_energy = energy >= HIGH_ENERGY_THRESHOLD.to_value(u.TeV)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=FIGSIZE["default"],
    )

    mesh = None
    for ax, family in zip(axes, ("LST", "MST"), strict=True):
        selection = (
            high_energy
            & (families == family)
            & np.isfinite(true_norm)
            & np.isfinite(reco_norm)
            & (true_norm >= 0)
            & (reco_norm >= 0)
        )

        if selection.sum() == 0:
            ax.set_visible(False)
            continue

        max_disp = np.nanquantile(
            np.concatenate([true_norm[selection], reco_norm[selection]]),
            0.995,
        )

        mesh = ax.hexbin(
            true_norm[selection],
            reco_norm[selection],
            gridsize=60,
            extent=(0, max_disp, 0, max_disp),
            mincnt=1,
            bins="log",
            cmap=CTAO_CMAP_NO_BW,
        )
        ax.plot([0, max_disp], [0, max_disp], color="black", ls="--")
        ax.set_xlim(0, max_disp)
        ax.set_ylim(0, max_disp)
        ax.set_aspect("equal")
        ax.set_title(family)
        ax.set_xlabel(r"True $|\mathrm{DISP}|\,/\,\mathrm{deg}$")

    axes[0].set_ylabel(r"Predicted $|\mathrm{DISP}|\,/\,\mathrm{deg}$")
    if mesh is not None:
        cbar = fig.colorbar(mesh, ax=axes, pad=0.02)
        cbar.set_label("Events per hexbin")

    fig.suptitle(
        rf"DISP-regressor behavior for $E_{{\rm true}} \geq {HIGH_ENERGY_THRESHOLD.to_value(u.TeV):g}\,$TeV"
    )
    return fig


def plot_disp_ratio_vs_energy(
    table,
    disp_reconstructor,
    reco_disp_column,
    energy_bins,
    min_events,
):
    families = get_telescope_families(table, disp_reconstructor.subarray)
    energy = u.Quantity(table["true_energy"]).to_value(u.TeV)
    true_norm = np.abs(u.Quantity(table["true_disp"]).to_value(u.deg))
    reco_norm = np.abs(u.Quantity(table[reco_disp_column]).to_value(u.deg))
    bins = energy_bins.to_value(u.TeV)

    fig, ax = plt.subplots(figsize=FIGSIZE["default"])

    for family, color in COLORS.items():
        median = np.full(len(bins) - 1, np.nan)
        q16 = np.full(len(bins) - 1, np.nan)
        q84 = np.full(len(bins) - 1, np.nan)

        family_mask = (
            (families == family)
            & np.isfinite(energy)
            & np.isfinite(true_norm)
            & np.isfinite(reco_norm)
            & (true_norm > 0)
        )
        ratio = reco_norm / true_norm

        for i, (low, high) in enumerate(zip(bins[:-1], bins[1:], strict=True)):
            selection = family_mask & (energy >= low) & (energy < high)
            if selection.sum() < min_events:
                continue
            median[i], q16[i], q84[i] = np.quantile(
                ratio[selection],
                [0.5, 0.16, 0.84],
            )

        centers = np.sqrt(bins[:-1] * bins[1:])
        valid = np.isfinite(median)
        ax.errorbar(
            centers[valid],
            median[valid],
            yerr=[median[valid] - q16[valid], q84[valid] - median[valid]],
            xerr=[centers[valid] - bins[:-1][valid], bins[1:][valid] - centers[valid]],
            linestyle="",
            marker="o",
            color=color,
            label=family,
        )

    ax.axhline(1, color="black", ls=":")
    ax.axvline(HIGH_ENERGY_THRESHOLD.to_value(u.TeV), color="black", ls="--")
    ax.set_xscale("log")
    ax.set_xlabel(r"$E_{\mathrm{true}}\,/\,\mathrm{TeV}$")
    ax.set_ylabel(
        r"$|\mathrm{DISP}_{\mathrm{reco}}| / |\mathrm{DISP}_{\mathrm{true}}|$"
    )
    ax.legend()
    ax.set_title("DISP norm bias and central 68% interval")
    return fig


def print_high_energy_summary(
    table,
    disp_reconstructor,
    reco_disp_column,
    sign_score_column,
):
    families = get_telescope_families(table, disp_reconstructor.subarray)
    energy = u.Quantity(table["true_energy"]).to_value(u.TeV)
    true_disp = u.Quantity(table["true_disp"]).to_value(u.deg)
    reco_disp = u.Quantity(table[reco_disp_column]).to_value(u.deg)
    score = np.asarray(table[sign_score_column], dtype=float)

    high_energy = energy >= HIGH_ENERGY_THRESHOLD.to_value(u.TeV)

    print(
        f"\nHigh-energy DISP diagnostics (E_true >= "
        f"{HIGH_ENERGY_THRESHOLD.to_value(u.TeV):g} TeV)"
    )
    for family in ("LST", "MST"):
        selection = (
            high_energy
            & (families == family)
            & np.isfinite(true_disp)
            & np.isfinite(reco_disp)
            & (true_disp != 0)
            & (reco_disp != 0)
        )
        if selection.sum() == 0:
            continue

        correct = np.sign(true_disp[selection]) == np.sign(reco_disp[selection])
        accuracy = correct.mean()
        r2 = r2_score(
            np.abs(true_disp[selection]),
            np.abs(reco_disp[selection]),
        )

        family_score = score[selection]
        correct_score = family_score[correct]
        wrong_score = family_score[~correct]

        print(f"  {family}: N={selection.sum()}, accuracy={accuracy:.3f}, R2={r2:.3f}")
        if len(correct_score) > 0:
            print(f"    median SIGN score, correct: {np.nanmedian(correct_score):.3f}")
        if len(wrong_score) > 0:
            print(f"    median SIGN score, wrong:   {np.nanmedian(wrong_score):.3f}")


def main():
    args = parse_args()

    events, disp_reconstructor = load_data(
        args.gamma_file,
        args.disp_reconstructor,
    )

    prefix = disp_reconstructor.prefix
    reco_disp_column = f"{prefix}_tel_parameter"
    sign_score_column = f"{prefix}_tel_sign_score"
    valid_column = f"{prefix}_tel_is_valid"

    required_columns = {
        "tel_id",
        "true_energy",
        "true_alt",
        "true_az",
        "hillas_fov_lon",
        "hillas_fov_lat",
        "hillas_psi",
        reco_disp_column,
        sign_score_column,
    }

    missing = required_columns - set(events.colnames)
    if missing:
        raise ValueError(
            "Required columns are missing from the input file: "
            + ", ".join(sorted(missing))
        )

    if valid_column in events.colnames:
        events = events[np.asarray(events[valid_column], dtype=bool)]

    if len(events) == 0:
        raise ValueError("No valid mono DISP reconstructions found.")

    events["true_disp"] = compute_true_disp(
        events,
        project_disp=args.project_disp,
    )

    energy_bins = get_energy_bins(
        events,
        energy_min=args.energy_min,
        energy_max=args.energy_max,
        bins_per_decade=args.bins_per_decade,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)

    print_high_energy_summary(
        events,
        disp_reconstructor,
        reco_disp_column,
        sign_score_column,
    )

    with PdfPages(args.output) as pdf:
        figures = [
            plot_overview(
                events,
                disp_reconstructor,
                reco_disp_column,
                energy_bins,
                args.min_events,
            ),
            plot_per_telescope_metrics(
                events,
                disp_reconstructor,
                reco_disp_column,
                energy_bins,
                args.min_events,
            ),
            plot_sign_score_diagnostics(
                events,
                disp_reconstructor,
                reco_disp_column,
                sign_score_column,
            ),
            plot_wrong_fraction_vs_event_properties(
                events,
                disp_reconstructor,
                reco_disp_column,
            ),
            plot_wrong_fraction_energy_camera_radius(
                events,
                disp_reconstructor,
                reco_disp_column,
                energy_bins,
            ),
            plot_high_energy_disp_truth_vs_prediction(
                events,
                disp_reconstructor,
                reco_disp_column,
            ),
            plot_disp_ratio_vs_energy(
                events,
                disp_reconstructor,
                reco_disp_column,
                energy_bins,
                args.min_events,
            ),
        ]

        for fig in figures:
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    main()
