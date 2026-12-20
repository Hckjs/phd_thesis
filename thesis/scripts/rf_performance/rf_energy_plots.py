from collections import defaultdict

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np

from astropy.table import QTable
from matplotlib.colors import LogNorm
from pyirf.benchmarks import energy_bias_resolution
from ..plotting import CTAO_COLORS, CTAO_CMAP_NO_BW, FIGSIZE


def _get_telescope_family(tel_description):
    name = str(tel_description).upper()

    if "LST" in name:
        return "LST"

    if "MST" in name:
        return "MST"

    raise ValueError(f"Unsupported telescope type: {tel_description}")


def _get_telescope_families(table, subarray):
    return np.array(
        [_get_telescope_family(subarray.tel[tel_id]) for tel_id in table["tel_id"]]
    )


def plot_energy_migration_matrix(
    table,
    reco_energy_column,
    energy_bins,
    ax=None,
):
    true_energy = u.Quantity(table["true_energy"]).to_value(u.TeV)
    reco_energy = u.Quantity(table[reco_energy_column]).to_value(u.TeV)

    valid = (
        np.isfinite(true_energy)
        & np.isfinite(reco_energy)
        & (true_energy > 0)
        & (reco_energy > 0)
    )

    bins = energy_bins.to_value(u.TeV)

    counts, _, _ = np.histogram2d(
        true_energy[valid],
        reco_energy[valid],
        bins=(bins, bins),
    )

    norm = counts.sum(axis=1, keepdims=True)

    with np.errstate(divide="ignore", invalid="ignore"):
        matrix = counts / norm

    matrix[matrix == 0] = np.nan

    if ax is None:
        _, ax = plt.subplots(figsize=FIGSIZE["default"])

    finite = matrix[np.isfinite(matrix)]

    mesh = ax.pcolormesh(
        bins,
        bins,
        matrix.T,
        shading="auto",
        cmap=CTAO_CMAP_NO_BW,
        rasterized=False,
        norm=LogNorm(
            vmin=finite.min(),
            vmax=finite.max(),
        ),
    )

    ax.plot(
        [bins[0], bins[-1]],
        [bins[0], bins[-1]],
        color="black",
        linestyle="--",
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$E_{\mathrm{true}}\,/\,\mathrm{TeV}$")
    ax.set_ylabel(r"$E_{\mathrm{reco}}\,/\,\mathrm{TeV}$")

    cbar = ax.figure.colorbar(mesh, ax=ax)
    cbar.set_label(r"$P(E_{\mathrm{reco}} \mid E_{\mathrm{true}})$")
    if cbar.solids is not None:
        cbar.solids.set_rasterized(False)
        cbar.solids.set_edgecolor("face")
        cbar.solids.set_linewidth(0.5)

    return ax


def compute_energy_bias_resolution(
    table,
    energy_regressor,
    reco_energy_column,
    energy_bins,
    min_events=20,
):
    """
    Compute mono energy bias and resolution separately for LSTs and MSTs.
    """
    families = _get_telescope_families(
        table,
        energy_regressor.subarray,
    )

    selections = {
        "LST": families == "LST",
        "MST": families == "MST",
    }

    results = {}

    for label, selection in selections.items():
        events = QTable()
        events["true_energy"] = table["true_energy"][selection]
        events["reco_energy"] = table[reco_energy_column][selection]

        valid = (
            np.isfinite(events["true_energy"])
            & np.isfinite(events["reco_energy"])
            & (events["true_energy"] > 0)
            & (events["reco_energy"] > 0)
        )

        events = events[valid]

        performance = energy_bias_resolution(
            events,
            energy_bins,
            energy_type="true",
        )

        valid_bins = (
            np.isfinite(performance["bias"])
            & np.isfinite(performance["resolution"])
            & (performance["n_events"] >= min_events)
        )

        results[label] = performance[valid_bins]

    return results


def plot_energy_bias(results):
    fig, ax = plt.subplots(figsize=FIGSIZE["compact"])

    colors = {
        "LST": CTAO_COLORS["cherenkov_blue"],
        "MST": CTAO_COLORS["cherenkov_cyan"],
    }

    for label, color in colors.items():
        performance = results.get(label)
        if performance is None or len(performance) == 0:
            continue

        ax.hlines(
            performance["bias"],
            performance["true_energy_low"],
            performance["true_energy_high"],
            label=label,
            color=color,
        )

    ax.axhline(
        0,
        color="black",
        linestyle="--",
    )

    ax.set_xscale("log")
    ax.set_xlabel(r"$E_{\mathrm{true}}\,/\,\mathrm{TeV}$")
    ax.set_ylabel("Energy bias")
    ax.legend()
    return fig, ax


def plot_energy_resolution(results):
    fig, ax = plt.subplots(figsize=FIGSIZE["compact"])

    colors = {
        "LST": CTAO_COLORS["cherenkov_blue"],
        "MST": CTAO_COLORS["cherenkov_cyan"],
    }

    for label, color in colors.items():
        performance = results.get(label)
        if performance is None or len(performance) == 0:
            continue

        ax.hlines(
            performance["resolution"],
            performance["true_energy_low"],
            performance["true_energy_high"],
            color=color,
            label=label,
        )

    ax.set_xscale("log")
    ax.set_xlabel(r"$E_{\mathrm{true}}\,/\,\mathrm{TeV}$")
    ax.set_ylabel("Energy resolution")
    ax.legend()
    return fig, ax


def plot_energy_feature_importance(
    energy_regressor,
    max_features=7,
):
    grouped = defaultdict(list)
    feature_names = np.asarray(energy_regressor.features)

    for tel_description, model in energy_regressor._models.items():
        if not hasattr(model, "estimators_"):
            raise TypeError(f"Model for {tel_description} has no estimators_.")

        family = _get_telescope_family(tel_description)

        tree_importances = np.asarray(
            [
                tree.feature_importances_
                for tree in np.asarray(model.estimators_).ravel()
            ]
        )

        grouped[family].append(tree_importances)

    figures = {}

    for family in ("LST", "MST"):
        if family not in grouped:
            continue

        # Combine all trees from all regressors belonging to this family.
        importances = np.concatenate(
            grouped[family],
            axis=0,
        )

        mean = importances.mean(axis=0)

        order = np.argsort(mean)
        if max_features is not None:
            order = order[-max_features:]

        fig, ax = plt.subplots(
            figsize=FIGSIZE["compact"],
        )

        y = np.arange(len(order))

        ax.boxplot(
            importances[:, order],
            positions=y,
            vert=False,
            sym="",
            widths=0.5,
            medianprops={
                "color": CTAO_COLORS["cherenkov_blue"],
            },
        )

        rng = np.random.default_rng(0)

        for y_pos, feature_index in enumerate(order):
            values = importances[:, feature_index]

            y_jitter = rng.normal(
                y_pos,
                0.06,
                size=len(values),
            )

            ax.scatter(
                values,
                y_jitter,
                s=8,
                alpha=0.3,
                color=CTAO_COLORS["cherenkov_cyan"],
            )

            ax.scatter(
                mean[feature_index],
                y_pos,
                marker="o",
                s=35,
                color="black",
                zorder=3,
            )

        ax.set_yticks(y)
        ax.set_yticklabels(feature_names[order])

        ax.set_xlabel("Feature importance")
        ax.set_title(f"{family} Energy Regressor")
        figures[family] = (fig, ax)

    return figures
