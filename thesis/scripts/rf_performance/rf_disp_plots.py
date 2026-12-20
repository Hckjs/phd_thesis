from collections import defaultdict

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np

from astropy.coordinates import angular_separation
from sklearn.metrics import r2_score

from ctapipe.reco.disp import get_tel_pointing
from ctapipe.reco.preprocessing import horizontal_to_telescope

from ..plotting import CTAO_COLORS, FIGSIZE
from ..reco_fov_plots import DEFAULT_FOV_BINS, DEFAULT_FOV_RANGE, plot_reco_fov_grid


DEFAULT_DIRECTION_ENERGY_INTERVALS = (
    (0.03, 0.1),
    (0.1, 1.0),
    (1.0, 10.0),
)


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


def compute_disp_performance(
    table,
    disp_reconstructor,
    reco_disp_column,
    energy_bins,
    min_events=50,
):
    """
    Compute mono SIGN accuracy and |DISP| R^2 in bins of true energy.
    """
    true_energy = u.Quantity(table["true_energy"]).to_value(u.TeV)
    true_disp = u.Quantity(table["true_disp"]).to_value(u.deg)
    reco_disp = u.Quantity(table[reco_disp_column]).to_value(u.deg)

    families = _get_telescope_families(
        table,
        disp_reconstructor.subarray,
    )

    bins = energy_bins.to_value(u.TeV)
    n_bins = len(bins) - 1

    finite = (
        np.isfinite(true_energy)
        & np.isfinite(true_disp)
        & np.isfinite(reco_disp)
        & (true_energy > 0)
        & (true_disp != 0)
        & (reco_disp != 0)
    )

    results = {}

    for family in ("LST", "MST"):
        accuracy = np.full(n_bins, np.nan)
        r2 = np.full(n_bins, np.nan)
        n_events = np.zeros(n_bins, dtype=int)

        family_mask = finite & (families == family)

        for i, (energy_low, energy_high) in enumerate(
            zip(bins[:-1], bins[1:], strict=True)
        ):
            selection = (
                family_mask & (true_energy >= energy_low) & (true_energy < energy_high)
            )

            n_events[i] = selection.sum()
            if n_events[i] < min_events:
                continue

            true_sign = np.sign(true_disp[selection])
            reco_sign = np.sign(reco_disp[selection])
            accuracy[i] = np.mean(true_sign == reco_sign)

            true_norm = np.abs(true_disp[selection])
            reco_norm = np.abs(reco_disp[selection])

            if np.ptp(true_norm) > 0:
                r2[i] = r2_score(true_norm, reco_norm)

        results[family] = {
            "accuracy": accuracy,
            "r2": r2,
            "n_events": n_events,
        }

    return results


def plot_disp_performance(results, energy_bins):
    """
    Plot SIGN accuracy and |DISP| R^2 versus true energy.
    """
    fig, (ax_accuracy, ax_r2) = plt.subplots(
        2,
        1,
        figsize=FIGSIZE["default"],
        sharex=True,
        gridspec_kw={"hspace": 0.06},
    )

    colors = {
        "LST": CTAO_COLORS["cherenkov_blue"],
        "MST": CTAO_COLORS["cherenkov_cyan"],
    }

    bins = energy_bins.to_value(u.TeV)

    for family, color in colors.items():
        performance = results.get(family)
        if performance is None:
            continue

        for ax, metric in ((ax_accuracy, "accuracy"), (ax_r2, "r2")):
            values = performance[metric]
            valid = np.isfinite(values)
            if not np.any(valid):
                continue

            ax.hlines(
                values[valid],
                bins[:-1][valid],
                bins[1:][valid],
                color=color,
                label=family,
            )

    ax_accuracy.set_xscale("log")
    ax_accuracy.set_ylim(0.5, 1.01)
    ax_accuracy.set_ylabel(r"Accuracy $\mathrm{sgn}(\mathrm{DISP})$")
    ax_accuracy.legend(loc="lower right")

    ax_r2.axhline(
        0,
        color="black",
        linestyle="--",
    )
    ax_r2.set_xscale("log")
    ax_r2.set_ylim(-0.6, 1.01)
    ax_r2.set_xlabel(r"$E_{\mathrm{true}}\,/\,\mathrm{TeV}$")
    ax_r2.set_ylabel(r"$R^2$ score $|\mathrm{DISP}|$")
    fig.align_ylabels((ax_accuracy, ax_r2))
    return fig, (ax_accuracy, ax_r2)


def _compute_theta2(table, reco_alt_column, reco_az_column):
    true_alt = u.Quantity(table["true_alt"]).to(u.rad)
    true_az = u.Quantity(table["true_az"]).to(u.rad)
    reco_alt = u.Quantity(table[reco_alt_column]).to(u.rad)
    reco_az = u.Quantity(table[reco_az_column]).to(u.rad)

    theta = angular_separation(
        reco_az,
        reco_alt,
        true_az,
        true_alt,
    ).to(u.deg)

    return theta.to_value(u.deg) ** 2


def plot_theta2(
    table,
    disp_reconstructor,
    reco_alt_column,
    reco_az_column,
    theta2_max=0.6,
    n_bins=50,
):
    """
    Plot normalized mono theta^2 distributions for LSTs and MSTs.

    The x-axis is cropped to the right edge of the last non-empty bin.
    """
    theta2 = _compute_theta2(
        table,
        reco_alt_column=reco_alt_column,
        reco_az_column=reco_az_column,
    )
    families = _get_telescope_families(
        table,
        disp_reconstructor.subarray,
    )

    bins = np.linspace(0, theta2_max, n_bins + 1)

    fig, ax = plt.subplots(figsize=FIGSIZE["compact"])

    colors = {
        "LST": CTAO_COLORS["cherenkov_blue"],
        "MST": CTAO_COLORS["cherenkov_cyan"],
    }

    last_nonempty_bin_index = -1

    for family, color in colors.items():
        selection = (families == family) & np.isfinite(theta2)
        n_total = selection.sum()

        if n_total == 0:
            continue

        counts, _ = np.histogram(
            theta2[selection],
            bins=bins,
        )
        fraction = counts / n_total

        nonempty_bins = np.flatnonzero(counts > 0)
        if len(nonempty_bins) > 0:
            last_nonempty_bin_index = max(
                last_nonempty_bin_index,
                nonempty_bins[-1],
            )

        ax.stairs(
            fraction,
            bins,
            baseline=None,
            color=color,
            label=family,
        )

    if theta2_max is not None:
        x_max = theta2_max
    elif last_nonempty_bin_index >= 0:
        x_max = bins[last_nonempty_bin_index + 1]
    else:
        x_max = 1.0

    ax.set_xlabel(r"$\theta^2\,/\,\mathrm{deg}^2$")
    ax.set_ylabel("Fraction of events per bin")
    ax.set_xlim(0, x_max)
    ax.set_yscale("log")
    ax.legend()
    return fig, ax


def _compute_reco_fov_coordinates(table, reco_disp_column):
    psi = u.Quantity(table["hillas_psi"]).to_value(u.rad)
    hillas_fov_lon = u.Quantity(table["hillas_fov_lon"]).to(u.deg)
    hillas_fov_lat = u.Quantity(table["hillas_fov_lat"]).to(u.deg)
    reco_disp = u.Quantity(table[reco_disp_column]).to(u.deg)

    reco_fov_lon = hillas_fov_lon + reco_disp * np.cos(psi)
    reco_fov_lat = hillas_fov_lat + reco_disp * np.sin(psi)

    return reco_fov_lon, reco_fov_lat


def _compute_true_fov_coordinates(table):
    pointing_alt, pointing_az = get_tel_pointing(table)

    return horizontal_to_telescope(
        alt=table["true_alt"],
        az=table["true_az"],
        pointing_alt=pointing_alt,
        pointing_az=pointing_az,
    )


def plot_reco_fov(
    table,
    disp_reconstructor,
    reco_disp_column,
    energy_intervals=DEFAULT_DIRECTION_ENERGY_INTERVALS,
    fov_range=DEFAULT_FOV_RANGE,
    n_bins=DEFAULT_FOV_BINS,
):
    """
    Plot reconstructed mono directions in telescope FoV coordinates.

    Columns correspond to the telescope families present in the subarray.
    Rows correspond to the true-energy intervals in ``energy_intervals``.
    """
    true_energy = u.Quantity(table["true_energy"]).to_value(u.TeV)

    families = _get_telescope_families(
        table,
        disp_reconstructor.subarray,
    )

    plot_families = tuple(
        family for family in ("LST", "MST") if np.any(families == family)
    )

    if not plot_families:
        raise ValueError("No supported telescope families found.")

    reco_fov_lon, reco_fov_lat = _compute_reco_fov_coordinates(
        table,
        reco_disp_column=reco_disp_column,
    )
    true_fov_lon, true_fov_lat = _compute_true_fov_coordinates(table)

    reco_lon = reco_fov_lon.to_value(u.deg)
    reco_lat = reco_fov_lat.to_value(u.deg)
    true_lon = u.Quantity(true_fov_lon).to_value(u.deg)
    true_lat = u.Quantity(true_fov_lat).to_value(u.deg)

    panels = []
    for row, (energy_low, energy_high) in enumerate(energy_intervals):
        for family in plot_families:
            selection = (
                (families == family)
                & np.isfinite(true_energy)
                & np.isfinite(reco_lon)
                & np.isfinite(reco_lat)
                & (true_energy >= energy_low)
                & (true_energy < energy_high)
            )
            panels.append({
                "lon": reco_lon[selection],
                "lat": reco_lat[selection],
                "title": family if row == 0 else None,
                "annotation": f"{energy_low:g}--{energy_high:g} TeV",
            })

    return plot_reco_fov_grid(
        panels,
        true_lon=true_lon,
        true_lat=true_lat,
        n_rows=len(energy_intervals),
        n_cols=len(plot_families),
        fov_range=fov_range,
        n_bins=n_bins,
    )


def _get_tree_importances(model, tel_description, model_name):
    if not hasattr(model, "estimators_"):
        raise TypeError(f"{model_name} model for {tel_description} has no estimators_.")

    return np.asarray(
        [tree.feature_importances_ for tree in np.asarray(model.estimators_).ravel()]
    )


def _plot_feature_importance(
    importances,
    feature_names,
    title,
    max_features,
):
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
    ax.set_title(title)
    return fig, ax


def plot_disp_feature_importance(
    disp_reconstructor,
    max_features=7,
):
    """
    Create four feature-importance figures: DISP/SIGN for LST/MST.
    """
    grouped = defaultdict(
        lambda: {
            "DISP": [],
            "SIGN": [],
        }
    )
    feature_names = np.asarray(disp_reconstructor.features)

    for tel_description, models in disp_reconstructor._models.items():
        if len(models) != 2:
            raise ValueError(
                f"Expected two DISP models for {tel_description}, got {len(models)}."
            )

        disp_model, sign_model = models
        family = _get_telescope_family(tel_description)

        grouped[family]["DISP"].append(
            _get_tree_importances(
                disp_model,
                tel_description,
                "DISP",
            )
        )
        grouped[family]["SIGN"].append(
            _get_tree_importances(
                sign_model,
                tel_description,
                "SIGN",
            )
        )

    figures = {}

    for family in ("LST", "MST"):
        if family not in grouped:
            continue

        for model_name in ("DISP", "SIGN"):
            importances = np.concatenate(
                grouped[family][model_name],
                axis=0,
            )

            if model_name == "DISP":
                title = f"{family} DISP Regressor"
            else:
                title = f"{family} SIGN Classifier"

            figures[(family, model_name)] = _plot_feature_importance(
                importances,
                feature_names=feature_names,
                title=title,
                max_features=max_features,
            )

    return figures
