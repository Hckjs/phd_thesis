from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from sklearn.metrics import auc, roc_curve

from ..plotting import CTAO_COLORS, FIGSIZE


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


def _get_family_scores(
    table,
    particle_classifier,
    score_column,
    family,
):
    families = _get_telescope_families(
        table,
        particle_classifier.subarray,
    )

    scores = np.asarray(
        table[score_column],
        dtype=float,
    )

    selection = (families == family) & np.isfinite(scores)

    return scores[selection]


def plot_particle_score_distribution(
    gamma_table,
    proton_table,
    particle_classifier,
    score_column,
    n_bins=50,
):
    """
    Plot normalized mono gammaness distributions for gamma rays and protons.

    Telescope families are encoded by color and particle type by line style.
    """
    if n_bins <= 0:
        raise ValueError("n_bins must be larger than zero.")

    fig, ax = plt.subplots(figsize=FIGSIZE["compact"])

    colors = {
        "LST": CTAO_COLORS["cherenkov_blue"],
        "MST": CTAO_COLORS["cherenkov_cyan"],
    }

    linestyles = {
        "Gamma": "-",
        "Proton": "--",
    }

    bins = np.linspace(
        0,
        1,
        n_bins + 1,
    )

    for family, color in colors.items():
        gamma_scores = _get_family_scores(
            gamma_table,
            particle_classifier,
            score_column,
            family,
        )

        proton_scores = _get_family_scores(
            proton_table,
            particle_classifier,
            score_column,
            family,
        )

        if len(gamma_scores) > 0:
            ax.hist(
                gamma_scores,
                bins=bins,
                density=True,
                histtype="step",
                linewidth=1.8,
                linestyle=linestyles["Gamma"],
                color=color,
                label=f"{family} Gamma",
            )

        if len(proton_scores) > 0:
            ax.hist(
                proton_scores,
                bins=bins,
                density=True,
                histtype="step",
                linewidth=1.8,
                linestyle=linestyles["Proton"],
                color=color,
                label=f"{family} Proton",
            )

    ax.set_xlim(0, 1)

    ax.set_xlabel("Gammaness")
    ax.set_ylabel("Probability density")

    ax.legend()
    return fig, ax


def plot_particle_roc_curves(
    gamma_table,
    proton_table,
    particle_classifier,
    score_column,
):
    """
    Plot mono ROC curves for LSTs and MSTs in a single figure.

    Gamma rays are treated as the positive class, so the true-positive
    rate corresponds to gamma efficiency and the false-positive rate
    corresponds to proton acceptance.
    """
    fig, ax = plt.subplots(figsize=FIGSIZE["half_square"], layout="constrained")

    colors = {
        "LST": CTAO_COLORS["cherenkov_blue"],
        "MST": CTAO_COLORS["cherenkov_cyan"],
    }

    for family, color in colors.items():
        gamma_scores = _get_family_scores(
            gamma_table,
            particle_classifier,
            score_column,
            family,
        )

        proton_scores = _get_family_scores(
            proton_table,
            particle_classifier,
            score_column,
            family,
        )

        if len(gamma_scores) == 0 or len(proton_scores) == 0:
            continue

        y_true = np.concatenate(
            [
                np.ones(len(gamma_scores), dtype=np.int8),
                np.zeros(len(proton_scores), dtype=np.int8),
            ]
        )

        scores = np.concatenate(
            [
                gamma_scores,
                proton_scores,
            ]
        )

        false_positive_rate, true_positive_rate, _ = roc_curve(
            y_true,
            scores,
        )

        roc_auc = auc(
            false_positive_rate,
            true_positive_rate,
        )

        ax.plot(
            false_positive_rate,
            true_positive_rate,
            color=color,
            label=f"{family} (AUC = {roc_auc:.3f})",
        )

    ax.plot(
        [0, 1],
        [0, 1],
        color="black",
        linestyle="--",
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    ax.set_xlabel("Proton acceptance")
    ax.set_ylabel("Gamma efficiency")
    ax.legend(loc="lower right", fontsize=9)
    return fig, ax


def plot_particle_feature_importance(
    particle_classifier,
    max_features=7,
):
    """
    Plot Random Forest feature importances separately for LSTs and MSTs.

    Each point corresponds to the feature importance of one individual
    decision tree. Trees from all models belonging to the same telescope
    family are combined.
    """
    grouped = defaultdict(list)

    feature_names = np.asarray(
        particle_classifier.features,
    )

    for tel_description, model in particle_classifier._models.items():
        if not hasattr(model, "estimators_"):
            raise TypeError(f"Model for {tel_description} has no estimators_.")

        family = _get_telescope_family(
            tel_description,
        )

        tree_importances = np.asarray(
            [
                tree.feature_importances_
                for tree in np.asarray(model.estimators_).ravel()
            ]
        )

        grouped[family].append(
            tree_importances,
        )

    figures = {}

    for family in ("LST", "MST"):
        if family not in grouped:
            continue

        # Combine all trees from all classifiers belonging to this family.
        importances = np.concatenate(
            grouped[family],
            axis=0,
        )

        mean = importances.mean(
            axis=0,
        )

        order = np.argsort(mean)

        if max_features is not None:
            order = order[-max_features:]

        fig, ax = plt.subplots(
            figsize=FIGSIZE["compact"],
        )

        y = np.arange(
            len(order),
        )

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
            values = importances[
                :,
                feature_index,
            ]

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
        ax.set_yticklabels(
            feature_names[order],
        )

        ax.set_xlabel("Feature importance")
        ax.set_title(f"{family} Particle Classifier")
        figures[family] = (fig, ax)

    return figures
