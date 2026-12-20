from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse
from ..plotting import CTAO_COLORS, FIGSIZE


DISP_SOLUTIONS = np.array(
    [
        [[2.7, 0.4], [-2.5, -0.1]],
        [[2.2, -0.2], [-2.5, 2.5]],
        [[2.4, 0.3], [-2.5, -2.5]],
        [[2.6, -0.2], [-0.5, -2.8]],
    ]
)

TRUTH = np.array([2.5, 0.0])
CAMERA_CENTER = np.array([0.0, 0.0])
SOURCE_POSITION = np.array([2.85, 0.1])

SIGN_MARKERSIZE = 9
SIGN_MARKEREDGEWIDTH = 3.5


def stereo_disp_plot(
    n=2,
    highlight=None,
    hidden_telescopes=None,
    chosen_signs=None,
    reference_signs=None,
    file=None,
    compare=False,
    show_truth=False,
    show_signs=False,
    show_center=False,
    show_source=False,
    show_geometric_mean=False,
    show_reference_geometric_mean=False,
):
    """Visualize stereo DISP solutions and configurable sign choices."""

    if highlight is None:
        highlight = []

    if hidden_telescopes is None:
        hidden_telescopes = []

    if chosen_signs is None:
        chosen_signs = {}

    if reference_signs is None:
        reference_signs = {}

    hidden_telescopes = set(hidden_telescopes)

    fig, ax = plt.subplots(figsize=FIGSIZE["square"])

    all_indices = range(min(n, len(DISP_SOLUTIONS)))
    visible_indices = [index for index in all_indices if index not in hidden_telescopes]
    effective_highlight = [index for index in highlight if index in visible_indices]

    for index in visible_indices:
        disp = DISP_SOLUTIONS[index]

        alpha = 1.0 if index in effective_highlight else 0.3

        # DISP axis connecting both sign solutions
        ax.plot(
            disp[:, 0],
            disp[:, 1],
            "k--",
            alpha=alpha,
            linewidth=1,
        )

        # Sign solutions
        if show_signs:
            chosen_sign = chosen_signs.get(index, 0)

            for sign in (0, 1):
                is_chosen = sign == chosen_sign

                ax.plot(
                    disp[sign, 0],
                    disp[sign, 1],
                    marker="x",
                    color="tab:green" if is_chosen else "tab:red",
                    alpha=alpha,
                    markersize=SIGN_MARKERSIZE,
                    markeredgewidth=SIGN_MARKEREDGEWIDTH,
                    linestyle="none",
                    zorder=6 if is_chosen else 5,
                )

        else:
            ax.plot(
                disp[:, 0],
                disp[:, 1],
                "ko",
                alpha=alpha,
                markersize=10,
                fillstyle="none",
            )

        # Image ellipse
        center = disp.mean(axis=0)
        direction = disp[1] - disp[0]
        angle = np.degrees(np.arctan2(direction[1], direction[0]))

        ellipse = Ellipse(
            xy=center,
            width=1.5,
            height=0.5,
            angle=angle,
            alpha=alpha,
            edgecolor="black",
            facecolor="none",
        )
        ax.add_patch(ellipse)

    # Original closest-pair stereo combination
    if effective_highlight and compare:
        highlighted_disps = DISP_SOLUTIONS[effective_highlight]
        candidates = highlighted_disps.reshape(-1, 2)

        winner = min(
            combinations(range(len(candidates)), 2),
            key=lambda pair: np.linalg.norm(candidates[pair[0]] - candidates[pair[1]]),
        )

        result = candidates[list(winner)].mean(axis=0)

        ax.plot(
            candidates[list(winner), 0],
            candidates[list(winner), 1],
            "k:",
        )

        ax.plot(
            *result,
            "ko",
        )

        if show_truth:
            ax.plot(
                [result[0], TRUTH[0]],
                [result[1], TRUTH[1]],
                "k-",
            )

    # Geometric mean of explicitly chosen signs
    if effective_highlight and show_geometric_mean:
        chosen_points = np.array(
            [
                DISP_SOLUTIONS[index][chosen_signs.get(index, 0)]
                for index in effective_highlight
            ]
        )

        geometric_mean = chosen_points.mean(axis=0)

        # green dashed pairwise connections between all chosen sign points
        for i, j in combinations(range(len(chosen_points)), 2):
            ax.plot(
                [chosen_points[i, 0], chosen_points[j, 0]],
                [chosen_points[i, 1], chosen_points[j, 1]],
                color="tab:green",
                linestyle="--",
                linewidth=1.2,
                alpha=0.8,
                zorder=4,
            )

        ax.plot(
            *geometric_mean,
            marker="o",
            color="tab:green",
            markersize=8,
            linestyle="none",
            zorder=7,
        )

        # Reference combination, e.g. all correct signs
        if show_reference_geometric_mean:
            reference_points = np.array(
                [
                    DISP_SOLUTIONS[index][reference_signs.get(index, 0)]
                    for index in effective_highlight
                ]
            )

            reference_mean = reference_points.mean(axis=0)

            ax.plot(
                [reference_mean[0], geometric_mean[0]],
                [reference_mean[1], geometric_mean[1]],
                color="tab:gray",
                linestyle="--",
                linewidth=1.5,
                zorder=5,
            )

    if show_truth:
        ax.plot(
            *TRUTH,
            marker="D",
            color="black",
            markersize=10,
            fillstyle="none",
            linestyle="none",
            zorder=8,
        )

    if show_center:
        ax.plot(
            *CAMERA_CENTER,
            marker="+",
            color="black",
            markersize=16,
            markeredgewidth=2,
            linestyle="none",
            zorder=8,
        )

    if show_source:
        ax.plot(
            *SOURCE_POSITION,
            marker="*",
            color=CTAO_COLORS["cherenkov_cyan"],
            markeredgecolor="black",
            markeredgewidth=0.8,
            markersize=20,
            linestyle="none",
            zorder=10,
        )

    ax.set(
        xlim=(-3, 3),
        ylim=(-3, 3),
        aspect="equal",
    )

    ax.tick_params(
        axis="both",
        which="both",
        bottom=False,
        top=False,
        left=False,
        right=False,
        labelbottom=False,
        labelleft=False,
    )

    ax.set_axis_off()

    if file is not None:
        fig.savefig(
            file,
            transparent=True,
        )
        plt.close(fig)
        return None

    return fig
