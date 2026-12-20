from __future__ import annotations

import argparse
import os
from pathlib import Path

from astropy import units as u
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from gammapy.modeling.models import (
    EBLAbsorptionNormSpectralModel,
    PowerLawSpectralModel,
)

from ..plotting import CTAO_COLORS, FIGSIZE


SALDANA_COLOR = CTAO_COLORS["cosmic_azure"]
LEGEND_FONT_SIZE = 9
EBL_MODEL_COLORS = {
    "franceschini": CTAO_COLORS["cherenkov_blue"],
    "finke": CTAO_COLORS["cherenkov_cyan"],
    "dominguez": CTAO_COLORS["interstellar_indigo"],
    "franceschini17": CTAO_COLORS["black"],
    "saldana21": SALDANA_COLOR,
}


def lighten_color(color, amount):
    """Blend a color with white.

    amount = 0 gives the original color,
    amount = 1 gives white.
    """
    rgb = to_rgb(color)
    return tuple(channel + (1 - channel) * amount for channel in rgb)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Plot EBL absorption models and save to PDF."
    )
    p.add_argument(
        "--output",
        "-o",
        required=True,
        type=Path,
        help="Output PDF path, e.g. build/plots/ebl_models.pdf",
    )
    p.add_argument(
        "--z-ebl",
        type=float,
        default=0.5,
        help="Redshift for EBL model comparison panel (default: 0.5).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.environ.setdefault(
        "GAMMAPY_DATA",
        str(Path(__file__).resolve().parents[2] / "data/sandsnake_dpps/resources/gammapy-data"),
    )
    outpath: Path = args.output
    outpath.parent.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # Panel 1: EBL model comparison
    # -------------------------------------------------------------------------
    dominguez = EBLAbsorptionNormSpectralModel.read_builtin(
        "dominguez", redshift=args.z_ebl
    )
    franceschini = EBLAbsorptionNormSpectralModel.read_builtin(
        "franceschini", redshift=args.z_ebl
    )
    finke = EBLAbsorptionNormSpectralModel.read_builtin("finke", redshift=args.z_ebl)
    franceschini17 = EBLAbsorptionNormSpectralModel.read_builtin(
        "franceschini17", redshift=args.z_ebl
    )
    saldana21 = EBLAbsorptionNormSpectralModel.read_builtin(
        "saldana-lopez21", redshift=args.z_ebl
    )

    fig, (ax_ebl, ax_model) = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=FIGSIZE["square"],
        sharex=True,
        gridspec_kw={
            "left": 0.14,
            "right": 0.97,
            "bottom": 0.09,
            "top": 0.98,
            "hspace": 0.08,
        },
    )

    energy_bounds = [0.08, 100] * u.TeV
    opts = dict(energy_bounds=energy_bounds, xunits=u.TeV)

    franceschini.plot(
        ax=ax_ebl,
        color=EBL_MODEL_COLORS["franceschini"],
        label="Franceschini 2008",
        **opts,
    )
    finke.plot(
        ax=ax_ebl,
        color=EBL_MODEL_COLORS["finke"],
        label="Finke 2010",
        **opts,
    )
    dominguez.plot(
        ax=ax_ebl,
        color=EBL_MODEL_COLORS["dominguez"],
        label="Dominguez 2011",
        **opts,
    )
    franceschini17.plot(
        ax=ax_ebl,
        color=EBL_MODEL_COLORS["franceschini17"],
        label="Franceschini 2017",
        **opts,
    )
    saldana21.plot(
        ax=ax_ebl,
        color=EBL_MODEL_COLORS["saldana21"],
        label="Saldana-Lopez 2021",
        **opts,
    )

    ax_ebl.set_ylabel(
        rf"EBL atten. / "
        rf"$\mathrm{{e}}^{{-\tau(E,z)}}\big|_{{z={args.z_ebl}}}$"
    )
    ax_ebl.set_xlabel("")
    ax_ebl.set_ylim(1e-4, 2)
    ax_ebl.grid(which="both")
    ax_ebl.legend(loc="best", fontsize=LEGEND_FONT_SIZE)

    # -------------------------------------------------------------------------
    # Panel 2: power law absorbed with Saldana-Lopez for different redshifts
    # -------------------------------------------------------------------------
    index = 3.53
    amplitude = 1.81e-12 * u.Unit("cm-2 s-1 TeV-1")
    reference = 1 * u.TeV

    pwl = PowerLawSpectralModel(
        index=index,
        amplitude=amplitude,
        reference=reference,
    )

    redshifts = [0.5, 1.0, 2.0]

    # Same base color as Saldana-Lopez in the upper panel,
    # progressively lighter for increasing redshift.
    colors = [
        SALDANA_COLOR,
        lighten_color(SALDANA_COLOR, 0.35),
        lighten_color(SALDANA_COLOR, 0.65),
    ]

    for redshift, color in zip(redshifts, colors, strict=True):
        absorption = EBLAbsorptionNormSpectralModel.read_builtin(
            "saldana-lopez21",
            redshift=redshift,
        )

        model = pwl * absorption

        model.plot(
            energy_bounds,
            ax=ax_model,
            color=color,
            label=rf"Saldana-Lopez 2021, $z={redshift:g}$",
        )

    # Intrinsic spectrum
    pwl.plot(
        energy_bounds,
        ax=ax_model,
        color="0.6",
        ls="--",
        lw=1.5,
        label="intrinsic (no EBL)",
    )

    ax_model.set_xlim(energy_bounds.value)
    ax_model.set_ylim(1e-24, 1e-8)
    ax_model.set_ylabel(
        r"Diff. flux / "
        r"$\mathrm{cm}^{-2}\,\mathrm{s}^{-1}\,\mathrm{TeV}^{-1}$"
    )
    ax_model.set_xlabel("Energy / TeV")
    ax_model.grid(which="both")
    ax_model.legend(loc="best", fontsize=LEGEND_FONT_SIZE)

    fig.savefig(outpath)
    plt.close(fig)


if __name__ == "__main__":
    main()
