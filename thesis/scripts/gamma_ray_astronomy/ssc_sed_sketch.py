#!/usr/bin/env python3
"""
Create a simple Synchrotron + IC (CMB + SSC) SED sketch with naima and save the plot.

Usage:
  python ssc_sed_sketch.py /path/to/ssc_sed_sketch.pdf
  python ssc_sed_sketch.py build/ssc_sed_sketch.png

Notes:
- The output format is inferred from the file suffix (.pdf, .png, .svg, ...).
- Parent directories are created automatically.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import astropy.units as u
from astropy import constants
from naima.radiative import Synchrotron, InverseCompton
from naima.models import BrokenPowerLaw

from ..plotting import CTAO_COLORS, FIGSIZE



def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate a Synchrotron + Inverse-Compton (CMB+SSC) toy SED and save it."
    )
    p.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Output file path (e.g. build/ssc_sed_sketch.pdf). Parent dirs are created.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    outpath: Path = args.output
    outpath.parent.mkdir(parents=True, exist_ok=True)

    # Energy grid for plotting
    e = np.logspace(-4, 14.5, 1000) * u.eV

    # Electron population (toy model)
    electrons = BrokenPowerLaw(
        1e43 / u.eV,
        e_0=1 * u.GeV,
        e_break=1e12 * u.eV,
        alpha_1=2,
        alpha_2=3,
    )

    # Synchrotron model
    syn_model = Synchrotron(electrons, B=30 * u.uG)

    # SSC seed photon field from synchrotron luminosity assuming R=2.1 pc
    rpwn = 2.1 * u.pc
    esy = np.logspace(-10, 10, 50) * u.MeV
    lsy = syn_model.flux(esy, distance=0 * u.cm)  # distance=0 -> luminosity
    phn_sy = lsy / (4 * np.pi * rpwn**2 * constants.c) * 2.25

    # IC components
    ic_model = InverseCompton(
        electrons, seed_photon_fields=["CMB", ["SSC", esy, phn_sy]]
    )
    ic_model_cmb = InverseCompton(electrons, seed_photon_fields=["CMB"])
    ic_model_ssc = InverseCompton(
        electrons, seed_photon_fields=[["SSC", esy, phn_sy]], nEed=120
    )

    # --- Plot ---
    fig, ax = plt.subplots(figsize=FIGSIZE["default"])

    ax.plot(e, syn_model.sed(e), color="gray")
    ax.plot(e, ic_model.sed(e), color="gray")
    ax.plot(e, ic_model_cmb.sed(e), color="silver", linestyle="dotted", label="IC CMB")
    ax.plot(e, ic_model_ssc.sed(e), color="darkgray", linestyle="--", label="IC SSC")

    ax.plot(
        e,
        syn_model.sed(e) + ic_model.sed(e),
        color=CTAO_COLORS["cosmic_azure"],
        lw=2,
        label="IC + Synchrotron",
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylabel(r"$\mathrm{E}^2 \frac{\mathrm{dN}}{\mathrm{dE}}$ / arbitrary units")
    ax.set_xlabel("Energy / arbitrary units")

    ax.set_ylim(3e-11, 6e-7)
    ax.set_xlim(e.min().value, e.max().value)

    ax.text(
        3.5e-4,
        1.3e-8,
        r"$\Gamma_{sync}=\frac{\Gamma_{e} + 1}{2}$",
        rotation=50,
        fontsize=8.5,
    )
    ax.text(0.5e2, 2.5e-7, r"$\Gamma_{sync}=\frac{\Gamma_{e} + 2}{2}$", fontsize=8.5)

    ax.text(
        11e6,
        0.8e-9,
        r"$\Gamma_{IC}=\frac{\Gamma_{e} + 1}{2}$",
        rotation=50,
        fontsize=8.5,
    )
    ax.text(2.3e12, 1.5e-9, r"$\Gamma_{IC}=\Gamma_{e} + 1$", rotation=-42, fontsize=8.5)

    ax.text(5e0, 2e-8, "Synchrotron", fontsize=13, alpha=0.7)
    ax.text(5e8, 2e-8, "Inverse Compton", fontsize=13, alpha=0.7)

    ax.text(8e10, 1e-9, "CMB", fontsize=8.5, color="silver")
    ax.text(0.5e13, 2.5e-10, "SSC", fontsize=8.5, color="darkgray", rotation=-60)

    # ax.legend(frameon=False)

    fig.subplots_adjust(right=1)

    # Save (format inferred from suffix)
    fig.savefig(outpath)
    plt.close(fig)


if __name__ == "__main__":
    main()
