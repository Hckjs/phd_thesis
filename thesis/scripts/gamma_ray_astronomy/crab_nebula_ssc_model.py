#!/usr/bin/env python3
"""
Compute a synchrotron + (Synchrotron Self-Compton + external IC) model for the Crab Nebula
with naima and save a SED plot.

Usage:
  python crab_syn_ssc.py /path/to/output.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import astropy.units as u
from astropy.constants import c
from astropy.io import ascii

import naima
from naima.models import ExponentialCutoffBrokenPowerLaw, InverseCompton, Synchrotron

file_path = Path(__file__).resolve()


def build_model():
    ecut_bpl = ExponentialCutoffBrokenPowerLaw(
        amplitude=3.699e36 / u.eV,
        e_0=1 * u.TeV,
        e_break=0.265 * u.TeV,
        alpha_1=1.5,
        alpha_2=3.233,
        e_cutoff=1863 * u.TeV,
        beta=2.0,
    )

    # Electron energy integration bounds used internally by naima
    eopts = {"Eemax": 50 * u.PeV, "Eemin": 0.1 * u.GeV}

    syn = Synchrotron(ecut_bpl, B=125 * u.uG, **eopts)

    # Compute photon density spectrum from synchrotron emission assuming R=2.1 pc
    rpwn = 2.1 * u.pc
    esy = np.logspace(-7, 9, 100) * u.eV

    # distance=0 -> luminosity (naima convention)
    lsy = syn.flux(esy, distance=0 * u.cm)
    phn_sy = lsy / (4 * np.pi * rpwn**2 * c) * 2.24

    ic = InverseCompton(
        ecut_bpl,
        seed_photon_fields=[
            "CMB",
            ["FIR", 70 * u.K, 0.5 * u.eV / u.cm**3],
            ["NIR", 5000 * u.K, 1 * u.eV / u.cm**3],
            ["SSC", esy, phn_sy],
        ],
        **eopts,
    )

    return syn, ic


def make_plot(output_path: Path, data_path: Path) -> None:
    if not data_path.exists():
        raise FileNotFoundError(
            f"Input data file not found: {data_path}\n"
            "Provide it via --data or place 'CrabNebula_spectrum.ecsv' next to the script."
        )

    syn, ic = build_model()

    data = ascii.read(str(data_path))
    fig = naima.plot_data(data, e_unit=u.eV)
    ax = fig.axes[0]

    energy = np.logspace(-7, 15, 100) * u.eV

    # Total
    ax.loglog(
        energy,
        ic.sed(energy, 2 * u.kpc) + syn.sed(energy, 2 * u.kpc),
        lw=3,
        c="k",
        label="Total",
    )

    # Individual IC components
    for i, seed, ls in zip(
        range(4), ["CMB", "FIR", "NIR", "SSC"], ["--", "-.", ":", "-"]
    ):
        ax.loglog(
            energy,
            ic.sed(energy, 2 * u.kpc, seed=seed),
            lw=2,
            c=naima.plot.color_cycle[i + 1],
            label=seed,
            ls=ls,
        )

    ax.set_ylim(1e-12, 1e-7)
    ax.legend(loc="upper right", frameon=False)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_path))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Compute Crab Synchrotron+IC (SSC+fields) model with naima and save a plot."
    )
    p.add_argument(
        "--output",
        "-o",
        type=Path,
        help="Output image path (e.g. CrabNebula_SynSSC.pdf). Parent directories are created.",
    )
    p.add_argument(
        "--data",
        type=Path,
        default=file_path.parents[2] / "data/CrabNebula_spectrum.ecsv",
        help="Path to the observed spectrum file (ECSV). Default: data/CrabNebula_spectrum.ecsv",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    make_plot(args.output, args.data)


if __name__ == "__main__":
    main()
