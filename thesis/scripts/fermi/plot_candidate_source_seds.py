#!/usr/bin/env python3
"""Create Fermi SED plots for all grouped sources in a candidate ECSV file."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from astropy.table import QTable


CATALOGS = ("4FGL", "3FHL", "4FHL")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--analysis-dir", type=Path, required=True)
    parser.add_argument("--resources-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--merged", type=Path)
    parser.add_argument(
        "--array-configs",
        nargs="+",
        default=["full_array"],
        help="Array configurations forwarded to plot_fermi_source_sed.py.",
    )
    parser.add_argument("--no-crab", action="store_true")
    parser.add_argument("--no-requirements", action="store_true")
    parser.add_argument("--no-magic", action="store_true")
    parser.add_argument("--no-veritas", action="store_true")
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Do not regenerate PDF files that already exist.",
    )
    return parser.parse_args()


def normalize_string(value) -> str:
    if value is None or np.ma.is_masked(value):
        return ""
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    return str(value).strip()


def source_directory_name(source_name: str) -> str:
    """Return a deterministic, filesystem-safe directory name."""
    value = source_name.strip().lower().replace("+", "p").replace("-", "m")
    value = re.sub(r"[^a-z0-9]+", "_", value).strip("_")
    if not value:
        raise ValueError(f"Cannot derive a directory name from {source_name!r}")
    return value


def selected_catalogs(row) -> list[tuple[str, str]]:
    result = []
    for catalog in CATALOGS:
        column = f"source_name_{catalog}"
        status_column = f"status_{catalog}"
        missing = {column, status_column} - set(row.colnames)
        if missing:
            raise ValueError(
                f"Candidate ECSV is missing required columns: {sorted(missing)}"
            )
        source_name = normalize_string(row[column])
        status = normalize_string(row[status_column]).lower()
        if source_name and status == "success":
            result.append((catalog, source_name))
    if not result:
        raise ValueError(
            f"Candidate row {normalize_string(row['source_name'])!r} has no catalog fit"
        )
    return result


def output_jobs(row, output_dir: Path):
    source_name = normalize_string(row["source_name"])
    source_dir = output_dir / source_directory_name(source_name)
    catalogs = selected_catalogs(row)
    has_prior = bool(row["has_redshift_prior"])

    if has_prior:
        return [
            {
                "catalog_sources": [(catalog, catalog_source_name)],
                "output": source_dir / f"sed_{catalog.lower()}.pdf",
                "catalog_color": "cherenkov_cyan",
            }
            for catalog, catalog_source_name in catalogs
        ]

    return [
        {
            "catalog_sources": catalogs,
            "output": source_dir / "sed_all_catalogs.pdf",
        }
    ]


def plot_command(args: argparse.Namespace, job: dict) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "scripts.fermi.plot_fermi_source_sed",
    ]
    for catalog, source_name in job["catalog_sources"]:
        command.extend(["--catalog-source", catalog, source_name])
    command.extend(
        [
            "--info-parameters",
            "standard",
            "--array-configs",
            *args.array_configs,
            "--analysis-dir",
            str(args.analysis_dir),
            "--resources-dir",
            str(args.resources_dir),
            "--output",
            str(job["output"]),
        ]
    )
    if args.merged is not None:
        command.extend(["--merged", str(args.merged)])
    if "catalog_color" in job:
        command.extend(["--catalog-color", job["catalog_color"]])
    for option in ("no_crab", "no_requirements", "no_magic", "no_veritas"):
        if getattr(args, option):
            command.append(f"--{option.replace('_', '-')}")
    return command


def main() -> None:
    args = parse_args()
    candidates = QTable.read(args.candidates, format="ascii.ecsv")
    required = {"source_name", "has_redshift_prior"}
    missing = required - set(candidates.colnames)
    if missing:
        raise ValueError(f"Candidate ECSV is missing columns: {sorted(missing)}")

    thesis_dir = Path(__file__).resolve().parents[2]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    seen_directories = {}
    n_plots = 0
    for row in candidates:
        source_name = normalize_string(row["source_name"])
        directory = source_directory_name(source_name)
        previous = seen_directories.setdefault(directory, source_name)
        if previous != source_name:
            raise ValueError(
                f"Source-directory collision between {previous!r} and {source_name!r}"
            )

        for job in output_jobs(row, args.output_dir):
            if args.skip_existing and job["output"].is_file():
                print(f"Skipping existing {job['output']}")
                continue
            job["output"].parent.mkdir(parents=True, exist_ok=True)
            source_text = ", ".join(
                f"{catalog}:{source_name}"
                for catalog, source_name in job["catalog_sources"]
            )
            print(
                f"Plotting {source_text} -> {job['output']}",
                flush=True,
            )
            subprocess.run(plot_command(args, job), cwd=thesis_dir, check=True)
            n_plots += 1

    print(f"Created {n_plots} candidate SED plot(s) in {args.output_dir}")


if __name__ == "__main__":
    main()
