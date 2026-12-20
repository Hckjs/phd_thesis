#!/usr/bin/env python3

import argparse
from pathlib import Path

import astropy.units as u
import numpy as np
from ctapipe.io import EventSource


def format_range(minimum: float, maximum: float, precision: int = 3) -> str:
    """Format equal limits as one value and unequal limits as a range."""
    if np.isclose(minimum, maximum):
        return f"{minimum:.{precision}f}"

    return f"{minimum:.{precision}f} -- {maximum:.{precision}f}"


def print_simulation_metadata(path: Path) -> None:
    """Print MC generation parameters stored in a ctapipe-readable file."""
    print(f"\nFile: {path}")

    with EventSource(input_url=path) as source:
        obs_id, config = next(iter(source.simulation_config.items()))
        observation_block = source.observation_blocks[obs_id]

        pointing_alt = observation_block.subarray_pointing_lat.to(u.deg)
        pointing_az = observation_block.subarray_pointing_lon.to(u.deg)

        zenith = 90.0 - pointing_alt.to_value(u.deg)
        azimuth = pointing_az.to_value(u.deg) % 360.0

        energy_min = config.energy_range_min.to_value(u.TeV)
        energy_max = config.energy_range_max.to_value(u.TeV)

        viewcone_min = config.min_viewcone_radius.to_value(u.deg)
        viewcone_max = config.max_viewcone_radius.to_value(u.deg)

        # These describe the generated primary-direction range.
        altitude_min = config.min_alt.to_value(u.deg)
        altitude_max = config.max_alt.to_value(u.deg)
        generated_zenith_min = 90.0 - altitude_max
        generated_zenith_max = 90.0 - altitude_min

        generated_azimuth_min = config.min_az.to_value(u.deg) % 360.0
        generated_azimuth_max = config.max_az.to_value(u.deg) % 360.0

        print(f"  obs_id:                 {obs_id}")
        print(f"  energy minimum:         {energy_min:.6g} TeV")
        print(f"  energy maximum:         {energy_max:.6g} TeV")
        print(f"  spectral index:         {config.spectral_index:.6g}")
        print(f"  diffuse simulation:     {config.diffuse}")
        print(
            f"  view-cone radius:       {format_range(viewcone_min, viewcone_max)} deg"
        )
        print(f"  pointing zenith:        {zenith:.6g} deg")
        print(f"  pointing azimuth:       {azimuth:.6g} deg")
        print(
            "  generated zenith range: "
            f"{format_range(generated_zenith_min, generated_zenith_max)} deg"
        )
        print(
            "  generated azimuth range:"
            f" {format_range(generated_azimuth_min, generated_azimuth_max)} deg"
        )
        print(f"  shower reuse:           {config.shower_reuse:g}")
        print(f"  subarray events:         {len(source):,}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Print MC generation metadata from simtel or ctapipe files."
    )
    parser.add_argument(
        "files",
        nargs="+",
        type=Path,
        help="One or more representative simtel or ctapipe HDF5 files.",
    )
    args = parser.parse_args()

    for path in args.files:
        if not path.is_file():
            print(f"\nFile not found: {path}")
            continue

        try:
            print_simulation_metadata(path)
        except Exception as error:
            print(f"\nCould not read {path}: {error}")


if __name__ == "__main__":
    main()
