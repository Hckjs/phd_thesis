import argparse

from astropy.table import QTable, vstack


def merge_4lac(
    high_lat_path: str,
    low_lat_path: str,
    output_path: str,
) -> None:
    high_lat = QTable.read(high_lat_path, hdu=1)
    low_lat = QTable.read(low_lat_path, hdu=1)

    if high_lat.colnames != low_lat.colnames:
        only_high = set(high_lat.colnames) - set(low_lat.colnames)
        only_low = set(low_lat.colnames) - set(high_lat.colnames)

        raise ValueError(
            "4LAC catalog columns do not match.\n"
            f"Only in high-latitude catalog: {sorted(only_high)}\n"
            f"Only in low-latitude catalog: {sorted(only_low)}"
        )

    # Preserve the origin of each source in the merged catalog.
    high_lat["LAC_sample"] = "high_lat"
    low_lat["LAC_sample"] = "low_lat"

    merged = vstack(
        [high_lat, low_lat],
        join_type="exact",
        metadata_conflicts="silent",
    )

    merged.write(
        output_path,
        format="fits",
        overwrite=True,
    )

    print(f"High-latitude sources: {len(high_lat)}")
    print(f"Low-latitude sources:  {len(low_lat)}")
    print(f"Merged sources:        {len(merged)}")
    print(f"Output: {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge the high- and low-latitude 4LAC-DR3 FITS catalogs."
    )
    parser.add_argument(
        "high_lat",
        help="High-latitude 4LAC-DR3 FITS catalog",
    )
    parser.add_argument(
        "low_lat",
        help="Low-latitude 4LAC-DR3 FITS catalog",
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        help="Output merged FITS file",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    merge_4lac(
        high_lat_path=args.high_lat,
        low_lat_path=args.low_lat,
        output_path=args.output,
    )
