"""Read and cache the TeVCat snapshot shared by the sky map and cross-matching."""

import argparse
import base64
import json
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import astropy.units as u
from astropy.coordinates import SkyCoord


DEFAULT_TEVCAT_PATH = Path(__file__).resolve().parents[2] / "data/catalogs/tevcat.html"
TEVCAT_SAMPLES = {
    "default": {"Default Catalog"},
    "new": {"Newly Announced"},
    "all": {"Default Catalog", "Newly Announced"},
}


def read_tevcat_catalog(path, sample="all"):
    """Read the selected samples from the data embedded in the TeVCat page."""
    html = path.read_text(encoding="utf-8", errors="replace")
    payload = re.search(r'\bvar\s+dat\s*=\s*"([A-Za-z0-9+/=]+)"', html)
    length = re.search(r"\bpytevcat\s*=\s*(\d+)\s*;", html)
    if payload is None or length is None:
        raise ValueError(f"{path}: TeVCat source data are missing from the catalog page")
    encoded = payload[1][:int(length[1])]
    data = json.loads(base64.b64decode(encoded, validate=True))

    accepted_catalogs = {
        key for key, catalog in data["catalogs"].items()
        if catalog["name"] in TEVCAT_SAMPLES[sample]
    }
    return [
        row for row in data["sources"]
        if str(row["catalog_id"]) in accepted_catalogs
    ]


def tevcat_position(row):
    ra, dec = row.get("coord_ra"), row.get("coord_dec")
    if not ra or not dec:
        return None
    return SkyCoord(ra, dec, unit=(u.hourangle, u.deg), frame="fk5").icrs


def ensure_tevcat_snapshot(path):
    """Download and validate a snapshot when the requested file is missing."""
    if path.exists():
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmpdir:
        download = Path(tmpdir) / path.name
        subprocess.run(
            ["curl", "-L", "--fail", "https://www.tevcat.org/", "-o", str(download)],
            check=True,
        )
        if not read_tevcat_catalog(download):
            raise ValueError(f"{download}: no sources in the adopted TeVCat samples")
        if not path.exists():
            download.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=ensure_tevcat_snapshot.__doc__)
    parser.add_argument("path", type=Path)
    ensure_tevcat_snapshot(parser.parse_args().path)
