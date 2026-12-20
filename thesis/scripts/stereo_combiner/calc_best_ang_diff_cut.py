#!/usr/bin/env python3
"""
Study a minimum Hillas-axis angle cut for StereoDispCombiner multiplicity-2 events.

The input is one or more ctapipe DL2 HDF5 files reconstructed with a
StereoDispCombiner *without* a min_ang_diff cut. The script applies candidate
angle cuts offline; no repeated stereo reconstruction is needed.

Main outputs
------------
1. angular_error_vs_axis_angle.(png|pdf)
   2D distribution of angular reconstruction error vs. folded Hillas-axis angle
   for effective multiplicity 2, with median / 68% / 95% curves.

2. headtail_vs_axis_angle.(png|pdf)
   MC-truth study of the DISP head-tail choice. For each m=2 event, all four sign
   combinations are evaluated. The sign combination selected by the same
   weighted-SSE criterion as StereoDispCombiner is compared to the combination
   closest to the true direction ("oracle").

3. cut_scan.(png|pdf) and cut_scan.csv
   Gamma retention, angular-resolution quantiles, head-tail success rate, and
   simple cut-selection heuristics vs. min_ang_diff.

4. angular_resolution_vs_energy.(png|pdf)
   Angular resolution of the *full reconstructed sample* after virtual angle
   cuts, in true-energy bins.

5. relative_acceptance_vs_energy.(png|pdf)
   Number of retained reconstructed gamma events after the virtual cut divided
   by the number before the cut. If all input files share the same MC generation
   configuration, this is also the relative effective-area change caused by this
   cut alone.

6. angle_binned.csv and summary.txt

Assumptions
-----------
- The StereoDispCombiner prefix is the same prefix used for the telescope-wise
  DISP reconstruction, as in the implementation supplied with this analysis.
- Effective multiplicity follows the table-wise StereoDispCombiner logic:
  number of telescope rows with <prefix>_tel_is_valid == True before applying
  min_ang_diff / n_best_tels.
- The input contains MC truth (true_alt, true_az, true_energy) for performance
  evaluation.

Examples
--------
python analyze_stereo_disp_angle_cut.py gamma_*.dl2.h5 --prefix disp

python analyze_stereo_disp_angle_cut.py gamma_*.dl2.h5 \
    --prefix disp \
    --weights aspect-weighted-intensity \
    --cuts 0 2 5 7.5 10 12.5 15 20 25 30 \
    --comparison-cuts 0 5 10 15 20
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import astropy.units as u
import matplotlib.pyplot as plt

from ..plotting import FIGSIZE
import numpy as np
from astropy.coordinates import AltAz, SkyCoord, angular_separation

from ctapipe.coordinates import TelescopeFrame
from ctapipe.io import TableLoader


SIGN_COMBINATIONS = np.array(
    [
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1],
    ],
    dtype=np.int8,
)


@dataclass
class EventData:
    true_energy_tev: np.ndarray
    angular_error_deg: np.ndarray
    stereo_valid: np.ndarray
    multiplicity: np.ndarray
    axis_angle_deg: np.ndarray
    primary_id: np.ndarray


@dataclass
class Multi2Data:
    true_energy_tev: np.ndarray
    axis_angle_deg: np.ndarray
    angular_error_deg: np.ndarray
    primary_id: np.ndarray
    selected_sign_index: np.ndarray
    oracle_sign_index: np.ndarray
    selected_sign_correct: np.ndarray
    oracle_error_deg: np.ndarray
    recomputed_selected_error_deg: np.ndarray


def _as_array(column) -> np.ndarray:
    """Return a normal ndarray, filling masked values with NaN when possible."""
    arr = np.asanyarray(column)
    if np.ma.isMaskedArray(arr):
        if np.issubdtype(arr.dtype, np.number):
            arr = np.ma.filled(arr, np.nan)
        else:
            arr = np.ma.filled(arr, False)
    return np.asarray(arr)


def _quantity_to_value(table, name: str, unit: u.Unit) -> np.ndarray:
    col = table[name]
    try:
        q = col.quantity
    except AttributeError:
        q = u.Quantity(col)

    if q.unit == u.dimensionless_unscaled:
        # This is useful for custom / hand-written tables where units were lost.
        q = q.value * unit

    values = q.to_value(unit)
    if np.ma.isMaskedArray(values):
        values = np.ma.filled(values, np.nan)
    return np.asarray(values, dtype=float)


def _find_column(colnames: Iterable[str], candidates: Iterable[str], label: str) -> str:
    colnames = set(colnames)
    for candidate in candidates:
        if candidate in colnames:
            return candidate
    raise KeyError(f"Could not find {label}. Tried: {', '.join(candidates)}")


def detect_prefix(colnames: Iterable[str]) -> str:
    """Auto-detect a DISP/StereoDispCombiner prefix from joined TableLoader columns."""
    names = set(colnames)
    candidates: list[str] = []

    suffix = "_tel_parameter"
    for name in names:
        if not name.endswith(suffix):
            continue
        prefix = name[: -len(suffix)]
        required = {
            f"{prefix}_tel_is_valid",
            f"{prefix}_alt",
            f"{prefix}_az",
            f"{prefix}_is_valid",
        }
        if required.issubset(names):
            candidates.append(prefix)

    candidates = sorted(set(candidates))
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise RuntimeError(
            "Could not auto-detect the StereoDispCombiner prefix. "
            "Pass it explicitly with --prefix."
        )
    raise RuntimeError(
        "Multiple possible StereoDispCombiner prefixes found: "
        f"{', '.join(candidates)}. Pass the desired one with --prefix."
    )


def folded_axis_difference_deg(
    psi1_deg: np.ndarray, psi2_deg: np.ndarray
) -> np.ndarray:
    """Same axis-invariant folding used by check_ang_diff: result in [0, 90] deg."""
    diff = np.abs(psi1_deg - psi2_deg) % 180.0
    return np.minimum(diff, 180.0 - diff)


def spherical_separation_deg(
    az1_deg: np.ndarray,
    alt1_deg: np.ndarray,
    az2_deg: np.ndarray,
    alt2_deg: np.ndarray,
) -> np.ndarray:
    return np.rad2deg(
        angular_separation(
            np.deg2rad(az1_deg),
            np.deg2rad(alt1_deg),
            np.deg2rad(az2_deg),
            np.deg2rad(alt2_deg),
        )
    )


def event_boundaries(table) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return starts, row counts and row->event indices for contiguous event blocks."""
    obs = _as_array(table["obs_id"])
    event = _as_array(table["event_id"])
    if len(table) == 0:
        return (
            np.array([], dtype=int),
            np.array([], dtype=int),
            np.array([], dtype=int),
        )

    change = np.empty(len(table), dtype=bool)
    change[0] = True
    change[1:] = (obs[1:] != obs[:-1]) | (event[1:] != event[:-1])
    starts = np.flatnonzero(change)
    counts = np.diff(np.append(starts, len(table)))
    row_to_event = np.repeat(np.arange(len(starts)), counts)
    return starts, counts, row_to_event


def calculate_weights(table, rows: np.ndarray, scheme: str) -> np.ndarray:
    if scheme == "none":
        return np.ones(len(rows), dtype=float)

    intensity = _as_array(table["hillas_intensity"])[rows].astype(float)
    if scheme == "intensity":
        return intensity

    if scheme == "aspect-weighted-intensity":
        length = _quantity_to_value(table[rows], "hillas_length", u.deg)
        width = _quantity_to_value(table[rows], "hillas_width", u.deg)
        with np.errstate(divide="ignore", invalid="ignore"):
            return intensity * length / width

    raise ValueError(f"Unknown weighting scheme: {scheme}")


def true_direction_in_telescope_frame(
    true_alt_deg: np.ndarray,
    true_az_deg: np.ndarray,
    pointing_alt_deg: np.ndarray,
    pointing_az_deg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized AltAz -> TelescopeFrame transformation."""
    altaz = AltAz()
    pointing = SkyCoord(
        alt=pointing_alt_deg * u.deg,
        az=pointing_az_deg * u.deg,
        frame=altaz,
    )
    frame = TelescopeFrame(telescope_pointing=pointing)
    truth = SkyCoord(
        alt=true_alt_deg * u.deg,
        az=true_az_deg * u.deg,
        frame=altaz,
    ).transform_to(frame)
    return truth.fov_lon.to_value(u.deg), truth.fov_lat.to_value(u.deg)


def evaluate_sign_combinations(
    *,
    hillas_lon_deg: np.ndarray,
    hillas_lat_deg: np.ndarray,
    psi_deg: np.ndarray,
    disp_deg: np.ndarray,
    weights: np.ndarray,
    true_fov_lon_deg: np.ndarray,
    true_fov_lat_deg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluate all four DISP sign combinations for m=2 events.

    Shapes of telescope-wise inputs are (n_events, 2). Sign candidate index 0
    corresponds to DISP sign -1, index 1 to +1, matching calc_fov_lon_lat.
    """
    psi_rad = np.deg2rad(psi_deg)
    abs_disp = np.abs(disp_deg)

    candidate_lon = np.stack(
        [
            hillas_lon_deg - abs_disp * np.cos(psi_rad),
            hillas_lon_deg + abs_disp * np.cos(psi_rad),
        ],
        axis=-1,
    )
    candidate_lat = np.stack(
        [
            hillas_lat_deg - abs_disp * np.sin(psi_rad),
            hillas_lat_deg + abs_disp * np.sin(psi_rad),
        ],
        axis=-1,
    )

    # (events, telescopes, sign-combinations)
    choose = SIGN_COMBINATIONS.T[None, :, :]
    lon0 = candidate_lon[..., 0, None]
    lon1 = candidate_lon[..., 1, None]
    lat0 = candidate_lat[..., 0, None]
    lat1 = candidate_lat[..., 1, None]
    lon_values = lon0 * (1 - choose) + lon1 * choose
    lat_values = lat0 * (1 - choose) + lat1 * choose

    w = weights[:, :, None]
    wsum = np.sum(w, axis=1)
    mean_lon = np.sum(lon_values * w, axis=1) / wsum
    mean_lat = np.sum(lat_values * w, axis=1) / wsum

    dlon = lon_values - mean_lon[:, None, :]
    dlat = lat_values - mean_lat[:, None, :]
    sse = np.sum(w * (dlon * dlon + dlat * dlat), axis=1)
    selected_index = np.argmin(sse, axis=1)

    # Spherical error of each weighted mean to MC truth. A TelescopeFrame is a
    # rotation of AltAz, so angular separations are preserved in this frame.
    oracle_errors = np.rad2deg(
        angular_separation(
            np.deg2rad(mean_lon),
            np.deg2rad(mean_lat),
            np.deg2rad(true_fov_lon_deg[:, None]),
            np.deg2rad(true_fov_lat_deg[:, None]),
        )
    )
    oracle_index = np.argmin(oracle_errors, axis=1)

    rows = np.arange(len(selected_index))
    selected_error = oracle_errors[rows, selected_index]
    oracle_error = oracle_errors[rows, oracle_index]
    return selected_index, oracle_index, selected_error, oracle_error, sse


def process_chunk(
    table, prefix: str, weights_scheme: str
) -> tuple[EventData, Multi2Data]:
    required = [
        "obs_id",
        "event_id",
        "hillas_psi",
        f"{prefix}_tel_is_valid",
        f"{prefix}_tel_parameter",
        f"{prefix}_alt",
        f"{prefix}_az",
        f"{prefix}_is_valid",
        "true_alt",
        "true_az",
        "true_energy",
    ]
    missing = [name for name in required if name not in table.colnames]
    if missing:
        raise KeyError(
            "Required columns missing from TableLoader output: " + ", ".join(missing)
        )

    starts, counts, row_to_event = event_boundaries(table)
    n_events = len(starts)
    if n_events == 0:
        empty = np.array([], dtype=float)
        return (
            EventData(
                empty,
                empty,
                np.array([], bool),
                np.array([], int),
                empty,
                np.array([], int),
            ),
            Multi2Data(
                empty,
                empty,
                empty,
                np.array([], int),
                np.array([], int),
                np.array([], int),
                np.array([], bool),
                empty,
                empty,
            ),
        )

    tel_valid = _as_array(table[f"{prefix}_tel_is_valid"]).astype(bool)
    multiplicity = np.bincount(
        row_to_event,
        weights=tel_valid.astype(np.int16),
        minlength=n_events,
    ).astype(int)

    first = starts
    stereo_valid = _as_array(table[f"{prefix}_is_valid"])[first].astype(bool)
    true_energy = _quantity_to_value(table[first], "true_energy", u.TeV)
    true_alt = _quantity_to_value(table[first], "true_alt", u.deg)
    true_az = _quantity_to_value(table[first], "true_az", u.deg)
    reco_alt = _quantity_to_value(table[first], f"{prefix}_alt", u.deg)
    reco_az = _quantity_to_value(table[first], f"{prefix}_az", u.deg)

    angular_error = spherical_separation_deg(reco_az, reco_alt, true_az, true_alt)
    angular_error[~stereo_valid] = np.nan

    if "true_shower_primary_id" in table.colnames:
        primary_id = _as_array(table["true_shower_primary_id"])[first].astype(int)
    else:
        primary_id = np.zeros(n_events, dtype=int)

    axis_angle = np.full(n_events, np.nan, dtype=float)
    multi2_event_mask = multiplicity == 2

    # Select exactly the two valid telescope rows for every multiplicity-2 event.
    m2_valid_rows = np.flatnonzero(tel_valid & multi2_event_mask[row_to_event])
    if len(m2_valid_rows) != 2 * np.count_nonzero(multi2_event_mask):
        raise RuntimeError(
            "Internal multiplicity inconsistency: expected exactly two valid telescope "
            "rows for every multiplicity-2 event."
        )

    pair_rows = m2_valid_rows.reshape(-1, 2)
    m2_event_indices = np.flatnonzero(multi2_event_mask)

    psi_all = _quantity_to_value(table, "hillas_psi", u.deg)
    psi_pair = psi_all[pair_rows]
    axis_angle[m2_event_indices] = folded_axis_difference_deg(
        psi_pair[:, 0], psi_pair[:, 1]
    )

    events = EventData(
        true_energy_tev=true_energy,
        angular_error_deg=angular_error,
        stereo_valid=stereo_valid,
        multiplicity=multiplicity,
        axis_angle_deg=axis_angle,
        primary_id=primary_id,
    )

    # Oracle study only needs baseline-valid m=2 events with finite truth/reco.
    m2_good = (
        multi2_event_mask
        & stereo_valid
        & np.isfinite(axis_angle)
        & np.isfinite(angular_error)
        & np.isfinite(true_alt)
        & np.isfinite(true_az)
    )
    good_event_indices = np.flatnonzero(m2_good)
    if len(good_event_indices) == 0:
        empty = np.array([], dtype=float)
        multi2 = Multi2Data(
            empty,
            empty,
            empty,
            np.array([], int),
            np.array([], int),
            np.array([], int),
            np.array([], bool),
            empty,
            empty,
        )
        return events, multi2

    # pair_rows is aligned with m2_event_indices. Select the subset of pairs whose
    # parent event is baseline-valid.
    pair_keep = m2_good[m2_event_indices]
    good_pairs = pair_rows[pair_keep]

    hillas_lon = _quantity_to_value(table, "hillas_fov_lon", u.deg)[good_pairs]
    hillas_lat = _quantity_to_value(table, "hillas_fov_lat", u.deg)[good_pairs]
    psi = psi_all[good_pairs]
    disp = _quantity_to_value(table, f"{prefix}_tel_parameter", u.deg)[good_pairs]

    flat_pair_rows = good_pairs.ravel()
    flat_weights = calculate_weights(table, flat_pair_rows, weights_scheme)
    weights = flat_weights.reshape(-1, 2)

    pointing_lat_col = _find_column(
        table.colnames,
        ["subarray_pointing_lat", "array_pointing_altitude"],
        "subarray pointing altitude/latitude",
    )
    pointing_lon_col = _find_column(
        table.colnames,
        ["subarray_pointing_lon", "array_pointing_azimuth"],
        "subarray pointing azimuth/longitude",
    )
    pointing_alt = _quantity_to_value(table[first], pointing_lat_col, u.deg)[
        good_event_indices
    ]
    pointing_az = _quantity_to_value(table[first], pointing_lon_col, u.deg)[
        good_event_indices
    ]

    true_fov_lon, true_fov_lat = true_direction_in_telescope_frame(
        true_alt[good_event_indices],
        true_az[good_event_indices],
        pointing_alt,
        pointing_az,
    )

    selected_idx, oracle_idx, selected_error, oracle_error, _ = (
        evaluate_sign_combinations(
            hillas_lon_deg=hillas_lon,
            hillas_lat_deg=hillas_lat,
            psi_deg=psi,
            disp_deg=disp,
            weights=weights,
            true_fov_lon_deg=true_fov_lon,
            true_fov_lat_deg=true_fov_lat,
        )
    )

    multi2 = Multi2Data(
        true_energy_tev=true_energy[good_event_indices],
        axis_angle_deg=axis_angle[good_event_indices],
        angular_error_deg=angular_error[good_event_indices],
        primary_id=primary_id[good_event_indices],
        selected_sign_index=selected_idx,
        oracle_sign_index=oracle_idx,
        selected_sign_correct=selected_idx == oracle_idx,
        oracle_error_deg=oracle_error,
        recomputed_selected_error_deg=selected_error,
    )
    return events, multi2


def concatenate_dataclass(items, cls):
    if not items:
        raise RuntimeError("No data were loaded")
    kwargs = {}
    for field in cls.__dataclass_fields__:
        kwargs[field] = np.concatenate([getattr(item, field) for item in items])
    return cls(**kwargs)


def load_inputs(args) -> tuple[EventData, Multi2Data, str]:
    event_chunks: list[EventData] = []
    multi2_chunks: list[Multi2Data] = []
    prefix = args.prefix

    for path in args.inputs:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(path)

        print(f"Reading {path}", file=sys.stderr)
        with TableLoader(input_url=path) as loader:
            iterator = loader.read_telescope_events_chunked(
                args.chunk_size,
                dl1_images=False,
                dl1_parameters=True,
                dl1_muons=False,
                dl2=True,
                simulated=True,
                true_images=False,
                true_parameters=False,
                instrument=False,
                observation_info=True,
                pointing=True,
            )

            for ichunk, chunk in enumerate(iterator):
                table = chunk.data
                if len(table) == 0:
                    continue

                if prefix is None:
                    prefix = detect_prefix(table.colnames)
                    print(f"Auto-detected prefix: {prefix}", file=sys.stderr)

                events, multi2 = process_chunk(table, prefix, args.weights)
                event_chunks.append(events)
                multi2_chunks.append(multi2)

                if (ichunk + 1) % 10 == 0:
                    print(
                        f"  processed {ichunk + 1} chunks from {path.name}",
                        file=sys.stderr,
                    )

    if prefix is None:
        raise RuntimeError("Could not determine a reconstruction prefix")

    return (
        concatenate_dataclass(event_chunks, EventData),
        concatenate_dataclass(multi2_chunks, Multi2Data),
        prefix,
    )


def quantiles(values: np.ndarray, qs=(0.5, 0.68, 0.9, 0.95)) -> list[float]:
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return [np.nan] * len(qs)
    return [float(np.quantile(values, q)) for q in qs]


def binned_quantiles(
    x: np.ndarray,
    y: np.ndarray,
    edges: np.ndarray,
    min_events: int,
) -> dict[str, np.ndarray]:
    centers = 0.5 * (edges[:-1] + edges[1:])
    med = np.full(len(centers), np.nan)
    q68 = np.full(len(centers), np.nan)
    q90 = np.full(len(centers), np.nan)
    q95 = np.full(len(centers), np.nan)
    count = np.zeros(len(centers), dtype=int)

    ibin = np.digitize(x, edges) - 1
    for i in range(len(centers)):
        values = y[(ibin == i) & np.isfinite(y)]
        count[i] = len(values)
        if len(values) < min_events:
            continue
        med[i], q68[i], q90[i], q95[i] = quantiles(values)

    return {
        "center": centers,
        "count": count,
        "median": med,
        "q68": q68,
        "q90": q90,
        "q95": q95,
    }


def binned_fraction(
    x: np.ndarray,
    success: np.ndarray,
    edges: np.ndarray,
    min_events: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    centers = 0.5 * (edges[:-1] + edges[1:])
    frac = np.full(len(centers), np.nan)
    count = np.zeros(len(centers), dtype=int)
    ibin = np.digitize(x, edges) - 1
    for i in range(len(centers)):
        values = success[ibin == i]
        count[i] = len(values)
        if len(values) >= min_events:
            frac[i] = np.mean(values)
    return centers, frac, count


def build_cut_scan(
    m2: Multi2Data,
    events: EventData,
    cuts: np.ndarray,
) -> dict[str, np.ndarray]:
    n0 = len(m2.axis_angle_deg)
    if n0 == 0:
        raise RuntimeError("No valid multiplicity-2 events available for the cut scan")

    result = {
        "cut_deg": cuts.astype(float),
        "n_events": np.zeros(len(cuts), dtype=int),
        "efficiency": np.full(len(cuts), np.nan),
        "median_deg": np.full(len(cuts), np.nan),
        "theta68_deg": np.full(len(cuts), np.nan),
        "theta90_deg": np.full(len(cuts), np.nan),
        "theta95_deg": np.full(len(cuts), np.nan),
        "headtail_success": np.full(len(cuts), np.nan),
        "tail_gt_0p5_deg": np.full(len(cuts), np.nan),
        "tail_gt_1_deg": np.full(len(cuts), np.nan),
        "total_gamma_retention": np.full(len(cuts), np.nan),
    }

    baseline_all = events.stereo_valid.copy()
    n_baseline_all = np.count_nonzero(baseline_all)

    for i, cut in enumerate(cuts):
        keep = np.ones(n0, dtype=bool) if cut <= 0 else m2.axis_angle_deg >= cut
        values = m2.angular_error_deg[keep]
        result["n_events"][i] = np.count_nonzero(keep)
        result["efficiency"][i] = np.mean(keep)
        (
            result["median_deg"][i],
            result["theta68_deg"][i],
            result["theta90_deg"][i],
            result["theta95_deg"][i],
        ) = quantiles(values)
        result["headtail_success"][i] = np.mean(m2.selected_sign_correct[keep])
        result["tail_gt_0p5_deg"][i] = np.mean(values > 0.5)
        result["tail_gt_1_deg"][i] = np.mean(values > 1.0)

        virtual_keep_all = np.ones(len(events.true_energy_tev), dtype=bool)
        if cut > 0:
            affected = events.multiplicity == 2
            virtual_keep_all[affected] = np.isfinite(
                events.axis_angle_deg[affected]
            ) & (events.axis_angle_deg[affected] >= cut)
        if n_baseline_all > 0:
            result["total_gamma_retention"][i] = (
                np.count_nonzero(baseline_all & virtual_keep_all) / n_baseline_all
            )

    # Approximate background-limited point-source proxy: angular scale / signal
    # efficiency. Smaller is better. This is not a replacement for a full
    # sensitivity optimization.
    with np.errstate(divide="ignore", invalid="ignore"):
        result["proxy68"] = result["theta68_deg"] / result["efficiency"]
        result["proxy95"] = result["theta95_deg"] / result["efficiency"]

    baseline95 = result["theta95_deg"][0]
    result["event_loss_fraction"] = 1.0 - result["efficiency"]
    if np.isfinite(baseline95) and baseline95 > 0:
        result["theta95_improvement_fraction"] = (
            1.0 - result["theta95_deg"] / baseline95
        )
    else:
        result["theta95_improvement_fraction"] = np.full(len(cuts), np.nan)
    result["tail_balance"] = (
        result["theta95_improvement_fraction"] - result["event_loss_fraction"]
    )
    return result


def choose_candidate_cuts(
    scan: dict[str, np.ndarray], min_efficiency: float
) -> dict[str, float]:
    allowed = scan["efficiency"] >= min_efficiency
    candidates: dict[str, float] = {}

    proxy = np.where(allowed, scan["proxy68"], np.nan)
    if np.any(np.isfinite(proxy)):
        candidates["best_proxy68_deg"] = float(scan["cut_deg"][np.nanargmin(proxy)])

    balance = np.where(allowed, scan["tail_balance"], np.nan)
    if np.any(np.isfinite(balance)):
        candidates["best_tail_balance_deg"] = float(
            scan["cut_deg"][np.nanargmax(balance)]
        )

    return candidates


def write_csv(path: Path, columns: dict[str, np.ndarray]) -> None:
    names = list(columns)
    n = len(columns[names[0]])
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(names)
        for i in range(n):
            writer.writerow([columns[name][i] for name in names])


def save_figure(fig, outdir: Path, basename: str, formats: list[str]) -> None:
    for fmt in formats:
        fig.savefig(outdir / f"{basename}.{fmt}", dpi=180)
    plt.close(fig)


def plot_angular_error_vs_angle(
    m2: Multi2Data,
    angle_stats: dict[str, np.ndarray],
    outdir: Path,
    formats: list[str],
) -> None:
    finite = np.isfinite(m2.axis_angle_deg) & np.isfinite(m2.angular_error_deg)
    x = m2.axis_angle_deg[finite]
    y = m2.angular_error_deg[finite]
    positive_y = y[y > 0]
    ymin = max(1e-4, np.nanpercentile(positive_y, 0.2)) if len(positive_y) else 1e-4
    ymax = max(1.0, np.nanpercentile(y, 99.8))
    yedges = np.geomspace(ymin, ymax, 100)
    xedges = np.linspace(0, 90, 91)

    fig, ax = plt.subplots(figsize=FIGSIZE["default"])
    hist = ax.hist2d(x, y, bins=[xedges, yedges], cmin=1)
    fig.colorbar(hist[3], ax=ax, label="Events")
    ax.set_yscale("log")
    ax.plot(angle_stats["center"], angle_stats["median"], label="median")
    ax.plot(angle_stats["center"], angle_stats["q68"], label="68% quantile")
    ax.plot(angle_stats["center"], angle_stats["q95"], label="95% quantile")
    ax.set_xlabel(r"Folded Hillas-axis angle $\Delta\psi$ [deg]")
    ax.set_ylabel("Angular reconstruction error [deg]")
    ax.set_xlim(0, 90)
    ax.legend()
    ax.grid(alpha=0.25)
    save_figure(fig, outdir, "angular_error_vs_axis_angle", formats)


def plot_headtail(
    m2: Multi2Data,
    angle_edges: np.ndarray,
    min_events: int,
    outdir: Path,
    formats: list[str],
) -> None:
    centers, success, counts = binned_fraction(
        m2.axis_angle_deg,
        m2.selected_sign_correct,
        angle_edges,
        min_events,
    )
    actual = binned_quantiles(
        m2.axis_angle_deg,
        m2.angular_error_deg,
        angle_edges,
        min_events,
    )
    oracle = binned_quantiles(
        m2.axis_angle_deg,
        m2.oracle_error_deg,
        angle_edges,
        min_events,
    )

    fig, ax = plt.subplots(figsize=FIGSIZE["default"])
    ax.plot(centers, success, marker="o")
    ax.set_xlabel(r"Folded Hillas-axis angle $\Delta\psi$ [deg]")
    ax.set_ylabel("Selected SIGN combination = oracle fraction")
    ax.set_ylim(0, 1.03)
    ax.set_xlim(0, 90)
    ax.grid(alpha=0.25)
    save_figure(fig, outdir, "headtail_success_vs_axis_angle", formats)

    fig, ax = plt.subplots(figsize=FIGSIZE["default"])
    ax.plot(actual["center"], actual["q68"], label="actual 68%")
    ax.plot(actual["center"], actual["q95"], label="actual 95%")
    ax.plot(oracle["center"], oracle["q68"], label="oracle 68%")
    ax.plot(oracle["center"], oracle["q95"], label="oracle 95%")
    ax.set_xlabel(r"Folded Hillas-axis angle $\Delta\psi$ [deg]")
    ax.set_ylabel("Angular error [deg]")
    ax.set_yscale("log")
    ax.set_xlim(0, 90)
    ax.grid(alpha=0.25)
    ax.legend()
    save_figure(fig, outdir, "actual_vs_oracle_error_vs_axis_angle", formats)


def plot_cut_scan(
    scan: dict[str, np.ndarray],
    candidates: dict[str, float],
    outdir: Path,
    formats: list[str],
) -> None:
    cuts = scan["cut_deg"]

    fig, ax = plt.subplots(figsize=FIGSIZE["default"])
    ax.plot(cuts, scan["median_deg"], marker="o", label="median")
    ax.plot(cuts, scan["theta68_deg"], marker="o", label="68%")
    ax.plot(cuts, scan["theta90_deg"], marker="o", label="90%")
    ax.plot(cuts, scan["theta95_deg"], marker="o", label="95%")
    for value in candidates.values():
        ax.axvline(value, linestyle="--", alpha=0.5)
    ax.set_xlabel("min_ang_diff [deg]")
    ax.set_ylabel("Angular error quantile [deg]")
    ax.grid(alpha=0.25)
    ax.legend()
    save_figure(fig, outdir, "cut_scan_angular_error", formats)

    fig, ax = plt.subplots(figsize=FIGSIZE["default"])
    ax.plot(cuts, scan["efficiency"], marker="o", label="m=2 gamma retention")
    ax.plot(
        cuts, scan["total_gamma_retention"], marker="o", label="total gamma retention"
    )
    ax.plot(cuts, scan["headtail_success"], marker="o", label="head-tail success")
    ax.plot(
        cuts, scan["tail_gt_0p5_deg"], marker="o", label=r"fraction $\theta>0.5^\circ$"
    )
    ax.plot(cuts, scan["tail_gt_1_deg"], marker="o", label=r"fraction $\theta>1^\circ$")
    for value in candidates.values():
        ax.axvline(value, linestyle="--", alpha=0.5)
    ax.set_xlabel("min_ang_diff [deg]")
    ax.set_ylabel("Fraction")
    ax.set_ylim(0, 1.03)
    ax.grid(alpha=0.25)
    ax.legend()
    save_figure(fig, outdir, "cut_scan_efficiency_and_tail", formats)

    fig, ax = plt.subplots(figsize=FIGSIZE["default"])
    ax.plot(cuts, scan["proxy68"], marker="o", label=r"$\theta_{68}/\epsilon_\gamma$")
    ax.plot(cuts, scan["proxy95"], marker="o", label=r"$\theta_{95}/\epsilon_\gamma$")
    ax.set_xlabel("min_ang_diff [deg]")
    ax.set_ylabel("Heuristic angular-scale / efficiency proxy [deg]")
    ax.grid(alpha=0.25)
    ax.legend()
    save_figure(fig, outdir, "cut_scan_proxy", formats)


def energy_performance(
    events: EventData,
    comparison_cuts: np.ndarray,
    energy_edges: np.ndarray,
    min_events: int,
) -> tuple[dict[float, dict[str, np.ndarray]], np.ndarray]:
    centers = np.sqrt(energy_edges[:-1] * energy_edges[1:])
    baseline = (
        events.stereo_valid
        & np.isfinite(events.true_energy_tev)
        & np.isfinite(events.angular_error_deg)
    )
    ebin = np.digitize(events.true_energy_tev, energy_edges) - 1

    out: dict[float, dict[str, np.ndarray]] = {}
    for cut in comparison_cuts:
        virtual_keep = np.ones(len(events.true_energy_tev), dtype=bool)
        if cut > 0:
            affected = events.multiplicity == 2
            virtual_keep[affected] = np.isfinite(events.axis_angle_deg[affected]) & (
                events.axis_angle_deg[affected] >= cut
            )
        selected = baseline & virtual_keep

        theta68 = np.full(len(centers), np.nan)
        theta95 = np.full(len(centers), np.nan)
        acceptance = np.full(len(centers), np.nan)
        n_before = np.zeros(len(centers), dtype=int)
        n_after = np.zeros(len(centers), dtype=int)

        for i in range(len(centers)):
            before = baseline & (ebin == i)
            after = selected & (ebin == i)
            n_before[i] = np.count_nonzero(before)
            n_after[i] = np.count_nonzero(after)
            if n_before[i] > 0:
                acceptance[i] = n_after[i] / n_before[i]
            if n_after[i] >= min_events:
                _, theta68[i], _, theta95[i] = quantiles(
                    events.angular_error_deg[after]
                )

        out[float(cut)] = {
            "theta68": theta68,
            "theta95": theta95,
            "acceptance": acceptance,
            "n_before": n_before,
            "n_after": n_after,
        }

    return out, centers


def plot_energy_performance(
    perf: dict[float, dict[str, np.ndarray]],
    centers: np.ndarray,
    outdir: Path,
    formats: list[str],
) -> None:
    fig, ax = plt.subplots(figsize=FIGSIZE["default"])
    for cut, data in perf.items():
        ax.plot(centers, data["theta68"], marker="o", label=f"{cut:g} deg")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"True energy $E_\mathrm{true}$ [TeV]")
    ax.set_ylabel(r"Angular resolution $\theta_{68}$ [deg]")
    ax.grid(alpha=0.25, which="both")
    ax.legend(title="min_ang_diff")
    save_figure(fig, outdir, "angular_resolution68_vs_energy", formats)

    fig, ax = plt.subplots(figsize=FIGSIZE["default"])
    for cut, data in perf.items():
        ax.plot(centers, data["theta95"], marker="o", label=f"{cut:g} deg")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"True energy $E_\mathrm{true}$ [TeV]")
    ax.set_ylabel(r"95% angular-error quantile $\theta_{95}$ [deg]")
    ax.grid(alpha=0.25, which="both")
    ax.legend(title="min_ang_diff")
    save_figure(fig, outdir, "angular_error95_vs_energy", formats)

    fig, ax = plt.subplots(figsize=FIGSIZE["default"])
    for cut, data in perf.items():
        ax.plot(centers, data["acceptance"], marker="o", label=f"{cut:g} deg")
    ax.set_xscale("log")
    ax.set_xlabel(r"True energy $E_\mathrm{true}$ [TeV]")
    ax.set_ylabel("Relative reconstructed gamma acceptance")
    ax.set_ylim(0, 1.03)
    ax.grid(alpha=0.25, which="both")
    ax.legend(title="min_ang_diff")
    save_figure(fig, outdir, "relative_acceptance_vs_energy", formats)


def filter_primary(
    events: EventData, m2: Multi2Data, primary_id: int | None
) -> tuple[EventData, Multi2Data]:
    if primary_id is None:
        return events, m2

    mask = events.primary_id == primary_id
    if not np.any(mask):
        unique = np.unique(events.primary_id)
        raise RuntimeError(
            f"No events with true_shower_primary_id={primary_id}. "
            f"Available IDs: {unique.tolist()}"
        )

    filtered_events = EventData(
        **{
            field: getattr(events, field)[mask]
            for field in EventData.__dataclass_fields__
        }
    )

    m2_mask = m2.primary_id == primary_id
    filtered_m2 = Multi2Data(
        **{
            field: getattr(m2, field)[m2_mask]
            for field in Multi2Data.__dataclass_fields__
        }
    )
    return filtered_events, filtered_m2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Optimize/diagnose StereoDispCombiner min_ang_diff using reconstructed MC DL2 files."
    )
    parser.add_argument("inputs", nargs="+", help="Input ctapipe DL2 .h5 files")
    parser.add_argument(
        "--prefix",
        default="disp",
        help="StereoDispCombiner / DispReconstructor prefix. Auto-detected if unique.",
    )
    parser.add_argument(
        "--weights",
        choices=["none", "intensity", "aspect-weighted-intensity"],
        default="aspect-weighted-intensity",
        help="Weighting used by StereoDispCombiner; needed to reproduce its sign choice.",
    )
    parser.add_argument(
        "--cuts",
        nargs="+",
        type=float,
        default=list(np.arange(0.0, 31.0, 1.0)),
        help="Candidate min_ang_diff values in degrees.",
    )
    parser.add_argument(
        "--comparison-cuts",
        nargs="+",
        type=float,
        default=[0.0, 5.0, 10.0, 15.0, 20.0],
        help="Cuts shown in energy-dependent performance plots.",
    )
    parser.add_argument(
        "--angle-bin-width",
        type=float,
        default=2.5,
        help="Axis-angle bin width in degrees.",
    )
    parser.add_argument(
        "--energy-min",
        type=float,
        default=0.01,
        help="Minimum true energy in TeV for energy-dependent plots.",
    )
    parser.add_argument(
        "--energy-max",
        type=float,
        default=300.0,
        help="Maximum true energy in TeV for energy-dependent plots.",
    )
    parser.add_argument(
        "--energy-bins-per-decade",
        type=int,
        default=5,
        help="Number of true-energy bins per decade.",
    )
    parser.add_argument(
        "--min-events-per-bin",
        type=int,
        default=30,
        help="Minimum number of events required to draw a binned quantile/fraction.",
    )
    parser.add_argument(
        "--min-efficiency",
        type=float,
        default=0.80,
        help="Minimum m=2 gamma retention allowed for heuristic cut recommendations.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=100_000,
        help="Number of subarray events read per TableLoader chunk.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("stereo_disp_angle_cut_study"),
        help="Output directory.",
    )
    parser.add_argument(
        "--formats",
        nargs="+",
        choices=["png", "pdf", "svg"],
        default=["png", "pdf"],
        help="Plot output formats.",
    )
    parser.add_argument(
        "--all-primary",
        action="store_true",
        help="Do not filter on true_shower_primary_id=0. Intended mainly for debugging.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    events, m2, prefix = load_inputs(args)
    primary_id = None if args.all_primary else 0
    events, m2 = filter_primary(events, m2, primary_id)

    # Baseline-valid m=2 sample used for cut optimization.
    finite_m2 = (
        np.isfinite(m2.axis_angle_deg)
        & np.isfinite(m2.angular_error_deg)
        & np.isfinite(m2.true_energy_tev)
    )
    m2 = Multi2Data(
        **{
            field: getattr(m2, field)[finite_m2]
            for field in Multi2Data.__dataclass_fields__
        }
    )

    if len(m2.axis_angle_deg) == 0:
        raise RuntimeError(
            "No finite, baseline-valid multiplicity-2 gamma events found"
        )

    angle_edges = np.arange(0.0, 90.0 + args.angle_bin_width, args.angle_bin_width)
    if angle_edges[-1] < 90.0:
        angle_edges = np.append(angle_edges, 90.0)

    angle_stats = binned_quantiles(
        m2.axis_angle_deg,
        m2.angular_error_deg,
        angle_edges,
        args.min_events_per_bin,
    )
    centers, headtail_frac, headtail_count = binned_fraction(
        m2.axis_angle_deg,
        m2.selected_sign_correct,
        angle_edges,
        args.min_events_per_bin,
    )
    oracle_stats = binned_quantiles(
        m2.axis_angle_deg,
        m2.oracle_error_deg,
        angle_edges,
        args.min_events_per_bin,
    )

    angle_csv = {
        "axis_angle_center_deg": angle_stats["center"],
        "n_events": angle_stats["count"],
        "median_error_deg": angle_stats["median"],
        "theta68_deg": angle_stats["q68"],
        "theta90_deg": angle_stats["q90"],
        "theta95_deg": angle_stats["q95"],
        "headtail_success": headtail_frac,
        "oracle_theta68_deg": oracle_stats["q68"],
        "oracle_theta95_deg": oracle_stats["q95"],
    }
    write_csv(args.output_dir / "angle_binned.csv", angle_csv)

    cuts = np.unique(np.sort(np.asarray(args.cuts, dtype=float)))
    if not np.any(np.isclose(cuts, 0.0)):
        cuts = np.insert(cuts, 0, 0.0)
    scan = build_cut_scan(m2, events, cuts)
    candidates = choose_candidate_cuts(scan, args.min_efficiency)
    write_csv(args.output_dir / "cut_scan.csv", scan)

    plot_angular_error_vs_angle(m2, angle_stats, args.output_dir, args.formats)
    plot_headtail(
        m2,
        angle_edges,
        args.min_events_per_bin,
        args.output_dir,
        args.formats,
    )
    plot_cut_scan(scan, candidates, args.output_dir, args.formats)

    n_energy_bins = int(
        np.ceil(
            np.log10(args.energy_max / args.energy_min) * args.energy_bins_per_decade
        )
    )
    energy_edges = np.geomspace(args.energy_min, args.energy_max, n_energy_bins + 1)
    comparison_values = list(args.comparison_cuts) + list(candidates.values())
    comparison_cuts = np.unique(np.sort(np.asarray(comparison_values, dtype=float)))
    perf, energy_centers = energy_performance(
        events,
        comparison_cuts,
        energy_edges,
        args.min_events_per_bin,
    )
    plot_energy_performance(perf, energy_centers, args.output_dir, args.formats)

    # Validate that the local SSE reimplementation reproduces the stored m=2
    # reconstruction error. Small differences can arise from coordinate details,
    # but a large mismatch usually indicates a wrong --weights choice or prefix.
    delta_recomputed = np.abs(m2.recomputed_selected_error_deg - m2.angular_error_deg)
    validation_median = float(np.nanmedian(delta_recomputed))
    validation_p95 = float(np.nanpercentile(delta_recomputed, 95))

    summary_lines = [
        f"prefix: {prefix}",
        f"weights: {args.weights}",
        f"total events after primary filtering: {len(events.true_energy_tev)}",
        f"baseline-valid stereo events: {np.count_nonzero(events.stereo_valid)}",
        f"baseline-valid multiplicity-2 events used in scan: {len(m2.axis_angle_deg)}",
        "",
        "Heuristic candidate cuts (inspect plots before adopting):",
    ]
    if candidates:
        for name, value in candidates.items():
            summary_lines.append(f"  {name}: {value:g} deg")
    else:
        summary_lines.append(
            "  none (no candidate satisfied the efficiency constraint)"
        )

    summary_lines += [
        "",
        "SSE reimplementation validation:",
        f"  median |recomputed selected error - stored error|: {validation_median:.6g} deg",
        f"  95% quantile of mismatch: {validation_p95:.6g} deg",
        "",
        "Interpretation:",
        "- Prefer a cut near the knee where theta95 / catastrophic tails improve strongly",
        "  while m=2 gamma retention and total energy-dependent acceptance remain high.",
        "- best_proxy68_deg minimizes theta68 / m2_efficiency and is only a rough",
        "  background-limited point-source proxy, not a full sensitivity optimization.",
        "- best_tail_balance_deg maximizes fractional theta95 improvement minus fractional",
        "  m=2 event loss, restricted by --min-efficiency.",
        "- Finalize the choice with your normal cut optimization / IRF / sensitivity chain.",
    ]

    summary_path = args.output_dir / "summary.txt"
    summary_path.write_text("\n".join(summary_lines) + "\n")

    print("\n".join(summary_lines))
    print(f"\nWrote results to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
