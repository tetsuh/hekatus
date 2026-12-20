"""L0: numerical equivalence of a port with the reference, checkpoint by checkpoint.

design.md §15 defines L0 as a comparison of *intermediate quantities* between
a port and the float32 reference, at seven checkpoints. This module is the
executable form of the five the reference can supply today:

    1  front-end output (int16 complex IQ)        relative error
    2  post-delay channel vectors                 relative error, phase error
    3  channel vectors after transmit compounding relative error, phase error
    6  beamformer output (complex)                relative error, phase error
    7  after envelope and log compression         dB difference

Checkpoints 4 (R) and 5 (MV weight vector) need R formation and an MV
solver in the reference, which do not exist yet; `MISSING_CHECKPOINTS` names
them so a report never reads as though all seven had been compared.

**What a port hands in.** A `Checkpoints` value on the reference's grid.
Checkpoints 2 and 3 are per (line, channel, depth) and a full frame of them
is two orders of magnitude larger than the image, so both sides carry them
for a chosen set of `tap_lines` only; 1, 6 and 7 are whole-frame.

**Checkpoint 3 is defined here**, because `das_iq` never materializes it: it
sums channels inside each slot. The compounded channel vector of line l is

    c_l[i, n] = Σ_s weight[l, s] · x_{l,s}[i, n]

over the map's slots in slot order, x being checkpoint 2 for the slot's
event on the line's abscissa. The aperture weights depend on the line and
not on the slot, so Σ_i w_i·c_l[i] is the pixel `das_iq` forms.

**Tolerance.** `STAGE_TOLERANCE` is design.md §15's "within 1e-2 per stage".
Checkpoint 7 is stated there as a dB difference with no figure;
`DB_TOLERANCE` is the same 1e-2 expressed in dB (20·log10(1.01)) and is this
module's reading, not a design decision. The comparison is *cumulative* when
a port is run from RF and *stage-isolated* when it is handed the reference's
own IQ records; the caller decides which, and `compare` does not know.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from enodia.spec.beamform import depth_grid, log_compress
from enodia.spec.beamform.iq_das import das_iq, delayed_channel_vectors
from enodia.spec.frontend import demodulate_frame
from enodia.spec.probe import ProbeProfile
from enodia.spec.records import IQEventRecord, RFEventRecord
from enodia.spec.sequence import TxEvent
from enodia.spec.sequence.contribution import ContributionMap

STAGE_TOLERANCE: float = 1e-2  # design.md §15: within 1e-2 per stage
DB_TOLERANCE: float = 20.0 * math.log10(1.0 + STAGE_TOLERANCE)
MISSING_CHECKPOINTS: tuple[str, ...] = ("4 R", "5 MV weight vector")


@dataclass(frozen=True)
class Checkpoints:
    """One side of an L0 comparison, on the reference's grid."""

    iq: np.ndarray  # 1: int16 (n_events, n_ch, n_iq, 2)
    delayed: np.ndarray  # 2: complex (n_tap_lines, cap, n_ch, n_depth)
    compounded: np.ndarray  # 3: complex (n_tap_lines, n_ch, n_depth)
    beamformed: np.ndarray  # 6: complex (n_depth, n_lines)
    compressed_db: np.ndarray  # 7: float dB (n_depth, n_lines)
    tap_lines: tuple[int, ...]


@dataclass(frozen=True)
class CheckpointResult:
    checkpoint: str
    relative_error: float | None
    phase_error_deg: float | None
    db_max: float | None
    db_rms: float | None
    tolerance: float
    passed: bool


def _max_component_abs(values: np.ndarray) -> float:
    if np.iscomplexobj(values):
        return max(float(np.max(np.abs(values.real))), float(np.max(np.abs(values.imag))))
    return float(np.max(np.abs(values)))


def relative_error(a: np.ndarray, ref: np.ndarray) -> float:
    """‖a − ref‖ / ‖ref‖ over the whole array, in float64."""
    a = np.asarray(a)
    ref = np.asarray(ref)
    if a.shape != ref.shape:
        raise ValueError(f"relative-error shapes differ: {a.shape} and {ref.shape}")
    if np.iscomplexobj(a) != np.iscomplexobj(ref):
        raise ValueError("relative error requires both arrays to be real or both to be complex")
    if a.size == 0:
        raise ValueError("relative error is undefined for arrays with zero elements")
    if not np.isfinite(a).all() or not np.isfinite(ref).all():
        raise ValueError("relative error requires finite values on both sides")
    a = a.astype(np.complex128 if np.iscomplexobj(a) else np.float64)
    ref = ref.astype(a.dtype)
    ref_scale = _max_component_abs(ref)
    if ref_scale == 0.0:
        raise ValueError("relative error is undefined for a reference with zero norm")
    scale = max(_max_component_abs(a), ref_scale)
    with np.errstate(under="ignore"):
        scaled_a = a / scale
        scaled_ref = ref / scale
        denom = float(np.linalg.norm(scaled_ref))
        if denom == 0.0:
            raise ValueError("relative error produced a non-finite metric")
        numerator = float(np.linalg.norm(scaled_a - scaled_ref))
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        result = float(numerator / denom)
    if not math.isfinite(result):
        raise ValueError("relative error produced a non-finite metric")
    return result


def phase_error_deg(a: np.ndarray, ref: np.ndarray) -> float:
    """Energy-weighted RMS phase of a against ref, the metric of golden_compare."""
    a = np.asarray(a, dtype=np.complex128)
    ref = np.asarray(ref, dtype=np.complex128)
    if ref.size == 0:
        return 0.0
    ref_scale = _max_component_abs(ref)
    if ref_scale == 0.0:
        return 0.0
    with np.errstate(under="ignore"):
        scaled_ref = ref / ref_scale
        energy = np.abs(scaled_ref) ** 2
    total = float(energy.sum())
    port_phase = np.angle(a)
    ref_phase = np.angle(ref)
    ph = np.remainder(port_phase - ref_phase + math.pi, 2.0 * math.pi) - math.pi
    ph = np.where(a == 0.0, 0.0, ph)
    return float(np.degrees(np.sqrt(float((energy * ph**2).sum()) / total)))


def _iq_complex(planes: np.ndarray) -> np.ndarray:
    return planes[..., 0].astype(np.float64) + 1j * planes[..., 1].astype(np.float64)


def reference_checkpoints(
    profile: ProbeProfile,
    events: list[TxEvent],
    rf_records: list[RFEventRecord],
    contribution: ContributionMap,
    *,
    decimation: int,
    tap_lines: tuple[int, ...],
    dtype=np.float32,
    dynamic_range_db: float = 50.0,
    z_min_m: float = 2e-3,
) -> tuple[Checkpoints, list[IQEventRecord]]:
    """The reference's checkpoints for one frame, and its IQ records.

    The IQ records are returned so a port can be run stage-isolated, from
    the reference's own checkpoint 1.
    """
    iq_records = demodulate_frame(rf_records, profile, decimation=decimation)
    by_event = {rec.header.tx_event_index: rec for rec in iq_records}
    z = depth_grid(profile, z_min_m=z_min_m)
    indices = np.asarray(contribution.event_indices)
    weights = np.asarray(contribution.weights)
    cdtype = np.result_type(dtype, np.complex64)
    delayed = np.empty((len(tap_lines), contribution.cap, profile.n_elements, z.size), cdtype)
    compounded = np.zeros((len(tap_lines), profile.n_elements, z.size), cdtype)
    for t, line in enumerate(tap_lines):
        for slot in range(contribution.cap):
            x = delayed_channel_vectors(
                profile,
                float(contribution.line_x_m[line]),
                by_event[int(indices[line, slot])],
                z,
                decimation=decimation,
                dtype=dtype,
            )
            delayed[t, slot] = x
            compounded[t] += float(weights[line, slot]) * x
    image, _, _ = das_iq(
        profile,
        events,
        iq_records,
        decimation=decimation,
        contribution=contribution,
        dtype=dtype,
        z_min_m=z_min_m,
    )
    ordered = [by_event[ev.event_index] for ev in events]
    checkpoints = Checkpoints(
        iq=np.stack([rec.data for rec in ordered]),
        delayed=delayed,
        compounded=compounded,
        beamformed=image,
        compressed_db=log_compress(np.abs(image), dynamic_range_db=dynamic_range_db),
        tap_lines=tuple(tap_lines),
    )
    return checkpoints, ordered


def _checkpoint_pairs(
    port: Checkpoints, ref: Checkpoints
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    if not port.tap_lines or not ref.tap_lines:
        raise ValueError("tap lines must not be empty")
    if port.tap_lines != ref.tap_lines:
        raise ValueError(f"tap lines differ: port {port.tap_lines}, reference {ref.tap_lines}")
    pairs = {
        "1 front-end output": (port.iq, ref.iq),
        "2 post-delay channel vectors": (port.delayed, ref.delayed),
        "3 after transmit compounding": (port.compounded, ref.compounded),
        "6 beamformer output": (port.beamformed, ref.beamformed),
        "7 envelope and log compression": (port.compressed_db, ref.compressed_db),
    }
    for name, (a, b) in pairs.items():
        _validate_checkpoint_pair(name, a, b)
    _validate_same_side_checkpoint_axes("port", port)
    _validate_same_side_checkpoint_axes("reference", ref)
    _validate_tap_lines(port)
    _validate_tap_lines(ref)
    return pairs


def _validate_same_side_checkpoint_axes(side: str, checkpoints: Checkpoints) -> None:
    delayed_channels, delayed_depth = checkpoints.delayed.shape[2:4]
    compounded_channels, compounded_depth = checkpoints.compounded.shape[1:3]
    if delayed_channels != compounded_channels:
        raise ValueError(
            f"{side} same-side checkpoint 2 and 3 channel axes differ: "
            f"{delayed_channels} and {compounded_channels}"
        )
    if delayed_depth != compounded_depth:
        raise ValueError(
            f"{side} same-side checkpoint 2 and 3 depth axes differ: "
            f"{delayed_depth} and {compounded_depth}"
        )
    if checkpoints.beamformed.shape != checkpoints.compressed_db.shape:
        raise ValueError(
            f"{side} same-side checkpoint 6 and 7 whole-frame grids differ: "
            f"{checkpoints.beamformed.shape} and {checkpoints.compressed_db.shape}"
        )
    if delayed_depth != checkpoints.beamformed.shape[0]:
        raise ValueError(
            f"{side} same-side checkpoint 2 and 3 depth axes must match "
            f"checkpoint 6 depth: {delayed_depth} and {checkpoints.beamformed.shape[0]}"
        )


def _validate_checkpoint_pair(name: str, a: np.ndarray, b: np.ndarray) -> None:
    expected_rank = {"1": 4, "2": 4, "3": 3, "6": 2, "7": 2}[name[0]]
    if a.ndim != expected_rank or b.ndim != expected_rank:
        raise ValueError(
            f"checkpoint {name} rank must be {expected_rank}, got {a.ndim} and {b.ndim}"
        )
    if name.startswith("1") and (a.shape[-1] != 2 or b.shape[-1] != 2):
        raise ValueError(f"checkpoint {name} final axis must contain exactly two I/Q planes")
    if a.shape != b.shape:
        raise ValueError(f"checkpoint {name}: port shape {a.shape}, reference shape {b.shape}")
    if a.size == 0:
        raise ValueError(f"checkpoint {name}: arrays must not have zero elements")
    _validate_checkpoint_dtype(name, a, b)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError(f"checkpoint {name} values must be finite on both sides")


def _validate_tap_lines(checkpoints: Checkpoints) -> None:
    taps = checkpoints.tap_lines
    if any(
        isinstance(line, (bool, np.bool_)) or not isinstance(line, (int, np.integer))
        for line in taps
    ):
        raise ValueError("tap lines must contain only integers")
    if len(set(taps)) != len(taps):
        raise ValueError("tap lines must be unique")
    n_lines = checkpoints.beamformed.shape[1]
    if any(line < 0 or line >= n_lines for line in taps):
        raise ValueError(f"tap lines must be in range [0, {n_lines})")
    for name, values in (
        ("checkpoint 2", checkpoints.delayed),
        ("checkpoint 3", checkpoints.compounded),
    ):
        if len(taps) != values.shape[0]:
            raise ValueError(
                f"tap line count {len(taps)} does not match {name} leading axis {values.shape[0]}"
            )


def _validate_checkpoint_dtype(name: str, a: np.ndarray, b: np.ndarray) -> None:
    if name.startswith("1") and (
        a.dtype.kind != "i" or a.dtype.itemsize != 2 or b.dtype.kind != "i" or b.dtype.itemsize != 2
    ):
        raise ValueError(
            f"checkpoint 1 front-end output dtype must be int16, got {a.dtype} and {b.dtype}"
        )
    if name.startswith(("2", "3", "6")) and (a.dtype.kind != "c" or b.dtype.kind != "c"):
        raise ValueError(f"checkpoint {name} arrays must have complex dtype")
    if name.startswith("7") and (a.dtype.kind not in "iuf" or b.dtype.kind not in "iuf"):
        raise ValueError("checkpoint 7 envelope and log compression dtype must be real")


def _compare_checkpoint_pair(
    name: str,
    a: np.ndarray,
    b: np.ndarray,
    *,
    tolerance: float,
    db_tolerance: float,
) -> CheckpointResult:
    if name.startswith("7"):
        with np.errstate(over="ignore", invalid="ignore"):
            diff = a.astype(np.float64) - b.astype(np.float64)
            db_max = float(np.abs(diff).max())
            db_rms = float(np.sqrt(np.mean(diff**2)))
        if not math.isfinite(db_max) or not math.isfinite(db_rms):
            raise ValueError(f"checkpoint {name} produced a non-finite metric")
        return CheckpointResult(
            name, None, None, db_max, db_rms, db_tolerance, db_max <= db_tolerance
        )
    if name.startswith("1"):
        a, b = _iq_complex(a), _iq_complex(b)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        rel = relative_error(a, b)
        phase = phase_error_deg(a, b)
    if not math.isfinite(rel) or not math.isfinite(phase):
        raise ValueError(f"checkpoint {name} produced a non-finite metric")
    return CheckpointResult(name, rel, phase, None, None, tolerance, rel <= tolerance)


def compare(
    port: Checkpoints,
    ref: Checkpoints,
    *,
    tolerance: float = STAGE_TOLERANCE,
    db_tolerance: float = DB_TOLERANCE,
) -> list[CheckpointResult]:
    """Compare a port with the reference at every checkpoint both carry.

    A shape disagreement is an error, not a failed comparison: the two sides
    are not on the same grid and no figure computed from them means anything.
    """
    pairs = _checkpoint_pairs(port, ref)
    return [
        _compare_checkpoint_pair(name, a, b, tolerance=tolerance, db_tolerance=db_tolerance)
        for name, (a, b) in pairs.items()
    ]


def passed(results: list[CheckpointResult]) -> bool:
    return all(r.passed for r in results)


def as_records(results: list[CheckpointResult]) -> list[dict]:
    return [asdict(r) for r in results]


__all__ = [
    "DB_TOLERANCE",
    "MISSING_CHECKPOINTS",
    "STAGE_TOLERANCE",
    "CheckpointResult",
    "Checkpoints",
    "as_records",
    "compare",
    "passed",
    "phase_error_deg",
    "reference_checkpoints",
    "relative_error",
]
