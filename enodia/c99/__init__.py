"""enodia-c99: the host C port L0 is first run against (design.md §15).

`enodia_c99.c` is a second implementation of the DAS chain — front end,
delays, transmit compounding, beamformer, envelope — written from the
contract in design.md §5, §7 and §14 rather than from the reference's code,
and structured the way a kernel would be: direct-form FIR, per-pixel tables
with the rotation folded into the taps, fixed work everywhere. This module
builds it, hands it one frame, and returns its checkpoints in the form
`enodia.spec.l0.compare` takes.

The port derives its own derivatives. It is told the probe profile's
numbers, the line abscissae and the contribution map — what enodia is told
(§19) — and computes filter taps, the depth grid, delays, interpolation
weights, rotations and aperture weights itself. Handing it the reference's
tables would compare the reference with itself.

**Job file** (little-endian): ``HKL0JOB1``; 16 int32 (n_ch, n_rf, n_events,
decimation, n_taps, n_lines, cap, n_tap_lines, input_kind, n_iq_in,
precision, fault, mu_bits, 3 reserved); 16 float64 (fs, f0, c, f_number,
z_min, depth, cutoff_frac, iq_scale, dynamic_range_db, rf_offset for IQ
input, 6 reserved); element_x f64[n_ch]; line_x f64[n_lines]; event_indices
i32[n_lines·cap]; weights f64[n_lines·cap]; tap_lines i32[n_tap_lines];
then the records, int16: RF (n_events, n_ch, n_rf) for input_kind 0, IQ
(n_events, n_ch, n_iq, 2) for input_kind 1. Records are in the order of the
event indices the map uses.

**Output file**: ``HKL0OUT1``; 8 int32 (n_depth, n_iq, n_lines, n_tap_lines,
cap, n_ch, n_events, status); checkpoint 1 int16; checkpoints 2, 3, 6 as
interleaved float32 (re, im); checkpoint 7 float32 dB. Status 1 means the
front end left int16 range, which the reference refuses too.

**Not part of the port:** `precision="bf16"` and `fault=...`. The first
rounds every data-path value to bfloat16, an arithmetic class design.md §14
does not choose for this chain; the second injects one deliberate porting
error. Both exist so the L0 gate itself can be measured — what it lets
through and what it catches — and neither is a configuration to ship.
"""

from __future__ import annotations

import shutil
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict, Unpack

import numpy as np

from enodia.spec.frontend import CUTOFF_FRAC, IQ_SCALE, N_TAPS
from enodia.spec.l0 import Checkpoints
from enodia.spec.probe import ProbeProfile
from enodia.spec.records import IQEventRecord, RFEventRecord
from enodia.spec.sequence.contribution import ContributionMap

SOURCE = Path(__file__).with_name("enodia_c99.c")
PRECISIONS: tuple[str, ...] = ("f32", "bf16")
FAULTS: tuple[str, ...] = (
    "none",
    "kernel_keys",
    "phase_sign",
    "rf_offset_zero",
    "round_trunc",
    "fir_uncentered",
    "geom_f32",
)
CFLAGS: tuple[str, ...] = ("-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off")


class PortError(RuntimeError):
    """The port could not be built, or refused the frame."""


@dataclass(frozen=True)
class _RunOptions:
    precision: str = "f32"
    fault: str = "none"
    mu_bits: int = 0
    dynamic_range_db: float = 50.0
    z_min_m: float = 2e-3
    n_taps: int = N_TAPS
    cutoff_frac: float = CUTOFF_FRAC
    iq_scale: float = IQ_SCALE


class _RunKeywords(TypedDict, total=False):
    precision: str
    fault: str
    mu_bits: int
    dynamic_range_db: float
    z_min_m: float
    n_taps: int
    cutoff_frac: float
    iq_scale: float


def build(out_dir: Path, *, cc: str | None = None) -> Path:
    """Compile the port into ``out_dir`` and return the executable."""
    compiler = cc or shutil.which("cc")
    if compiler is None:
        raise PortError("no C compiler found (cc)")
    exe = Path(out_dir) / "enodia_c99"
    done = subprocess.run(
        [compiler, *CFLAGS, "-o", str(exe), str(SOURCE), "-lm"],
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode != 0:
        raise PortError(f"build failed:\n{done.stderr}")
    return exe


def _validated_record_metadata(
    records: list[RFEventRecord] | list[IQEventRecord], decimation: int
) -> tuple[bool, float]:
    for k, rec in enumerate(records):
        if rec.header.tx_event_index != k:
            raise ValueError(f"record {k} belongs to event {rec.header.tx_event_index}")
    from_iq = isinstance(records[0], IQEventRecord)
    if from_iq and any(rec.decimation != decimation for rec in records):
        raise ValueError("IQ records are not at the requested decimation ratio")
    rf_offset = records[0].rf_offset if from_iq else 0.0
    if from_iq and any(rec.rf_offset != rf_offset for rec in records):
        raise ValueError("IQ records have differing rf_offset values")
    return from_iq, rf_offset


def run(
    exe: Path,
    profile: ProbeProfile,
    records: list[RFEventRecord] | list[IQEventRecord],
    contribution: ContributionMap,
    *,
    decimation: int,
    tap_lines: tuple[int, ...],
    **options: Unpack[_RunKeywords],
) -> Checkpoints:
    """Run one frame through the port; RF records in, or IQ records for a stage-isolated run.

    ``records[k]`` must be event k's record: the map's event indices index
    this list.
    """
    unknown = next((key for key in options if key not in _RunKeywords.__annotations__), None)
    if unknown is not None:
        raise TypeError(f"run() got an unexpected keyword argument {unknown!r}")
    settings = _RunOptions(**options)
    precision = settings.precision
    fault = settings.fault
    mu_bits = settings.mu_bits
    dynamic_range_db = settings.dynamic_range_db
    z_min_m = settings.z_min_m
    n_taps = settings.n_taps
    cutoff_frac = settings.cutoff_frac
    iq_scale = settings.iq_scale
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}, got {precision!r}")
    if fault not in FAULTS:
        raise ValueError(f"fault must be one of {FAULTS}, got {fault!r}")
    from_iq, rf_offset = _validated_record_metadata(records, decimation)
    data = np.ascontiguousarray(np.stack([rec.data for rec in records]), dtype="<i2")
    n_events, n_ch = data.shape[:2]
    n_rf = 0 if from_iq else data.shape[2]
    n_iq_in = data.shape[2] if from_iq else 0
    indices = np.ascontiguousarray(contribution.event_indices, dtype="<i4")
    weights = np.ascontiguousarray(contribution.weights, dtype="<f8")
    header_i = [
        n_ch, n_rf, n_events, decimation, n_taps, contribution.n_lines, contribution.cap,
        len(tap_lines), int(from_iq), n_iq_in, PRECISIONS.index(precision),
        FAULTS.index(fault), mu_bits, 0, 0, 0,
    ]  # fmt: skip
    header_d = [
        profile.fs_hz, profile.f0_hz, profile.c_m_s, profile.f_number, z_min_m,
        profile.depth_m, cutoff_frac, iq_scale, dynamic_range_db, rf_offset, 0, 0, 0, 0, 0, 0,
    ]  # fmt: skip
    with tempfile.TemporaryDirectory(prefix="enodia-c99-") as tmp:
        job, out = Path(tmp) / "job.bin", Path(tmp) / "out.bin"
        with job.open("wb") as f:
            f.write(b"HKL0JOB1")
            f.write(struct.pack("<16i", *header_i))
            f.write(struct.pack("<16d", *header_d))
            f.write(np.ascontiguousarray(profile.element_x(), dtype="<f8").tobytes())
            f.write(np.asarray(contribution.line_x_m, dtype="<f8").tobytes())
            f.write(indices.tobytes())
            f.write(weights.tobytes())
            f.write(np.asarray(tap_lines, dtype="<i4").tobytes())
            f.write(data.tobytes())
        done = subprocess.run(
            [str(exe), str(job), str(out)], capture_output=True, text=True, check=False
        )
        if done.returncode != 0:
            raise PortError(f"port failed: {done.stderr.strip()}")
        raw = out.read_bytes()
    if raw[:8] != b"HKL0OUT1":
        raise PortError("port output has the wrong magic")
    n_depth, n_iq, n_lines, n_tap, cap, n_ch_out, n_ev_out, status = struct.unpack_from(
        "<8i", raw, 8
    )
    if status != 0:
        raise PortError("front-end output left int16 range")
    if (n_lines, n_tap, cap, n_ch_out, n_ev_out) != (
        contribution.n_lines, len(tap_lines), contribution.cap, n_ch, n_events,
    ):  # fmt: skip
        raise PortError("port output header does not match the job")
    offset = 8 + 32

    def take(dtype: str, shape: tuple[int, ...]) -> np.ndarray:
        nonlocal offset
        count = int(np.prod(shape))
        arr = np.frombuffer(raw, dtype=dtype, count=count, offset=offset).reshape(shape)
        offset += arr.nbytes
        return arr

    def as_complex(arr: np.ndarray) -> np.ndarray:
        return arr[..., 0] + 1j * arr[..., 1]

    iq = take("<i2", (n_events, n_ch, n_iq, 2))
    delayed = as_complex(take("<f4", (n_tap, cap, n_ch, n_depth, 2)))
    compounded = as_complex(take("<f4", (n_tap, n_ch, n_depth, 2)))
    beamformed = as_complex(take("<f4", (n_lines, n_depth, 2))).T
    compressed = take("<f4", (n_lines, n_depth)).T
    if offset != len(raw):
        raise PortError("port output has trailing or missing bytes")
    return Checkpoints(
        iq=iq,
        delayed=delayed,
        compounded=compounded,
        beamformed=np.ascontiguousarray(beamformed),
        compressed_db=np.ascontiguousarray(compressed),
        tap_lines=tuple(tap_lines),
    )
