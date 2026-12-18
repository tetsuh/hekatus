"""The first L0 run: enodia-c99 against the reference, and the gate against itself.

    python -m enodia.c99.pilot --out docs/measurements/<date>-l0-c99-pilot.json

Five questions, one section of the record each:

- ``baseline``  does the port pass L0, from RF, on every stimulus, ratio and map?
- ``isolated``  the same from the reference's own IQ: each stage alone
- ``faults``    which deliberate porting errors does the 1e-2 gate catch?
- ``bf16``      where does a bfloat16 data path sit, and does it hide a wrong kernel?
- ``mu_bits``   how coarse may the fractional-delay table be?
- ``level``     how does checkpoint 1 move with signal level (int16 rounding flips)?

The speckle frame costs minutes to simulate; ``--cache-dir`` keeps it.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from enodia import c99
from enodia.demo import DEFAULT_SCATTERERS
from enodia.spec import l0
from enodia.spec.phantom import anechoic_cysts
from enodia.spec.probe import ProbeProfile, linear_5mhz
from enodia.spec.records import RFEventRecord
from enodia.spec.sequence import TransmitConfig, make_bmode_config
from enodia.spec.sequence.contribution import (
    ContributionMap,
    identity_map,
    mla_map,
    synthetic_uniform_map,
)
from enodia.spec.sim import simulate_frame

DECIMATIONS = (8, 4)
TAP_X_M = {
    "points": (-5e-3, 0.0, 7e-3),
    "speckle": (-4e-3, 0.0, 4e-3),
    "noise": (-5e-3, 0.0, 7e-3),
}
NOISE_SEED = 14
NOISE_AMPLITUDE = 4000  # uniform int16 RF in [-A, A]: fills the decimated band
SPECKLE = {
    "density_per_cell": 10.0,
    "cyst_diameters_m": (3e-3,),
    "cyst_centers_x_m": (0.0,),
    "cyst_centers_z_m": (20e-3,),
    "background_x_bounds_m": (-6e-3, 6e-3),
    "background_z_bounds_m": (14e-3, 26e-3),
}


def _maps(config: TransmitConfig) -> dict[str, ContributionMap]:
    return {
        "identity": identity_map(config),
        "mla2": mla_map(config, mla=2),
        "mla4": mla_map(config, mla=4),
        "compound3": synthetic_uniform_map(config, cap=3),
    }


def _tap_lines(contribution: ContributionMap, xs: tuple[float, ...]) -> tuple[int, ...]:
    line_x = np.asarray(contribution.line_x_m)
    return tuple(sorted({int(np.argmin(np.abs(line_x - x))) for x in xs}))


def _frames(
    profile: ProbeProfile, config: TransmitConfig, cache_dir: Path | None
) -> dict[str, list[RFEventRecord]]:
    points = simulate_frame(profile, config, DEFAULT_SCATTERERS)
    cache = cache_dir / "l0-pilot-speckle-rf.npy" if cache_dir else None
    if cache is not None and cache.exists():
        data = np.load(cache)
        speckle = [RFEventRecord(header=r.header, data=data[k]) for k, r in enumerate(points)]
    else:
        speckle = simulate_frame(profile, config, anechoic_cysts(profile, **SPECKLE))
        if cache is not None:
            np.save(cache, np.stack([r.data for r in speckle]))
    # Not an echo of anything: white RF, so the IQ record is white across the
    # decimated band and the interpolation kernel is exercised to the band edge.
    rng = np.random.default_rng(NOISE_SEED)
    noise = [
        RFEventRecord(
            header=r.header,
            data=rng.integers(-NOISE_AMPLITUDE, NOISE_AMPLITUDE + 1, r.data.shape).astype(np.int16),
        )
        for r in points
    ]
    return {"points": points, "speckle": speckle, "noise": noise}


def _scaled(records: list[RFEventRecord], shift: int) -> list[RFEventRecord]:
    """The frame at 2^-shift of its level, rounded back to int16."""
    return [
        RFEventRecord(header=r.header, data=np.round(r.data / (1 << shift)).astype(np.int16))
        for r in records
    ]


def _destination(out: Path) -> Path:
    """Where the record lands: beneath the current directory, whatever the argument says.

    docs/measurements/ when run from the repository root, as the other
    sweeps do it.
    """
    root = Path.cwd().resolve()
    destination = out.resolve()
    if not destination.is_relative_to(root):
        raise SystemExit(
            f"--out must point beneath the current directory {root}, got {destination}"
        )
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=None)
    args = parser.parse_args()
    destination = _destination(args.out)  # refuse a bad path before the long run, not after

    profile = linear_5mhz()
    config = make_bmode_config(profile)
    events = list(config.events)
    maps = _maps(config)
    frames = _frames(profile, config, args.cache_dir)
    rows: list[dict] = []
    started = time.time()

    with tempfile.TemporaryDirectory(prefix="enodia-c99-build-") as tmp:
        exe = c99.build(Path(tmp))

        def reference(rf, map_name, decimation, tap_x):
            contribution = maps[map_name]
            taps = _tap_lines(contribution, tap_x)
            ref, iq = l0.reference_checkpoints(
                profile, events, rf, contribution, decimation=decimation, tap_lines=taps
            )
            return contribution, taps, ref, iq

        def record(section, ref, port, **tags):
            results = l0.compare(port, ref)
            rows.append({"section": section, **tags, "passed": l0.passed(results),
                         "checkpoints": l0.as_records(results)})  # fmt: skip
            worst = max((r.relative_error or 0.0) for r in results)
            print(
                f"{section:9s} {tags} pass={l0.passed(results)} worst_rel={worst:.3g}", flush=True
            )

        for stimulus, rf in frames.items():
            tap_x = TAP_X_M[stimulus]
            for decimation in DECIMATIONS:
                for map_name in maps:
                    contribution, taps, ref, iq = reference(rf, map_name, decimation, tap_x)
                    tags = {"stimulus": stimulus, "decimation": decimation, "map": map_name}

                    def port(records=rf, contribution=contribution, taps=taps, d=decimation, **kw):
                        return c99.run(
                            exe, profile, records, contribution, decimation=d, tap_lines=taps, **kw
                        )

                    record("baseline", ref, port(), **tags)
                    record("isolated", ref, port(records=iq), **tags)
                    if map_name != "identity":
                        continue
                    for fault in c99.FAULTS[1:]:
                        record("faults", ref, port(fault=fault), fault=fault, **tags)
                    for fault in ("none", "kernel_keys"):
                        for mode, records in (("from_rf", rf), ("from_iq", iq)):
                            record("bf16", ref, port(records=records, precision="bf16", fault=fault),
                                   fault=fault, mode=mode, **tags)  # fmt: skip
                    for bits in (4, 6, 8, 10, 12):
                        record("mu_bits", ref, port(records=iq, mu_bits=bits), mu_bits=bits, **tags)
            for shift in (4, 8):
                weak = _scaled(rf, shift)
                contribution, taps, ref, _ = reference(weak, "identity", 8, tap_x)
                weak_port = c99.run(exe, profile, weak, contribution, decimation=8, tap_lines=taps)
                record("level", ref, weak_port, stimulus=stimulus, decimation=8, map="identity",
                       level_shift_bits=shift)  # fmt: skip

    compiler = subprocess.run(["cc", "--version"], capture_output=True, text=True, check=False)
    out = {
        "what": "L0 pilot: enodia-c99 against the float32 reference (design.md section 15)",
        "profile": profile.name,
        "bandwidth_status": profile.bandwidth_status,
        "stage_tolerance": l0.STAGE_TOLERANCE,
        "db_tolerance": l0.DB_TOLERANCE,
        "missing_checkpoints": list(l0.MISSING_CHECKPOINTS),
        "speckle_phantom": {k: list(v) if isinstance(v, tuple) else v for k, v in SPECKLE.items()},
        "tap_x_m": {k: list(v) for k, v in TAP_X_M.items()},
        "noise": {"seed": NOISE_SEED, "amplitude": NOISE_AMPLITUDE},
        "compiler": compiler.stdout.splitlines()[0] if compiler.stdout else "unknown",
        "cflags": list(c99.CFLAGS),
        "seconds": round(time.time() - started, 1),
        "rows": rows,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {destination}: {len(rows)} rows, {sum(not r['passed'] for r in rows)} not passed")


if __name__ == "__main__":
    main()
