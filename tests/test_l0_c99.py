"""L0 run for real: enodia-c99 against the reference (design.md §15).

Acceptance: a second implementation of the DAS chain, written from the
contract rather than from the reference's code, agrees with the float32
reference inside the per-stage tolerance at every checkpoint the reference
can supply, from RF and stage by stage; and the gate that accepts it is
shown to refuse the porting errors design.md §5 warns an image cannot show.

The last group pins what the gate does *not* refuse today. Those tests are
the measured limits of a single 1e-2 norm-relative tolerance, written down
so that tightening the gate has to change them on purpose.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from enodia import c99
from enodia.c99 import pilot
from enodia.spec import l0
from enodia.spec.records import RFEventRecord
from enodia.spec.sequence.contribution import identity_map, mla_map, synthetic_uniform_map

MAPS = {
    "identity": identity_map,
    "mla2": lambda config: mla_map(config, mla=2),
    "compound3": lambda config: synthetic_uniform_map(config, cap=3),
}
FLOAT32_CLASS = 1e-6  # a float32 data path against a float32 reference, stage-isolated


@pytest.fixture(scope="module")
def exe(tmp_path_factory):
    return c99.build(tmp_path_factory.mktemp("enodia-c99"))


@pytest.fixture(scope="module")
def noise_frame(cheap_frame):
    """White RF on the cheap frame's headers: the IQ fills the decimated band."""
    profile, events, records, _ = cheap_frame
    rng = np.random.default_rng(14)
    noise = [
        RFEventRecord(
            header=r.header, data=rng.integers(-4000, 4001, r.data.shape).astype(np.int16)
        )
        for r in records
    ]
    return profile, events, noise


def _both(exe, profile, events, records, contribution, decimation, *, from_iq=False, **port):
    taps = tuple(range(contribution.n_lines))[:2]
    ref, iq = l0.reference_checkpoints(
        profile, events, records, contribution, decimation=decimation, tap_lines=taps
    )
    out = c99.run(
        exe, profile, iq if from_iq else records, contribution,
        decimation=decimation, tap_lines=taps, **port,
    )  # fmt: skip
    return {r.checkpoint[0]: r for r in l0.compare(out, ref)}


@pytest.mark.parametrize("decimation", [8, 4])
@pytest.mark.parametrize("map_name", sorted(MAPS))
def test_port_passes_l0_from_rf(exe, cheap_frame, cheap_config, decimation, map_name):
    profile, events, records, _ = cheap_frame
    results = _both(exe, profile, events, records, MAPS[map_name](cheap_config), decimation)
    assert sorted(results) == ["1", "2", "3", "6", "7"]
    assert all(r.passed for r in results.values()), results


@pytest.mark.parametrize("decimation", [8, 4])
def test_each_stage_alone_is_float32_class(exe, cheap_frame, cheap_config, decimation):
    """From the reference's own IQ, the port's stages differ by rounding and nothing else."""
    profile, events, records, _ = cheap_frame
    contribution = synthetic_uniform_map(cheap_config, cap=3)
    results = _both(exe, profile, events, records, contribution, decimation, from_iq=True)
    assert results["1"].relative_error == 0.0
    for key in ("2", "3", "6"):
        assert results[key].relative_error < FLOAT32_CLASS, results[key]


@pytest.mark.parametrize("decimation", [8, 4])
@pytest.mark.parametrize("fault", ["phase_sign", "rf_offset_zero", "fir_uncentered"])
def test_gate_refuses_the_errors_an_image_hides(exe, cheap_frame, cheap_config, decimation, fault):
    profile, events, records, _ = cheap_frame
    results = _both(
        exe, profile, events, records, identity_map(cheap_config), decimation, fault=fault
    )
    first = "1" if fault == "fir_uncentered" else "2"
    assert not results[first].passed, results[first]


def test_uncentered_modulation_fails_checkpoint_1_and_passes_the_image(
    exe, cheap_frame, cheap_config
):
    """design.md §15's reason for comparing intermediates: 22.5° everywhere, no dB anywhere."""
    profile, events, records, _ = cheap_frame
    results = _both(
        exe, profile, events, records, identity_map(cheap_config), 8, fault="fir_uncentered"
    )
    assert results["1"].relative_error > 0.3
    assert results["7"].passed


@pytest.mark.parametrize("decimation", [8, 4])
def test_white_stimulus_exposes_a_wrong_kernel(exe, noise_frame, cheap_config, decimation):
    """ADR-0007: a kernel difference is a contract difference. White RF makes it one."""
    profile, events, noise = noise_frame
    results = _both(
        exe, profile, events, noise, identity_map(cheap_config), decimation, fault="kernel_keys"
    )
    assert results["2"].relative_error > 5 * l0.STAGE_TOLERANCE, results["2"]


def test_bf16_data_path_sits_at_the_floor_the_tolerance_was_derived_from(
    exe, noise_frame, cheap_config
):
    profile, events, noise = noise_frame
    results = _both(
        exe, profile, events, noise, identity_map(cheap_config), 8, from_iq=True, precision="bf16"
    )
    assert 2e-3 < results["2"].relative_error < 6e-3, results["2"]  # design.md §15: 4e-3


def test_limit_point_targets_at_d4_do_not_expose_a_wrong_kernel(exe, cheap_frame, cheap_config):
    """Measured limit: at D=4 a Catmull-Rom port passes checkpoints 1-6 on point targets."""
    profile, events, records, _ = cheap_frame
    results = _both(
        exe, profile, events, records, identity_map(cheap_config), 4, fault="kernel_keys"
    )
    assert all(results[key].passed for key in ("1", "2", "3", "6")), results


def test_limit_float32_geometry_passes_the_gate(exe, cheap_frame, cheap_config):
    """Measured limit: float32 delay geometry is ~1e-4, far above float32 class, under 1e-2."""
    profile, events, records, _ = cheap_frame
    results = _both(
        exe, profile, events, records, identity_map(cheap_config), 8, from_iq=True, fault="geom_f32"
    )
    assert FLOAT32_CLASS * 10 < results["2"].relative_error < l0.STAGE_TOLERANCE, results["2"]


def test_compare_refuses_checkpoints_on_different_grids(exe, cheap_frame, cheap_config):
    profile, events, records, _ = cheap_frame
    contribution = identity_map(cheap_config)
    ref, _ = l0.reference_checkpoints(
        profile, events, records, contribution, decimation=8, tap_lines=(0,)
    )
    other, _ = l0.reference_checkpoints(
        profile, events, records, contribution, decimation=4, tap_lines=(0,)
    )
    with pytest.raises(ValueError, match="shape"):
        l0.compare(other, ref)


def _synthetic_checkpoints() -> l0.Checkpoints:
    return l0.Checkpoints(
        iq=np.ones((1, 1, 1, 2), dtype=np.int16),
        delayed=np.full((1, 1, 1, 1), 1 + 2j, dtype=np.complex64),
        compounded=np.full((1, 1, 1), 1 + 2j, dtype=np.complex64),
        beamformed=np.full((1, 1), 1 + 2j, dtype=np.complex64),
        compressed_db=np.ones((1, 1), dtype=np.float32),
        tap_lines=(0,),
    )


def test_compare_accepts_valid_synthetic_checkpoints():
    checkpoints = _synthetic_checkpoints()
    assert l0.passed(l0.compare(checkpoints, checkpoints))


def test_compare_rejects_a_real_port_for_complex_checkpoint():
    """A real port discards the reference's imaginary component."""
    checkpoints = _synthetic_checkpoints()
    real_port = replace(checkpoints, delayed=checkpoints.delayed.real)
    with pytest.raises(ValueError, match="complex"):
        l0.compare(real_port, checkpoints)


def test_compare_rejects_a_real_reference_for_complex_checkpoint():
    """A complex checkpoint cannot be established from a real reference."""
    checkpoints = _synthetic_checkpoints()
    real_reference = replace(checkpoints, delayed=checkpoints.delayed.real)
    with pytest.raises(ValueError, match="complex"):
        l0.compare(checkpoints, real_reference)


def test_compare_rejects_wrong_checkpoint_1_dtype_kind():
    """Checkpoint 1's contract is int16 complex planes, not float planes."""
    checkpoints = _synthetic_checkpoints()
    float_port = replace(checkpoints, iq=checkpoints.iq.astype(np.float32))
    with pytest.raises(ValueError, match="checkpoint 1.*dtype"):
        l0.compare(float_port, checkpoints)


def test_compare_rejects_wrong_checkpoint_7_dtype_kind():
    """Checkpoint 7 is a real dB quantity, not a complex quantity."""
    checkpoints = _synthetic_checkpoints()
    complex_port = replace(
        checkpoints, compressed_db=checkpoints.compressed_db.astype(np.complex64)
    )
    with pytest.raises(ValueError, match="checkpoint 7.*dtype"):
        l0.compare(complex_port, checkpoints)


def test_compare_rejects_empty_tap_selection():
    """Empty tap comparisons contain no checkpoint 2 or 3 evidence."""
    checkpoints = _synthetic_checkpoints()
    empty_taps = replace(checkpoints, tap_lines=())
    with pytest.raises(ValueError, match="tap lines.*empty"):
        l0.compare(empty_taps, empty_taps)


def test_compare_rejects_zero_element_checkpoint():
    """An empty array can produce a vacuous zero error."""
    checkpoints = _synthetic_checkpoints()
    empty = checkpoints.beamformed[:0]
    empty_checkpoints = replace(checkpoints, beamformed=empty)
    with pytest.raises(ValueError, match="zero elements"):
        l0.compare(empty_checkpoints, empty_checkpoints)


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_compare_rejects_non_finite_checkpoint_value(invalid):
    """NaN and infinities do not define a numerical comparison."""
    checkpoints = _synthetic_checkpoints()
    delayed = checkpoints.delayed.copy()
    delayed[0, 0, 0, 0] = invalid
    invalid_port = replace(checkpoints, delayed=delayed)
    with pytest.raises(ValueError, match="finite"):
        l0.compare(invalid_port, checkpoints)


def test_compare_rejects_matching_non_finite_checkpoint_values():
    """Matching invalid values remain invalid evidence."""
    checkpoints = _synthetic_checkpoints()
    delayed = checkpoints.delayed.copy()
    delayed[0, 0, 0, 0] = np.nan
    invalid = replace(checkpoints, delayed=delayed)
    with pytest.raises(ValueError, match="finite"):
        l0.compare(invalid, invalid)


def test_compare_rejects_a_zero_norm_reference():
    """Relative error has no denominator when the reference norm is zero."""
    checkpoints = _synthetic_checkpoints()
    zero = np.zeros_like(checkpoints.delayed)
    zero_reference = replace(checkpoints, delayed=zero)
    zero_port = replace(checkpoints, delayed=zero)
    with pytest.raises(ValueError, match="zero norm"):
        l0.compare(zero_port, zero_reference)


def test_port_refuses_a_frame_that_leaves_int16(exe, cheap_frame, cheap_config):
    profile, _, records, _ = cheap_frame
    with pytest.raises(c99.PortError, match="int16"):
        c99.run(
            exe, profile, records, identity_map(cheap_config),
            decimation=8, tap_lines=(0,), iq_scale=64.0,
        )  # fmt: skip


def test_relative_error_rejects_a_zero_reference():
    zero = np.zeros(4, dtype=np.complex64)
    with pytest.raises(ValueError, match="zero norm"):
        l0.relative_error(zero, zero)
    with pytest.raises(ValueError, match="zero norm"):
        l0.relative_error(zero + 1e-30, zero)


def test_relative_error_rejects_real_complex_dtype_mismatch():
    real = np.ones(1, dtype=np.float32)
    complex_values = np.ones(1, dtype=np.complex64)
    with pytest.raises(ValueError, match="complex"):
        l0.relative_error(real, complex_values)
    with pytest.raises(ValueError, match="complex"):
        l0.relative_error(complex_values, real)


def test_pilot_record_stays_beneath_the_current_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    inside = pilot._destination(Path("docs/measurements/record.json"))
    assert inside == tmp_path.resolve() / "docs/measurements/record.json"
    for outside in (Path("../record.json"), tmp_path.parent / "record.json"):
        with pytest.raises(SystemExit, match="beneath the current directory"):
            pilot._destination(outside)


def test_the_missing_checkpoints_are_named():
    assert l0.MISSING_CHECKPOINTS == ("4 R", "5 MV weight vector")
