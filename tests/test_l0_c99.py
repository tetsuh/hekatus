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
from enodia.spec.beamform.iq_das import das_iq
from enodia.spec.records import RFEventRecord
from enodia.spec.sequence.contribution import identity_map, mla_map, synthetic_uniform_map

MAPS = {
    "identity": identity_map,
    "mla2": lambda config: mla_map(config, mla=2),
    "mla4": lambda config: mla_map(config, mla=4),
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


def test_catmull_rom_at_d4_is_nonzero_but_inside_tolerance_on_point_targets(
    exe, cheap_frame, cheap_config
):
    """The wrong Catmull-Rom kernel differs but remains inside L0 on echo-like points."""
    profile, events, records, _ = cheap_frame
    contribution = identity_map(cheap_config)
    lagrange = _both(exe, profile, events, records, contribution, 4, fault="none")
    catmull_rom = _both(exe, profile, events, records, contribution, 4, fault="kernel_keys")
    assert all(lagrange[key].passed for key in ("1", "2", "3", "6")), lagrange
    assert 0.0 < catmull_rom["2"].relative_error < l0.STAGE_TOLERANCE, catmull_rom["2"]
    assert all(catmull_rom[key].passed for key in ("1", "2", "3", "6")), catmull_rom


@pytest.mark.parametrize("decimation", [8, 4])
def test_limit_float32_geometry_passes_checkpoints_1_to_6_for_mla4(
    exe, cheap_frame, cheap_config, decimation
):
    """Recorded float32 geometry miss stays inside the measured checkpoint-2 interval."""
    profile, events, records, _ = cheap_frame
    results = _both(
        exe,
        profile,
        events,
        records,
        mla_map(cheap_config, mla=4),
        decimation,
        from_iq=True,
        fault="geom_f32",
    )
    assert results["1"].relative_error == 0.0
    assert results["1"].passed
    assert 4.6e-5 <= results["2"].relative_error <= (5.8e-5 if decimation == 8 else 5.9e-5)
    assert all(results[key].passed for key in ("1", "2", "3", "6")), results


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


@pytest.mark.parametrize(
    ("delayed_shape", "compounded_shape", "beamformed_shape", "compressed_shape", "axis"),
    [
        ((1, 1, 1, 2), (1, 1, 1), (2, 1), (2, 2), "checkpoint 2 and 3.*depth"),
        ((1, 1, 2, 1), (1, 1, 1), (1, 1), (1, 1), "checkpoint 2 and 3.*channel"),
        ((1, 1, 1, 1), (1, 1, 1), (1, 1), (1, 2), "checkpoint 6 and 7.*grids"),
        ((1, 1, 1, 2), (1, 1, 2), (1, 1), (1, 1), "checkpoint 2 and 3.*checkpoint 6"),
    ],
    ids=["review-case", "channel-axis", "whole-frame-grid", "depth-grid"],
)
def test_compare_rejects_same_side_checkpoint_axes_on_different_grids(
    delayed_shape, compounded_shape, beamformed_shape, compressed_shape, axis
):
    checkpoints = _synthetic_checkpoints()
    invalid = replace(
        checkpoints,
        delayed=np.ones(delayed_shape, dtype=np.complex64),
        compounded=np.ones(compounded_shape, dtype=np.complex64),
        beamformed=np.ones(beamformed_shape, dtype=np.complex64),
        compressed_db=np.ones(compressed_shape, dtype=np.float32),
    )
    with pytest.raises(ValueError, match=f"same-side {axis}"):
        l0.compare(invalid, invalid)


def test_compare_accepts_reordered_tap_lines():
    checkpoints = _synthetic_checkpoints()
    reordered = replace(
        checkpoints,
        delayed=np.repeat(checkpoints.delayed, 2, axis=0),
        compounded=np.repeat(checkpoints.compounded, 2, axis=0),
        beamformed=np.repeat(checkpoints.beamformed, 2, axis=1),
        compressed_db=np.repeat(checkpoints.compressed_db, 2, axis=1),
        tap_lines=(1, 0),
    )
    assert l0.passed(l0.compare(reordered, reordered))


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


@pytest.mark.parametrize(
    ("field", "malformed"),
    [
        ("iq", lambda cp: cp.iq[..., 0]),
        ("delayed", lambda cp: cp.delayed[0]),
        ("compounded", lambda cp: cp.compounded[0]),
        ("beamformed", lambda cp: cp.beamformed[0]),
        ("compressed_db", lambda cp: cp.compressed_db[0]),
    ],
)
def test_compare_rejects_wrong_checkpoint_rank(field, malformed):
    checkpoints = _synthetic_checkpoints()
    invalid = replace(checkpoints, **{field: malformed(checkpoints)})
    with pytest.raises(ValueError, match="rank"):
        l0.compare(invalid, invalid)


def test_compare_rejects_checkpoint_1_without_two_iq_planes():
    checkpoints = _synthetic_checkpoints()
    invalid = replace(checkpoints, iq=np.ones((1, 1, 1, 3), dtype=np.int16))
    with pytest.raises(ValueError, match="checkpoint 1.*I/Q"):
        l0.compare(invalid, invalid)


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


def test_compare_rejects_non_integer_tap_lines():
    checkpoints = _synthetic_checkpoints()
    invalid = replace(checkpoints, tap_lines=(0.0,))
    with pytest.raises(ValueError, match="tap lines.*integer"):
        l0.compare(invalid, invalid)


def test_compare_rejects_duplicate_tap_lines():
    checkpoints = _synthetic_checkpoints()
    invalid = replace(checkpoints, tap_lines=(0, 0))
    with pytest.raises(ValueError, match="tap lines.*unique"):
        l0.compare(invalid, invalid)


def test_compare_rejects_out_of_range_tap_lines():
    checkpoints = _synthetic_checkpoints()
    invalid = replace(checkpoints, tap_lines=(1,))
    with pytest.raises(ValueError, match="tap lines.*range"):
        l0.compare(invalid, invalid)


def test_compare_rejects_tap_count_that_differs_from_checkpoint_axes():
    checkpoints = _synthetic_checkpoints()
    invalid = replace(
        checkpoints,
        beamformed=np.repeat(checkpoints.beamformed, 2, axis=1),
        compressed_db=np.repeat(checkpoints.compressed_db, 2, axis=1),
        tap_lines=(0, 1),
    )
    with pytest.raises(ValueError, match="tap line count.*leading axis"):
        l0.compare(invalid, invalid)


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


@pytest.mark.parametrize("metric", ["relative", "db"])
def test_compare_rejects_non_finite_computed_metrics(metric):
    checkpoints = _synthetic_checkpoints()
    if metric == "relative":
        port = replace(
            checkpoints,
            delayed=np.full((1, 1, 1, 1), 1e308 + 0j, dtype=np.complex128),
        )
        reference = replace(
            checkpoints,
            delayed=np.full((1, 1, 1, 1), 1e-100 + 0j, dtype=np.complex128),
        )
    else:
        port = replace(
            checkpoints,
            compressed_db=np.array([[1e308]], dtype=np.float64),
        )
        reference = replace(
            checkpoints,
            compressed_db=np.array([[-1e308]], dtype=np.float64),
        )
    with (
        np.errstate(over="ignore", invalid="ignore", under="ignore"),
        pytest.raises(ValueError, match="non-finite metric"),
    ):
        l0.compare(port, reference)


@pytest.mark.parametrize("reference_value", [8e153, 2.3e-162], ids=["large", "small"])
def test_compare_keeps_relative_error_nonzero_at_extreme_finite_scales(reference_value):
    checkpoints = _synthetic_checkpoints()
    reference_delayed = np.full((1, 1, 3, 1), reference_value + 0j, dtype=np.complex128)
    port_delayed = 1.25 * reference_delayed
    reference = replace(
        checkpoints,
        delayed=reference_delayed,
        compounded=np.ones((1, 3, 1), dtype=np.complex64),
    )
    port = replace(reference, delayed=port_delayed)

    result = {r.checkpoint[0]: r for r in l0.compare(port, reference)}["2"]
    assert not result.passed
    assert result.relative_error == pytest.approx(0.25)


@pytest.mark.parametrize("reference_value", [8e153, 2.3e-162], ids=["large", "small"])
def test_phase_error_preserves_radian_difference_at_extreme_finite_scales(reference_value):
    reference = np.full(2, reference_value + 0j, dtype=np.complex128)
    port = reference * np.exp(1.4j)
    assert l0.phase_error_deg(port, reference) == pytest.approx(np.degrees(1.4))


def test_phase_error_keeps_zero_port_samples_at_zero_product_phase():
    reference = np.array([1j], dtype=np.complex128)
    port = np.zeros_like(reference)
    assert l0.phase_error_deg(port, reference) == 0.0


def test_port_refuses_a_frame_that_leaves_int16(exe, cheap_frame, cheap_config):
    profile, _, records, _ = cheap_frame
    with pytest.raises(c99.PortError, match="int16"):
        c99.run(
            exe, profile, records, identity_map(cheap_config),
            decimation=8, tap_lines=(0,), iq_scale=64.0,
        )  # fmt: skip


@pytest.mark.parametrize("component", [0, 1], ids=["real", "imaginary"])
@pytest.mark.parametrize("endpoint", [-32768, 32767])
def test_port_accepts_signed_int16_endpoints(exe, cheap_frame, cheap_config, component, endpoint):
    profile, _, records, _ = cheap_frame
    base_records = _carrier_frame(records, profile, component)
    base_records, index, iq_scale = _scale_for_iq_target(
        exe, profile, base_records, cheap_config, component, endpoint
    )
    output = c99.run(
        exe,
        profile,
        base_records,
        identity_map(cheap_config),
        decimation=8,
        tap_lines=(0,),
        iq_scale=iq_scale,
    )
    assert output.iq[..., component][index] == endpoint


@pytest.mark.parametrize("component", [0, 1], ids=["real", "imaginary"])
@pytest.mark.parametrize("outside", [-32769, 32768])
def test_port_refuses_values_outside_signed_int16(
    exe, cheap_frame, cheap_config, component, outside
):
    profile, _, records, _ = cheap_frame
    base_records = _carrier_frame(records, profile, component)
    base_records, _, iq_scale = _scale_for_iq_target(
        exe, profile, base_records, cheap_config, component, outside
    )
    with pytest.raises(c99.PortError, match="int16"):
        c99.run(
            exe,
            profile,
            base_records,
            identity_map(cheap_config),
            decimation=8,
            tap_lines=(0,),
            iq_scale=iq_scale,
        )


def _carrier_frame(records, profile, component):
    n_rf = records[0].data.shape[-1]
    n = np.arange(n_rf, dtype=np.float64)
    phase = 2 * np.pi * profile.f0_hz * n / profile.fs_hz
    carrier = np.cos(phase) if component == 0 else np.sin(phase)
    samples = np.rint(28000 * carrier).astype(np.int16)
    return [
        RFEventRecord(header=record.header, data=np.broadcast_to(samples, record.data.shape).copy())
        for record in records
    ]


def _negate_rf_records(records):
    return [RFEventRecord(header=record.header, data=-record.data) for record in records]


def _scale_for_iq_target(exe, profile, records, config, component, target):
    contribution = identity_map(config)
    base = c99.run(exe, profile, records, contribution, decimation=8, tap_lines=(0,))
    values = base.iq[..., component]
    index = np.unravel_index(np.argmax(np.abs(values)), values.shape)
    if np.sign(values[index]) != np.sign(target):
        records = _negate_rf_records(records)
        base = c99.run(exe, profile, records, contribution, decimation=8, tap_lines=(0,))
        values = base.iq[..., component]
        index = np.unravel_index(np.argmax(np.abs(values)), values.shape)
    scale = abs(target) / abs(float(values[index]))
    if target < -32768 or target > 32767:
        return records, index, scale * 1.00005
    for step in range(-20, 21):
        candidate = scale * (1.0 + step * 1e-6)
        try:
            output = c99.run(
                exe,
                profile,
                records,
                contribution,
                decimation=8,
                tap_lines=(0,),
                iq_scale=candidate,
            )
        except c99.PortError:
            continue
        if int(output.iq[..., component][index]) == target:
            return records, index, candidate
    raise AssertionError(f"could not scale the selected IQ component to {target}")


def test_iq_rf_offset_is_used_and_matches_reference(exe, cheap_frame, cheap_config):
    profile, events, rf_records, _ = cheap_frame
    contribution = identity_map(cheap_config)
    _, iq_records = l0.reference_checkpoints(
        profile, events, rf_records, contribution, decimation=8, tap_lines=(0, 1)
    )
    outputs = {}
    for rf_offset in (0.0, 0.5):
        iq_with_offset = [replace(record, rf_offset=rf_offset) for record in iq_records]
        output = c99.run(exe, profile, iq_with_offset, contribution, decimation=8, tap_lines=(0, 1))
        outputs[rf_offset] = output
        expected_delayed = _reference_delayed(
            profile, iq_with_offset, contribution, decimation=8, tap_lines=(0, 1)
        )
        expected_image, _, _ = das_iq(
            profile, events, iq_with_offset, decimation=8, contribution=contribution
        )
        assert l0.relative_error(output.delayed, expected_delayed) < FLOAT32_CLASS
        assert l0.relative_error(output.beamformed, expected_image) < FLOAT32_CLASS
    assert not np.array_equal(outputs[0.0].delayed, outputs[0.5].delayed)


def test_iq_records_with_different_rf_offsets_are_rejected(exe, cheap_frame, cheap_config):
    profile, events, records, _ = cheap_frame
    _, iq_records = l0.reference_checkpoints(
        profile, events, records, identity_map(cheap_config), decimation=8, tap_lines=(0,)
    )
    inconsistent = [replace(record, rf_offset=0.0) for record in iq_records]
    inconsistent[-1] = replace(inconsistent[-1], rf_offset=0.5)
    with pytest.raises(ValueError, match="rf_offset"):
        c99.run(
            exe,
            profile,
            inconsistent,
            identity_map(cheap_config),
            decimation=8,
            tap_lines=(0,),
        )


def _reference_delayed(profile, iq_records, contribution, *, decimation, tap_lines):
    from enodia.spec.beamform import depth_grid
    from enodia.spec.beamform.iq_das import delayed_channel_vectors

    z = depth_grid(profile, z_min_m=2e-3)
    by_event = {record.header.tx_event_index: record for record in iq_records}
    return np.stack(
        [
            np.stack(
                [
                    delayed_channel_vectors(
                        profile,
                        contribution.line_x_m[line],
                        by_event[int(contribution.event_indices[line, slot])],
                        z,
                        decimation=decimation,
                    )
                    for slot in range(contribution.cap)
                ]
            )
            for line in tap_lines
        ]
    )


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
