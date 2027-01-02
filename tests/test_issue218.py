"""Issue #218 board-free teardown and qualification controls."""
from __future__ import annotations

import copy
import json
import os
import re
import shutil
import stat
from pathlib import Path

import pytest

from enodia.tt.bench import issue199 as rtt
from enodia.tt.bench import issue199_sources as sources
from tests.test_issue199_fix import compile_report, tree_bytes
from tools import check_issue199_controls as controls

ROOT = Path(__file__).resolve().parents[1]
RUN_RESULT = ROOT / "docs/measurements/2026-11-29-issue207-a-b4-l0/run-result.json"
# Compiler output the sandbox observed. No repository input derives it, so the judge can only
# check its form; the receipt binds the exact published bytes. Everything else must be judged.
OBSERVED_CHANGES = {
    r"(binary|compiler)_sha256": "sandbox file bytes",
    r"(official_cases|echo_cases)\.\d+\.(stdout|stderr|object|dependency)_sha256": "compiler output",
    r"(single_mutation|host_configure|host_build)\.(stdout|stderr)_sha256": "compiler output",
    r"single_mutation\.exit": "any non-zero diagnostic exit",
    r"(official_cases|echo_cases)\.\d+\.input_dependencies\.\d+\.(path|sha256)":
        "header inside the pinned container image",
    r"(source|dependency)_verification\.[\w-]+\.verified_files": "count behind the pinned tree hash",
}


def recorded_failure():
    record = json.loads(RUN_RESULT.read_bytes())
    phase = record["phases"]["B"]
    return (phase["execution"], "\n".join(phase["critical_inspection"]).encode(),
            phase["stderr_inspection"].encode())


def test_recorded_native_failure_stops_before_postflight():
    execution, stdout, stderr = recorded_failure()
    assert rtt.native_stop_reason(execution["exit"], stdout, stderr) == "native_exit"
    assert rtt.native_stop_reason(0, stdout, stderr) == "native_ethernet_heartbeat_timeout"


@pytest.mark.parametrize("exit_code,stdout,stderr,reason", [
    (0, b"[  PASSED  ] 1 test." + b"\n", b"", None),
    (134, b"", b"", "native_exit"),
    (0, b"Timed out while waiting for active Ethernet core 24-25 to become active again" + b"\n", b"", "native_ethernet_heartbeat_timeout"),
    (0, b"", b"| critical | teardown diagnostic" + b"\n", "teardown_critical"),
])
def test_postflight_gate_stops_before_fake_observer(exit_code, stdout, stderr, reason):
    calls = []

    def observer():
        calls.append("observed")
        return "after"

    if reason is None:
        assert rtt.postflight_observation(exit_code, stdout, stderr, observer) == "after"
        assert calls == ["observed"]
    else:
        with pytest.raises(ValueError, match="^rtt_native_stop_" + reason + "$"):
            rtt.postflight_observation(exit_code, stdout, stderr, observer)
        assert calls == []


def test_native_stop_classifier_has_clean_positive_and_one_factor_critical_negative():
    assert rtt.native_stop_reason(0, b"[  PASSED  ] 1 test.\n", b"") is None
    _, stdout, stderr = recorded_failure()
    mutated = stderr.replace(b"Timed out while waiting", b"Completed while waiting", 1)
    assert mutated != stderr
    assert rtt.native_stop_reason(0, stdout, mutated) == "teardown_critical"
    with pytest.raises(ValueError, match="^rtt_native_stop_teardown_critical$"):
        rtt.require_native_stop(0, stdout, mutated)


@pytest.mark.parametrize("stream", ["stdout", "stderr"])
def test_coloured_critical_line_stops_before_fake_observer(stream):
    # The pinned logger colours the level field on a terminal or when CI is set.
    _, recorded, _ = recorded_failure()
    line = next(row for row in recorded.splitlines() if b"| critical |" in row and b"Timed out" not in row)
    coloured = line.replace(b"critical", b"\x1b[1m\x1b[41mcritical\x1b[m", 1)
    for raw in (line, coloured, coloured.decode()):
        streams = {"stdout": b"", "stderr": b""} | {stream: raw}
        with pytest.raises(ValueError, match="^rtt_native_stop_teardown_critical$"):
            rtt.postflight_observation(0, streams["stdout"], streams["stderr"],
                                       lambda: pytest.fail("observed after a critical line"))


def test_coloured_heartbeat_timeout_keeps_its_reason():
    raw = b"Timed out while waiting for \x1b[31mactive Ethernet\x1b[0m core 24-25 to become active again\n"
    assert rtt.native_stop_reason(0, b"", raw) == "native_ethernet_heartbeat_timeout"
    assert rtt.native_stop_reason(0, b"\x1b[32m[  PASSED  ]\x1b[0m 1 test.\n", b"") is None


def test_echo_has_one_post_open_close_and_official_barrier():
    source = (ROOT / "enodia/tt/bench/issue199/echo.cpp").read_text()
    post_open = source.split("connection.open();", 1)[1]
    assert post_open.count("connection.close();") == 1
    assert post_open.count("noc_async_write_barrier();") == 1
    assert "return;" not in post_open
    assert "noc_async_full_barrier();" not in post_open


def test_control_normalization_does_not_rewrite_unowned_strings(tmp_path):
    positive = rtt.request("prefix", tmp_path / "positive", uid=1000, gid=1000)
    negative = rtt.request("other", tmp_path / "negative", uid=1000, gid=1000)
    positive["HostConfig"]["unowned"] = "prefix"
    negative["HostConfig"]["unowned"] = "other"
    left = controls.normalize_request(positive, "prefix", tmp_path / "positive")
    right = controls.normalize_request(negative, "other", tmp_path / "negative")
    assert controls.request_differences(left, right) == ["/HostConfig/unowned"]


def test_case_directory_normalization_does_not_rewrite_siblings():
    directory = "/capture/offline-inputs/echo-role-0"
    argv = ["compiler", "-I" + directory + "-sibling/include", "-o",
            directory + "/brisc/kernel.o", "-MF", directory + "/brisc/kernel.d"]
    normalized = sources.normalized_compile_argv(argv, "echo-role-0")
    assert normalized[1] == "-I" + directory + "-sibling/include"
    assert normalized[3] == "{case}/brisc/kernel.o"


@pytest.mark.parametrize("kind", ["external-symlink", "dangling-symlink", "fifo"])
def test_harness_rejects_non_regular_expected_entries(tmp_path, kind):
    for name in sources.COMPILE_INPUTS:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"input")
    target = tmp_path / sources.COMPILE_INPUTS[0]
    target.unlink()
    if kind == "external-symlink":
        target.symlink_to(tmp_path / "outside.cpp")
        (tmp_path / "outside.cpp").write_bytes(b"outside")
    elif kind == "dangling-symlink":
        target.symlink_to(tmp_path / "missing.cpp")
    else:
        os.mkfifo(target)
    with pytest.raises(ValueError, match="^rtt_source_extra$"):
        sources.verify_harness(tmp_path)


def test_harness_requires_exact_inputs_and_real_directories(tmp_path):
    for name in sources.COMPILE_INPUTS:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"input")
    sources.verify_harness(tmp_path)
    (tmp_path / "enodia/tt/bench/issue199/clock.hpp").unlink()
    with pytest.raises(ValueError, match="^rtt_source_extra$"):
        sources.verify_harness(tmp_path)

    restored = tmp_path / "enodia/tt/bench/issue199/clock.hpp"
    restored.write_bytes(b"input")
    original = tmp_path / "enodia/tt/bench/issue199"
    moved = tmp_path / "real-issue199"
    shutil.move(original, moved)
    original.symlink_to(moved, target_is_directory=True)
    with pytest.raises(ValueError, match="^rtt_source_extra$"):
        sources.verify_harness(tmp_path)


def test_harness_listing_failure_is_fail_closed(tmp_path, monkeypatch):
    for name in sources.COMPILE_INPUTS:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"input")

    def fail_walk(*args, **kwargs):
        raise PermissionError("injected harness listing failure")

    monkeypatch.setattr(sources.os, "walk", fail_walk)
    with pytest.raises(ValueError, match="^rtt_source_walk$"):
        sources.verify_harness(tmp_path)


def test_dependency_root_is_closed_and_listable(tmp_path, monkeypatch):
    deps = tmp_path / "deps"
    inventory = tmp_path / "inventory"
    deps.mkdir()
    inventory.mkdir()
    pins = {}
    for index, role in enumerate(("enchantum", "fmt", "googletest", "json", "reflect", "spdlog", "tt-logger"), 1):
        root = deps / role
        root.mkdir()
        content = (role + "\n").encode()
        (root / "header.hpp").write_bytes(content)
        tree = tree_bytes("header.hpp", content)
        pins[role] = (str(index) * 40, rtt.base.digest(tree))
        (inventory / (role + ".tree")).write_bytes(tree)
    monkeypatch.setattr(sources, "DEPENDENCY_PINS", pins)
    sources.verify_dependencies(deps, inventory, snapshot=True)
    (deps / "unexpected").mkdir()
    with pytest.raises(ValueError, match="^rtt_dependency_root$"):
        sources.verify_dependencies(deps, inventory, snapshot=True)
    (deps / "unexpected").rmdir()
    real_scandir = sources.os.scandir

    def fail_root(path):
        if Path(path) == deps:
            raise PermissionError("injected root listing failure")
        return real_scandir(path)

    monkeypatch.setattr(sources.os, "scandir", fail_root)
    with pytest.raises(ValueError, match="^rtt_dependency_root$"):
        sources.verify_dependencies(deps, inventory, snapshot=True)


def test_official_compile_row_identity_is_bound_to_manifest():
    proof = compile_report("test")
    rtt.compile_inventory(proof)
    bad = copy.deepcopy(proof)
    row = bad["official_cases"][0]
    row["processor"] = "brisc" if row["processor"] == "ncrisc" else "ncrisc"
    with pytest.raises(ValueError, match="^rtt_compile_case_identity$"):
        rtt.compile_inventory(bad)


def test_official_compile_row_rejects_option_substitution():
    proof = compile_report("test-option-substitution")
    rows = proof["official_cases"]
    ncrisc = next(row for row in rows if row["processor"] == "ncrisc")
    brisc = next(row for row in rows if row["processor"] == "brisc")
    ncrisc_argv, brisc_argv = ncrisc["argv"], brisc["argv"]
    ncrisc["argv"] = brisc_argv[:brisc_argv.index("-c")] + ncrisc_argv[ncrisc_argv.index("-c"):]
    with pytest.raises(ValueError, match="^rtt_compile_case_identity$"):
        rtt.compile_inventory(proof)


def test_official_compile_row_rejects_swapped_command():
    proof = compile_report("test")
    rtt.compile_inventory(proof)
    bad = copy.deepcopy(proof)
    bad["official_cases"][0]["argv"], bad["official_cases"][1]["argv"] = (
        bad["official_cases"][1]["argv"], bad["official_cases"][0]["argv"])
    with pytest.raises(ValueError, match="^rtt_compile_case_identity$"):
        rtt.compile_inventory(bad)


@pytest.mark.parametrize("extra", [["-D", "KERNEL_COMPILE_TIME_ARGS=1"],
                                    ["-U" + "KERNEL_COMPILE_TIME_ARGS"],
                                    ["-U", "KERNEL_COMPILE_TIME_ARGS"]])
def test_echo_compile_role_rejects_split_or_undefined_role(extra):
    proof = compile_report("test-role-mutation")
    proof["echo_cases"][0]["argv"][1:1] = extra
    with pytest.raises(ValueError, match="^rtt_compile_role$"):
        rtt.compile_inventory(proof)


def test_echo_compile_role_rejects_competing_or_bare_definitions():
    proof = compile_report("test")
    rtt.compile_inventory(proof)
    for definition in ("-DKERNEL_COMPILE_TIME_ARGS=1", "-DKERNEL_COMPILE_TIME_ARGS"):
        bad = copy.deepcopy(proof)
        bad["echo_cases"][0]["argv"].insert(1, definition)
        with pytest.raises(ValueError, match="^rtt_compile_role$"):
            rtt.compile_inventory(bad)


@pytest.mark.parametrize("value", [
    '/capture/cache/build/kernels/echo/123/brisc/, FULL_KERNEL_NAME="echo/123/", ARGS=0',
    '/capture/cache/build/kernels/echo/123/brisc/, FULL_KERNEL_NAME="\\"echo/123/\\"", ARGS=0',
])
def test_live_echo_role_accepts_only_observed_macro_forms(value):
    line = value
    assert rtt._echo_csv_identity(line, "cache/build/kernels/kernel_args.csv")[0] == 0


def test_live_echo_role_rejects_malformed_definition():
    line = 'FULL_KERNEL_NAME="echo/123/", ARGS=0, ARGS'
    with pytest.raises(ValueError, match="^rtt_generated_echo_identity$"):
        rtt._echo_csv_identity(line, "cache/build/kernels/kernel_args.csv")


def test_bare_echo_role_definition_cannot_escape_role_scan():
    line = 'FULL_KERNEL_NAME="echo/123/", ARGS=0'
    with pytest.raises(ValueError, match="^rtt_generated_echo_identity$"):
        rtt._echo_csv_identity(line, "cache/build/kernels/kernel_args.csv")


def test_host_follows_finish_before_result_read():
    source = (ROOT / "enodia/tt/bench/issue199/host.cpp").read_text()
    launch = source.index("compile_then_launch(")
    first_read = source.index("ReadFromDeviceL1(")
    assert launch < source.index("WaitForSingleProgramDone", launch) < first_read
    assert source.count("WaitForSingleProgramDone") >= 1


def test_capture_phase_requires_a_real_capture_state(monkeypatch):
    source = (ROOT / "enodia/tt/bench/issue199.py").read_text()
    assert "if type(state) is dict:" not in source
    assert "postflight_observation(state[\"exit\"]" not in source

    monkeypatch.setattr(rtt, "_compile_qualification", lambda *args: None)


def test_lifecycle_study_and_planning_links_are_current():
    study = (ROOT / "docs/measurements/issue218-teardown-study.md").read_text()
    design = (ROOT / "docs/design.md").read_text()
    issues = (ROOT / "docs/open-issues.md").read_text()
    assert "tt_fabric_1d_tx.cpp:292-295" in study
    assert "stores final status at `:302`" in study
    assert "tt_fabric_latency_sender.cpp:176" in study
    assert "measurements/issue218-teardown-study.md" in design
    assert "measurements/issue218-teardown-study.md" in issues
    assert "root cause remains unconfirmed" in study
    assert "no hardware authority" in study


def _leaves(value, path=()):
    if path:
        yield path, value
    children = value.items() if isinstance(value, dict) else enumerate(value) if isinstance(value, list) else ()
    for key, child in children:
        yield from _leaves(child, (*path, key))


def _changed(value):
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        return value + 1
    if len(value) == 64:
        return "0" * 64 if value[0] != "0" else "1" * 64
    return value + "x"


def _single_edits(path, value):
    """Delete the node, add a key to an object, or change a scalar."""
    yield "delete", None
    if isinstance(value, dict):
        yield "extra", value | {"unexpected": True}
    elif isinstance(value, list):
        yield "extra", [*value, "unexpected"]
    else:
        yield "change", _changed(value)


def _edited(proof, path, kind, replacement):
    bad = copy.deepcopy(proof)
    parent = bad
    for key in path[:-1]:
        parent = parent[key]
    if kind == "delete":
        del parent[path[-1]]
    else:
        parent[path[-1]] = replacement
    return bad


def _accepted_edits(proof):
    accepted = []
    # The 24 official rows share one schema and one rule; the last one stands for them.
    skipped = {("official_cases", index) for index in range(23)}
    for path, value in _leaves(proof):
        if path[:2] in skipped:
            continue
        for kind, replacement in _single_edits(path, value):
            try:
                rtt.validate_compile_proof(_edited(proof, path, kind, replacement))
            except ValueError:
                continue
            accepted.append((kind, ".".join(map(str, path))))
    return accepted


def test_every_single_edit_of_a_compile_proof_is_refused_or_listed_as_observed(monkeypatch):
    proof = compile_report("mutation")
    header = {"path": "/opt/tenstorrent/sfpi/include/second.h", "sha256": rtt.base.digest(b"second")}
    for row in proof["official_cases"] + proof["echo_cases"]:
        row["input_dependencies"].append(dict(header))
    manifest = rtt._compile_manifest()
    monkeypatch.setattr(rtt, "_compile_manifest", lambda: manifest)
    rtt.validate_compile_proof(proof)
    accepted = _accepted_edits(proof)
    for _, path in accepted:
        match = re.match(r"(\w+)\.(\d+)\.input_dependencies\.(\d+)", path)
        if match:
            dependency = proof[match[1]][int(match[2])]["input_dependencies"][int(match[3])]
            assert dependency["path"].startswith("/opt/"), path
    dependency_row = re.compile(r"(official_cases|echo_cases)\.\d+\.input_dependencies\.\d+")
    image_entry = re.compile(r"(echo_cases|single_mutation)\..*environment")
    unlisted = [(kind, path) for kind, path in accepted
                if not (kind == "change" and any(re.fullmatch(rule, path) for rule in OBSERVED_CHANGES))
                and not (kind == "delete" and dependency_row.fullmatch(path))]
    assert unlisted == []
    assert not any(image_entry.match(path) for _, path in accepted)
    used = {rule for rule in OBSERVED_CHANGES for kind, path in accepted if re.fullmatch(rule, path)}
    assert used == set(OBSERVED_CHANGES)  # No stale exception.


def test_recorded_proof_binds_every_pinned_dependency(monkeypatch):
    proof = json.loads((ROOT / rtt.COMPILE_PROOF).read_bytes())
    manifest = rtt._compile_manifest()
    monkeypatch.setattr(rtt, "_compile_manifest", lambda: manifest)
    rtt.compile_inventory(proof)
    edits = 0
    for row in proof["official_cases"] + proof["echo_cases"]:
        recorded = row["input_dependencies"]
        for index, entry in enumerate(recorded):
            driver = entry["path"].endswith("k.cc")
            if entry["path"].startswith("/opt/") and not driver:
                continue
            changes = [[], [entry | {"path": "/source/unrelated.cpp"}]]
            changes += [] if driver else [[entry | {"sha256": "0" * 64}]]
            for change in changes:
                row["input_dependencies"] = recorded[:index] + change + recorded[index + 1:]
                with pytest.raises(ValueError, match="^rtt_compile_pinned_dependency$"):
                    rtt.compile_inventory(proof)
                edits += 1
        row["input_dependencies"] = recorded
    rtt.compile_inventory(proof)
    assert edits == 3 * 87 + 2 * 26  # Every pinned file, and the driver of each of the 26 rows.


def test_one_image_header_cannot_have_two_digests():
    proof = json.loads((ROOT / rtt.COMPILE_PROOF).read_bytes())
    shared = next(entry for entry in proof["echo_cases"][1]["input_dependencies"] if entry["path"].startswith("/opt/"))
    shared["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="^rtt_compile_image_dependency$"):
        rtt.compile_inventory(proof)


def test_echo_descriptor_is_the_pinned_offline_input():
    proof = compile_report("descriptor")
    for row in [*proof["echo_cases"], proof["single_mutation"]]:
        row["descriptor_sha256"] = row["normalized_request"]["descriptor_sha256"] = "0" * 64
    proof["single_mutation"]["comparison"] = sources.compiler_control(
        proof["echo_cases"][0]["normalized_request"], proof["single_mutation"]["normalized_request"])
    with pytest.raises(ValueError, match="^rtt_compile_descriptor_binding$"):
        rtt.compile_inventory(proof)


MISSING_API_STDERR = b"""/case/echo.cpp: In function 'void kernel_main()':
/case/echo.cpp:75:5: error: 'issue199_missing_api' was not declared in this scope
   75 |     issue199_missing_api<false>(header, 1);
      |     ^~~~~~~~~~~~~~~~~~~~
/case/echo.cpp:75:33: error: left operand of comma operator has no effect [-Werror=unused-value]
   75 |     issue199_missing_api<false>(header, 1);
"""


def test_missing_api_control_needs_the_named_diagnostic():
    lines = MISSING_API_STDERR.splitlines(keepends=True)
    assert sources.missing_api_refused(MISSING_API_STDERR, "/case/echo.cpp") is True
    for raw, kernel in ((b"".join(lines[:1] + lines[4:]), "/case/echo.cpp"),  # Only source excerpts name the API.
                        (MISSING_API_STDERR.replace(b"5: error: 'issue", b"5: warning: 'issue"), "/case/echo.cpp"),
                        (MISSING_API_STDERR.replace(b"error: 'issue199_missing_api'", b"error: 'other'"), "/case/echo.cpp"),
                        (MISSING_API_STDERR, "/other/echo.cpp"), (b"", "/case/echo.cpp")):
        assert sources.missing_api_refused(raw, kernel) is False


@pytest.mark.parametrize("path", ["/elsewhere/x.h", "/source/../etc/x.h", "relative.h", "/source//x.h",
                                  "/sourcery/x.h", "/source/x\0.h", "/source", None])
def test_dependency_path_must_be_normalized_under_an_allowed_root(path):
    assert sources.require_dependency_path("/source/x.h") == "/source/x.h"
    with pytest.raises(ValueError, match="^rtt_compile_dependency$"):
        sources.require_dependency_path(path)


def test_compile_environment_must_match_in_every_row_and_carry_the_request():
    for change in ({"TT_METAL_WATCHER": "0"}, {"ISSUE199_COMPILE_ATTEMPT": "other"}):
        bad = compile_report("environment")
        for row in [*bad["echo_cases"], bad["single_mutation"]]:
            row["normalized_request"]["environment"].update(change)
        bad["single_mutation"]["comparison"] = sources.compiler_control(
            bad["echo_cases"][0]["normalized_request"], bad["single_mutation"]["normalized_request"])
        with pytest.raises(ValueError, match="^rtt_compile_environment$"):
            rtt.validate_compile_proof(bad)


def _echo_line(name='FULL_KERNEL_NAME="echo/123/"', arguments="ARGS=0"):
    return f"/capture/cache/build/kernels/echo/123/brisc/, {name}, {arguments}"


@pytest.mark.parametrize("line", [
    _echo_line('FULL_KERNEL_NAME_ALT="echo/123/"'), _echo_line('FULL_KERNEL_NAME ="echo/123/"'),
    _echo_line('FULL_KERNEL_NAME="echo/123/\\"'), _echo_line('FULL_KERNEL_NAME=echo/123/'),
    _echo_line('FULL_KERNEL_NAME="ec\\ho/123/"'), _echo_line('FULL_KERNEL_NAME="\\"echo/123/"'),
    _echo_line('FULL_KERNEL_NAME="echo/124/"'), _echo_line(arguments="ARGS_ALT=0"),
    _echo_line(arguments="ARGS =0"), _echo_line(arguments='ARGS="0"'), _echo_line(arguments="ARGS=0, ARGS=1"),
])
def test_live_echo_macro_single_edits_are_refused(line):
    name = "cache/build/kernels/kernel_args.csv"
    assert rtt._echo_csv_identity(_echo_line(), name) == (0, "cache/build/kernels/echo/123/brisc")
    with pytest.raises(ValueError, match="^rtt_generated_echo_identity$"):
        rtt._echo_csv_identity(line, name)


def test_every_single_edit_of_a_control_request_is_a_second_factor(tmp_path):
    def normalized(identity):
        output = tmp_path / identity
        return controls.normalize_request(rtt.request(identity, output, uid=1000, gid=1000), identity, output)

    positive = normalized("positive")
    factor, expected = controls._bootstrap_expectation(controls.MISSING_LIBRARY, positive)
    assert controls.comparison(positive, expected, factor, expected)["differences"] == [factor]
    edits = 0
    for path, value in _leaves(expected):
        for kind, replacement in _single_edits(path, value):
            bad = _edited(expected, path, kind, replacement)
            edits += 1
            with pytest.raises(ValueError, match="^rtt_control_not_single_mutation$"):
                controls.comparison(positive, bad, factor, expected)
    assert edits > 50


def test_qualification_and_receipt_name_current_record_bytes():
    def bindings(value):
        if isinstance(value, dict):
            if isinstance(value.get("path"), str) and "sha256" in value:
                yield value["path"], value["sha256"]
            for child in value.values():
                yield from bindings(child)

    receipt = json.loads(rtt.base.CURRENT_RECEIPT.read_bytes())
    qualification = json.loads((ROOT / receipt["host_input_qualification"]["path"]).read_bytes())
    named = [*bindings(receipt), *bindings(qualification)]
    assert rtt.COMPILE_PROOF in dict(named)
    assert [path for path, digest in named if rtt.base.digest((ROOT / path).read_bytes()) != digest] == []
    rtt._compile_qualification(receipt)


def test_control_normalization_rejects_duplicate_attempt_and_literal_placeholder(tmp_path):
    positive = rtt.request("positive", tmp_path / "positive", uid=1000, gid=1000)
    positive["Env"].append("ISSUE199_ATTEMPT=positive")
    with pytest.raises(ValueError, match="^rtt_control_attempt$"):
        controls.normalize_request(positive, "positive", tmp_path / "positive")

    literal = rtt.request("literal", tmp_path / "literal", uid=1000, gid=1000)
    literal["Env"].append("MARKER={attempt}")
    with pytest.raises(ValueError, match="^rtt_control_attempt$"):
        controls.normalize_request(literal, "literal", tmp_path / "literal")


def test_unlistable_mutation_inventory_is_derived_and_mode_is_restored(tmp_path):
    snapshot = tmp_path / "snapshot"
    storage = tmp_path / "storage"
    (snapshot / "harness" / "dir").mkdir(parents=True)
    (snapshot / "harness" / "dir" / "input.cpp").write_bytes(b"input")
    (snapshot / "harness" / "dir").chmod(0o755)
    changed, before, after, mutations, transition = controls._mutated_snapshot(
        snapshot, storage, "unlistable-harness", "harness", "dir")
    assert before == after
    assert mutations == []
    assert transition == {"path": "dir", "before": "0o755", "after": "0o0"}
    assert stat.S_IMODE((changed / "dir").stat().st_mode) == 0o755


def test_compiler_control_rejects_placeholder_include_evidence():
    positive = {
        "argv": ["compiler", "-o", "/capture/offline-inputs/echo-role-0/brisc/kernel.o"],
        "cwd": "{case}/brisc", "environment": {},
        "source": "fabric_set_unicast_route<false>();",
        "generated_include": '#include "{kernel}"' + "\n",
        "clock_header_sha256": "a" * 64, "descriptor_sha256": "b" * 64,
    }
    negative = copy.deepcopy(positive)
    negative["source"] = "issue199_missing_api<false>();"
    with pytest.raises(ValueError, match="^rtt_compile_control$"):
        sources.compiler_control(positive, negative)


@pytest.mark.parametrize("ending", ["\n", "\\n", ""])
def test_compiler_control_accepts_only_a_real_include_newline(ending):
    def request(case, call):
        root = "/capture/offline-inputs/" + case
        return {"argv": ["compiler", "-o", root + "/brisc/kernel.o"], "cwd": root + "/brisc",
                "environment": {}, "source": call + "();",
                "generated_include": '#include "' + root + '/echo.cpp"' + ending,
                "clock_header_sha256": "a" * 64, "descriptor_sha256": "b" * 64}

    pair = (request("echo-role-0", "fabric_set_unicast_route<false>"),
            request("echo-missing-api", "issue199_missing_api<false>"))
    if ending == "\n":
        assert sources.compiler_control(*pair)["differences"] == ["/source"]
    else:
        with pytest.raises(ValueError, match="^rtt_compile_control$"):
            sources.compiler_control(*pair)


def test_public_controls_are_derived_from_raw_records(tmp_path):
    root = str(controls.base.ROOT.resolve())
    comparison = controls.comparison({"Env": ["A=1", root + "/x"]}, {"Env": ["A=2", root + "/x"]}, "/Env/0",
                                     {"Env": ["A=2", root + "/x"]})
    raw = {"checks": [{"comparison": comparison, "positive_inventory": {"a": "1"},
                       "negative_inventory": {"a": "1", "b": "2"}}], "all_passed": True}
    path = tmp_path / "record.raw.json"
    path.write_text(json.dumps(raw))
    public = controls._public_record(raw, path, compact_inventory=True)
    row = public["checks"][0]
    assert public["private_original_sha256"] == rtt.base.digest(path.read_bytes())
    assert row["comparison"]["positive_request"] == {"Env": ["A=1", "{worktree}/x"]}
    assert row["comparison"]["negative_request"] == {"Env": ["A=2", "{worktree}/x"]}
    assert row["negative_inventory"] == controls.inventory_summary({"a": "1", "b": "2"})
    assert root not in json.dumps(public)
    assert raw["checks"][0]["negative_inventory"] == {"a": "1", "b": "2"}  # The raw record stays whole.


def test_public_snapshot_controls_are_compact_and_private_bound():
    public = ROOT / "docs/measurements/issue199/snapshot-controls-v7.json"
    value = json.loads(public.read_bytes())
    assert public.stat().st_size < 100_000
    assert isinstance(value.get("private_original_sha256"), str)
    assert isinstance(value.get("public_copy_policy"), str)

    def contains_inventory(node):
        if isinstance(node, dict):
            for key in ("positive_inventory", "negative_inventory"):
                if key in node:
                    assert set(node[key]) == {"files", "sha256"}
                    assert type(node[key]["files"]) is int
                    assert isinstance(node[key]["sha256"], str)
            return any(contains_inventory(child) for child in node.values())
        if isinstance(node, list):
            return any(contains_inventory(child) for child in node)
        return False

    assert not contains_inventory(value)
    bootstrap = json.loads((ROOT / "docs/measurements/issue199/bootstrap-controls-v7.json").read_bytes())
    historical = json.loads((ROOT / "docs/measurements/issue199/bootstrap-controls-v4.json").read_bytes())
    assert set(historical) - {"private_original_sha256", "public_copy_policy"} <= set(bootstrap)


def test_include_binding_rejects_other_case_and_wrong_cwd():
    proof = json.loads((ROOT / "docs/measurements/issue199/compile-proof-v13.json").read_bytes())
    bad = copy.deepcopy(proof)
    bad["single_mutation"]["normalized_request"]["generated_include"] = (
        bad["echo_cases"][0]["normalized_request"]["generated_include"])
    with pytest.raises(ValueError):
        rtt.compile_inventory(bad)
    bad = copy.deepcopy(proof)
    bad["single_mutation"]["normalized_request"]["cwd"] = "/elsewhere"
    bad["echo_cases"][0]["normalized_request"]["cwd"] = "/elsewhere"
    with pytest.raises(ValueError):
        rtt.compile_inventory(bad)


def test_missing_api_control_compares_real_include_evidence():
    positive = {
        "argv": ["compiler", "-o", "/capture/offline-inputs/echo-role-0/brisc/kernel.o",
                 "-MF", "/capture/offline-inputs/echo-role-0/brisc/kernel.d"],
        "cwd": "/capture/offline-inputs/echo-role-0/brisc",
        "environment": {},
        "source": "fabric_set_unicast_route<false>(header, 1);",
        "generated_include": '#include "/capture/offline-inputs/echo-role-0/echo.cpp"' + "\n",
        "clock_header_sha256": "a" * 64,
        "descriptor_sha256": "b" * 64,
    }
    negative = copy.deepcopy(positive)
    negative["argv"] = [item.replace("echo-role-0", "echo-missing-api") for item in positive["argv"]]
    negative["cwd"] = negative["cwd"].replace("echo-role-0", "echo-missing-api")
    negative["generated_include"] = '#include "/capture/offline-inputs/echo-missing-api/echo.cpp"' + "\n"
    negative["source"] = "issue199_missing_api<false>(header, 1);"
    result = sources.compiler_control(positive, negative)
    assert result["differences"] == ["/source"]
    changed = copy.deepcopy(negative)
    changed["generated_include"] = '#include "/capture/offline-inputs/echo-missing-api/other.cpp"' + "\n"
    with pytest.raises(ValueError, match="^rtt_compile_control$"):
        sources.compiler_control(positive, changed)
