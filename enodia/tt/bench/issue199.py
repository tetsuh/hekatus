"""Board-free B4-L0 phase planning and strict raw RTT interpretation.

No accelerator import. Raw interpretation is not live evidence admission.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import re
import statistics
from pathlib import Path

from enodia.tt.bench import issue30 as base
from enodia.tt.bench import issue30_formats as formats
from enodia.tt.bench import issue199_sources as build_sources

MAGIC = 0x199EC001
TICK_LIMIT = 80_000_000
COUNT = 18
WARMUP = 2
OVERHEAD = 32
WORDS = 314
PHASE = "B4-L0"
BINARY = "issue199_rtt"
SELECTOR = "Issue199Fabric.TestEchoRTT"
WORK = base.WORK
RECEIPT_FIELD = "issue199_qualification"
INVENTORY_REASON = "rtt_inventory"
ROUTE_REASON = "rtt_route"
UNIT_REASON = "rtt_owner_unit"
RESULT_FILE = "rtt-result.json"
KERNEL = "enodia/tt/bench/issue199/echo.cpp"
CLOCK_HEADER = "clock.hpp"
SOURCE_PREFIX = "/source/"
OFFLINE_INPUTS = "/capture/offline-inputs/"
COMPILE_PROOF = "docs/measurements/issue199/compile-proof-v13.json"
COMPILE_INPUTS = build_sources.COMPILE_INPUTS


def payload_word(seq, index):
    return (0x19900000 ^ (seq * 0x10203) ^ (index * 0x9E3779B9)) & 0xFFFFFFFF


def delta(start, end):
    value = (end - start) % (1 << 64)
    if not 0 < value < TICK_LIMIT:
        raise ValueError("rtt_interval")
    return value


def _counter(data, index):
    return data[index] | (data[index + 1] << 32)


def _raw_words(data, role):
    if type(data) is not list or len(data) != WORDS:
        raise ValueError(INVENTORY_REASON)
    if any(type(x) is not int or not 0 <= x < 1 << 32 for x in data):
        raise ValueError("rtt_word")
    if data[:3] != [MAGIC, 2, role] or data[7] != 16:
        raise ValueError("rtt_header")
    if data[3] != 1 or data[5] != 0:
        raise ValueError("rtt_status")
    if data[4] != COUNT or data[6] != COUNT:
        raise ValueError("rtt_count")
    overhead = [delta(_counter(data, i), _counter(data, i + 2)) for i in range(8, 136, 4)]
    samples, previous = [], None
    for seq in range(1, COUNT + 1):
        i = 136 + (seq - 1) * 9
        if data[i] != seq:
            raise ValueError("rtt_sequence")
        elapsed, previous = _sample_times(data, i, previous)
        samples.append(elapsed)
    if data[-16:] != [payload_word(COUNT, i) for i in range(16)]:
        raise ValueError("rtt_payload")
    return samples, overhead


def _sample_times(data, index, previous):
    times = [_counter(data, index + offset) for offset in (1, 3, 5, 7)]
    elapsed = [delta(times[0], t) for t in times[1:]]
    if elapsed != sorted(elapsed):
        raise ValueError("rtt_order")
    if previous is not None and not 0 < (times[0] - previous) % (1 << 64) < TICK_LIMIT:
        raise ValueError("rtt_order")
    return elapsed[-1], times[-1]


def validate_result(value, identity):
    """Closed, typed result schema; both worker tables, never status alone."""
    formats.fields(value, ("schema", "attempt_identity", "result"), reason="rtt_schema")
    if value["schema"] != "issue120-native-result-v1" or value["attempt_identity"] != identity:
        raise ValueError("rtt_attempt")
    raw = value["result"]
    formats.fields(raw, ("schema", "clock_mhz", "clock_mhz_after", "channels", "nodes", "workers", "words"), reason="rtt_schema")
    if raw["schema"] != "issue199-raw-v2":
        raise ValueError("rtt_schema")
    for field in ("clock_mhz", "clock_mhz_after"):
        clocks = raw[field]
        if (type(clocks) is not list or len(clocks) != 2
                or any(type(x) is not int or not 0 < x < 1 << 32 for x in clocks)):
            raise ValueError("rtt_clock")
    _route(raw)
    data = raw["words"]
    if type(data) is not list or len(data) != 2:
        raise ValueError(INVENTORY_REASON)
    first, first_overhead = _raw_words(data[0], 0)
    _, second_overhead = _raw_words(data[1], 1)
    measured = first[WARMUP:]
    return {"schema": "issue199-interpretation-v1", "attempt": identity,
            "rtt_ticks": measured, "warmup_ticks": first[:WARMUP],
            "min_ticks": min(measured), "median_ticks": statistics.median(measured),
            "p95_ticks": sorted(measured)[math.ceil(0.95 * len(measured)) - 1],
            "max_ticks": max(measured), "sample_count": len(measured),
            "overhead_ticks": [first_overhead, second_overhead],
            "overhead_summary_ticks": [overhead_summary(values) for values in (first_overhead, second_overhead)],
            "one_way": None, "frequency_calibrated": False,
            "counter_domain": "aiclk-low32-software-wrap-v1",
            "api_aiclk_mhz": {"before": raw["clock_mhz"], "after": raw["clock_mhz_after"]},
            "time_conversion": None,
            "frequency_uncertainty": "unbounded between observations; no interval-bound in-run trace; ticks only",
            "eligible_for_admission": False,
            "scope": "raw-table interpretation only; live provenance, Watcher and health required"}


def overhead_summary(values):
    return {"min": min(values), "median": statistics.median(values), "max": max(values)}


def _matrix(value, columns, limit):
    return (type(value) is list and len(value) == 2
            and all(type(row) is list and len(row) == columns
                    and all(type(x) is int and 0 <= x < limit for x in row) for row in value))


def _route(raw):
    channels, nodes, workers = raw["channels"], raw["nodes"], raw["workers"]
    if type(channels) is not list or len(channels) != 2 or any(type(x) is not int or x not in (4, 5, 6, 7) for x in channels):
        raise ValueError(ROUTE_REASON)
    if not _matrix(nodes, 2, 256) or nodes[0] == nodes[1] or nodes[0][0] != nodes[1][0]:
        raise ValueError(ROUTE_REASON)
    if not _matrix(workers, 4, 32) or [w[:2] for w in workers] != [[0, 0], [1, 0]]:
        raise ValueError(ROUTE_REASON)


def request(identity, output, *, uid, gid):
    payload = base.request("B", identity, base.ASSETS, output, uid=uid, gid=gid)
    payload["Cmd"] = ["timeout", "--signal=KILL", "40s", "python3",
                      "/harness/enodia/tt/bench/issue199/runtime.py", identity]
    payload["Env"] += ["ISSUE199_ATTEMPT=" + identity]
    return payload


def plan(identity):
    base._identity(identity)
    return {"phase": PHASE, "attempt": identity, "execution_authorized": False,
            "deadlines": dict(base.DEADLINES), "request": request(identity, WORK / "runs" / identity, uid=1000, gid=1000),
            "raw_storage": "out/issue30/runs and out/issue30/observations; compile inputs under out/issue199",
            "samples": COUNT - WARMUP, "warmup": WARMUP,
            "owner_approval": "new exact phase/head/boot/receipt approval required"}


def validate_unit(unit):
    formats.fields(unit, ("date", "A", "B"), reason=UNIT_REASON)
    try:
        date = dt.date.fromisoformat(unit["date"])
    except (ValueError, TypeError) as exc:
        raise ValueError(UNIT_REASON) from exc
    if date.isoformat() != unit["date"] or date < dt.date(2026, 11, 29):
        raise ValueError(UNIT_REASON)
    for phase, prefix in (("A", "issue199-a-discovery-watcher-"), ("B", "issue199-b4-l0-watcher-")):
        if type(unit[phase]) is not str or not base._identity(unit[phase]).startswith(prefix):
            raise ValueError(UNIT_REASON)
    return unit


def approval_record(environment, receipt, head):
    unit = validate_unit(environment.get("owner_unit"))
    return {"schema": "issue199-owner-approval-v1", "phase": PHASE, "attempt": unit["B"],
            "head": head, "boot": environment["boot"], "owner_unit": unit,
            "environment_sha256": base.digest(json.dumps(environment, sort_keys=True).encode()),
            "receipt_sha256": base.digest(json.dumps(receipt, sort_keys=True).encode()),
            "owner_authorization": {"date": unit["date"], "invocations": 1, "test": SELECTOR,
                                    "watcher": "1", "cards": [list(c) for c in base.CARDS],
                                    "deadlines": dict(base.DEADLINES), "no_retry_or_reset": True}}


def authorize(approval, environment, receipt, head):
    """Pure phase gate; raw/live checks still precede mapping in capture_phase."""
    if not approval:
        raise ValueError("rtt_owner_approval_required")
    expected = approval_record(environment, receipt, head)
    if not formats.equal(approval, expected):
        raise ValueError("rtt_approval_binding")
    base._environment(environment, expected["attempt"], "B")
    if (receipt.get("schema") != "issue30-g0-v1" or receipt.get("all_passed") is not True
            or not formats.equal(receipt.get("current_wrapper_sources"), base.program_sources())):
        raise ValueError("rtt_receipt_binding")
    qualification = receipt.get(RECEIPT_FIELD)
    formats.fields(qualification, ("all_passed", "binary_sha256", "compile_proof_sha256"), reason="rtt_phase_not_qualified")
    if qualification["all_passed"] is not True or any(type(qualification[k]) is not str or not re.fullmatch(formats.SHA, qualification[k]) for k in ("binary_sha256", "compile_proof_sha256")):
        raise ValueError("rtt_phase_not_qualified")
    return expected["attempt"]


def _compile_qualification(receipt):
    raw = base._read(base.ROOT / COMPILE_PROOF, base.ROOT)
    expected = receipt[RECEIPT_FIELD]
    if base.digest(raw) != expected["compile_proof_sha256"]:
        raise ValueError("rtt_compile_binding")
    proof = formats.load(raw)
    if type(proof) is not dict or proof.get("binary_sha256") != expected["binary_sha256"]:
        raise ValueError("rtt_compile_binding")
    validate_compile_proof(proof)


def validate_compile_proof(proof):
    """Judge every field; hashes of compiler output stay observations of the sandbox."""
    _exact_fields(proof, COMPILE_PROOF_FIELDS, "rtt_compile_report")
    if (proof["schema"] != "issue199-board-free-compile-v1" or proof["scope"] != build_sources.COMPILE_SCOPE
            or any(proof[key] is not True for key in ("all_passed", "device_free", "inputs_unchanged"))
            or any(not _sha(proof[key]) for key in ("binary_sha256", "compiler_sha256"))):
        raise ValueError("rtt_compile_report")
    compile_inventory(proof)
    build_sources.validate_provenance(proof, base.ROOT)


def compile_environment(identity):
    """The environment the sandbox request sets; the image adds its own entries."""
    entries = base.request("B", identity, base.ASSETS, WORK / "unused", uid=1000, gid=1000)["Env"]
    settings = {name: value for name, _, value in (entry.partition("=") for entry in entries)}
    return settings | {"ISSUE199_COMPILE_ATTEMPT": identity}


def _validate_compile_environment(proof, rows):
    observed = rows[0]["normalized_request"]["environment"]
    required = compile_environment(proof.get("attempt"))
    if (type(observed) is not dict or any(type(value) is not str for value in observed.values())
            or any(observed.get(key) != value for key, value in required.items())
            or any(row["normalized_request"]["environment"] != observed for row in rows)):
        raise ValueError("rtt_compile_environment")


def compile_inventory(proof):
    rows, echo = _compile_rows(proof)
    for row in rows + echo:
        _compile_case_evidence(row)
    _validate_official_compile_rows(rows)
    _validate_dependencies(rows + echo)
    for row in echo:
        _compile_echo_identity(row, int(row["id"][-1]))
    _validate_compile_negative(proof, echo)
    source_rows = [*echo, proof["single_mutation"]]
    descriptor = _compile_manifest()["support_sha256"]["captured-rx/chlkc_descriptors.h"]
    if any(row["descriptor_sha256"] != descriptor for row in source_rows):
        raise ValueError("rtt_compile_descriptor_binding")
    _validate_compile_environment(proof, source_rows)
    _validate_host_compile(proof)


PINNED_BENCHMARK = "tests/tt_metal/tt_metal/perf_microbenchmark/"
# Headers the two fabric test kernels include from the pinned source tree.
PINNED_TEST_HEADERS = {
    SOURCE_PREFIX + PINNED_BENCHMARK + "common/kernel_utils.hpp":
        "e784e6dcb9f496745c9c732e5ae036edaa18b7dbb4a08054cebb207b02db4313",
    SOURCE_PREFIX + PINNED_BENCHMARK + "routing/kernels/tt_fabric_traffic_gen.hpp":
        "1d0ef9df8f7f7b56361ad5b980fc3880cd71c99e06b551351e83673d876fe0f3"}
TRISC_ENTRY = {"trisc0": "chlkc_unpack.cpp", "trisc1": "chlkc_math.cpp", "trisc2": "chlkc_pack.cpp"}
IMAGE_PREFIX = "/opt/"


def _generated_include(identity):
    return '#include "' + OFFLINE_INPUTS + identity + '/echo.cpp"\n'


def pinned_dependencies(manifest, identity):
    """Every file outside the container image that this compile row must have read."""
    directory = OFFLINE_INPUTS + identity + "/"
    support = manifest["support_sha256"]
    if identity.startswith("echo-"):
        source = base.ROOT / KERNEL
        return {directory + "chlkc_descriptors.h": support["captured-rx/chlkc_descriptors.h"],
                directory + "kernel_includes.hpp": base.digest(_generated_include(identity).encode()),
                directory + CLOCK_HEADER: base.digest(source.with_name(CLOCK_HEADER).read_bytes()),
                directory + "echo.cpp": base.digest(source.read_bytes())}
    case = next(case for case in manifest["cases"] if case["id"] == identity)
    entry = TRISC_ENTRY.get(case["processor"])
    names = ["chlkc_descriptors.h"] + (["kernel_includes.hpp"] if entry is None else [entry, "defines_generated.h"])
    result = {directory + name: support[identity + "/" + name] for name in names}
    result[SOURCE_PREFIX + case["kernel"]] = manifest["kernel_source_sha256"][case["kernel"]]
    return result | (PINNED_TEST_HEADERS if case["kernel"].startswith(PINNED_BENCHMARK) else {})


def _validate_dependencies(rows):
    """Derive what pinned inputs fix; image headers only have to agree between rows."""
    from enodia.tt.bench import issue30_runtime, issue196_compile

    manifest, image = _compile_manifest(), {}
    for row in rows:
        recorded = {entry["path"]: entry["sha256"] for entry in row["input_dependencies"]}
        pinned = {path: digest for path, digest in recorded.items() if not path.startswith(IMAGE_PREFIX)}
        processor = row.get("processor", "brisc")
        driver = str(issue30_runtime.IMAGE_ROOT / issue196_compile.driver({"processor": processor}))
        if pinned != pinned_dependencies(manifest, row["id"]) or driver not in recorded:
            raise ValueError("rtt_compile_pinned_dependency")
        for path in recorded.keys() - pinned.keys():
            if image.setdefault(path, recorded[path]) != recorded[path]:
                raise ValueError("rtt_compile_image_dependency")


COMPILE_PROOF_FIELDS = frozenset({
    "schema", "attempt", "device_free", "all_passed", "source_verification", "dependency_verification",
    "include_roots_closed", "inputs", "inputs_unchanged", "official_cases", "echo_cases", "single_mutation",
    "host_configure", "host_build", "compiler_sha256", "binary_sha256", "scope"})
HOST_STEP_FIELDS = frozenset({"argv", "exit", "stdout_sha256", "stderr_sha256"})
OFFICIAL_COMPILE_FIELDS = frozenset({
    "id", "kernel", "processor", "origin", "argv", "cwd", "exit",
    "stdout_sha256", "stderr_sha256", "object_sha256", "dependency_sha256",
    "input_dependencies"})
ECHO_COMPILE_FIELDS = frozenset({
    "id", "argv", "cwd", "exit", "stdout_sha256", "stderr_sha256",
    "object_sha256", "dependency_sha256", "input_dependencies", "kernel_sha256",
    "source", "clock_header_sha256", "descriptor_sha256", "normalized_request"})
NEGATIVE_COMPILE_FIELDS = frozenset({
    "id", "argv", "cwd", "exit", "stdout_sha256", "stderr_sha256",
    "input_dependencies", "kernel_sha256", "source", "clock_header_sha256",
    "descriptor_sha256", "normalized_request", "missing_api_control", "comparison"})
REQUEST_FIELDS = frozenset({
    "argv", "cwd", "environment", "source", "generated_include",
    "clock_header_sha256", "descriptor_sha256"})


def _exact_fields(value, expected, reason):
    if type(value) is not dict or set(value) != expected:
        raise ValueError(reason)


def _compile_rows(proof):
    from enodia.tt.bench.issue196_compile import EXPECTED_IDS

    rows = proof.get("official_cases", [])
    echo = proof.get("echo_cases", [])
    valid = (type(rows) is list and len(rows) == 24
             and type(echo) is list and len(echo) == 2
             and all(type(row) is dict and type(row.get("id")) is str for row in rows + echo)
             and {row["id"] for row in rows} == EXPECTED_IDS
             and {row["id"] for row in echo} == {"echo-role-0", "echo-role-1"}
             and all(type(row.get("exit")) is int and row["exit"] == 0 for row in rows + echo))
    if not valid:
        raise ValueError("rtt_compile_inventory")
    for row in rows:
        _exact_fields(row, OFFICIAL_COMPILE_FIELDS, "rtt_compile_inventory")
    for row in echo:
        _exact_fields(row, ECHO_COMPILE_FIELDS, "rtt_compile_inventory")
    _exact_fields(proof.get("single_mutation"), NEGATIVE_COMPILE_FIELDS, "rtt_compile_inventory")
    return rows, echo


def _validate_official_compile_rows(rows):
    manifest = _official_compile_identities()
    for row in rows:
        expected = manifest[row["id"]]
        _validate_compile_case(row, expected, "rtt_compile_case_identity")


def _validate_compile_case(row, case, reason):
    expected = build_sources.compile_argv(
        _compile_manifest(), case, Path("/capture/runtime"), Path(OFFLINE_INPUTS))
    expected_cwd = OFFLINE_INPUTS + case["id"] + "/" + case["processor"]
    if (any(row.get(field) != case[field] for field in ("kernel", "processor", "origin"))
            or row.get("argv") != expected or row.get("cwd") != expected_cwd):
        raise ValueError(reason)


def _validate_compile_negative(proof, echo):
    negative = proof.get("single_mutation", {})
    valid = (type(negative) is dict and negative.get("id") == "echo-missing-api"
             and type(negative.get("exit")) is int and negative["exit"] != 0
             and negative.get("missing_api_control") is True)
    if not valid:
        raise ValueError("rtt_compile_control")
    _compile_case_evidence(negative, success=False)
    _compile_echo_identity(negative, 0)
    positive = next(row for row in echo if row["id"] == "echo-role-0")
    control = build_sources.compiler_control(positive.get("normalized_request"), negative.get("normalized_request"))
    if not formats.equal(negative.get("comparison"), control):
        raise ValueError("rtt_compile_control")


def _validate_host_compile(proof):
    for role in ("host_configure", "host_build"):
        row = proof.get(role, {})
        _exact_fields(row, HOST_STEP_FIELDS, "rtt_host_compile")
        if not formats.equal(row["exit"], 0):
            raise ValueError("rtt_host_compile")
        _compile_streams(row)
        if not formats.equal(row["argv"], list(build_sources.HOST_COMMANDS[role])):
            raise ValueError("rtt_host_compile_role")


def _compile_manifest():
    from enodia.tt.bench import issue196_compile

    manifest = formats.load(issue196_compile.MANIFEST.read_bytes())
    issue196_compile.validate_manifest(manifest)
    return manifest


def _official_compile_identities():
    return {case["id"]: case for case in _compile_manifest()["cases"]}


def _compile_echo_identity(row, role):
    if row.get("id") == "echo-missing-api":
        case = build_sources.echo_case(_compile_manifest(), 0) | {"id": "echo-missing-api"}
    elif row.get("id") == "echo-role-" + str(role):
        case = build_sources.echo_case(_compile_manifest(), role)
    else:
        raise ValueError("rtt_compile_role")
    expected = build_sources.compile_argv(
        _compile_manifest(), case, Path("/capture/runtime"), Path(OFFLINE_INPUTS))
    role_arguments = [arg for arg in row.get("argv", [])
                      if arg.startswith(("-DKERNEL_COMPILE_TIME_ARGS", "-UKERNEL_COMPILE_TIME_ARGS"))
                      or arg in ("-D", "-U", "KERNEL_COMPILE_TIME_ARGS=0", "KERNEL_COMPILE_TIME_ARGS=1")]
    expected_role = "-DKERNEL_COMPILE_TIME_ARGS=" + str(role if row.get("id") != "echo-missing-api" else 0)
    if role_arguments != [expected_role]:
        raise ValueError("rtt_compile_role")
    if row.get("argv") != expected:
        raise ValueError("rtt_compile_argv_binding")
    request = row.get("normalized_request")
    normalized = build_sources.normalized_compile_argv(expected, row["id"])
    expected_include = _generated_include(row["id"])
    if (type(request) is not dict or set(request) != REQUEST_FIELDS
            or request.get("argv") != normalized
            or request.get("cwd") != "{case}/brisc"
            or request.get("generated_include") != expected_include
            or row.get("cwd") != OFFLINE_INPUTS + row["id"] + "/brisc"):
        raise ValueError("rtt_compile_argv_binding")
    _validate_echo_bytes(row, row.get("id") == "echo-missing-api")


def _sha(value):
    return type(value) is str and re.fullmatch(formats.SHA, value) is not None


def _validate_echo_bytes(row, negative):
    source_path = base.ROOT / KERNEL
    source = source_path.read_bytes()
    if negative:
        source = source.replace(b"fabric_set_unicast_route<false>", b"issue199_missing_api<false>")
    if (row.get("source") != source.decode()
            or row.get("kernel_sha256") != base.digest(source)
            or row.get("clock_header_sha256") != base.digest((source_path.with_name(CLOCK_HEADER)).read_bytes())
            or any(row["normalized_request"].get(key) != row[key]
                   for key in ("source", "clock_header_sha256", "descriptor_sha256"))):
        raise ValueError("rtt_compile_source_binding")
    if not _sha(row.get("descriptor_sha256")):
        raise ValueError("rtt_compile_descriptor_binding")


def _compile_streams(row):
    argv = row.get("argv")
    if (type(argv) is not list or not argv
            or any(type(x) is not str or not x for x in argv)
            or any(not _sha(row.get(key)) for key in ("stdout_sha256", "stderr_sha256"))):
        raise ValueError("rtt_compile_case_evidence")


def _compile_case_evidence(row, *, success=True):
    from enodia.tt.bench.issue196_compile import COMPILER
    _compile_streams(row)
    argv = row["argv"]
    if (argv[0] != COMPILER or "-c" not in argv
            or any(flag not in argv or argv.index(flag) + 1 >= len(argv) for flag in ("-o", "-MF"))):
        raise ValueError("rtt_compile_case_evidence")
    if not success:
        if row.get("input_dependencies") != []:
            raise ValueError("rtt_compile_case_evidence")
        return
    dependencies = row.get("input_dependencies")
    if (any(not _sha(row.get(key)) for key in ("object_sha256", "dependency_sha256"))
            or type(dependencies) is not list or not dependencies
            or any(type(entry) is not dict or set(entry) != {"path", "sha256"}
                   or not _sha(entry.get("sha256")) for entry in dependencies)
            or len({entry["path"] for entry in dependencies}) != len(dependencies)):
        raise ValueError("rtt_compile_case_evidence")
    for entry in dependencies:
        build_sources.require_dependency_path(entry["path"])


ANSI_SEQUENCE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def native_stop_reason(exit_code, stdout, stderr):
    """Classify native failures without changing or discarding their raw streams.

    The pinned logger colours the level field on a terminal or in CI, so terminal
    sequences are removed from the compared text only.
    """
    if type(exit_code) is int and exit_code != 0:
        return "native_exit"
    def text_value(stream):
        if type(stream) is bytes:
            stream = stream.decode("utf-8", "replace")
        return ANSI_SEQUENCE.sub("", stream) if type(stream) is str else ""

    stdout_text, stderr_text = text_value(stdout), text_value(stderr)
    text = stdout_text + "\n" + stderr_text
    stdout_native_text = "\n".join(
        line for line in stdout_text.splitlines()
        if not re.search(r"\|\s*critical\s*\|", line, re.IGNORECASE))
    heartbeat_text = stdout_native_text + "\n" + stderr_text
    if (re.search(r"timed out while waiting for active ethernet core\b.*?to become active again", heartbeat_text,
                  re.IGNORECASE | re.DOTALL)
            or re.search(r"ethernet[- ]core.{0,160}heartbeat.{0,160}timeout|heartbeat.{0,160}ethernet[- ]core.{0,160}timeout",
                         heartbeat_text, re.IGNORECASE | re.DOTALL)):
        return "native_ethernet_heartbeat_timeout"
    if (re.search(r"\|\s*critical\s*\|", text, re.IGNORECASE)
            or re.search(r"critical native diagnostic", text, re.IGNORECASE)):
        return "teardown_critical"
    return None


def require_native_stop(exit_code, stdout, stderr):
    reason = native_stop_reason(exit_code, stdout, stderr)
    if reason is not None:
        raise ValueError("rtt_native_stop_" + reason)


def postflight_observation(exit_code, stdout, stderr, observer):
    """Check retained native evidence before invoking any board observer."""
    require_native_stop(exit_code, stdout, stderr)
    return observer()


def native_inventory(execution, identity):
    prefix = f"native-{identity}/result/"
    names = [entry["path"] for entry in execution["artifacts"] if entry["path"].startswith("native-")]
    if names != [prefix + "result.json"]:
        raise ValueError("rtt_native_inventory")


def generated_inventory(execution, output):
    present = {entry["path"] for entry in execution["artifacts"] if entry["bytes"] > 0}
    kernels = {name for name in present if name.startswith("cache/") and "/kernels/" in name}
    objects = {name for name in kernels if name.endswith(".o")}
    config = {"runtime/generated/fabric/physical_chip_mesh_coordinate_mapping_1_of_1.yaml",
              "runtime/generated/fabric/asic_to_fabric_node_mapping_rank_1_of_1.yaml"}
    roles = {
        "arguments": any(name.endswith("/kernel_args.csv") for name in kernels),
        "generated_input": any(name.endswith("/kernel_includes.hpp") for name in kernels),
        "object": bool(objects),
        "dependency": bool(objects) and all(name + ".dephash" in present for name in objects),
        "configuration": config <= present,
        "layout": "runtime-layout.json" in present}
    for role, complete in roles.items():
        if not complete:
            raise ValueError("rtt_generated_" + role)
    _echo_build_identities(execution, output, present)


def _echo_csv_identity(line, name):
    tokens = [token.strip() for token in line.split(",")]
    build = re.fullmatch(r"/capture/(cache/[^/]+/kernels/echo/(\d+)/brisc)/", tokens[0], re.ASCII)
    if not build:
        if _mentions_echo_role(tokens):
            raise ValueError("rtt_generated_echo_identity")
        return None
    directory, key = build.groups()
    definitions = [token for token in tokens[1:] if token.startswith("FULL_KERNEL_NAME")]
    arguments = [token for token in tokens[1:] if token.startswith("ARGS")]
    expected_values = (f'FULL_KERNEL_NAME="echo/{key}/"',
                       f'FULL_KERNEL_NAME="\\"echo/{key}/\\""')
    if (name != directory.split("/echo/", 1)[0] + "/kernel_args.csv"
            or definitions not in ([expected_values[0]], [expected_values[1]])
            or len(arguments) != 1 or arguments[0] not in ("ARGS=0", "ARGS=1")
            or any(re.match(r"(?:FULL_KERNEL_NAME|ARGS)[^=]*=", token)
                   and token not in definitions + arguments for token in tokens[1:])
            or any(re.fullmatch(r"\d+", token, re.ASCII) for token in tokens[1:])):
        raise ValueError("rtt_generated_echo_identity")
    return int(arguments[0][-1]), directory


def _mentions_echo_role(tokens):
    if tokens and "/kernels/echo/" in tokens[0]:
        return True
    for index, token in enumerate(tokens):
        if token.startswith("FULL_KERNEL_NAME"):
            nearby = [token.partition("=")[2], *tokens[index + 1:index + 3]]
            if any("echo/" in value.replace('"', '').replace("\\", "") for value in nearby):
                return True
    return False


def _verify_echo_build(directory, execution, output, present):
    include = directory.removesuffix("/brisc") + "/kernel_includes.hpp"
    obj = directory + "/brisck.o"
    for artifact, label in ((include, "generated_input"), (obj, "object"), (obj + ".dephash", "dependency")):
        if artifact not in present:
            raise ValueError("rtt_generated_" + label)
    source = base._captured(output, execution, include).decode("utf-8")
    if source.strip() != '#include "/harness/' + KERNEL + '"':
        raise ValueError("rtt_generated_echo_identity")


def _echo_build_identities(execution, output, present):
    identities = {}
    csvs = sorted(name for name in present if name.startswith("cache/") and name.endswith("/kernels/kernel_args.csv"))
    for name in csvs:
        text = base._captured(output, execution, name).decode("utf-8")
        for line in text.splitlines():
            identity = _echo_csv_identity(line, name)
            if identity is None:
                continue
            role, directory = identity
            _verify_echo_build(directory, execution, output, present)
            if role in identities or directory in identities.values():
                raise ValueError("rtt_generated_echo_identity")
            identities[role] = directory
    if set(identities) != {0, 1}:
        raise ValueError("rtt_generated_echo_identity")


def capture_phase(identity):
    output, inputs = base._slots(identity, True)
    # All inherited raw freshness, fresh A, boot, loaded KMD and source gates.
    environment, receipt = base._authorize_environment("B", identity, inputs)
    authorize(base._load(inputs / "approval.json"), environment, receipt, base._git(base.ROOT, "rev-parse", "HEAD"))
    _compile_qualification(receipt)
    base._binary_binding(base.ASSETS, receipt)
    binary = base._read(base.ASSETS / BINARY, base.ASSETS)
    if base.digest(binary) != receipt[RECEIPT_FIELD]["binary_sha256"]:
        raise ValueError("rtt_binary_binding")
    # No device path is resolved until every approval/provenance check above.
    nodes = base._approved_nodes(environment)
    payload = request(identity, output, uid=os.getuid(), gid=os.getgid())
    host = payload["HostConfig"]
    host["Devices"] = [{"PathOnHost": n, "PathInContainer": n, "CgroupPermissions": "rw"} for n in nodes]
    host["MaskedPaths"] = [p for p in base.MASKS if p not in ("/sys", "/proc/bus", "/proc/driver")]
    host["Binds"] += ["/dev/hugepages-1G:/dev/hugepages-1G:rw"]
    host["Ulimits"] = [{"Name": "memlock", "Soft": -1, "Hard": -1}]
    payload["Env"] += ["TT_VISIBLE_DEVICES=" + ",".join(c[1] for c in base.CARDS)]
    state = base.capture("B", identity, base.ASSETS, output, approved_payload=payload,
                         observations=environment, binary_name=BINARY)
    if (type(state) is not dict
            or not {"exit", "terminated", "containers_clean"} <= set(state)):
        raise ValueError("rtt_capture_state")
    if (state.get("error_type") or not state["terminated"]
            or not state["containers_clean"]):
        raise ValueError("rtt_capture_stop")
    stdout = base._read(output / base.STDOUT_FILE, output)
    stderr = base._read(output / base.STDERR_FILE, output)
    require_native_stop(state["exit"], stdout, stderr)
    return 2  # Capture alone is never success.


def judge_phase(identity):
    output, inputs = base._slots(identity, True)
    receipt = base._load(base.CURRENT_RECEIPT, base.ROOT)
    before = base._load(inputs / "before.json")
    authorize(base._load(inputs / "approval.json"), before, receipt, base._git(base.ROOT, "rev-parse", "HEAD"))
    _compile_qualification(receipt)
    review = base._load(inputs / "review.json")
    formats.review(review)
    execution = formats.load(base._verified(output / "execution.json", output, {"sha256": review["execution_sha256"]}))
    formats.execution(execution, rtt_identity=identity)
    if (execution["attempt"] != identity or review["attempt"] != identity
            or execution.get("create_status") != "identified"
            or execution["schema"] != "issue30-execution-v1" or review["schema"] != "issue30-review-v1"
            or execution["device_free"] is not False or execution["image"] != base.IMAGE
            or execution["binary_sha256"] != receipt[RECEIPT_FIELD]["binary_sha256"]):
        raise ValueError("rtt_execution_binding")
    expected = request(identity, output, uid=1000, gid=1000)
    if (not formats.equal(execution["argv"], expected["Cmd"])
            or not formats.equal(execution["environment"], expected["Env"] + ["TT_VISIBLE_DEVICES=" + ",".join(c[1] for c in base.CARDS)])):
        raise ValueError("rtt_execution_binding")
    stdout = base._captured(output, execution, base.STDOUT_FILE)
    stderr = base._captured(output, execution, base.STDERR_FILE)
    require_native_stop(execution["exit"], stdout, stderr)
    base._container_observations(output, execution)
    for entry in execution["artifacts"]:
        base._captured(output, execution, entry["path"])
    generated_inventory(execution, output)
    first, after = base._observations(inputs, review)
    if not formats.equal(first, before) or not formats.equal(formats.load(base._captured(output, execution, "observations-before.json")), before):
        raise ValueError("rtt_observation_binding")
    execution["watcher_clean"] = base._watcher_review("B", output, execution, review)
    base._execution(execution, "B")
    base._post(before, after, identity, "B")
    xml = base._captured(output, execution, "native/gtest.xml")
    formats.xml(xml, SELECTOR)
    discovery = base._bound_discovery(inputs)
    uids = base._discovery_uids(before, discovery)
    base._transfer_binding(before, discovery, stdout, uids)
    base._transfer_binding(before, discovery, stderr, uids)
    base._packet_observation(before, stdout, stderr, selector=SELECTOR)
    base.admission.check_reported_versions(base.admission.observe_firmware(stdout + b"\n" + stderr))
    clock = base._capture_clock(output, execution)
    base.evidence.summary_clocks(clock, before, after)
    initial = base._raw_series(before, "B", "before", inputs)
    final = base._raw_series(after, "B", "after", inputs)
    base.evidence.bracket(initial, final, xml, execution, clock)
    aout, ain = base._slots(before["owner_unit"]["A"], True)
    _, areview = base._review("A", before["owner_unit"]["A"], aout, ain)
    abefore, aafter = base._observations(ain, areview)
    base.evidence.ordered(base._raw_series(abefore, "A", "before", ain), base._raw_series(aafter, "A", "after", ain), initial, final)
    native_inventory(execution, identity)
    raw = base._captured(output, execution, f"native-{identity}/result/result.json")
    result = validate_result(formats.load(raw), identity)
    result |= {"phase": PHASE, "live_evidence_validated": True, "eligible_for_admission": False,
               "raw_result_sha256": base.digest(raw), "execution_sha256": review["execution_sha256"],
               "scope": "finite worker enqueue-to-validated-echo RTT only; no one-way or host visibility"}
    base.publish(output / RESULT_FILE, result)
    return 0


def interpret(identity):
    output, _ = base._slots(base._identity(identity), True)
    path = output / f"native-{identity}/result/result.json"
    return validate_result(formats.load(base._read(path, output, limit=64 * 1024)), identity)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "interpret", "capture", "judge"))
    parser.add_argument("--attempt", required=True)
    args = parser.parse_args()
    identity = base._identity(args.attempt)
    if args.action in ("capture", "judge"):
        return capture_phase(identity) if args.action == "capture" else judge_phase(identity)
    result = plan(identity) if args.action == "plan" else interpret(identity)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
