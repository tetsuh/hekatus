"""Issue #218 board-free teardown and qualification controls."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from enodia.tt.bench import issue199 as rtt
from enodia.tt.bench import issue199_sources as sources
from tests.test_issue199_fix import compile_report
from tools import check_issue199_controls as controls

ROOT = Path(__file__).resolve().parents[1]
RUN_RESULT = ROOT / "docs/measurements/2026-11-29-issue207-a-b4-l0/run-result.json"


def recorded_failure():
    record = json.loads(RUN_RESULT.read_bytes())
    phase = record["phases"]["B"]
    return (phase["execution"], "\n".join(phase["critical_inspection"]).encode(),
            phase["stderr_inspection"].encode())


def test_recorded_native_failure_stops_before_postflight():
    execution, stdout, stderr = recorded_failure()
    assert rtt.native_stop_reason(execution["exit"], stdout, stderr) == "native_exit"
    assert rtt.native_stop_reason(0, stdout, stderr) == "native_ethernet_heartbeat_timeout"


def test_native_stop_classifier_has_clean_positive_and_one_factor_critical_negative():
    assert rtt.native_stop_reason(0, b"[  PASSED  ] 1 test.\n", b"") is None
    _, stdout, stderr = recorded_failure()
    mutated = stderr.replace(b"Timed out while waiting", b"Completed while waiting", 1)
    assert mutated != stderr
    assert rtt.native_stop_reason(0, stdout, mutated) == "teardown_critical"
    with pytest.raises(ValueError, match="^rtt_native_stop_teardown_critical$"):
        rtt.require_native_stop(0, stdout, mutated)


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
    negative["HostConfig"]["unowned"] = "{attempt}"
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


def test_official_compile_row_identity_is_bound_to_manifest():
    proof = compile_report("test")
    rtt.compile_inventory(proof)
    bad = copy.deepcopy(proof)
    row = bad["official_cases"][0]
    row["processor"] = "brisc" if row["processor"] == "ncrisc" else "ncrisc"
    with pytest.raises(ValueError, match="^rtt_compile_case_identity$"):
        rtt.compile_inventory(bad)


def test_bare_echo_role_definition_cannot_escape_role_scan():
    line = 'FULL_KERNEL_NAME="echo/123/", ARGS=0'
    with pytest.raises(ValueError, match="^rtt_generated_echo_identity$"):
        rtt._echo_csv_identity(line, "cache/build/kernels/kernel_args.csv")


def test_host_follows_finish_before_result_read():
    source = (ROOT / "enodia/tt/bench/issue199/host.cpp").read_text()
    assert source.index("compile_then_launch(") < source.index("ReadFromDeviceL1(")
    assert source.count("WaitForSingleProgramDone") >= 1
