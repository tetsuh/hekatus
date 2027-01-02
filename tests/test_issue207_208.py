"""Board-free clock and evidence guards; positives precede one-factor negatives."""
import hashlib
import json
import subprocess
from copy import deepcopy

import pytest

from enodia.tt.bench import issue199 as rtt
from enodia.tt.bench import issue199_sources as sources
from tests.test_issue199 import phase_chain, rebind_phase, record
from tests.test_issue199_fix import compile_report, source_fixture, tree_bytes
from tools import check_issue199_controls as controls
from tools import prepare_issue199 as launcher


def test_api_clock_is_observation_not_idle_or_calibration():
    raw = record()
    raw["result"] |= {"schema": "issue199-raw-v2", "clock_mhz": [1350, 1025],
                       "clock_mhz_after": [1025, 1343]}
    observed = rtt.validate_result(raw, "issue199-test")
    assert observed["api_aiclk_mhz"] == {"before": [1350, 1025], "after": [1025, 1343]}
    assert observed["rtt_ticks"] == [50] * 16
    assert observed["time_conversion"] is None
    assert observed["frequency_calibrated"] is False
    for bad in (0, -1, True, 1350.0, "1350"):
        negative = deepcopy(raw)
        negative["result"]["clock_mhz"][0] = bad
        with pytest.raises(ValueError, match="^rtt_clock$"):
            rtt.validate_result(negative, "issue199-test")


def test_low32_clock_real_header_wrap(tmp_path):
    header = rtt.base.ROOT / "enodia/tt/bench/issue199/clock.hpp"
    code = tmp_path / "clock.cpp"
    code.write_text('#include ' + json.dumps(str(header)) + r'''
int main() {
    issue199::Clock clock;
    clock.initialize(0xfffffff0u);
    if (clock.extend(0xfffffff8u) != 0xfffffff8ULL) return 1;
    const auto start = clock.extended;
    if (clock.extend(0x00000008u) - start != 16) return 2;
    if (clock.extend(0x00000010u) != 0x100000010ULL) return 3;
    if (clock.ambiguous) return 4;
    clock.extend(0x80000010u);
    return clock.ambiguous ? 0 : 5;
}
''')
    binary = tmp_path / "clock"
    subprocess.run(["c++", "-std=c++17", str(code), "-o", str(binary)], check=True, capture_output=True)
    subprocess.run([str(binary)], check=True)
    echo = header.with_name("echo.cpp").read_text()
    assert "get_timestamp()" not in echo
    assert "get_timestamp_32b()" in echo
    assert "clock.ambiguous" in echo


def test_requests_own_masks_and_environment(tmp_path):
    first = rtt.request("first", tmp_path / "first", uid=1000, gid=1000)
    second = rtt.request("second", tmp_path / "second", uid=1000, gid=1000)
    original = deepcopy(second)
    first["HostConfig"]["MaskedPaths"].append("/only-first")
    first["Env"].append("ONLY_FIRST=1")
    assert second == original
    assert "/only-first" not in rtt.base.MASKS


def test_full_normalized_request_comparison(tmp_path):
    first = rtt.request("first", tmp_path / "first", uid=1000, gid=1000)
    second = rtt.request("second", tmp_path / "second", uid=1000, gid=1000)
    positive = controls.normalize_request(first, "first", tmp_path / "first")
    negative = controls.normalize_request(second, "second", tmp_path / "second")
    assert positive == negative
    second["HostConfig"]["MaskedPaths"].append(controls.LIBRARY)
    negative = controls.normalize_request(second, "second", tmp_path / "second")
    assert controls.request_differences(positive, negative) == ["/HostConfig/MaskedPaths/13"]
    second["Env"].append("LEAK=1")
    negative = controls.normalize_request(second, "second", tmp_path / "second")
    assert controls.request_differences(positive, negative) == ["/Env/9", "/HostConfig/MaskedPaths/13"]


def test_control_normalization_only_rewrites_the_profile_attempt_slot(tmp_path):
    payload = rtt.base.request("B", "compile-positive", tmp_path / "assets", tmp_path / "positive", uid=1000, gid=1000)
    payload["Cmd"] = ["python3", "/harness/tools/check_issue199.py"]
    payload["Env"] += ["ISSUE199_COMPILE_ATTEMPT=compile-positive", "ISSUE199_ATTEMPT=compile-positive"]
    normalized = controls.normalize_request(payload, "compile-positive", tmp_path / "positive")
    assert "ISSUE199_COMPILE_ATTEMPT={attempt}" in normalized["Env"]
    assert "ISSUE199_ATTEMPT=compile-positive" in normalized["Env"]


def test_snapshot_request_normalization_does_not_hide_an_extra_mount(tmp_path):
    identity = "compile-positive"
    output = tmp_path / identity
    original = rtt.base.request("B", identity, tmp_path / "assets", output, uid=1000, gid=1000)
    original["Cmd"] = ["python3", "/harness/tools/check_issue199.py"]
    original["Env"].append("ISSUE199_COMPILE_ATTEMPT=" + identity)
    original["HostConfig"]["Binds"] = [f"{output}:/capture:rw",
        f"{output}-inputs/source:/source:ro", f"{output}-inputs/harness:/harness:ro",
        f"{output}-inputs/deps:/deps:ro", f"{output}/source-inventory:/capture/source-inventory:ro"]
    negative_output = tmp_path / "compile-negative"
    payload, factor = controls._build_control_request(original, identity, "compile-negative",
        negative_output, "source", tmp_path / "changed-source")
    positive = controls.normalize_request(original, identity, output)
    negative = controls.normalize_request(payload, "compile-negative", negative_output)
    expected = deepcopy(positive)
    expected["HostConfig"]["Binds"][1] = f"{tmp_path}/changed-source:/source:ro"
    assert controls.comparison(positive, negative, factor, expected)["differences"] == ["/HostConfig/Binds/1"]
    payload["HostConfig"]["Binds"][2] = f"{tmp_path}/foreign-harness:/harness:ro"
    negative = controls.normalize_request(payload, "compile-negative", negative_output)
    with pytest.raises(ValueError, match="^rtt_control_not_single_mutation$"):
        controls.comparison(positive, negative, factor, expected)


@pytest.mark.parametrize("factor", ["generic-init", "missing-role", "wrong-key", "wrong-include"])
def test_generic_initialization_is_not_echo_evidence(tmp_path, monkeypatch, factor):
    identity, output, inputs, _ = phase_chain(tmp_path, monkeypatch)
    assert rtt.judge_phase(identity) == 0
    (output / rtt.RESULT_FILE).unlink()
    args = output / "cache/build/kernels/kernel_args.csv"
    if factor == "generic-init":
        # One semantic factor: only initialization, not echo, build identities.
        for path in list((output / "cache").rglob("*")):
            if path.is_file() and path.suffix in (".csv", ".hpp"):
                path.write_bytes(path.read_bytes().replace(b"echo", b"init"))
        (output / "cache/build/kernels/echo").rename(output / "cache/build/kernels/init")
    elif factor == "missing-role":
        args.write_bytes(args.read_bytes().splitlines(keepends=True)[0])
    elif factor == "wrong-key":
        args.write_bytes(args.read_bytes().replace(b'echo/100/', b'echo/999/', 1))
    else:
        include = output / "cache/build/kernels/echo/100/kernel_includes.hpp"
        include.write_bytes(b'#include "/source/initialization.cpp"\n')
    rebind_phase(output, inputs)
    with pytest.raises(ValueError, match="^rtt_generated_echo_identity$"):
        rtt.judge_phase(identity)


@pytest.mark.parametrize("group", ["official_cases", "echo_cases"])
def test_compile_id_exit_only_refuses_for_launcher_and_receipt(tmp_path, group):
    proof = compile_report("test")
    (tmp_path / "host").mkdir()
    (tmp_path / "host/issue199_rtt").write_bytes(b"binary")
    state = {"Status": "exited", "Running": False, "ExitCode": 0}
    path = tmp_path / "compile-report.json"
    path.write_text(json.dumps(proof))
    rtt.compile_inventory(proof)
    assert launcher.validate_completion(state, 0, tmp_path, "test") == 0
    proof[group][0] = {"id": proof[group][0]["id"], "exit": 0}
    path.write_text(json.dumps(proof))
    for check in (lambda: rtt.compile_inventory(proof),
                  lambda: launcher.validate_completion(state, 0, tmp_path, "test")):
        with pytest.raises(ValueError, match="^rtt_compile_inventory$"):
            check()


@pytest.mark.parametrize("extra", [".git/config", "unused-gitlink/shadow.hpp"])
def test_snapshot_closure_has_no_checkout_exclusions(tmp_path, monkeypatch, extra):
    _, metal, umd, inventory = source_fixture(tmp_path, monkeypatch)
    raw = (inventory / "metal.tree").read_bytes() + b"160000 commit " + b"a" * 40 + b"\tunused-gitlink\0"
    (inventory / "metal.tree").write_bytes(raw)
    monkeypatch.setitem(sources.PINS, "metal", ("1" * 40, hashlib.sha256(raw).hexdigest()))
    sources.verify_snapshot(metal, umd, inventory)
    path = metal / extra
    path.parent.mkdir(parents=True)
    path.write_bytes(b"// unverified content\n")
    sources.verify_inventory(metal, umd, inventory)  # Checkout exclusion is intentional.
    with pytest.raises(ValueError, match="^rtt_source_extra$"):
        sources.verify_snapshot(metal, umd, inventory)


def test_explicit_umd_graft_is_separately_verified(tmp_path, monkeypatch):
    metal, inventory = tmp_path / "metal", tmp_path / "inventory"
    umd = metal / "tt_metal/third_party/umd"
    umd.mkdir(parents=True); inventory.mkdir()
    (metal / "metal.h").write_bytes(b"metal")
    (umd / "umd.h").write_bytes(b"umd")
    trees = {"metal": tree_bytes("metal.h", b"metal") + b"160000 commit " + b"a" * 40 + b"\ttt_metal/third_party/umd\0",
             "umd": tree_bytes("umd.h", b"umd")}
    monkeypatch.setattr(sources, "PINS", {role: ("a" * 40, hashlib.sha256(raw).hexdigest()) for role, raw in trees.items()})
    for role, raw in trees.items():
        (inventory / (role + ".tree")).write_bytes(raw)
    sources.verify_snapshot(metal, umd, inventory)
    (umd / ".git").write_bytes(b"unverified")
    with pytest.raises(ValueError, match="^rtt_source_extra$"):
        sources.verify_snapshot(metal, umd, inventory)


@pytest.mark.parametrize("field", ["argv", "stdout_sha256", "stderr_sha256", "object_sha256",
                                   "dependency_sha256", "input_dependencies"])
def test_compile_each_evidence_field_is_mandatory(field):
    good = compile_report("test")
    rtt.compile_inventory(good)
    bad = deepcopy(good)
    del bad["echo_cases"][0][field]
    with pytest.raises(ValueError, match="^rtt_compile_inventory$"):
        rtt.compile_inventory(bad)


def test_echo_build_keys_remain_ascii_only():
    name = "cache/build/kernels/kernel_args.csv"
    line = '/capture/cache/build/kernels/echo/123/brisc/, FULL_KERNEL_NAME="echo/123/", ARGS=0'
    assert rtt._echo_csv_identity(line, name) == (0, "cache/build/kernels/echo/123/brisc")
    # A non-ASCII decimal key is a malformed named echo identity.
    malformed = line.replace("123", "\u0661\u0662\u0663")
    with pytest.raises(ValueError, match="^rtt_generated_echo_identity$"):
        rtt._echo_csv_identity(malformed, name)
    extra_field = line + ", 3"
    with pytest.raises(ValueError, match="^rtt_generated_echo_identity$"):
        rtt._echo_csv_identity(extra_field, name)


def test_compiler_control_refuses_second_request_factor():
    good = compile_report("test")
    rtt.compile_inventory(good)
    changed = deepcopy(good)
    changed["single_mutation"]["normalized_request"]["environment"]["LEAK"] = "1"
    with pytest.raises(ValueError, match="^rtt_compile_control$"):
        rtt.compile_inventory(changed)


def test_clock_legacy_and_ambiguity_refuse():
    good = record()
    rtt.validate_result(good, "issue199-test")
    old = deepcopy(good)
    old["result"]["schema"] = "issue199-raw-v1"
    with pytest.raises(ValueError, match="^rtt_schema$"):
        rtt.validate_result(old, "issue199-test")
    ambiguous = deepcopy(good)
    ambiguous["result"]["words"][0][3] = 6
    with pytest.raises(ValueError, match="^rtt_status$"):
        rtt.validate_result(ambiguous, "issue199-test")


@pytest.mark.parametrize("first,second", [(True, 1), (1, 1.0)])
def test_final_control_metadata_is_type_sensitive(first, second):
    proof = json.loads((rtt.base.ROOT / "docs/measurements/issue199/compile-proof-v13.json").read_bytes())
    positive = deepcopy(proof["echo_cases"][0]["normalized_request"])
    negative = deepcopy(proof["single_mutation"]["normalized_request"])
    positive["environment"]["PROBE"] = first
    negative["environment"]["PROBE"] = first
    sources.compiler_control(positive, negative)
    negative["environment"]["PROBE"] = second
    with pytest.raises(ValueError, match="^rtt_compile_control$"):
        sources.compiler_control(positive, negative)


def test_final_snapshot_walk_error_refuses(tmp_path, monkeypatch):
    _, metal, umd, inventory = source_fixture(tmp_path, monkeypatch)
    actual = sources.os.walk
    denied = False
    def walk(root, **kwargs):
        if denied and root == metal:
            if kwargs.get("onerror"):
                kwargs["onerror"](PermissionError("synthetic traversal denial"))
            return iter(())
        return actual(root, **kwargs)
    monkeypatch.setattr(sources.os, "walk", walk)
    sources.verify_snapshot(metal, umd, inventory)
    denied = True
    with pytest.raises(ValueError, match="^rtt_source_walk$"):
        sources.verify_snapshot(metal, umd, inventory)


def test_final_snapshot_unlistable_directory_refuses(tmp_path, monkeypatch):
    import os
    if os.geteuid() == 0:
        pytest.skip("permission denial requires non-root; injected walk-error case remains mandatory")
    _, metal, umd, inventory = source_fixture(tmp_path, monkeypatch)
    directory = metal / "lookup-only"
    directory.mkdir()
    (directory / "known.h").write_bytes(b"known")
    raw = (inventory / "metal.tree").read_bytes() + tree_bytes("lookup-only/known.h", b"known")
    (inventory / "metal.tree").write_bytes(raw)
    monkeypatch.setitem(sources.PINS, "metal", ("1" * 40, hashlib.sha256(raw).hexdigest()))
    sources.verify_snapshot(metal, umd, inventory)
    directory.chmod(0o111)
    try:
        assert (directory / "known.h").read_bytes() == b"known"
        with pytest.raises(ValueError, match="^rtt_source_walk$"):
            sources.verify_snapshot(metal, umd, inventory)
    finally:
        directory.chmod(0o700)


@pytest.mark.parametrize("group", ["echo_cases", "single_mutation"])
def test_final_recorded_and_normalized_argv_are_bound(group):
    proof = json.loads((rtt.base.ROOT / "docs/measurements/issue199/compile-proof-v13.json").read_bytes())
    rtt.compile_inventory(proof)
    row = proof[group][0] if group == "echo_cases" else proof[group]
    row["argv"][row["argv"].index("-O2")] = "-O0"
    with pytest.raises(ValueError, match="^rtt_compile_argv_binding$"):
        rtt.compile_inventory(proof)


def test_final_echo_role_matches_recorded_compile_argument():
    proof = json.loads((rtt.base.ROOT / "docs/measurements/issue199/compile-proof-v13.json").read_bytes())
    rtt.compile_inventory(proof)
    row = next(row for row in proof["echo_cases"] if row["id"] == "echo-role-1")
    for argv in (row["argv"], row["normalized_request"]["argv"]):
        argv[argv.index("-DKERNEL_COMPILE_TIME_ARGS=1")] = "-DKERNEL_COMPILE_TIME_ARGS=0"
    with pytest.raises(ValueError, match="^rtt_compile_role$"):
        rtt.compile_inventory(proof)


@pytest.mark.parametrize("role,other", [("host_configure", "host_build"), ("host_build", "host_configure")])
def test_final_host_step_matches_its_role(role, other):
    proof = json.loads((rtt.base.ROOT / "docs/measurements/issue199/compile-proof-v13.json").read_bytes())
    rtt.compile_inventory(proof)
    proof[role]["argv"] = proof[other]["argv"].copy()
    with pytest.raises(ValueError, match="^rtt_host_compile_role$"):
        rtt.compile_inventory(proof)


@pytest.mark.parametrize("identity", ["1", "scratch", "safe-compile-identity"])
def test_final_attempt_replacement_is_exact_marker_only(tmp_path, identity):
    output = tmp_path / identity
    original = rtt.base.request("B", identity, tmp_path / "assets", output, uid=1000, gid=1000)
    original["Cmd"] = ["python3", "/harness/tools/check_issue199.py"]
    original["Env"].append("ISSUE199_COMPILE_ATTEMPT=" + identity)
    positive, _ = controls._build_control_request(original, identity, identity, output,
                                                 "source", rtt.base.SOURCE_ROOT)
    assert positive == original
    negative_output = tmp_path / "negative"
    negative, factor = controls._build_control_request(original, identity, "negative", negative_output,
                                                      "source", tmp_path / "mutated-source")
    left = controls.normalize_request(original, identity, output)
    right = controls.normalize_request(negative, "negative", negative_output)
    intended = deepcopy(left)
    intended["HostConfig"]["Binds"][3] = f"{tmp_path}/mutated-source:/source:ro"
    assert controls.comparison(left, right, factor, intended)["differences"] == ["/HostConfig/Binds/3"]
    expected = ["ISSUE199_COMPILE_ATTEMPT=negative" if entry == "ISSUE199_COMPILE_ATTEMPT=" + identity
                else entry for entry in original["Env"]]
    assert negative["Env"] == expected


def test_final_cross_root_csv_policy_is_unchanged():
    line = '/capture/cache/root1/kernels/echo/123/brisc/, FULL_KERNEL_NAME="echo/123/", ARGS=0'
    assert rtt._echo_csv_identity(line, "cache/root1/kernels/kernel_args.csv") == (0, "cache/root1/kernels/echo/123/brisc")
    with pytest.raises(ValueError, match="^rtt_generated_echo_identity$"):
        rtt._echo_csv_identity(line, "cache/root2/kernels/kernel_args.csv")


def test_git_helpers_ignore_inherited_location(tmp_path, monkeypatch):
    root = tmp_path / "intended"; root.mkdir()
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "foreign"))
    monkeypatch.setenv("GIT_WORK_TREE", str(tmp_path / "wrong"))
    monkeypatch.setenv("GIT_INDEX_FILE", str(tmp_path / "wrong-index"))
    controls.initialize_control_git(root)
    assert (root / ".git").is_dir()
    assert sources.git(root, "rev-parse", "--show-toplevel") == str(root)
    assert sources.git(root, "status", "--porcelain") == ""
    # write-tree creates the empty object without a commit or identity.
    empty = sources.git(root, "write-tree")
    assert sources.git_tree(root, empty) == b""
