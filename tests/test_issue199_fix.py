"""Seven authorized fixes: CPU-only positives and single-mutation refusals."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from enodia.tt.bench import issue199 as rtt
from enodia.tt.bench import issue199_sources as sources
from tests.test_issue199 import phase_chain, rebind_phase, record
from tools import check_issue199 as checker
from tools import prepare_issue199 as launcher


def test_jit_order_compiles_both_before_any_worker(tmp_path):
    header = rtt.base.ROOT / "enodia/tt/bench/issue199/jit_sequence.hpp"
    source = tmp_path / "sequence.cpp"
    source.write_text('#include ' + json.dumps(str(header)) + r'''
#include <vector>
#include <stdexcept>
int main() {
    std::vector<char> events;
    int clock = 0;
    issue199::compile_then_launch(
        [&](unsigned role) { clock += 500; events.push_back('A' + role); },
        [&](unsigned role) { if (clock != 1000) throw std::runtime_error("early launch"); events.push_back(role ? 'R' : 'L'); },
        [&](unsigned role) { events.push_back(role ? 'Y' : 'X'); });
    if (events != std::vector<char>{'A','B','R','L','X','Y'}) return 1;
    events.clear();
    try {
        issue199::compile_then_launch(
            [&](unsigned role) { if (role == 1) throw std::runtime_error("compile failure"); },
            [&](unsigned) { events.push_back('L'); }, [&](unsigned) {});
        return 2;
    } catch (const std::runtime_error&) {}
    return events.empty() ? 0 : 3;
}
''')
    binary = tmp_path / "sequence"
    subprocess.run(["c++", "-std=c++20", str(source), "-o", str(binary)], check=True, capture_output=True, timeout=20)
    subprocess.run([str(binary)], check=True, capture_output=True, timeout=5)
    host = (header.parent / "host.cpp").read_text()
    assert "issue199::compile_then_launch(" in host
    assert "CompileProgram(devices[role].get(), programs[role])" in host


def test_overhead_summaries_preserve_raw_and_rtt():
    raw = record()
    positive = rtt.validate_result(raw, "issue199-test")
    assert positive["overhead_summary_ticks"] == [{"min": 3, "median": 3, "max": 3}] * 2
    # Change one card's first adjacent-read end, leaving all RTT timestamps intact.
    raw["result"]["words"][1][10] += 6
    changed = rtt.validate_result(raw, "issue199-test")
    assert changed["overhead_summary_ticks"][1] == {"min": 3, "median": 3, "max": 9}
    assert changed["overhead_ticks"][1][0] == 9
    assert changed["rtt_ticks"] == positive["rtt_ticks"]


@pytest.mark.parametrize("role", ["arguments", "generated_input", "object", "dependency", "configuration", "layout"])
def test_generated_role_coherent_deletion_refuses(tmp_path, monkeypatch, role):
    identity, output, inputs, _ = phase_chain(tmp_path, monkeypatch)
    assert rtt.judge_phase(identity) == 0
    (output / rtt.RESULT_FILE).unlink()
    names = {"arguments": "cache/build/kernels/kernel_args.csv",
             "generated_input": "cache/build/kernels/echo/100/kernel_includes.hpp",
             "object": "cache/build/kernels/echo/100/brisc/brisck.o",
             "dependency": "cache/build/kernels/echo/100/brisc/brisck.o.dephash",
             "configuration": "runtime/generated/fabric/physical_chip_mesh_coordinate_mapping_1_of_1.yaml",
             "layout": "runtime-layout.json"}
    target = output / names[role]
    saved = target.read_bytes()
    target.unlink()
    rebind_phase(output, inputs)
    with pytest.raises(ValueError, match="^rtt_generated_" + role + "$"):
        rtt.judge_phase(identity)
    assert not (output / rtt.RESULT_FILE).exists()
    target.write_bytes(saved)
    rebind_phase(output, inputs)
    assert rtt.judge_phase(identity) == 0


def test_timeout_retains_both_raw_streams(tmp_path, monkeypatch):
    actual = subprocess.run
    def limited(*args, **kwargs):
        return actual(*args, **(kwargs | {"timeout": 0.3}))
    monkeypatch.setattr(checker.subprocess, "run", limited)
    script = "import sys;print('diagnostic',flush=True);print('error detail',file=sys.stderr,flush=True)"
    good, bad = tmp_path / "good", tmp_path / "bad"
    good.mkdir(); bad.mkdir()
    result = checker.run_step("step", [sys.executable, "-u", "-c", script], good)
    assert result["exit"] == 0
    command = [sys.executable, "-u", "-c", script + ";import time;time.sleep(10)"]
    with pytest.raises(subprocess.TimeoutExpired):
        checker.run_step("step", command, bad)
    assert (bad / "step.stdout").read_bytes() == (good / "step.stdout").read_bytes()
    assert (bad / "step.stderr").read_bytes() == (good / "step.stderr").read_bytes()


def tree_bytes(name, content):
    oid = hashlib.sha1(b"blob " + str(len(content)).encode() + b"\0" + content, usedforsecurity=False).hexdigest()
    return b"100644 blob " + oid.encode() + b"\t" + name.encode() + b"\0"


def source_fixture(tmp_path, monkeypatch):
    from enodia.tt.bench import issue199_sources as sources
    metal, umd, inventory = [tmp_path / name for name in ("metal", "umd", "inventory")]
    metal.mkdir(); umd.mkdir(); inventory.mkdir()
    content = b"// pinned synthetic header\n"
    trees = {"metal": tree_bytes("fabric_fixture.hpp", content), "umd": tree_bytes("umd.hpp", content)}
    pins = {name: (str(i) * 40, hashlib.sha256(trees[name]).hexdigest()) for i, name in enumerate(trees, 1)}
    monkeypatch.setattr(sources, "PINS", pins)
    for role, root, name in (("metal", metal, "fabric_fixture.hpp"), ("umd", umd, "umd.hpp")):
        (root / name).write_bytes(content)
        (inventory / (role + ".tree")).write_bytes(trees[role])
    return sources, metal, umd, inventory


@pytest.mark.parametrize("role", ["metal", "umd"])
def test_source_bytes_refuse_one_edited_header(tmp_path, monkeypatch, role):
    sources, metal, umd, inventory = source_fixture(tmp_path, monkeypatch)
    sources.verify_inventory(metal, umd, inventory)
    path = metal / "fabric_fixture.hpp" if role == "metal" else umd / "umd.hpp"
    good = path.read_bytes()
    path.write_bytes(good + b"// edited\n")
    with pytest.raises(ValueError, match="^rtt_source_bytes$"):
        sources.verify_inventory(metal, umd, inventory)
    path.write_bytes(good)
    sources.verify_inventory(metal, umd, inventory)


@pytest.mark.parametrize("fault", ["dirty", "pin"])
def test_dirty_source_refuses_before_export(tmp_path, monkeypatch, fault):
    sources, metal, umd, _ = source_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(sources, "git_tree", lambda path, pin: tree_bytes("fabric_fixture.hpp" if path == metal else "umd.hpp", b"// pinned synthetic header\n"))
    dirty = False
    def git(path, *args):
        if args == ("rev-parse", "HEAD"):
            if dirty and fault == "pin" and path == metal:
                return "0" * 40
            return sources.PINS["metal" if path == metal else "umd"][0]
        return " M fabric_fixture.hpp" if dirty and fault == "dirty" and path == metal else ""
    monkeypatch.setattr(sources, "git", git)
    sources.export_inventory(metal, umd, tmp_path / "clean-export")
    dirty = True
    with pytest.raises(ValueError, match="^rtt_source_clean$"):
        sources.export_inventory(metal, umd, tmp_path / "dirty-export")
    assert not (tmp_path / "dirty-export").exists()


def test_checker_refuses_source_before_build(monkeypatch):
    from enodia.tt.bench import issue199_sources as sources
    def refuse(*args):
        raise ValueError("rtt_source_bytes")
    monkeypatch.setattr(sources, "verify_snapshot", refuse)
    monkeypatch.setattr(checker.old, "isolated", lambda: None)
    monkeypatch.setattr(checker.os, "getuid", lambda: 1000)
    monkeypatch.setattr(checker, "compile_inputs", list)
    monkeypatch.setattr(checker.runtime, "prepare", lambda: pytest.fail("prepared runtime before source verification"))
    with pytest.raises(ValueError, match="^rtt_source_bytes$"):
        checker.main()


def compile_report(identity):
    from enodia.tt.bench import issue196_compile as old
    manifest = json.loads(old.MANIFEST.read_bytes())
    official = {case["id"]: case for case in manifest["cases"]}
    echo_source = (rtt.base.ROOT / "enodia/tt/bench/issue199/echo.cpp").read_bytes()
    echo_text = echo_source.decode()
    echo_clock = rtt.base.digest((rtt.base.ROOT / "enodia/tt/bench/issue199/clock.hpp").read_bytes())
    descriptor_hash = manifest["support_sha256"]["captured-rx/chlkc_descriptors.h"]

    def dependencies(key, case):
        driver = "/opt/venv/lib/python3.12/site-packages/ttnn/" + old.driver(case)
        files = rtt.pinned_dependencies(manifest, key) | {driver: rtt.base.digest(b"driver")}
        return [{"path": path, "sha256": digest} for path, digest in files.items()]

    def row(key):
        role = 1 if key == "echo-role-1" else 0
        directory = "/capture/offline-inputs/" + key
        if key in official:
            case = official[key]
            source = "/capture/runtime/" + old.driver(case)
            argv = sources.compile_argv(manifest, case, Path("/capture/runtime"), Path("/capture/offline-inputs"))
        else:
            case = sources.echo_case(manifest, role) | {"id": key}
            source = directory + "/echo.cpp"
            argv = sources.compile_argv(manifest, case, Path("/capture/runtime"), Path("/capture/offline-inputs"))
        normalized = sources.normalized_compile_argv(argv, key) if key.startswith("echo-") else argv.copy()
        result = {"id": key, "exit": 0,
                  "argv": argv,
                  "cwd": directory + ("/brisc" if key.startswith("echo-") else "/" + case["processor"]),
                  "stdout_sha256": rtt.base.digest(b""), "stderr_sha256": rtt.base.digest(b""),
                  "object_sha256": rtt.base.digest(b"object"),
                  "dependency_sha256": rtt.base.digest(b"kernel.o: driver.cc"),
                  "input_dependencies": dependencies(key, case),
                  "source": echo_text if key.startswith("echo-") else None,
                  "kernel_sha256": rtt.base.digest(echo_source) if key.startswith("echo-") else None,
                  "clock_header_sha256": echo_clock if key.startswith("echo-") else None,
                  "descriptor_sha256": descriptor_hash if key.startswith("echo-") else None,
                  "normalized_request": {"argv": normalized,
                      "cwd": "{case}/brisc", "environment": rtt.compile_environment(identity) | {"IMAGE_ENTRY": "1"},
                      "source": echo_text if key.startswith("echo-") else "fabric_set_unicast_route<false>(header, 1);",
                      "generated_include": '#include "' + source + '"\n',
                      "clock_header_sha256": echo_clock if key.startswith("echo-") else rtt.base.digest(b"clock"),
                      "descriptor_sha256": descriptor_hash}}
        result = {field: value for field, value in result.items() if value is not None}
        if key in official:
            result.pop("normalized_request")
            result.update({field: official[key][field] for field in ("kernel", "processor", "origin")})
        return result
    negative = row("echo-missing-api") | {"exit": 1, "missing_api_control": True}
    negative["source"] = echo_text.replace("fabric_set_unicast_route<false>", "issue199_missing_api<false>")
    negative["kernel_sha256"] = rtt.base.digest(negative["source"].encode())
    negative["normalized_request"]["source"] = negative["source"]
    negative.pop("object_sha256")
    negative.pop("dependency_sha256")
    negative["input_dependencies"] = []
    negative["comparison"] = sources.compiler_control(row("echo-role-0")["normalized_request"], negative["normalized_request"])
    def step(role):
        return {"argv": list(sources.HOST_COMMANDS[role]), "exit": 0,
                "stdout_sha256": rtt.base.digest(b""), "stderr_sha256": rtt.base.digest(b"")}
    return {"schema": "issue199-board-free-compile-v1", "attempt": identity, "all_passed": True,
            "device_free": True, "inputs_unchanged": True, "binary_sha256": rtt.base.digest(b"binary"),
            "compiler_sha256": rtt.base.digest(b"compiler"), "scope": sources.COMPILE_SCOPE,
            "official_cases": [row(key) for key in old.EXPECTED_IDS],
            "echo_cases": [row("echo-role-" + str(i)) for i in (0, 1)],
            "single_mutation": negative,
            "host_configure": step("host_configure"), "host_build": step("host_build"),
            "inputs": sources.input_digests(rtt.base.ROOT), "include_roots_closed": True,
            "source_verification": {role: {"commit": pin, "tree_sha256": tree, "verified_files": 1}
                                    for role, (pin, tree) in sources.PINS.items()},
            "dependency_verification": {role: {"commit": pin, "tree_sha256": tree, "verified_files": 1}
                                        for role, (pin, tree) in sources.DEPENDENCY_PINS.items()}}


def launch_fixture(tmp_path, monkeypatch):
    for name in sources.COMPILE_INPUTS:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((rtt.base.ROOT / name).read_bytes())
    monkeypatch.setattr(launcher.base, "ROOT", tmp_path)
    monkeypatch.setattr(launcher.os, "getuid", lambda: 1000)
    monkeypatch.setattr(launcher.os, "getgid", lambda: 1000)
    monkeypatch.setattr(launcher, "stage_source_inventory", lambda *a: tmp_path / "verified", raising=False)
    state = {"Status": "exited", "Running": False, "ExitCode": 0}
    options = {"client_exit": 0, "stale": False, "missing": False, "publish_error": False,
               "failed_report": False, "binary": False}
    deleted = []
    current = {}
    publish = launcher.base.publish
    def publish_control(path, value):
        if path.name == "create-response.json" and options["publish_error"]:
            raise OSError("injected publication failure")
        publish(path, value)
    monkeypatch.setattr(launcher.base, "publish", publish_control)
    def api(method, path, body=None, **kwargs):
        if method == "POST":
            assert body["HostConfig"]["Devices"] == []
            return {"Id": "a" * 64}
        if method == "DELETE":
            deleted.append(path)
            return {}
        return {"State": state.copy()}
    monkeypatch.setattr(launcher.base, "_api", api)
    def run(*args, **kwargs):
        output = tmp_path / "out/issue199" / current["identity"]
        (output / "host").mkdir()
        (output / "host/issue199_rtt").write_bytes(b"changed" if options["binary"] else b"binary")
        report = compile_report("stale" if options["stale"] else current["identity"])
        if options["failed_report"]:
            report["all_passed"] = False
        if not options["missing"]:
            (output / "compile-report.json").write_text(json.dumps(report))
        return SimpleNamespace(returncode=options["client_exit"])
    monkeypatch.setattr(launcher.subprocess, "run", run)
    def invoke(identity):
        current["identity"] = identity
        monkeypatch.setattr(sys, "argv", ["prepare", "--attempt", identity])
        return launcher.main()
    return invoke, state, options, deleted


@pytest.mark.parametrize("mutation,reason", [("created", "rtt_compile_state"),
                                            ("boolean_exit", "rtt_compile_state"),
                                            ("attach", "rtt_compile_attach"),
                                            ("stale", "rtt_compile_attempt"),
                                            ("missing", "rtt_compile_report"),
                                            ("failed_report", "rtt_compile_report"),
                                            ("binary", "rtt_compile_binary")])
def test_launch_positive_and_one_completion_mutation(tmp_path, monkeypatch, mutation, reason):
    invoke, state, options, deleted = launch_fixture(tmp_path, monkeypatch)
    assert invoke("positive") == 0
    if mutation == "created":
        state["Status"] = "created"
    elif mutation == "boolean_exit":
        state["ExitCode"] = False
    elif mutation == "attach":
        options["client_exit"] = 1
    else:
        options[mutation] = True
    with pytest.raises(ValueError, match="^" + reason + "$"):
        invoke("negative")
    assert deleted == ["containers/" + "a" * 64 + "?force=1"] * 2


def test_publication_failure_cleans_identified_container(tmp_path, monkeypatch):
    invoke, _, options, deleted = launch_fixture(tmp_path, monkeypatch)
    assert invoke("positive") == 0
    options["publish_error"] = True
    with pytest.raises(OSError, match="injected publication failure"):
        invoke("negative")
    assert deleted == ["containers/" + "a" * 64 + "?force=1"] * 2
