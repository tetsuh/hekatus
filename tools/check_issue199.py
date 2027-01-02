"""Inside the pinned no-device sandbox: host build and exact BRISC object checks."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

UMD_RELATIVE = "tt_metal/third_party/umd"
KERNEL_OBJECT = "kernel.o"
KERNEL_DEPENDENCY = "kernel.d"
DEPENDENCIES = Path("/deps")
HARNESS = Path("/harness")
sys.path.insert(0, str(HARNESS))
from enodia.tt.bench import issue30_runtime as runtime
from enodia.tt.bench import issue196_compile as old
from enodia.tt.bench import issue199_sources as sources


def run_step(name, command, cwd, *, timeout=240):
    stdout_path, stderr_path = (cwd / (name + "." + role) for role in ("stdout", "stderr"))
    with stdout_path.open("xb") as stdout, stderr_path.open("xb") as stderr:
        done = subprocess.run(command, cwd=cwd, stdout=stdout, stderr=stderr,
                              timeout=timeout, check=False)
    return {"argv": command, "exit": done.returncode,
            "stdout_sha256": old.sha(stdout_path.read_bytes()),
            "stderr_sha256": old.sha(stderr_path.read_bytes())}


def _dependency_evidence(path, cwd):
    text = path.read_text().replace("\\\n", " ").partition(":")[2]
    entries = []
    for name in sorted(set(text.split())):
        normalized = sources.resolve_dependency(name, cwd)
        entries.append({"path": normalized, "sha256": old.sha(Path(normalized).read_bytes())})
    return entries


def new_compile(value, case, root, inputs, *, negative=False):
    directory = inputs / case["id"]
    directory.mkdir()
    descriptor = directory / "chlkc_descriptors.h"
    descriptor.write_bytes((inputs / "captured-rx/chlkc_descriptors.h").read_bytes())
    original = Path(case["kernel"])
    raw = original.read_bytes()
    if negative:
        assert raw.count(b"fabric_set_unicast_route<false>") == 1
        raw = raw.replace(b"fabric_set_unicast_route<false>", b"issue199_missing_api<false>")
    kernel = directory / "echo.cpp"
    kernel.write_bytes(raw)
    clock = directory / "clock.hpp"
    clock.write_bytes(original.with_name("clock.hpp").read_bytes())
    (directory / "kernel_includes.hpp").write_text('#include "' + str(kernel) + '"\n')
    working = directory / "brisc"
    working.mkdir()
    command = sources.compile_argv(value, case, root, inputs)
    result = run_step("compile", command, working, timeout=40)
    source = raw.decode()
    result |= {"id": case["id"], "cwd": str(working), "kernel_sha256": old.sha(raw),
               "source": source, "clock_header_sha256": old.sha(clock.read_bytes()),
               "descriptor_sha256": old.sha(descriptor.read_bytes()), "input_dependencies": [],
               "normalized_request": {"argv": sources.normalized_compile_argv(command, case["id"]),
                   "cwd": "{case}/brisc", "environment": dict(os.environ),
                   "source": source, "generated_include": '#include "' + str(kernel) + '"\n',
                   "clock_header_sha256": old.sha(clock.read_bytes()),
                   "descriptor_sha256": old.sha(descriptor.read_bytes())}}
    if result["exit"] == 0:
        result["input_dependencies"] = _dependency_evidence(working / KERNEL_DEPENDENCY, working)
        result["object_sha256"] = old.sha((working / KERNEL_OBJECT).read_bytes())
        result["dependency_sha256"] = old.sha((working / KERNEL_DEPENDENCY).read_bytes())
    else:
        result["missing_api_control"] = sources.missing_api_refused(
            (working / "compile.stderr").read_bytes(), kernel)
    return result


def compile_inputs():
    return sources.input_digests(HARNESS)


def compile_official(value, case, root, inputs):
    working = inputs / case["id"] / case["processor"]
    working.mkdir()
    obj, dep = working / KERNEL_OBJECT, working / KERNEL_DEPENDENCY
    command = sources.compile_argv(value, case, root, inputs)
    result = run_step("compile", command, working, timeout=40)
    result |= {"id": case["id"], "kernel": case["kernel"], "processor": case["processor"],
               "origin": case["origin"], "cwd": str(working), "input_dependencies": []}
    if result["exit"] == 0:
        result["object_sha256"] = old.sha(obj.read_bytes())
        result["dependency_sha256"] = old.sha(dep.read_bytes())
        result["input_dependencies"] = _dependency_evidence(dep, working)
    return result


def main():
    old.isolated()
    if os.getuid() == 0:
        raise ValueError("non-root sandbox required")
    inventory = runtime.CAPTURE / "source-inventory"
    verified = sources.verify_snapshot(runtime.SOURCE_ROOT, runtime.SOURCE_ROOT / UMD_RELATIVE, inventory)
    dependencies = sources.verify_dependencies(DEPENDENCIES, inventory, snapshot=True)
    sources.verify_harness(HARNESS)
    identity = os.environ.get("ISSUE199_COMPILE_ATTEMPT", "")
    sources.validate_attempt(identity)
    inputs_before = compile_inputs()
    root = runtime.prepare()
    inputs = runtime.CAPTURE / "offline-inputs"
    inputs.mkdir()
    value = json.loads(old.MANIFEST.read_bytes())
    old.validate_manifest(value)
    old.support_files(value, inputs)
    results = []
    for case in value["cases"]:
        if old.sha((runtime.SOURCE_ROOT / case["kernel"]).read_bytes()) != value["kernel_source_sha256"][case["kernel"]]:
            raise ValueError("pinned source changed")
        row = compile_official(value, case, root, inputs)
        results.append(row)
        print(case["id"], row["exit"], flush=True)
    new = [new_compile(value, sources.echo_case(value, role), root, inputs) for role in (0, 1)]
    negative_case = sources.echo_case(value, 0) | {"id": "echo-missing-api"}
    negative = new_compile(value, negative_case, root, inputs, negative=True)
    negative["comparison"] = sources.compiler_control(new[0]["normalized_request"], negative["normalized_request"])
    # Check closed readonly snapshot roots again at the host-build boundary.
    sources.verify_snapshot(runtime.SOURCE_ROOT, runtime.SOURCE_ROOT / UMD_RELATIVE, inventory)
    sources.verify_dependencies(DEPENDENCIES, inventory, snapshot=True)
    configure = run_step("configure", list(sources.HOST_COMMANDS["host_configure"]), runtime.CAPTURE)
    build = run_step("build", list(sources.HOST_COMMANDS["host_build"]), runtime.CAPTURE)
    passed = (all(r["exit"] == 0 for r in results + new) and negative["exit"] != 0
              and negative.get("missing_api_control") is True and configure["exit"] == build["exit"] == 0)
    report = {"schema": "issue199-board-free-compile-v1", "attempt": identity,
              "device_free": True, "all_passed": passed, "source_verification": verified,
              "dependency_verification": dependencies, "include_roots_closed": True,
              "inputs": inputs_before, "inputs_unchanged": inputs_before == compile_inputs(),
              "official_cases": results, "echo_cases": new, "single_mutation": negative,
              "host_configure": configure, "host_build": build,
              "compiler_sha256": old.sha(Path(old.COMPILER).read_bytes()),
              "binary_sha256": old.sha(Path("/capture/host/issue199_rtt").read_bytes()) if build["exit"] == 0 else None,
              "scope": sources.COMPILE_SCOPE}
    source_after = sources.verify_snapshot(runtime.SOURCE_ROOT, runtime.SOURCE_ROOT / UMD_RELATIVE, inventory)
    dependencies_after = sources.verify_dependencies(DEPENDENCIES, inventory, snapshot=True)
    sources.verify_harness(HARNESS)
    report["all_passed"] = (passed and report["inputs_unchanged"]
                            and verified == source_after and dependencies == dependencies_after)
    with (runtime.CAPTURE / "compile-report.json").open("x") as output:
        json.dump(report, output, indent=2); output.write("\n")
    return 0 if report["all_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
