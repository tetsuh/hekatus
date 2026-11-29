"""Inside the pinned no-device sandbox: host build and exact BRISC object checks."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from copy import deepcopy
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


def role_case(value, role):
    case = deepcopy(next(c for c in value["cases"] if c["id"] == "captured-rx"))
    case |= {"id": "echo-role-" + str(role), "kernel": "/harness/enodia/tt/bench/issue199/echo.cpp",
             "origin": "pinned BRISC/Watcher/NOC0 options; new role-only compile vector"}
    case["defines"] = [x for x in case["defines"] if not x.startswith(("FULL_KERNEL_NAME=", "KERNEL_COMPILE_TIME_ARGS="))]
    case["defines"] += ['FULL_KERNEL_NAME="issue199_echo/role' + str(role) + '/"', "KERNEL_COMPILE_TIME_ARGS=" + str(role)]
    return case


def new_compile(value, case, root, inputs, *, negative=False):
    directory = inputs / case["id"]
    directory.mkdir()
    (directory / "chlkc_descriptors.h").write_bytes((inputs / "captured-rx/chlkc_descriptors.h").read_bytes())
    kernel = Path(case["kernel"])
    if negative:
        raw = kernel.read_bytes()
        assert raw.count(b"fabric_set_unicast_route<false>") == 1
        (directory / "clock.hpp").write_bytes(kernel.with_name("clock.hpp").read_bytes())
        kernel = directory / "mutated_echo.cpp"
        kernel.write_bytes(raw.replace(b"fabric_set_unicast_route<false>", b"issue199_missing_api<false>"))
    (directory / "kernel_includes.hpp").write_text('#include "' + str(kernel) + '"\n')
    working = directory / "brisc"
    working.mkdir()
    command = [old.COMPILER, *old.options(value, case, root), "-c", "-o", str(working / KERNEL_OBJECT),
               str(root / old.driver(case)), "-MF", str(working / KERNEL_DEPENDENCY)]
    result = run_step("compile", command, working, timeout=40)
    result |= {"id": case["id"], "kernel_sha256": old.sha(kernel.read_bytes()), "input_dependencies": [],
               "normalized_request": {"argv": [arg.replace(str(directory), "{case}") for arg in command],
                   "cwd": "{case}/brisc", "environment": dict(os.environ),
                   "source": kernel.read_text(), "generated_include": '#include "{kernel}"\n',
                   "clock_header_sha256": old.sha((HARNESS / "enodia/tt/bench/issue199/clock.hpp").read_bytes()),
                   "descriptor_sha256": old.sha((directory / "chlkc_descriptors.h").read_bytes())}}
    if result["exit"] == 0:
        text = (working / KERNEL_DEPENDENCY).read_text().replace("\\\n", " ").partition(":")[2]
        for name in sorted(set(text.split())):
            path = (Path(name) if Path(name).is_absolute() else working / name).resolve()
            if not any(path.is_relative_to(p) for p in (HARNESS, Path("/capture"), Path("/source"), runtime.IMAGE_ROOT, Path("/opt/tenstorrent/sfpi"))):
                raise ValueError("compile_dependency_escape")
            result["input_dependencies"].append({"path": name, "sha256": old.sha(path.read_bytes())})
        result["object_sha256"] = old.sha((working / KERNEL_OBJECT).read_bytes())
        result["dependency_sha256"] = old.sha((working / KERNEL_DEPENDENCY).read_bytes())
    else:
        result["missing_api_control"] = b"issue199_missing_api" in (working / "compile.stderr").read_bytes()
    return result


def compile_inputs():
    return sources.input_digests(HARNESS)


def compile_official(value, case, root, inputs):
    working = inputs / case["id"] / case["processor"]
    working.mkdir()
    obj, dep = working / KERNEL_OBJECT, working / KERNEL_DEPENDENCY
    command = [old.COMPILER, *old.options(value, case, root), "-c", "-o", str(obj),
               str(root / old.driver(case)), "-MF", str(dep)]
    result = run_step("compile", command, working, timeout=40)
    result |= {"id": case["id"], "kernel": case["kernel"], "processor": case["processor"],
               "origin": case["origin"], "input_dependencies": []}
    if result["exit"] == 0:
        result["object_sha256"] = old.sha(obj.read_bytes())
        result["dependency_sha256"] = old.sha(dep.read_bytes())
        result["input_dependencies"] = old.dependency_hashes(dep)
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
    new = [new_compile(value, role_case(value, role), root, inputs) for role in (0, 1)]
    negative_case = role_case(value, 0) | {"id": "echo-missing-api"}
    negative = new_compile(value, negative_case, root, inputs, negative=True)
    negative["comparison"] = sources.compiler_control(new[0]["normalized_request"], negative["normalized_request"])
    # Check closed readonly snapshot roots again at the host-build boundary.
    sources.verify_snapshot(runtime.SOURCE_ROOT, runtime.SOURCE_ROOT / UMD_RELATIVE, inventory)
    sources.verify_dependencies(DEPENDENCIES, inventory, snapshot=True)
    configure = run_step("configure", ["cmake", "-S", "/harness/enodia/tt/bench/issue199", "-B", "/capture/host", "-G", "Ninja", "-DCMAKE_CXX_COMPILER=/usr/bin/c++", "-DCMAKE_BUILD_TYPE=Release"], runtime.CAPTURE)
    build = run_step("build", ["cmake", "--build", "/capture/host", "--target", "issue199_rtt", "--parallel", "2"], runtime.CAPTURE)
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
              "scope": "object compilation and host link only; no dispatch, ELF firmware link or timing claim"}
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
