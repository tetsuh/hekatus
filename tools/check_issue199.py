"""Inside the pinned no-device sandbox: host build and exact BRISC object checks."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

HARNESS = Path("/harness")
sys.path.insert(0, str(HARNESS))
from enodia.tt.bench import issue30_runtime as runtime
from enodia.tt.bench import issue196_compile as old


def run_step(name, command, cwd):
    done = subprocess.run(command, cwd=cwd, capture_output=True, timeout=240, check=False)
    for role, raw in (("stdout", done.stdout), ("stderr", done.stderr)):
        with (cwd / (name + "." + role)).open("xb") as stream:
            stream.write(raw)
    return {"argv": command, "exit": done.returncode,
            "stdout_sha256": old.sha(done.stdout), "stderr_sha256": old.sha(done.stderr)}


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
        kernel = directory / "mutated_echo.cpp"
        kernel.write_bytes(raw.replace(b"fabric_set_unicast_route<false>", b"issue199_missing_api<false>"))
    (directory / "kernel_includes.hpp").write_text('#include "' + str(kernel) + '"\n')
    working = directory / "brisc"
    working.mkdir()
    command = [old.COMPILER, *old.options(value, case, root), "-c", "-o", str(working / "kernel.o"),
               str(root / old.driver(case)), "-MF", str(working / "kernel.d")]
    result = run_step("compile", command, working)
    result |= {"id": case["id"], "kernel_sha256": old.sha(kernel.read_bytes()), "dependencies": []}
    if result["exit"] == 0:
        text = (working / "kernel.d").read_text().replace("\\\n", " ").partition(":")[2]
        for name in sorted(set(text.split())):
            path = (Path(name) if Path(name).is_absolute() else working / name).resolve()
            if not any(path.is_relative_to(p) for p in (HARNESS, Path("/capture"), Path("/source"), runtime.IMAGE_ROOT, Path("/opt/tenstorrent/sfpi"))):
                raise ValueError("compile_dependency_escape")
            result["dependencies"].append({"path": name, "sha256": old.sha(path.read_bytes())})
        result["object_sha256"] = old.sha((working / "kernel.o").read_bytes())
    else:
        result["missing_api_control"] = b"issue199_missing_api" in (working / "compile.stderr").read_bytes()
    return result


def compile_inputs():
    names = ("enodia/tt/bench/issue199/echo.cpp", "enodia/tt/bench/issue199/host.cpp",
             "enodia/tt/bench/issue199/CMakeLists.txt", "tools/check_issue199.py",
             "enodia/tt/bench/issue196_compile.py", "enodia/tt/bench/issue196_compile_manifest.json",
             "enodia/tt/bench/issue30_build/CMakeLists.txt", "enodia/tt/bench/issue30_runtime.py",
             "enodia/tt/bench/issue120_runtime.py", "enodia/tt/bench/issue120/native_result_io.hpp")
    return [{"path": name, "sha256": old.sha((HARNESS / name).read_bytes())} for name in names]


def main():
    inputs_before = compile_inputs()
    old.isolated()
    if os.getuid() == 0:
        raise ValueError("non-root sandbox required")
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
        row = old.compile_case(value, case, root, inputs)
        results.append(row)
        print(case["id"], row["exit"], flush=True)
    new = [new_compile(value, role_case(value, role), root, inputs) for role in (0, 1)]
    negative_case = role_case(value, 0) | {"id": "echo-missing-api"}
    negative = new_compile(value, negative_case, root, inputs, negative=True)
    configure = run_step("configure", ["cmake", "-S", "/harness/enodia/tt/bench/issue199", "-B", "/capture/host", "-G", "Ninja", "-DCMAKE_CXX_COMPILER=/usr/bin/c++", "-DCMAKE_BUILD_TYPE=Release"], runtime.CAPTURE)
    build = run_step("build", ["cmake", "--build", "/capture/host", "--target", "issue199_rtt", "--parallel", "2"], runtime.CAPTURE)
    passed = (all(r["exit"] == 0 for r in results + new) and negative["exit"] != 0
              and negative.get("missing_api_control") is True and configure["exit"] == build["exit"] == 0)
    report = {"schema": "issue199-board-free-compile-v1", "device_free": True, "all_passed": passed,
              "inputs": inputs_before, "inputs_unchanged": inputs_before == compile_inputs(),
              "official_cases": results, "echo_cases": new, "single_mutation": negative,
              "host_configure": configure, "host_build": build,
              "compiler_sha256": old.sha(Path(old.COMPILER).read_bytes()),
              "binary_sha256": old.sha(Path("/capture/host/issue199_rtt").read_bytes()) if build["exit"] == 0 else None,
              "scope": "object compilation and host link only; no dispatch, ELF firmware link or timing claim"}
    report["all_passed"] = passed and report["inputs_unchanged"]
    with (runtime.CAPTURE / "compile-report.json").open("x") as output:
        json.dump(report, output, indent=2); output.write("\n")
    return 0 if report["all_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
