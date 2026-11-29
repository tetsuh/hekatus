"""Board-free controls for the actual production bootstrap and build refusal gates."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess

from enodia.tt.bench import issue30 as base
from enodia.tt.bench import issue199 as rtt

LIBRARY = "/opt/venv/lib/python3.12/site-packages/ttnn/build/lib/libtt_metal.so"
MISSING_LIBRARY = "missing-library"
SOURCE_DIRECTORY = "source"
CHECK_DIRECTORY = "g0/checks"
QUALIFICATION_DIRECTORY = "out/issue199"


def capture(identity, payload):
    output = base.WORK / CHECK_DIRECTORY / identity
    record = base.ROOT / QUALIFICATION_DIRECTORY / identity
    record.mkdir(mode=0o700)
    base.publish(record / "request.json", payload)
    state = base.capture("B", identity, base.ASSETS, output, approved_payload=payload, binary_name=rtt.BINARY)
    streams = [(output / name).read_bytes() for name in ("stdout.bin", "stderr.bin")]
    assert (state["device_free"] and state["terminated"] and state["containers_clean"]
            and not state["timed_out"] and type(state["exit"]) is int)
    return output, {"execution": state, "stdout_sha256": base.digest(streams[0]),
                    "stderr_sha256": base.digest(streams[1])}, b"\n".join(streams)


def bootstrap_controls(prefix):
    rows = []
    for mode in ("positive", MISSING_LIBRARY, "identity-mismatch"):
        identity = base._identity(prefix + "-" + mode)
        output = base.WORK / CHECK_DIRECTORY / identity
        payload = rtt.request(identity, output, uid=os.getuid(), gid=os.getgid())
        assert payload["HostConfig"]["Devices"] == [] and "/sys" in payload["HostConfig"]["MaskedPaths"]
        if mode == MISSING_LIBRARY:
            payload["HostConfig"]["MaskedPaths"] += [LIBRARY]
        elif mode == "identity-mismatch":
            payload["Cmd"][-1] = identity + "-foreign"
        output, row, raw = capture(identity, payload)
        passed, reason = bootstrap_verdict(mode, identity, output, row, raw)
        row.update(kind=mode, qualified=bool(passed), reason=reason)
        rows.append(row)
        if not passed:
            break
    return {"schema": "issue199-production-bootstrap-controls-v1", "checks": rows,
            "all_passed": len(rows) == 3 and all(row["qualified"] for row in rows),
            "scope": "exact production argv/environment; no mapped devices/discovery, no device dispatch or timing"}


def bootstrap_verdict(mode, identity, output, row, raw):
    if mode == "positive":
        return (row["execution"]["exit"] == 1 and b"No chips detected in the cluster" in raw
                and (output / ("native-" + identity) / "result").is_dir()
                and (output / "runtime-layout.json").is_file()), "actual native zero-chip refusal after successful production bootstrap"
    reason = "rtt_runtime_dependency" if mode == MISSING_LIBRARY else "rtt_runtime_identity"
    return (row["execution"]["exit"] != 0 and reason.encode() in raw
            and not (output / "runtime-layout.json").exists()
            and not (output / ("native-" + identity)).exists()), reason


def build_controls(prefix, compile_attempt):
    positive = base.ROOT / QUALIFICATION_DIRECTORY / compile_attempt
    proof = json.loads((positive / "compile-report.json").read_bytes())
    assert proof["all_passed"] is True
    snapshot = positive.with_name(positive.name + "-inputs")
    storage = base.ROOT / QUALIFICATION_DIRECTORY / prefix
    storage.mkdir(mode=0o700)
    source = storage / SOURCE_DIRECTORY
    # Hardlinks preserve positive bytes; only a NEW untracked file is added.
    shutil.copytree(snapshot / SOURCE_DIRECTORY, source, copy_function=os.link, symlinks=True)
    subprocess.run(["git", "init", "-q", str(source)], check=True, capture_output=True)
    (source / ".git/info/exclude").write_text("/fabric_fixture.hpp\n")
    (source / "fabric_fixture.hpp").write_bytes(b"// ignored fixture shadow control\n")
    subprocess.run(["git", "-C", str(source), "check-ignore", "-q", "fabric_fixture.hpp"], check=True)
    deps = storage / "deps"
    shutil.copytree(snapshot / "deps", deps, symlinks=True)
    header = deps / "googletest/googletest/include/gtest/gtest.h"
    header.write_bytes(header.read_bytes() + b"\n// one dependency byte mutation\n")
    rows = []
    for mode, reason in (("ignored-shadow", "rtt_source_extra"), ("googletest-byte", "rtt_source_bytes")):
        identity = base._identity(prefix + "-" + mode)
        output = base.WORK / CHECK_DIRECTORY / identity
        payload = base.request("B", identity, base.ASSETS, output, uid=os.getuid(), gid=os.getgid())
        payload["Cmd"] = ["timeout", "--signal=KILL", "40s", "python3", "/harness/tools/check_issue199.py"]
        payload["Env"] += ["ISSUE199_COMPILE_ATTEMPT=" + identity]
        payload["HostConfig"]["Binds"] = [x for x in payload["HostConfig"]["Binds"]
                                           if not x.endswith((":/source:ro", ":/harness:ro"))]
        source_root = source if mode == "ignored-shadow" else snapshot / SOURCE_DIRECTORY
        deps_root = deps if mode == "googletest-byte" else snapshot / "deps"
        payload["HostConfig"]["Binds"] += [f"{source_root}:/source:ro", f"{deps_root}:/deps:ro",
            f"{snapshot / 'harness'}:/harness:ro", f"{positive / 'source-inventory'}:/capture/source-inventory:ro"]
        output, row, raw = capture(identity, payload)
        passed = (row["execution"]["exit"] != 0 and reason.encode() in raw
                  and not (output / "offline-inputs").exists() and not (output / "host").exists())
        row.update(kind=mode, qualified=bool(passed), reason=reason, before_any_compile=True)
        rows.append(row)
        if not passed:
            break
    return {"schema": "issue199-closed-input-controls-v1", "positive_attempt": compile_attempt,
            "positive_proof_sha256": base.digest((positive / "compile-report.json").read_bytes()),
            "checks": rows, "all_passed": len(rows) == 2 and all(row["qualified"] for row in rows),
            "scope": "readonly snapshot single-mutation refusal; no compiler/worker/device execution in negatives"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", required=True)
    parser.add_argument("--compile-attempt", required=True)
    args = parser.parse_args()
    prefix = base._identity(args.attempt)
    base._identity(args.compile_attempt)
    output = base.ROOT / QUALIFICATION_DIRECTORY / (prefix + "-proof")
    output.mkdir(mode=0o700)
    bootstrap = bootstrap_controls(prefix + "-boot")
    base.publish(output / "bootstrap.json", bootstrap)
    if not bootstrap["all_passed"]:
        return 2
    build = build_controls(prefix + "-build", args.compile_attempt)
    base.publish(output / "build-inputs.json", build)
    return 0 if build["all_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
