"""Board-free actual-bootstrap and strict compiler-snapshot refusal controls."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from copy import deepcopy
from stat import S_IMODE

from enodia.tt.bench import issue30 as base
from enodia.tt.bench import issue199 as rtt
from enodia.tt.bench import issue199_sources as sources

LIBRARY = "/opt/venv/lib/python3.12/site-packages/ttnn/build/lib/libtt_metal.so"
MISSING_LIBRARY = "missing-library"
SOURCE_DIRECTORY = "source"
CHECK_DIRECTORY = "g0/checks"
QUALIFICATION_DIRECTORY = "out/issue199"


def normalize_request(payload, identity, output):
    """Normalize only owned identity and capture slots in the complete request."""
    value = deepcopy(payload)
    binds = value["HostConfig"]["Binds"]
    capture_indexes = [index for index, binding in enumerate(binds)
                       if type(binding) is str and binding.endswith(":/capture:rw")]
    if (len(capture_indexes) != 1
            or binds[capture_indexes[0]] != f"{output.resolve()}:/capture:rw"):
        raise ValueError("rtt_control_capture_binding")
    binds[capture_indexes[0]] = "{capture}:/capture:rw"
    return _normalize_attempt(value, identity)


def _profile_marker(request):
    command = request.get("Cmd")
    if command == ["python3", "/harness/tools/check_issue199.py"]:
        return "ISSUE199_COMPILE_ATTEMPT="
    if (type(command) is list and len(command) >= 2
            and command[-2:] == ["/harness/enodia/tt/bench/issue199/runtime.py", command[-1]]):
        return "ISSUE199_ATTEMPT="
    raise ValueError("rtt_control_profile")


def _contains_literal(value):
    if isinstance(value, str):
        return "{attempt}" in value
    if isinstance(value, list):
        return any(_contains_literal(child) for child in value)
    if isinstance(value, dict):
        return any(_contains_literal(child) for child in value.values())
    return False


def _normalize_attempt(request, identity):
    if _contains_literal(request):
        raise ValueError("rtt_control_attempt")
    marker = _profile_marker(request)
    command = request.get("Cmd")
    environment = request.get("Env")
    if type(environment) is not list:
        raise ValueError("rtt_control_attempt")
    entries = [entry for entry in environment if type(entry) is str and entry.startswith(marker)]
    owned = [entry for entry in entries if entry == marker + identity]
    if len(entries) != 1 or len(owned) != 1:
        raise ValueError("rtt_control_attempt")
    environment[environment.index(owned[0])] = marker + "{attempt}"
    runtime = "/harness/enodia/tt/bench/issue199/runtime.py"
    if marker == "ISSUE199_ATTEMPT=":
        if (type(command) is not list or len(command) < 2 or command[-2] != runtime
                or command[-1] not in (identity, identity + "-foreign")):
            raise ValueError("rtt_control_attempt")
        command[-1] = "{attempt}" if command[-1] == identity else "{attempt}-foreign"
    return request


def request_differences(positive, negative, path=""):
    if type(positive) is dict and type(negative) is dict:
        result = []
        for key in sorted(positive.keys() | negative.keys()):
            subpath = path + "/" + key
            if key not in positive or key not in negative:
                result.append(subpath)
            else:
                result += request_differences(positive[key], negative[key], subpath)
        return result
    if type(positive) is list and type(negative) is list:
        result = []
        for index in range(max(len(positive), len(negative))):
            subpath = path + "/" + str(index)
            if index >= len(positive) or index >= len(negative):
                result.append(subpath)
            else:
                result += request_differences(positive[index], negative[index], subpath)
        return result
    return [] if positive == negative and type(positive) is type(negative) else [path]


def comparison(positive, negative, factor, expected):
    """Accept only the intended request: the right path with a wrong value is a second factor."""
    differences = request_differences(positive, negative)
    if differences != [factor] or not base.formats.equal(negative, expected):
        raise ValueError("rtt_control_not_single_mutation")
    return {"positive_request": positive, "negative_request": negative,
            "differences": differences, "single_factor": factor}


def initialize_control_git(source):
    subprocess.run(["git", "init", "-q", str(source)], check=True, capture_output=True,
                   env=sources.git_environment())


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


def _bootstrap_expectation(mode, positive):
    expected = deepcopy(positive)
    if mode == MISSING_LIBRARY:
        masks = expected["HostConfig"]["MaskedPaths"]
        masks.append(LIBRARY)
        return f"/HostConfig/MaskedPaths/{len(masks) - 1}", expected
    expected["Cmd"][-1] += "-foreign"
    return f"/Cmd/{len(expected['Cmd']) - 1}", expected


def bootstrap_controls(prefix):
    rows, positive = [], None
    for mode in ("positive", MISSING_LIBRARY, "identity-mismatch"):
        identity = base._identity(prefix + "-" + mode)
        output = base.WORK / CHECK_DIRECTORY / identity
        payload = rtt.request(identity, output, uid=os.getuid(), gid=os.getgid())
        assert payload["HostConfig"]["Devices"] == [] and "/sys" in payload["HostConfig"]["MaskedPaths"]
        if mode == MISSING_LIBRARY:
            payload["HostConfig"]["MaskedPaths"].append(LIBRARY)
        elif mode == "identity-mismatch":
            payload["Cmd"][-1] = identity + "-foreign"
        normalized = normalize_request(payload, identity, output)
        proof = {}
        if positive is None:
            positive = normalized
        else:
            proof = comparison(positive, normalized, *_bootstrap_expectation(mode, positive))
        output, row, raw = capture(identity, payload)
        passed, reason = bootstrap_verdict(mode, identity, output, row, raw)
        row.update(kind=mode, qualified=bool(passed), reason=reason, comparison=proof)
        rows.append(row)
        if not passed:
            break
    return {"schema": "issue199-production-bootstrap-controls-v2", "checks": rows,
            "all_passed": len(rows) == 3 and all(row["qualified"] for row in rows),
            "scope": "exact production argv/environment; no mapped devices/discovery, no dispatch or timing"}


def bootstrap_verdict(mode, identity, output, row, raw):
    if mode == "positive":
        return (row["execution"]["exit"] == 1 and b"No chips detected in the cluster" in raw
                and (output / ("native-" + identity) / "result").is_dir()
                and (output / "runtime-layout.json").is_file()), "actual native zero-chip refusal after successful production bootstrap"
    reason = "rtt_runtime_dependency" if mode == MISSING_LIBRARY else "rtt_runtime_identity"
    return (row["execution"]["exit"] != 0 and reason.encode() in raw
            and not (output / "runtime-layout.json").exists()
            and not (output / ("native-" + identity)).exists()), reason


def file_inventory(root):
    return {path.relative_to(root).as_posix(): base.digest(os.fsencode(os.readlink(path)) if path.is_symlink() else path.read_bytes())
            for path in root.rglob("*") if path.is_file() or path.is_symlink()}


def inventory_summary(value):
    return {"files": len(value), "sha256": base.digest(json.dumps(value, sort_keys=True).encode())}


def _mutated_snapshot(snapshot, storage, mode, root_role, relative):
    changed = storage / mode / root_role
    shutil.copytree(snapshot / root_role, changed, symlinks=True)
    target = changed / relative
    mode_transition = None
    if mode == "unlistable-harness":
        original_mode = S_IMODE(target.stat().st_mode)
        mode_transition = {"path": relative, "before": oct(original_mode), "after": oct(0)}
        before, after = file_inventory(snapshot / root_role), file_inventory(changed)
        mutations = sorted(name for name in before.keys() | after.keys()
                           if before.get(name) != after.get(name))
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((target.read_bytes() if target.exists() else b"") + b"\n// single input mutation\n")
        before, after = file_inventory(snapshot / root_role), file_inventory(changed)
        mutations = sorted(name for name in before.keys() | after.keys() if before.get(name) != after.get(name))
        assert mutations == [relative]
    if mode == "ignored-shadow":
        # Git metadata is OUTSIDE the mounted compiler snapshot.
        metadata = storage / "ignore-check"
        metadata.mkdir()
        initialize_control_git(metadata)
        (metadata / ".git/info/exclude").write_text("/fabric_fixture.hpp\n")
        subprocess.run(["git", "--git-dir", str(metadata / ".git"), "--work-tree", str(changed),
                        "check-ignore", "-q", relative], check=True, env=sources.git_environment())
    return changed, before, after, mutations, mode_transition


def _build_control_request(original, compile_attempt, identity, output, root_role, changed):
    payload = deepcopy(original)
    marker = "ISSUE199_COMPILE_ATTEMPT="
    payload["Env"] = [marker + identity if entry == marker + compile_attempt else entry
                      for entry in payload["Env"]]
    binds = payload["HostConfig"]["Binds"]
    changed_index = None
    for index, binding in enumerate(binds):
        if binding.endswith(":/capture:rw"):
            binds[index] = f"{output}:/capture:rw"
        elif binding.endswith(f":/{root_role}:ro"):
            binds[index] = f"{changed}:/{root_role}:ro"
            changed_index = index
    return payload, f"/HostConfig/Binds/{changed_index}"


def build_controls(prefix, compile_attempt):
    positive = base.ROOT / QUALIFICATION_DIRECTORY / compile_attempt
    proof = json.loads((positive / "compile-report.json").read_bytes())
    rtt.validate_compile_proof(proof)
    snapshot = positive.with_name(positive.name + "-inputs")
    storage = base.ROOT / QUALIFICATION_DIRECTORY / prefix
    storage.mkdir(mode=0o700)
    original = json.loads((positive / "sandbox-request.json").read_bytes())
    normalized_positive = normalize_request(original, compile_attempt, positive)
    rows = []
    cases = (("ignored-shadow", "source", "fabric_fixture.hpp", "rtt_source_extra"),
             ("git-metadata", "source", ".git/unverified", "rtt_source_extra"),
             ("gitlink-extra", "source", "tt_metal/third_party/tracy/shadow.hpp", "rtt_source_extra"),
             ("googletest-byte", "deps", "googletest/googletest/include/gtest/gtest.h", "rtt_source_bytes"),
             ("deps-extra-root", "deps", "unexpected-root/header.hpp", "rtt_dependency_root"),
             ("unlistable-harness", "harness", "enodia/tt/bench/issue199", "rtt_source_walk"))
    for mode, root_role, relative, reason in cases:
        changed, before, after, mutations, mode_transition = _mutated_snapshot(
            snapshot, storage, mode, root_role, relative)
        identity = base._identity(prefix + "-" + mode)
        output = base.WORK / CHECK_DIRECTORY / identity
        payload, factor = _build_control_request(original, compile_attempt, identity, output, root_role, changed)
        normalized = normalize_request(payload, identity, output)
        expected = deepcopy(normalized_positive)
        bind_index = int(factor.rsplit("/", 1)[1])
        expected["HostConfig"]["Binds"][bind_index] = f"{changed}:/{root_role}:ro"
        pair = comparison(normalized_positive, normalized, factor, expected)
        try:
            if mode_transition is not None:
                (changed / mode_transition["path"]).chmod(0)
            output, row, raw = capture(identity, payload)
        finally:
            if mode_transition is not None:
                (changed / mode_transition["path"]).chmod(int(mode_transition["before"], 8))
        passed = (row["execution"]["exit"] != 0 and reason.encode() in raw
                  and not (output / "offline-inputs").exists() and not (output / "host").exists())
        row.update(kind=mode, qualified=bool(passed), reason=reason, before_any_compile=True,
                   comparison=pair, inventory_mutations=mutations,
                   positive_inventory=before, negative_inventory=after,
                   mode_transition=mode_transition, refusal_reason=reason)
        rows.append(row)
        if not passed:
            break
    return {"schema": "issue199-closed-input-controls-v2", "positive_attempt": compile_attempt,
            "positive_proof_sha256": base.digest((positive / "compile-report.json").read_bytes()),
            "checks": rows, "all_passed": len(rows) == len(cases) and all(row["qualified"] for row in rows),
            "scope": "strict snapshot single-file mutations; no compiler/worker/device execution in negatives"}


def _public_strings(value):
    if isinstance(value, str):
        return value.replace(str(base.ROOT.resolve()), "{worktree}")
    if isinstance(value, list):
        return [_public_strings(child) for child in value]
    if isinstance(value, dict):
        return {key: _public_strings(child) for key, child in value.items()}
    return value


def _public_record(raw, raw_path, *, compact_inventory=False):
    public = deepcopy(raw)
    public = _public_strings(public)
    if compact_inventory:
        for row, raw_row in zip(public["checks"], raw["checks"], strict=True):
            for key in ("positive_inventory", "negative_inventory"):
                row[key] = inventory_summary(raw_row[key])
    public["private_original_sha256"] = base.digest(raw_path.read_bytes())
    public["public_copy_policy"] = (
        "Raw request pairs and inventory contents retained under out/; public record keeps normalized pairs, "
        "inventory counts, hashes, and differences")
    return public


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
    raw_bootstrap = output / "bootstrap.raw.json"
    base.publish(raw_bootstrap, bootstrap)
    base.publish(output / "bootstrap.json", _public_record(bootstrap, raw_bootstrap))
    if not bootstrap["all_passed"]:
        return 2
    build = build_controls(prefix + "-build", args.compile_attempt)
    raw_build = output / "build-inputs.raw.json"
    base.publish(raw_build, build)
    base.publish(output / "build-inputs.json", _public_record(build, raw_build, compact_inventory=True))
    return 0 if build["all_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
