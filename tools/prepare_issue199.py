"""Run only the pinned board-free compiler sandbox, retaining all output under out/."""
from __future__ import annotations

import argparse
import os
import subprocess

from enodia.tt.bench import issue30 as base
from enodia.tt.bench import issue199 as rtt
from enodia.tt.bench import issue199_sources as sources

SOURCE_SNAPSHOT = "source"
HARNESS_SNAPSHOT = "harness"
DEPS_SNAPSHOT = "deps"


def stage_source_inventory(output):
    inventory = output / "source-inventory"
    umd_relative = "tt_metal/third_party/umd"
    sources.export_inventory(base.SOURCE_ROOT, base.SOURCE_ROOT / umd_relative, inventory)
    deps = base.ROOT / "out/issue199/deps"
    sources.export_dependencies(deps, inventory)
    snapshot = output.with_name(output.name + "-inputs")
    snapshot.mkdir(mode=0o700)
    sources.copy_tree(base.SOURCE_ROOT, inventory / "metal.tree", snapshot / SOURCE_SNAPSHOT)
    sources.copy_tree(base.SOURCE_ROOT / umd_relative, inventory / "umd.tree", snapshot / SOURCE_SNAPSHOT / umd_relative)
    for role in sources.DEPENDENCY_PINS:
        sources.copy_tree(deps / role, inventory / (role + ".tree"), snapshot / DEPS_SNAPSHOT / role)
    sources.copy_harness(base.ROOT, snapshot / HARNESS_SNAPSHOT)
    sources.verify_snapshot(snapshot / SOURCE_SNAPSHOT, snapshot / SOURCE_SNAPSHOT / umd_relative, inventory)
    sources.verify_dependencies(snapshot / DEPS_SNAPSHOT, inventory, snapshot=True)
    sources.verify_harness(snapshot / HARNESS_SNAPSHOT)
    return snapshot


def validate_completion(state, client_exit, output, identity):
    if (state.get("Status") != "exited" or state.get("Running") is not False
            or type(state.get("ExitCode")) is not int or state["ExitCode"] != 0):
        raise ValueError("rtt_compile_state")
    if type(client_exit) is not int or client_exit != 0:
        raise ValueError("rtt_compile_attach")
    try:
        report = base.formats.load(base._read(output / "compile-report.json", output))
    except (OSError, ValueError) as exc:
        raise ValueError("rtt_compile_report") from exc
    if type(report) is not dict or report.get("attempt") != identity:
        raise ValueError("rtt_compile_attempt")
    if (report.get("schema") != "issue199-board-free-compile-v1"
            or report.get("all_passed") is not True or report.get("device_free") is not True
            or report.get("inputs_unchanged") is not True):
        raise ValueError("rtt_compile_report")
    rtt.compile_inventory(report)
    sources.validate_provenance(report, base.ROOT)
    if base.digest(base._read(output / "host/issue199_rtt", output, limit=64 * 1024 * 1024)) != report.get("binary_sha256"):
        raise ValueError("rtt_compile_binary")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", required=True)
    args = parser.parse_args()
    identity = base._identity(args.attempt)
    output = base.ROOT / "out/issue199" / identity
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    snapshot = stage_source_inventory(output)
    assets = base.ROOT / "out/issue199/assets"
    assets.mkdir(exist_ok=True)
    payload = base.request("B", identity, assets, output, uid=os.getuid(), gid=os.getgid())
    payload["Cmd"] = ["python3", "/harness/tools/check_issue199.py"]
    payload["Env"] += ["ISSUE199_COMPILE_ATTEMPT=" + identity]
    binds = payload["HostConfig"]["Binds"]
    payload["HostConfig"]["Binds"] = [binding for binding in binds
                                      if not binding.endswith((":/source:ro", ":/harness:ro"))]
    payload["HostConfig"]["Binds"] += [f"{snapshot / role}:/{role}:ro" for role in (SOURCE_SNAPSHOT, HARNESS_SNAPSHOT, DEPS_SNAPSHOT)]
    payload["HostConfig"]["Binds"].append(f"{output / 'source-inventory'}:/capture/source-inventory:ro")
    assert payload["HostConfig"]["Devices"] == []
    base.publish(output / "sandbox-request.json", payload)
    name = "issue199-board-free-" + identity
    created = base._api("POST", "containers/create?name=" + name, payload, timeout=10)
    cid = base._container_id(created["Id"])
    try:
        base.publish(output / "create-response.json", created)
        with (output / "sandbox.stdout").open("xb") as stdout, (output / "sandbox.stderr").open("xb") as stderr:
            client = subprocess.run([*base.DOCKER_CLI, "start", "-a", cid], stdout=stdout, stderr=stderr,
                                    env=base._docker_environment(), timeout=600, check=False)
        inspected = base._api("GET", "containers/" + cid + "/json", timeout=5)
        state = inspected["State"]
        base.publish(output / "sandbox-state.json", {"state": state, "client_exit": client.returncode})
        result = validate_completion(state, client.returncode, output, identity)
    finally:
        # Identified, task-owned, device-free container only; never delete others.
        base._api("DELETE", "containers/" + cid + "?force=1", timeout=10)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
