"""Run only the pinned board-free compiler sandbox, retaining all output under out/."""
from __future__ import annotations

import argparse
import os
import subprocess

from enodia.tt.bench import issue30 as base


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", required=True)
    args = parser.parse_args()
    identity = base._identity(args.attempt)
    output = base.ROOT / "out/issue199" / identity
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    assets = base.ROOT / "out/issue199/assets"
    assets.mkdir(exist_ok=True)
    payload = base.request("B", identity, assets, output, uid=os.getuid(), gid=os.getgid())
    payload["Cmd"] = ["python3", "/harness/tools/check_issue199.py"]
    payload["HostConfig"]["Binds"] += [f"{base.ROOT / 'out/issue199/deps'}:/deps:ro"]
    assert payload["HostConfig"]["Devices"] == []
    base.publish(output / "sandbox-request.json", payload)
    name = "issue199-board-free-" + identity
    created = base._api("POST", "containers/create?name=" + name, payload, timeout=10)
    base.publish(output / "create-response.json", created)
    cid = base._container_id(created["Id"])
    try:
        with (output / "sandbox.stdout").open("xb") as stdout, (output / "sandbox.stderr").open("xb") as stderr:
            client = subprocess.run([*base.DOCKER_CLI, "start", "-a", cid], stdout=stdout, stderr=stderr,
                                    env=base._docker_environment(), timeout=600, check=False)
        inspected = base._api("GET", "containers/" + cid + "/json", timeout=5)
        state = inspected["State"]
        base.publish(output / "sandbox-state.json", {"state": state, "client_exit": client.returncode})
        if state["Running"] or type(state["ExitCode"]) is not int:
            raise ValueError("compiler sandbox termination unknown")
    finally:
        # Identified, task-owned, device-free container only; never delete others.
        base._api("DELETE", "containers/" + cid + "?force=1", timeout=10)
    return state["ExitCode"]


if __name__ == "__main__":
    raise SystemExit(main())
