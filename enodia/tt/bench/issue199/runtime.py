"""Fixed runtime bootstrap for the B4-L0 binary; no accelerator imports."""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from enodia.tt.bench import issue30_runtime as runtime
from enodia.tt.bench.issue199_sources import validate_attempt


def main():
    try:
        if len(sys.argv) != 2:
            raise ValueError("one identity argument required")
        identity = validate_attempt(sys.argv[1])
        if identity != validate_attempt(os.environ.get("ISSUE199_ATTEMPT", "")):
            raise ValueError("identity differs from sealed request")
    except ValueError as exc:
        raise ValueError("rtt_runtime_identity") from exc
    try:
        root = runtime.prepare()
    except (OSError, ValueError) as exc:
        raise ValueError("rtt_runtime_dependency") from exc
    os.environ["TT_METAL_RUNTIME_ROOT"] = str(root)
    directory = runtime.CAPTURE / ("native-" + identity) / "result"
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    binary = "/assets/issue199_rtt"
    os.execv(binary, [binary, identity, "--gtest_filter=Issue199Fabric.TestEchoRTT",
                      "--gtest_output=xml:/capture/native/gtest.xml"])


if __name__ == "__main__":
    main()
