"""Fixed runtime bootstrap for the B4-L0 binary; no accelerator imports."""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from enodia.tt.bench import issue30_runtime as runtime


def main():
    from enodia.tt.bench.issue30 import _identity
    identity = _identity(sys.argv[1])
    root = runtime.prepare()
    os.environ["TT_METAL_RUNTIME_ROOT"] = str(root)
    directory = runtime.CAPTURE / ("native-" + identity) / "result"
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    binary = "/assets/issue199_rtt"
    os.execv(binary, [binary, identity, "--gtest_filter=Issue199Fabric.TestEchoRTT",
                      "--gtest_output=xml:/capture/native/gtest.xml"])


if __name__ == "__main__":
    main()
