"""Verify actual build-input bytes against frozen public Git tree inventories.

Git SHA-1 here is only the Git blob object format, not a new security primitive.
The complete inventory is anchored by SHA-256 and an immutable revision.
"""
from __future__ import annotations

import hashlib
import os
import re
import subprocess

COMPILE_INPUTS = ("enodia/tt/bench/issue199/echo.cpp", "enodia/tt/bench/issue199/host.cpp",
                  "enodia/tt/bench/issue199/CMakeLists.txt", "tools/check_issue199.py",
                  "enodia/tt/bench/issue196_compile.py", "enodia/tt/bench/issue196_compile_manifest.json",
                  "enodia/tt/bench/issue30_build/CMakeLists.txt", "enodia/tt/bench/issue30_runtime.py",
                  "enodia/tt/bench/issue120_runtime.py", "enodia/tt/bench/issue120/native_result_io.hpp",
                  "enodia/tt/bench/issue199/jit_sequence.hpp", "enodia/tt/bench/issue199_sources.py")
SOURCE_BYTES_REASON = "rtt_source_bytes"
PINS = {
    "metal": ("d9a68815f5fcf08a5bfbffb6f1f811823fba8edd",
              "ebfbe2a183d8d70c9e698279c70118db216bd4c8113642a6d5aa05e1b004b010"),
    "umd": ("bc77ac2f7382ffeb9fa5430055f0854d53979489",
            "6a385957e0c4e604e86a8aad7d66bd272090fe5cb80945c2246d4ad0f3c47eda")}


def validate_attempt(value):
    if type(value) is not str or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,79}", value):
        raise ValueError("unsafe attempt identity")
    return value


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


def git_tree(path, pin):
    return subprocess.check_output(["git", "-C", str(path), "ls-tree", "-rz", pin])


def export_inventory(metal, umd, output):
    roots = {"metal": metal, "umd": umd}
    for role, root in roots.items():
        if (git(root, "rev-parse", "HEAD") != PINS[role][0]
                or git(root, "status", "--porcelain", "--untracked-files=all")):
            raise ValueError("rtt_source_clean")
    output.mkdir(mode=0o700)
    for role, root in roots.items():
        raw = git_tree(root, PINS[role][0])
        if hashlib.sha256(raw).hexdigest() != PINS[role][1]:
            raise ValueError("rtt_source_inventory")
        with (output / (role + ".tree")).open("xb") as stream:
            stream.write(raw)
    return verify_inventory(metal, umd, output)


def _blob(root, row):
    metadata, name = row.split(b"\t", 1)
    mode, kind, oid = metadata.split()
    if mode == b"160000" and kind == b"commit":
        return False  # UMD is independently verified; other gitlinks are not built here.
    path = root / os.fsdecode(name)
    if (not path.resolve().is_relative_to(root.resolve()) or name.startswith(b"/")
            or b".." in name.split(b"/")):
        raise ValueError(SOURCE_BYTES_REASON)
    if mode == b"120000" and path.is_symlink():
        raw = os.fsencode(os.readlink(path))
    elif mode in (b"100644", b"100755") and path.is_file() and not path.is_symlink():
        raw = path.read_bytes()
    else:
        raise ValueError(SOURCE_BYTES_REASON)
    header = b"blob " + str(len(raw)).encode() + b"\0"
    actual = hashlib.sha1(header + raw, usedforsecurity=False).hexdigest().encode()
    if kind != b"blob" or actual != oid:
        raise ValueError(SOURCE_BYTES_REASON)
    return True


def verify_inventory(metal, umd, inventory):
    result = {}
    for role, root in (("metal", metal), ("umd", umd)):
        raw = (inventory / (role + ".tree")).read_bytes()
        if hashlib.sha256(raw).hexdigest() != PINS[role][1] or not raw.endswith(b"\0"):
            raise ValueError("rtt_source_inventory")
        count = sum(_blob(root, row) for row in raw[:-1].split(b"\0"))
        result[role] = {"commit": PINS[role][0], "tree_sha256": PINS[role][1], "verified_files": count}
    return result
