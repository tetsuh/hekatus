"""Verify actual build-input bytes against frozen public Git tree inventories.

Git SHA-1 here is only the Git blob object format, not a new security primitive.
The complete inventory is anchored by SHA-256 and an immutable revision.
"""
from __future__ import annotations

import hashlib
import json
import os
import posixpath
import re
import shutil
import stat
import subprocess

COMPILE_INPUTS = ("enodia/tt/bench/issue199/echo.cpp", "enodia/tt/bench/issue199/host.cpp",
                  "enodia/tt/bench/issue199/CMakeLists.txt", "tools/check_issue199.py",
                  "enodia/tt/bench/issue196_compile.py", "enodia/tt/bench/issue196_compile_manifest.json",
                  "enodia/tt/bench/issue30_build/CMakeLists.txt", "enodia/tt/bench/issue30_runtime.py",
                  "enodia/tt/bench/issue120_runtime.py", "enodia/tt/bench/issue120/native_result_io.hpp",
                  "enodia/tt/bench/issue199/jit_sequence.hpp", "enodia/tt/bench/issue199_sources.py",
                  "enodia/tt/bench/issue199/runtime.py", "enodia/tt/bench/issue199/clock.hpp",
                  "docs/measurements/issue196/offline-inputs.tar.gz",
                  "docs/measurements/issue196/official-smoke-source.txt",
                  "docs/measurements/2026-11-24-issue30-b-smoke/B-native-evidence.tar.gz")
SOURCE_BYTES_REASON = "rtt_source_bytes"
COMPILE_SOURCES_REASON = "rtt_compile_sources"
CASE_SLOT = "{case}"
DEPENDENCY_PATH_REASON = "rtt_compile_dependency"
COMPILE_SCOPE = "object compilation and host link only; no dispatch, ELF firmware link or timing claim"
COMPILE_ALLOWED_ROOTS = ("/harness", "/capture", "/source", "/opt/tenstorrent/sfpi",
                        "/opt/venv/lib/python3.12/site-packages/ttnn")
HOST_COMMANDS = {
    "host_configure": ("cmake", "-S", "/harness/enodia/tt/bench/issue199", "-B", "/capture/host",
                       "-G", "Ninja", "-DCMAKE_CXX_COMPILER=/usr/bin/c++", "-DCMAKE_BUILD_TYPE=Release"),
    "host_build": ("cmake", "--build", "/capture/host", "--target", "issue199_rtt", "--parallel", "2")}
PINS = {
    "metal": ("d9a68815f5fcf08a5bfbffb6f1f811823fba8edd",
              "ebfbe2a183d8d70c9e698279c70118db216bd4c8113642a6d5aa05e1b004b010"),
    "umd": ("bc77ac2f7382ffeb9fa5430055f0854d53979489",
            "6a385957e0c4e604e86a8aad7d66bd272090fe5cb80945c2246d4ad0f3c47eda")}

DEPENDENCY_PINS = {
    "enchantum": ("8ca5b0eb7e7ebe0252e5bc6915083f1dd1b8294e", "8a664ced131188c0545592601aad2c986a0098b226a624a7a4954f3bc9ee5e0f"),
    "fmt": ("123913715afeb8a437e6388b4473fcc4753e1c9a", "a3a096cc3135bbb534a27e0fffa6d399d9b4282e5cb6f8bebcf30b2ab00df2c1"),
    "googletest": ("b796f7d44681514f58a683a3a71ff17c94edb0c1", "ba7eeea8f2de06e65d2b424d3a089422c87cfdad80f7735662a497d899b216f0"),
    "json": ("9cca280a4d0ccf0c08f47a99aa71d1b0e52f8d03", "2a9391f4fb9775e87ae994395672831d29d8496026a536031f6deab453cd07a8"),
    "reflect": ("1dbce7ae71fc1d32ad786642d9f1e1994a3efafe", "8d5b6c6e8d39896cb0059f5e1ee1b94824e3ebb966a84f549b5258c7d90625d5"),
    "spdlog": ("48bcf39a661a13be22666ac64db8a7f886f2637e", "a37bf6ebd29b3c76ca11ad6135edb0353f869939df7378072f0b541253364b05"),
    "tt-logger": ("359183f6549c65f8b1a4aee7940fa9d966c2b626", "a91c04366aed14a90e57399ca2ca81c2273738f9d65c7c04c1b9f618f9c5cd32")}


def _compiler_case(request):
    argv = request.get("argv")
    if type(argv) is not list or argv.count("-o") != 1 or argv.index("-o") + 1 >= len(argv):
        raise ValueError("rtt_compile_control")
    output = argv[argv.index("-o") + 1]
    if output == CASE_SLOT + "/brisc/kernel.o":
        return CASE_SLOT
    match = re.fullmatch(r"(/capture/offline-inputs/[^/]+)/brisc/kernel\.o", output, re.ASCII)
    if match is None:
        raise ValueError("rtt_compile_control")
    return match.group(1)


def _compiler_control_view(request):
    case = _compiler_case(request)
    include = request.get("generated_include")
    prefix, suffix = '#include "', '"\n'
    if type(include) is not str or not include.startswith(prefix) or not include.endswith(suffix):
        raise ValueError("rtt_compile_control")
    included = include[len(prefix):-len(suffix)]
    if case == CASE_SLOT:
        if request.get("cwd") != CASE_SLOT + "/brisc":
            raise ValueError("rtt_compile_control")
        match = re.fullmatch(r"/capture/offline-inputs/[^/]+(/echo\.cpp)", included, re.ASCII)
        if match is None:
            raise ValueError("rtt_compile_control")
        included = CASE_SLOT + match.group(1)
    elif included == case + "/echo.cpp" and request.get("cwd") == case + "/brisc":
        included = CASE_SLOT + "/echo.cpp"
    else:
        raise ValueError("rtt_compile_control")
    view = dict(request)
    view["argv"] = [_replace_case_path(value, case) for value in request["argv"]]
    view["cwd"] = _replace_case_path(view.get("cwd", ""), case)
    view["generated_include"] = prefix + included + suffix
    return view


def _replace_case_path(value, case):
    if value == case or value.startswith(case + "/"):
        return CASE_SLOT + value[len(case):]
    return value


def compiler_control(positive, negative):
    """Retain actual compiler inputs, differing in one API token."""
    fields = {"argv", "cwd", "environment", "source", "generated_include",
              "clock_header_sha256", "descriptor_sha256"}
    if (type(positive) is not dict or type(negative) is not dict
            or set(positive) != fields or set(negative) != fields):
        raise ValueError("rtt_compile_control")
    before, after = positive["source"], negative["source"]
    if (type(before) is not str or type(after) is not str
            or before.count("fabric_set_unicast_route<false>") != 1
            or after != before.replace("fabric_set_unicast_route<false>", "issue199_missing_api<false>")):
        raise ValueError("rtt_compile_control")
    try:
        left = json.dumps(_compiler_control_view(positive) | {"source": None},
                          sort_keys=True, allow_nan=False)
        right = json.dumps(_compiler_control_view(negative) | {"source": None},
                           sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("rtt_compile_control") from exc
    if left != right:
        raise ValueError("rtt_compile_control")
    return {"positive_request": positive, "negative_request": negative,
            "differences": ["/source"], "single_factor": "one missing API token"}


def missing_api_refused(stderr, kernel):
    """True only for the compiler's own undeclared-name error, not a source excerpt."""
    pattern = (rb"^" + re.escape(os.fsencode(kernel))
               + rb":\d+:\d+: error: 'issue199_missing_api' was not declared in this scope$")
    return re.search(pattern, stderr, re.MULTILINE) is not None


def echo_case(value, role):
    from copy import deepcopy

    case = deepcopy(next(case for case in value["cases"] if case["id"] == "captured-rx"))
    case["id"] = "echo-role-" + str(role)
    case["kernel"] = "/harness/enodia/tt/bench/issue199/echo.cpp"
    case["origin"] = "pinned BRISC/Watcher/NOC0 options; new role-only compile vector"
    case["defines"] = [x for x in case["defines"]
                       if not x.startswith(("FULL_KERNEL_NAME=", "KERNEL_COMPILE_TIME_ARGS="))]
    case["defines"] += ['FULL_KERNEL_NAME="issue199_echo/role' + str(role) + '/"',
                         "KERNEL_COMPILE_TIME_ARGS=" + str(role)]
    return case


def compile_argv(value, case, root, output_root):
    from enodia.tt.bench import issue196_compile as old

    working = output_root / case["id"] / case["processor"]
    return [old.COMPILER, *old.options(value, case, root), "-c",
            "-o", str(working / "kernel.o"), str(root / old.driver(case)),
            "-MF", str(working / "kernel.d")]


def normalized_compile_argv(argv, identity):
    """The producer's sole argv normalization: its own case directory."""
    if (type(identity) is not str or not re.fullmatch(r"echo-(?:role-[01]|missing-api)", identity)
            or type(argv) is not list or any(type(arg) is not str for arg in argv)):
        raise ValueError("rtt_compile_argv_binding")
    directory = "/capture/offline-inputs/" + identity
    for flag, name in (("-o", "kernel.o"), ("-MF", "kernel.d")):
        if (argv.count(flag) != 1 or argv.index(flag) + 1 >= len(argv)
                or argv[argv.index(flag) + 1] != directory + "/brisc/" + name):
            raise ValueError("rtt_compile_argv_binding")
    normalized = []
    for arg in argv:
        if arg == directory:
            normalized.append(CASE_SLOT)
        elif arg.startswith(directory + "/"):
            normalized.append(CASE_SLOT + arg[len(directory):])
        else:
            normalized.append(arg)
    return normalized


def validate_attempt(value):
    if type(value) is not str or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,79}", value):
        raise ValueError("unsafe attempt identity")
    return value


def git_environment():
    """Do not let inherited Git location/configuration redirect a verifier."""
    return {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True,
                                   env=git_environment()).strip()


def git_tree(path, pin):
    return subprocess.check_output(["git", "-C", str(path), "ls-tree", "-rz", pin],
                                   env=git_environment())


def export_inventory(metal, umd, output):
    return _export({"metal": metal, "umd": umd}, PINS, output)


def export_dependencies(deps, output):
    return _export({role: deps / role for role in DEPENDENCY_PINS}, DEPENDENCY_PINS, output)


def _export(roots, pins, output):
    for role, root in roots.items():
        if (git(root, "rev-parse", "HEAD") != pins[role][0]
                or git(root, "status", "--porcelain", "--untracked-files=all")):
            raise ValueError("rtt_source_clean")
    output.mkdir(mode=0o700, exist_ok=True)
    for role, root in roots.items():
        raw = git_tree(root, pins[role][0])
        if hashlib.sha256(raw).hexdigest() != pins[role][1]:
            raise ValueError("rtt_source_inventory")
        with (output / (role + ".tree")).open("xb") as stream:
            stream.write(raw)
    return _verify(roots, pins, output)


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
    return _verify({"metal": metal, "umd": umd}, PINS, inventory)


def verify_snapshot(metal, umd, inventory):
    """Strict compiler closure; the sole graft is independently verified UMD."""
    return _verify({"metal": metal, "umd": umd}, PINS, inventory, snapshot=True,
                   graft=umd.relative_to(metal).as_posix() if umd.is_relative_to(metal) else None)


def verify_dependencies(deps, inventory, *, snapshot=False):
    if snapshot:
        _verify_dependency_root(deps)
    return _verify({role: deps / role for role in DEPENDENCY_PINS}, DEPENDENCY_PINS,
                   inventory, snapshot=snapshot)


def _verify_dependency_root(deps):
    try:
        entries = {entry.name: entry for entry in os.scandir(deps)}
    except OSError as exc:
        raise ValueError("rtt_dependency_root") from exc
    expected = set(DEPENDENCY_PINS)
    if set(entries) != expected or any(not entry.is_dir(follow_symlinks=False) for entry in entries.values()):
        raise ValueError("rtt_dependency_root")


def _verify(roots, pins, inventory, *, snapshot=False, graft=None):
    result = {}
    for role, root in roots.items():
        raw = (inventory / (role + ".tree")).read_bytes()
        if hashlib.sha256(raw).hexdigest() != pins[role][1] or not raw.endswith(b"\0"):
            raise ValueError("rtt_source_inventory")
        rows = raw[:-1].split(b"\0")
        count = sum(_blob(root, row) for row in rows)
        if snapshot:
            _closed_snapshot(root, rows, graft=graft if role == "metal" else None)
        else:
            _closed_tree(root, rows)
        result[role] = {"commit": pins[role][0], "tree_sha256": pins[role][1], "verified_files": count}
    return result


def _closed_tree(root, rows):
    allowed = {os.fsdecode(row.split(b"\t", 1)[1]) for row in rows}
    skipped = {os.fsdecode(row.split(b"\t", 1)[1]) for row in rows if row.startswith(b"160000 ")}
    skipped.add(".git")
    for parent, directories, files in os.walk(root, followlinks=False):
        directory = type(root)(parent)
        directories[:] = [name for name in directories if (directory / name).relative_to(root).as_posix() not in skipped]
        links = [name for name in directories if (directory / name).is_symlink()]
        for name in files + links:
            relative = (directory / name).relative_to(root).as_posix()
            if relative not in allowed and relative not in skipped:
                raise ValueError("rtt_source_extra")


def _snapshot_parents(root, allowed, graft):
    parents = set()
    for name in allowed | ({graft} if graft else set()):
        parent = type(root)(name).parent
        while parent.as_posix() != ".":
            parents.add(parent.as_posix())
            parent = parent.parent
    return parents


def _snapshot_directory(path, root, allowed, parents, graft):
    relative = path.relative_to(root).as_posix()
    if relative == graft and not path.is_symlink():
        return True  # Verified separately, strictly, as UMD.
    permitted = allowed if path.is_symlink() else parents
    if relative not in permitted:
        raise ValueError("rtt_source_extra")
    return False


def _snapshot_walk_error(error):
    raise ValueError("rtt_source_walk") from error


def _closed_snapshot(root, rows, *, graft=None):
    allowed = {os.fsdecode(row.split(b"\t", 1)[1]) for row in rows
               if not row.startswith(b"160000 ")}
    parents = _snapshot_parents(root, allowed, graft)
    for parent, directories, files in os.walk(root, followlinks=False, onerror=_snapshot_walk_error):
        directory = type(root)(parent)
        directories[:] = [name for name in directories
                          if not _snapshot_directory(directory / name, root, allowed, parents, graft)]
        if any((directory / name).relative_to(root).as_posix() not in allowed for name in files):
            raise ValueError("rtt_source_extra")


def copy_tree(root, inventory, output):
    output.mkdir(mode=0o700, parents=True)
    for row in inventory.read_bytes()[:-1].split(b"\0"):
        metadata, name = row.split(b"\t", 1)
        if metadata.startswith(b"160000 "):
            continue
        source, target = root / os.fsdecode(name), output / os.fsdecode(name)
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_symlink():
            target.symlink_to(os.readlink(source))
        else:
            shutil.copy2(source, target)


def copy_harness(root, output, names=COMPILE_INPUTS):
    output.mkdir(mode=0o700)
    for name in names:
        source, target = root / name, output / name
        if source.is_symlink() or not source.is_file() or not source.resolve().is_relative_to(root.resolve()):
            raise ValueError(COMPILE_SOURCES_REASON)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    if input_digests(root, names) != input_digests(output, names):
        raise ValueError(COMPILE_SOURCES_REASON)


def verify_harness(root):
    allowed = set(COMPILE_INPUTS)
    parents = _snapshot_parents(root, allowed, None)
    found = set()
    try:
        walker = os.walk(root, followlinks=False, onerror=_snapshot_walk_error)
        for parent, directories, files in walker:
            directory = type(root)(parent)
            for name in directories:
                path = directory / name
                _snapshot_directory(path, root, allowed, parents, None)
                if path.is_symlink():
                    raise ValueError("rtt_source_extra")
            for name in files:
                path = directory / name
                relative = path.relative_to(root).as_posix()
                mode = os.stat(path, follow_symlinks=False).st_mode
                if relative not in allowed or not stat.S_ISREG(mode):
                    raise ValueError("rtt_source_extra")
                found.add(relative)
    except OSError as exc:
        raise ValueError("rtt_source_walk") from exc
    if found != allowed:
        raise ValueError("rtt_source_extra")


def require_dependency_path(value):
    """Lexical rule shared by producer and judge; never consults the judging host's files."""
    if (type(value) is not str or "\0" in value or not value.startswith("/")
            or posixpath.normpath(value) != value
            or not any(value.startswith(root + "/") for root in COMPILE_ALLOWED_ROOTS)):
        raise ValueError(DEPENDENCY_PATH_REASON)
    return value


def resolve_dependency(name, cwd):
    """Producer side: resolve inside the sandbox, then apply the shared rule."""
    path = (cwd / name).resolve()
    if not path.is_file():
        raise ValueError(DEPENDENCY_PATH_REASON)
    return require_dependency_path(path.as_posix())


def input_digests(root, names=COMPILE_INPUTS):
    return [{"path": name, "sha256": hashlib.sha256((root / name).read_bytes()).hexdigest()} for name in names]


def validate_provenance(proof, root):
    if proof.get("inputs") != input_digests(root) or proof.get("include_roots_closed") is not True:
        raise ValueError(COMPILE_SOURCES_REASON)
    _verification_field(proof.get("source_verification"), PINS, COMPILE_SOURCES_REASON)
    _verification_field(proof.get("dependency_verification"), DEPENDENCY_PINS, "rtt_compile_dependencies")


def _verification_field(value, pins, reason):
    if type(value) is not dict or set(value) != set(pins):
        raise ValueError(reason)
    for role, (pin, tree) in pins.items():
        row = value[role]
        if (type(row) is not dict or set(row) != {"commit", "tree_sha256", "verified_files"}
                or row.get("commit") != pin or row.get("tree_sha256") != tree
                or type(row.get("verified_files")) is not int or row["verified_files"] <= 0):
            raise ValueError(reason)
