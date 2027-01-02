"""Second operator-authorized correction: real bootstrap and closed build inputs."""
import builtins
import importlib.util
import json
import subprocess
import sys

import pytest

from enodia.tt.bench import issue199 as rtt
from enodia.tt.bench import issue199_sources as sources
from tests.test_issue199 import phase_chain
from tests.test_issue199_fix import compile_report, tree_bytes
from tools import check_issue199 as checker
from tools import prepare_issue199 as launcher


def install_import_control(monkeypatch):
    actual = builtins.__import__
    def no_wrapper(name, globals=None, locals=None, fromlist=(), level=0):
        if (name in ("defusedxml", "enodia.tt.bench.issue30")
                or name.startswith(("defusedxml.", "enodia.tt.bench.issue30."))
                or name == "enodia.tt.bench" and "issue30" in (fromlist or ())):
            raise ImportError("unavailable wrapper/XML dependency")
        return actual(name, globals, locals, fromlist, level)
    monkeypatch.setattr(builtins, "__import__", no_wrapper)


@pytest.mark.parametrize("statement", ["import enodia.tt.bench.issue30", "from enodia.tt.bench import issue30",
                                         "import defusedxml", "from defusedxml import ElementTree"])
def test_module_level_import_regression_is_blocked(tmp_path, monkeypatch, statement):
    # A real positive module, then exactly one inserted forbidden import.
    path = tmp_path / "bootstrap.py"
    path.write_text("import os\n")
    install_import_control(monkeypatch)
    def load():
        spec = importlib.util.spec_from_file_location("bootstrap_control", path)
        spec.loader.exec_module(importlib.util.module_from_spec(spec))
    load()
    path.write_text(statement + "\nimport os\n")
    with pytest.raises(ImportError, match="unavailable wrapper/XML dependency"):
        load()


def bootstrap_fixture(tmp_path, monkeypatch):
    path = rtt.base.ROOT / "enodia/tt/bench/issue199/runtime.py"
    spec = importlib.util.spec_from_file_location("actual_issue199_bootstrap", path)
    mod = importlib.util.module_from_spec(spec)
    install_import_control(monkeypatch)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod.runtime, "CAPTURE", tmp_path)
    calls = []
    def prepare():
        calls.append("prepare")
        return tmp_path / "runtime"
    def execv(binary, argv):
        calls.append((binary, argv))
        raise SystemExit(17)
    monkeypatch.setattr(mod.runtime, "prepare", prepare)
    monkeypatch.setattr(mod.os, "execv", execv)
    monkeypatch.setattr(sys, "argv", [str(path), "issue199-bootstrap"])
    monkeypatch.setenv("ISSUE199_ATTEMPT", "issue199-bootstrap")
    monkeypatch.setenv("TT_METAL_RUNTIME_ROOT", "unprepared-test-sentinel")
    return mod, calls


def test_actual_bootstrap_has_no_xml_dependency(tmp_path, monkeypatch):
    mod, calls = bootstrap_fixture(tmp_path, monkeypatch)
    with pytest.raises(SystemExit) as raised:
        mod.main()
    assert raised.value.code == 17
    assert calls == ["prepare", ("/assets/issue199_rtt", ["/assets/issue199_rtt", "issue199-bootstrap",
                     "--gtest_filter=Issue199Fabric.TestEchoRTT", "--gtest_output=xml:/capture/native/gtest.xml"])]
    assert (tmp_path / "native-issue199-bootstrap/result").is_dir()


@pytest.mark.parametrize("fault", ["mismatch", "missing", "unsafe"])
def test_bootstrap_identity_refuses_before_preparation(tmp_path, monkeypatch, fault):
    mod, calls = bootstrap_fixture(tmp_path, monkeypatch)
    # First demonstrate the same real bootstrap positive, then mutate one input.
    with pytest.raises(SystemExit):
        mod.main()
    calls.clear()
    if fault == "mismatch":
        monkeypatch.setenv("ISSUE199_ATTEMPT", "different-valid-identity")
    elif fault == "missing":
        monkeypatch.delenv("ISSUE199_ATTEMPT")
    else:
        monkeypatch.setattr(sys, "argv", ["runtime", "../unsafe"])
    with pytest.raises(ValueError, match="^rtt_runtime_identity$"):
        mod.main()
    assert calls == []


def test_bootstrap_missing_dependency_refuses_before_exec(tmp_path, monkeypatch):
    mod, calls = bootstrap_fixture(tmp_path, monkeypatch)
    with pytest.raises(SystemExit):
        mod.main()
    calls.clear()
    def missing():
        raise ValueError("missing pinned runtime library")
    monkeypatch.setattr(mod.runtime, "prepare", missing)
    with pytest.raises(ValueError, match="^rtt_runtime_dependency$"):
        mod.main()
    assert calls == []


def test_rtt_identity_environment_is_phase_scoped(tmp_path, monkeypatch):
    identity, output, _, _ = phase_chain(tmp_path, monkeypatch)
    execution = json.loads((output / "execution.json").read_bytes())
    rtt.formats.execution(execution, rtt_identity=identity)
    with pytest.raises(ValueError, match="^execution_provenance$"):
        rtt.formats.execution(execution)  # Historical A/B still reject extra keys.
    original = execution["environment"].copy()
    execution["environment"] = [entry if not entry.startswith("ISSUE199_ATTEMPT=")
                                else "ISSUE199_ATTEMPT=other" for entry in original]
    with pytest.raises(ValueError, match="^execution_provenance$"):
        rtt.formats.execution(execution, rtt_identity=identity)
    execution["environment"] = [entry for entry in original if not entry.startswith("ISSUE199_ATTEMPT=")]
    with pytest.raises(ValueError, match="^execution_provenance$"):
        rtt.formats.execution(execution, rtt_identity=identity)


def test_compiler_output_names_are_shared_constants():
    assert checker.KERNEL_OBJECT == "kernel.o"
    assert checker.KERNEL_DEPENDENCY == "kernel.d"


def test_git_ignored_fixture_refuses_before_snapshot(tmp_path, monkeypatch):
    metal, umd = tmp_path / "metal", tmp_path / "umd"
    metal.mkdir(); umd.mkdir()
    tracked = metal / "tests/common/fabric_fixture.hpp"
    tracked.parent.mkdir(parents=True); tracked.write_bytes(b"// official fixture\n")
    (metal / ".gitignore").write_bytes(b"/fabric_fixture.hpp\n")
    (umd / "umd.hpp").write_bytes(b"// umd\n")
    for root in (metal, umd):
        subprocess.run(["git", "init", "-q", str(root)], check=True)
    # Hash the working tree through write-tree, without commits or Git identity.
    trees = {}
    pins = {}
    import hashlib
    for role, root in (("metal", metal), ("umd", umd)):
        subprocess.run(["git", "-C", str(root), "add", "."], check=True)
        oid = subprocess.check_output(["git", "-C", str(root), "write-tree"], text=True).strip()
        trees[role] = subprocess.check_output(["git", "-C", str(root), "ls-tree", "-rz", oid])
        pins[role] = (oid, hashlib.sha256(trees[role]).hexdigest())
    monkeypatch.setattr(sources, "PINS", pins)
    inventory = tmp_path / "inventory"; inventory.mkdir()
    for role, raw in trees.items():
        (inventory / (role + ".tree")).write_bytes(raw)
    sources.verify_inventory(metal, umd, inventory)
    shadow = metal / "fabric_fixture.hpp"; shadow.write_bytes(b"// ignored shadow\n")
    status = subprocess.check_output(["git", "-C", str(metal), "ls-files", "--others", "--exclude-standard"], text=True)
    assert status == ""  # Git ignores the only extra file; the byte/closure gate must not.
    with pytest.raises(ValueError, match="^rtt_source_extra$"):
        sources.verify_inventory(metal, umd, inventory)
    shadow.unlink()
    sources.verify_inventory(metal, umd, inventory)


@pytest.mark.parametrize("fault", ["inputs", "source_verification", "dependency_verification"])
def test_completion_requires_complete_provenance(tmp_path, fault):
    (tmp_path / "host").mkdir(); (tmp_path / "host/issue199_rtt").write_bytes(b"binary")
    proof = compile_report("test")
    proof.update(inputs=sources.input_digests(rtt.base.ROOT),
                 source_verification={role: {"commit": pin, "tree_sha256": tree, "verified_files": 1}
                                      for role, (pin, tree) in sources.PINS.items()},
                 dependency_verification={role: {"commit": pin, "tree_sha256": tree, "verified_files": 1}
                                          for role, (pin, tree) in sources.DEPENDENCY_PINS.items()},
                 include_roots_closed=True)
    path = tmp_path / "compile-report.json"
    path.write_text(json.dumps(proof))
    state = {"Status": "exited", "Running": False, "ExitCode": 0}
    assert launcher.validate_completion(state, 0, tmp_path, "test") == 0
    proof[fault] = {}
    path.write_text(json.dumps(proof))
    reason = "rtt_compile_dependencies" if fault == "dependency_verification" else "rtt_compile_sources"
    with pytest.raises(ValueError, match="^" + reason + "$"):
        launcher.validate_completion(state, 0, tmp_path, "test")


def test_mounted_googletest_byte_edit_refuses(tmp_path, monkeypatch):
    import hashlib
    deps = tmp_path / "deps"; gtest = deps / "googletest"; gtest.mkdir(parents=True)
    header = gtest / "gtest.hpp"; header.write_bytes(b"// pinned gtest\n")
    raw = tree_bytes("gtest.hpp", header.read_bytes())
    monkeypatch.setattr(sources, "DEPENDENCY_PINS", {"googletest": ("a" * 40, hashlib.sha256(raw).hexdigest())})
    inventory = tmp_path / "inventory"; inventory.mkdir()
    (inventory / "googletest.tree").write_bytes(raw)
    sources.verify_dependencies(deps, inventory)
    header.write_bytes(header.read_bytes() + b"// byte mutation\n")
    with pytest.raises(ValueError, match="^rtt_source_bytes$"):
        sources.verify_dependencies(deps, inventory)


def test_snapshot_harness_excludes_unlisted_header(tmp_path):
    original, output = tmp_path / "original", tmp_path / "verified"
    original.mkdir()
    (original / "host.cpp").write_bytes(b"#include <cstdio>\n")
    (original / "fabric_fixture.hpp").write_bytes(b"// unlisted shadow\n")
    sources.copy_harness(original, output, ("host.cpp",))
    assert (output / "host.cpp").read_bytes() == (original / "host.cpp").read_bytes()
    assert not (output / "fabric_fixture.hpp").exists()
