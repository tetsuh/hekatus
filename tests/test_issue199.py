"""Synthetic positive / single-mutation controls; no device or retained out inputs."""
import json
import sys
from copy import deepcopy
from datetime import UTC, datetime

import pytest

from enodia.tt.bench import issue199 as m


def pair(value):
    return [value & 0xFFFFFFFF, (value >> 32) & 0xFFFFFFFF]


def words(role=0, start=1000):
    data = [m.MAGIC, 2, role, 1, 18, 0, 18, 16]
    for i in range(32):
        data += pair(start + i * 10) + pair(start + i * 10 + 3)
    for seq in range(1, 19):
        t = start + 1000 + seq * 100
        data += [seq] + pair(t) + pair(t + 5) + pair(t + 10) + pair(t + 50)
    data += [m.payload_word(18, i) for i in range(16)]
    return data


def record():
    return {"schema": "issue120-native-result-v1", "attempt_identity": "issue199-test",
            "result": {"schema": "issue199-raw-v2", "clock_mhz": [1350, 1350],
                       "clock_mhz_after": [1350, 1343],
                       "channels": [4, 4], "nodes": [[0, 0], [0, 1]],
                       "workers": [[0, 0, 1, 2], [1, 0, 2, 2]],
                       "words": [words(), words(1)]}}


def test_positive_distribution_and_no_one_way():
    result = m.validate_result(record(), "issue199-test")
    assert result["rtt_ticks"] == [50] * 16
    assert result["max_ticks"] == 50
    assert result["overhead_ticks"] == [[3] * 32] * 2
    assert result["one_way"] is None
    assert result["eligible_for_admission"] is False


@pytest.mark.parametrize("offset,reason", [(0, "rtt_header"), (3, "rtt_status"),
                                         (4, "rtt_count"), (5, "rtt_status"),
                                         (6, "rtt_count"), (7, "rtt_header"),
                                         (136, "rtt_sequence"), (313, "rtt_payload")])
def test_one_raw_word_mutation(offset, reason):
    good = record()
    m.validate_result(good, "issue199-test")
    bad = deepcopy(good)
    bad["result"]["words"][0][offset] ^= 1
    with pytest.raises(ValueError, match="^" + reason + "$"):
        m.validate_result(bad, "issue199-test")
    m.validate_result(good, "issue199-test")


@pytest.mark.parametrize("mutation,reason", [
    (lambda r: r["result"]["words"][0].pop(), "rtt_inventory"),
    (lambda r: r["result"]["clock_mhz"].__setitem__(0, 800.0), "rtt_clock"),
    (lambda r: r["result"]["channels"].__setitem__(0, 8), "rtt_route"),
    (lambda r: r["result"]["words"][0].__setitem__(145, False), "rtt_word"),
    (lambda r: r.__setitem__("attempt_identity", "stale"), "rtt_attempt"),
    (lambda r: r["result"].__setitem__("one_way_ns", 1), "rtt_schema"),
])
def test_envelope_single_mutation(mutation, reason):
    good = record()
    m.validate_result(good, "issue199-test")
    bad = deepcopy(good)
    mutation(bad)
    with pytest.raises(ValueError, match="^" + reason + "$"):
        m.validate_result(bad, "issue199-test")


def test_full_64_bit_wrap_is_not_low_word_wrap():
    good = record()
    good["result"]["words"] = [words(0, (1 << 32) - 1500), words(1)]
    assert m.validate_result(good, "issue199-test")["rtt_ticks"] == [50] * 16
    good["result"]["words"] = [words(0, (1 << 64) - 1500), words(1)]
    assert m.validate_result(good, "issue199-test")["rtt_ticks"] == [50] * 16
    assert m.delta((1 << 64) - 5, 8) == 13
    with pytest.raises(ValueError, match="rtt_interval"):
        m.delta(10, 10 + m.TICK_LIMIT)


def test_timestamp_order_mutation():
    good = record()
    m.validate_result(good, "issue199-test")
    good["result"]["words"][0][139:141] = pair(3000)
    with pytest.raises(ValueError, match="rtt_order"):
        m.validate_result(good, "issue199-test")


def test_phase_plan_is_device_free_and_keeps_caps():
    result = m.plan("issue199-test")
    assert result["phase"] == "B4-L0"
    assert result["deadlines"] == {"binary": 40, "container": 50, "cleanup": 60}
    assert result["request"]["HostConfig"]["Devices"] == []
    assert "TT_METAL_WATCHER=1" in result["request"]["Env"]
    assert result["execution_authorized"] is False


def test_live_authority_is_not_implicit():
    with pytest.raises(ValueError, match="rtt_owner_approval_required"):
        m.authorize({}, {}, {}, "head")


def modern_env():
    from tests.test_issue30_morning import env
    value = env()
    unit = {"date": "2026-11-29", "A": "issue199-a-discovery-watcher-synthetic",
            "B": "issue199-b4-l0-watcher-synthetic"}
    return value | {"attempt": unit["B"], "owner_unit": unit}


def qualification():
    return {"schema": "issue30-g0-v1", "all_passed": True,
            "current_wrapper_sources": m.base.program_sources(),
            m.RECEIPT_FIELD: {"all_passed": True, "binary_sha256": m.base.digest(b"binary"),
                              "compile_proof_sha256": "a" * 64}}


def test_new_phase_positive_and_old_smoke_authority_refusal():
    env, receipt = modern_env(), qualification()
    approval = m.approval_record(env, receipt, "synthetic-head")
    assert m.authorize(approval, env, receipt, "synthetic-head") == env["attempt"]
    with pytest.raises(ValueError, match="rtt_phase_requires_separate_approval"):
        m.base.approval_record("B", env["attempt"], env, receipt, "synthetic-head")
    discovery_approval = m.base.approval_record("A", env["owner_unit"]["A"], env, receipt, "synthetic-head")
    assert discovery_approval["owner_authorization"]["test"] == "Cluster.ReportSystemHealth"
    assert discovery_approval["owner_authorization"]["invocations"] == 1


@pytest.mark.parametrize("field,value", [("phase", "B"), ("head", "old-head"),
                                         ("boot", "old-boot"), ("receipt_sha256", "0" * 64)])
def test_approval_one_mutation(field, value):
    env, receipt = modern_env(), qualification()
    approval = m.approval_record(env, receipt, "head")
    m.authorize(approval, env, receipt, "head")
    approval[field] = value
    with pytest.raises(ValueError, match="rtt_approval_binding"):
        m.authorize(approval, env, receipt, "head")


@pytest.mark.parametrize("field,value,reason", [("watcher", "0", "environment"),
                                                ("aiclk_mhz", 801, "environment"),
                                                ("dram_healthy", False, "environment")])
def test_rebound_environment_is_not_a_waiver(field, value, reason):
    env, receipt = modern_env(), qualification()
    m.authorize(m.approval_record(env, receipt, "head"), env, receipt, "head")
    if field == "watcher":
        env[field] = value
    else:
        env["cards"][0][field] = value
    with pytest.raises(ValueError, match=reason):
        m.authorize(m.approval_record(env, receipt, "head"), env, receipt, "head")


def test_rebound_unqualified_receipt_is_refused():
    env, receipt = modern_env(), qualification()
    m.authorize(m.approval_record(env, receipt, "head"), env, receipt, "head")
    receipt[m.RECEIPT_FIELD]["all_passed"] = False
    with pytest.raises(ValueError, match="rtt_phase_not_qualified"):
        m.authorize(m.approval_record(env, receipt, "head"), env, receipt, "head")


def test_phase_uses_inherited_transport_only_after_approval(monkeypatch):
    env, receipt = modern_env(), qualification()
    approval = m.approval_record(env, receipt, "head")
    calls = []
    monkeypatch.setattr(m.base, "_authorize_environment", lambda *a: (env, receipt))
    monkeypatch.setattr(m.base, "_load", lambda *a: approval)
    monkeypatch.setattr(m.base, "_git", lambda *a: "head")
    monkeypatch.setattr(m, "_compile_qualification", lambda *a: None)
    monkeypatch.setattr(m.base, "_binary_binding", lambda *a: calls.append("binary"))
    monkeypatch.setattr(m.base, "_read", lambda *a: b"binary")
    monkeypatch.setattr(m.base, "_approved_nodes", lambda *a: calls.append("nodes") or ["/dev/tenstorrent/0", "/dev/tenstorrent/1"])
    captured = []
    monkeypatch.setattr(m.base, "capture", lambda *a, **kw: captured.append(kw) or {
        "exit": 0, "terminated": True, "containers_clean": True})
    assert m.capture_phase(env["attempt"]) == 2
    assert calls == ["binary", "nodes"]
    assert captured[0]["binary_name"] == m.BINARY
    assert captured[0]["approved_payload"]["Cmd"][2] == "40s"
    assert captured[0]["observations"] is env
    calls.clear()
    approval["phase"] = "B"
    with pytest.raises(ValueError, match="rtt_approval_binding"):
        m.capture_phase(env["attempt"])
    assert calls == []
    assert len(captured) == 1


@pytest.mark.parametrize("exit_code,stdout,stderr,reason", [
    (134, b"", b"", "native_exit"),
    (0, b"Timed out while waiting for active Ethernet core 24-25 to become active again" + b"\n", b"", "native_ethernet_heartbeat_timeout"),
    (0, b"", b"| critical | teardown diagnostic" + b"\n", "teardown_critical"),
])
def test_capture_phase_stops_each_native_failure(monkeypatch, exit_code, stdout, stderr, reason):
    env, receipt = modern_env(), qualification()
    approval = m.approval_record(env, receipt, "head")
    monkeypatch.setattr(m.base, "_authorize_environment", lambda *a: (env, receipt))
    monkeypatch.setattr(m.base, "_load", lambda *a: approval)
    monkeypatch.setattr(m.base, "_git", lambda *a: "head")
    monkeypatch.setattr(m, "_compile_qualification", lambda *a: None)
    monkeypatch.setattr(m.base, "_binary_binding", lambda *a: None)
    monkeypatch.setattr(m.base, "_approved_nodes", lambda *a: ["/dev/tenstorrent/0", "/dev/tenstorrent/1"])
    def read(path, *args, **kwargs):
        if str(path).endswith("stdout.bin"):
            return stdout
        if str(path).endswith("stderr.bin"):
            return stderr
        return b"binary"
    monkeypatch.setattr(m.base, "_read", read)
    monkeypatch.setattr(m.base, "capture", lambda *a, **kw: {
        "exit": exit_code, "terminated": True, "containers_clean": True})
    with pytest.raises(ValueError, match="^rtt_native_stop_" + reason + "$|^rtt_capture_stop$"):
        m.capture_phase(env["attempt"])


def test_capture_manifest_contains_native_atomic_result(tmp_path):
    directory = tmp_path / "native-issue199-test/result"
    directory.mkdir(parents=True)
    (directory / "result.json").write_bytes(b"synthetic")
    inventory = m.base._captured_files(tmp_path)
    assert [entry["path"] for entry in inventory] == ["native-issue199-test/result/result.json"]


def test_native_inventory_refuses_one_extra_entry():
    name = "native-test/result/result.json"
    execution = {"artifacts": [{"path": name}]}
    m.native_inventory(execution, "test")
    execution["artifacts"].append({"path": name + ".tmp"})
    with pytest.raises(ValueError, match="rtt_native_inventory"):
        m.native_inventory(execution, "test")


def phase_chain(tmp_path, monkeypatch):
    from tests import test_issue30_raw_evidence as raw
    unit = modern_env()["owner_unit"]
    monkeypatch.setattr(raw, "unit", lambda: unit)
    raw.capture_chain(tmp_path, monkeypatch)
    monkeypatch.setattr(m.base, "_git", lambda *a: "head")
    identity = unit["B"]
    output, inputs = m.base._slots(identity, True)
    receipt = m.base._load(m.base.CURRENT_RECEIPT, m.base.ROOT)
    _, ain = m.base._slots(unit["A"], True)
    abefore = m.base._load(ain / "before.json")
    (ain / "approval.json").write_text(json.dumps(m.base.approval_record("A", unit["A"], abefore, receipt, "head")))
    before = m.base._load(inputs / "before.json")
    (inputs / "approval.json").write_text(json.dumps(m.approval_record(before, receipt, "head")))
    native = output / "native/gtest.xml"
    native.write_bytes(native.read_bytes().replace(b"Fabric1DFixture", b"Issue199Fabric").replace(b"TestUnicastConnAPI1DSmoke", b"TestEchoRTT"))
    stream = output / "stdout.bin"
    stream.write_bytes(stream.read_bytes().replace(m.base.TESTS["B"].encode(), m.SELECTOR.encode()))
    result_path = output / f"native-{identity}/result/result.json"
    result_path.parent.mkdir(parents=True)
    envelope = record()
    envelope["attempt_identity"] = identity
    result_path.write_text(json.dumps(envelope))
    epoch = datetime(2026, 1, 1, tzinfo=UTC).timestamp()
    clock = {"schema": "issue30-capture-clock-v1", "attempt": identity,
             "start_wall": epoch + 109, "end_wall": epoch + 111,
             "start_monotonic": 109.0, "end_monotonic": 111.0,
             "create_wall": epoch + 109.1, "create_monotonic": 109.1,
             "launch_wall": epoch + 109.2, "launch_monotonic": 109.2}
    (output / "capture-clock.json").write_text(json.dumps(clock))
    execution = m.base._load(output / "execution.json")
    payload = m.request(identity, output, uid=1000, gid=1000)
    execution |= {"create_status": "identified", "elapsed_seconds": 2.0,
                  "argv": payload["Cmd"], "binary_sha256": receipt[m.RECEIPT_FIELD]["binary_sha256"]}
    execution["environment"] = payload["Env"] + ["TT_VISIBLE_DEVICES=" + ",".join(c[1] for c in m.base.CARDS)]
    (output / "execution.json").write_text(json.dumps(execution))
    generated = {
        "cache/build/kernels/kernel_args.csv": (
            b'/capture/cache/build/kernels/echo/100/brisc/, FULL_KERNEL_NAME="\\"echo/100/\\"", ARGS=0\n'
            b'/capture/cache/build/kernels/echo/200/brisc/, FULL_KERNEL_NAME="\\"echo/200/\\"", ARGS=1\n'),
        "runtime/generated/fabric/physical_chip_mesh_coordinate_mapping_1_of_1.yaml": b"mesh: synthetic\n",
        "runtime/generated/fabric/asic_to_fabric_node_mapping_rank_1_of_1.yaml": b"nodes: synthetic\n",
        "runtime-layout.json": b'{"schema":"issue196-attempt-runtime-v1"}\n'}
    for key in (100, 200):
        prefix = f"cache/build/kernels/echo/{key}/"
        generated[prefix + "kernel_includes.hpp"] = b'#include "/harness/enodia/tt/bench/issue199/echo.cpp"\n'
        generated[prefix + "brisc/brisck.o"] = b"\x7fELF synthetic object"
        generated[prefix + "brisc/brisck.o.dephash"] = b"synthetic dependency hashes\n"
    for name, content in generated.items():
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    rebind_phase(output, inputs)
    return identity, output, inputs, result_path


def rebind_phase(output, inputs):
    execution = m.base._load(output / "execution.json")
    execution["artifacts"] = [e for e in m.base._captured_files(output) if e["path"] != "execution.json"]
    (output / "execution.json").write_text(json.dumps(execution))
    review = m.base._load(inputs / "review.json")
    review["execution_sha256"] = m.base.digest((output / "execution.json").read_bytes())
    (inputs / "review.json").write_text(json.dumps(review))


@pytest.mark.parametrize("mutation,reason", [("payload", "rtt_payload"), ("watcher", "watcher"),
                                            ("clock", "dram_capture_clock"),
                                            ("temp", "rtt_native_inventory")])
def test_full_phase_positive_then_coherent_single_mutation(tmp_path, monkeypatch, mutation, reason):
    identity, output, inputs, path = phase_chain(tmp_path, monkeypatch)
    assert m.judge_phase(identity) == 0
    judged = m.base._load(output / "rtt-result.json")
    assert judged["live_evidence_validated"] is True
    assert judged["one_way"] is None
    (output / "rtt-result.json").unlink()
    if mutation == "payload":
        envelope = json.loads(path.read_bytes())
        envelope["result"]["words"][1][-1] ^= 1
        path.write_text(json.dumps(envelope))
    elif mutation == "watcher":
        watcher = output / "logs/generated/watcher/watcher.log"
        watcher.write_bytes(watcher.read_bytes().split(b"Dump #1 completed")[0])
        review = m.base._load(inputs / "review.json")
        review["watcher_sha256"] = m.base.digest(watcher.read_bytes())
        (inputs / "review.json").write_text(json.dumps(review))
    elif mutation == "clock":
        (output / "capture-clock.json").unlink()
    else:
        path.with_name("result.json.tmp").write_bytes(b"partial")
    rebind_phase(output, inputs)
    with pytest.raises(ValueError, match="^" + reason + "$"):
        m.judge_phase(identity)
    assert not (output / "rtt-result.json").exists()


def test_interpret_cli_has_no_input_path_override(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(m.base, "WORK", tmp_path / "owned")
    identity = "issue199-test"
    output, _ = m.base._slots(identity, True)
    path = output / f"native-{identity}/result/result.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(record()))
    monkeypatch.setattr(sys, "argv", ["issue199", "interpret", "--attempt", identity])
    assert m.main() == 0
    assert json.loads(capsys.readouterr().out)["sample_count"] == 16
    monkeypatch.setattr(sys, "argv", ["issue199", "interpret", "--attempt", identity,
                                     "--input", str(tmp_path / "outside.json")])
    with pytest.raises(SystemExit) as error:
        m.main()
    assert error.value.code == 2


def test_interpret_owned_positive_and_symlink_escape_refusal(tmp_path, monkeypatch):
    monkeypatch.setattr(m.base, "WORK", tmp_path / "owned")
    identity = "issue199-test"
    output, _ = m.base._slots(identity, True)
    path = output / f"native-{identity}/result/result.json"
    path.parent.mkdir(parents=True)
    content = json.dumps(record()).encode()
    path.write_bytes(content)
    assert m.interpret(identity)["sample_count"] == 16
    outside = tmp_path / "outside.json"
    outside.write_bytes(content)
    path.unlink()
    path.symlink_to(outside)
    with pytest.raises(ValueError, match="canonical program-owned storage"):
        m.interpret(identity)
    path.unlink()
    path.write_bytes(content)
    assert m.interpret(identity)["sample_count"] == 16
    with pytest.raises(ValueError, match="unsafe attempt identity"):
        m.interpret("../outside")


def test_inherited_raw_gate_failure_prevents_mapping(monkeypatch):
    def refuse(*args):
        raise ValueError("dram_launch_freshness")
    monkeypatch.setattr(m.base, "_authorize_environment", refuse)
    monkeypatch.setattr(m.base, "_approved_nodes", lambda *a: pytest.fail("mapped before raw gate"))
    with pytest.raises(ValueError, match="dram_launch_freshness"):
        m.capture_phase("issue199-b4-l0-watcher-synthetic")
