"""Nine bounded review findings; synthetic/committed evidence only, no out/ inputs."""
import copy
import errno
import json
import re
import subprocess
import tarfile

import pytest

from enodia.tt.bench import issue30 as m
from enodia.tt.bench import issue30_diagnostics as d
from enodia.tt.bench import issue30_formats as f
from tests.test_issue30 import WATCHER_DUMP, WATCHER_ROW, log, xml
from tests.test_issue30_admission import discovery_env
from tests.test_issue30_morning import unit
from tests.test_issue30_raw_evidence import capture_chain
from tests.test_issue30_topology import env, records, report
from tests.test_issue200_201_loop2 import RequestClockHarness, rebind
from tools import replay_issue30_evidence as replay


@pytest.mark.parametrize('core,launch', [
    ('worker', 'D0D|bnt h_id:  0 smsg:DDDD '),
    ('acteth', 'H1G|Ee h_id: 12 smsg:G '),
    ('acteth', 'H0D|e h_id:123 '),
    ('idleth', 'D0D|ee h_id:1234 smsg:D '),
    ('dram', 'H0D|dr h_id:  0 '),
])
@pytest.mark.parametrize('mutation', ['missing_smsg', 'short_smsg', 'enable', 'padding', 'mode', 'noc', 'state'])
def test_pinned_launch_fields(core, launch, mutation):
    row = WATCHER_ROW.decode().replace('worker', core).partition('rmsg:')[0] + 'rmsg:' + launch
    raw = WATCHER_DUMP.replace(WATCHER_ROW, row.encode())
    assert d.watcher_observation(raw, 1)['scan_passed']
    if mutation == 'missing_smsg':
        changed = launch.partition('smsg:')[0] if 'smsg:' in launch else launch + 'smsg:D '
    elif mutation == 'short_smsg':
        changed = launch.replace('smsg:', 'smsg:', 1)
        changed = changed[:-2] + ' ' if 'smsg:' in launch else launch + 'smsg: '
    elif mutation == 'enable':
        left, sep, right = launch.partition('|')
        changed = left + sep + 'X' + right[1:]
    elif mutation == 'padding':
        changed = launch.replace('h_id:', 'h_id: ', 1)
    else:
        at = {'mode': 0, 'noc': 1, 'state': 2}[mutation]
        changed = launch[:at] + 'X' + launch[at + 1:]
    assert changed != launch
    bad = raw.replace(launch.encode(), changed.encode(), 1).decode()
    with pytest.raises(ValueError, match='^watcher_dump$'):
        d._watcher_dumps(bad, 1)


def test_replay_watcher_negative_is_coherently_bound(tmp_path, monkeypatch):
    capture_chain(tmp_path, monkeypatch)
    identity = unit()['B']
    monkeypatch.setattr(replay, 'CASES', (('A', unit()['A']), ('B', identity), ('A', unit()['A']), ('B', identity)))
    expected = {identity: {'verdict': 'accepted_transfer', 'reason': 'accepted'}}
    assert replay._judge('B', identity)['reason'] == 'accepted'
    output, inputs = m._slots(identity, True)
    original = (output / 'logs/generated/watcher/watcher.log').read_bytes()
    judge = replay._judge
    observations = []
    def checked(phase, attempt):
        raw = (output / 'logs/generated/watcher/watcher.log').read_bytes()
        if raw != original:
            execution = json.loads((output / 'execution.json').read_bytes())
            review = json.loads((inputs / 'review.json').read_bytes())
            assert review['execution_sha256'] == m.digest((output / 'execution.json').read_bytes())
            assert review['watcher_sha256'] == m.digest(raw)
            assert m._captured(output, execution, 'logs/generated/watcher/watcher.log') == raw
            assert raw == original.replace(b'Dump #1 completed at 0.200s\n', b'', 1)
            observations.append('coherently bound')
        return judge(phase, attempt)
    monkeypatch.setattr(replay, '_judge', checked)
    result = replay._finding_negative('watcher_completion', expected)
    assert result['actual_refusal'] == 'watcher'
    assert observations == ['coherently bound']
    assert (output / 'logs/generated/watcher/watcher.log').read_bytes() == original


@pytest.mark.parametrize('mutation,reason', [
    ('wrapped_header', 'chip_identity'), ('wrapped_link', 'peer_links'),
    ('wrapped_retrain', 'retrain'), ('tab_header', 'chip_identity'),
    ('tab_link', 'peer_links'), ('extra_header', 'chip_identity'),
    ('extra_link', 'peer_links'), ('extra_retrain', 'retrain'),
    ('prefix_header', 'chip_identity'), ('prefix_link', 'peer_links'),
    ('prefix_retrain', 'retrain'), ('vertical_tab', 'peer_links'),
])
def test_topology_candidate_classification(mutation, reason):
    before, raw = env(), report(records())
    def evaluate(value):
        return m.evaluate('A', before['attempt'], before, before,
                          xml(), value, b'', m.GOOD_EXECUTION)
    assert evaluate(raw)['reason'] == 'accepted'
    header = b'Chip: 0 PCIe: 0 Unique ID: 0'
    link = b' eth channel 4 core 1-24 link UP (QSFP), connected to Chip 1 core 2-24'
    retrain = b'\tRetrain count: 0'
    target = header if 'header' in mutation else retrain if 'retrain' in mutation else link
    if mutation.startswith('wrapped'):
        changed = log('info', target.decode().strip(), 'Unrelated', 'unrelated.cpp:1').encode()
    elif mutation.startswith('tab'):
        changed = b'\t' + target
    elif mutation.startswith('extra'):
        # Append an extra candidate row, preserving the complete original inventory.
        changed = target + b'\n' + target + b' extra'
    elif mutation.startswith('prefix'):
        changed = target + b'\nextra ' + target
    else:
        changed = target.replace(b'eth channel', b'eth\vchannel')
    assert target in raw
    assert evaluate(raw.replace(target, changed, 1))['reason'] == reason


def modern_clock(output, inputs, phase):
    epoch, offset = 1767225600, 30 if phase == 'A' else 110
    clock = {'schema': 'issue30-capture-clock-v1', 'attempt': unit()[phase],
             'start_wall': epoch + offset - .5, 'end_wall': epoch + offset + .5,
             'start_monotonic': offset - .5, 'end_monotonic': offset + .5,
             'create_wall': epoch + offset - .4, 'create_monotonic': offset - .4,
             'launch_wall': epoch + offset - .2, 'launch_monotonic': offset - .2}
    rebind(output, inputs, 'capture-clock.json', json.dumps(clock).encode(), create_status='identified')
    return clock


@pytest.mark.parametrize('phase', ['A', 'B'])
@pytest.mark.parametrize('missing', ['clock', 'create', 'launch', 'create_wall', 'create_monotonic', 'launch_wall', 'launch_monotonic'])
def test_modern_capture_requires_clock_and_request_pairs(tmp_path, monkeypatch, phase, missing):
    capture_chain(tmp_path, monkeypatch)
    output, inputs = m._slots(unit()[phase], True)
    clock = modern_clock(output, inputs, phase)
    assert replay._audit_capture(phase, unit()[phase])['reason'] == 'accepted'
    if missing == 'clock':
        (output / 'capture-clock.json').unlink()
        execution = json.loads((output / 'execution.json').read_bytes())
        execution['artifacts'] = [e for e in execution['artifacts'] if e['path'] != 'capture-clock.json']
        (output / 'execution.json').write_text(json.dumps(execution))
        review = json.loads((inputs / 'review.json').read_bytes())
        review['execution_sha256'] = m.digest((output / 'execution.json').read_bytes())
        (inputs / 'review.json').write_text(json.dumps(review))
    else:
        keys = [missing] if '_' in missing else [missing + '_wall', missing + '_monotonic']
        for key in keys:
            del clock[key]
        rebind(output, inputs, 'capture-clock.json', json.dumps(clock).encode())
    identity = unit()[phase]
    with pytest.raises(ValueError, match='^dram_capture_clock$'):
        replay._audit_capture(phase, identity)


@pytest.mark.parametrize('method', ['GET', 'POST', 'DELETE'])
def test_curl_user_configuration_disabled_first(monkeypatch, method):
    calls = []
    monkeypatch.setattr(m.subprocess, 'run', lambda argv, **kwargs:
                        calls.append(argv) or subprocess.CompletedProcess(argv, 0, stdout=b'{}'))
    assert m._api(method, 'synthetic', {'safe': True} if method == 'POST' else None) == {}
    assert calls[0][:2] == ['curl', '--disable']


@pytest.mark.parametrize('observed', [False, True])
@pytest.mark.parametrize('delay', ['already_expired', 'serialization'])
def test_create_not_dispatched_has_no_boundary_or_pending(tmp_path, monkeypatch, observed, delay):
    now, sent = [1.0], []
    monkeypatch.setattr(m.time, 'time', lambda: now[0])
    monkeypatch.setattr(m.time, 'monotonic', lambda: now[0])
    samples = [{'monotonic_seconds': 0.0, 'reported_monotonic_seconds': 0.0}]
    monkeypatch.setattr(m.subprocess, 'run', lambda argv, **kwargs:
                        sent.append(argv) or subprocess.CompletedProcess(argv, 0, stdout=b'{"Id":"' + b'a' * 64 + b'"}'))
    state, clocks = {'create_status': 'not_requested'}, {}
    assert m._create_container('positive', {}, 0, state, samples, clocks, observed)['Id'] == 'a' * 64
    assert state['create_status'] == 'pending'
    assert 'create_wall' in clocks
    sent.clear()
    state, clocks = {'create_status': 'not_requested'}, {}
    dumps = m.json.dumps
    def serialize(value, *args, **kwargs):
        encoded = dumps(value, *args, **kwargs)
        now[0] = 15.001
        return encoded
    if delay == 'serialization':
        monkeypatch.setattr(m.json, 'dumps', serialize)
    else:
        now[0] = 15.001
    with pytest.raises(subprocess.TimeoutExpired, match='docker API budget'):
        m._create_container('negative', {}, 0, state, samples, clocks, observed)
    assert state['create_status'] == 'not_requested'
    assert clocks == {}
    assert sent == []


@pytest.mark.parametrize('raw', [b'[' * 2000 + b'0' + b']' * 2000,
                                  b'{"x":' * 2000 + b'0' + b'}' * 2000], ids=['array', 'object'])
def test_deep_json_normalizes_decode_refusal(raw, monkeypatch):
    # Exercise the stdlib recursive decoder deterministically across Python
    # versions; Python 3.14's C decoder can accept this depth without recursion.
    monkeypatch.setattr(json.scanner, 'make_scanner', json.scanner.py_make_scanner)
    assert f.load(b'{"x":[0]}') == {'x': [0]}
    with pytest.raises(ValueError, match='^evidence_json$'):
        f.load(raw)


def test_preparation_harness_does_not_advance_at_admission(tmp_path, monkeypatch):
    h = RequestClockHarness('A', 'create_after_check')
    h.install(monkeypatch, tmp_path)
    h.age, h.attack = 59.999, True
    h.freshness(h.samples, h.last['monotonic_seconds'] + h.age,
                h.last['reported_monotonic_seconds'] + h.age)
    assert h.age == 59.999
    m.json.dumps({'HostConfig': {}})
    assert h.age == 60.001


def test_upper_bound_control_does_not_fail_on_decreasing_time(monkeypatch):
    from tests.test_issue201_sweep import test_other_watcher_timestamps_are_not_unchecked
    seen = []
    original = d.watcher_observation
    def scan(raw, *args, **kwargs):
        seen.append(raw)
        return original(raw, *args, **kwargs)
    monkeypatch.setattr(d, 'watcher_observation', scan)
    test_other_watcher_timestamps_are_not_unchecked(b'At 90000.000s attach device 0\n')
    assert seen[-1] == WATCHER_DUMP + b'At 90000.000s attach device 0\n'
    changed = seen[-1].decode()
    with pytest.raises(ValueError, match='^watcher_time$'):
        d._watcher_dumps(changed, 40)


def test_historical_receipt_source_count_is_47():
    receipt = json.loads((m.ROOT / 'docs/measurements/issue30-g0/receipt-v16.json').read_bytes())
    assert len(receipt['current_wrapper_sources']) == 47
    changed = copy.deepcopy(receipt)
    changed['current_wrapper_sources'].pop('enodia/tt/bench/issue30.py')
    assert len(changed['current_wrapper_sources']) != 47


def _declared_current_source_count(documentation):
    paragraph = next(
        paragraph for paragraph in documentation.split("\n\n")
        if "Current host admission selects" in paragraph
    )
    match = re.search(r'\band([0-9]+) source hashes\.', paragraph)
    assert match is not None
    return int(match.group(1))


def test_successor_source_count_matches_documentation_and_sources():
    receipt = m._load(m.CURRENT_RECEIPT, m.ROOT)
    sources = receipt['current_wrapper_sources']
    assert sources == m.program_sources()
    assert len(sources) == len(m.PROGRAM_FILES)
    current_documentation = (m.ROOT / 'docs/measurements/issue30-g0/README.md').read_text()
    assert _declared_current_source_count(current_documentation) == len(sources)
    mutated_documentation = current_documentation.replace(
        f'and{len(sources)} source hashes.', f'and{len(sources) + 1} source hashes.', 1)
    assert _declared_current_source_count(mutated_documentation) != len(sources)


def test_current_source_count_ignores_stale_historical_text():
    documentation = """Historical note: and66 source hashes.\n\nCurrent host admission selects the receipt and66 source hashes."""
    changed = documentation.replace("Current host admission selects the receipt and66", "Current host admission selects the receipt and67")
    assert _declared_current_source_count(changed) == 67
    historical = m._load(m.CURRENT_RECEIPT.with_name('receipt-v17.json'), m.ROOT)
    assert len(historical['current_wrapper_sources']) == 48
    documentation = (m.ROOT / 'docs/issue203-validation.md').read_text()
    assert 'V16 binds 47 sources; V17 binds 48 sources.' in documentation


def recorded_member(archive, member):
    # Committed immutable archives only; never retained out/ or device IO.
    with tarfile.open(m.ROOT / archive) as source:
        return source.extractfile(member).read()


@pytest.mark.parametrize('archive,member', [
    ('docs/measurements/2026-11-24-issue30-a-discovery/A-native-evidence.tar.gz', 'stdout.bin'),
    ('docs/measurements/2026-11-25-issue30-ab-v2/AB-native-and-telemetry-evidence.tar.gz', 'A/stdout.bin'),
])
@pytest.mark.parametrize('mutation', ['no_tab', 'double_tab', 'triple_tab', 'duplicate', 'orphan'])
def test_review_retrain_rows_retain_recorded_single_tab(archive, member, mutation):
    raw = recorded_member(archive, member)
    target = b'\tRetrain count: 0\n'
    assert target in raw
    before = discovery_env()
    assert m._health(before, raw, [])['outcome'] == 'accepted'
    replacements = {'no_tab': target[1:], 'double_tab': b'\t' + target,
                    'triple_tab': b'\t\t' + target, 'duplicate': target + target}
    changed = target + raw if mutation == 'orphan' else raw.replace(target, replacements[mutation], 1)
    with pytest.raises(ValueError, match='^retrain$'):
        m._health(before, changed, [])


@pytest.mark.parametrize('archive,member', [
    ('docs/measurements/2026-11-24-issue30-b-smoke/B-native-evidence.tar.gz',
     'logs/generated/watcher/watcher.log'),
    ('docs/measurements/2026-11-25-issue30-ab-v2/AB-native-and-telemetry-evidence.tar.gz',
     'B/logs/generated/watcher/watcher.log'),
])
@pytest.mark.parametrize('bad', [1 << 31, (1 << 32) - 1, 1 << 32, 9999999999])
def test_review_host_id_uses_recorded_rows_and_formatter_domain(archive, member, bad):
    raw = recorded_member(archive, member)
    assert d.watcher_observation(raw, 40)['scan_passed']
    target = re.search(rb' h_id: {0,2}[0-9]{1,10} ', raw)[0]
    # A derived boundary control: nonnegative signed-%d maximum, minimum width3.
    boundary = raw.replace(target, f' h_id:{(1 << 31) - 1:3d} '.encode(), 1)
    assert d.watcher_observation(boundary, 40)['scan_passed']
    changed = raw.replace(target, f' h_id:{bad:3d} '.encode(), 1).decode()
    with pytest.raises(ValueError, match='^watcher_dump$'):
        d._watcher_dumps(changed, 40)


def create_failure_capture(tmp_path, monkeypatch, phase, observed, failure):
    h = RequestClockHarness(phase, 'create_after_check')
    h.install(monkeypatch, tmp_path)
    observations = h.before if observed else None
    positive = m.capture(phase, h.before['attempt'], tmp_path, tmp_path / 'positive',
                         observations=observations)
    assert positive['started']
    assert positive['create_status'] == 'identified'
    assert positive['exit'] == 0
    assert positive['containers_clean']
    h.requests.clear()
    commands = []
    def run(argv, **kwargs):
        method = argv[argv.index('-X') + 1]
        path = argv[-1].split('/v1.52/')[1]
        commands.append((method, path))
        if method == 'POST' and path.startswith('containers/create'):
            if failure == 'decode':
                return subprocess.CompletedProcess(argv, 0, stdout=b'{')
            raise failure
        return h.run(argv, **kwargs)
    monkeypatch.setattr(m.subprocess, 'run', run)
    output = tmp_path / 'negative'
    negative = m.capture(phase, h.before['attempt'], tmp_path, output, observations=observations)
    clock = json.loads((output / 'capture-clock.json').read_bytes())
    assert not negative['started']
    assert negative['exit'] is None
    assert not any(kind == 'start' for kind, _ in h.requests)
    assert [method for method, _ in commands] == ['GET', 'POST', 'GET']
    assert commands[1][1].startswith('containers/create?name=')
    return negative, clock


@pytest.mark.parametrize('phase', ['A', 'B'])
@pytest.mark.parametrize('observed', [False, True])
@pytest.mark.parametrize('kind', ['missing', 'permission', 'not_directory', 'exec_format',
                                  'argument_size', 'descriptor_limit', 'system_descriptor_limit',
                                  'memory', 'process_limit'])
def test_review_confirmed_create_spawn_failure_has_no_boundary(tmp_path, monkeypatch, phase, observed, kind):
    failures = {'missing': FileNotFoundError('synthetic missing curl'),
                'permission': PermissionError('synthetic denied curl'),
                'not_directory': NotADirectoryError('synthetic invalid executable path'),
                'exec_format': OSError(errno.ENOEXEC, 'synthetic executable format'),
                'argument_size': OSError(errno.E2BIG, 'synthetic argv setup failure'),
                'descriptor_limit': OSError(errno.EMFILE, 'synthetic pipe setup failure'),
                'system_descriptor_limit': OSError(errno.ENFILE, 'synthetic pipe setup failure'),
                'memory': OSError(errno.ENOMEM, 'synthetic process setup failure'),
                'process_limit': OSError(errno.EAGAIN, 'synthetic fork failure')}
    failure = failures[kind]
    negative, clock = create_failure_capture(tmp_path, monkeypatch, phase, observed, failure)
    assert negative['error_type'] == type(failure).__name__
    assert negative['create_status'] == 'not_requested'
    assert negative['containers_clean']
    assert 'create_wall' not in clock
    assert 'create_monotonic' not in clock


@pytest.mark.parametrize('phase', ['A', 'B'])
@pytest.mark.parametrize('observed', [False, True])
@pytest.mark.parametrize('kind', ['timeout', 'response', 'decode', 'ambiguous_io'])
def test_review_possible_create_dispatch_remains_unknown(tmp_path, monkeypatch, phase, observed, kind):
    failures = {'timeout': subprocess.TimeoutExpired('synthetic lost response', 1),
                'response': subprocess.CalledProcessError(22, 'curl'), 'decode': 'decode',
                'ambiguous_io': OSError(errno.EIO, 'synthetic ambiguous IO')}
    failure = failures[kind]
    negative, clock = create_failure_capture(tmp_path, monkeypatch, phase, observed, failure)
    assert negative['error_type'] == ('ValueError' if kind == 'decode' else type(failure).__name__)
    assert negative['create_status'] == 'unknown'
    assert not negative['containers_clean']
    assert 'create_wall' in clock
    assert 'create_monotonic' in clock


@pytest.mark.parametrize('field', ['supersedes', 'wrapper_probe_binding'])
def test_review_v17_lineage_preserves_native_values(field):
    current = m._load(m.CURRENT_RECEIPT.with_name('receipt-v17.json'), m.ROOT)
    previous = m._load(m.CURRENT_RECEIPT.with_name('receipt-v16.json'), m.ROOT)
    for name in ('binaries', 'checks', 'image', 'source_commit', 'runtime_library_sha256'):
        assert current[name] == previous[name]
    if field == 'supersedes':
        assert current[field] == 'receipt-v16.json'
    else:
        assert current[field].startswith('V17 ')


@pytest.mark.parametrize('label', list(replay.CORRECTION_NEGATIVES))
def test_review_correction_replay_binds_mutated_bytes(tmp_path, monkeypatch, label):
    capture_chain(tmp_path, monkeypatch)
    aid, bid = unit()['A'], unit()['B']
    monkeypatch.setattr(replay, 'CASES', (('A', aid), ('B', bid), ('A', aid), ('B', bid)))
    expected = {aid: {'verdict': 'accepted_discovery', 'reason': 'accepted'},
                bid: {'verdict': 'accepted_transfer', 'reason': 'accepted'}}
    phase, identity = ('A', aid) if label.startswith('topology_') else ('B', bid)
    output, inputs = m._slots(identity, True)
    name = m.STDOUT_FILE if phase == 'A' else replay.WATCHER_FILE
    path = output / name
    original = path.read_bytes()
    judge, seen = replay._judge, []
    def checked(p, attempt):
        raw = path.read_bytes()
        if raw != original:
            execution = json.loads((output / m.EXECUTION_FILE).read_bytes())
            review = json.loads((inputs / 'review.json').read_bytes())
            assert review['execution_sha256'] == m.digest((output / m.EXECUTION_FILE).read_bytes())
            assert m._captured(output, execution, name) == raw
            if phase == 'B':
                assert review['watcher_sha256'] == m.digest(raw)
            seen.append('bound mutation')
        return judge(p, attempt)
    monkeypatch.setattr(replay, '_judge', checked)
    assert checked(phase, identity)['reason'] == 'accepted'
    result = replay._finding_negative(label, expected)
    assert result['actual_refusal'] == replay.CORRECTION_NEGATIVES[label]
    assert seen == ['bound mutation']
    assert path.read_bytes() == original
    assert checked(phase, identity)['reason'] == 'accepted'


ZERO_HOST_ID_FIELD = b' h_id:  0 '


def recorded_host_id_row():
    raw = recorded_member('docs/measurements/2026-11-24-issue30-b-smoke/B-native-evidence.tar.gz',
                          replay.WATCHER_FILE)
    return next(line for line in raw.splitlines(keepends=True) if ZERO_HOST_ID_FIELD in line)


def test_replay_host_id_mutation_has_explicit_ascii_flag(monkeypatch):
    row = recorded_host_id_row()
    original_subn, flags_seen = re.subn, []
    def checked_subn(pattern, replacement, raw, **kwargs):
        flags_seen.append(kwargs.get('flags', 0))
        return original_subn(pattern, replacement, raw, **kwargs)
    monkeypatch.setattr(replay.re, 'subn', checked_subn)
    changed = replay._correction_mutation('watcher_host_id_domain', row)
    assert changed == row.replace(ZERO_HOST_ID_FIELD, b' h_id:9999999999 ', 1)
    assert len(flags_seen) == 1
    assert flags_seen[0] & re.ASCII


@pytest.mark.parametrize('non_ascii_id', ['０', '١', '०', '²', '0０', '0١'])
def test_replay_host_id_mutation_refuses_non_ascii_digits(non_ascii_id):
    row = recorded_host_id_row()
    assert replay._correction_mutation('watcher_host_id_domain', row) != row
    changed = row.replace(ZERO_HOST_ID_FIELD, (' h_id:  ' + non_ascii_id + ' ').encode(), 1)
    with pytest.raises(ValueError, match='^missing positive Watcher host ID$'):
        replay._correction_mutation('watcher_host_id_domain', changed)
