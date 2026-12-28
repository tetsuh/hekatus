# Issue #30 G0: device-free preparation

**Authority status (2026-11-27): historical preparation, not an open approval.**
The [completed A/Bv2 record](../2026-11-25-issue30-ab-v2/README.md) is the latest
executed scope; both one-use approvals are consumed. Earlier final v1 health
requirements and approval screens below are superseded by the owner amendments
in [ADR-0021](../../adr/0021-discovery-observability-gate.md). They are retained
as history, not competing admission rules. No observation/workload/reset is
authorized here; any future hardware operation requires new owner authority.

No real board/device node, tt-smi, reset, firmware update or host setting was
accessed/changed. Python imports, CPU tests and compilation do not initialize
TT runtime. Explicit isolated absence probes enter initialization with no
visible chips and fail there; they never open an actual device.

**G0 build/loader/list/absence passed:** both official binaries linked, both
required selectors listed with eager symbol binding, and both rooted absence
probes exited 1 at `No chips detected in the cluster` (T tt_cluster.cpp:122),
with empty local chip/PCIe enumeration. The wrapper returned 2, not acceptance.
The original [build receipt](build-receipt.json) / [historical G0 receipt](receipt.json)
remain immutable evidence for their original head. **Current host admission selects
[G0 receipt v24](receipt-v24.json)** for the separately approved Issue199 phase
and66 source hashes. The Issue #218 successor records are [compile-proof-v12](../issue199/compile-proof-v12.json), [bootstrap-controls-v6](../issue199/bootstrap-controls-v6.json), [snapshot-controls-v6](../issue199/snapshot-controls-v6.json), and [host-qualification-v8](../issue199/host-qualification-v8.json); they keep `execution_authorized=false` and add no hardware authority. V18 and the #205 attempt remain historical, unchanged;
[v8 qualification](../issue199/host-qualification-v8.json) binds the final #207/#208/#218
board-free clock, teardown, and evidence-guard correction. V19 remains immutable. Its new echo objects/host link were checked in a no-device
compiler container, not on a board; see [RTT records](../issue199-records.md).
The official native qualification is reused unchanged. The following correction
and audit history describes [v17](receipt-v17.json), not a new native rerun.
V17 binds 48 sources; the final historical v16 binds 47, including the last
PR #202 test addition (not the earlier 45/46-source intermediate inventories).
[Issue203 validation](../../issue203-validation.md) records the nine bounded
board-free corrections; no native/container rerun or new hardware authority.
Issues 200/201 tighten types/formats/time, ID/endpoint lifecycle, publication
cleanup and mocked node/PCI binding; tests also run with UID 0 in a user namespace
without changing production UID-0 refusal. There is no native/container rerun.

The [current incomplete offline audit](evidence-replay-v17.json) checks restored
original captures. Renewed A/B's twenty raw telemetry snapshots were omitted from
the retained archive and lost with private temporary storage on reboot; raw proof
is **unavailable, not passed**. Four conclusions match only with that explicit
raw-dependent exclusion for renewed A/B. Live raw checks remain mandatory.
The [validation inventory](../issue200-201-validation.md) records controls, scope
and the unchanged60-second freshness bound, approved by the owner on
2026-11-28 in [Issue201 comment7233987817](https://github.com/tetsuh/hekatus/issues/201#issuecomment-7233987817).
It applies in both phases at admission and immediately before create/start.
Neither a receipt nor this parameter approval authorizes future hardware use. See
[ADR-0022](../../adr/0022-issue30-incomplete-offline-audit.md).

All earlier receipt versions remain immutable historical qualification.
V15 bound39 sources: warning chip/bus identity, discovery attempt and canonical
captured A result are enforced across offline/live judgments. OS temporary-root
selection retains canonical ownership/0700/prefix/non-checkout checks. Its
[offline proof](evidence-replay-v15.json) records four unchanged conclusions and
five copied-data refusals, including coherently fingerprinted bus and discovery
mutations. Its pending lifecycle/publication/node/document/root-test follow-ups
are addressed by the current host-only correction. Earlier qualification is historical:
V14 binds38 sources, constrains replay CLI paths to fixed evidence/private task
roots, and retains identical ASCII numeric checks while satisfying static
analysis. Its cleanup proof additionally normalizes only the intentionally
unused parameter name; native operations/deadlines are unchanged. The
[historical v14 offline proof](evidence-replay-v14.json) retains four baseline matches
and copied-data refusals. V13's preceding qualification remains historical:
V13 binds37 sources and the [offline evidence replay](evidence-replay-v13.json):
four current-baseline conclusions unchanged, two copied-data mutations refused,
98 original files unchanged. The [format/procedure inventory](../issue30-evidence-replay.md)
covers all20 raw snapshots and four captures. Fifteen transport functions and19
constants remain AST-identical; run-client stream literals and the strengthened
cleanup predicate have explicit normalization proofs. Capture changes only add
host clock evidence and stricter pre-launch empty-state checks; native request,
commands, deadlines, official ELF/image/layout/compiler evidence are unchanged.
No native/container rerun or new authority is claimed by this host qualification. Original v2 private-scratch/fixed-layout
verification and [build receipt v2](build-receipt-v2.json) remain immutable.
V3/V4 rebind only host input/judgment changes using CPU tests and an unchanged
launch/watchdog AST proof; no native binary or container was rerun for either.
V4 also retains the source's Unique-ID peer form as unresolved unexpected
topology, without guessing a local chip ID. No hardware correctness, dispatch,
link training or jitter result is claimed. The operator's A-only observability
correction is [ADR-0021](../../adr/0021-discovery-observability-gate.md): explicitly
reasoned unknown ERISC/ETH telemetry initially entered A only. The later owner
amendment binds B to the separately accepted A observations at identical boot/
cabling, retaining unknown firmware health. It permits only exact #176 baseline
warnings and requires fresh captured/reviewed Watcher dumps for B, not A. See
[owner decision and B procedure](../issue30-first-transfer-plan.md#owner-decision-and-single-b-procedure-2026-11-24-late-night).
V6/V7 changed host gates/source bindings only. V8/V9 additionally qualify the
[attempt-owned runtime layout and offline compiler gate](../issue196/README.md):
old-layout RX include-error RED,24 kernel TU GREEN, owned export write, four new
isolated loader/list/no-chip probes, unchanged official ELF/image/library and
unchanged stream/watchdog/cleanup/atomic transport. No hardware run occurred during layout qualification. V10/V11 bind32 sources
for the renewed2026-11-25 one-A/conditional-H1-Bv2 unit, approval-v4 and fresh
canonical native A revalidation. V11 retains16 unchanged transport functions
plus one explicitly two-literal-normalized stream function/19 constants. The
[renewed unit stopped in read-only preflight](../2026-11-25-issue30-ab-v2-preflight-stop/README.md)
before A or Bv2 due to a false-then-true DRAM telemetry observation. V12 adds
owner-scoped five-read DRAM admission (33 source bindings,173 CPU controls),
unchanged native evidence. After owner continuation, [fresh A and Bv2](../2026-11-25-issue30-ab-v2/README.md)
were accepted once each atf8703fb; all20 pre/post readings met that scoped gate.
The original stop remains unchanged, and both native invocation scopes are now
consumed. No receipt itself authorizes any additional run. Full-suite/
CI/Sonar evidence is recorded in the PR/report.
CodeRabbit CLI could not authenticate at review time; no review was completed.
The [source study](../issue30-source-study.md) pins T/U and the runtime image.
The final A/B rules below supersede the preparation gaps in the original plan;
neither they nor a passing G0 receipt grant hardware authority.

## Invariants and RED

- Do not replace runtime libraries, stub ABI symbols, alter upstream tests,
  disable content checking or claim a build failed for a hardware reason.
- Default wrapper capture has no devices; hardware requires a separate
  attempt/phase/head/boot/environment/receipt-bound owner approval. An incomplete
  G0 receipt prevents device mappings even with an approval file.
- Exit zero is not acceptance. Exact executed non-skipped GoogleTest XML,
  topology/identity/firmware observations, diagnostic review, lifecycle and
  Watcher gates are independent. Raw streams are not a result transport.
- Fresh directories, exclusive/no-replace atomic publication; no overwritten
  attempts. Binary/container/cleanup absolute budgets are 40/50/60 seconds.
- Initial RED: `uv run pytest tests/test_issue30.py -q` failed import before
  implementation (exit 2). Behavioral RED:
  `uv run pytest tests/test_issue30.py::test_uncabled_warning_must_match_chip_identity -q`
  failed with accepted instead of diagnostic (exit 1): positive control passed,
  then a single PCIe-index mutation in an uncabled warning exposed a missing
  identity association. That gate is now implemented. Negative cases start
  with a positive control and assert the specific rejection reason.

## Build and isolated execution receipt

The checked-in `receipt.json` describes the actual attempts; raw receipts,
compiler/link streams and intermediate files are retained under the relative
`out/issue30/g0` role. `enodia/tt/bench/issue30_build/CMakeLists.txt` compiles
**unmodified upstream test translation units** with the upstream pinned
GoogleTest/gmock_main and headers, linking the image's audited libtt_metal and
libtt_stl and libtt-umd. It does not build replacement libraries or new kernels.
`tools/build_issue30.py` hashes inputs, toolchain, commands and outputs. Runtime
library pin is the same one audited for #120. See the receipt for actual success
or stop phase; no hardware-readiness claim follows from compile alone.

Isolation is non-root, network none, read-only root/source/dependencies, no
capabilities, no-new-privileges, no mapped devices and private writable build/
output/scratch only. Scratch is mode 0700, owned by the non-root container UID;
no shared writable temporary directory is used. Docker 29 rejects user mounts
under proc here. Engine
`HostConfig.MaskedPaths` successfully masks sys, proc-bus and proc-driver,
verified empty by the child before work. No systempaths-unconfined or privileged
fallback was used. Earlier mount failures are retained as failed attempts,
not counted as builds. Both direct container exit and build receipt are checked;
a successful Docker cleanup command does not turn a failed build into success.

Device-free checks use `LD_BIND_NOW=1`, Watcher=1 and the same masked sandbox.
Listing must include the two intended selectors. The first negative attempts reached a missing runtime-root error and are
**not qualified device-absence evidence**. A separate runtime-root RED test
fixed the default sandbox environment before fresh v2 attempts. Hardened v3
attempts repeated eager listing and zero-chip refusal with private scratch;
the successor receipt binds those new attempts without altering old files.
A non-list invocation without devices must not yield eligible A/B evidence,
regardless of GoogleTest exit;
the wrapper's non-list device-free CLI returns 2 and `judge` explicitly rejects
`device_free=true`. Loader/list/absent outcomes are recorded separately in the
receipt, not inferred from build success.

## Wrapper, schemas and acceptance

Entry: `uv run python -m enodia.tt.bench.issue30` with `plan`, `capture`, `judge`,
`--phase A|B` and a safe `--attempt` identity. `plan` emits role-normalized mounts.
There are **no arbitrary path CLI flags**. Assets are fixed at
`out/issue30/g0/assets`; isolated outputs at `out/issue30/g0/checks/<attempt>`;
hardware outputs at `out/issue30/runs/<attempt>`. Owner inputs have fixed slots
under `out/issue30/observations/<attempt>`: `before.json`, `after.json`,
`approval.json`, `review.json`, and B's `discovery.json`. The selected G0 receipt is fixed
at this document's current `receipt-v22.json`; historical receipts are never overwritten. Paths must remain canonical, beneath their
program-owned roots; identity is validated before any file/process operation.

`capture` defaults to device-free; **`--approved-board`** additionally requires
all separate owner/admission gates. No such branch was invoked in G0. Current
wrapper/build/test/lock-file hashes must match the receipt, not just binary
hashes. Source/device nodes never come from inherited TT variables; only the
two approved nodes and fixed BDF visibility are allowed. Node names must resolve
through the corresponding sysfs class-device link to the approved PCI function;
admission does not open a device node or read a PCI register. Docker arguments have
an option terminator and returned container IDs must be 64 lowercase hex digits.
Start uses that ID, not the attempt name. API and CLI use the same fixed Unix
socket; inherited Docker routing variables are excluded from CLI calls. An
unobserved/invalid create response records an unknown lifecycle and cannot claim
clean termination, even if a subsequent listing is empty. Unidentified or
unrelated containers are never deleted.
Canonical path, stale-receipt and daemon-ID mutations have negative tests.

- `issue30-environment-v1`: attempt/boot/image/KMD/Watcher plus exactly the two
  serial/PCI identities, runtime chip-to-PCIe-index map, bundle, CMFW, base ERISC,
  phase-appropriate ERISC/ETH observations, AICLK and DRAM status. A and owner-bound B may use null
  ERISC/ETH heartbeat only with `unobservable[field]` equal to the exact source-
  cited pre-19.9 reason (see admission.REASON). Observed bad/low values still
  refuse. Current
  hardware inputs also require `topology` equal to the precommitted
  [two-hypothesis policy](../issue30-a-topology.json), with `links=[]` and
  `uncabled=[]`: lane/core pairs are learned as observations, never predefined
  expectations. Before/after stable values and the full policy must match;
  progressing `arc_heartbeat={first,second}` and `temperature_c` are observations,
  not stable identity. Both phases require ARC pairs to advance and idle AICLK=800. Node paths
  appear only in private execution inputs. Minimum source gates: KMD 2.8,
  bundle 18.5, ERISC 1.4.1; they are necessary, not sufficient for first training.
- `issue30-owner-approval-v2` for A: exact attempt/phase/head/boot and SHA-256 of
  canonical environment/G0 receipt, owner 2026-11-24 once-only scope and separate
  operator admission correction/ADR. It records supplied authority, not agent-
  generated permission. B uses approval-v3 binding its separately supplied
  one-use owner scope, accepted-A digest, same cabling and no A recheck; it never
  inherits A authorization.
- `issue30-execution-v1`: immutable direct container/client exits, started/
  timed-out/terminated/device-free state, elapsed time, binary hash, image,
  actual argv/environment and raw/ps/lifecycle companion hashes. No exit is
  inferred if observation was prevented. Unknown Watcher state stays null.
- `issue30-review-v1`: separate owner-reviewed attempt/execution/before/after
  hashes and Watcher-clean observation; never edit the execution file to add a
  health verdict. This is supplied observation, not automatically obtained
  telemetry. B additionally needs the canonical owner-accepted A observation
  record at the identical baseline fingerprint/boot/unchanged cabling and a
  recomputed full H1 topology, not a relabeled verdict. Original A rejection is
  immutable. B's Watcher log must be in capture's artifact manifest and match
  review hash/clean dump scan. Smoke stdout is not a health report.
- `issue30-verdict-v3`: accepted_discovery (record H1/H2), link_not_established
  (zero/partial peers), unexpected_topology, or rejected for invalid evidence;
  includes every parsed QSFP record in `observed_qsfp`, the `topology` decision,
  baseline and XML/raw-stream hashes plus `firmware_observation` and `xml_present`.
  Missing/first-core-only firmware output stays unknown. B can only produce
  accepted_transfer after owner-accepted A link evidence, recomputed topology,
  phase-appropriate diagnostics/Watcher, source-bound five-packet assertions and
  matching post-state. Per-core versions and independent ETH health may stay
  reasoned unknown under the scoped owner amendment, never inferred healthy.
  V1 remains for historical exact-table CPU fixtures, not hardware admission. XML uses
  defusedxml, is bounded, rejects declarations/entities and must contain exactly
  the expected executed, completed, non-skipped testcase and no errors/failures.

A's bounded, token-based source-report parser avoids unbounded backtracking
and strips the source logger's filename/line suffix before interpretation.
It requires exactly two chip headers, expected PCIe indices, one matching
firmware-bundle establishment and zero retrain counts. The H1/H2 policy requires
all eight QSFP records per card, unique channels/cores, peer-to-other-card
reciprocity and the declared same-port pairs, not a fixed lane permutation.
H1 connects {4,5,6,7}; H2 connects {8,9,10,11}. Four undirected links matching
either is accepted; a reciprocal proper subset or zero peers stops as
link_not_established. One-way/loopback/foreign/wrong-port/mixed-hypothesis
connections stop as unexpected_topology. Missing/duplicate records are invalid
evidence, not inferred physical DOWN.

Unknown warnings/errors/fatal/critical diagnostics still refuse. Only the
source-shaped DOWN/unconnected summary for a matching observed chip/PCI/channel/
core can participate in classification; it may describe an untrained expected
channel and therefore lead to the no/partial-link stop, never a health pass.
No firmware warning is exempt. Source: system-health source:344-363. See the
[first-transfer plan](../issue30-first-transfer-plan.md#frozen-a-topology-hypotheses-owner-report-not-a-hardware-observation)
for owner testimony versus conversion, riser/cable uncertainties and three-way
outcome meaning. The parser uses source SemVer's
three-component stable log form (U semver.hpp:57-61) and the `x-y` core strings
from U `device/types/xy_pair.cpp:11`, preserving raw bundle observations
separately. These source-format gates have explicit RED/GREEN tests.

Tests' health/XML/firmware examples are explicitly **synthetic, source-derived,
not board output**. They do not establish that real diagnostics match this
parser. Any unexpected real format fails closed; do not edit parser mid-run or
retry. B content verification is upstream kernel/host assertions, not a PASS
substring; a skip, missing/extra testcase, timeout, bad environment/Watcher or
lifecycle evidence rejects it even on exit 0. Missing before/after/review files
cannot produce an accepted record.

## Firmware: what 19.6.0.0 predicts for A

| Evidence in pinned source | Prediction, not a board observation |
|---|---|
| U `device/topology/topology_discovery.cpp:554-602`, `device/firmware/firmware_info_provider.cpp:324-337` | 19.6 is between 18.5 minimum and 19.7.1 latest-supported. This bundle alone is not rejected and does not cause the older-than-minimum warning. Both-card mismatch is a default error. |
| T `INSTALLING.md:26-42` | The install guide lists 19.8.1; it is not the runtime minimum check. No automatic update is necessary merely to satisfy that text. It does not prove 19.6 trains links. |
| U `device/topology/topology_discovery.cpp:302-306,627-664`; `device/api/umd/device/firmware/erisc_firmware.hpp:20-25`; `device/firmware/firmware_utils.cpp:80-99` | Per-core base ERISC <1.4.1 can warn; inconsistent versions can stop discovery. Version is read from core major/minor/patch addresses, not the unavailable telemetry field. **BH discovery skips its heartbeat check**; the absence of warnings cannot prove heartbeat health. A permits source-justified unobservable fields; it never infers ETH health. The late-night owner amendment permits reasoned B unknowns only behind canonical owner-accepted A links, identical boot/cabling and all other gates. No per-core inventory is invented. |
| U `device/firmware/firmware_info_provider.cpp:212-230` | On BH 19.6 telemetry ETH_LIVE_STATUS remains zero and ETH_FW_VERSION is unavailable; neither zero proves link-down or ERISC version. Use per-core status/heartbeat and discovered peers. |
| U `device/tt_device/blackhole_tt_device.cpp:309-336`, `device/topology/topology_discovery_blackhole.cpp:207-209` | PORT_UNKNOWN can enter the long firmware-training wait; host retrain is skipped. Our watchdog stops it, not a larger training timeout. Settled-down can return with no peers. |

The pinned wheel supplies runtime firmware ABI headers, not an installed
firmware bundle or a CMFW implementation revision. No contrary requirement for
19.6 was found in its packaged runtime source. An update remains an owner-only
option if firmware evidence warrants it: retain both-card pre-state; choose a
vendor-supported exact bundle/checksum and matching toolchain; separately
approve flashing/reset/power-cycle scope; then recapture versions/health/new
boot and invalidate old approvals. No update command is included in this
executable wrapper, and no flash tool was invoked.

## Cable/port result and three-line physical checklist

T `tools/scaleout/board/board.cpp:330-350` maps P150 ASIC 0 port 1={11,9},
2={8,10}, 3={7,5}, 4={4,6}. This is not the sorted logical-core index: use the
SoC descriptor to translate ASIC channels/harvesting to the reported cores.
Public [Blackhole multi-card docs](https://docs.tenstorrent.com/aibs/blackhole/multi-card-topologies.html#port-and-card-numbering)
state port 1 is furthest from the motherboard, port 4 closest, one passive
QSFP-DD cable gives two links, and any port pair is valid for two cards. That
current public guide is supplemental, not part of the runtime source pin.
Its four-channel description does not override T's RELAXED MGD policy.

Owner now reports two same-number cables (1-to-1, 2-to-2), counting from nearest
to furthest motherboard, without physical-to-serial identification. Record that
statement separately from H1's vendor-number conversion and H2's alternative.
The symmetric card swap is immaterial; riser orientation, cable type and exact
lane correspondence remain uncertain. Frozen input: [policy](../issue30-a-topology.json).

1. Confirm which near/far direction was meant on the risers; retain both H1/H2 until observed.
2. Supply cable type/part and confirm two cables/seating; do not recable or infer two links merely from cable count.
3. Review the H1/H2 sets and reciprocal same-port rule; no physical serial assignment or exact lane guess is required.

## Host prerequisites (read-only snapshot)

`host-readonly.json` is a safe reduced snapshot, not a board environment record.
On the execution host: 1-GiB pages total 8/free 7/reserved 0; default-size 2-MiB
pages total 0; both hugetlbfs mounts exist. Meminfo's HugePages_Total=0 describes
the default 2-MiB pool, not absence of the separate 1-GiB pool. Installed KMD
module file version is 2.12.0; the tenstorrent loaded-module sysfs directory
was absent. Do not call that a loaded driver version or board-ready host.
No hostname, device-node open or setting change was used.

T `tt_metal/llrt/tt_cluster.cpp:395-414` and U `device/cluster.cpp:430-437`
auto-size host channels by chips per closest MMIO. For two PCIe-local chips,
this is one channel each. U `device/hugepage.cpp:56-98` requires at least one
1-GiB page per MMIO device: **two pages**, conditionally covered by 7 free.
This is not proof of NUMA/permissions/DMA/device access. Owner verifies current
loaded KMD, page mount/permissions and free capacity on the actual board host.
If fewer than two pages are available, separately approved host administration
can reserve at least two 1-GiB pages at boot and mount a pagesize=1G hugetlbfs
at the UMD expected mount role; do not write counts/mount/change permissions
in this task. No increase is justified by the observed pool alone.

## Final approval units (one screen each)

### A: `issue30-a-discovery-watcher-v1`

- Gate: completed G0 receipt + clean/pushed approved head + current owner
  two-card identity/bundle/ARC/clock/DRAM/host observation plus the committed
  H1/H2 policy. Null ERISC/ETH values require exact source reasons; known low
  version or unhealthy heartbeat refuses. No guessed lane table or ETH health.
- Execute only Cluster.ReportSystemHealth, Watcher=1, fresh named container,
  binary/container/cleanup deadlines 40/50/60 s. Both cards are opened by UMD;
  second card serial 0000040331914124 / PCI 0000:09:00.0 is explicitly in scope.
- Prediction on 19.6: no bundle-minimum rejection solely for that version;
  per-core firmware/heartbeat and physical training remain conditional.
  PORT_UNKNOWN may reach our cap; settled down may return no peers/exit 0.
- Record accepted H1/H2 only for the full reciprocal four-link topology and all
  other health/lifecycle gates. Zero or reciprocal partial peers stops as
  link_not_established; other topology stops as unexpected_topology. Invalid
  format/health/identity/watchdog evidence is rejected, never inferred DOWN.
  Every raw stream and parsed observation is retained; no automatic B or retry.
- Risk: both-device initialization and firmware waits; no payload or timing
  result. Reset 0/retry 0. Recovery needs separate owner scope/approval.
- B1 discovery evidence only; B3/B4 unmeasured. Owner reviews A before B.

### B: `issue30-b-fabric1d-smoke-watcher-v1`

- Separate one-use owner approval after canonical owner-accepted A observations, identical boot/baseline/cabling and
  source/build hashes; known acceptable ERISC/ETH health plus per-core version
  inventory and links confirmed by A output. First-core-only or missing output
  is not enough and needs owner judgment; the A observability exception cannot
  enter B. Only Fabric1DFixture.TestUnicastConnAPI1DSmoke;
  explicit two-card mappings, FABRIC_1D/default dispatch/default two-ERISC,
  Watcher=1, binary/container/cleanup deadlines 40/50/60 s, fresh attempt.
- Prediction: after mapping/firmware/EDM handshake, upstream five checked
  packets reach receiver and close completes. Cold JIT may hit cap; no extension.
- Accept only exact executed non-skipped XML/assertions, accepted A fingerprint,
  unchanged phase-valid pre/post environment (reasoned firmware unknowns retained), clean Watcher/lifecycle and no new
  diagnostic. No health result is inferred from exit 0 or the smoke's stdout.
- Stop on skip/missing/extra/failed test, content mismatch, watchdog, unknown
  close state, new warning/error or either-card health drift. No fallback to
  legacy/2D, reset, retry, firmware update or cable action.
- Risk: programs/L1/ERISC/routing/credit/NoC state on both cards; possible hung
  peer. One verified transfer advances B1 and the #13 hardware prerequisite;
  it proves neither FPGA compatibility nor B3 jitter/B4 latency/B5/B6.

Morning owner list: both-card identity/base firmware/health; passive cable
type/orientation and frozen H1/H2 policy; loaded KMD/hugepage access; completed G0 receipt;
then **separate A and B approvals**. No timing/new-kernel run is authorized.
