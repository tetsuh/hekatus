# Issue #199 record schema and phase integration

This document describes preparation, not measured RTT or hardware authority.
See the [precommitted plan](issue199-rtt-plan.md) and [ADR-0023](../adr/0023-defined-boundary-rtt-phase.md).

## Atomic raw result

ADR-0018's existing native publisher is reused without alteration. Inside the
container the only target is `native-ATTEMPT/result/result.json` under capture.
Identity and an empty canonical parent are validated before fixture/device setup.
Exclusive/no-follow staging, file sync, no-replace rename and directory sync are
mandatory; partial temporary bytes never count as a result. Streams are not a
result transport. The outer envelope remains `issue120-native-result-v1`, with
exactly schema, attempt_identity and result; the inner result is
`issue199-raw-v2` with exactly (raw-v1 is historical, not silently upgraded):

- schema;
- clock_mhz: two positive exact integer API AICLK observations before compilation;
- clock_mhz_after: two positive exact integer API observations after completion;
  neither vector is required to equal800/1350 or interpreted as calibration;
- channels: the two selected physical Ethernet channels, each4..7;
- nodes: two [mesh, chip] fabric node pairs;
- workers: two [logical_x, logical_y, virtual_x, virtual_y] coordinate rows;
- words: exactly two arrays of314 exact unsigned uint32 words, role0 then role1.

Both stored counter halves are software-extended low32 values, not low/high
register reads. The extension follows Issue120; status6 refuses an observed
half-range sampling ambiguity. A whole missed wrap is not reconstructible. No timestamp or status field is parsed from
stdout. Both role tables are necessary even if the outer XML succeeds.

| Word offset | Meaning |
| --- | --- |
|0..2|magic0x199ec001, version2, role0/1|
|3|status:0 incomplete,1 completed,2 credit timeout,3 receive/flush timeout,4 sequence jump,5 content mismatch,6 clock ambiguity|
|4..7|completed exchanges, error count, final receive completion counter, payload word count16|
|8..135|32 pairs of [begin_lo,begin_hi,end_lo,end_hi] adjacent timestamp reads|
|136..297|18 rows: sequence and four [lo,hi] timestamps (TX0,credit,submit,RX/done)|
|298..313|final received payload words, independently rechecked on host|

For responder role1, TX0 is after its incoming packet's complete validation;
RX/done is after its local reply-source reads have flushed. This is a separate
same-card diagnostic, never a clock-synchronized subtraction from role0.
Each packet's whole content is checked by both workers; each row sequence and
completion count, error status and final payload are additionally host checked.
A missing reply times out; skipped/duplicate completion counters or content
mismatch refuse. These checks concern the finite exchange, not a global link
loss/reordering guarantee. No per-packet raw status not actually emitted is
invented. Kernel source binding is part of the evidence.

## Interpretation versus live judgment

`uv run python -m enodia.tt.bench.issue199 plan --attempt issue199-example`
is board-free and prints a zero-device sandbox request, unchanged40/50/60s
limits and execution_authorized=false. There is no approval-generation CLI.
`interpret --attempt ATTEMPT` reads only the identity-derived canonical
`out/issue30/runs/ATTEMPT/native-ATTEMPT/result/result.json` slot, bounded to64KiB.
It has no input-path override; traversal identities, symlinks and escaped roots
refuse before reading. It reports16 RTTs, min/median/nearest-rank p95/max, two
warmups and both overhead arrays plus a min/median/max object per card under
`overhead_summary_ticks`. No summary is subtracted from RTT. It always reports
eligible_for_admission=false, one_way=null, frequency_calibrated=false,
time_conversion=null and both vectors in api_aiclk_mhz. Frequency uncertainty
between observations is unbounded; no nominal conversion is emitted.
No bare-wire, calibrated nanosecond, host visibility or p99.9 claim is emitted.

The separate `capture` entry requires external, exact-phase owner approval and
all inherited live gates before resolving device mappings. It is NOT executed
by this preparation. Capture always returns a non-success interpretation status:
only the separate `judge` can publish a validated RTT result. Judgment checks
manifest/review fingerprints, both raw observation roles, canonical discovery,
source/binary provenance, native XML/markers, diagnostics, Watcher, container
cleanup and modern request clocks before consuming the raw result. Nonempty
invocation kernel_args.csv, kernel_includes.hpp, kernel .o files with paired
.o.dephash dependencies, both single-rank mapping YAML exports and runtime layout
are mandatory, not just optional manifest entries. Pinned JIT removes temporary
.d files after producing .dephash. Coherently deleting a role produces a named
rtt_generated_* refusal even when outer fingerprints have been rebound. It never
turns a raw interpretation or incomplete offline audit into run authority.

Issue #208 additionally binds BOTH echo roles: each pinned-format CSV row names
`/capture/cache/BUILD/kernels/echo/KEY/brisc/`, its FULL_KERNEL_NAME must name
that same echo/KEY and its sole compile-time ARGS is0 or1. The same manifest
must contain echo/KEY/kernel_includes.hpp including the exact harness echo.cpp,
BRISC brisck.o and its paired dephash. Both distinct roles are required; generic
fabric/dispatch initialization artifacts or mixed keys refuse. The grammar is
source-based (`jit_build/kernel_args.cpp:31-69`, `genfiles.cpp:375-390`), not an
observed echo dispatch: no hardware echo has yet been run successfully.

## Wrapper seams and storage

Existing A/B remain their own workloads. The shared wrapper accepts the new
owner-unit identity family solely to bind a future official A and B4-L0 together;
the old smoke approval generator explicitly refuses B for that family. A future
A is a separate, once-only official discovery authorization, not an implicit
step granted by a B4-L0 approval. New B4 approval schema
`issue199-owner-approval-v1` binds phase, attempt, head, boot, environment/receipt
hashes, date, both card identities, exactly one invocation, Watcher and caps.
No consumed2026-11-25 approval is upgraded or made reusable.

B4 uses `_authorize_environment`, `_admit_series`, `_approved_nodes`, request,
capture and the same Engine/CLI transport, request-decision freshness checks
and ID-only cleanup. Existing A/B defaults stay unchanged. A successor receipt
binds the new sources/qualification; original receipts and measurements remain
immutable. Qualification of new objects and host linking is separate from the
reused historical official native qualification.

The new capture/observations use the existing canonical wrapper slots under
`out/issue30/runs/ATTEMPT` and `out/issue30/observations/ATTEMPT`. Raw files are
`telemetry/before-B/snapshot1.stdout` through snapshot5 and likewise after-B;
A has its own before-A/after-A slots. This uses the existing B transport role,
not the old five-packet B approval or semantics. All stdout/stderr, Watcher,
XML, native envelope, execution, capture/create/start clocks, manual review,
raw telemetry and matching hashes must survive under out/. The compile sandbox
and its raw inputs/outputs live separately in `out/issue199/COMPILE_ATTEMPT`.
Never clean a failed capture or replace raw bytes with public derivatives.

The seven-finding operator correction compiles both programs for their same
unit MeshDevices before either launch. A CPU callback sequence verifies that
compile failure starts neither worker; the real host is independently linked
against the pinned API. Compilation stays inside the one approved attempt, not
a previous invocation's cache prewarm, and outside RTT/worker receive deadlines.

Build qualification verifies clean pinned T/UMD and all seven mounted dependency
trees, then checks tracked bytes AND rejects extra/ignored files. Copy only
verified inputs into separately readonly-mounted source/dependency snapshots;
the harness snapshot is an explicit17-file allowlist, including the historical
compile support archives. No original include root, Git metadata or unused
Gitlink content is used by the compiler. Recheck closure/bytes inside the sandbox
before compilation, before host configure and after build. GoogleTest uses the
existing build-receipt pin b796f7d44681514f58a683a3a71ff17c94edb0c1; all244
tracked blobs are verified. An ignored fixture or changed dependency refuses
before preparation/compile, even if ordinary Git status does not list it.
Git blob SHA-1 is used solely for Git object-format compatibility, with
usedforsecurity=false, not as a newly selected security primitive. Inventories
and verification counts remain in the attempt-owned capture/proof. The launcher
requires confirmed exited status, successful attach and this attempt's passing
report/binary. Both completion and receipt qualification require exact inputs,
source_verification, dependency_verification and include_roots_closed=true;
per-case rows additionally require compiler argv, stdout/stderr hashes,
object/dependency-file hashes and nonempty hashed input dependencies. Echo
missing-API control requests retain full normalized argv/cwd/environment/source/
support inputs, differing only in the one missing API token. Checkout exclusions
never apply to compiler snapshots: strict closure rejects even .git or unused
gitlink content, with only the independently verified UMD graft permitted;
missing fields cannot produce a successful launcher result. It saves the validated ID before publication inside cleanup's
try/finally. All compiler/CMake raw streams open exclusively before spawning,
including the reused official cases; timeout bytes remain evidence, not success.

The production B4 bootstrap imports only stdlib helpers before exec. Its original
identity grammar is preserved; ISSUE199_ATTEMPT is sealed in the B4 request and
must equal the single argv identity before preparation. The execution format
allows that exact marker only with the explicit RTT identity; historical A/B
still reject extra environment keys. Missing image assets refuse as
rtt_runtime_dependency. Device-free bootstrap-controls-v1 runs the actual fixed
production argv/environment, reaches the real native zero-chip refusal, and
rejects one missing-library mask and one foreign argv identity. It is startup/
refusal proof, not an echo result or evidence that either physical card is healthy.

The renewed controls use independently owned masks and environments. Whole
normalized Docker requests retain every field; only the attempt environment/argv
slot and capture mount location are normalized. All other mounts remain visible.
Recursive comparison identifies one mask addition, one argv identity change, or
one source/dependency mount change. The latter also retains full before/after
file inventories proving exactly one changed file. Git metadata for demonstrating
ignored-file status lives OUTSIDE the mounted snapshot. Git subprocesses remove
inherited GIT_* variables before init/check-ignore and export queries. Bootstrap
import controls are installed before exec_module and inspect fromlist.

No reset/retry/fallback or unresponsive-card telemetry is authorized. A missing
asset, new generated configuration, stale link evidence or missing fresh raw
series is a stop, not permission to refresh anything. Public records omit local
machine names/absolute checkout paths; original private bytes remain retained.
