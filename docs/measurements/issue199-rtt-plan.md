# Issue #199: defined-boundary echo RTT preparation

## Invariants (before implementation or execution)

1. This PR is board-free. No board telemetry, device opening, tt-smi writes,
   workload, reset, retry, cable change or firmware is authorized. All earlier
   #30 invocation scopes are consumed. A new owner decision is mandatory.
2. Preserve the #195/#202/#204 identity, raw DRAM, freshness, ARC, 800 MHz,
   provenance, quiet-host, empty-container, sandbox, Watcher and cleanup gates.
   Missing evidence refuses; an incomplete offline audit is not admission.
3. Keep raw telemetry, native capture, generated arguments, objects, dependencies
   and receipts under worktree `out/`, never solely in temporary task storage.
   Public privacy-reduced copies are separate, not replacements for raw hashes.
4. Use pinned official TT-Fabric, not custom ERISC firmware. No fallback to
   legacy EDM, 2D, synthetic descriptors, BENCHMARK_MODE or same-card recabling.
5. RTT endpoints use the initiating worker's clock only. No RTT/2, cross-card
   timestamp subtraction, bare-wire propagation or host-visible latency claim.
   B6 offset/drift/uncertainty and B5 ordering remain open.
6. Finite data and explicit content/sequence/completion evidence are necessary.
   Exit zero, a PASS word or a gtest marker is insufficient.

## Pinned source and method

T = tt-metal v0.75.0 `d9a68815f5fcf08a5bfbffb6f1f811823fba8edd`;
UMD = `bc77ac2f7382ffeb9fa5430055f0854d53979489`. Image and library are
unchanged from #30. T paths below are immutable source references.

- `tests/tt_metal/tt_fabric/common/fabric_fixture.hpp:79-163,190-194`:
  strict FABRIC_1D, two unit meshes, enqueue responder before initiator, Finish
  both programs and close through the official fixture.
- `tests/tt_metal/tt_fabric/fabric_data_movement/test_basic_fabric_smoke.cpp:39-175`:
  control-plane node/channel selection, worker connection runtime arguments,
  BRISC configuration and L1 result readback.
- `tests/tt_metal/tt_fabric/test_infra/kernels/tt_fabric_latency_{sender,responder}.cpp`:
  official worker connection/header and echo pattern. Do not copy its truncated
  uint32 elapsed storage, post-send start boundary, tail-word-only completion,
  or infer one-way time by subtracting responder time.
- `tt_metal/hw/inc/internal/tt-1xx/risc_common.h:245-251`: get_timestamp reads
  the low register, latching the high register, then combines both into uint64.
  Blackhole addresses are defined in `internal/tt-1xx/blackhole/tensix.h:228-229`.
- `tt_metal/fabric/hw/inc/edm_fabric/fabric_edm_packet_transmission.hpp:96-125,190-212`:
  fused payload write with flush=true flushes transaction IDs into the NoC
  pipeline before issuing the atomic notify. Pipeline/source flush is not by
  itself proof of destination completion or B5 host DMA ordering. The RX
  boundary independently requires the expected counter AND every payload word.
- `tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp:285-307,317-328,597`:
  slot/credit polling, payload/header submission and connection close.

### Clock and counter

Store both words of every raw 64-bit counter; unsigned modular subtraction
handles a wrap. Refuse any interval >=80,000,000 ticks (nominal 100 ms), zero
RTT, decreasing within-sample offsets, duplicate sequences or incomplete rows.
At nominal 800 MHz a tick is 1.25 ns; 32 bits wrap after 5.36870912 s, whereas
64 bits wrap after about 730.7 years. No low-word-only extension is used.
The host records get_clock_rate_mhz() for each card and requires 800; before/
after telemetry must also say 800. These observations do not calibrate frequency
or bound mid-run DVFS/drift. Primary results are ticks; any nominal conversion
is explicitly labeled uncalibrated and is not a B6 calibration. Different card
clocks are never assumed synchronized, including responder diagnostics.

### Payload, route, cache and credit

One 64-byte payload (16 uint32 words), deterministic sequence-derived contents
in every word, one outstanding exchange, two warmups plus 16 recorded samples.
Both directions are unicast, one hop on strict FABRIC_1D. Select the lowest
available forwarding channel independently in each direction and retain the
actual channel, fabric node IDs and physical/virtual worker coordinates.
Admission requires owner-bound reciprocal H1 links; a route is not a panel-port
or physical-wire latency statement. No load, alternate route or control run is
implicit. There is no sustained-input or production backpressure claim.

Each worker disables its L1 data cache and invalidates before polling/validation.
Host initializes receive buffers and monotonic completion counters before either
program launches; no receiver kernel reset can race an early sender. Separate
send/receive/result storage is reserved and bounds checked against L1 capacity.
Official generated credit/buffer configuration is retained, never hardcoded.
Credit polling stays inside the measured initiating boundary. Retain generated
kernel arguments, router policies, Watcher names and runtime layout; unknown
credit occupancy is not reported as empty. Fresh attempt JIT/cache only; no
prewarm or copying caches. Before starting either worker, compile BOTH programs
for their actual unit MeshDevices using `tt_metal::detail::CompileProgram`.
The callback sequence is compile0,compile1,launch1,launch0,wait0,wait1; any
compile failure prevents both launches. Compilation remains inside this one
fresh approved attempt and the40/50/60s caps, not a separate warmup invocation.

Pinned source basis: `fabric_fixture.hpp:135-160` moves each program into a
MeshWorkload on nonblocking launch; `distributed/distributed.cpp:117-127`
compiles synchronously before enqueue. Nonblocking does not mean JIT-free.
`api/tt-metalium/tt_metal.hpp:175-198` and
`impl/host_api/tt_metal.cpp:1198-1201` expose the official compile-only API.
`impl/program/program.cpp:2161-2169` returns immediately for an already compiled
build key. Compiling with the same MeshDevice before the move therefore removes
both JITs from the responder's receive deadline and RTT. Later enqueue still
performs its normal allocations/loading/dispatch. Scheduling or setup can still
cause a bounded stop; no deterministic launch-latency guarantee is asserted.

### Exact boundaries

- TX0: initiating BRISC get_timestamp immediately before polling its local EDM
  write-slot credit, after filling the complete sequence payload.
- TX-credit: same clock immediately after credit is available, before issuing
  the payload/header APIs. TX-submit: immediately after those APIs return.
  These are worker enqueue boundaries, not PHY transmission or remote completion.
- RX: local completion counter equals this sequence AND all 16 received words
  match, then initiating BRISC takes get_timestamp. This includes polling and
  byte validation, local NoC delivery, responder validation/turnaround, queue/
  credit/service effects and both fabric traversals.
- RTT = unsigned RX - TX0 on the initiator only. Preserve TX0, TX-credit,
  TX-submit and RX, not only the difference. The responder records its own
  receive-validation and reply submission boundaries as separate diagnostics;
  never subtract responder timestamps from initiator timestamps.

The fused write uses flush=true; the notification is monotonic (1..18) and
is never reset during the exchange. A counter beyond the expected sequence or
any payload mismatch stops that worker. A poll exceeding 80M ticks records a
bounded stop. Official connection open/close and any other internal API waits
remain additionally bounded by the external 40/50/60 s watchdogs.

### Overhead, samples, statistics and predictions

Within the same invocation each worker records 32 adjacent get_timestamp pairs
before connecting. Preserve all raw pairs; report their minimum/median/maximum
as timestamp-read/harness baseline, not a calibrated correction. No subtraction
of a median from an individual RTT. Compiler barriers surround timestamp reads.
The receive-validation/polling overhead remains included. Source inspection and
object/dependency checks are board-free; LTO object compilation is not linked
instruction timing. Actual overhead is unmeasured until an approved run. An instrument-off/Watcher-off comparison needs new approval.

Exactly 18 exchanges, first two labeled warmup, no adaptive sample extension or
retry. Accept only both full result tables, status, counts, monotonic sequences,
zero content/drop/timeout evidence and final echoed bytes. Report all 16 RTTs,
min/median/nearest-rank p95/max, sample count and overhead. No p99/p99.9 or tail
bound from this small finite set. Maximum is observed maximum, not a guarantee.
Sampling quantization is at least one nominal tick per endpoint; read/poll/
validation overhead, clock stability and Watcher perturbation are unresolved,
so no claimed total uncertainty bound or physical attribution is justified.

Prediction: compilation and content/sequence invariants should pass; run may
stop at admission, initialization, credit wait or cold JIT before any RTT.
Finite RTTs should exceed adjacent-read overhead; no numerical latency range is
asserted before measurement. A contradiction is evidence to retain, not retry.

## Board-free qualification and refusal controls

Use #196's compiler, pinned image headers, real BRISC firmware driver and frozen
processor/defines/Watcher options; compile both role specializations and all 24
unchanged official dispatch/router/smoke cases. Retain argv, generated headers,
object/dependency hashes and raw compiler streams. Object compilation
is not device dispatch, full firmware linking or physical correctness.
Host build uses the official fixture and pinned library. Before any compilation,
require clean pinned TT-Metal/UMD and all seven mounted dependency trees, including
GoogleTest at b796f7d44681514f58a683a3a71ff17c94edb0c1. Verify tracked blobs AND
reject extra files, including ignored headers. Build only from separately mounted
readonly snapshots containing those verified trees and an explicit16-file harness/
support-input list. Original include roots, Git metadata and unused gitlinks are
not exposed to compilation. Recheck snapshot closure/bytes inside the sandbox,
at host configure and after build. An ignored root fabric_fixture.hpp or edited
GoogleTest header refuses before any compiler/preparation, not at later admission.
Completion and receipt qualification share mandatory exact input/source/dependency
provenance checks; closed-input flags or missing fields never imply success.
Compiler streams open before spawn and remain on timeout. The launcher requires
confirmed exited state, successful attach, an attempt-bound passing report and
matching binary bytes; created/nonrunning/exit0 alone refuses. CPU tests use only
synthetic/committed inputs, including a coherent positive followed by one
mutation and a named refusal, then restoration. Required mutations: payload,
sequence, missing row, clock type/wrap/limit, route, status/count, atomic envelope,
phase/approval/head/receipt, Watcher and inherited environment/lifecycle gates.
Live acceptance also requires nonempty invocation kernel_args.csv, generated
kernel_includes.hpp, kernel objects with their paired .o.dephash files, both
pinned single-rank mapping YAML exports and runtime-layout.json, all manifest-
bound. Pinned `jit_build/build.cpp:588-596,800-810` hashes and removes temporary
.d files, so retained dependency evidence is .dephash, not a fictitious live .d.
Coherent role deletion refuses even after all enclosing hashes are rebound.
Overhead output retains raw arrays plus per-card min/median/max, without RTT
subtraction. Clean-checkout full tests must not depend on retained `out/`.

## Proposed approval units (one screen; DO NOT EXECUTE)

Two separate exact-head/boot/image/binary/receipt/date/identity-bound one-use approvals:
1. **Fresh A / Watcher=1 / once:** Cluster.ReportSystemHealth, both established
   cards/cables,40s process/50s container/60s cleanup. Predict accepted canonical
   reciprocal H1 discovery and reviewable Watcher evidence, or retained refusal.
2. **B4-L0 / first new kernel / Watcher=1 / once:** only after fresh accepted A
   and its manual evidence review; same40/50/60s caps. Strict1D one-hop64-byte
   echo,2 warmups+16 measured exchanges,32 adjacent timestamp pairs/card.
   Both JITs finish before either worker starts inside this fresh attempt; cold
   compilation may exhaust the cap. Predict18 valid exchanges or bounded stop,
   not a latency value. The actual production bootstrap is qualified device-free,
   not a claim of dispatch or success on either physical card.
For EACH unit: five raw DRAM readings/card before/after,>=5s spacing,<=60s age at
admission/create/start; ARC advancing,800MHz,zero uncorrectables,quiet host,
daemon AND CLI containers0,new named non-root sandbox,all inherited provenance.
Telemetry adds>=40s/unit outside capture; budget roughly2-4min for both plus
owner/manual review and preparation, with no promised completion time.
A failure/expiry means NO B4-L0; any required new A needs another approval.
Stop on identity/health/freshness/Watcher/content/sequence/diagnostic/timeout/
cleanup anomaly. New kernel may hang or make a card unresponsive: stop without
reset or further telemetry. No retry/control/Watcher-off/fallback,firmware/cable/
host changes or automatic A refresh. No overhead subtraction,RTT/2,B5/B6 claim.
This is a proposal only; no execution or merge authority.
