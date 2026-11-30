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
- `tt_metal/hw/inc/internal/tt-1xx/risc_common.h:245-255`: the documented
  low/high latch read combines uint64, but Issue #12/#104's controlled evidence
  establishes occasional +2^32 readings just after low wrap (PR #103, b0dec92).
  A shared-latch interference mechanism remains a hypothesis, not proven silicon
  behavior. Use only get_timestamp_32b() at253-255 and software extension.
  Blackhole wall-register addresses are in
  `internal/tt-1xx/blackhole/tensix.h:228-229` (L=base|0x1f0,H=base|0x1f8).
- `tt_metal/fabric/hw/inc/edm_fabric/fabric_edm_packet_transmission.hpp:96-125,190-212`:
  fused payload write with flush=true flushes transaction IDs into the NoC
  pipeline before issuing the atomic notify. Pipeline/source flush is not by
  itself proof of destination completion or B5 host DMA ordering. The RX
  boundary independently requires the expected counter AND every payload word.
- `tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp:285-307,317-328,597`:
  slot/credit polling, payload/header submission and connection close.

### Clock and counter

**Three distinct observations:** idle pre/post health telemetry remains subject
to the existing800MHz admission rule; the initialized-device API reads current
AICLK telemetry; the wall counter advances in the AICLK cycle domain. Neither
an idle reading nor one API reading calibrates all exchange intervals.

Pinned source chain (T above; U paths are relative to UMD commit above):

- [T device.cpp:723](https://github.com/tenstorrent/tt-metal/blob/d9a68815f5fcf08a5bfbffb6f1f811823fba8edd/tt_metal/impl/device/device.cpp#L723)
  delegates get_clock_rate_mhz() to Cluster::get_device_aiclk().
- [T tt_cluster.cpp:739-747](https://github.com/tenstorrent/tt-metal/blob/d9a68815f5fcf08a5bfbffb6f1f811823fba8edd/tt_metal/llrt/tt_cluster.cpp#L739-L747)
  delegates to the UMD chip get_clock(); simulator special cases are not silicon.
- U `device/chip/local_chip.cpp:528` delegates to TTDevice;
  [U blackhole_tt_device.cpp:224-230](https://github.com/tenstorrent/tt-umd/blob/bc77ac2f7382ffeb9fa5430055f0854d53979489/device/tt_device/blackhole_tt_device.cpp#L224-L230)
  reads TelemetryTag::AICLK, throwing if unavailable. It is a current firmware
  telemetry observation, not a nominal constant or an independent oscillator.
- T `tt_metal/llrt/tt_cluster.cpp:473-479` sets init_device=true and starts UMD;
  [U cluster.cpp:1026-1054](https://github.com/tenstorrent/tt-umd/blob/bc77ac2f7382ffeb9fa5430055f0854d53979489/device/cluster.cpp#L1026-L1054)
  requests BUSY during initialization. U
  `device/tt_device/blackhole_tt_device.cpp:234-253` sends AICLK_GO_BUSY (or
  LONG_IDLE for idle); `device/api/umd/device/arch/blackhole_implementation.hpp:273-275`
  defines busy1350 and idle800. This explains why idle800 and initialized1350
  can coexist; it does not prove every light echo stays1350.
- T `tt_metal/hw/inc/internal/tt-1xx/risc_common.h:245-255` and
  `blackhole/tensix.h:228-229` identify the wall reads/registers, not an
  AICLK-independent oscillator. The empirical frequency link is the existing
  [budget Q1 cross-check](../budget.md#issue-121-q1-facts--tickhost-cross-check):
  resident1350.000MHz gives host agreement+0.0642%; loaded1018..1350MHz,
  mostly near1025, weighted1050.9139MHz gives+0.1310%. Its roughly2.24s sample
  spacing and host setup/completion cost do not establish per-RTT calibration.
  Issue #104's exact2^32 phase period at1.35GHz (3.1814572563s) independently
  supports the active-clock interpretation. See design.md §12 for the controlled
  low-word fix and the distinction between established defect and latch hypothesis.

**New invariant:** raw-v2 retains two positive, exact integer API observations
per card, before program compilation and after completion. No800/1350 equality
is imposed on those API observations. The implementation emits ticks only,
`time_conversion=null`, `frequency_calibrated=false`, both API vectors and an
explicit unbounded-between-observations uncertainty statement. Missing, zero,
negative, boolean, float or string clock observations refuse. Earlier raw-v1
cannot be silently interpreted as this new instrument. No settings are changed.
Issue #146's measured Doppler power regulation permits AICLK changes even for
light work; a light echo is not proof of stable frequency.

Any future time conversion needs run-bound raw before/during/after telemetry,
API observations, time alignment/coverage and a declared frequency model. For a
justified interval frequency envelope[fmin,fmax], delta/fmax..delta/fmin is only
conditional on that envelope covering the actual interval; sampled extrema
alone do not prove it. Left-held weighted conversion must state sample spacing,
DVFS/interpolation/quantization and endpoint uncertainty; these are not calibrated
B6 bounds. Without adequate interval evidence keep ticks, not nominal nanoseconds.

**Read invariant:** extend uint32 low-word differences in software using the
Issue120 Clock pattern (`issue120_production/device.hpp:7-17`,
`issue120/q4_clock.hpp:9-26`). Store the resulting uint64 as two words; these
are software-extended values, not direct raw64 register reads. Initialize before
adjacent pairs and reinitialize after connection.open(), outside the exchange
measurement epoch. Polling reads refresh extension; a delta>=2^31 marks ambiguity
and status6 refuses. At an observed1350MHz, low32 wraps in3.1814572563s, not the
old idle-based5.37s. One exchange is budgeted below80M ticks; that is a cycle
budget, not100ms wall time. Refuse zero or >=80M intervals, unordered offsets,
duplicate sequences and incomplete tables. Whole unobserved wraps cannot be
inferred from low32 alone; frequent sampling between bounded poll operations is
a necessary instrument assumption, not proved by an external40s watchdog.
Synthetic0xfffffff8→0x00000008 verifies an exact16-tick delta across wrap.
No cross-card synchronization or subtraction is assumed.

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

- TX0: initiating BRISC software-extended low32 stamp immediately before polling its local EDM
  write-slot credit, after filling the complete sequence payload.
- TX-credit: same clock immediately after credit is available, before issuing
  the payload/header APIs. TX-submit: immediately after those APIs return.
  These are worker enqueue boundaries, not PHY transmission or remote completion.
- RX: local completion counter equals this sequence AND all 16 received words
  match, then initiating BRISC takes a low32-extended stamp. This includes polling and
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

Within the same invocation each worker records 32 adjacent low32-extended stamp pairs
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
Sampling quantization is at least one cycle-domain tick per endpoint; read/poll/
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
readonly snapshots containing those verified trees and an explicit17-file harness/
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
Both echo role build identities must join the CSV's actual build path,
FULL_KERNEL_NAME and sole role argument to the same key's exact echo include,
BRISC object and paired dephash. Initialization-only artifacts refuse. Compile
qualification requires complete per-case argv, stream/object/dependency-file
hashes and nonempty dependency inventories; id/exit-only rows refuse in both
launcher and receipt. Snapshot closure has no .git/gitlink exclusions: the sole
UMD graft is separately strictly verified. Each refusal control retains full
normalized request pairs and a one-factor recursive diff, plus whole file
inventory pairs for a snapshot mutation. Git location variables are cleared;
bootstrap import blocking precedes module execution and includes fromlist.
Overhead output retains raw arrays plus per-card min/median/max, without RTT
subtraction. Clean-checkout full tests must not depend on retained `out/`.

## Cross-root CSV source audit (final operator pass)

The CSV reader remains unchanged and deliberately refuses an echo row whose
root differs from its CSV. This is a **single-build-root scope**, not general
heterogeneous-device support. T is the pinned revision named above.

- `jit_build/kernel_args.cpp:20-22,31-69`: a process-wide map is keyed by the
  complete output directory; each dump writes the WHOLE map into its requested
  root. Multiple roots in one process would indeed expose cross-root rows.
- `tests/tt_metal/tt_fabric/common/fabric_fixture.hpp:108-120,190-194`: this
  strict1D fixture creates two unit MeshDevices using one process/context,
  common dispatch config and one hardware CQ. `issue199/host.cpp:18-27,50-52`
  uses the two established p150a devices; role/worker coordinates differ.
- `jit_build/jit_device_config.cpp:33-65` obtains per-device bank/PCIe inputs;
  `jit_build/build_env_manager.cpp:136-183,246-251` hashes common dispatch
  type/axis, CQ count, compile options, and (only without virtualization) the
  harvest mask, then supplies bank counts and PCIe coordinates as defines.
  Blackhole virtualization is enabled at
  `hw/inc/internal/tt-1xx/blackhole/noc/noc_parameters.h:10` and consumed at
  `llrt/hal/tt-1xx/blackhole/bh_hal.cpp:454`.
- `jit_build/build.cpp:103-113,163-170,323-353` adds architecture, common
  flags/defines/compiler version and makes the parent root from that key.
  It does NOT hash chip ID, worker coordinate, echo role, current AICLK or
  FABRIC_1D route into separate parent roots. Role-dependent kernel hashes
  select CHILD directories (`impl/program/program.cpp:2215-2219`), not roots.

For the fixed, unchanged two-p150a configuration, the retained #205 initialization
CSV has one parent key7394061245831188638, bank defines DRAM8/L1110 and PCIe19,24
throughout both-device initialization. It is corroboration, not a new board
observation. The source chain gives equal parent keys for these equal device
inputs and common configuration; adding echo role0/1 changes child hashes only.
No second root is introduced by this target's two-device strict1D/role split.
The final pass therefore leaves CSV handling unchanged and keeps its review
thread unresolved, as instructed. This conclusion is conditional on the fixed
recorded device/configuration inputs, not a universal statement that two devices
always share a root. Different bank counts, dispatch/compile options, hardware
or contexts can produce multiple roots and are outside this candidate; such a
change stops qualification/proposal rather than silently broadening admission.
Fresh runtime artifacts must still satisfy the unchanged reader. No echo run or
new hardware observation is claimed by this board-free audit.

## Approval ordering

The historical #205 proposal and attempts remain in their immutable record.
No renewed approval proposal is made by this plan revision. Issues #207/#208
require renewed board-free qualification, clean-checkout full tests, ruff, all CI
checks and exact-head Sonar (0 unresolved,0 hotspots,gate OK,matching analysis
commit) before a new proposal is written. The final external report may then
state separate fresh-A and conditional B4-L0 units. Neither this preparation nor
a receipt supplies execution authority.
