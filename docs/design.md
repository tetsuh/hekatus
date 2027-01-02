# design.md — hekatus

Design decisions and their rationale for an ultrasound imaging stack PoC on
the Tenstorrent Blackhole p150a.

This document records **why things are the way they are**. Much of it cannot
be recovered from the code alone. Read it before implementing.

---

## 0. Module structure (the three-way crossing) and role/placement separation

**hekatus is the umbrella name for the compute system of a medical ultrasound
machine** — everything after received channel data reaches Ethernet. The
transmit/receive sequence is owned by control software on the host PC, and
hekatus receives its description through an API (§19). The UI, transmit
control, and infrastructure (sitos / sitometron) are outside.

### Separating role from placement

hekatus / enodia / diaplous / lampas are **names of roles** — hardware-neutral
concepts. Placement onto hardware is a decision in a different layer and may
change (enodia-tt → enodia-???, and so on).

| Role | Content | Required execution properties | Current placement |
|---|---|---|---|
| **enodia** | receive, front end, delays, transmit compounding, R formation, beamformer family, envelope | absorb 20 GB/s, µs-class determinism, fixed execution time, resident | enodia-tt (p150a) |
| **diaplous** | mode-specific processing before scan conversion + display system | stable processing within the frame period, CPU-portable functionality | Holoscan graph |
| **lampas** | companion inference; non-destructive tap observation | never blocks the processing path | lampas-tt (PoC) |

**The Track A reference implementation is the hardware-neutral specification
of enodia.** The acceptance criterion for any future port is numerical
equivalence with the reference implementation (L0), not reuse of Metalium
code.

### What hardware independence means for diaplous

diaplous compute cores are implemented as Array-API-conformant pure functions
(NumPy-compatible in/out); Holoscan operators are thin wrappers. Compute
cores import no specific backend. CI includes a test that runs every compute
core on NumPy (CPU). **The claim is functional portability, not performance
portability** (elastography lateral tracking, for instance, will very likely
not reach real-time performance on a CPU; that is solved by mixed per-process
placement).

Implication for the bill of materials: how much of diaplous a CPU can handle
determines where a "TT + general-purpose CPU (GPU-less)" configuration is
viable, which maps directly onto the price tiers of the machine.

### Internal structure of diaplous (two systems)

```text
enodia ──(stream)──→ [B-mode preprocessing] ──→ result buffer ─┐
       ──(stream)──→ [color flow]           ──→ result buffer ─┼─(latest read)→ [display]
       ──(stream)──→ [PW/CW Doppler]        ──→ result buffer ─┤   60/120 fps
       ──(stream)──→ [elastography]         ──→ result buffer ─┘
```

- **Data-driven processing group**: processes all data (lossless). Stateful
  (inter-frame filters — persistence, spatial compounding — live here).
  Needs slow-time series completeness (PW spectra, color ensembles,
  elastography correlation). B-mode pre-scan-conversion processing is also
  data-driven
- **Display system**: a self-running loop on the display clock (60/120 fps).
  Stateless. Reads the latest from each result buffer; redraws the same data
  if nothing new arrived. Passes acquisition timestamps through, and marks
  the image stale on screen when nothing updates for a set time (a safety
  requirement). At 120 fps the display-latency quantization error shrinks to
  an 8.3 ms bound

### Process separation is the standard form

The mode-specific processing systems (B-mode preprocessing / color / PW /
elastography), the display system, and lampas are **each an independent
process**. sitos exists precisely for this (an infrastructure that removes
the pain of sharing parameters across process boundaries).

- A process is the unit of failure, scheduling, and lifecycle. sitometron
  supervises
- Mode switching = pre-launch the next mode's process and hold it ready,
  then flip the stream routing
- Probe-profile switchover happens as a sitos session snapshot (every
  process sees the same generation)
- Initial granularity: about seven processes — enodia-tt / dp-bmode /
  dp-color / dp-spectral / dp-elasto / dp-display / lampas-tt. Merge or
  split after measuring

**Missing piece (TBD)**: memory usage differs per mode state, and it is
unclear whether static residency across all conditions is feasible. The
candidate solution is "static layouts per mode set + generation-switched
memory pool" (§20). hekatus itself prepares only two things now: each
process declares its memory needs (mode set × process → size expressions),
and buffers arrive as externally assigned partitions.

### One unified data plane (inter-process contract)

One mechanism: **a ring buffer in shared memory + sequence numbers**. Two
policies on top:

- **stream (processing path, lossless)**: enodia → each diaplous processing
  system. Losslessness is guaranteed not by blocking but by **sufficient
  depth + violation detection** (enodia never waits; overwrite violations
  are counted and warned — a violation already is a fault state).
  Doppler/elastography streams carry phase-preserving complex IQ,
  ROI-restrictable
- **tap (observation path, drop-tolerant)**: for lampas. Read-only views;
  what a late reader misses is lost. The adapter (conversion to model input)
  is the consumer's responsibility and budget

enodia → diaplous is a **push** (DMA) from TT to host memory. Completion is
detected by polling (end-of-frame sequence number). The DMA write-ordering
guarantee needs investigation (open-issues). Inside diaplous, result buffer →
display uses the same mechanism's latest-read. Details: `docs/dataplane.md`.

Naming origins: `docs/naming.md`.

---

## 1. Background and purpose

### What is being built

Implement the beamforming processing of a medical ultrasound machine on a
Tenstorrent p150a. Target conventional focused-beam B-mode, and add, in
stages:

- transmit compounding (retrospective transmit focusing)
- phase-screen aberration correction
- adaptive beamforming (CF / DMAS / SLSC / beamspace MV)
- later: color Doppler, real-time organ recognition running alongside

### Why Tenstorrent

**The industry has already moved to software-defined beamforming.**
GE's cSound is a software beamformer that stores channel data in large
memory before image formation. Philips moved from FPGAs to NVIDIA GPUs in
its third generation and reported a 70% improvement in 3D color volume
rates.

So the architecture is already proven, and **the comparison target is the
GPU, not the FPGA**. "We did on TT what a GPU can do" does not carry a PoC.
The differentiation lies in:

1. **Latency determinism** — a resident kernel runs autonomously on the
   card; the host OS/driver never touches the data path. GPUs have deep
   stacks and produce tail outliers. Win on P99.9 frame intervals.
2. **Spatial partitioning** — the 120 cores can be statically partitioned,
   so inference and beamforming coexist by spatial division rather than
   time slicing. Interference is structurally absent.
3. **Power and cost** — 300 W / $1,399.

### What the PoC claims (in the absence of real data)

Real machine data becomes available only after the PoC succeeds. Therefore:

- **Main axis: throughput, latency, compute headroom.** These do not depend
  on whether the input is real or simulated — same format, same volume,
  same performance characteristics.
- **Secondary: image quality.** If simulation shows gCNR improving, anyone
  who owns real data will reply "MV beating DAS has been known for thirty
  years," and that is the end of it.

**The most effective demonstration:**
feed the transmit sequence of a current machine unchanged, run everything
that existing machines gave up for lack of compute, and show that the frame
rate does not drop. **The headroom is the essence** — what to do with the
spare capacity can be decided once real data arrives.

---

## 2. Hardware assumptions

### p150a

| Item | Value |
|---|---|
| Tensix cores | 120 (FW v19.5.0 and later; 140 before) |
| L1 (per Tensix) | ~1.5 MB |
| GDDR6 | 32 GB / 512 GB/s |
| BF16 | 332 TFLOPS |
| Block FP8 | 664 TFLOPS |
| PCIe | 5.0 x16 |
| QSFP-DD | 4 ports × 800 Gbps |
| TDP | 300 W |
| Grid | 12 × 17 |
| RISC-V per Tensix | 5 (BRISC, NCRISC, TRISC0-2) |

**Caution: a firmware update has already changed the core count once
(140 → 120).** Code that depends on the grid layout must pin the firmware
version and keep a regression test.

### The machine measurements are taken on

The table above is the target specification. It is not automatically the
machine a given number came from, and the two have already differed: the
first measurements on this project ran on a p100a, which has no Ethernet at
all and one fewer memory channel. Every measured figure therefore carries
the board, firmware, driver, and toolchain image that produced it
(`docs/measurements/`), and a figure without that provenance is not evidence.

The development machine now carries **two p150a boards**, matching the
target: 120 Tensix and 32 GB each, Ethernet present, firmware 19.6.0.0 and
driver 2.11.0 pinned by the environment manifest — the driver has moved since
the 2026-08-14 measurement, which ran under 2.8.0 and says so in its own
record. Two differences from the table are worth recording:

- **PCIe negotiates at gen4**, not 5.0. The ingest path is Ethernet, so this
  does not touch the 20 GB/s of §3, but enodia → diaplous is a DMA push
  across this link, and gen4 x16 is roughly 32 GB/s.
- **The firmware reports two different power limits** — 150 W as `tdp_limit`
  and 300 W as the board limit. The 102 W comparison comes from
  `docs/measurements/2026-08-14-p150a-effective-efficiency-power.csv` (the
  2026-08-14 effective-efficiency trace); the 110 W result comes from the
  2026-09-20 ttnn 0.75.0 full-sweep trace. Neither bound was reached. Which
  one is enforced remains unresolved, and will stay so until a workload
  approaches it.

**The toolchain image is pinned by digest, and the pin has moved once.**
Measurements through 2026-08-14 were taken in the ttnn 0.70.1 release image;
`enodia/tt/bench/run_in_container.sh` now defaults to the ttnn 0.75.0 one.
The reason is a capability rather than a preference: a `ttnn.generic_op`
compute kernel performing a matmul does not complete on this board in 0.70.1,
and `tt-metal`'s own test for that operation skips `BoardType::P150` in
upstream main as of 2026-09-19 — while every other `generic_op` test in the
same file runs. The same minimal kernel completes in 0.75.0. A hand-written
kernel is therefore impossible under the old pin and possible under the new
one. Earlier accelerator measurement records are not restated: each names
the image that produced it, which is what makes a moved pin readable rather
than confusing, and whether
the toolchain moves the figures at all is measured rather than assumed.

Ethernet is present but no link was up as delivered. TT-Topology explicitly
excludes Blackhole PCIe cards. The pinned source shows runtime discovery
waiting for firmware training status and application ERISC cooperation with
base firmware. A single official discovery on 2026-11-24 reported four reciprocal
UP links on bundle 19.6.0.0 (channels 4-7 on each card, H1), zero retrains and
channels 8-11 unconnected, with stable before/after card identity, clock and DRAM.
The owner subsequently [accepted these observations](measurements/2026-11-24-issue30-a-owner-acceptance/README.md):
NUMA lines match the #176 baseline and Watcher is not applicable to cluster-only A.
Its original rejected verdict is unchanged. Links were up on the runtime/firmware
side without an added host-directed training command in this configuration;
why/when they first became UP is unknown. No receiver content was tested and
there is no evidence A caused first training. See the original
[A record](measurements/2026-11-24-issue30-a-discovery/README.md). The source
still does **not** establish a host call guaranteed to start first
training on these cards (Issue #30's [source study](measurements/issue30-source-study.md),
section 2). Establishing an actual chip-to-chip transfer remains the first
board step, not an assumption the receive-path work can start from.

The renewed owner-authorized A/Bv2 unit on2026-11-25 [stopped in read-only
preflight](measurements/2026-11-25-issue30-ab-v2-preflight-stop/README.md): card...4124
reported DRAM status false/rawDDR_STATUS0x0, then true/0x5555. Cause/persistence
are unknown; the second reading did not waive the stop. Neither A nor Bv2 ran.

The same owner then required five fresh raw DRAMtrue/DDR_STATUS0x5555 samples
at>=5s spacing before each phase, with zero uncorrectable errors and progressing
ARC. The [renewed A/Bv2](measurements/2026-11-25-issue30-ab-v2/README.md) subsequently
accepted fresh H1 and one official strict1D five-packet content-checked transfer;
all20 before/after snapshots met the scoped rule. This does not erase the earlier
false reading/cause uncertainty, establish continuous health, or identify when/
why links first trained. No reset/firmware/cable/host setting change occurred.

### What limits this workload

The workload estimate puts arithmetic at a few percent of theoretical peak.
**The limits are GDDR6 bandwidth and L1 capacity.**

- If channel data fits in on-chip SRAM, processing completes with almost no
  DRAM traffic
- If it does not, everything goes through DRAM and even DAS collapses into
  bandwidth-bound behavior

Therefore **fitting on-chip is the paramount design concern**.

**The canonical dataflow is the group batch (§7)**: channel data for a group
of scanlines resides in chip SRAM (the union of the cores' L1s), and each
core reads the transmit data it needs over the NoC. The model "replicate one
transmit to every core, zero inter-core traffic" is the **degenerate form
without transmit compounding**, not the canonical one (once compounding is
on, one pixel references several transmits, and the replication model
exceeds L1).

---

## 3. Input specification

| Item | Value |
|---|---|
| ADC | 12 bit |
| TGC | applied on the AFE side |
| Sampling | 40 MHz |
| Channels | 128–256 |
| Data rate | 20.5 GB/s (256 ch × 40 MHz × 2 B) |
| Transport | FPGA → QSFP-DD → ERISC → Tensix L1 |

### Dynamic range after TGC

With TGC having compensated depth attenuation, what remains is tissue
reflectivity differences (40–50 dB) plus speckle variation (±10 dB) —
**50–60 dB total**. 12 bits = 72 dB suffices. Without TGC, 12 bits would
not remotely suffice.

### No bit compression

- 20 GB/s is 20% of one QSFP-DD port (100 GB/s). Bandwidth is not the
  problem
- Lossy compression conflicts with adaptive beamforming: MV exploits minute
  inter-channel phase differences, and compression noise contaminates the
  covariance estimate and degrades sidelobe suppression
- If ever needed, lossless only

### The Ethernet receive path

**Pinned source result (Issue #30, board-free):** tt-metal v0.75.0,
`d9a68815f5fcf08a5bfbffb6f1f811823fba8edd`, retains two distinct paths.
The [source study](measurements/issue30-source-study.md) supplies immutable
file/line references, UMD/image pins and explicit open questions.

- The earlier `erisc_datamover.cpp` reading describes **legacy non-persistent
  CCL EDM**. Its `RECEIVER_WAITING_FOR_ETH` → worker signalling → worker
  completion sequence uses semaphores, per-channel buffering and separate
  receipt/completion acknowledgements. Workers consume receive buffers;
  this is not evidence that this kernel pushes every payload into worker L1.
- **TT-Fabric uses a persistent packet router/EDM**, with a different magic/
  identity handshake, generated buffer/credit layout, routing fields and NoC
  command headers. Its receive side can deliver packets over NoC locally or
  forward them. The split handshake is explicitly deprecated for legacy CCL,
  not supported with TT-Fabric. Current all-gather and fabric sockets have
  traced fabric paths; MeshDevice alone does not universally enable fabric
  (the default configuration is disabled, with a remote-dispatch exception).
- The two-card official 1D fabric smoke is the first transfer candidate, not
  a new kernel. Discovery, physical link readiness, logical mesh mapping and
  application handshake are separate gates. No link or transfer was tested
  by the source study; the [first-transfer plan](measurements/issue30-first-transfer-plan.md)
  requires separate owner approvals for both-card discovery and transfer.
  The [G0 follow-up](measurements/issue30-g0/README.md) supplies built official
  binaries, isolated loader/list/zero-chip refusal evidence and a tested wrapper;
  none is evidence of a trained link or a successful device transfer. The later
  [A discovery record](measurements/2026-11-24-issue30-a-discovery/README.md)
  reports four reciprocal UP links on 19.6.0.0, matching H1, zero retrains and
  channels8-11 unconnected. The [owner acceptance](measurements/2026-11-24-issue30-a-owner-acceptance/README.md)
  preserves the original rejected verdict, recognizes #176 NUMA baseline and
  A Watcher non-applicability, and approves one B at unchanged boot/cabling.
  No added host-directed training was needed; the runtime/firmware-side links
  were already reported UP, with first cause/time unknown. A is not a
  content-verified transfer, FPGA proof, training-trigger attribution or B3/B4
  timing result. Per-core firmware/ETH health remains unknown, not healthy.
  B requires the separately bound owner scope and all execution/evidence gates.
  The [single B record](measurements/2026-11-24-issue30-b-smoke/README.md) then
  reported strict FABRIC_1D initialized on both devices under bundle19.6.0.0,
  with four Watcher dumps, but RX BRISC JIT failed resolving a source-relative
  test header before packet checks. Two readonly diagnostic-export warnings
  also fell outside the baseline. Native exit1, clean close/container cleanup,
  responsive after-state800MHz/DRAM true; no retry. This is a bounded runtime-
  layout stop, not a content mismatch or verified transfer. Follow-up #196 is
  board-free; per-core firmware/ETH health and B3/B4 remain unmeasured/unknown.

The2026-11-25 renewed A/Bv2 unit stopped before any native invocation on a
false-then-true DRAM telemetry observation; no new link, packet, routing jitter
or latency evidence was obtained. See the [preflight stop](measurements/2026-11-25-issue30-ab-v2-preflight-stop/README.md).

**First content-verified TT-to-TT smoke (2026-11-25):** after fresh H1 A and
owner-scoped five-read DRAM gates, the [corrected-layout Bv2](measurements/2026-11-25-issue30-ab-v2/README.md)
completed the unmodified official five-packet PRNG receiver/status/byte-equality
checks, strictFABRIC_1D on2 devices, fresh reviewed Watcher5 dumps and clean
close/container cleanup,6.031s through cleanup (test body0.915s). All diagnostics
matched existing baseline; owned mapping exports succeeded, no readonly warning.
These checks are source-bound to pinned binary/source plus complete XML, native
output, Watcher and post-state; raw packet/status/byte counters were not printed.
JIT cache0/34hits; separate JIT/packet latency is not measured. This resolves the
prior layout stop for this configuration, not firmware health, sustained input,
external FPGA interoperability, loopback or B3/B4 timing. The prior A/Bv1/DRAM
stop remains unchanged.20 fresh before/after readings were true/0x5555 with zero
uncorrectables/800MHz/advancingARC; no generic intermittent-fault immunity claim.

**FPGA side remains open:** the source establishes software peer obligations,
not a sufficient external sender specification. The legacy `erisc_info`
fields/ack are not the fabric protocol. Fabric additionally assumes remote
L1/register operations, firmware identities, matching credit layouts and link
bring-up. Neither a generic FPGA MAC nor successful TT-to-TT traffic proves
compatibility. No receive architecture or production backpressure contract
is selected here; downstream still never makes enodia wait.

**Host-only evidence hardening (Issues 200/201):** strict type/format/time checks
and attempt-ID/daemon/node binding do not change the measured workload or native
assets. The twenty renewed raw telemetry snapshots were omitted from the durable
archive and lost with temporary storage on reboot; restored native artifacts
support only an explicitly incomplete offline audit ([ADR-0022](adr/0022-issue30-incomplete-offline-audit.md)).
Live raw binding remains mandatory. The owner approved the unchanged60s
pre-launch age bound on2026-11-28 in [Issue201 comment7233987817](https://github.com/tetsuh/hekatus/issues/201#issuecomment-7233987817),
for both phases at admission and immediately before create/start. Exact
historical create/start times were not retained,
so only conservative native/capture-derived bounds can be reported. Future
fingerprint-bound raw inputs and capture/create clocks require durable retention.
No receipt or audit supplies another hardware authorization. Loop1 additionally
requires non-whitespace Watcher row payloads, UTF-8 XML declarations with XML
whitespace recognized, and typed nested evidence before lookup. Each recorded
create/pre-start boundary must be no later than native root time plus1ms: one
quantum of the native timestamp's three fractional digits, not clock-drift or
freshness slack. Existing outer capture bounds and the approved60s parameter are
unchanged. The repaired object/range paths produce named refusals rather than
type tracebacks; malformed rejection fingerprints do not become valid evidence.
Loop2 checks and records the same request clock pair after preparation and refuses
an expired50s start budget before process launch;60s/1ms/40-50-60s values are
unchanged. XML byte encoding, discarded markup/namespaces and decimal duration
bounds are explicit. Watcher rows use the pinned source-shaped grammar and
malformed control records refuse. DOWN summaries cannot hide behind another
severity; A UID projection uses both streams and accepted native digests. The
common capture reader checks present clocks even in incomplete audits and hashes
optional listed A Watcher artifacts without making A's Watcher mandatory.
The owner's2026-11-28 cutoff limits the final correction to two findings:
owner-unit-absent records now refuse live admission/request/judge proof, with
legacy acceptance confined to non-admissible historical offline audit; the base
XML `<!` lexical exclusion (including whitespace CDATA) is restored alongside
tree checks. The60s bound and device-free G0 scope stay unchanged. Remaining
review findings are tracked in Issue203; numeric references and XML1.1 spelling
policy are not changed by this correction.

**B3 correction:** continuous arrival is not a sufficient condition to prevent
routing/context-switch calls. Legacy's idle branch tests **local progress**, not
line activity (threshold comparison is `counter++ > 4000000`). Fabric has
separate idle/periodic policies; the default two-ERISC Blackhole compute-router
builder selects 32 / WAIT_FOR_IDLE, not 4M. An idle TX/master can coordinate a
pause of the busy RX/subordinate even during receive traffic. Full routing and
Blackhole no-sync link-status service paths also differ. Source conditions are
known; their actual jitter cost, continuous-stream behavior on these cards and
B4 latency remain **unverified on hardware**. See source-study section 4 for a
later instrumented measurement proposal; B5/B6 and #105 stage 3 remain open.

**Why B3 jitter is still unmeasured:** the authorized smoke has five packets,
no receive-completion interval series and no entry/exit timestamps or counters
for the selected routing/context-switch helper. Gtest/host durations and Watcher
waypoints cannot isolate a service pause, establish its overhead, or estimate
tail jitter under sustained offered traffic. Passing the smoke clears a first-
content prerequisite, not those observability/statistical prerequisites.
A separately proposed **B3-J0** run needs a board-free-qualified instrumented
kernel: bounded finite packet trains/controlled gaps, sequence/content/drop and
overflow checks, same-card receive-completion intervals and helper entry/exit
cycle timestamps/counters, with actual generated router policy and clock units/
wrap recorded. Distinguish full routing from the Blackhole no-sync/debounced
path. First instrumented run Watcher on, process40s/container50s/cleanup60s,
one invocation only under new owner approval. An overhead-control or Watcher-off
comparison is a separately approved run, not an implicit second invocation.
Report sample count, distributions/max and intervals near recorded calls;
insufficient samples mean no high-percentile estimate, and correlation alone
is not causal attribution. No instrumentation or board run is authorized here.

**B4 latency boundary and prerequisite:** the Bv2 body0.915s/fixture5.286s/
capture6.031s mix JIT, dispatch, checks and teardown; none is inter-card latency.
There is no defined card-side TX-to-RX timestamp pair or cross-card clock
calibration. A separately proposed **B4-L0** run first needs qualified finite
sequence-tagged payloads and a two-card echo/RTT kernel with both boundaries on
one card clock, explicit enqueue/send/completion definitions, payload/route/
cache/credit conditions, content/drop checks and timestamp overhead calibration.
RTT is not one-way latency and must not be divided by two to assert symmetry.
One-way results additionally require B6 offset/drift/uncertainty calibration;
host-visible timing also needs B5 ordering/fence semantics. First new kernel
Watcher on,40/50/60s, one owner-approved invocation; any control/Watcher-off run
needs separate scope. #13 is a distinct same-card port loopback topology, not
this two-card unicast/echo; no recabling is implied. #105 stage 3 still needs
real-rate frame input, B5/B6 resolution and its own prewritten acceptance criteria.

**Issue #199 board-free preparation:** the [RTT plan](measurements/issue199-rtt-plan.md)
precommits a64-byte, one-outstanding echo with2 warmups/16 measured exchanges,
software-extended low32 initiating-worker counters stored as uint64 and32
adjacent timestamp pairs per card (the original direct64 read was corrected
board-free in #207).
TX begins before local credit polling; RX ends after complete echoed-content
validation on that same worker. Queue/NoC/turnaround/polling/validation remain
included, not wire attribution. Idle800MHz is not the initialized API clock or
counter-frequency calibration.
[ADR-0023](adr/0023-defined-boundary-rtt-phase.md) separates the new phase's
qualification/approval from consumed smoke authority. No B4 hardware result,
latency distribution, overhead value, B5 ordering or B6 calibration is established
by preparation; each discovery, B4-L0 or later control still needs its own approval.

**First approved B4-L0 attempt,2026-11-29:** the fresh A was accepted as H1;
B4-L0 at6c1bda3 stopped with native/client1 at host.cpp:37:the first initialized
device's get_clock_rate_mhz() returned1350 against the precommitted800 guard.
This precedes echo kernel creation/compilation/launch. Observed exchanges0,
RTT samples0,timestamp/overhead data unavailable;no distribution or latency claim.
All20 pre/post snapshots across A/B were DRAMtrue/raw0x5555,uncorrectables0,
idle800MHz with advancing ARC;both containers terminated/removed. Those snapshots
are not in-run frequency measurements. The clock API/counter-domain meaning is
unresolved,not permission to remove the guard or assume1350MHz counter ticks.
Watcher had four complete clean initialization dumps,not echo-worker evidence.
Both one-use approvals are consumed;no retry/reset/settings change occurred.
See the [bounded-stop record](measurements/2026-11-29-issue199-a-b4-l0/README.md)
and [Issue207](https://github.com/tetsuh/hekatus/issues/207). Investigate clock
semantics board-free before any separately approved new measurement candidate;
B4 numerical RTT,jitter,B5/B6 and #105 stage3 remain open.

**Board-free clock/evidence correction (#207/#208):** pinned API→UMD source
reads current AICLK telemetry; initialization requests BUSY (nominal1350), while
idle800 remains a separate pre/post health gate. Existing #121 tick/host and
#104 wrap evidence establish AICLK-domain ticks, not fixed1350 wall time. The
[revised plan](measurements/issue199-rtt-plan.md) gives pinned source lines and
[ADR-0024](adr/0024-rtt-cycle-clock-and-evidence-closure.md) records the correction.
Raw-v2 stores typed positive API observations before/after and extended low32
counters, rejecting ambiguity; interpretation stays in ticks with no conversion
or bounded instantaneous frequency uncertainty. Issue #146 power regulation means
even light echo cannot assume constant AICLK. Both echo-role build identities,
complete compile rows, strictly closed snapshots and isolated one-factor controls
are mandatory. This is a source/CPU/compile correction, not a new RTT measurement,
run authorization or resolution of numerical B4, B5/B6. The historical #205
attempt and its records remain unchanged.

**Owner-approved #207 follow-up,2026-11-29 at009639f:** fresh A accepted H1.
The one B4-L0 produced both18-row raw tables and16 diagnostic RTTs
(min/median/max17313/17400/17513 ticks), with32 overhead pairs/card
(18/18/19 ticks) and API AICLK1350 before/after. No fixed-frequency conversion,
overhead subtraction or RTT/2. Both echo identities share the expected single
parent root, and5 fresh Watcher dumps scan clean until detach. However the
SDK's teardown then timed out waiting for device0 Ethernet core24-25 heartbeat
recovery and aborted134. Container terminated/removed within26.243s. The helper
missed this wording in its early unresponsive check and took one postflight
snapshot before stopping on idle1350!=800. That snapshot has DRAMtrue/raw0x5555,
uncorrectables0;the remaining4 reads and completed postflight are absent.
No further board operation,reset or retry followed. This is **not an accepted
RTT/health result**, notwithstanding native PASS and parseable raw diagnostics.
See the [run record](measurements/2026-11-29-issue207-a-b4-l0/README.md),including
the stop-handling limitation. Both approvals are consumed;next work is board-free
teardown/stop-path investigation,with recovery or another run owner-only.
The board-free [Issue #218 teardown study](measurements/issue218-teardown-study.md) records the lifecycle comparison and corrected stop boundary. Accepted numerical B4/jitter,B5/B6 and physical attribution remain open.

---

## 4. Probes

Several probes share a fixed 40 MHz sampling clock; the ratios differ.

| Probe | f0 | Depth | Raw samples | Decimation | IQ/ch | 256 ch |
|---|---|---|---|---|---|---|
| Linear | 13 MHz | 3 cm | 1,560 | 2 | 3.1 KB | 0.80 MB |
| Linear | 7.5 MHz | 4 cm | 2,080 | 4 | 2.1 KB | 0.53 MB |
| Linear | 5 MHz | 6 cm | 3,120 | 8 | 1.6 KB | 0.40 MB |
| Convex | 3.5 MHz | 20 cm | 10,400 | 8 | 5.2 KB | ~0.5 MB @ 64–96 recv ch |
| Sector | 2.5 MHz | 20 cm | 10,400 | 16 | 2.6 KB | 0.67 MB |

**Depth × bandwidth (the time-bandwidth product) is nearly constant across
probes, so L1 usage falls in line naturally. Every configuration fits in
1.5 MB.**

### The 13 MHz caveat

40 / 13 is only 3.08×. At 80% fractional bandwidth the signal spans
7.8–18.2 MHz against a 20 MHz Nyquist — 1.8 MHz of margin.

That 80% is a **synthetic design envelope, not a profile**: no 13 MHz
`ProbeProfile` exists, and #10 creates it under the bandwidth definition
below. Until it does, every 13 MHz figure §5's sweep derives from the
envelope — the 5.2 MHz one-sided edge, the 47°, the kernel tables — is
labelled `synthetic-80pct-design-envelope` and claims no profile or physical
authority. The label belongs to that envelope alone: it does not apply to
`rf-oracle-frozen-0p7`, the separately frozen 13 MHz record of §15, nor to
the profile-specific reconciliation #10's profile will produce.

- Verify that the AFE anti-aliasing filter truly kills everything above
  20 MHz
- Aliasing would appear as phantom echoes at depth
- **The first suspect whenever an unexplained artifact appears**
- Decimation ratio is 2: **IQ conversion does not shrink the data**
  (reduction factor = D/2)

### Why 13 MHz may be the main battleground

- Breast, thyroid, superficial vessels. Breast has the largest sound-speed
  contrast — fat (1450 m/s) vs glandular tissue (1550 m/s) — so
  **aberration correction pays off most**
- Phase error is delay divided by wavelength, so higher frequency is more
  severe: a 40 ns delay error from 1 mm of fat is 72° at 5 MHz and 187° at
  13 MHz
- Linear probes deliver all-element data without μBF, so **element-level
  aberration correction is possible**
- Static organs avoid transmit compounding's weakness (motion)

### Probe profiles

Hold the following as one settings bundle; switching is a table swap only
(kernels are shared).

- geometry (element count, pitch, element width, curvature radius, lens focus)
- f0, bandwidth — the effective two-way bandwidth defined below, with its
  provenance
- decimation ratio, complex BPF coefficients
- expected depth, receive aperture size
- MLA count
- beamformer settings (subaperture, diagonal loading, beamspace dimension)
- compute budget (scanline count × frame rate)

A few hundred KB, so L1 transfer takes tens of µs. Keeping several profiles
resident in DRAM makes switching instantaneous.

**In the product, `sitos` (the distributed parameter store) distributes
these profiles.** The PoC phase does not depend on sitos (sitos itself is in
pre-development; keep it off the critical path). Parameters live in plain
structs/files, with **interfaces designed compatible with the sitos type
system (bool / int64 / double / string / bytes + LUT)**, to be swapped in at
productization.

The sitos session snapshot connects directly to the pipeline flush of §12.
The inconsistency where only some tables are new during a probe switch (the
accident of mixing transmits with different settings inside transmit
compounding) is prevented structurally by snapshot-unit switching.

### Bandwidth (normative — ADR-0008)

The profile owns the pulse bandwidth, and it means one thing:

- `bandwidth_frac` is the **full fractional bandwidth of the effective
  two-way pulse** the processing profile assumes, relative to `f0`. Its
  endpoints are the two points **half amplitude** below the spectral peak —
  `20·log10|A(f)/A(f0)| = −20·log10 2 ≈ −6.0206 dB`, equivalently
  −6.0206 dB in power since P ∝ |A|². Not a 6 dB rounding, and not the
  −20 dB point
- full width `= bandwidth_frac · f0`; the **one-sided analysis edge** of the
  symmetric baseband model, which is what §5's band-edge figures take, is
  `bandwidth_edge_hz = bandwidth_frac · f0 / 2`
- it describes the effective two-way pulse, not a transmit-only spectrum and
  not an AFE anti-alias guarantee (the 13 MHz caveat above is a separate
  question)
- `bandwidth_source` is provenance: a non-empty string naming the
  manufacturer data or measurement the value comes from, or `None`, which
  means **provisional** — a working value with no physical backing. `None`
  never means measured, manufacturer-backed or validated. A consumer of a
  provisional value says so beside its result and reruns when the value or
  its provenance changes; "provisional" is a statement of evidence, not
  permission to pick another number

The bandwidth lives in the profile and nowhere else. The transmit
description of §19 references a profile by id and carries no bandwidth; the
frame header carries none (docs/dataplane.md). The simulator's pulse is
built to this definition and checked on its spectrum
(`tests/test_sim_format.py`). Reference: `enodia/spec/probe/__init__.py`.

**Implemented profile** — the repository authority for current PoC work:

| profile | f0 | full fraction | full width | one-sided edge | status |
|---|---:|---:|---:|---:|---|
| `linear-5mhz` | 5 MHz | 0.7 | 3.5 MHz | 1.75 MHz | **provisional** (`bandwidth_source=None`) |

0.7 is the value the simulator and the sweeps have used since MVP-1; no
manufacturer or measured pulse response stands behind it, and #46 made that
explicit rather than inventing one. A sourced value replaces it through a
reviewed profile update and reruns whatever consumed it — §5's 5 MHz tables,
the profile reconciliation of §15, and #6's comparison, which may consume
this named profile for reproducible provisional 5 MHz evidence and labels
its artifacts accordingly. The 13 MHz envelope above is not in this table
because it is not a profile.

---

## 5. Front end (IQ demodulation)

### Why it is mandatory

Raw RF does not fit in L1. At 13 MHz / 256 ch, one line is 4.0 MB. Going
through DRAM means reading all channels per pixel: 33 GB per 512×512 frame,
1 TB/s at 30 fps — twice GDDR6. It does not spin.

### Processing

```text
s(t) → [complex band-pass FIR] → [decimation ↓D] → IQ (int16 complex)
```

Mixing `z(t) = s(t)·e^(-j2πf0·t)` and the LPF **fuse into one complex BPF**.
Fewer stages, fewer intermediate buffers. Coefficients: 64 complex taps =
256 bytes, held per probe.

At `fs = 8·f0` (5 MHz) the reference collapses to an 8-period `cos(πn/4)`
pattern and the multiplies fold into constants — but **other probes are not
integer ratios**. Even 3.5 MHz cycles in 80 samples, a 320-byte table. Not a
problem in practice.

**The reference front end** (`enodia/spec/frontend/`, #6) is defined to the
sample, because L0 checkpoint 1 compares against it:

- prototype: windowed sinc, 64 real taps, Hann window, cutoff `cutoff_frac`
  × the decimated Nyquist frequency fs/(2D) with `cutoff_frac = 1`, DC gain
  **2** — the complex envelope at the real signal's own amplitude (unit gain
  keeps only the positive-frequency half and halves it; checkpoint 2 reads
  that as a 50 % error, which is how it was caught)
- fused taps `h_bp[k] = h_lp[k]·e^(+j2πf0·(k − (L−1)/2)/fs)`, the
  modulation **centred on the filter**; the output sample is rotated by
  `e^(−j2πf0·t)` at the RF time it stands for. Referenced to tap 0 instead,
  every IQ sample carries a constant 2πf0·(L−1)/2/fs — 22.5° at fs = 8f0 —
  that no image shows (checkpoint 2 found that too)
- alignment: IQ sample m stands for RF position **m·D + δ**, δ = L//2 −
  (L−1)/2 = ½ sample for L = 64; δ and D travel with the record
  (`IQEventRecord.rf_offset`, `.decimation`) and the delay stage reads the
  IQ at (τ_i·fs − δ)/D. Half an RF sample is 12.5 ns, 23° at 5 MHz
- output: int16 complex as two int16 planes (§14, dataplane T1), scaled by
  `iq_scale = 1`; a value that would not fit raises rather than clips

Every one of those is a sweepable parameter; what they cost is what the
golden comparison of §15 says, not what this paragraph argues.

### Cost

**Budget estimate, not a measured throughput result:** a 64-tap FIR × 2 (I/Q)
at 30 fps ≈ 4 TFLOPS = 1.2% of theoretical peak. FIR lowers to matmul — the
shape Tensix likes.

### What it does to beamforming

The real value of IQ is that delay application changes form. What
beamforming needs from channel i is the complex envelope of the signal
delayed by τ. With the demodulation convention fixed above
(`z(t) = s(t)·e^(-j2πf0·t)`), the analytic signal gives

```text
env{s(t − τ)}(t) = z(t − τ) · e^(−j2πf0·τ)
```

and in decimated, sampled form, writing `d = τ·fs'` for the delay in
samples at the decimated rate `fs'`:

```text
x_i[n] ≈ interp4(z_dec, n − d) · e^(−j2πf0·τ)
```

**The sign convention is normative**: the phase factor is `e^(−j2πf0·τ)`
for the demodulation convention above. Flipping either convention without
flipping the other rotates every channel the wrong way and destroys
coherent summation — a failure that still produces a plausible-looking
image, so implementations state which convention they follow and the L0
checkpoints compare phase, not just magnitude (§15).

The expression decomposes into an **integer shift (a read-address offset)
+ a fractional part (the 4-tap interpolation defined below) + a
phase rotation (one complex multiply)**, making random access small and
local. With fixed geometry, the phase term is precomputable.

`enodia/spec/beamform/iq_das.py` is that expression as the reference (#6):
for a pixel at round-trip time t_p = 2z/c on a line, channel i's echo
arrives at τ_i, the delay is τ = t_p − τ_i, d = τ·fs', and x_i = interp4(z_i,
n − d)·e^(−j2πf0·τ) read at n = t_p·fs' — so the read position is τ_i·fs',
the golden's, at the decimated rate. The sign is **asserted at L0
checkpoint 2** (`tests/test_iq_das.py`): energy-weighted over the aperture,
the channel vectors agree in phase with the golden's analytic channel
samples to under 1.2° at D=8 and 0.22° at D=4; with the sign flipped they
are ~97° off — and the image made with the flipped sign still puts its
peaks in plausible places, which is the whole reason the test looks at the
vectors.

### Fractional-delay accuracy (important)

**Phase rotation alone is not enough.** As long as decimation goes toward
Nyquist, the band-edge phase error is tens of degrees whatever the carrier.
The band edge is the profile's one-sided edge of §4 — `bandwidth_frac · f0 /
2` — and the error is `360° · edge · (max fraction)`:

- 13 MHz (D=2, 50 ns spacing, max fraction 25 ns; band edge 5.2 MHz from
  the **synthetic 80% envelope** of §4, no profile exists) → 46.8°, quoted
  as 47°
- 5 MHz (D=8, 200 ns spacing, max fraction 100 ns; band edge 1.75 MHz from
  `linear-5mhz`, 0.7 × 5 MHz / 2, **provisional**) → **63°**; at D=4
  (100 ns spacing, max fraction 50 ns) → 31.5°

Before #46 this section said 54° for 5 MHz, from a 1.5 MHz edge that the
implemented profile never had; the profile's own pulse puts it at 63°.

Left alone, the axial PSF collapses and sidelobes rise.
**4-tap interpolation on IQ + phase rotation** is required; 2-tap linear is
not enough.

Keep the ability to measure how the point-scatterer axial PSF changes
between decimation ratios 8 and 4. **Measured** (#6,
`enodia/spec/beamform/decimation_sweep.py`, pinned by
`tests/test_golden_compare.py`; the record is
`docs/measurements/2026-08-23-host-iq-path-vs-golden.json`, ADR-0005), on the
provisional `linear-5mhz` profile (§4) and the demo's three point-scatterers, full widths of the axial profile through each scatterer:

| | golden | IQ, D=8 | IQ, D=4 |
|---|---|---|---|
| −6 dB width | 0.194 mm | 0.257–0.276 mm (+33–42 %) | 0.201–0.202 mm (+4 %) |
| −20 dB width | 0.355–0.356 mm | 0.420–0.426 mm (+18–20 %) | 0.360–0.361 mm (+1.4 %) |
| −40 dB width (§15: never from −6 dB alone) | 0.500–0.501 mm | 0.614 / 0.626 / 0.804 mm (+23 / +25 / +61 %) | 0.490–0.492 mm (−2 %) |
| peak level, Δ vs golden, per scatterer | — | −0.365 / −0.268 / 0.000 dB; the second peak moves one RF sample (19 µm) | +0.016 / +0.015 / −0.008 dB |
| post-delay channel vectors, checkpoint 2 | — | 19.9–21.1 % / ≤ 1.2° | 2.43 % / ≤ 0.22° |

The −40 dB column is where the heaviest decimation shows most: +61 % on
the deepest scatterer at D=8, whose line also carries the transmit-beam
arc of the MVP-1 simulator (#9), against −2 % at D=4 — the IQ envelope is
marginally narrower than the golden's Hilbert envelope there, which is a
difference between two envelope estimators, not a gain.

D=8 broadens the axial PSF by about 40 % at −6 dB on this pulse — the
width's 3σ reaches past the decimated Nyquist frequency (0.89 fs', above),
so the front end's low-pass takes part of the band (checkpoint 1: 7.9 %
against the ideal baseband, against 0.2 % at D=4) and the four taps then
carry the 14 % §5's sweep predicts; at D=4 the whole chain costs 2.4 % and
4 % of width. The figures are on a provisional bandwidth and are rerun
when it changes (§4); what they settle and what stays open is in §17.

### The interpolation kernel (normative, L0-relevant)

`interp4` is **Lagrange cubic**: the four-point Lagrange basis on the nodes
{−1, 0, +1, +2} around the target. Writing the position in samples as
`t = n − d`, with the record's first sample at `t = 0`, `m = ⌊t⌋` and
`μ = t − m ∈ [0, 1)`, the taps multiply `z[m−1], z[m], z[m+1], z[m+2]` with

```text
h₋₁ = −μ(μ−1)(μ−2)/6
h₀  = (μ+1)(μ−1)(μ−2)/2
h₊₁ = −(μ+1)μ(μ−2)/2
h₊₂ = (μ+1)μ(μ−1)/6
```

`μ = 0` reads `z[m]` exactly; the taps sum to one for every μ. **The record
is zero outside `[0, N)`**: a tap that falls before the first sample or past
the last contributes zero, so a target near an end is a partial sum and one
wholly outside is zero — not clamped, mirrored, or extrapolated, each of
which is defensible and each of which disagrees with the others. The same
real taps apply to I and Q. Reference: `enodia/spec/beamform/interp.py`.

**The sweep** (`enodia/spec/beamform/interp_sweep.py`, every figure below
pinned by `tests/test_interp_kernel.py`) measures two things, because one of
them is not enough to choose by. **Every case names the pulse it assumes**:
the 5 MHz cases are the `linear-5mhz` profile — edge 1.75 MHz, provisional,
no source — and the 13 MHz case is the synthetic 80% envelope of §4, edge
5.2 MHz; the sweep prints identity, status, source, spectral level and width
convention beside its tables, so a figure cannot be quoted without what it
assumed (#46).

*Worst-case error over the fraction, at the band edge* — the metric this
section already used for the no-interpolation case — phase / magnitude:

| kernel | 5 MHz D=8 (0.35 fs') | 13 MHz D=2 (0.26 fs') | 5 MHz D=4 (0.175 fs') |
|---|---|---|---|
| none (phase rotation only) | 63° | 47° | 31.5° |
| 2-tap linear | 13.10° / 54.6% | 4.64° / 31.5% | 1.30° / 14.7% |
| **Lagrange cubic (4)** | **8.25° / 36.6%** | **1.95° / 13.4%** | **0.29° / 3.1%** |
| Keys a=−1/2, Catmull-Rom | 13.10° / 36.6% | 4.64° / 13.4% | 1.30° / 3.1% |
| Keys a=−3/4 | 9.04° / 27.6% | 1.09° / 4.3% | 1.39° / 2.7% |
| Keys a=−1 | 5.40° / 18.6% | 2.15° / 4.8% | 3.93° / 8.5% |
| Hann-windowed sinc (4) | 16.55° / 45.9% | 6.45° / 22.7% | 1.95° / 9.1% |
| *least-squares 4-tap, bound* | *4.09° / 18.4%* | *0.73° / 4.7%* | *0.09° / 0.9%* |

**Read alone, this table does not choose Lagrange.** Keys at a = −1 beats it
at the 5 MHz D=8 edge on both axes — 5.40° against 8.25°, 18.6% against
36.6%. It does so by pre-emphasizing high frequencies, which buys the edge
and pays for it everywhere else — and a metric evaluated at one frequency
cannot see the bill. So the second measurement is the error over the whole
pulse:

*RMS error over a Gaussian pulse whose amplitude is N dB down at that band
edge, averaged over the fraction* — the error energy the delayed channel
signal actually carries. The first column of each case is **the case's own
pulse model**: the edge is its half-amplitude point by definition (§4), so
N = 20·log10 2 = 6.02 dB exactly; −20 and −40 dB are narrower pulses, kept
as a sensitivity sweep because the 5 MHz width is provisional and the
13 MHz one synthetic:

| kernel | 5 MHz D=8: model / −20 / −40 dB | 13 MHz D=2 | 5 MHz D=4 |
|---|---|---|---|
| 2-tap linear | 19.98 / 7.82 / 4.02 % | 13.38 / 4.42 / 2.25 % | 6.55 / 2.04 / 1.03 % |
| **Lagrange cubic** | **14.00 / 3.27 / 0.97 %** | **7.88 / 1.16 / 0.32 %** | **2.39 / 0.27 / 0.07 %** |
| Keys a=−1/2 | 14.03 / 3.38 / 1.06 % | 7.97 / 1.26 / 0.38 % | 2.50 / 0.32 / 0.10 % |
| Keys a=−3/4 | 12.02 / 2.59 / 1.54 % | 6.35 / 1.60 / 1.26 % | 2.06 / 1.21 / 0.89 % |
| Keys a=−1 | 11.44 / 4.55 / 3.58 % | 6.85 / 3.71 / 2.77 % | 4.25 / 2.64 / 1.85 % |
| Hann-windowed sinc (4) | 16.36 / 5.20 / 2.29 % | 10.13 / 2.57 / 1.16 % | 4.17 / 1.04 / 0.49 % |
| *least-squares, bound* | *10.87 / 3.15 / 2.80 %* | *6.22 / 0.92 / 0.83 %* | *1.81 / 0.18 / 0.17 %* |

Before #46 the 5 MHz columns were computed at a 1.5 MHz edge (0.30 and
0.15 fs') and the model column at a 6 dB rounding; Lagrange read 10.82% at
D=8 and 1.40% at D=4, and 7.91% at 13 MHz. The 13 MHz edge is unchanged,
so only its model column moved, from the exact level.

The integration stops at the decimated Nyquist frequency: the record cannot
represent anything above 0.5 cycles/sample, so scoring the kernel there
measures a signal that is not in it. Worth noting that the profile's own
pulse reaches past that limit at D=8 — its 3σ is 0.89 — which says that
width and the heaviest decimation are in tension: what D=8 costs is the
axial-PSF question §17 keeps open.

**Why Lagrange, stated as what the evidence supports.** Among the six closed
forms it is **first in five of these nine cells, second in two, and third in
two**. Where it is not first, the leader is a Keys kernel with a < −1/2, by
16% to 27%: on each case's own pulse model (Keys a=−1 at 5 MHz D=8 by 22%;
a=−3/4 at 13 MHz by 24% and at 5 MHz D=4 by 16%) and in the −20 dB column at
5 MHz D=8 (a=−3/4 by 27%). It is not best everywhere, and the choice is a
trade rather than a ranking.

*The trade.* Those same two kernels are **1.6 to 27 times worse** than
Lagrange once the pulse narrows: at −40 dB, Keys a=−1 is 3.7×, 8.7× and 27×
worse in the three cases, and a=−3/4 is 1.6×, 3.9× and 13×. So the choice
buys a factor of several in the narrow-pulse corner at the cost of about a
fifth to a quarter on the widest pulse.

*It is a trade the document cannot yet settle by measurement, and that is why
robustness wins.* The level the edge sits at is no longer in question —
issue #46 fixed it at half amplitude, so the first column is the model — but
the 5 MHz width behind it is provisional and the 13 MHz one synthetic (§4),
so the narrower columns still describe probes that may turn out to be the
real ones; and the decimation ratio is open (§17). Lagrange's error decays
faster as the pulse narrows than the other evaluated closed forms — being
exact for polynomials to degree 3 it is maximally flat at DC. At −40 dB, a
factor of 1.5 separates the two third-order accurate kernels from every other
candidate; the narrowest margin is Keys a=−3/4 at 5 MHz D=8, 1.59×, and
elsewhere it is at least 3.6×. The kernels that beat it on a wide pulse have
a larger measured narrow-pulse error in this sweep, so the choice remains a
robustness trade rather than a universal ranking.

**So the choice is robustness, not dominance, and it is provisional.** What
settles it is the axial-PSF measurement this section already asks for,
against the point-scatterer phantom, at D=8 and D=4. Until then a port runs
Lagrange, because L0 needs one kernel rather than the best one.

**What the sweep also says**: at D=8, four taps still leave 37% band-edge
magnitude error for the worst fraction, against 3% at D=4 — and the pulse-
weighted error improves by a rolloff-dependent factor: about 5.9× on the
model, 12.3× at −20 dB, and 14.0× at −40 dB. Whether that matters
is the same PSF question, which is why "decimation ratio and
interpolation tap count" stays in §17 as a parameter decided by measurement.
The kernel is fixed; how far to decimate under it is not.

**L0.** The kernel is part of the equivalence contract, beside the
phase-sign convention above: a port runs this kernel, and L0 compares like
with like at checkpoint 2 (§15). A difference between kernels is never
absorbed by a wider tolerance — that would spend the threshold on the thing
it exists to catch. The reference takes the kernel as a named argument with
exactly this one value defined; widening that set is a change to the
contract (ADR-0007), not a new string.

---

## 6. Geometry and the data model

### Coordinate system

**Polar coordinates (scanline × depth) are fundamental; scan conversion is
the final stage, host side.**

For a linear array on a rectilinear grid, the delay is a two-variable
function `τ(x_p − x_c, z)` and one table is shared by all channels
(translation invariance). Convex/sector probes break this — elements on an
arc, fan-shaped scanlines — but **in polar coordinates the translation
invariance returns**.

Scan conversion stays host-side because display resolution and zoom change
under operator control; on the card it would multiply reconfigurations.

### Data model

```text
input:  [channel (≤256) × depth × transmit event × slow time]
output: [depth × scanline]
bridge: the contribution map (transmit event → scanline, weighted, sparse)
```

**The transmit-event axis and the slow-time axis are different things.**
Do not conflate them.
- transmit-event axis: MLA and transmit compounding
- slow-time axis: color-Doppler ensembles. Collapses to length 1 in B-mode

### The contribution map

MLA, transmit compounding, and the conventional case are **the same
structure with different map contents**:

| Configuration | Contribution map |
|---|---|
| Conventional (1 transmit, 1 line) | scanline k ← transmit k only, weight 1 |
| 4 MLA | scanlines 4k..4k+3 ← transmit k, weight 1 |
| 4 MLA + compounding | scanline j ← transmits j/4 ± m, weights from geometry and apodization |

The map also carries **transmit-type matching conditions** (so B-mode and
color-Doppler interleaves never mix transmit kinds).

**Note: channel dropout is not handled in the contribution map.** The map's
axis is the transmit-event dimension; dropout lives in the receive-channel
dimension. Dropout is held as a **per-channel receive apodization mask**,
and in MV additionally **the affected rows/columns are excised from R**
(zeros from dead channels distort the covariance estimate).

---

## 7. Transmit compounding (Stage 2)

### The problem

Focused-beam B-mode focuses at one depth per transmit. At 13 MHz (3 cm
depth, 1.5 cm focus, F=2), the transmit beam is 0.12 mm wide at focus,
0.47 mm at 0.5 cm, 0.35 mm at 3.0 cm.

**Receive-side adaptive processing can only work inside what the transmit
beam illuminated.** If the transmit beam is 0.47 mm, no amount of receive
MV makes the total PSF narrower. That is the truth behind "we added MV and
nothing improved away from focus."

### Why Stage 2 (retrospective transmit focusing)

| Stage | Content | Verdict |
|---|---|---|
| 0 | multi-zone transmit focus | standard on existing machines; frame rate drops to 1/3–1/4 |
| 1 | receive dynamic focus | every machine already does it |
| **2** | **transmit compounding** | **adopted** |
| 2.5 | sparse synthetic aperture / coded transmits | needs transmit-sequence changes |
| 3 | synthetic transmit aperture (STA) | transmit SNR of a single element; deep field collapses |

Reasons for Stage 2:

1. **No transmit-sequence change.** Existing machines, probes, AFE stay as
   they are. What changes is receive-side processing — exactly the part
   Tenstorrent owns
2. **No frame-rate sacrifice.** It reuses scanline data already acquired
3. **Synergy with receive MV.** More independent samples per pixel, so
   subaperture averaging can shrink = effective aperture grows
4. **Compute pays off directly.** The most direct demonstration that
   "abundant compute buys image quality"

### The relationship with MLA (important)

MLA (one transmit → several receive lines) and transmit compounding
(several transmits → one pixel) are **two uses of the same fact: the
transmit beam has finite width**.

And **MLA's block artifacts are solved in principle by transmit
compounding.** MLA receive lines farther from the transmit-beam center are
illuminated more weakly, producing striped artifacts and line warping.
Compounding averages the per-transmit illumination non-uniformity away.

| | MLA alone | MLA + compounding |
|---|---|---|
| Frame rate | 2–4× | 2–4× (kept) |
| Block artifacts | present | resolved |
| Transmit focus | one depth | all depths |
| Compute | 1× | 4–17× |

**One technique, three gains — without touching the transmit sequence.**

### The contribution map as implemented (#53)

Both uses run through one structure,
`enodia/spec/sequence/contribution.py`: per output line, a **fixed number
of slots** (`cap`), each naming a transmit event and a weight. A frame-edge
line with fewer real contributions is padded with inert slots — weight
zero, pointing at a real event — so work per line is constant, which is
where the no-variable-loops absolute rule becomes an assertable property
of data. Weights are **renormalized at derivation** — each line divided by the sum
of the weights actually applied to it (ADR-0010), with a floor below which
the line is refused rather than amplified, and with no way to construct a
map that skips it —
so the beamformer stays a plain weighted sum and edge lines are not darker
for their position. Both DAS paths — RF golden and IQ — read the map through
**one ingress that requires the derived type exactly**, not merely an object
carrying its field names and not merely something that answers to the class:
the type is the only carrier of the normalization, of the immutable buffer
ownership and of the map-owned checks, so duck typing at the consumer would
reopen exactly the escape hatch derivation-time normalization closes. **The
type is sealed against subclassing** at its own definition, because the
validation publishes through an overridable method and an override sits
between the normalized rows and the rows a consumer reads; sealing puts the
refusal at that seam rather than only at the consumers that happen to check.
The default identity map is built before that check and held to it.
The identity map reproduces the pre-map images bit for bit.

**MLA line placement (ADR-0010):** the receive lines of one transmit
subdivide the **transmit line** pitch evenly, symmetric about the transmit
axis — `x_k + pitch·(2j−(mla−1))/(2·mla)` — where the pitch is the spacing
of the beam axes, not of the elements. The two coincide only for the
conventional sequence that fires one transmit above each element, and a
sequence at another stride would otherwise get groups of the wrong width.
MLA 1 recovers the conventional geometry exactly and the placement translates with the
transmit (delay-table translation invariance on convex/sector probes). An
output line pitch decoupled from the transmit pitch was considered and
set aside for exactly that invariance.

Each line also records **the one transmit kind it is formed from** — a
required condition with no empty entries — and a line whose live slots would
span kinds is refused at derivation. Both consumers check every live slot's
event *and* record header against it before summing, so a map that reached
them without passing through a derivation helper is refused too, as is a
record whose header disagrees with the event it names. This is the
transmit-type matching condition above, made executable: a B-mode and a
colour-flow transmit of an interleaved sequence cannot be summed into one
pixel. The tag is an open set, so the condition is equality between whatever
strings the sequence uses.

Line abscissae are coerced and checked for finiteness first: a non-finite
coordinate does not produce a non-finite image, it produces a silently black
scanline, because the read position casts to a garbage integer index. The
provenance counters are whole and non-negative, the type conditions are
strings rather than anything `str()` would flatter into one, and a map that
forms no line at all is refused — every field is checked against every
invariant the others are, so the next gap is not found one review at a
time.

The **events' own identity** — the configuration, probe profile and
generation they were accepted under — is compared against the map, the
records' headers and the profile in one place, on every path. It used to be
derived only where the default map was built from the events, so a caller
supplying a map explicitly never reached it and could beamform one
configuration's events against another's map and records.

Before any of that, the **event list itself** must be one distinct event per
sequence position, indices running 0..n-1 — the rule ingress already applies
to a configuration (§19), applied again where a bare list arrives. Matching
records to events resolves the *set* of indices, so a duplicate collapses
there silently: n events naming n−1 transmits form n lines from n−1
acquisitions, and the duplicated line carries the wrong one at a coordinate
of its own.

**A map owns its data.** Its arrays are copied into immutable bytes at
construction and exposed as read-only views over them, and its coordinate
and type tuples are coerced — the same publication boundary
`IQEventRecord` uses (§14, #6), for the same reason: clearing a writeable
flag freezes the caller's array rather than owning a copy, and an array
that owns its memory can be unfrozen again. A derivative that could change
after validation would let two consumers of one map form different images
from one frame.

**A map names the configuration it was derived from** (`config_id`,
**probe profile id**, event count, **parameter generation**) — required fields, not optional ones, so an
unbound map cannot be built — and both consumers compare all three against
what the records' headers name before forming a frame. The generation has a
single source: the accepted `TransmitConfig` carries it, and every
derivative reads it from there rather than defaulting on its own, because a
derivative that supplies its own generation can disagree with what it was
derived from while both sides stay self-consistent. The simulator stamps
frames with the configuration's generation for the same reason.

The **probe profile** is checked the same way. A configuration names exactly
one profile (§19, #46) and the producing side already refuses a mismatch;
the consumers take the profile as a separate argument and read the whole of
the geometry from it, so an unchecked one beamforms a real acquisition on
another probe's delays and returns a plausible image. The generation is
carried separately because depth and focus are in-config parameters (§19):
the id holds still across a knob turn while every derivative behind it,
this map included, is invalidated and re-derived — so a map checked on the
id alone would survive exactly the change that invalidates it. Event indices are small
integers every configuration has, so a map derived elsewhere resolves
cleanly and would put the frame on another configuration's scanlines with
nothing raised — the accident the generation tag exists to prevent (§19).
A frame whose records name more than one configuration, or more than one
generation, is refused for the same reason.

**Every slot runs, inert ones included.** The reference implementation does
not skip zero-weight slots: doing so would give a frame-edge line fewer
delay-and-aperture evaluations than an interior one, which is the
variable-work shape the absolute rules forbid — and this implementation is
the specification a port is written against, so a shortcut taken here reads
as sanctioned.

What stays measured, not chosen here (§17): the compounding weight
function, window width, and truncation count. The weight function needed a
transmit beam model, which #9 supplied (§18, ADR-0011); what it enters *as*
is still open, and ADR-0010 records what stops holding the moment a map's
weights are not uniform.
The multi-contribution structure is exercised by a uniform-weight
synthetic map, which selects no production value.

### Compute cost

**Receive-beamforming work is "formed scanlines × contributing transmits
per scanline" and does not depend on the MLA count** (MLA reduces the
transmit count, not the formed-line count). For 13 MHz linear, 434
scanlines:

| Configuration | line-formations / frame | vs none |
|---|---|---|
| No compounding (any MLA) | 434 × 1 = 434 | 1.0 |
| Compounding ±4 (any MLA) | 434 × 9 = 3,906 | **9.0** |

**The 9× applies only to the delay-and-sum (DAS-like) part.** In the
compound-then-MV arrangement (§9), R formation and Newton-Schulz run once
after compounding, so the total cost barely moves (DAS was ~0% in the §10
budget estimates to begin with).

(Note: an older revision of this document carried a table claiming an
"effective multiplier of 2.25 because transmit count drops." That was
wrong — fewer transmits do not reduce receive-side work.)

### Contribution extent

Half-width `w(z) = |z − z_focus| / (2F)`. At 13 MHz (F=2, 15 mm focus,
0.1 mm pitch): 3.75 mm at 3 cm depth = 37 scanlines.

**The contributing-transmit count is fixed at a cap; out-of-range weights
are 0.** Variable-length loops sit poorly with Tensix and break
execution-time determinism. Parameterize the truncation count and measure
where the PSF saturates.

### Memory structure (on TT)

Processing transmit k needs data from transmits k±m, so "load one transmit
into L1 and process" breaks down: 17 transmits are 13.6 MB and do not fit.

| Scheme | Content | Verdict |
|---|---|---|
| (a) scatter | on receiving a transmit, add partial sums into every scanline it contributes to | output buffer keeps the channel axis: 51 MB. Scanlines split across cores; each transmit broadcast to all |
| (b) gather | park channel data in DRAM and re-read | 17× bandwidth = 340 GB/s; collides with MV. **Rejected** |
| (c) group batch | complete scanline groups (e.g. 64 lines) in chip SRAM | boundary artifacts; keeps the pixel-parallel structure |

**The reference implementation is written as (c).** On the host it is a
plain loop, mathematically equal to (a) except at boundaries. If TT work
shows (a) is needed, migration is possible. Group size is a parameter;
boundary artifacts get evaluated.

### The weakness

**Motion.** Compounding sums transmits from different times; hearts and
blood flow decorrelate the phase. At 13 MHz on breast/thyroid (essentially
static) this is not a problem — if the main battleground is superficial,
the weakness is avoided.

### MLA count specification (fixed)

**The fixed specification is MLA {2, 4}; 8 is an experimental slot for
color flow.**

In practice, 8-MLA color flow is known to be unusable due to blocking
noise. The cause is two superimposed effects: (1) illumination
non-uniformity + warping (shared with B-mode), and (2) **a color-specific
velocity bias** — the phase gradient from transmit/receive misalignment is
translated by the Kasai autocorrelator into a false velocity offset,
appearing as line-shaped artifacts in the color image. It is a phase bias,
not a brightness issue, so gain correction cannot fix it.

Transmit compounding solves this in principle: apply the inter-multiline
delays that prevent phase cancellation before summation (= correct the
phase bias per transmit position, then add). Furthermore, freezing the
compounding weights and delays across the ensemble (the same principle as
§11) preserves slow-time phase. With 8 MLA the transmit beam is wide, so
more transmits contribute and the averaging works harder. Compute is set by
line-formation count, which does not depend on MLA count — 8 costs nothing
extra.

**Mind the prior art**: premium-tier products already cover high-MLA color
with transmit compounding. The PoC claim is therefore not "world's first"
but "technology so far reserved for premium machines, delivered on the
compute budget of one general-purpose accelerator, simultaneously with
MV and aberration correction, with the existing transmit chain untouched."
An IP-landscape review is a productization-gate item (open-issues).

Verification plan: quantify velocity bias for "8-MLA color with vs without
compounding" (scanline dependence of the estimated velocity against a known
constant-velocity field). An image in which this known failure mode
disappears makes the most convincing demonstration. For this, the Phase 1
phantom set includes a **flow phantom** (point clouds moving in slow time,
constant-velocity region).

---

## 8. Layer 1: the delay model (aberration correction)

### Why it matters

CF/DMAS/SLSC/MV all sit on top of delays that assume constant sound speed.
When the assumption breaks, they are **cleverly summing signals that are
not in focus**.

Adaptive beamforming with local sound-speed map estimation has been
reported to improve resolution by 29%+ over the best global speed — on par
with or better than what MV gains over DAS.

Moreover, **MV is fragile under aberration.** When the covariance estimate
is corrupted, the adaptive weights optimize in the wrong direction and
cancel signal. CF/SLSC look at coherence and are comparatively robust.

### The adopted model: (a) phase screen

| Model | Content | Verdict |
|---|---|---|
| **(a) near-field phase screen** | one time/phase correction per element | **adopted** |
| (b) local sound-speed map | spatially varying delays | rejected |

**Why (a):**
- geometric delays stay; only a per-element scalar offset is added.
  **Delay-table translation invariance survives**
- estimation at 1–5 Hz refresh suffices (speed/aberration are set by
  patient and probe placement). The design estimate for amortized cost is
  under 1%

**Why not (b)** — two rejection reasons and one expectation-setting note,
and the reasons do not bind at the same level (§0 separates role from
placement, and placement may change):
- **[role]** translation invariance collapses; the delay table stops being
  one table shifted per scanline and becomes per-pixel data, and the
  contribution map has to be re-derived from the sound-speed map. This cost
  is paid on any hardware. Whether it can be *hidden* — a table made
  implicit by, say, hardware interpolation — is an **unverified
  hypothesis**, and it is the first thing a re-hearing would have to
  measure; nothing here asserts it in either direction
- **[placement]** per pixel × channel path integrals are gather/sequential
  work, the shape the current placement's compute (Tensix) is worst at. A
  placement on which per-pixel gather is cheap removes this objection — the
  property is what matters, and no such placement exists in this repository
  today
- **[expectation-setting]** the 29% figure belongs to (b), so **keep
  expectations honest** — this is not a reason against (b); it is a reason
  not to promise (b)'s results while running (a)

Delay computation is nevertheless abstracted as "path integral over a
sound-speed map," degenerating to conventional DAS under a constant map —
leaving room to grow into (b).

**What would walk through that door.** The rejection is re-heard — not
reversed here — when both conditions of #44 hold: the hardware-neutral
estimator of #42 has passed L0, so (b) would be measured against a working
(a) rather than against a fixed 1540 m/s; and a placement exists in this
repository on which the placement-bound objection does not hold. The
re-hearing's first product is an ADR (ADR-0004 lifecycle), and its evidence
must include the implicit-table hypothesis above, measured. Either way, (b)
would not touch the fixed-iteration rule of the real-time path: the
estimator producing a map is an asynchronous producer of parameter
generations, outside the determinism boundary, exactly as (a)'s estimator
is.

### Estimation algorithm

**Coherence maximization.** R is already being built, so the extra cost is
near zero. (Neighbor cross-correlation accumulates error; global speed
search is cheap but coarse.)

Update rate and spatial smoothing extent are design items.

### Applicability by probe type

- **1D linear**: all-element data without μBF → **element-level phase
  screen possible**
- **2D (post-μBF)**: intra-subarray phase errors are already frozen →
  **restricted to a phase screen across post-μBF channels**

---

## 9. Layer 2: summation weights

### Everything derives from R

CF, DMAS, SLSC, MV are **functions of one and the same quantity**. From the
per-pixel channel vector `x`, form `R = x xᴴ`:

| Method | Expression in R |
|---|---|
| DAS | `1ᵀx` (does not even need R) |
| CF | `(1ᵀR1) / (N · tr R)` |
| F-DMAS | `(1ᵀR̂1 − tr R̂) / 2`, where `R̂` is the R of signed-square-root preprocessed signals |
| SLSC | sum of band-diagonal entries of normalized R |
| MV | `R⁻¹a / (aᴴR⁻¹a)` |
| ESBMV | eigendecomposition of R |

**CF and F-DMAS are the identical computation** (contractions `1ᵀR1` and
`tr R`); the only difference is the elementwise signed square root.
Implementations share nearly 100%.

For F-DMAS, substituting `ŝᵢ = sign(sᵢ)√|sᵢ|` gives
`Σᵢ<ⱼ ŝᵢŝⱼ = ((Σŝ)² − Σŝ²)/2`, and **O(N²) drops to O(N)**. Do not write
the naive double loop.

### Smoothing R

**Keep the raw outer products and let each method do its own contraction.**
Reason: MV wants subaperture averaging + axial time averaging, SLSC wants
full-aperture correlations without subaperture averaging, CF/DMAS want
unsmoothed instantaneous values. Sharing one R across methods requires the
raw outer products.

Smoothing is specified **independently along three axes: subaperture ×
depth × slow time**. B-mode (slow-time length 1), color Doppler, and SLSC
are then the same code with no per-method branches.

Axial time averaging as a **sliding-window incremental update** (subtract
the old term, add the new) cuts R-formation cost to 1/5.

### Solving MV: Newton-Schulz

**No Cholesky.** Its sequential dependencies idle the Tensix matrix engine.

```text
X_{k+1} = X_k (2I − R X_k)
```

- **All matmul.** Quadratic convergence, with a fixed twelve-iteration count
  selected provisionally by the Stage 1 sweep
- With diagonal loading ε = 1/100, condition number ~100, convergence is
  stable
- Complex arithmetic decomposes into 4 real matmuls (3 with Karatsuba)

CG solving `Rw = a` directly needs 1/25 the FLOPs — rejected. **The reason
is matrix-engine utilization, not DRAM bandwidth** (R lives in L1/SRAM, so
512 GB/s is not the binding constraint). CG's sequential dot products and
vector updates leave the matrix engine mostly idle. Newton-Schulz, written
as batched small matmuls, is faster in wall-clock terms even paying 25× the
FLOPs. This is the single biggest reason not to port a GPU implementation
as-is.

**The Newton-Schulz initial value is fixed as part of the specification**
(`X₀ = I/‖R‖∞`). Convergence and the required iteration count depend on it,
and determinism demands a fixed count. The Stage 1 sweep selected `N = 12`;
ADR-0012 accepts it as a provisional implementation choice. The canonical
`enodia/spec` default uses the same `X₀ = I/‖R‖∞` and
`NEWTON_SCHULZ_ITERATIONS = 12`, while callers may override both for sweeps.
At κ=300, L=32, float32, the inverse relative error is at most 5e-4 and the
MV-direction cosine deficit is 8.33e-8. M5 image-quality confirmation remains
an explicit validation condition, and a later ADR will supersede this choice
if M5 invalidates it. Accelerator correctness uses the independent NumPy
fixed-iteration oracle in
`enodia/tt/bench/newton_schulz_reference.py`; it is not an `enodia/spec`
reference.

### Issue #100 measured defaults (device validation complete)

The host API and bench runner default to the exact PR98/#96 measured
configuration: `variant=bf16`, `math_fidelity=HiFi3`, `fuse_s=true`,
`fp32_dest_acc_en=true`, `matrix_block=8`, `double_buffer=true`, and
`dst_full_sync_en=true`. R and X0 inputs are in L1 and output tensors are in
DRAM; the compatibility input shorthand and its resident identity/zero buffers
remain in L1. Every prior configuration remains selectable with explicit
arguments.

The read-only PR98/#96 row remains historical evidence: it is
`L32_b8192_bf16_full_sync_block8` with `preflight_bytes=1,295,104` and stored
78.78349 TFLOPS from p50 (about 78.8). The authoritative combined ADR-0005 record
`docs/measurements/2026-10-06-p150a-newton-schulz-issue101-combined-catalog-1000.json`
supersedes the earlier Issue #100 performance record and PR #101 correctness-only
record; both predecessors remain immutable and visible. It was captured under
harness commit `9f3db481fe555bc6d174831c166515aca32a3c43` in one device-0 session.
The telemetry exposed `board_id` without `serial`; the record's named identity
helper maps that ID to serial and records the alias rule.

The performance rows retain 1,000 launch samples and p50/p99/p99.9 for both
configurations:

| Shape | Configuration | p50 / p99 / p99.9 (ms) | p50 / fastest TFLOPS |
|---|---|---:|---:|
| L=32, batch=8,192 | new BF16 state, block 8 | 0.653967 / 0.659925 / 0.670853 | 78.810716 / 79.278166 |
| L=32, batch=8,192 | previous FP32 state, block 4 | 0.775102 / 0.843268 / 0.867507 | 66.493968 / 66.887387 |
| L=16, batch=8,192 | new BF16 state, block 8 | 0.405180 / 0.410619 / 0.451684 | 15.900200 / 16.123016 |
| L=16, batch=8,192 | previous FP32 state, block 4 | 0.466180 / 0.475685 / 0.527592 | 13.819664 / 14.052220 |

The same combined record re-executed all nine named L=16/L=32 batch-4/8,192
and tail correctness cases under the BF16-rounded-R reference; every case passed
the 0.01 gate. Relative errors are 0.004334951, 0.004444859, 0.004587267,
0.004347643, 0.004483436, 0.004051903, 0.004270464, 0.004449078, and
0.004311041 in the recorded case order. It carries the p150a board identity,
firmware 19.6.0.0, KMD 2.11.0, release 0.75.0, image digest, pre-run harness
commit, raw pre-builder artifact provenance, power trace, and cleanup evidence.
No reset or post-run health probe was required. The raw artifact is retained for
audit; rebuilding is deferred to Issue #102. The prior explicit FP32-state/block-4
L=32/batch=8,192 test remains a comparison row, not new-default evidence.

BF16 state is selected because the BF16-rounded-R input already bounds the
solver error against the true inverse in the Issue #94 record
`docs/measurements/2026-10-04-p150a-newton-schulz-issue94-bf16-state-recheck.json`;
carrying FP32 state does not remove that input-representation bound. The input-R
format has a separate owner decision.

**R-format decision (owner, 2026-10-11).** Keep **BF16-R in L1 as the
default**; **FP32-R remains an explicit variant**. The authoritative derived
summary `docs/measurements/2026-10-10-p150a-newton-schulz-issue88-fp32-r-final-runner-retake-summary.json`
compares matched placements against the common original-FP32-R true inverse:
FP32-R lowers inverse error by about 4×, brings MV direction about 8–15× closer,
and reduces the three relative-Frobenius beam-response errors by about 3–3.5×. Its
raw P50 deltas are **−3.55% at L=16/L1** and **−6.84% at L=32 with R in
DRAM**, the two-run means reported by the Issue #127 ABBA summary
`docs/measurements/2026-10-15-p150a-newton-schulz-issue127-abba-summary.json`.
Issue #127 retained per-row host timestamps and AICLK facts in two
counterbalanced, order-swapped runs; both run deltas had the same sign and met
the committed R-format criterion. For the supplementary clock-sensitivity
calculation, (a) throughput clock sensitivity `s` is in `[0, 1]`, where `s=0`
is clock-independent and `s=1` is proportional to clock, and (b) the row's
#122 left-held time-weighted AICLK represents effective clock. Assumption (b)
is an approximation because power samples are about 2.24 seconds apart and
AICLK moves across the row. Under (a) and (b), all eight matched-occurrence
sensitivity intervals between the raw (`s=0`) and time-weighted-AICLK-adjusted
(`s=1`) deltas remain negative. The persisted min/max intersections are only
descriptive range overlap, not an effect bound or proof of AICLK alignment;
without (b), range-only information does not fully exclude a zero/clock
explanation. The precommitted raw P50 decision remains **R-format effect**.
Row time-weighted AICLK was approximately **1120–1330 MHz**, lower than the
short Issue #88 run, so the absolute TFLOPS values are not directly comparable
between those records. The earlier Issue #88 **−2%** and **−4.7%** observations
could not separate clock and R-format contributions and are superseded here by
the qualified Issue #127 sensitivity result. The FP32-R/L=32/R-in-L1 placement
is rejected before allocation at **1,884,928 B** against the **1,572,864 B** L1
budget. These are solver and corrected beam diagnostics, not an image-quality
or gCNR result.

The current kernel's math↔pack handoff/queue interpretation is the leading,
cautious explanation of its limiting stage; the steady Issue #63 record does
not establish a unique bottleneck. Conditional on that stage remaining
limiting, FP32-R's doubled R read volume (R is read on every iteration) and its
L=32 move to DRAM may be hidden behind it. This is a conditional interpretation,
not causal proof, and does not resolve the clock/R-format attribution. Reopen
this decision only if (a) a kernel whose
limiting stage is no longer the math↔pack handoff makes FP32-R's read and
placement cost measurable, or (b) an image-quality comparison against the
golden path using gCNR shows BF16-R error is visible.

The boundary rule is **fail-fast, never fallback**. `prepare` checks the DEST
slot limit and then L1 preflight before device tensor allocation. A DEST or L1
failure raises `ValueError` with the selected block and accounting; the runner
records that same failure. No call silently changes block size, memory
placement, or synchronization mode to make a row pass. This public default and
fail-fast contract is recorded in [ADR-0013](adr/0013-newton-schulz-default-configuration.md).

The board-free L1 ledger for the measured defaults (R/X0 L1, DRAM output, BF16
state, fused S, HiFi3, block 8, double buffer, full-sync DEST, and the 110-core
host model) is:

| Case | Padded 32x32 tiles | Result |
|---|---:|---|
| L=16, batch=4 | 8 | fits, 557,824 bytes |
| L=16, batch=8,192 | 4,096 | fits, 885,504 bytes |
| L=32, batch=4 | 8 | fits, 557,824 bytes |
| L=32, batch=8,192 | 8,192 | fits, 1,295,104 bytes |
| L=16 tails batch=1/3/5/31/63 | 8/8/8/16/32 | fit, 557,824 bytes each |
| L=32 tails batch=1/3/5/31/63 | 8/8/8/32/64 | fit, 557,824 bytes each |

An explicit legacy `fuse_s=false`, HiFi4, `output_memory=l1` override keeps the
L=32 batch-8,192 boundary at 1,716,992 bytes, 144,128 over the 1,572,864-byte
budget, and fails before allocation. Under the measured defaults, all 128
batch-1..64 partial cases for L=16/32 at block 8 fit. The existing 1,024-case
explicit block/fusion inventory remains covered by board-free preflight tests.

The reproducible device procedure was:

```bash
# One device-0 wrapper invocation: nine correctness cases and four performance rows.
env -u TT_METAL_WATCHER HEKATUS_TT_CONTAINER_TIMEOUT_S=600 \
  HEKATUS_TT_RUNNER=tools/newton_schulz_issue101_combined.py \
  enodia/tt/bench/run_in_container.sh <out-dir> --
```

For acceptance criterion 3, the L=32/batch=8,192 new-default p50 in the
combined record is the measured per-card denominator: `78.810716 TFLOPS/card`.
Applying the existing bounded workload range gives `100 / 78.810716` through
`127.5 / 78.810716`, or **1.2689–1.6178 cards**; rounding up to physical cards
yields **2 cards**. This remains a planning extrapolation, not a full-system or
all-mode benchmark. The earlier Issue #100 performance and PR #101
correctness-only records remain superseded historical evidence.
Historical denominator values are not otherwise reused.

### Historical eight-iteration precision split hypothesis (not current N=12 production)

The historical eight-iteration experiment passed 16 matmuls per iteration, so
pure BF16 was expected to accumulate error and break quadratic convergence.
Its **working hypothesis was a hybrid**:
- first 4 iterations in BF16 (rough convergence)
- last 4 iterations in FP32 (polish)

FP32 matmul was estimated at ~1/4 of BF16, so that historical split was
estimated at 1.75× cost. The reference implementation swept "N iterations in
BF16, then M in FP32" as an experiment. The current Stage 2 production
specification is fixed at N=12; no 4+4 split is part of that specification.

### Beamspace MV

Project channel space onto a low-dimensional orthogonal beam basis, then
solve MV. `L³` falls dramatically (64 → 16 is 64×).

- The signal subspace is inherently low-rank; 16 dimensions span the
  meaningful degrees of freedom
- Sidelobe-suppression capability depends on the basis choice. **Measure**

### Nonlinear-processing cautions

CF, DMAS, MV are nonlinear: they break speckle statistics, put dark blotches
in anechoic regions, and can invalidate downstream quantitative measurements
(Doppler, elastography, attenuation estimation). **Clinical review will
attack exactly here.** The countermeasure is the multi-stream configuration
of §11.

Also, **MV cancels signal near strong reflectors**. Papers underplay it, but
clinically it surfaces as **needles disappearing** — immediately
disqualifying for biopsy guidance. Phantoms must include high-echo
structures.

---

## 10. Compute estimates

### Governing law

MV cost is dominated by the inverse, `L³` (L = subaperture size). Growing
elements scales `L ∝ N` and scanlines `∝ N`, so the **total goes as N⁴**.
64 → 128 receive channels is 16×.

### 30 fps, 2048 depth points, N=8 baseline and N=12 upper bounds

| Configuration | Recv ch | L | N=8 baseline TFLOPS | N=12 upper-bound TFLOPS |
|---|---:|---:|---:|---:|
| 128 elem / 64 ch recv | 64 | 32 | 35 | 52.5 |
| 256 elem / 128 ch recv | 128 | 64 | 560 | 840 |
| 256 elem + beamspace (B=16) | 128 | 64→16 | 19 | 28.5 |
| post-μBF 256 ch, MV, volume | 256 | 128 | 1,100 | 1,650 |
| post-μBF 256 ch + beamspace | 256→16 | – | 37 | 55.5 |
| 2D fully digital 4096 ch full MV | 4096 | 2048 | ~72,000,000 | ~108,000,000 |

These are aggregate budget rows. The N=12 column is the full-scaling upper
bound until each row's fixed work and inverse-only work are separated; it is
not a claim that R formation, projection, or other fixed work scales. The
4096-channel upper bound follows the N⁴ law from the N=8 volume row
(`1,100 × 16^4 ≈ 7.2e7`).

### By method (64 recv ch, 30 fps) — N=8 baseline and N=12 upper bound

| Method | N=8 baseline TFLOPS | N=12 upper-bound TFLOPS |
|---|---:|---:|
| DAS | 0.004 | 0.004 |
| CF / PCF / F-DMAS | 0.015 | 0.015 |
| SLSC | 1 | 1 |
| MV: R formation only (sliding) | 2 | 2 |
| MV: with Newton-Schulz inverse | 33 | 49.5 |
| ESBMV (eigendecomposition) | 100–170 | 100–170 |

### Target configuration (1D 256 elem / 128 ch recv + post-μBF 2D)

| Mode | Beamformer | N=8 baseline TFLOPS | N=12 corrected expression / range |
|---|---|---:|---|
| 1D B-mode | DAS + phase-screen correction | ~5 | ~5 (no inverse) |
| 1D B-mode | + SLSC / CF / DMAS | ~40 | ~40 (no inverse) |
| 1D B-mode | + beamspace MV | ~25 | `25 + 0.5I_B,8`, bounded by 25–37.5 |
| 1D color flow | per-channel wall filter + MV | ~30 | `30 + 0.5I_C,8`, bounded by 30–45 |
| 2D volume | beamspace MV | ~37 | `37 + 0.5I_2D,8`, bounded by 37–55.5 |

The table uses the same inverse-only notation as `budget.md`: `I_B,8`,
`I_C,8`, and `I_2D,8` are the source-derived N=8 inverse terms. R formation,
beamspace projection, per-channel wall filtering, and other fixed work remain
in the N=8 baseline. The corrected total is `T_12=T_8+0.5I_8`; the old #90
full-row values are upper bounds only.

### ADV-99-1 source and history audit

The target numbers predate #90 as `25`, `30`, and `37` in `f3503c9^1`.
Commit `39e2d1a`, merged by PR #90 (`f3503c9`), changed them to `37.5`, `45`,
and `55.5`, respectively, while the fixed `~5` and `~40` rows stayed fixed.
It also changed the generic inverse rows `35→52.5`, `560→840`, `19→28.5`,
`1,100→1,650`, and `37→55.5`. This is evidence of full aggregate 12/8
scaling, not evidence that fixed work scales. No mode-level fixed/inverse split
exists in that commit.

For one complex matrix multiplication, `shapes.py` constructs
`MatmulShape(batch=P, m=L, k=L, n=L, real_matmuls=4)` and
`total_flops` gives `M(P,L)=P×4×(2L^3)`. Since each Newton-Schulz iteration has
two complex matrix multiplications, the inverse-only work at frame rate `r` is

```text
I(n,P,L,r) = r × (2n) × M(P,L) / 10^12 TFLOPS
           = r × 2n × P × 4 × 2L^3 / 10^12 TFLOPS.
```

The iteration factor is `2×n` from
`COMPLEX_MATMULS_PER_INVERSE` in
`enodia/tt/bench/newton_schulz_reference.py`; the real-matmul and
multiply-plus-add factors come from `shapes.total_flops`. The exact catalogue
point `P=65,536,L=16,r=30` gives `I_8=1.03079215104` and
`I_12=1.54618822656` TFLOPS. The 13 MHz geometry point `P=434×2048=888,832`,
with the same `L=16`, gives `I_8=13.98011854848` and
`I_12=20.97017782272` TFLOPS. These are board-free shape calculations, not
measurements; neither is substituted into an aggregate mode without an explicit
mode binding.

The documents do not bind an exact color-flow pixel count or MV `L` after the
64-channel wall filter, nor do they bind a 2D volume pixel count. Thus no
trustworthy single corrected point is claimed for those rows. The conservative
range and its upper-bound interpretation are carried in the matching
`budget.md` table and Scope 5 calculation below.

### Scope 5 total and cards

The historical N=8 1D all-mode total remains
`T_8=5+40+25+30=100 TFLOPS`. With `I_B,8` and `I_C,8` denoting only the two
MV inverse terms,

```text
T_12,1D = 45 + (25 + 30) + 0.5(I_B,8 + I_C,8)
         = 100 + 0.5(I_B,8 + I_C,8) TFLOPS.
```

The mode rows bound the inverse terms: `0 ≤ I_B,8 ≤ 25` and
`0 ≤ I_C,8 ≤ 30`. The fixed 45 TFLOPS is not scaled by 12/8, so

```text
T_12,1D = 100 + 0.5 × (I_B,8 + I_C,8) TFLOPS
100 ≤ T_12,1D ≤ 100 + 0.5 × (25 + 30) = 127.5 TFLOPS.
```

Because `P_C`, `L_C`, and the fixed/inverse split are not specified, this is a
bounded range rather than a fabricated aggregate point; exact mode bindings
can narrow it later.

For Issue #100, the one-card denominator is the L=32/batch=8,192
new-default p50 in the combined record
`docs/measurements/2026-10-06-p150a-newton-schulz-issue101-combined-catalog-1000.json`:
`78.810716 TFLOPS/card`. The bounded range therefore maps to
`100 / 78.810716` through `127.5 / 78.810716`, or **1.2689–1.6178 cards**;
rounding up to physical cards yields **2 cards**. The older Issue #100 performance
and PR #101 correctness-only records are historical predecessors, while the
historical PR93 denominator is context for older planning text only. This remains
a planning extrapolation, not a full-system or all-mode benchmark.

The four-card story: 2D volume with plain MV (beamspace approximation
removed), or 3D volume-rate/resolution upgrades.
**"Card count = how lavish the 3D" is the scaling story.**

### The 13 MHz note

λ/2 = 59 µm, so a 25 mm width needs 434 scanlines (1.7× the 5 MHz case).
Round trips are short (39 µs), so 60–100 fps comes out.

On pixel rate: scanlines ×1.7, fps ×2–3.3, but **depth points less than
half** (3 cm vs 6 cm), so the net is **2–3×** the 5 MHz / 30 fps case (an
older revision said "5–7×," which ignored the depth-point reduction).
Beamspace MV remains the tractable planning path. The Issue #63 anchors do not
validate the earlier plain MV (L=64) capacity assumption: the historical L=32
`achieved_tflops` row is 15.6% at fastest launch, not p50, and packed L=16 is
3.24% at fastest launch, not p50; both are below the 30% efficiency target. The
corrected N=12 1D all-mode workload remains a documented 100–127.5 TFLOPS
range. Issue #100 now uses the combined record's measured new-default
L=32/batch=8,192 p50 of 78.810716 TFLOPS/card, mapping the range to
1.2689–1.6178 cards (2 physical cards when rounded up). The earlier Issue #100
performance and PR #101 correctness-only records remain superseded predecessors.
This is an extrapolation from that Newton-Schulz workload rather than a
full-system or all-mode benchmark.

**Table assumptions**: unless stated, 30 fps, 2048 depth points.
**Two capacity bases appear**: "% of theoretical peak" percentages are
against the 332 TFLOPS theoretical peak, while "cards" counts assume 40%
effective efficiency (133 TFLOPS usable per card). Never combine a percentage
from one basis with a count from the other. **The 40% is a target for
hand-written kernels, not a measured figure**:
issue #65's ttnn 0.75.0 full sweep measured a best BF16 Newton-Schulz result
of 3.024% (L=64, batch 1024, default L1) and 58.410% on a large square
matmul; these stored stock-catalogue values are fastest-launch values, not
p50. Explicit stock configs help broad shapes: front-end FIR width 32 in
L1 rises from 1.307% by default to 4.605% with an explicit multicast config,
and beamspace reaches 2.167% (128 channels) and 2.208% (256 channels) with
explicit configs. For Newton-Schulz, explicit configs do not beat the best
default where the default L1 row succeeds; DRAM-only large-batch reuse gains
7.7%, 10.0%, and about 35% for L=16, L=32, and L=64, but the largest reaches
only 0.128% of peak. The stock denominator is therefore not a missed stock
configuration. The stock-catalogue TFLOPS values and percentages in this
comparison come from stored `achieved_tflops`/efficiency fields and are
fastest-launch values, not p50. Issue #63's hand-written rows provide bounded
recovery evidence: L=32 reaches 51.92 TFLOPS (15.6%) and L=16 reaches 10.77
TFLOPS (3.24%), also fastest-launch values rather than p50, both between the
historical 3.2% floor and the 30% efficiency planning target. The
original full record contains 284 rows, with 190 `ok` and 94 `failed` entries
in its `results` array. A targeted record supersedes four failed batch-1024
L16/L32 `batched_dram_sharded` rows after correcting the DRAM-worker count; its
`results` array has two BF16 successes and two FP32 compilation failures. A
second targeted record supersedes the two original `ok` unbatched
`dram_sharded` rows for beamspace B=16, 256 channels, and 4096 pixels after the
same correction; its `results` array has two successful replacements.
Thus applying each named predecessor once gives `190 - 2 + 2 + 2 = 192`
successes and `94 - 4 + 2 = 92` failures, with the six predecessor rows
identified by the two records' `supersedes.rows` arrays. The exact source paths
and the intermediate count are recorded in `docs/budget.md`. The separate 0.70.1
default-only comparison contains 68 rows, including 9 failures. Their bounded comparison
supports the conclusion that the repin does not explain the roughly 3%
denominator: the 4096-square BF16 rows are 58.687% versus 58.410%, and NS
L=32 batch 8192 L1 is 3.026% versus 2.992%; small dispatch-bound beamspace
p4096 rows differ by up to 0.872 percentage points. The records are
`docs/measurements/2026-09-20-p150a-stock-matmul-config-sweep-ttnn-0.75.0.json`,
`docs/measurements/2026-09-21-p150a-stock-matmul-batched-dram-superseding-ttnn-0.75.0.json`,
`docs/measurements/2026-09-23-p150a-stock-matmul-unbatched-dram-superseding-ttnn-0.75.0.json`,
and `docs/measurements/2026-09-20-p150a-stock-matmul-default-ttnn-0.70.1.json`;
the companion power traces use the matching result stems with a `-power.csv`
suffix. The generic card counts in this table retain the 40% target basis; they
are separate from the Scope 5 estimate. Scope 5's inverse-only correction is
`T_12=100+0.5(I_B,8+I_C,8)`, with `0 ≤ I_B,8 ≤ 25` and `0 ≤ I_C,8 ≤ 30`.
The fixed 45 TFLOPS is not scaled by 12/8, so the source-supported range is
`100–127.5 TFLOPS`. Issue #100's combined-record per-card denominator is the
new-default L=32/batch=8,192 p50 of 78.810716 TFLOPS/card, giving 1.2689–1.6178
cards (2 physical cards when rounded up). This is an extrapolation using one
Newton-Schulz workload definition, not a full-system benchmark or an all-mode
simultaneous benchmark. The earlier Issue #100 performance and PR #101
correctness-only records remain superseded historical provenance and are not
reused for this claim. The L=32 Issue #63 historical headline remains
in
`docs/measurements/2026-10-01-p150a-newton-schulz-l32-b8192-per-input-memory-catalog-1000.json`;
the current/history context is
`docs/measurements/2026-10-01-p150a-newton-schulz-l32-b8192-block4-l1-history-catalog-1000.json`.
The L=16 headline is `custom_block4` in
`docs/measurements/2026-10-02-p150a-newton-schulz-l16-b8192-diagonal-catalog-1000.json`.
Its faster wall-clock result than L=32 is only a cost/operation-volume
comparison for the diagonal fallback: L=16 uses fewer logical dimensions and
less work. It is not a beamspace-dimension reduction versus an MV image-quality
comparison. The 4096-channel row follows the N⁴ law from the 256-channel
volume row; an earlier revision carried 1.85e8 there, which did not reconcile.

#### Issue #63 Scope 5 evidence

The three conclusions are: (1) the historical L=32 fastest-launch
`achieved_tflops` value recovers 5.7x the same-run stock best but reaches only
15.6%, below the 30% efficiency target; applying that historical workload
efficiency to the ~100 TFLOPS eight-iteration 1D all-mode estimate gave about
2 cards in that historical N=8 scenario, an extrapolation rather than a
full-system or all-mode benchmark. Issue #100's corrected current N=12 card
count is 1.2689–1.6178 cards from the combined-record new-default p50
(2 physical cards when rounded up); the earlier Issue #100 performance and PR
#101 correctness-only records are superseded historical evidence. (2) packed
L=16 reaches 14.5x stock at
3.24% (also a fastest-launch `achieved_tflops`
value) and is faster in wall-clock than L=32
only as a cost/operation-volume comparison for the diagonal fallback, with
fewer logical dimensions and less work, not as a beamspace-dimension
reduction versus an MV image-quality comparison; and (3) fixed handoff/queue
overhead is the leading measured explanation, while math, unpack, and reader
were not established as causal bottlenecks. These conclusions are bounded to
the cited records and do not constitute a causal proof.

The steady cycle-counter record
`docs/measurements/2026-09-30-p150a-newton-schulz-profile-breakdown-cycle-counter-steady.json`
separates reader and writer waits but says no unique bottleneck is established:
RISC windows overlap and compute retains unclassified residuals. The
optimization record
`docs/measurements/2026-09-30-p150a-newton-schulz-l32-b8192-optimization-catalog-1000.json`
shows stored `achieved_tflops` fastest-launch throughput changing only -0.09%
and +0.13% versus baseline; these are not p50/median values.

**R-residency attribution disposition.** PR #81's complete-provenance superseding
record
`docs/measurements/2026-10-04-p150a-newton-schulz-l32-b8192-r-residency-control-superseding.json`
supersedes the immutable predecessor
`docs/measurements/2026-10-04-p150a-newton-schulz-l32-b8192-r-residency-control.json`.
It measures the same L=32, batch-8192, block-4, fused-S, HiFi3, FP32-state,
all-inputs-L1 run with `reload_r=false` and `reload_r=true`, 1,000 launches per
variant. Both variants pass the batch-4 and batch-8192 NumPy correctness gates.
The resident and reload-R TFLOPS values below are stored `achieved_tflops`
fastest-launch values, not p50: the resident row reaches
**51.82917713218822 TFLOPS**; reloading R on every one of the historical fixed
eight iterations reaches **31.33414466591468 TFLOPS**, **39.5434% lower** (the
median launch is 65.1843% slower). The resident value remains within the
existing roughly +/-2-4% repeatability context of the earlier 51.92 TFLOPS
headline, so the historical headline and its historical eight-iteration,
roughly two-card extrapolation remain unchanged.
Stage 2's twelve-iteration planning estimate is documented separately in §10.
The control does change
attribution: R residency is a material
contributor to the resident throughput. The remaining difference is still a
combined kernel result; this control does not claim that R is the sole
bottleneck or separate dispatch and other fixed overheads. The companion power
trace is
`docs/measurements/2026-10-04-p150a-newton-schulz-l32-b8192-r-residency-control-superseding-power.csv`.

The unpack diagnostic
`docs/measurements/2026-10-01-p150a-newton-schulz-l32-b8192-unpack-diagnostic-catalog-1000.json`
records a variant difference but does not establish unpack as causal. The
matrix-block record
`docs/measurements/2026-10-01-p150a-newton-schulz-l32-b8192-matrix-block-catalog-1000.json`
shows the block-4 gain correlated with fewer fixed queue/handoff turns; it does
not prove that correlation is the sole cause. The L=64 estimate is host-only
and is reproduced by `python3 tools/newton_schulz_l64_capacity.py`; no L=64
production dispatch is implied.

#### Matrix-block circular-buffer ledger (#63)

The matrix-block state capacity is derived from the source ownership order,
not from a blanket multiplier. In
`enodia/tt/bench/kernels/newton_schulz_compute.cpp`, the non-one-destination
branch used by blocks 2 and 4 pops the current state block before reserving the
reused state output. It therefore needs one state window. The block-8
one-destination branch reserves the next state output before popping the current
state while it runs its two DEST-half passes, so it needs two windows. The
legacy block-1 path retains its two-page state descriptors. The host descriptor
rule is consequently 2 pages for block 1, one block window for blocks 2 and 4,
and two block windows for block 8.

The source-derived capacities also explain the historical comparison. The
catalogue recorded by commit `7472bb1` was measured from harness commit
`d82296220fe58affba6bc436da1761fff1bada7a`; its pre-`R_REAL`-elision fused-S
FP32 state CB totals were 92,160 / 104,448 / 194,560 bytes for blocks 1 / 2 /
4. The current source omits positive `R_REAL` in fused S, so its actual totals
are 88,064 / 100,352 / 186,368 bytes for blocks 1 / 2 / 4 and 423,936 bytes
for block 8, with state pages 2 / 2 / 4 / 16. The later all-block two-window
descriptor at 88373f4 is historical: it made block 4 227,328 CB bytes and
1,573,632 bytes with L1 inputs, which is 768 bytes over the 1,572,864-byte
budget. No historical measurement record is rewritten; host ledger tests keep
this source and capacity comparison executable.

#### Block-8 board-free ledger and per-input placement (#63)

The historical BF16-X0 probe remains recorded in
`docs/measurements/2026-10-01-p150a-newton-schulz-l32-b8192-x0-bf16-blocked.json`
as measurement provenance only.  The production kernel keeps X0 FP32; its
public placement controls are `r_memory` and `x0_memory`, each `l1` or `dram`.
The legacy `input_memory` control remains a shorthand for both when an
explicit per-tensor value is absent.  No board, container, or device run is
implied by this host-only ledger section.

**Full-block CB ledger.**  The fused reader omits `CB_R_REAL`; its five
block-8 input queues are `CB_R_NEG_IMAG`, `CB_R_IMAG`, `CB_R_NEG_REAL`,
`CB_X0_REAL`, and `CB_X0_IMAG`, plus the two resident constants.  The exact
host descriptors are BF16, 8 pages for each R queue; FP32, 8 pages for each
X0 queue; BF16, 1 page for
`CB_IDENTITY`; FP32, 1 page for `CB_ZERO`; FP32, 16 pages for each state
queue; FP32, 8 pages for `CB_S_REAL`, `CB_S_IMAG`, `CB_NEG_X_IMAG`,
`CB_OUTPUT_REAL`, and `CB_OUTPUT_IMAG`.  Fused `CB_PRODUCT_REAL` and
`CB_PRODUCT_IMAG` remain one-page compile-time descriptors but are not read
or published by the fused path.  Profile queues 17--19 are one-page
resident queues only when profiling is enabled; they are not part of the
blocked run.

The reader reserves eight pages, writes page offsets
`get_write_ptr(cb) + index * get_tile_size(cb)` for indices 0--7, and pushes
eight pages for every input queue (reader source lines 92--161).  It reads
source tile `start_tile + offset + index`; the non-batched path barriers each
page before publication.  The compute block path waits on all eight input
pages, and pops each R queue once after the twelve iterations. Constants are
reserved/pushed once and intentionally remain resident.  `CB_S_REAL` and
`CB_S_IMAG` are reserved/pushed eight pages per S construction and consumed
as the right operands; `CB_NEG_X_IMAG` is reserved/pushed eight pages per
negation and consumed by the next output product.  The block-8 state branch
reserves the next eight-page state window before popping the current eight
pages, so the 16-page state descriptors are required.  Final output queues
are reserved/pushed eight pages and the writer waits, writes, and pops eight
pages.  Writer offsets are independently
`get_read_ptr(cb_output_*) + index * get_tile_size(cb_output_*)`, with the
same output tile id for real and imaginary pages.  This audit found no
reader of a page that was not reserved and pushed, no missing pop, and no
CB-page overrun in the full block path.

**FP32-X0 state boundary.**  `fused_s_matmul_block` applies both S halves
for every `index` 0--7, then uses the FP32 X0 queues as the first state
operand.  There is no BF16-X0 conversion path in the production kernel.
Identity and zero intentionally use source index 0 because they are one-page
resident constants.  The per-input placement split changes only the source
addresses and accessors; it does not reorder the R variants or either X0
half.  This requires a later device-side probe for runtime behavior; the
present task deliberately does not run one.

**DEST ledger.**  Every block-8 S, state, and final-output half uses DEST
slots exactly 0--7, then packs exactly eight tiles from slot 0.  Real and
imaginary halves use separate passes and separate CBs.  State output writes
start at the CB's current reserved write pointer, so the second state window
is pages 8--15 while the current input window remains pages 0--7; final
outputs use pages 0--7.  No source call uses slot 8, packs more than eight,
or aliases real and imaginary output CBs.  The static audit found no DEST
or output-page overrun.

**Host-ledger regression and exact accounting.** `_balanced_ranges(8192, 110, 8)`
assigns 72 or 80 tiles per core.  The ledger now uses that actual maximum of
80 rather than `ceil(8192 / 110) == 75`.  With FP32 X0 and both input groups
in L1, tensor bytes are 1,153,024; the full block-8 total is 1,688,320 bytes,
which is 115,456 bytes over the 1,572,864-byte budget.  With
`r_memory=l1`, `x0_memory=dram`, `fuse_s=true`, FP32 state, and DRAM output,
tensor bytes are 497,664 and the full preflight is 1,032,960 bytes, so the
configuration passes host preflight.  The green regression tests in
`tests/test_newton_schulz_block8_accounting.py` and
`tests/test_newton_schulz_matrix_block.py` pin these values, block alignment,
and the unchanged block-1/2/4 CB ledgers.

#### L=16 native-tile audit (#63)

The board-free audit used the tt-metal source at commit
`901dd9ce93816ffd1fd185b801fc727065e9ae07`.  The runner's fixed 0.75.0
image remains the digest in `enodia/tt/bench/run_in_container.sh:18`:
`sha256:5215587b1e3887f22f7dcd890c3ff4e23a58cd8e0beeb7569528b8ac2ccae621`.
The image contains no source-revision metadata, so exact equality with
`901dd9c` cannot be established from the image alone.  Its installed
`llk_math_matmul.h` nevertheless contains the same
`"16x16 by 16x16 matmul is not supported"` assertion and the same statement
that there is no dedicated 16x16 math path.  The image inspection used no
board device or device command.

The host API does represent the requested geometry.  In
`tt_metal/api/tt-metalium/program_descriptors.hpp:46-65`,
`TileDescriptor` has a height/width constructor and `CBFormatDescriptor` has
an optional `TileDescriptor`.  `tt_metal/impl/data_format/tile.cpp:19-24`
lists `{16, 16}` with a `{16, 16}` face, and
`ttnn/cpp/ttnn-nanobind/program_descriptors.cpp:248-291,325-339` exposes both
the custom descriptor constructor and the CB tile field to Python.  Thus a
host descriptor and CB metadata object can be shaped 16x16.  `ttnn/core/tensor/
tensor.cpp:89-94` also identifies customized tile shapes as a supported
matmul/CCL host concern, rather than rejecting the shape at tensor creation.

That host acceptance does not extend to the native Blackhole matmul path.
The standard `matmul_tiles` and `matmul_block` entry points in
`tt_metal/hw/inc/api/compute/matmul.h:132-139,221-246` dispatch to the LLK
matmul implementation.  Its source,
`tt_metal/tt-llk/tt_llk_blackhole/llk_lib/llk_math_matmul.h:39-51`, explicitly
asserts `"16x16 by 16x16 matmul is not supported"` and says there is no
16x16 math path; the default 32x32 path is incorrect for fewer than four
faces.  Therefore native 16x16 `TileDescriptor`/CB metadata is accepted by
the host API, but native 16x16 `matmul_tiles`/`matmul_block` is not supported
in the audited fixed source.

**Design choice:** implement L=16 with exact pair packing into 32x32 tiles.
Each pair of matrices occupies diagonal 16x16 quadrants and has zero
off-diagonals; R, X0, 2I, and every Newton-Schulz state remain block diagonal.
The host normalizes each 16x16 X0 before packing and unpacks the two output
quadrants.  The L=16 useful-work denominator remains its catalogue definition;
padded block-diagonal tile work is not added to `shapes.total_flops`.  The
implementation records the physical tile count and `diagonal_pairs_32x32`
packing mode in custom-run metadata; the L=32 path remains `native_32x32`.
For the board-side catalogue, host output labels the three comparison rows
`stock_best`, `custom_block1`, and `custom_block4`; each custom row is selected
with its corresponding `--matrix-block` value.  Board-free packing,
state-isolation, and logical-FLOP tests live in
`tests/test_newton_schulz_kernel.py` and `tests/test_bench_runner.py`; the
source regression is `tests/test_l16_tile_audit.py`.

On the §12 latency table, **throughput and latency obey different rules**:
pipelining lets stages run concurrently on different frames, which raises
sustained throughput, but a single frame still traverses its critical
dependency path, and along that path the stage times add. 30 fps is the
processing-rate assumption; 60 Hz is the display deadline.

---

## 11. Multi-stream configurations

### A linear stream running alongside

Adaptive methods are nonlinear and break quantitative measurement — one of
the real reasons adaptive beamforming never shipped. With compute headroom:

**Display uses the adaptive stream; quantitative measurement uses a DAS
stream from the same acquisition.** Same transmit events, same R, so no
spatial or temporal registration error. The objection "adaptive processing
breaks measurements" is structurally dissolved.

This works only because DAS costs ~0% of the card in the §10 budget
estimate.

### Color Doppler split

Velocity is a quantitative output with accuracy requirements; regulatory
weight differs from changing what B-mode looks like.

| Output | Beamformer | Reason |
|---|---|---|
| Color mask (where flow exists) | adaptive | blooming and clutter are display problems |
| Velocity / power values | DAS | leave the quantitative chain untouched |
| B-mode background | adaptive or DAS | selectable |

### A color-Doppler-specific constraint

**Weights are computed once per pixel and applied to the whole ensemble.**

Recomputing MV weights per slow-time sample varies the apodization shot to
shot, imprinting artificial amplitude/phase modulation on slow time →
false Doppler shifts, spectral broadening, velocity bias.

Fixed weights make each pixel a fixed linear combination — slow-time phase
is perfectly preserved. **Also computationally cheaper** (weight cost
amortizes over the ensemble length).

### What color Doppler gives back

The ensemble provides 8–16 snapshots for free, so R can average along slow
time. The same condition number is reached with less subaperture averaging:
**MV may run with a larger effective aperture than in B-mode**.

But static tissue is strongly correlated across slow time, so the effective
independent-sample count is smaller than nominal. The benefit accrues mostly
to the decorrelating blood signal. Measure.

### What headroom unlocks: per-channel wall filters

The usual order is beamform → wall filter → autocorrelation. With headroom
it **can be reversed** — wall-filter each of 64 channels first, then compute
MV weights. R adapts to the blood subspace instead of being
clutter-dominated, and clutter leaking through sidelobes is targeted
directly.

Cost is ×channels (a 12-tap polynomial regression lands at tens of GFLOPS).
Unrealistic on current machines, noise-level on the p150a. This is
**"abundant compute lets you reorder the pipeline itself"** in its purest
form.

### The demo that reads instantly

Color **blooming** past vessel walls is caused directly by lateral-PSF
sidelobes and mainlobe width. MV narrows the mainlobe, so it hits blooming
head-on. Radiologists recognize it at a glance, and it is clinically
meaningful (vessel diameter, stenosis grading, small-vessel separation).

---

## 11.5 Elastography

**Strain elastography first; shear wave is a future slot.**

Strain tracks tissue displacement between frames under manual compression.
Transmits stay ordinary B-mode sequences (no push pulses; no change to the
contribution map or MI/TI management). Processing is just an added dp-elasto
process; the only demand on enodia is "a phase-preserving complex IQ stream"
(the same contract as the color stream; the only difference is inter-frame
rather than slow-time correlation).

- The frame-rate requirement dominates (inter-frame displacement ≤ λ/4 →
  effective ≥ 50 fps). The MLA + compounding design that preserves frame
  rate is also what makes strain viable
- The initial implementation is axial, phase-based (Kasai-family) — light.
  The CPU-portability performance limit arrives when lateral speckle
  tracking is added
- Output the quality metric (correlation-coefficient map) from day one; it
  is a free by-product of displacement estimation

**Only one provision for shear wave**: do not close the transmit-type enum.
Shear wave adds push (non-imaging) and tracking transmits (ultrafast plane
waves — the plane waves rejected in §7 return for tracking only). The
thousands-of-fps tracking acquisition affects stream bandwidth and buffer
sizing, so §12 budgets are recomputed at adoption time (open-issues).

---

## 12. Latency and determinism

### Budget

| Stage | Estimate |
|---|---|
| Acoustic round trip (13 MHz / 3 cm) | 39 µs (physics) |
| One frame acquisition (4 MLA, 109 transmits) | 4.3 ms (physics) |
| Ethernet transfer + buffering | 1–2 ms |
| Compounding dependency (±4 transmits) | 0.35 ms (structural) |
| Beamforming compute | design target |
| Scan conversion + display | 5–16 ms |
| **Total target** | **≤ 30 ms** |

Acquisition takes 4.3 ms but display ticks at 60 Hz = 16.7 ms.
**The real frame rate is display-bound; compute gets 16.7 ms per frame.**

End-to-end (probe → display) beyond 100 ms feels wrong to the operator.

### What breaks determinism, and the counters

**(1) Data-dependent execution time → fix everything**
- Newton-Schulz iterations: fixed count, no convergence test
- Contributing transmits: fixed cap, zero weights outside
- Beamspace dimension, aberration-estimation iterations: fixed

**Principle: nothing in the pipeline may vary its execution time with image
content.** Adaptive processing changes weights, never work. MV has this
property natively — one of its virtues.

**(2) Host involvement → resident kernel + ring buffers**
- Kernels stay resident on the card, self-running off Ethernet receive
- The host does control only; it never enters the data path
- Output is DMA'd from the card side; the host only reads

**(3) Probe/mode switching → preloading**
- kernels shared; only tables swap
- several profiles resident in DRAM

**(4) Pipeline flush**
- the first/last scanlines of a frame have one-sided contributions →
  **renormalize the weights** or the frame edges show banding
- B-mode/color interleaves carry transmit-type matching in the contribution
  map

### Pipeline structure

```text
[Ethernet receive] → [ring buffer]
                        ↓
[front end: BPF + demod + decimation]   ← a few dedicated cores, per transmit
                        ↓
                  [IQ ring buffer]      ← holds the compounding window
                        ↓
[beamforming]                           ← most cores, per scanline
                        ↓
              [output ring buffer] → host / inference
```

Stages run independently, decoupled by ring buffers; inter-stage sync is
pointers only. One stage's variation does not propagate. Buffer depth is
2–3 ms.

### Measurement plan

- **frame-interval histograms** (P50 / P99 / P99.9 / P99.99 / max)
- end-to-end latency (card-side cycle-counter timestamps)
- W/frame
- dropped frames across mode switches

**P99.9 is the metric GPUs are bad at.** CUDA's driver and scheduler stack
is deep, dynamic clocking adds more, and outliers gather in the tail. A
resident, self-running TT kernel is structurally favored. **This is the
main battleground.**

Measurement needs continuous minutes-to-tens-of-minutes runs (1-in-1000
events). Also measure under deliberate load. Timestamps are taken on the
card (host-side timestamps would mix in host jitter).

**Build the timestamp mechanism in from the start. Retrofitting it is
painful.**

### Issue #119 resident table-swap result (2026-10-28)

The [control][issue119-control], [demand][issue119-demand], and
[prefetch][issue119-prefetch] records are accepted timing evidence at harness
`11fa346e2de9ddb4e310bc751a33719542eea21d`. Each uses 500,000 attempted
frames, a 1,350,000-tick period, three 262,144-byte profiles preloaded into
DRAM, device 0, no Watcher, the default two-second power sampler, and a
600-second runner/container cap. The producer changes identity at zero-based
indices 25,000 + 50,000k (k=0..9), cycling `(1,1),(2,1),(0,1)` from initial
`(0,1)`. Control has no scheduled switch but uses the same table-enabled
resident program. All runs use the unchanged production wrapper and harness.
Under [ADR-0017](adr/0017-issue119-table-control-program-interval.md),
table-enabled unloaded controls use the same program-interval binding and trust
bound as loaded runs; only legacy no-table `run_bounds` controls remain excluded.

The prediction in PR #156 preceded the runs: ready preloaded transitions
should discard no frames, demand should add the DRAM-to-L1 copy cost to the
switch frame's completion interval, and prefetch should move that cost to
`pre_switch_interval`. The observations agree within this synthetic resident
instrument:

- Control, demand, and accepted prefetch each verified all 500,000 frame
  checksums, with zero identity discards, overflow, aborted attempts, or
  kernel failures. All ten ready transitions in each switching row discarded
  zero frames.
- Demand's steady median is 1,349,999 ticks. Its switch intervals exceed that
  median by **35,044–35,561 ticks**; pre-switch differences are −37..+32 ticks.
- Prefetch's steady median is 1,349,995 ticks. Its pre-switch differences are
  **+35,639..+36,035 ticks**; switch intervals are **35,592–35,992 ticks shorter**
  than steady state. The cost is visible on the preceding completion, not
  eliminated. Steady statistics exclude intervals ending from switch−1
  through first-ready-frame+1, inclusive; control excludes none.
- The optional [readiness-delay positive control][issue119-delay] processed
  499,995 frames with matching checksums, discarded exactly five frames in
  the first switching segment (25,000..25,004), and discarded zero in all
  other segments. Its decoded discard/retired summary is 5/500,000, with
  zero overflow. This satisfies the optional discard-count purpose, but the
  record remains **not timing evidence** because of incomplete power-trace
  coverage. Its first processed-frame interval spans frame 24,999 to 25,005;
  it must not be interpreted as a single-period copy measurement.

| Accepted row | P50 | P99 | P99.9 | P99.99 | Maximum | Weighted AICLK MHz | ASIC power W |
|---|---:|---:|---:|---:|---:|---:|---:|
| Control | 1,350,000 | 1,350,045 | 1,350,051 | 1,350,051 | 1,350,062 | 1350.000000 | 77.653957 |
| Demand | 1,349,999 | 1,350,040 | 1,350,047 | 1,350,073 | 1,385,560 | 1349.744028 | 78.302206 |
| Prefetch (additional authorized attempt) | 1,349,995 | 1,350,041 | 1,350,062 | 1,350,075 | 1,386,030 | 1349.801623 | 78.245043 |

Intervals are device ticks. Demand minus control for
P50/P99/P99.9/P99.99/maximum is **−1/−5/−4/+22/+35,498 ticks**; prefetch minus
control is **−5/−4/+11/+24/+35,968 ticks**. The #104 paired-outlier count is
zero in all three rows; this thresholded classification does not imply the
absence of copy cost. Host monotonic program spans are respectively
500.426162364, 500.421519534, and 500.428084772 seconds.

AICLK and ASIC power are duration-weighted, left-held sample observations over
the captured host program UTC span; the published maximum AICLK remains
1350 MHz and is not substituted for the weighted value. Power is not board or
whole-host power. Demand/prefetch power differences from control are
+0.648249/+0.591086 W, descriptive single-run observations only.

The [original prefetch attempt][issue119-prefetch-attempt1] and the optional
delay row retain `timing_evidence=false`: their frozen snapshot tails miss
the existing run-end coverage bound by 10.867 ms and 1.685 ms respectively.
Their weighted program-span AICLK values are available, but this does not
satisfy the separate whole-run coverage predicate. Strict record validation
passes for the three accepted records and reports the existing coverage
failure for both non-timing records; dedicated table-evidence checks pass
for all five. The original evidence is retained unchanged, and the
capture-order race is tracked separately in [Issue #157](https://github.com/tetsuh/hekatus/issues/157).
The accepted prefetch record comes from a separately authorized additional
run with a new identity, not from appending live samples to the first
attempt's snapshot. Each JSON retains its original run-bound snapshot
reference; a same-stem power companion has identical frozen bytes.

Stage 1's short Watcher diagnostics are **not timing evidence**. There is one
accepted timing observation per condition; no statistical significance or
advance timing threshold is claimed. Under [ADR-0015](adr/0015-issue121-card-timing-basis.md),
these are cycle-domain observations, not a product wall-time guarantee. The
result does not establish host-triggered switching, derivative generation,
or the real front end. Full records, per-switch intervals, provenance,
control differences, and dispositions are indexed in
[the measurement archive](measurements/README.md#issue-119-resident-table-swap-2026-10-28).

[issue119-control]: measurements/2026-10-28-p150a-issue119-control-500000-adr0005.json
[issue119-demand]: measurements/2026-10-28-p150a-issue119-demand-500000-adr0005.json
[issue119-prefetch]: measurements/2026-10-28-p150a-issue119-prefetch-500000-adr0005.json
[issue119-prefetch-attempt1]: measurements/2026-10-28-p150a-issue119-prefetch-attempt1-coverage-incomplete-500000-adr0005.json
[issue119-delay]: measurements/2026-10-28-p150a-issue119-readiness-delay5-demand-500000-adr0005.json

### Issue #118 load-interval record contract

The Issue #118 runner keeps the existing public `clock.aiclk_mhz` meaning: it
is the integer maximum of valid in-run power-trace samples. The immutable
snapshot additionally retains the full in-run rows, their minimum and
maximum, and a time-weighted AICLK over an explicit load interval. Loaded
elapsed-time conversion uses the observed time-weighted load-interval AICLK;
prediction uses that weighted value unless its conservative policy selects the
recorded in-run minimum. Card-load calibration throughput is separate: the
historical `repeats_per_card_second` field is a fixed-reference normalization
of repeats per 1.35e9 card-clock ticks at 1350 MHz, not repeats per weighted
real-time second. Absent interval bounds or trace provenance are rejected
rather than replaced by the maximum or an environment snapshot.

The legacy snapshot compatibility validator cannot prove retrieval-time
immutability after the fact. It checks the snapshot bytes' SHA-256 and
byte_count and their binding to the record's validated run identity; immutable
snapshot is treated as a provenance declaration made at retrieval. The source
identity follows the runner's `require_run_artifact(prefix="power-",
suffix=".csv", run_id=...)` binding rather than a directory or recency guess.

The capture-order and trust-bound decision is recorded in
[ADR-0014](adr/0014-issue118-utc-monotonic-trust-bound.md).
Loaded records also bind the UTC program interval used by the power trace to
its host `CLOCK_MONOTONIC` interval. This comparison applies only when
`load_interval_source` is exactly `issue118_program_host_interval`; the
legacy no-table unloaded control's `run_bounds` interval is deliberately not
compared, while table-enabled unloaded runs use the same binding under
[ADR-0017](adr/0017-issue119-table-control-program-interval.md). The
runner reads each endpoint from `CLOCK_MONOTONIC` first and UTC second. UTC
serialization has microsecond resolution, so quantization contributes at most
1 us per endpoint (2 us across the interval), while the monotonic values retain
nanoseconds. The validator reserves 1 ms per endpoint for a scheduling
interruption between those two reads. Its trust bound is therefore
`2 × (1 us + 1 ms) = 2,002,000 ns`. This headroom is a capture-scheduling
bound chosen independently of the observations, not a tolerance fitted to
records; a record beyond it is not trustworthy evidence. The committed loaded
records differ by 647 ns (Newton-Schulz) and 1,861 ns (DRAM), both with
substantial margin below the bound.

Every completed resident record pairs its card-side resident/load tick spans
with host `CLOCK_MONOTONIC` launch and completion nanoseconds. Device-load
records retain each worker interval: all eight DRAM workers remain separate,
while their aggregate min-start/max-end span is coverage-only and calibration
uses the slowest worker's own elapsed interval. The Newton-Schulz profile
worker facts are retained under the same interval contract. Timing invocations
select a 600-second cap, or the explicitly recorded 800-second compute-load
cap; Watcher remains at 60 seconds. New calibration metadata explains that the backward-compatible
`repeats_per_card_second` value is the separate fixed-reference normalization
of repeats per 1.35e9 card-clock ticks at 1350 MHz, not repeats per weighted
real-time second. When those reference ticks are converted to loaded elapsed
time, the observed load-interval weighted AICLK is used, with the recorded
in-run minimum only when prediction policy selects it. Persisted coverage is
recomputed from resident and load endpoints, and its declared facts must agree
with that recomputation; a worker row from another run cannot be made valid by
changing a `covered` flag. Elapsed-time AICLK and provenance are bound to the
weighted load-interval fields; prediction AICLK records the weighted/minimum
choice, while unloaded records retain their configured or legacy selection. The
Newton-Schulz record documents a selected TRISC0 profile interval rather than
claiming all-worker interval coverage. Its profile accumulated warmup events
across repeated fixed work; correcting that kernel-side counter scope is a
follow-up candidate, not a reason to invalidate the fixed-work evidence.

This section records the board-free measurement contract and implementation
provenance. The accepted 2026-10-11 Issue #118 sequence is summarized below;
the complete records and frozen power snapshots are in
`docs/measurements/README.md`.

### Issue #118 measured outcome (2026-10-11)

In the card-tick domain, deliberate DRAM and Newton-Schulz loading changed the
frame-interval distribution only slightly: relative to the same-session
unloaded control, the largest percentile/max increase was +170 ticks. No
pass/fail threshold is imposed here; these are observations, not a new
acceptance limit.

Newton-Schulz lowered AICLK to about 1,025 MHz for most of the loaded interval
(with observed in-run values from 1,018 to 1,350 MHz). Consequently, the
1,350,000-tick frame period was about 1.28 ms in the weighted real-time
conversion, rather than 1.00 ms at a fixed 1,350 MHz. The resulting effect on
run budgets and the validity of a single-clock projection is tracked in
[Issue #121](https://github.com/tetsuh/hekatus/issues/121). The AICLK metadata
and conversion audit are tracked separately in
[Issue #122](https://github.com/tetsuh/hekatus/issues/122).

The following Issue #120 history records the state at each attempt, including
its then-unresolved gates. The later production-pair subsection records the
completed result; historical restrictions below are not its current status.

The host-load condition (c) is outside this result and is tracked in
[Issue #120](https://github.com/tetsuh/hekatus/issues/120). Its
[board-free feasibility plan](measurements/issue120-feasibility-plan.md) audits
v0.75.0 CQ completion gates, ordinary write-only submission, and pinned-host
NoC access, with short diagnostic probes. No board run or mechanism selection
is claimed by phase 1. In particular, one card-side payload witness is not
sustained PCIe or first-through-last-frame coverage. Phase 1b adds real-ring-frame
Q4 instrumentation with consumer-clock brackets and card-issued CPU challenges;
queued DMA cannot impersonate CPU work completed in those intervals. Actual
Watcher/no-Watcher confirmation remains a prerequisite for production counts
and measurement. The first authorized P1 attempt on 2026-11-07 failed during
native runtime initialization (`Root Directory is not set.`, exit 2), before
mesh construction returned or any kernel/card evidence was produced. The
[immutable startup-failure record](measurements/2026-11-07-p150a-issue120-p1-launch-failure.json)
retains fresh provenance and healthy post-run state. P2-P7 were not attempted;
no reset, retry, mechanism selection or production run followed. Runtime-root
and asset preflight are addressed by a board-free launcher correction tracked
in Issue #173: a fixed installed-wheel root and exact-image layout inventories
are checked before spawning native code. The
[renewed P1 precommit](measurements/issue120-feasibility-plan.md#runtime-root-correction-and-renewed-p1-precommit-issue-173)
uses a separate attempt identity and retains Watcher/60-second caps. It is not
authorization to retry. No source/image parity, hardware validation or
unsupported-mechanism conclusion follows from this initialization correction.
The subsequently authorized `p1-runtime-root-v1` attempt at `9d5025a` stopped
with a wrapper JSON-result capture failure. Its
[separate record](measurements/2026-11-07-p150a-issue120-p1-runtime-root-v1-failure.json)
retains Watcher/inspector diagnostics but no usable completion/window verdict.
No reset/retry or P2-P7 followed; mechanism selection remains unresolved.
Issue #175 corrects native output retention/framing in this PR before any
future retry. [ADR-0018](adr/0018-issue120-native-result-file.md) makes an
attempt-bound atomic file the result channel, retains raw diagnostic streams
and direct exit status, and rejects ambiguous or stale results. The new
`p1-result-file-v1` precommit is not hardware authorization; no previous missing
native evidence is reconstructed or promoted.
The subsequently authorized
[`p1-result-file-v1` attempt](measurements/2026-11-07-p150a-issue120-p1-result-file-v1.json)
at `75be8ec` returned a valid atomic result and a 16-page completion bracket
strictly inside the resident window with both sub-devices in the stall group.
This partially answers bounded CQ1/CQ0 overlap, not sustained frame coverage.
Execution conservatively stopped before P2 for unplanned NUMA-binding and
SMC-buffer runtime warnings; normal exits, Watcher diagnostics and post-run
800 MHz/DRAM health did not indicate a fatal device error. No reset or retry
followed. Q2-Q4 and adoption remain unresolved; host final drain finishes CQ0
before CQ1 and does not diagnose the historical CQ1-wait mechanism.
The [next authorized continuation](measurements/2026-11-07-p150a-issue120-run4.md)
at `62f388c` first verified all three owner-accepted baseline warnings (#176)
against the accepted Issue #146 logs. P2 demonstrated transfer-only overlap;
P3 completed 256 fixed unpinned writes without per-transfer host completion.
P4 stopped at the pinned-capacity preflight before mapping/kernel execution,
with direct code 2 and retained raw streams. It is not proof of unsupported
hardware; returned limits were not logged (#177). P5-P7 remain unrun, with no
reset/retry. Ordinary CQ1 is preferred but unadopted until causal real-frame
coverage, long-run protocol validation and same-session production gates pass.
The [separately authorized ordinary-CQ1 continuation](measurements/2026-11-07-p150a-issue120-run5.md)
at `2eefe9a` left P4 untouched. P5 detected the predicted insufficient-work
falsifier and continued under the explicit exception. P6 then returned
not_evaluable with startup challenge response 0, abort 2 and zero frames,
despite normal process exits and clean Watcher diagnostics. P7's healthy-P6
gate was unmet, so it and production were not run; reset/retry remained zero.
Q4 and adoption remain unresolved (#178). Board-free #177 source evidence
shows that effective identity/passthrough IOMMU groups (or non-DMA/unreadable
group type) lead to a zero capability tuple; the boot token alone is not the
per-device condition. No host configuration or kernel command line was changed.
The initial [board-free #178 diagnosis/proposal](measurements/issue178-startup-diagnostic-plan.md)
at `bba8502` verified the saved P6 bytes and source ordering. Abort total 2 is
two binary wait-budget flags, not one stage code. Initial zero host responses
are possible before workload enqueue; saved responses do not record all raw
mailbox reads. No causal root was established from the retained fields. CPU-only
replay of the actual host traffic body distinguishes supplied values correctly
but shows why zero echoes alone cannot identify publication versus target/other
visibility paths. Production startup/validator/counts/caps remain unchanged.
The proposed bounded stage/mailbox trace and new conditional P6/P7 identities
are not implemented probes or execution authorization; diagnosis/diagnostic
implementation and owner approval were additional gates before any retry.
That unresolved-root assessment was subsequently corrected: v0.75.0 holds one
MeshDevice API mutex across CQ0 finish and CQ1 buffer writes. P6's main-thread
finish therefore starved its active load thread for the resident wait, explaining
the stationary response stream. Production must never finish/Synchronize a CQ
while another thread still enqueues on the same MeshDevice; another CQ or a
released Python GIL does not remove that mutex. Q4 now uses a callable enqueue/
join/finish sequence. Its host envelope is explicitly a post-join finish-return
upper bound, not a resident completion timestamp; coverage remains card-only.
Producer start observation is an independent open item. Fixed post-finish
semaphore/mailbox/progress snapshots, emitted/expected/polled addresses, actual
IDs and split abort/tick fields are added without changing work or validator
gates. The preserved plan precommits `p6-api-lock-semaphore-v1` / P7 counterpart
at60 seconds (P6 Watcher on), conditional on renewed owner approval. #118's
actual runner also synchronizes CQ0 before joining its host thread, a source-
backed candidate for historical waits, not retrospective proof for each run.
The [subsequently authorized run6](measurements/2026-11-07-p150a-issue120-run6.md)
at `af5db15` passed startup challenge1 and showed advancing challenge2 responses,
but stopped under precommitted branch3: producer start0 at exit and post-finish,
zero attempted/produced/consumed frames, and not_evaluable coverage. The emitted
start target encodes `(1,5)` versus intended producer `(1,2)`, at the same local
word0x9f60; actual IDs0-3, relocated base0x9f40 and local poll address agree.
The recorded mismatch narrows coordinate provenance/routing interpretation;
physical alias/delivery and the complete fix remain unproven. Audit anchor/ring
TensorAccessor versus virtual/NoC addressing before another tested precommit.
Diagnostic snapshots cannot establish coverage. P7/production were not run,
only accepted warnings occurred, Watcher had no anomaly, both cards returned
800MHz/DRAM healthy and reset/retry remained zero. Ordinary CQ1 stays preferred
but unadopted until healthy causal frame and long-run production gates pass.
The [subsequently authorized V2 run7](measurements/2026-11-07-p150a-issue120-run7.md)
at `49743ef` routed both peers through shared-index runtime xy and added raw CTA
provenance snapshots. Full host/board-free/CI checks passed, but producer device
JIT then failed before dispatch: actual compiler args `[0,4096,2,4096]` contain
only unsharded-L1/DRAM config-page pairs, whereas the diagnostic requested bank
slot4 (`4 < 4` failed). A public constexpr offset is not proof that the actual
accessor carries that slot. No native result or branch1/2/3/A/B/C readout exists;
no zero/C classification or route/coverage validation follows. Diagnose actual
buffer/sharding/CTA layout and diagnostic applicability board-free before a new
tested precommit/approval. P7/production/retry remained unrun, both cards healthy
at800MHz, no container survivor, reset0; no production fix is bundled into the
failure archive. The first candidate and outstanding coverage/long-run gates
are unchanged.
The [subsequently authorized V3 run8](measurements/2026-11-14-p150a-issue120-run8.md)
at `e1b3754` corrected the confirmed legacy-sharding/distribution mismatch,
retained explicit runtime routes and guarded absent bank words. Eight pinned
RISC-V syntax/constexpr cases tied to actual submitted CTA arrays preceded
hardware. Fresh reboot values matched run7. Both P6 Watcher and conditional P7
no-Watcher completed4096 frames with strict causal coverage,0 abort/overflow;
config1 and packed258/514 matched host/kernel/accessor/runtime coordinates.
This supplies bounded Q4 evidence and selects ordinary unpinned CQ1/direct-L1
as the feasibility instrument, not the500000-frame production timing result.
Runtime/distribution fixes were validated together; missing historical raw
values are not reconstructed. Baseline warnings only, normal health/cleanup,
reset/retry0; hardware ended after P7. Production still needs widened protocol,
conservative fixed-work bounds/calibration, real control/load integration and
same-session acceptance/precommit/approval. A legacy expected2 diagnostic label
is scoped to zero frames; actual final token4098 is correct and #179 tracks
that metadata wording without changing recorded bytes or coverage.

### Issue #120 host CPU / PCIe production pair (2026-11-21)

The owner-adopted520s/22155167-write pair completed once at harness
`4fd4900b8813e813263ed3d5148e3b5feb3a59b8`,in one boot-bound session with the
same receipt/device-open configuration:500000frames,1350000-tick period,
64checksum/work iterations,Watcher off,device0,and600s native/outer caps.
The [production archive](measurements/issue120-production/2026-11-21-p/README.md)
retains exact records/companions,frozen power,claims and all pre/post gates.
The [plan](measurements/issue120-production-plan.md),[ADR-0019](adr/0019-issue120-production-causal-instrument.md)
and [ADR-0020](adr/0020-issue120-host-trace-c1-admission.md) state the instrument
and dated-adoption boundaries. No native/device-facing content changed.

| Device ticks | Control | Loaded | Loaded minus control |
|---|---:|---:|---:|
| P50 |1350001 |1349991 |−10 |
| P99 |1350816 |1350834 |+18 |
| P99.9 |1351065 |1351070 |+5 |
| P99.99 |1351227 |1351205 |−22 |
| Maximum |1351658 |1351677 |+19 |

Both rows verified all500000 frames,with zero abort/drop/overflow and #104
paired outliers;all native/container/wrapper/launcher exits were0. Loaded work
submitted22155167 transfers/90747564032bytes,88620668 targeted challenge-read
bytes and725980512256 CPU operations. Strict causal evaluation verified all
frames covered,with first-through-last lower bounds499999 transfers,
2047995904bytes and16383967232 CPU operations;submission totals are not all
claimed inside that narrower scope. Worker duration531.795384s continued31.070s
after observed terminal completion. Memory remains bounded in repeat count.

Weighted host-program-envelope AICLK was1350.000000/1349.968724MHz. These are
left-held frozen-sample observations,not exact per-frame clocks or maximum-AICLK
substitutions. The qualified median conversion is1000.000741/1000.016501us:
its sign differs from the tick-domain difference because observed clocks differ.
Native execution503.376/534.238s and container start-to-die511.587/549.632s stayed
within unchanged caps;container windows exclude surrounding Docker/wrapper work.
Native aggregates including2GB retrieval,verification,close and publication were
0.574/0.469s;isolated DMA cost was not instrumented. Warnings were baseline-only,
containers0,both cards800MHz/DRAM healthy,resets/retries0.

The pre-run prediction placed centers near1350000ticks and differences near0,
without an advance latency threshold or established sign/max bound. Observed
quantile/max differences were−22..+19ticks. This is one sequential synthetic
resident-instrument pair,not significance,a population bound,exact product
wall-time determinism,full ultrasound processing or host-in-data-path evidence.
Complete histograms,assumptions,prediction comparisons,actual cap/retrieval costs
and remaining limitations accompany the archive;the qualified interpretation of
cycle-domain observations under ADR-0015 remains unchanged.

The measured native's error paths are not hardened as a whole; production-plan
Invariant 3 is verified only for cases covered by the host-sequence tests, and
this class is deferred to [#193](https://github.com/tetsuh/hekatus/issues/193)
before another board measurement. Healthy B4/C1/C2/P1/P2 records are unaffected;
the measured source and digest remain unchanged.

### Issue #104 paired-outlier measurement (2026-10-06)

The pinned resident harness was run for 400,000 frames at the Issue #12 final
configuration (1 ms, no Watcher, device 0, 600-second outer cap) with telemetry
sampling off, at the existing 2-second interval, and at an explicit 5-second
interval. The ADR-0005 records are
`docs/measurements/2026-10-06-p150a-issue104-sampler-off.json`,
`docs/measurements/2026-10-06-p150a-issue104-sampler-default.json`, and
`docs/measurements/2026-10-06-p150a-issue104-sampler-5s.json`.

All three runs retain the same P50/P99/P99.9/P99.99 body (1,349,988 / 1,350,048
/ 1,350,050 / 1,350,050 ticks) and fixed consumer work (1,072–1,098 ticks).
The paired short/long observations count 22 with sampling off, 18 at 2 s, and
9 at 5 s. The board-free follow-up in
`docs/measurements/2026-10-06-p150a-issue104-wrap-analysis.md` folds the first
interval endpoints by the exact `2^32`-tick period
(`2^32 / 1,350,000,000 = 3.1814572563 s`): all pair starts are immediately
after a wall-clock wrap, with measured Rayleigh R 0.9999999999999996–
0.9999999999999998 and circular width 0.0000296296–0.0000422222 ms. The
sampler-off run has the same phase lock, so a host sampler is not a necessary
condition. A frame-gap gcd of 1 does not reject this period because it is
3,181.4572563 configured 1-ms frames, not an integer frame count.
The off run is diagnostic-only because it intentionally has no power trace.
Together with PR #103's controlled clock-path experiment, this evidence shows
that the paired events are phase-locked to the wall-clock wrap and disappear
after switching to low-word-only reads with software wrap tracking. This
supports the clock-read path as the cause. Direct producer-versus-consumer
attribution remains open because there is no producer stamp on the same clock.
The short-first order is consistent with an early producer send, but does not
establish producer-side attribution. The PR #103 record
`docs/measurements/2026-10-06-p150a-issue12-stage1-current-wrap-500000-adr0005.json`
reports 500,000 frames, zero pairs, and min/max 1,349,924..1,350,068 ticks,
versus 27 pairs before the low-word-only 32-bit read with software wrap tracking.
A shared tile latch being overwritten remains a hypothesis inferred from the
evidence, not a proven mechanism. The current-wrap 500,000-frame record is the
intermediate controlled comparison; the final accepted Stage 1 authority is the
corrected-drain
`docs/measurements/2026-10-07-p150a-issue12-stage1-board-id-alias-500000-adr0005.json`
record, which also reports zero paired outliers.

### Issue #121 Q1 facts — #118 tick↔host cross-check

The accepted Issue #118 records provide the following factual cross-check. The
card interval is the resident interval for control and the aggregate load
interval for the loaded runs; the host interval is the recorded
`CLOCK_MONOTONIC` program interval.

| Run | Card interval (ticks) | AICLK selection (MHz) | Tick seconds | Host program interval (s) | Host − card (s; %) |
|---|---:|---:|---:|---:|---:|
| Control (resident) | 674,998,649,982 | 1350.000 | 499.998999987 | 500.320116957 | +0.321116970 (+0.0642%) |
| DRAM (aggregate load) | 742,787,678,116 | 1349.8417277524086 | 550.277608733 | 550.332740139 | +0.055131406 (+0.0100%) |
| Newton-Schulz (synthetic load) | 742,492,282,048 | 1050.9138856647014 | 706.520574308 | 707.446161353 | +0.925587045 (+0.1310%) |

The control selection is 1350.000 MHz because its weighted-load field is
unavailable. DRAM calibration uses the slowest worker interval, while this
cross-check uses the aggregate card load interval. The UTC `run_start`→
`run_end` spans are outer spans, not the same program window: 503.753305 s
(control), 553.924164 s (DRAM), and 711.978642 s (Newton-Schulz). Power CSV
samples are about 2.24 s apart, and the Issue #122 audit uses left-held
samples, so this evidence does not provide an instantaneous mapping.

The Newton-Schulz synthetic-load AICLK trace ranged from 1018 to 1350 MHz and
spent most loaded time on a sustained plateau near 1025 MHz; its weighted
interval value was 1050.9138856647014 MHz. These are synthetic
Newton-Schulz-load facts, not enodia full-load measurements.

### Issue #121 Q3 sensitivity assumption

AICLK-linear effective-capacity scaling is a sensitivity assumption only for
work limited by AICLK-clocked compute/math or the math-to-pack handoff. DRAM-
bound portions may not scale in the same way. The 1350/1050.9138856647014/
1025 MHz cases and their provisional capacity calculations are in the
[Issue #121 Q3 sensitivity table](budget.md#issue-121-q3-assumption-and-sensitivity-analysis).
The Q2 synthetic-load rows are now recorded there; the full-enodia sustained
AICLK measurement remains assigned to #136 before a final enodia capacity or
card-count conclusion.

### Issue #121 Q2 result

The three preregistered ADR-0013 synthetic Newton-Schulz runs all classified
as **H-OTHER**. Their plateau duration-weighted AICLK means were
977.6899019327259, 978.6524304726074, and 967.1443752217778 MHz, with an
observed 950 MHz minimum in run 3. The complete facts and the separated
post-hoc observations are in the [Issue #121 Q2 facts](budget.md#issue-121-q2-facts)
section. This synthetic-load result is a provisional sustained-loaded-AICLK
reference, not a full-enodia result and not confirmation of a limiter.

The full-enodia sustained-AICLK measurement remains assigned to **#136**.
The preregistered **#137** board-power intervention is recorded below.

### Issue #137 board-power intervention result

The eight approved revision-2 instances on 2026-10-18 classified as
**H-OTHER**, with P1–P3 passing in both order halves and no supported limiter
hypothesis. C018 remained at 1350 MHz; C081 exceeded C108 in each half.
However, the second C081 instance's plateau board-power mean was
290.8248480083167 W, below the unchanged 294 W lower pinning boundary.
The other three high-configuration instances were board-power pinned, which
is insufficient under the rule requiring every such instance to qualify.
Current, ASIC-power, and ASIC-temperature signals did not meet their support
rules either. C054 remains exploratory.

The original H-BPL prediction is retained, not revised to match this outcome.
The complete records and interpretation boundaries are in the
[Issue #137 measurement archive](measurements/issue137-board-power/2026-10-18/README.md).
Relative cooldown gates all passed, but pre-run temperatures ranged from
60.2 to 73.8 degC (73.2 degC in the final instance); the gate is not a
common-initial-temperature guarantee.
These synthetic-load observations do not establish a physical firmware
mechanism or a full-enodia capacity estimate. No threshold change or extra
instance was used to obtain another label.

A separate [exploratory sampling supplement](measurements/issue137-board-power/2026-10-18/README.md#exploratory-not-verdict-bearing)
examines sample dispersion and a post-hoc current-based busy proxy. The four
high-configuration duration-weighted board-power means average 297.555710 W;
their naive sample standard errors exceed the preregistered 6 W half-band.
That exposes an inferential design weakness, not a change to the verdict or
evidence of faulty acquisition. C108 conditional busy currents near 200 A
also leave physical current limiting possible, without supporting the
registered H-TDC label; the Issue #146 pinned source withdraws that inference.
IID assumptions, serial correlation, sample-point versus duration weighting,
and conditional selection limit this interpretation. The plan and H-OTHER
remain unchanged; a follow-up needs a separate preregistered Issue before any
new run.

### Issue #146 Doppler slow conformance result

On 2026-10-21, the six-run revision-6 plan classified the Issue #146 series
as **H-DS supported**: all registered R1–R7, K1–K4, and P1–P3 criteria passed,
with zero classified glitches. The run order was C018 → C108 → C081 → C081 →
C108 → C018. The complete board-free analysis and interpretation boundaries
are in the [Issue #146 Doppler conformance archive](measurements/issue146-doppler-conformance/2026-10-21/README.md).

The four regulated runs produced these arithmetic plateau `INPUT_POWER`
(board-power) means and two-sided 99% intervals:

| Run | Configuration | Mean W | 99% CI W |
|---:|---|---:|---|
| 2 | C108 | 302.371134 | [297.328661, 307.413607] |
| 3 | C081 | 298.958763 | [292.098132, 305.819393] |
| 4 | C081 | 300.000000 | [292.849102, 307.150898] |
| 5 | C108 | 303.927083 | [299.279030, 308.575137] |

Each interval intersects the **fixed** prediction [300, 301] W. Their
half-widths are 4.6–7.2 W, below the 10 W precision floor; the prediction was
not widened. The two C018 control means were 259.164948 W and 259.814433 W,
with 99% intervals entirely below 300 W. C018 was predominantly at 1350 MHz,
with one 1343 MHz dip sample in run 1. The approximately 2 ms recovery is a
firmware-model estimate, not a sampled or measured pulse width.

The regulated plateau retained `ENABLED_MAX_ARB=0x1d1` and
`ENABLED_MIN_ARB=0x3`; the busy minimum arbiter was `AICLK_ARB_MIN=0x10546`.
The observed signed R5 residual was 0–6 MHz, consistent with the PLL grid.
Thermal arbiters were non-binding: ASIC temperature was at most 82.4 degC and
GDDR temperature at most 66 degC.

The AICLK depression reported by Issue #121 Q2 and Issue #137 is therefore
consistent with the 19.6.0.0 Doppler-slow law: each 1 ms tick uses a 1,000-point (1 s)
integer `INPUT_POWER` mean and integrates its error into the arbiter, regulating
average power around 300 W. Under `doppler_en`, the TDC, TDP, and board-power
arbiters are disabled; this is average regulation, not a hard cap. The
108-core current-limit question is withdrawn.

This is one-board conformance of registered observables, not firmware-code-path
instrumentation or evidence from multiple boards. The full-enodia sustained
AICLK measurement remains the **#136** follow-up described above.

### Current constraints — Q4 fixed-source audit

The fixed tt-metal v0.75.0 source inspection found the following facts:

- `tt_metal/hw/inc/internal/tt-1xx/risc_common.h:207-217` shows `riscv_wait`
  looping on `WALL_CLOCK_L/H` plus cycles, while
  `tt_metal/hw/inc/internal/tt-1xx/risc_common.h:245-255` implements
  `get_timestamp` and `get_timestamp_32b` from the same wall-clock reads.
- `tt_metal/hw/inc/internal/tt-1xx/blackhole/c_tensix_core.h:503-509` reads
  the same wall-clock registers.
- `tt_metal/impl/dispatch/kernels/realtime_profiler.hpp:64-72` and
  `tt_metal/tools/profiler/kernel_profiler.hpp:187-192` timestamp with that
  same wall clock.
- `tt_metal/hw/inc/internal/tt-1xx/blackhole/tensix.h:135-145,176-204,228-232`
  exposes performance counters, the watchdog, timestamp-dump, and wall-clock
  registers. The audited source does not document a fixed-frequency or
  AICLK-independent real-time basis for the watchdog, timestamp-dump, or
  performance counters.

The bounded conclusion is that the audited fixed v0.75.0 source did not
identify a documented AICLK-independent card real-time counter. This is
evidence, not a claim about undocumented hardware.

These are the settled timing rules recorded in
[ADR-0015](adr/0015-issue121-card-timing-basis.md):

- Card ticks are cycle-domain evidence only; they are not the product time
  basis.
- Product frame timing follows data arrival and completion, not card ticks.
- Supervisory timeouts use host `CLOCK_MONOTONIC`, not card ticks.

Neither the Issue #121 Q2 result nor the Issue #137 intervention alone
established limiter causality. Issue #146 finds the registered observables
consistent with the pinned 19.6.0.0 Doppler-slow law, but it is not
firmware-code-path instrumentation or a multiple-board result. Full-enodia
sustained AICLK remains the #136 follow-up described above.

---

## 13. Core partitioning and organ recognition

### Spatial partitioning

Physically partition the 120-core grid, statically:

```text
cores 0–14    : front end (BPF/demod)
cores 15–89   : beamforming
cores 90–119  : inference
```

Each region has its own L1 and program, loosely coupled over the NoC.
**Spatial rather than temporal division: whatever inference does,
beamforming is unaffected.** Finer-grained and more deterministic than GPU
SM partitioning.

Shared resources (GDDR6 bandwidth) can still interfere, but a light U-Net
(10M parameters, 20 MB in BF16) can keep **weights resident in L1** and
barely touch DRAM.

### Inference compute

These are workload estimates, not measured board throughput, at 30 fps:

| Model | at 30 fps |
|---|---|
| U-Net (light, 256×256) | 1–3 TFLOPS |
| nnU-Net class (512×512) | 10–20 TFLOPS |
| SAM class (ViT-B) | 50–80 TFLOPS |

At the 30% planning-efficiency assumption, 100 TFLOPS is available —
everything but SAM-class fits
easily. **This is Tenstorrent's home game** (CNNs/Transformers map
directly).

### Input choice

| Option | Verdict |
|---|---|
| (a) B-mode image (polar) | **recommended.** Existing pretrained models apply as-is |
| (b) IQ data or R | richer, but no training data exists. Premature |
| (c) feedback of inference into the beamformer | per-region beamformer switching. **Future roadmap** |

### PoC treatment (lampas-tt)

**lampas is fixed as a concept only; its implementation architecture is
deliberately TBD.** The tap specification (the producing side) is enodia's
output interface and can be defined and implemented without settling lampas.

The PoC lampas-tt is the minimal "**open-source recognition model +
adapter**":

- model selection prioritizes "**runs on TT-NN / tt-forge**" over
  "meaningful for ultrasound." Picking from the UNet/YOLO family in the
  Tenstorrent model zoo is the shortest path. Meaningless labels on
  simulated images are still a real load, and the claim (inference
  alongside, P99.9 undisturbed) still holds. Meaningful recognition waits
  for real data
- **the adapter is lampas's responsibility and budget**: the tap contract is
  one form (polar, physical units, metadata); model-specific needs
  (resolution, resizing, normalization, reproducing training-time
  preprocessing) are absorbed by the adapter. A lampas-side scan conversion
  is a separate artifact from the display one (different objective:
  matching the model's input distribution vs looking right). On TT it
  lowers to a matmul against a precomputed sparse interpolation matrix
- run a dummy load (equivalent FLOPs, no model) in parallel for P99.9
  verification, so model porting never sits on the critical path

**Abstract core allocation so regions can be any number.** Adding a third
region later must not mean rewriting resource management.

**Tap specifications live in `docs/dataplane.md`.** The primary inference
input is T5 (post-envelope, polar). Do not make post-scan-conversion (T7)
the primary input — interpolation degrades information and ties input to
display resolution. Implement taps from the start.

### Two-card configuration

Inference on a separate card, linked by card-to-card Ethernet, is also
anticipated.

- Transfer: 1.3 MB/frame of B-mode × 60 fps = 80 MB/s → 0.08% of one
  QSFP-DD 800G port. Bandwidth is a non-issue
- Benefits: **failure isolation** (a hung inference cannot stop imaging),
  development isolation (Metalium vs TT-NN), verification/regulatory
  isolation, inference-only scaling

Card-to-card Ethernet maturity is established (Galaxy: 32 chips in
commercial operation; QuietBox: 4 cards). Two-card discovery is confirmed on
real hardware.

**The PoC card count for the current N=12 1D all-mode planning workload is
1.2689–1.6178 cards for Issue #100's combined-record new-default denominator**
(2 physical cards when rounded up). The earlier Issue #100 performance and PR
#101 correctness-only records remain superseded historical evidence. The Scope 5
range remains a planning
extrapolation, not a full-system or all-mode benchmark. Two cards remain a
failure-isolation planning option, while inference-only scaling remains an
additional benefit.

Abstract the output ring buffer so intra-card, card-to-card Ethernet, and
via-host transports are interchangeable.

---

## 14. Numerical precision

### Dataflow and required bits

```text
input           int16 (12 significant bits, TGC applied)
  ↓ front-end BPF (64 taps)     int32 accumulate → int16
IQ              int16 complex   ← L1-resident
  ↓ 4-tap interpolation + phase rotation   FP32 intermediate
  ↓ transmit compounding (9 transmits)     +3.2 bits
channel vector  FP32
  ↓ R = xxᴴ                     squaring doubles DR; FP32 mandatory
R               FP32
  ↓ Newton-Schulz (12 iter)     hybrid (measure)
weights         FP32
  ↓ apply                       BF16 acceptable
output
```

### L1-resident format: int16 complex

| Format | Size | Effective DR | Verdict |
|---|---|---|---|
| **int16 complex** | 4 B | 90 dB | **adopted.** Linear, so summation is exact |
| BF16 complex | 4 B | 8-bit mantissa = 48 dB | **insufficient against a 12-bit ADC** |
| FP16 complex | 4 B | 10-bit mantissa = 60 dB | barely viable |
| Block FP8 | 2 B | ~8 bits | halves capacity, but precision is risky |

**BF16 loses 4 bits against 12-bit ADC input.** When quantization crushes
the fine intensity variation of speckle, the texture turns unnatural — and
radiologists notice immediately.

Block FP8 would halve capacity, but **L1 already suffices; there is no
reason to gamble.**

### The golden is float32

The gap to BF16 is nearly four orders of magnitude — ample separation.
Three places keep float64:

- **geometry / delay tables**: one-time, so free. Removes "reference phase
  error" from the suspect list
- **spot-checks of MV inverses**: a few hundred pixels compared exactly.
  When a BF16 implementation misbehaves, "the reference is not the cause"
  is then immediate
- **ESBMV eigendecomposition**: float32 is marginal where eigenvalues
  cluster

**dtype is parameterized from the start.** The precision-vs-quality
degradation curve *is* PoC evidence. This is the part that is painful to
retrofit.

**Include TF32 (10-bit mantissa) in sweeps.** If Blackhole supports it,
"all iterations in TF32" may beat the BF16→FP32 hybrid on both speed and
accuracy for Newton-Schulz. Verify, measure.

---

## 15. Verification strategy

### Four layers and what each can prove

| Layer | Object | Proves | Cannot prove |
|---|---|---|---|
| L0 numerical equivalence | TT impl vs float32 reference | implementation correctness | image quality |
| L1 simulation | the algorithm | theoretical performance, truth comparison | real-machine behavior |
| L2 phantom | with real hardware | quantitative metrics, reproducibility | clinical usefulness |
| L3 in vivo | clinic | real aberration, operator acceptance | statistical superiority (case counts) |

**Do not conflate L0 and L1.** "MV runs on TT" is L0; "MV beats DAS" is L1;
"this machine improves" is L2+. Always state which layer a claim stands on.

### L0: numerical equivalence

Check **intermediate quantities, not images**. Eyeballing "looks similar"
makes later subtle mismatches untraceable.

Checkpoints:
1. front-end output (IQ) — relative error
2. post-delay channel vectors — relative error, phase error. **Both
   sides run the interpolation kernel §5 names**; a kernel difference is
   a contract difference, not a tolerance question (ADR-0007)
3. after transmit compounding
4. R — relative Frobenius-norm error
5. **MV weight vector — direction cosine, norm (mandatory)**
6. beamformer output (complex)
7. after envelope/log compression — dB difference

If 5 agrees, Newton-Schulz converged correctly, and any image difference is
downstream. Threshold: from the BF16 theoretical floor (relative 4e-3),
**within 1e-2 per stage**. Beyond that, suspect a bug.

**L0 is automated and lives in CI.** Checkpoints 1 and 2 exist as a
prototype (`enodia/spec/beamform/golden_compare.py`, #6): not yet TT against
reference — nothing runs on TT — but the IQ reference path against the RF
golden, stage by stage, with the reference quantity of each checkpoint
defined: for 1, the analytic signal of the RF times e^(−j2πf0·t),
band-limited by a brick-wall low-pass at fs/(2D) and read at the RF
positions the front end's samples stand for; for 2, the golden's own
delayed channel samples made complex (analytic signal delayed by the
golden's band-limited ideal delay at τ_i·fs, times e^(−j2πf0·t_p)), on the
lines through the scatterers, inside the aperture, with the phase error
energy-weighted. The report quotes the yardstick's own residual beside
every figure and flags a difference below it as not attributable (next
subsection). Measured on the provisional `linear-5mhz` profile; the record
is `docs/measurements/2026-08-23-host-iq-path-vs-golden.json` (ADR-0005):

| checkpoint | D=8 | D=4 |
|---|---|---|
| 1 front-end output vs ideal baseband — unquantized FIR / int16 record | 7.946 % / 7.946 %, 8.2° | 0.204 % / 0.204 %, 0.2° |
| 2 post-delay channel vectors, lines through the three scatterers | 21.1 / 21.1 / 19.9 %, 1.0 / 1.2 / 0.8° | 2.43 / 2.43 / 2.43 %, 0.20 / 0.22 / 0.20° |
| image, log envelope over pixels the golden puts above −40 dB | RMS 5.10 dB, max 20.8 dB | RMS 0.85 dB, max 5.6 dB |
| yardstick floor (golden's residual on this profile's record) | 0.0003 % | 0.0003 % |

The int16 record adds under 0.002 points to the FIR's own error at either
ratio; the 7.9 % at D=8 is the low-pass taking part of a band whose 3σ
reaches past fs'/2, and the 21 % at checkpoint 2 is that plus the four-tap
error §5's sweep puts at 14.0 %. Every figure is pinned by
`tests/test_golden_compare.py`; the axial-PSF consequence is in §5.

### L0 run against a port: enodia-c99

The gate was first run against a port on 2026-12-18. `enodia/c99` is a host
C99 implementation of the DAS chain written from §5, §7 and §14 rather than
from the reference's code — direct-form FIR at the decimated outputs, one
read index and four complex coefficients per (line, channel, depth) with
the rotation folded into the taps, a zero guard band for the boundary rule,
fixed work throughout — and `enodia/spec/l0` is the harness: the reference's
checkpoints, the metrics, the comparison. It is not a placement; it exists
so that L0 is something a port has been through. Checkpoints 4 and 5 are not
run: the reference has no R formation and no MV solver yet, so there is no
reference quantity to compare with. Checkpoint 3 is defined by the harness
as Σ_s weight·x over a line's slots, because `das_iq` sums channels inside
each slot and never holds it. Checkpoints 2 and 3 are compared on three
lines per frame: a whole frame of them is ~400 MB against a 3 MB image.
The harness and first-port scope are recorded in
[ADR-0025](adr/0025-l0-harness-and-c99-port.md).

Measured on the provisional `linear-5mhz` profile, three stimuli (the three
point scatterers, a speckle patch with one cyst, white RF), D ∈ {8, 4}, four
maps (identity, MLA 2, MLA 4, uniform compounding of 3); the record is
`docs/measurements/2026-12-18-l0-c99-pilot.json`. Relative error against the
float32 reference, worst case over the 24 conditions:

| checkpoint | from RF (cumulative) | from the reference's IQ (cumulative from there) |
|---|---|---|
| 1 front-end output | 1.0e-5 | — |
| 2 post-delay channel vectors | 1.1e-5 | 8.5e-8 |
| 3 after transmit compounding | 1.1e-5 | 1.0e-7 |
| 6 beamformer output | 1.0e-5 | 1.7e-7 |
| 7 envelope and log compression | 0.043 dB max, 1.5e-4 dB RMS | 9.9e-5 dB max |

**enodia-c99 passes.** The cumulative column is the int16 boundary: a
float32 FIR and the reference's float64 one round a few samples in a
million to different integers (checkpoint 1 is integer-valued, so the
second column has no entry for it), and everything downstream carries
that. The
same port on white RF 48 dB down reads 1.8e-4 at checkpoint 1, so the figure
is a function of signal level and "per stage" has to say which column it
means.

**What the gate lets through.** The port carries switches that inject one
porting error each, so the gate itself can be measured. Relative error at
checkpoint 2 (checkpoint 1 for the two front-end errors, the modulation
reference and the truncation), identity map:

| injected error | points / speckle, D=8 | points / speckle, D=4 | white RF, D=8 / D=4 | 1e-2 gate, checkpoints 1–6 |
|---|---|---|---|---|
| rotation sign flipped | 1.4 | 1.4 | 1.4 | refuses |
| band-pass modulation referenced to tap 0 | 0.39 | 0.39 | 0.39 | refuses |
| half-sample `rf_offset` ignored | 0.069–0.070 | 0.081–0.082 | 0.095 / 0.20 | refuses |
| Catmull-Rom instead of the Lagrange cubic | 0.029–0.030 | **0.0091** | 0.051 / 0.054 | **stimulus-dependent** |
| int16 by truncation, not round-half-even | 3.4e-4–3.6e-4 | 3.2e-4–3.3e-4 | 6.5e-4 / 4.4e-4 | passes |
| delay geometry in float32 | 4.6e-5–5.8e-5 | 4.6e-5–5.9e-5 | 7.5e-5 / 8.5e-5 | passes |
| fractional-delay table at 6 bits of μ | 5.1e-3 | 2.9e-3–3.0e-3 | 6.9e-3 / 7.2e-3 | passes |

A wrong kernel at D=4 passes checkpoints 1–6 on echo-like stimuli. ADR-0007
says no tolerance absorbs a kernel difference; at this ratio the 1e-2
tolerance does, and white RF — which fills the decimated band — is what
makes the difference a refusal again. The uncentered modulation is a 39 %
error on every IQ sample and 0.02–0.08 dB at the worst pixel of the point
and speckle images, which is this section's first sentence measured.

**A bfloat16 data path** (every value of the delay, compounding and
beamforming stages rounded to bfloat16 — not a design option, §14) reads
3.8e-3–4.2e-3 at checkpoint 2, the floor the tolerance was derived from, and
6.3e-3–7.7e-3 at checkpoint 6: the error grows through the channel sum. With
the wrong kernel as well it reads 9.9e-3–1.0e-2 at D=4 on points and speckle
and still passes checkpoints 1–6.
At that arithmetic class the norm cannot separate rounding from a contract
difference.

**Checkpoint 7 has no figure in this section**, and the measurement says a
maximum over pixels is not one: the bfloat16 path that passes 1–6 differs by
1.0–3.3 dB at its worst pixel and 0.014–0.13 dB RMS. The harness's
`DB_TOLERANCE` (0.086 dB, 1e-2 as a ratio) is a placeholder.

These are recorded as open items (`docs/open-issues.md`), not decided here.

### The yardstick's own floor

The RF-domain ideal-delay DAS is not an L0 party — it is the yardstick that
measures how much the IQ + 4-tap path costs (CLAUDE.md, absolute rules) —
and a yardstick's own error has to sit well below what it measures. Its
fractional delays are taken by **band-limited upsampling by 8, then the
Lagrange cubic of §5** (`enodia/spec/beamform/rf_delay.py`): the record is
zero-padded by 256 samples at each end, upsampled through the real FFT
(spectrum zero-stuffed to 8×, Nyquist bin halved, inverse-transformed and
scaled by 8), and read at 8·t by the same kernel, coordinate convention and
zero-extension the IQ side uses. MVP-1 used 2-tap linear interpolation on
the RF, which is what #25 replaced.

**How its error is measured** — a frozen, discrete-time oracle
(`enodia/spec/beamform/rf_delay_sweep.py`), so the figure cannot drift with
the machine or the session. It has a name, **`rf-oracle-frozen-0p7`**: for
each carrier in {5, 13} MHz, the record is 256 samples at 40 MHz of the
simulator's own pulse at 0.7 fractional bandwidth (full width at half
amplitude, §4's convention — the 0.7 is the record's own constant, not read
from a profile), and the ideal delay of that finite sampled record is its
zero-extended sinc reconstruction, evaluated at t = n − μ over every sample
and 201 fractions. The record is historical synthetic evidence: it is not a
probe profile, its 13 MHz half in particular is not the 13 MHz profile #10
will create, and it is never relabelled as one — even though `linear-5mhz`
currently carries the same 0.7 and its 5 MHz record is therefore
numerically identical to this one. What a *profile* implies is a separate
output, below. The residual is

```text
100 × sqrt( Σ (candidate − ideal)² / Σ ideal² )   [%]
```

with both sums over all 256 samples and all 201 fractions. It measures
interpolation of the same sampled record #6 consumes; it says nothing about
pre-ADC fidelity or AFE aliasing (§4).

**The acceptance limit was set at one tenth of the IQ error being
measured, as §5 stated it when the benchmark was frozen** (#25) — 1.082 % at
5 MHz and 0.791 % at 13 MHz, from 10.82 % at the former 1.5 MHz edge and
7.91 % at a 6 dB rounding of the level. The limits are frozen with the
record and were not re-derived when #46 moved §5's figures to the
profile-derived 14.00 % and the exact-level 7.88 %: the 5 MHz limit is now
stricter than a tenth of what is measured, and the 13 MHz one is 0.003
points looser than a tenth of the envelope figure — both far above the
production residuals. Every *residual* below is pinned by
`tests/test_rf_golden_interp.py`, to the digit shown; the runtimes and
memory are measurements of one host and are not.

| method | 5 MHz | 13 MHz | s / frame | peak MiB / event |
|---|---|---|---|---|
| 2-tap linear (MVP-1) | 6.216 % | 38.707 % | 0.4 | 10 |
| Lagrange cubic, direct | 0.961 % | 28.560 % | 3.5 | 43 |
| Lagrange 8-point | 0.047 % | 20.586 % | 15 | 6 † |
| Lagrange 16-point | 0.000 % | 15.094 % | 58 | 6 † |
| Kaiser (β=8) sinc, 16 taps | 0.004 % | 11.463 % | 41 | 8 † |
| Kaiser (β=8) sinc, 32 taps | 0.003 % | 7.421 % | 82 | 13 † |
| rectangular sinc, 256 taps | 0.200 % | 0.242 % | 271 | 30 † |
| polyphase ×4 (Kaiser β=4, 640 taps/phase) + cubic | 0.004 % | 0.361 % | 93 | 78 |
| **FFT ×8, pad 256, + cubic (production)** | **0.000 %** | **0.099 %** | **8** | **86** |
| *least-squares bound, 4 taps on the contiguous support {−1,0,1,2}* | *0.186 %* | *16.472 %* | | |
| *least-squares bound, 4 taps on {−2,0,1,3} — best of the 3060 supports drawn from offsets −8 … +9* | *0.641 %* | *13.041 %* | | |
| acceptance limit | 1.082 % | 0.791 % | | |

Both cost columns are measured on **one transmit event** of the 5 MHz demo
(128 channels × 3373 samples in, 128 × 3012 positions out) on the
development host: the runtime is that event's, multiplied by the frame's
128 events; the memory is that event's peak, not normalized. Reported
rather than pinned, and the timing varies by about half between runs.
† These candidates are evaluated a channel at a time, which is why their
peak is small — vectorized over the stack, a 256-tap gather would hold
about 800 MiB.

**What the table says.** At 5 MHz the Lagrange cubic alone would do. At
13 MHz **no evaluated kernel of 32 taps or fewer reaches the limit**: the
record has −14 dB of energy at Nyquist, and a kernel of modest support has
a transition band below Nyquist that the signal occupies. Lagrange to 16
points and Kaiser-windowed sinc to 32 taps miss by an order of magnitude.
Four taps cannot be rescued by choosing them better: the least-squares fit
of four taps to the oracle itself — the best any kernel *on that support*
could do on this record — misses by twenty times on the contiguous support
every four-tap interpolator here uses, and by sixteen times on the best of
the 3060 four-tap supports drawn from the 18 offsets −8 … +9 around the
target — the same one-sided span the Lagrange nodes use (reviewed and
searched: {−2, 0, 1, 3}, 13.0 %). Nothing is claimed about supports that
reach outside −8 … +9. A finite kernel *does* reach the limit —
the 256-tap rectangular sinc, at 0.242 % — at 64 times the taps of a cubic
per sample. So the alternatives are a long
kernel, or upsampling once per record and reading it with a short one.
Among the costed methods that reach the limit, FFT upsampling is the
**fastest by measured frame time**, by an order of magnitude; it is not the
lightest — at 86 MiB per event it uses the most memory of them — and its
residual is set by the zero padding: with none, 0.972 % at 13 MHz — over
that carrier's 0.791 % limit (and under the separate 5 MHz one).

**Limit and floor are different numbers.** The acceptance limit — 1.082 %
and 0.791 % — is the upper bound the yardstick's own error must stay under
to be a yardstick. The **observed residual** of the production operator,
0.0003 % at 5 MHz and 0.0992 % at 13 MHz, is the *floor* of a comparison —
and the floor is a limit on **attribution, not on detection**. A comparison
against the golden observes any difference numerically, however small; what
it cannot do is tell a difference smaller than the yardstick's own residual
apart from that residual. So such a difference is not, by itself, evidence
of error or of improvement relative to the ideal — the golden itself sits
that far from the ideal, in a direction the comparison does not know.
`golden_compare` prints the floor beside its figures and marks any figure
below it "not attributable", so the rule is applied by the tool rather
than remembered by the reader (#6).

**Profile reconciliation — beside the frozen oracle, never in its place.**
The frozen figures above do not move. What a named profile implies is a
separate output (`enodia/spec/beamform/profile_reconciliation.py`,
`tests/test_profile_reconciliation.py`): for the profile and a decimation
ratio it records the profile name, status and source, carrier, bandwidth
fraction and one-sided edge, spectral level and width convention, the
revision that produced it, the profile-specific IQ-side result — the
Lagrange cubic's band-edge and pulse-weighted error at the profile's edge,
from §5's sweep — and the golden operator's residual on a record built from
the profile, with whether that record is numerically the frozen one. For
`linear-5mhz` (provisional, no source) at 5 MHz it reads: 8.25° / 36.58 %
at the edge and **14.00 %** pulse-weighted at D=8, 0.29° / 3.10 % and
**2.39 %** at D=4; RF golden residual 0.0003 %, the record being the frozen
5 MHz one to the bit. The IQ figure is what changed against what §5 said
before #46 — the former 1.5 MHz edge was inconsistent with that pulse — not
the RF record or its residual. **#10 is the trigger for the 13 MHz
reconciliation**: when it supplies a profile under §4's definition, the same
output is produced for it and reported beside the frozen 13 MHz figure. A
change to a profile's value or provenance reruns its reconciliation and
whatever consumed it; #6 consumes `linear-5mhz` on those terms.

### The simulator's role

Real data comes later, so the simulator owes **formal accuracy, not
acoustic fidelity**.

| | Importance |
|---|---|
| data format (256 ch × 40 MHz × 12 bit, transmit sequencing) | highest |
| data volume and rate (20 GB/s) | highest |
| geometric accuracy (MLA placement, transmit focus) | high |
| TGC, quantization, element dropout | medium |
| acoustic fidelity (finite element size, near field) | **low** |

**Neither Field II nor k-Wave is needed.** A home-built analytic simulator
suffices.

Reasons:
- no MATLAB environment. Field II is MATLAB mex binaries that do not run on
  Octave; personal MATLAB licenses exclude commercial use
- what Field II uniquely provides is the finite-element-size spatial impulse
  response. A 13 MHz linear probe (0.1 mm pitch, 0.12 mm wavelength, 3 cm
  depth) is far from its elements; the sinc approximation error is small
- the requirements that matter here (TGC discontinuities, element dropout,
  MLA, 12-bit quantization) are implementation-side effects Field II does
  not model
- maintaining two languages and environments would reliably slow the sweeps

### Pulse evaluation support (Issue #165)

The simulator defaults to evaluating each contribution only on samples within
**±5.5σ** of its per-channel arrival, where σ is the Gaussian envelope's
standard deviation from the profile bandwidth (§4). `pulse_support_sigmas=None`
retains the full-record reference. Windows are clipped at the record edges;
the work buffer width depends only on k, σ and fs, not signal amplitude. The
pulse formula, transmit models, every-contribution summation (silent elements
included), and single frame-wide int16 scale are unchanged.

The [board-free sweep](measurements/issue165-pulse-support/2026-11-02/README.md)
selected 5.5 as the fastest measured candidate meeting the `1e-6` maximum
peak-relative float64 frame-error bound over the existing one-point and golden
sets and a seeded 200-scatterer field, using all 128 events of the provisional
`linear-5mhz` profile. Its worst relative error was **2.53123053e-7**; k=5
failed at **1.64067241e-6**. On the 200-scatterer field, simulation before
int16 scaling took **174.124856 s** with `None` and **4.943297 s** at the
selected default (**0.870624** vs **0.024716 s/scatterer**, about 35×).
These are CPU simulation timings, not full-pipeline or board throughput;
`uptime` load averages accompany each timed frame in the JSON. Numeric support
is a measured approximation, not a universal error guarantee for arbitrary
scatterer cancellation or other profiles.

**When Field II becomes necessary:** the home-built PSF looks suspect, an
external publication is planned, or the battleground moves to low
frequencies / near field. Buy the license then.

As complements: run k-Wave-python on one or two conditions to bound
finite-element-size effects; public datasets (PICMUS, CUBDL) provide
third-party confirmation of the DAS implementation.

### Metrics

- **No CNR; gCNR.** CNR improves spuriously under nonlinear dynamic-range
  manipulation — a good share of "SOTA" claims in the literature step on
  this rake
- **Never argue resolution from FWHM alone.** MV narrows the mainlobe while
  sometimes raising sidelobes; check **width at −40 dB** too
- **Speckle SNR** (mean/std; Rayleigh = 1.91) for texture preservation
- **Contrast resolution** (detectability of small hypoechoic structures) is
  independent of the above

Metrics improving while the image looks wrong is a normal occurrence.
**The final judge is a radiologist's eye.**

### Phantoms

| Phantom | Purpose |
|---|---|
| point-scatterer array (5 mm axial spacing, 3 lateral) | resolution; compounding shows most clearly |
| anechoic cysts (2/4/8 mm, at several depths) | contrast; gCNR |
| uniform speckle region | texture preservation; test against Rayleigh |
| aberrating layer (fat-layer model, variable thickness/speed) | Layer-1 effect |
| **high-echo structures (needles, calcifications)** | **where MV fails hardest. Mandatory** |
| flow phantom (moving point clouds, constant-velocity region) | color velocity-bias verification (§7) |

The Track A CPU phantom generators place speckle backgrounds in the
rectangular region x = [−15, +15] mm, z = [10, 50] mm, inside the profile's
imaging region. Density is 10 scatterers per resolution cell by default; the
candidate count is `ceil(density × background-region area / resolution-cell
area)`, before cyst-interior candidates are removed. The uniform-speckle SNR
ROI uses x = [−10, +10] mm and z = [15, 45] mm, leaving 5 mm margins to the
background bounds. Cyst gCNR uses pixels within 0.75r and in the 1.25r–1.75r
annulus; point-target widths use profiles through a locally searched peak.
The CPU record preflight times sequential full-pipeline pilots with exactly
500 and 2,000 scatterers, fits `t(n) = a + b·n`, and estimates each case with
`max(0, a) + max(0, b)·n`; non-positive slopes block the production run. The
preflight record carries both pilot observations and its estimated workload.
The [Issue #14 CPU record](measurements/issue14-phantom-metrics/2026-11-03/README.md)
reports linear-envelope speckle SNR 1.83751, finite lateral FWHM for all 21
point targets, and 8 mm cyst gCNR 0.999076 and 0.978708 at the two recorded
depths. These are the recorded sanity observations, not final acceptance
thresholds or a beamformer performance comparison.

### Element dropout and variation

Real probes run with a few percent of elements dead. **MV is especially
fragile to dropout** (the covariance estimate breaks).

**Channel-health detection and exclusion are designed in from the start.**
Detect anomalies from no-signal-interval noise floors and neighbor
correlation, then **zero the receive apodization mask + excise the
rows/columns from R** (§6). Compute cost is negligible; retrofitting is
awkward.

---

## 16. Considered and rejected

A record, so the same debates are not repeated.

| Considered | Rejected because |
|---|---|
| Cholesky for MV | sequential dependencies idle the matrix engine |
| CG on `Rw = a` | arithmetic intensity ~1; 1/25 the FLOPs but slower |
| beamforming on raw RF | does not fit L1; DRAM-bandwidth-bound |
| BF16 L1 residency | 8-bit mantissa insufficient for 12-bit ADC |
| Block FP8 L1 residency | L1 already suffices; risk buys nothing |
| phase rotation alone for fractional delay | ~50° band-edge error |
| 2-tap linear interpolation | insufficient at 1.92× oversampling |
| Keys / Catmull-Rom 4-tap (a=−1/2) | magnitude flatness equal to Lagrange, phase error equal to linear (§5) |
| Keys 4-tap with a < −1/2 | wins the band edge by pre-emphasis; its error also tends toward zero as the pulse narrows, but more slowly than Lagrange (§5) |
| least-squares 4-tap fractional delay | a table per pass-band, not a formula two ports can check against each other (§5) |
| local sound-speed map (Layer-1 (b)) | breaks translation invariance (role-bound); gather-bound (placement-bound). Re-hearing gated by #44 (§8) |
| full MV on 2D probes | two orders of magnitude short |
| synthetic transmit aperture (STA, Stage 3) | single-element transmit SNR; deep field collapses |
| gather-style compounding | 340 GB/s DRAM traffic; collides with MV |
| Field II / MUST | no MATLAB; does not cover the actual requirements |
| k-Wave as the main tool | full-wave is overkill for a phase-screen model |
| bit compression | bandwidth is ample; lossy taints covariance |
| CNR as a metric | improves spuriously under nonlinear processing |
| **considering a 2D 16×16 = 256-element array** | not a real configuration; commercial 2D is μBF 4096→256 ch |
| enodia interpreting FPGA-facing data directly | one more reverse-converter; illusory guarantees; couples enodia to FPGA revisions. Demoted to a test-only verifier (§19) |
| control software computing contribution maps | exporting receive-side internals widens L0 verification into the control software. enodia derives its own (§19) |
| discretizing depth/focus (precomputed configs) | combinatorial explosion; conflicts with continuous knobs. Solved by the fast re-derivation path (§19) |
| unifying enodia→diaplous under tap | the processing systems need losslessness (slow-time completeness), contradicting tap. Split into stream/tap (§0) |

---

## 17. Unresolved (settled by measurement or investigation)

### Parameters decided by measurement

- **how much of the measured gap a hand-written kernel recovers.** Issue
  #65 measured stock explicit configurations rather than only the default.
  Broad shapes benefit: front-end FIR width 32 rises from 1.307% to 4.605%
  in L1, and beamspace reaches 2.167% or 2.208% with explicit configs. For
  Newton-Schulz, no explicit config beats the best default where default L1
  succeeds; DRAM-only reuse gains 7.7%, 10.0%, and about 35% on the large
  L=16, L=32, and L=64 batches, but tops out at 0.128%. The stock inverse
  denominator remains 3.024% (L=64, batch 1024, default L1; a stored
  `achieved_tflops` fastest-launch value, not p50). Issue #63's hand-written
  anchors are 51.92 TFLOPS / 15.6% at L=32 and 10.77 TFLOPS /
  3.24% at packed L=16; these are stored `achieved_tflops` fastest-launch
  values, not p50. The measured result therefore lies between 3.2% and 30%
  and does not establish the 30% efficiency target. The two toolchains agree
  on the decision-driving rows without a universal claim: square BF16 is
  58.687% versus 58.410% (stored `achieved_tflops` fastest-launch values, not
  p50), NS L=32 batch 8192 L1 is 3.026% versus 2.992% (stored
  `achieved_tflops` fastest-launch values, not p50),
  and small beamspace p4096 defaults differ by up to 0.872 percentage points.
  Both current records fail the August L=64 batch 8192 BF16 L1 row with
  allocator OOM because the current harness explicitly places output in L1,
  whereas the August harness left output at the operation default. The exact
  records are
  `docs/measurements/2026-09-20-p150a-stock-matmul-config-sweep-ttnn-0.75.0.json`
  and `docs/measurements/2026-09-20-p150a-stock-matmul-default-ttnn-0.70.1.json`;
  the historical row is in
  `docs/measurements/2026-08-14-p150a-effective-efficiency.json`. The 40%
  basis used by the generic card counts is the target that gap has to reach;
  Scope 5's historical N=8 ~2-card 1D estimate used the measured 15.6%
  fastest-launch efficiency; Issue #100's corrected current N=12 denominator
  is the combined-record new-default L=32/batch=8,192 p50 of 78.810716 TFLOPS/card,
  yielding 1.2689–1.6178 cards (2 physical cards when rounded up). The earlier
  Issue #100 performance and PR #101 correctness-only records remain superseded.
- Newton-Schulz remaining precision-split questions (TF32/FP32), iteration
  count, and choice of the initial value X₀; the R-format choice is settled
  above, subject to its explicit reopen conditions
- beamspace basis design and dimension
- compounding window width, apodization, truncation count
- decimation ratio and interpolation tap count — **measured at 5 MHz** (#6,
  §5): D=8 broadens the axial PSF by ~40 % at −6 dB and costs 21 % at
  checkpoint 2 on the provisional profile, D=4 by 4 % and 2.4 %. What stays
  open: whether D=8's width is acceptable for the product (a Layer-2 /
  image-quality judgement, L1–L2), the same measurement on a sourced
  bandwidth and on the 13 MHz profile (#10), and the tap count, which the
  sweep bounds but the PSF does not separate from the front-end low-pass
- diagonal loading (2D may need more than 1D, μBF grating lobes)
- core allocation (front end / beamforming / inference)
- group-batch size and boundary artifacts
- aberration-estimation update rate and smoothing extent

### Issue #63 Scope 5 conclusions

The measured conclusions are deliberately bounded to the batch-8192 records.
First, the historical L=32 stored `achieved_tflops` value is 51.92 TFLOPS
(15.6%, 5.7x the same-run stock best) at fastest launch, not p50; it is
materially above stock but below the 30% efficiency target. For the historical
eight-iteration path, applying that measured L=32 workload efficiency to the
~100 TFLOPS 1D all-mode estimate therefore gave about 2 cards in that
historical N=8 scenario; Issue #100's current N=12 denominator is now the
combined-record new-default L=32/batch=8,192 p50 of 78.810716 TFLOPS/card,
mapping the bounded range to 1.2689–1.6178 cards (2 physical cards when rounded
up). The earlier Issue #100 performance and PR #101 correctness-only records are
superseded historical evidence. Both are extrapolations, not full-system or
all-mode benchmarks. Second,
packed L=16 reaches 10.77 TFLOPS (3.24%, 14.5x stock) at fastest launch, not
p50, and is faster in wall-clock than L=32 only as a cost/operation-volume
comparison for the diagonal fallback, because it uses fewer logical dimensions
and less work. It is not a beamspace-dimension reduction versus an MV
image-quality comparison, so the stock-only dimension ordering must not drive
beamspace planning. Third, fixed handoff/queue overhead is the leading
measured explanation; math, unpack, and reader were not established as causal
bottlenecks. The steady counter record explicitly says no unique bottleneck is
established because RISC windows overlap and compute retains unclassified
cycles. The optimization, unpack, and matrix-block records correlate small
math/unpack changes and a block-4 gain with the handoff/queue interpretation,
but correlation is not proof.

The exact L=32 headline is the `block4_all_l1` row in
`docs/measurements/2026-10-01-p150a-newton-schulz-l32-b8192-per-input-memory-catalog-1000.json`;
its current/history context is
`docs/measurements/2026-10-01-p150a-newton-schulz-l32-b8192-block4-l1-history-catalog-1000.json`.
The L=16 headline is the `custom_block4` row in
`docs/measurements/2026-10-02-p150a-newton-schulz-l16-b8192-diagonal-catalog-1000.json`.
Bottleneck evidence is in
`docs/measurements/2026-09-30-p150a-newton-schulz-profile-breakdown-cycle-counter-steady.json`,
`docs/measurements/2026-09-30-p150a-newton-schulz-l32-b8192-optimization-catalog-1000.json`,
`docs/measurements/2026-10-01-p150a-newton-schulz-l32-b8192-unpack-diagnostic-catalog-1000.json`,
and `docs/measurements/2026-10-01-p150a-newton-schulz-l32-b8192-matrix-block-catalog-1000.json`.
The L=64 capacity table is host-only and reproducible with
`python3 tools/newton_schulz_l64_capacity.py`; it does not add L=64 dispatch.

### Issue #85 Stage 2 timing and BF16 evidence

The Stage 2 board record
`docs/measurements/2026-10-04-p150a-newton-schulz-stage2-pr90-current-head.json`
was measured with harness commit `ce8bb30`, and device tests were run at
commit `0d786b0`, as recorded in the measurement record. It supersedes the two
earlier 2026-10-04 BF16 diagnostics. It measures the
selected twelve-iteration kernel with BF16-rounded `R`, not an image-quality
result. L=32 reaches **58.1 TFLOPS** at a **0.888 ms** p50 launch time, and
packed L=16 reaches **12.5 TFLOPS** at **0.516 ms** p50, with 1,000 launches
per case. Against the corresponding eight-iteration records, the L=32 launch
time is about **1.33×**; the L=16 comparison is about **1.28×**. The same
record reports 1,031/1,031 selected board-gated tests passing at commit
`0d786b0`. The diff from `ce8bb30` to `0d786b0` contains only the
measurement-record update and no kernel or valid numerical-path changes. The
measured TT kernel and benchmark numerical paths are unchanged. Commit
`0debbe2` aligned the spec defaults (X0 and iteration count) with ADR-0012.
These are measured dispatch timings, not the theoretical planning multipliers
above, and they do not establish M5 image quality. A separate source-evidence
supplement corroborates the physical board provenance for the two predecessor
diagnostics:
`docs/measurements/2026-10-04-p150a-newton-schulz-stage2-bf16-provenance-supplement.json`.

The same record separates input representation from solver error: at κ=100,
BF16 rounding of `R` moves the inverse by about 2.03e-2 and the MV direction by
2.52e-4 against the unrounded truth, while the kernel is about 3.67e-3 from the
BF16-`R` reference. The historical Issue #88 source beam-pattern result in
`docs/measurements/2026-10-08-p150a-newton-schulz-issue88-fp32-r-convergence-rerun.json`
and its prior derived summary remain unchanged, but their beam values are
invalid: `_weight` used `einsum("j,bi->b", ...)`, summing independent steering
and weight vectors rather than computing `aᴴPa`. For the equal-spaced
half-wavelength 16/32-element array, the steering-vector sum approaches zero
at ±30°, making that mistaken denominator singular and producing huge
phase-sensitive response errors. The corrected contraction is
`einsum("j,bj->b", ...)`, and output labels phase-sensitive complex response
separately from best-complex-scalar phase-aligned complex response, magnitude
response, and normalized dB/floored pattern metrics. The source audit of the
separate real/imaginary planes, complex multiply signs, L=16 packing/unpacking,
downloads, and complex reconstruction found no conjugation or transpose defect.

The final runner retake is
`docs/measurements/2026-10-10-p150a-newton-schulz-issue88-fp32-r-final-runner-retake.json`,
with authoritative derived companion
`docs/measurements/2026-10-10-p150a-newton-schulz-issue88-fp32-r-final-runner-retake-summary.json`
and same-stem power companion
`docs/measurements/2026-10-10-p150a-newton-schulz-issue88-fp32-r-final-runner-retake-power.csv`.
The summary names and hashes the byte-preserved primary, inherits its ADR-0005
provenance, and mechanically derives matched-placement inverse, MV, all four
beam, P50 TFLOPS, latency, and L1 differences. The primary supersedes the
immutable 2026-10-09 retake JSON, summary JSON, L1-accounting JSON, and
companion CSV because it carries the complete L1 ledger and final evidence;
none of those historical artifacts is rewritten. It retains every measured
inverse and compares all four beam diagnostics, MV weight direction, and
inverse error against one common true inverse of the original FP32 `R`; the dB
pattern uses the explicit -120 dB amplitude floor. The historical conclusion
that FP32-`R` worsens beam-pattern error is withdrawn and replaced by this
corrected device evidence. The evidence is part of the owner decision recorded
in the Newton-Schulz section above; it does not yet provide a golden-path gCNR
image-quality result. The final record's immutable power snapshot records its
SHA-256, sample count, and end-coverage definition.

### Investigation items

- ERISC custom-firmware development procedure; presence of a newer
  fabric-based EDM
- `run_routing()` firing conditions and jitter impact
- card-to-card latency/jitter measurement
- Tensix dest-register accumulation precision and read-out behavior
- AFE anti-aliasing behavior (is everything above 20 MHz gone at 13 MHz?)
- actual TGC behavior of the target front end (discontinuities, gain-step
  granularity). **With MLA the depth-TGC correspondence shifts per
  scanline, which can create inconsistencies under compounding**

### Unsettled specifications

- concrete clinical use for organ recognition (needs external input; sets
  model scale and latency requirements)
- exact target-probe list (placeholder set in use — linear 13/7.5/5 MHz,
  convex 3.5 MHz, sector 2.5 MHz, post-μBF 2D 256 ch; kinds and bands are
  right, exact element counts/pitches swap in later as profile data)
- concrete design of each diaplous stage (Doppler estimation, persistence…)
- where the measurement package (distance/area/flow) lives (diaplous or UI;
  ties into §11 "quantitative = DAS" — if diaplous, accuracy verification
  is hekatus's burden too)
- memory-pool mechanism details and its ecosystem address (§20)
- stream-bandwidth/budget recomputation at shear-wave adoption (§11.5)
- IP-landscape review at the productization gate

### Settled (record)

- MLA {2, 4} fixed; 8 is the color experiment slot (§7)
- depth/focus changes assume continuous knobs, with coalescing (§19)
- elastography: strain first (§11.5)

---

## 18. First tranche of work

> **Note (2026-08): the order of work is managed in GitHub issues and
> milestones, not in this section.** This section remains the record of the
> work inventory and its rationale. The two-track distinction and the
> warning against deferring Track B remain in force.

### Two tracks

Phase 1 runs two tracks in parallel.

**Track A: host-side reference implementation** (items 1–7 below)

**Track B: the TT spike.** The smallest TT implementation, with no
beamforming:
- a resident kernel fed synthetic data (format and rate identical to spec)
- ring-buffer decoupling between stages
- card-side cycle-counter timestamps and histogram collection
- determining the current EDM recommendation (deprecated vs fabric)
- measured effective efficiency on plain matmul workloads (testing the
  40% assumption)

**Why Track B must not wait**: the PoC's core claims (P99.9, resident
kernels, determinism) are all TT-side properties that no amount of host
polishing verifies. Leaving the riskiest, claim-critical part for last is a
structural mistake. With Track B done, the "claim-proving instrument"
exists from the start.

### Included (Track A)

1. **probe profiles / geometry** — 1D linear 5 MHz and 13 MHz, polar grid
2. **transmit-config description and contribution maps** — configs in the
   physical-quantity schema (§19, owned by hekatus), transmit-event
   sequences, MLA, derived contribution maps. The simulator is the schema's
   first consumer
3. **simulator** — point scatterers, element directivity, attenuation,
   aberration injection, TGC, 12-bit quantization, element dropout. Output:
   40 MHz raw RF int16
4. **front end** — complex BPF + decimation. Output: int16 complex
5. **beamforming (through DAS)** — delay abstraction, phase-screen hook,
   4-tap interpolation + phase rotation, transmit compounding,
   channel-health checking
6. **imaging and evaluation** — envelope, log compression, scan conversion,
   gCNR, FWHM, speckle SNR
7. **phantoms** — six kinds (point scatterers, anechoic cysts, uniform
   speckle, aberrating layer, high-echo structures, **flow phantom** for
   the 8-MLA color velocity-bias verification)

### Excluded (later tranches)

- R formation and adaptive beamformers (CF / DMAS / SLSC / beamspace MV)
- aberration estimation algorithms (injection and correction hooks only)
- color Doppler (the slow-time axis is reserved; processing unimplemented)
- TT implementation, Ethernet receive, core allocation
- inference integration

### Order of work

**Write 1–3 first and confirm the raw RF comes out as intended** before
4–7. If the simulator is wrong, everything after it is meaningless.

### Details settled at implementation time

- **the transmit beam model — settled by #9 (ADR-0011)**. The
  virtual-source approximation is the default, with aperture superposition
  switchable, as this section already directed. What #9 added is the blend
  the singularity requires and the yardstick its width is chosen against:
    - `sign(z_s − z_v)` becomes `sin(π u / 2h)` inside `|u| < h` and stays
      `sign(u)` outside, so the transition is C¹ across the focus and across
      both seams while the delay field elsewhere is unchanged **bit for
      bit**. A global smooth sign such as `tanh` would perturb every depth
      to repair one defect at the focus
    - the half-width is `2.0 · λ · F#²`, the depth-of-field scale, so it
      travels between profiles. The factor is **selected by measurement**
      (`enodia.spec.sim.blend_sweep`), which minimises the worst
      arrival-time shape error against aperture superposition over the focal
      region: 1.33 periods against 4.02 unblended, with the minimum interior
      to the swept range. The sweep reports the intrinsic arrival spread
      beside it (0.44 periods) as a diagnostic of how far the field is from
      a single arrival — not as a bound, since a single arrival placed at
      the centroid has zero centroid error at any spread
    - aperture superposition is the reference the blend is measured against,
      not the processing default — the arrangement §5's RF-domain golden path
      already uses. It is also the only consumer that synthesizes a field
      from the per-element firing delays and apodization §19's schema carries
    - the ingress binds the two models to the same **focus**, not the same
      aperture: the virtual-source amplitude is a Gaussian set by the
      profile's F-number about the beam axis and reads no apodization. So
      that model states its domain — the profile's own focused aperture on an
      axis through the virtual source — and refuses an event outside it,
      naming superposition as the model that reads what was described
    - away from the focus the two agree to within 0.3 periods of `f0`
      beyond it (`z ≥ 1.5 z_f`, up to two beam widths off axis) and within
      1.4 periods before it (`z ≥ 0.25 z_f`), the near field being where a
      converging wavefront least resembles a point source's
    - the discontinuity was invisible to the suite that existed, because
      every simulator test placed its scatterer at its profile's focal depth,
      where `sign(0)` is zero and the blended and unblended models agree
- the contribution-map weight function (how the transmit-beam amplitude
  profile enters) — **unblocked by #9, still open**: the beam model it
  needed now exists, ADR-0010 records what stops holding once a map's
  weights are not uniform, and choosing the function is its own decision
- spatial correlation of injected aberration (**give it a correlation
  length**; real fat layers are not white)

---

## 19. enodia's external API contract

enodia does not decide transmit/receive sequences. Control software on the
host PC owns the transmit master data; enodia is a **subordinate system**
that receives the description through an API and configures receive-side
computation from it.

### Input is a physical-quantity schema (owned by hekatus)

The transmit description enodia receives is defined in the **vocabulary of
physical fact**: element coordinates, virtual-source positions [mm], firing
delays [ns], apodization values, transmit-type tags. No FPGA-internal
representations (clock counts, register values). hekatus owns the schema.

**enodia does not interpret FPGA-facing data (considered, rejected).**
Recovering physical quantities from FPGA execution data means writing one
more reverse converter — the converter count does not drop, FPGA revisions
would break enodia, and a second specification would muddy L0 verification.

### The transmit-config scheme

The machine holds a **finite set of transmit configurations**; control
software announces a selected ID. **Depth and focus are in-config
parameters** (continuously variable — knobs are turned continuously).

```text
setup:            description of the config set (physical-quantity schema)
runtime (heavy):  config selection ID    → switch to precomputed derivatives
runtime (light):  in-config parameter change → fast re-derivation, applied within N frames
runtime (cont.):  ROI/gain etc. (independent of derivatives) → frame-tagged application point
readback:         health, statistics, (future) self-diagnosis
```

**Each transmit configuration references exactly one probe profile**, by
`probe_profile_id` (`ProbeProfile.name`, §4), at setup. The runtime config
ID therefore selects the profile transitively — the profile is part of the
table set the config ID names (docs/dataplane.md) — and **no bandwidth
number travels in the transmit description or the frame header**: the
effective two-way bandwidth and its provenance live in the profile and
nowhere else (§4, ADR-0008). Reference: `TransmitDescription` and
`TransmitConfig` in `enodia/spec/sequence/__init__.py`.

### Ingress: what enodia accepts (ADR-0009)

The description and the accepted configuration are **two types**.
`TransmitDescription` is the external form, in the units above —
millimetres, nanoseconds, dimensionless apodization, a transmit-type tag
that is an open set of strings. `accept(description, profile)` returns
`TransmitConfig` in SI units, and nothing downstream reads the external
form.

**The description carries no derivative.** In particular it does not say
which output line an event forms: maps are enodia's (below). The accepted
event's `line_index` is derived, and is the identity while the contribution
map is the identity.

**Canonical geometry wins.** The description transports element coordinates
and the probe profile already holds them (§4). They are compared, and then
the transported numbers are dropped: every **geometry-dependent** derivative
— delay tables, phase-rotation coefficients, aperture weights — is computed
from `ProbeProfile.element_x()`, so a port and this reference implementation
compute from one geometry and L0 compares like with like (ADR-0007's
principle). The comparison cannot be equality — converting `linear-5mhz`'s
coordinates to millimetres and back moves 6 of 128 of them, by at most
8.673617379884035e-19 m — so the tolerance is **4 units in the last place of
the aperture half-width**, 1.4e-17 m on that profile: thirteen orders below
one element pitch, and above what the unit conversion costs.

Conversion **divides by an exact power of ten** (`/ 1e3`, `/ 1e9`) rather
than multiplying by its reciprocal: 1e3 and 1e9 are representable in
binary64 and 1e-3 and 1e-9 are not, so division rounds once where the
multiplication rounds twice. The reciprocal form costs four times the
residue on this profile — 20 coordinates moving by 3.5e-18 m — which the
tolerance would still admit; the point is not to spend it.

**The description must be self-consistent.** For every element that fires —
apodization strictly positive — the firing delay plus the geometric time of
flight to the declared virtual source is one instant, within **1 ns**. This
is the first of the three lines of defence below, made executable: the
physical schema is the specification, so a description that disagrees with
itself is refused rather than beamformed. Silent elements are not checked;
a zero-weighted element's delay makes no physical claim.

**Refuse, never repair.** A profile-id mismatch, a wrong element count, a
non-finite quantity, a negative apodization weight, an all-silent aperture,
an empty transmit-type tag, an event index that is not its position in the
sequence, or a coordinate or delay past tolerance is an error. Processing
with a wrong description is worse than dropping frames, and a repaired
description is a description nobody wrote.

Event indices run 0..n-1 in sequence order rather than merely being
distinct: the index is the event's name in the frame header and, through the
identity map, its scanline.

**Carried, validated, and consumed by one model only.** The per-element
firing delays and apodization are validated at ingress. The default
transmit beam model, the virtual-source approximation, synthesizes no field
from them; the switchable aperture-superposition model (#9, §18, ADR-0011)
is the one consumer that does, and it is the yardstick the default's focal
blend is measured against. The ingress binds the two to the same focus — a
delay set that disagrees with its declared virtual source is refused — but
not to the same aperture, which is why the default model states the
aperture it assumes and refuses others.

### enodia derives its own derivatives

Contribution maps, delay tables, phase-rotation coefficients are internal
representations of receive-side computation. They are never received from
control software; enodia derives them deterministically from the sequence
description. L0 verification then closes inside enodia.

- **config switch (heavy)**: all derivatives precomputed and cached;
  zero-wait switching
- **in-config change (light)**: depth/focus changes invalidate delay tables
  and contribution maps, so a **fast re-derivation path** is an official
  operating mode. Derivation is elementwise sqrt/divide chains — ms-class
  on the TT SFPU. Target: "processing under new tables within a few frames
  (~50 ms) of accepting the change"
- **coalescing under continuous operation**: change events are not queued;
  the latest value overwrites. Changes arriving mid-derivation are handled
  next cycle at the latest value only (intermediate values skipped)

### The single source of truth is the data-header tag

The FPGA stamps each Ethernet header with **config ID + parameter-generation
counter**, and enodia processes data with the table set "the data itself
names." Nothing depends on the arrival order of API parameters vs data.

**New-generation data is discarded until the new tables are ready.**
Processing with wrong tables is worse than dropped frames (a plausible but
wrong image is a misdiagnosis risk). Losing a few frames during a depth
change is normal commercial-machine behavior and clinically fine.

### Verifying transmit-description consistency (three lines of defense)

Because FPGA-facing data and the enodia description are generated from the
master data by **separate converters**, mismatches (image looks fine,
subtly degraded, near-undiscoverable) are constrained by verification:

1. **the physical schema is the specification**: vocabulary, units, and
   coordinate conventions of the enodia-facing description are strictly
   defined
2. **the reverse converter is test-only**: convert FPGA-facing data back to
   physical quantities and diff against the enodia description
   (round-trip test, ns-class delay tolerance) in CI. A reverse-converter
   bug shows up as a verification failure (false positive), never in the
   image. It never enters the product data path
3. **self-diagnosis on the machine**: residuals of measured vs theoretical
   delays on strong reflectors (the same computation as §8 aberration
   estimation, near-zero extra cost) is the last line — physics itself,
   regardless of how many converters sit upstream

The Track A simulator's transmit definition *is* this physical schema, and
making the simulator the schema's first consumer stress-tests its
expressiveness before anything else is built. It does: `simulate_frame`
takes an accepted `TransmitConfig`, so a frame cannot be stamped with the
identity of a configuration it did not come from, and the schema had to
express the focused B-mode sequence — aperture, apodization and per-element
firing delays — before that frame could be produced (#52).

---

## 20. Memory management (missing piece, TBD)

Under process separation (§0), per-process memory use varies with machine
mode state. Whether worst-case static residency across all modes fits
(embedded-host RAM limits) is unknown.

**Candidate: static layouts per mode set + a generation-switched memory
pool**

1. One huge physical pool allocated once at startup (hugepages; no kernel
   allocation afterwards). Size = the largest mode-set total + a
   two-generation coexistence margin (not all modes run simultaneously —
   the mode-set collection is finite)
2. Partition layouts within the pool are precomputed static tables per mode
   set
3. Mode switch = layout-generation switch. No malloc runs
4. Old partitions are reclaimed when their generation refcount drains

This combines (a) static-residency determinism (zero runtime allocation,
zero fragmentation) with (b) dynamic-allocation efficiency. Layout
computation is startup/offline work.

**Address**: the mechanism is not hekatus-specific — it is a shared problem
across the compute-systems ecosystem, so it belongs in the ecosystem layer
(sitos distributing layout tables + sitometron admission checks). hekatus
prepares exactly two things now:

- each process **declares** its memory needs (mode set × process → size
  expressions). The reference implementation's probe-profile/mode
  definitions include buffer-size derivation
- processes never malloc; they receive **partitions (shared-memory offset +
  size) from outside**

With these two, either static residency or the pool can be slotted in
later.

---

## Appendix: key numbers

| Item | Value |
|---|---|
| Sound speed (reference) | 1540 m/s |
| Fat / glandular tissue | 1450 / 1550 m/s |
| Attenuation | 0.5 dB/cm/MHz |
| Round trip at 15 cm depth | 195 µs |
| λ/2 at 13 MHz | 59 µm |
| One-core L1 limit (raw RF int16 real, 2048 samples) | ~384 ch (reference) |
| One-core L1 limit (IQ int16 complex, 2048 complex samples) | **~190 ch (the actual resident format)** |
| Rayleigh speckle SNR | 1.91 |
| MV diagonal loading (initial) | ε = 1/100 |
