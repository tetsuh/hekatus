# open-issues.md

Extract of design.md §17 plus a working tracker.

**Lifecycle**: when an item settles, its outcome is recorded in
`design.md` — that document is the authority — and the item moves to the
`Settled` section here, where it stays only as a short-term reminder of
what recently changed. **Entries are cleared from that section when the
milestone during which they settled closes**, by the owner, as part of
closing it; the record in `design.md` is what persists.

---

## Blocker candidates (kill early)

| # | Item | Who | State |
|---|---|---|---|
| B1 | ERISC receive-path development and first link/transfer | Track B | #30 source study distinguishes retained legacy CCL EDM from current persistent TT-Fabric; no universal fabric-on default. Host discovery waits for firmware training and skips BH host retrain; first-training trigger/base-firmware source and FPGA interoperability remain open. 2026-11-24 [owner-accepted A observations](measurements/2026-11-24-issue30-a-owner-acceptance/README.md): four reciprocal UP links on bundle19.6.0.0 (H1, channels4-7), zero retrains,8-11 unconnected. Runtime/firmware links needed no added host training command; first cause/time unknown. Original rejected verdict unchanged; per-core firmware/ETH health unknown. [B](measurements/2026-11-24-issue30-b-smoke/README.md) reported strict1D initialized on both devices, then RX JIT header lookup failed before packet assertions; new readonly export warnings, exit1, clean close/after-state, no retry. #196 corrected layout subsequently enabled the [2026-11-25 renewed Bv2](measurements/2026-11-25-issue30-ab-v2/README.md): fresh H1, five source-bound PRNG/status/byte checks, reviewed Watcher5 dumps/clean close in6.031s, all20 scoped pre/post DRAM readings normal. Earlier anomaly/cause uncertainty and firmware/FPGA/sustained-traffic questions remain; first content-verified TT-to-TT smoke established, not timing; [study](measurements/issue30-source-study.md) / [plan](measurements/issue30-first-transfer-plan.md) |
| B2 | Effective efficiency is measured for both stock and hand-written Newton-Schulz rows: stock reaches 3.024% on its best BF16 row, while Issue #63 reaches 15.6% at L=32 and 3.24% at packed L=16. The result is between 3.2% and 30%; the residual planning gap remains open | Track B | measured; residual gap open |
| B3 | `run_routing()` / fabric context-switch conditions and jitter | Track B | source-resolved in #30: local-progress idle test, configurable periodic path, BH two-ERISC coordination; continuous arrival does not exclude calls. Actual cost/jitter unmeasured: five-packet smoke has no receive-interval series/helper timestamps or overhead controls. Proposed B3-J0 needs finite sustained packet trains/gaps, card-side receive/helper cycles, loss/content checks and generated-policy provenance; first instrumented run Watcher on,40/50/60s, separate owner approval per invocation/control. See design.md §3 measurement prerequisites; [study section 4](measurements/issue30-source-study.md#4-b3-can-a-routingcontext-switch-call-occur-during-a-continuous-stream) |
| B4 | Card-to-card latency/jitter measurement | Track B | No accepted latency/jitter result. [Owner-approved #207 follow-up at009639f](measurements/2026-11-29-issue207-a-b4-l0/README.md): fresh A accepted H1; B produced both18-row raw tables,16 diagnostic RTTs(min/median/max17313/17400/17513 ticks),32 overhead pairs/card(18/18/19 ticks),API1350 before/after and5 clean Watcher dumps until detach. Native teardown then timed out waiting for device0 Ethernet core24-25 heartbeat and aborted134;container terminated/removed in26.243s. Helper missed that diagnostic wording and took one postflight snapshot before stopping on idle1350!=800(both cards DRAMtrue/raw0x5555/uncorr0);remaining4 reads and complete postflight absent. No further board action/reset/retry. Native PASS/raw parser success do not admit the run. Both new approvals consumed;board-free teardown/stop-path investigation next,owner-only recovery/further execution. The [Issue #218 teardown study](measurements/issue218-teardown-study.md) records the lifecycle comparison and corrected stop boundary. B5/B6 and accepted B4 remain open. Earlier [2026-11-29 first B4-L0 attempt](measurements/2026-11-29-issue199-a-b4-l0/README.md) bounded-stopped before echo kernel creation: first initialized-device clock API1350 versus guard800, despite healthy idle800 pre/post telemetry. N=0, no RTT/timestamps/overhead values; clean cleanup and four clean initialization Watcher dumps. New A accepted H1; both one-use approvals consumed, no retry/reset. [Issue207](https://github.com/tetsuh/hekatus/issues/207)/[Issue208](https://github.com/tetsuh/hekatus/issues/208) correct the instrument board-free: pinned API reads current AICLK telemetry and initialization requests BUSY, while idle800 remains a health gate; #121/#104 establish AICLK-domain ticks. [ADR-0024](adr/0024-rtt-cycle-clock-and-evidence-closure.md) requires low32 software extension, positive typed before/after API observations and ticks-only interpretation without interval-bound frequency uncertainty. Both echo roles, complete compile evidence, strict snapshots and isolated controls need renewed qualification before a new separately approved candidate. No new RTT result or authority follows. Earlier facts remain unchanged: owner accepts #30 A's four reciprocal UP links (19.6.0.0/H1, zero retrains), not content delivery or latency. The single approved B stopped at RX JIT before payload validation; no timing authority follows and its approval is consumed. A later fresh-A/scoped-DRAM-gated [Bv2](measurements/2026-11-25-issue30-ab-v2/README.md) verified receiver content, not latency/jitter; Bv2 authority is consumed. Smoke body/fixture/capture durations are not inter-card latency. Proposed B4-L0 needs card-side boundary definitions, same-clock echo RTT/overhead checks first; [Issue199 preparation](measurements/issue199-rtt-plan.md) specifies64-byte/2-warmup/16-sample worker echo with low32 software-extended uint64 counters and32 overhead pairs, not a hardware result. New phase qualification and owner authority remain separate from historical smoke; one-way requires B6 calibration, host visibility requires B5. First instrumented run Watcher on,40/50/60s, separately approved, not #13 same-card port loopback. See design.md §3. #30 has a bounded official-smoke [plan](measurements/issue30-first-transfer-plan.md), with separate one-use owner B scope but no timing authority |
| B5 | TT→host DMA write-ordering guarantee (payload → completion-flag visibility) | Track B | open |
| B6 | Clock calibration between the TT cycle counter and host CLOCK_MONOTONIC | Track B | open |
| B7 | Issue #12 resident producer/consumer timing protocol on pinned v0.75.0 | Track B | Final authority is `2026-10-07-p150a-issue12-stage1-board-id-alias-500000-adr0005.json` with companion power CSV, N=499,999, P50/P99/P99.9/P99.99 1,349,988/1,350,061/1,350,065/1,350,065 ticks, work min/max 1,062–1,087 ticks, zero overflow, zero paired outliers, and wrap-tracked clock metadata; `2026-10-06-p150a-issue12-stage1-current-wrap-500000-adr0005.json` is the intermediate controlled comparison, superseded after eaf6632 corrected the resident drain decision. Issue #104's three sampler-mode runs and board-free wrap analysis are recorded in `docs/measurements/README.md`. |

The Ethernet items above were blocked on a board without ports; that is no
longer the constraint. The owner accepts A's four reported reciprocal UP links
on the two cabled target boards (bundle19.6.0.0, H1). The original B did not
verify receiver content, stopping at RX JIT (#196); corrected-layout
[Bv2](measurements/2026-11-25-issue30-ab-v2/README.md) later completed the official
five-packet PRNG/status/byte checks after fresh H1 and scoped DRAM admission.
Initial preparation for the renewed2026-11-25 unit [stopped before A](measurements/2026-11-25-issue30-ab-v2-preflight-stop/README.md):
card...4124 DRAM telemetry false/0x0 then true/0x5555, cause/persistence unknown;
no waiver/further operation at that stop and no link/content/jitter/latency result
from that stop. The owner then changed scoped admission before the later run;
old A remained invalid for new-boot admission. Issue #30's board-free source
findings do not need a board: the legacy/fabric distinction and context-switch conditions are
now documented. The source shows runtime observation/cooperation with base
firmware, not a guaranteed host first-training command (design.md §2–§3).
The first verified receiver-content gate for #13/B4 is now passed by one
bounded official smoke, not their own loopback/latency acceptance criteria;
B3's measured cost still needs sustained traffic/instrumentation. B5/B6 remain open,
and #105 stage 3 also needs its own acceptance criteria before implementation.

**B2 still matters most**, but the question has changed shape. The #65
0.75.0 full sweep found 190 successful rows and 94 failed rows out of 284.
Explicit stock configs help broad shapes: front-end FIR width 32 in L1 rises
from 4.3389 TFLOPS (1.307%) by default to 15.2871 (4.605%), and beamspace
B=16, 128 channels, 65536 pixels rises from 3.5508 (1.070%) to 7.1949
(2.167%). Newton-Schulz has a stricter boundary: no explicit config beats the
best default where the default L1 row succeeds, while DRAM-only large-batch
reuse gains 7.7%, 10.0%, and about 35% for L=16, L=32, and L=64 respectively;
the largest is only 0.4251 TFLOPS (0.128%). The stock inverse denominator is
still 3.024% at L=64, batch 1024, default L1, but the Issue #63 hand-written
rows now measure 51.92 TFLOPS / 15.6% at L=32 and 10.77 TFLOPS / 3.24% at
packed L=16. The measured result is between 3.2% and 30%, so the 30%
efficiency target is not established. Applying the measured L=32 workload
efficiency (15.6%, about 52 TFLOPS per card) to the roughly 100 TFLOPS 1D
all-mode estimate gave about 2 cards in that historical Issue #63 N=8
scenario. This is an extrapolation from the Newton-Schulz workload, not a
full-system or all-mode benchmark; the current N=12 card estimate is recorded
in `design.md` §10.

The three Scope 5 conclusions are: (1) L=32 is 5.7x the same-run stock best
but remains below the 30% target; (2) packed L=16 is 14.5x stock and faster in
wall-clock than L=32 only as a cost/operation-volume comparison for the
diagonal fallback, because it uses fewer logical dimensions and less work;
this is not a beamspace-dimension reduction versus an MV image-quality
comparison. The L=16 record is
`docs/measurements/2026-10-02-p150a-newton-schulz-l16-b8192-diagonal-catalog-1000.json`;
(3) fixed handoff/queue overhead is the leading measured explanation, while
math, unpack, and reader were not established as causal bottlenecks. The
steady record explicitly declines a unique bottleneck; its RISC windows
overlap and compute retains unclassified cycles. The optimization, unpack,
and matrix-block records correlate the handoff/queue interpretation but do
not prove causality.

The 0.70.1 default-only comparison is separate, with 59 successes and 9
failures out of 68. Its 4096-square reference is 58.687% versus 58.410% in
0.75.0, and NS L=32 batch 8192 L1 is 3.026% versus 2.992%; small
dispatch-bound beamspace p4096 rows differ by up to 0.872 percentage points,
so this is bounded evidence rather than a universal toolchain claim. The
records also show that the August 3.227% L=64 batch 8192 L1 row does not
reproduce under the current all-L1 output placement: both September records
fail it with allocator OOM. The old harness placed only inputs in L1 and left
output placement at the operation default; the current harness explicitly
places output in L1. The identical failure in both current images is not
evidence of a toolchain regression. The exact stock records are
`docs/measurements/2026-09-20-p150a-stock-matmul-config-sweep-ttnn-0.75.0.json`,
its targeted four-row superseder
`docs/measurements/2026-09-21-p150a-stock-matmul-batched-dram-superseding-ttnn-0.75.0.json`,
its targeted two-row unbatched superseder
`docs/measurements/2026-09-23-p150a-stock-matmul-unbatched-dram-superseding-ttnn-0.75.0.json`,
`docs/measurements/2026-09-20-p150a-stock-matmul-default-ttnn-0.70.1.json`,
and the historical source is
`docs/measurements/2026-08-14-p150a-effective-efficiency.json`.
The hand-written records are
`docs/measurements/2026-10-01-p150a-newton-schulz-l32-b8192-per-input-memory-catalog-1000.json`,
`docs/measurements/2026-10-01-p150a-newton-schulz-l32-b8192-block4-l1-history-catalog-1000.json`,
and `docs/measurements/2026-10-02-p150a-newton-schulz-l16-b8192-diagonal-catalog-1000.json`.

---

## Parameters decided by measurement

- Issue #120's adopted fixed count completed one healthy production pair;future
  rate/cost bounds and portability remain open. The
  [2026-11-21 C1](measurements/issue120-production/2026-11-21-c1/README.md)
  supplies bounded Watcher-off causal coverage and host prefix observations,
  not a500-second rate/cost bound. Main enqueue-return is not a full dead lead
  in that run. The two-point native postprocessing slope is negative and cannot
  be used physically; Python scaling is only descriptive. The separately approved
  [C2](measurements/issue120-production/2026-11-21-c2/README.md) retains the native
  identity and explicitly binds the changed metadata sources to original C1.
  Its37.738s worker/25samples still cannot bound500s variability. Slab scenarios
  favor owner consideration of520s/22155167writes over550s,but depend on unmeasured
  long-run rates/frame duration/reserves. The subsequent
  [board-free P preparation](measurements/issue120-production-p-prep/README.md)
  adds a separate versioned receipt/selection and CPU-only500000-frame pipeline
  proof without weakening legacy admission. The final adopted-v2 proof measured
  13.282s charged host cost including P1 reread,with conditional19.291s frame/
  9.414s pessimistic cap margins. Owner adopted520s/22155167writes on2026-11-21;
  the [single actual pair](measurements/issue120-production/2026-11-21-p/README.md)
  verified500000frames each and full loaded causal coverage at4fd4900,with zero
  integrity/paired anomalies and descriptive quantile/max differences−22..+19ticks.
  Actual worker531.795s and native2GB retrieval/verify/close/publication aggregate
  0.574/0.469s replace unknown costs only for these runs,not with a standalone DMA
  timer or a future bound. Weighted clock scope,single-pair ordering,other loads/
  machines and generalization remain explicit limits. Legacy rules/records are
  unchanged;this decision is carried by a separate versioned adopted receipt.

- Newton-Schulz: remaining precision-split questions (TF32/FP32), iteration
  count, and choice of the initial value X0
- Newton-Schulz state precision is **settled to BF16 state with FP32 DEST** for
  the Issue #100 host default. The Issue #94 evidence shows that the
  BF16-rounded-R input representation already bounds error against the true
  inverse, so FP32 state does not remove the dominant input-precision bound.
  The implementation default is therefore `variant=bf16` with
  `fp32_dest_acc_en=true`. Issue #88 measured FP32-R on device and showed
  lower inverse error against the original-R true inverse. The historical
  beam-pattern comparison was invalid because the host metric used an incorrect
  MV normalization contraction; the host-only correction found no kernel or
  reconstruction conjugation/transpose defect. The final runner retake is
  `docs/measurements/2026-10-10-p150a-newton-schulz-issue88-fp32-r-final-runner-retake.json`
  with authoritative derived companion
  `docs/measurements/2026-10-10-p150a-newton-schulz-issue88-fp32-r-final-runner-retake-summary.json`
  and same-stem power companion
  `docs/measurements/2026-10-10-p150a-newton-schulz-issue88-fp32-r-final-runner-retake-power.csv`.
  It supersedes the immutable 2026-10-09 retake JSON, summary JSON, derived
  L1-accounting JSON, and companion CSV because its primary record carries
  every row's complete L1 ledger and final evidence, while the summary
  mechanically derives paired BF16-R/FP32-R deltas. It retains every measured
  inverse and compares inverse error,
  MV direction, phase-sensitive complex response, best-complex-scalar
  phase-aligned complex response, magnitude response, and normalized dB/floored
  pattern against one common original-R true inverse. The matched-placement
  results support the owner decision recorded in `design.md` §9: BF16-R in L1
  remains the default and FP32-R is an explicit variant. These are solver and
  corrected beam diagnostics, not a golden-path image-quality result. Issue
  #100's board record confirms the defaults and supplies a new-default
  throughput denominator without changing the R-format decision.
- Beamspace: basis design and dimension. **The dimension is no longer a free
  choice on compute grounds alone, and the planning claim has changed.** The
  stock catalogue made 32x32 faster in wall-clock than 16x16 because a 16x16
  matrix paid for empty tile area. The packed Issue #63 kernel reverses that
  ordering: L=16 `custom_block4` reaches 10.77 TFLOPS (3.24%) and has a
  0.4019 ms per-iteration median, versus L=32's 0.6655 ms in the same-shape
  batch records. Use L=16 for beamspace cost planning when sample support
  permits; this wall-clock result is only the diagonal fallback's
  cost/operation-volume comparison, not a beamspace-dimension or MV
  image-quality comparison. Do not append the old stock ordering as if it
  still governed the kernel. The L=16 record is
  `docs/measurements/2026-10-02-p150a-newton-schulz-l16-b8192-diagonal-catalog-1000.json`;
  the L=32 records are
  `docs/measurements/2026-10-01-p150a-newton-schulz-l32-b8192-per-input-memory-catalog-1000.json`
  and
  `docs/measurements/2026-10-01-p150a-newton-schulz-l32-b8192-block4-l1-history-catalog-1000.json`.
  The catalogue names that dimension L after the subaperture, because the
  shape is the same either way — a beamspace covariance of dimension B and a
  subaperture covariance of dimension L give the Newton-Schulz step the same
  matrix to invert
- Issue #63 bottleneck evidence. The steady
  cycle-counter record
  `docs/measurements/2026-09-30-p150a-newton-schulz-profile-breakdown-cycle-counter-steady.json`
  separates queue waits but establishes no unique causal bottleneck because
  RISC windows overlap and compute has unclassified residuals. The optimization
  record
  `docs/measurements/2026-09-30-p150a-newton-schulz-l32-b8192-optimization-catalog-1000.json`
  shows only small changes from `fuse_s` and `batch_reads`; the unpack record
  `docs/measurements/2026-10-01-p150a-newton-schulz-l32-b8192-unpack-diagnostic-catalog-1000.json`
  does not establish unpack as causal; and the matrix-block record
  `docs/measurements/2026-10-01-p150a-newton-schulz-l32-b8192-matrix-block-catalog-1000.json`
  correlates block-4's gain with fewer fixed queue/handoff turns. Thus fixed
  handoff/queue overhead is the leading measured explanation, not proof; math,
  unpack, and reader remain unestablished as causal bottlenecks.
- Transmit compounding: window width, apodization, contributing-transmit
  truncation
- Decimation ratio and interpolation tap count (are 4 taps enough?). The
  kernel is fixed — Lagrange cubic, design.md §5 — and the axial-PSF
  consequence is now **measured** (#6, design.md §5 / §17; record
  `docs/measurements/2026-08-23-host-iq-path-vs-golden.json`) on the point-
  scatterer phantom with the named `linear-5mhz` profile, whose bandwidth is
  **provisional** (§4): D=8 broadens the axial width by +33–42 % at −6 dB
  (0.257–0.276 vs 0.194 mm) and +23 / +25 / +61 % at −40 dB (0.614 /
  0.626 / 0.804 vs 0.500–0.501 mm, per scatterer at 15 / 25 / 40 mm) and
  costs 21 % at L0 checkpoint 2; D=4 +4 % at −6 dB (0.201–0.202 mm), −2 %
  at −40 dB (0.490–0.492 mm) and 2.4 %. The artifacts say
  "provisional" and are rerun if the profile's value or provenance
  changes. Still open: whether D=8's width is acceptable for the product
  (an image-quality judgement), the same on a sourced bandwidth, and the
  13 MHz case. **#10 owns the 13 MHz profile** — until it lands, 13 MHz
  figures are the synthetic 80% envelope — and triggers the 13 MHz rerun of
  the §5 sweep, the §15 profile reconciliation, and this measurement
- Diagonal loading (2D may need more than 1D because of μBF grating lobes)
- Core allocation (front-end / beamforming / inference)
- Group-batch size and its boundary artifacts
- Aberration-estimation update rate and spatial smoothing extent
- TF32 availability on the target hardware

---

## Investigation items

- Tensix dest-register accumulation precision and read-out behavior
- AFE anti-aliasing characteristics (does the 13 MHz configuration suppress
  everything above 20 MHz?)
- Actual TGC behavior of the target front end (discontinuities, gain-step
  granularity). **With MLA, the depth-to-TGC correspondence shifts per
  scanline, which can create inconsistencies under transmit compounding**
- Which power limit the board enforces — the firmware reports 150 W as
  `tdp_limit` and 300 W as the board limit. The historical 102 W comparison
  is from `docs/measurements/2026-08-14-p150a-effective-efficiency-power.csv`
  (the 2026-08-14 effective-efficiency trace); the 110 W result is from the
  2026-09-20 ttnn 0.75.0 full-sweep trace. Neither historical trace reached
  either bound. The subsequent [Issue #137 intervention](measurements/issue137-board-power/2026-10-18/README.md)
  classified as H-OTHER: P1–P3 passed, but one C081 board-power mean missed
  the preregistered pinning band and no other limiter hypothesis qualified.
  The physical mechanism remains unestablished; the original prediction and
  criteria were not changed.
- **The L0 tolerance does not refuse what ADR-0007 says it must**
  (design.md §15, `docs/measurements/2026-12-18-l0-c99-pilot.json`): at D=4
  a Catmull-Rom port reads 0.0091 at checkpoint 2 on point and speckle
  stimuli and passes 1e-2; white RF reads 0.054. Decide the L0 stimulus set
  (echo-like frames alone do not exercise the band edge), and whether the
  tolerance is one figure or one per arithmetic class — a float32 port sits
  at 1e-7 when run from the reference's IQ and 1e-5 from RF, a bfloat16 data path at 4e-3–8e-3
- **The recorded 1e-2 L0 gate passes three wrong-port misses at checkpoints
  1–6** (`design.md` §15, `docs/measurements/2026-12-18-l0-c99-pilot.json`):
  int16 truncation reads 3.4e-4–3.6e-4 at D=8 and 3.2e-4–3.3e-4 at D=4
  on points/speckle, 6.5e-4 / 4.4e-4 on white RF at checkpoint 1; float32
  delay geometry reads 4.6e-5–5.8e-5 / 4.6e-5–5.9e-5 on points/speckle and
  7.5e-5 / 8.5e-5 on white RF; a 6-bit fractional-delay table reads 5.1e-3
  at D=8, 2.9e-3–3.0e-3 at D=4, and 6.9e-3 / 7.2e-3 on white RF. Geometry
  and table readings are checkpoint 2; each miss passes checkpoints 1–6 at
  1e-2. Checkpoint 7 is separate and provisional
  (`DB_TOLERANCE = 0.08642747565285157 dB`):
  truncation fails at 0.09365–0.301742 dB max difference, the 6-bit table
  fails at 0.488388–5.794651 dB, and float32 geometry passes at
  0.006210–0.048126 dB. Do not conflate checkpoint-7 status with the
  checkpoints-1–6 gate.
- **Finer fractional-delay tables also pass checkpoints 1–6** in all six
  recorded conditions per width (points, speckle, white RF at D=8 and D=4,
  identity map; same record). Checkpoint 2 reads 7.3e-4–1.8e-3 at 8 bits,
  1.8e-4–4.5e-4 at 10 bits and 4.6e-5–1.1e-4 at 12 bits. The provisional
  checkpoint 7 refuses 8 bits in all six (0.159687–2.081772 dB), passes
  10 bits in three (points at both D, speckle at D=4; 0.052071–0.617668 dB
  over the six) and passes 12 bits in five (all but white RF at D=4;
  0.011635–0.144180 dB over the six). A 4-bit table is refused at
  checkpoint 2 (0.012–0.029)
- **"Per stage" is not yet defined as cumulative or stage-alone**, and the
  two differ by two orders at a float32 port because of int16 rounding at
  checkpoint 1; the cumulative figure also moves with signal level
- **Checkpoint 7's dB difference has no figure and no pixel set**: the
  per-pixel maximum reads 1–3 dB for a bfloat16 path that passes 1–6
- **Checkpoints 4 and 5 have no reference quantity** until R formation and
  an MV solver exist in `enodia/spec`; the on-device Newton-Schulz kernel was
  accepted against its own NumPy oracle with a bfloat16-rounded R, and reads
  2.1–2.2 % against the float inverse of the original R
  (`docs/measurements/2026-10-10-p150a-newton-schulz-issue88-fp32-r-final-runner-retake-summary.json`)
- **The latency budget does not close across the full range of its own
  stage estimates** (docs/budget.md): the critical path sums to ~27 ms at
  the optimistic end and ~39 ms at the pessimistic end, against a ≤ 30 ms
  target. Decide which stages must hit their optimistic values, or correct
  the estimate that is wrong, once the TT spike gives real numbers

---

## Gated (held in an issue; not active)

- **Local sound-speed map — §8 model (b) re-hearing (#44).** Rejected in
  design.md §8; #43 records which rejection reasons are bound to the
  placement and which to the role. The question re-activates only when both
  of #44's conditions hold: the hardware-neutral estimator (#42) has passed
  L0, and a placement exists in this repository on which per-pixel path
  integrals are cheap. First product on activation is an ADR, and its
  evidence must include the implicit-table hypothesis §8 marks as
  unverified. Until then this line exists so the question is not re-derived
  from scratch

## Needs external input (open)

- Concrete clinical use for organ recognition (determines model scale and
  latency requirements)
- Exact element counts and pitches of the target probes (a placeholder set —
  five 1D probes + one 2D — is in use; kinds and frequency bands are agreed,
  and exact geometry swaps in later as profile data)
- Effective two-way pulse bandwidth of the target probes, with provenance
  (manufacturer data or a measured pulse response). `linear-5mhz` runs on a
  provisional 0.7 with no source (design.md §4, ADR-0008); a sourced value
  replaces it through a reviewed profile update

## Issue #100 measured defaults (device validation complete)

- Defaults exactly match the read-only PR98/#96 row
  `L32_b8192_bf16_full_sync_block8`: `variant=bf16`, `math_fidelity=HiFi3`,
  `fuse_s=true`, `fp32_dest_acc_en=true`, `matrix_block=8`,
  `double_buffer=true`, and full-sync DEST, with R/X0 in L1 and output in
  DRAM. Legacy state, fidelity, fusion, block, sync, and placement choices
  remain explicit overrides.
- DEST and L1 boundaries use fail-fast semantics. `prepare` raises a
  `ValueError` before tensor allocation, and the bench runner records the same
  selected configuration and error. No block or placement fallback is allowed.
- Board-free preflight under the measured defaults is: L=16 batch=4
  557,824 bytes; L=16 batch=8,192 885,504 bytes; L=32 batch=4 557,824 bytes;
  and L=32 batch=8,192 **1,295,104 bytes**. Tails batch 1/3/5/31/63 fit for
  both L=16 (padded tiles 8/8/8/16/32) and L=32 (8/8/8/32/64), at 557,824
  bytes each. An explicit legacy `fuse_s=false`, HiFi4,
  `output_memory=l1` keeps the L=32 batch-8,192 row at 1,716,992 bytes and
  fails fast.
- Under the measured defaults, all 128 batch-1..64 partial cases for L=16/32
  at block 8 fit; the existing 1,024-case explicit block/fusion inventory
  remains covered by board-free preflight tests. The PR98/#96 row's stored
  78.78349 TFLOPS from p50 (about 78.8) remains historical evidence only. The
  authoritative combined ADR-0005 record
  `docs/measurements/2026-10-06-p150a-newton-schulz-issue101-combined-catalog-1000.json`
  supersedes the earlier Issue #100 performance record and PR #101
  correctness-only record; both remain immutable historical evidence. The
  combined record uses harness `9f3db481fe555bc6d174831c166515aca32a3c43`,
  reports new-default L=32/batch=8,192 p50 78.810716 TFLOPS versus previous
  default p50 66.493968 TFLOPS, with L=16 p50 values 15.900200 and 13.819664,
  and retains all four rows' p50/p99/p99.9 and 1,000 raw launches. All nine
  correctness cases passed the 0.01 gate; the maximum relative error is
  0.004587267, including L=32/batch=8,192 at 0.004347643. Telemetry exposed
  board_id without serial, and the record names and validates the board-id
  serial alias. The explicit FP32-state/block-4 row remains a comparison, not
  new-default evidence.
- The single-session reproducible device command was:

  ```bash
  env -u TT_METAL_WATCHER HEKATUS_TT_CONTAINER_TIMEOUT_S=600 \
    HEKATUS_TT_RUNNER=tools/newton_schulz_issue101_combined.py \
    enodia/tt/bench/run_in_container.sh <out-dir> --
  ```

  The run used device 0, one wrapper invocation, a digest-pinned image, and
  clear docker state before and after. The power trace is
  `2026-10-06-p150a-newton-schulz-issue101-combined-catalog-1000-power.csv`;
  complete pre-builder raw JSON was written atomically outside the repository,
  and the raw artifact is retained for audit; rebuilding is deferred to Issue #102.
- The measured L=32/batch=8,192 new-default p50 denominator is
  **78.810716 TFLOPS/card**. The existing `100..127.5 TFLOPS` card range is
  therefore **1.2689–1.6178 cards**, or 2 physical cards when rounded up.
  This remains an extrapolation rather than a full-system benchmark. The
  R-format decision is settled: BF16-R in L1 is the default and FP32-R is an
  explicit variant; see `design.md` §9 for the evidence and reopen conditions.

## Settled (recorded; reflected in design.md)

- Newton-Schulz state precision is BF16 state with FP32 DEST for Issue #100;
  BF16-rounded-R input precision bounds the solver error
- Newton-Schulz R representation: BF16-R in L1 remains the default and FP32-R
  is an explicit variant; see `design.md` §9. Reopen only when (a) a kernel
  whose limiting stage is no longer the math↔pack handoff makes FP32-R's read
  and placement cost measurable, or (b) an image-quality comparison against
  the golden path using gCNR shows BF16-R error is visible
- MLA {2, 4} fixed; 8 is a color-flow experiment slot. Velocity-bias
  verification uses the flow phantom
- Depth/focus changes assume continuous knob operation; fast re-derivation
  with coalescing control
- Elastography: strain first; transmit-type tags form an open set
- The enodia API is a physical-quantity schema + config IDs; interpreting
  FPGA-facing data was rejected (the round-trip converter is test-only)
- Effective efficiency is measured, and the measurement environment is
  recorded with it (design.md §2, docs/measurements/)
- License: Apache-2.0
- An IP-landscape review is a productization-gate item
