# Issue207: fresh A accepted; B4-L0 rejected after echo during teardown

Harness **009639fa389b45f362775d11a286ab0378c14cb6**, receipt v20, compile proof
v9. The owner2026-11-29 explicitly approved one new A and, conditional on accepted
A, one B4-L0. Both one-use invocations are consumed. Watcher=1 and process40s /
container50s / cleanup60s remained unchanged. No retry, board reset, fallback,
Watcher-off or firmware/cable/host-setting change. No further board operation
after the first B postflight refusal.
Pre-run clean/pushed head, all12 reported CI checks and Sonar0/0/OK/exact SHA
were independently rechecked. This record does not authorize recovery or retry.

## A — accepted_discovery / H1

Capture/native/client0, capture through cleanup1.031436873s, native test0.282s.
Four reciprocal channels4-7 UP, retrain0;8-11 DOWN/unconnected. Twelve known
baseline warning lines (four NUMA, eight uncabled), empty stderr. Cluster-only
Watcher output was not required under the explicit owner instruction. Both
pre/post five-reading series passed, and daemon/CLI container lists were empty.

## B4-L0 — not accepted

The native test printed PASS and produced complete raw-v2 tables, but **native
and client exit134**. After Watcher detach, the SDK waited20s for an active
Ethernet core to return to base firmware, then threw and aborted:

```text
Device 0: Timed out while waiting for active ethernet core 24-25 to become active again. Try resetting the board. Minimum tt-firmware version is 18.10.0
Heartbeat start: 0xdcbaffc0, Heartbeat end: 0xdcbaffc0, Heartbeat changed: false
```

This is a quoted diagnostic, NOT an instruction that was followed. The recorded
virtual-core/port line reports port0x1, retrain0x0, RX-up0x1, train0x2, PCS0x1,
postcode0xc0dea000, ERISC0 PC0x3594 and ERISC1 PC0x9330. Link/ARC observations do
not establish Ethernet-core liveness. Capture26.242477525s; external watchdog
not indicated, container terminated/removed and both container listings empty.
The native internal timeout/critical diagnostic alone prevents acceptance.

### Raw diagnostics, not a validated latency measurement

Both tables have sequences1-18, status1, completed/received18 and content-error
field0; final sequence18 payload matches all16 expected words. The kernel checks
all16 words for each exchange; the artifact retains only the final full payload,
not18 independent raw packet-payload captures. Software-extended low32 timestamp
rows and32 adjacent-read pairs/card are retained. The raw parser passes, but
`eligible_for_admission=false`; no live `rtt-result.json` was published.

- Warmup ticks:18126,17462.
- Measured16 ticks:17355,17428,17406,17439,17318,17400,17479,17313,
  17390,17355,17513,17476,17348,17348,17400,17434.
- Diagnostic min/median/max: **17313 / 17400 / 17513 ticks**, N=16;
  nearest-rank p95=17513 is descriptive only, not a tail bound.
- Each card's32 overhead pairs: first19 ticks, remaining31 pairs18 ticks;
  min/median/max18/18/19. No overhead subtraction or RTT/2.
- API AICLK before/after:[1350,1350]/[1350,1350]. These are observations, not
  a fixed frequency calibration. Ticks only, time_conversion=null, unbounded
  frequency uncertainty between observations, one-way=null. B5/B6 remain open.

Five complete fresh Watcher dumps pass the precommitted anomaly scan until
Watcher detach. This is not proof of coverage of every exchange or the later
teardown failure. Both distinct echo-role includes/objects/dephashes and CSV
identities exist in the same parent root key7394061245831188638; the unchanged
strict generated-inventory check passes. This corroborates the fixed-target
single-root audit, not general heterogeneous-device support or run acceptance.

### Milestones and JIT

-14:03:10.377Z: fixture/driver opening;10.616: strict health setup.
-14:03:11.266Z: Watcher attached both devices;11.276: fabric initialization.
-14:03:13.202Z: strict FABRIC_1D initialized on2 devices.
-Test body1.118s includes both JIT calls, launch/wait/read/publish; it is neither
 pure JIT duration nor RTT. Source callback order remains compile0,compile1,
 launch1,launch0,wait0,wait1 in this same fresh attempt. Individual runtime JIT
 start/end timestamps are not emitted and remain unavailable.
-14:03:15.798Z: JIT0/34 hits,0 cached,5 dedup,0 merged artifacts/genfiles,
 2 TelemetryTokens. These totals include initialization and both echo roles.
-14:03:15.799Z: Watcher detached both devices.
-14:03:35.802Z: Ethernet-core timeout/critical; native abort follows.

## Health, freshness and stop-handling limitation

A before/after and B before each have five distinct raw readings spaced at least
5s, both cards DRAMtrue/raw0x5555/uncorrectables0/idle800 with advancing ARC.
Oldest raw sample age at capture/create/start: A23.141/23.160/23.180s;
B23.168/23.188/23.208s, all below60s. Identity, bundle19.6.0.0,
CMFW0.28.0.0, loaded KMD2.12.0 and boot match. Quiet-host, at least two free
1GiB pages and daemon AND CLI containers0 were checked before each invocation,
including immediately before capture. No unrelated heavy task ran concurrently.

**B postflight is incomplete and failed.** The helper's early diagnostic check
recognized whole-card "unresponsive/not responding" wording, not this native
Ethernet-core timeout. Consequently it took **one postflight snapshot after the
critical native abort** before refusing. This limitation is recorded, not silently
claimed compliant or repaired. That snapshot responds for both cards and shows
DRAMtrue/raw0x5555/uncorrectables0 but **AICLK1350 on both**, violating idle800.
Temperatures66.6/68.4C and ARC80805/80809 are last observations only, not proof of
recovery. The remaining four postflight reads, after.json and postflight host
check were NOT performed. No further hardware action followed. No healthy
complete B postflight or persistent Ethernet/card recovery is asserted.

## Evidence, residuals and next candidate

`run-result.json`, the public inspection archive and copy manifest are reduced
inspection derivatives, not original admission inputs. Original stdout/stderr,
XML, all16 telemetry snapshots, approval/binding/consumption records, raw result,
Watcher, JIT and host/container records remain under worktree out/ and in the
private backup. Public copies normalize absolute paths/container hostnames;
original bytes are never replaced. Full warnings and errors are retained there.
Private backup SHA256:
`6da6a25ecfb36b56772d96afa71cb8876efd5b9aa9dc417b77175743a8e95f14`
(850707457 bytes). Public archive:40 canonical regular USTAR members in one
gzip stream; the copy manifest binds original and inspection bytes separately. Private location is reported only
in the external run report, not committed here.

The earlier two post-push Minor CodeRabbit items (missing-API primary diagnostic
binding and bootstrap execution-byte provenance) remain unchanged/deferred as
instructed. No code fix is made for this run. A next candidate is a **board-free**
audit of official fixture/context/ERISC teardown and the stop helper's diagnostic
coverage. Recovery, reset and any further board attempt require a separate owner
decision; this record proposes no executable retry. Accepted numerical B4/jitter,
B5/B6, host visibility and physical-wire attribution remain open.

RED: N/A (measurement/documentation only; production and tests unchanged).
