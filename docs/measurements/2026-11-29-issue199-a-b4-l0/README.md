# Issue199: fresh A accepted, first B4-L0 bounded stop

Executed at **6c1bda375bbe2c701fce5a0426bf4205b6d0a104**, clean/pushed with
successful CI and strict Sonar0/0/OK/exact analysis SHA. Owner2026-11-29
approved one fresh A and,only on accepted A,one B4-L0; both one-use invocations
are consumed. Watcher=1,40s process/50s container/60s cleanup; no retry,reset,
fallback,Watcher-off,firmware/cable/host-setting change or further board operation.

## A: accepted_discovery / H1

Both cards have reciprocal channels4-7 UP with retrain0;8-11 DOWN/unconnected.
Native/client0,capture through cleanup1.177804984s,XML0.417s. Twelve warning
lines are the known four NUMA/fallback and eight uncabled summaries;stderr empty.
Watcher requested;cluster-only diagnostic has no application dump requirement
under this explicit owner instruction. No ERISC health inferred from links/ARC.

## B4-L0: rejected / bounded clock assertion before echo kernels

Native/client1,capture through cleanup5.089635274s,XML suite4.357s and testcase
0.000s. The first-device assertion at host.cpp:37 reported:

```text
Expected equality of these values:
  device->get_clock_rate_mhz()
    Which is: 1350
  800
```

This is an SDK API observation after device initialization,not an independently
measured counter frequency. Pre/post idle telemetry was800MHz on both cards;
there is no in-run telemetry establishing why these differ. No guard relaxation,
clock setting change or retry was performed. [Issue207](https://github.com/tetsuh/hekatus/issues/207)
records the required board-free clock-domain/API investigation.

The assertion is before either echo CreateKernel,its CompileProgram calls and
worker launch. The two Program objects exist but no echo kernels were created.
All18 requested sequence positions (warmups1-2,measured3-18) are **unobserved**,
not18 lost packets:observed exchanges0,raw timestamp rows0,overhead pairs0/card.
RTT sample count0,min/median/max **unavailable**,drop count unknown. No fabricated
zeros,overhead subtraction,RTT/2,one-way,B5/B6,wire-only or jitter claim.
The committed judge refuses with `execution`; the native clock assertion is the
more specific observed cause. No atomic RTT result was published.

### Watcher,diagnostics and milestones

Watcher attached/detached both devices,four complete dumps0.935-3.998s,fresh
anomaly scan passed. This observes initialized dispatch/fabric,not echo execution.
All14 warning lines match the frozen baseline:four NUMA,four motherboard fallback,
six unavailable SMC telemetry. Stderr empty;the actual test failure is retained.
The full warning/error text is in the public inspection archive,with absolute
path spellings normalized;unaltered original bytes remain privately backed up.

-08:36:44.682 UTC:fixture/driver opening;08:36:44.921:strict reliability setup.
-08:36:45.617:Watcher attaches;08:36:45.627:Initializing Fabric.
-08:36:47.534:FABRIC_1D initialized on2 devices;initialization span1.907s includes
  non-JIT work,not pure JIT or RTT.
-08:36:49.011:testcase begins,clock assertion stops before echo kernel creation.
-08:36:49.040:JIT cache stats0/32 hits,0 cached,5 build-once dedup,0 merged
  artifacts/genfiles;2 telemetry tokens. These are initialization builds,not echo
  JIT. Pure JIT duration is not separately emitted and remains unavailable.
-08:36:49.040:Watcher detaches;08:36:49.259:cluster close completes.

## Before/after state and freshness

All20 raw snapshots (five before/after each phase,>=5s apart) retained. Every
reading has DRAMtrue/raw0x5555,zero uncorrectables,800MHz and advancing ARC.
Serial/PCI,bundle19.6.0.0,CMFW0.28.0.0,KMD2.12.0 and boot stable. First raw
sample age at capture/create/start is23.138/23.155/23.175s for A and
23.167/23.184/23.205s for B,all below60s. Raw spacing minima5.463-5.467s.
Quiet host,free1GiB pages>=2,and daemon AND CLI containers0 were checked
immediately before each unit;containers also0 after each. No host settings changed.

|Series|ARC card...411c|ARC card...4124|Final temperatures C|1GiB free/total|
|---|---|---|---|---|
|before A|47930->47966|47932->47969|56.2/59.4|8/8|
|after A|47971->48007|47973->48010|56.3/59.6|6/8|
|before B|48084->48121|48087->48123|56.3/59.4|6/8|
|after B|48132->48168|48134->48171|57.7/61.0|6/8|

These are bounded observations,not a persistent-health claim. No telemetry or
board action was performed after the completed B postflight.

## Evidence and privacy

[run-result.json](run-result.json) binds source head,unit identities,verdicts,
18 unobserved sequence positions,health,milestones,diagnostics,Watcher and backup
hashes. [A-B4-public-evidence.tar.gz](A-B4-public-evidence.tar.gz) has53 canonical
regular USTAR members in one gzip stream. No directories,links or nested archives.
[public-copy-manifest.json](public-copy-manifest.json) distinguishes original and
published bytes/hashes. Public snapshots retain only time/device_info;all public
copies normalize absolute paths and host name. They are inspection derivatives,
NOT substitutes for original admission/replay inputs. No raw original overwritten.
Complete private originals,including caches/runtime links and full snapshots,
are backed up in issue199-local-originals-20261129.tar.gz,sha256
`7a9a7c3ecbf573ce9790817a86daebe6cf418918063d71a2f7813e77da6fd132`.
Private archive preserves original filesystem structure with PAX;it is not the
repository publication archive. Absolute private backup location stays private.

## Issue199 acceptance mapping and next candidate

|AC|Observed disposition|
|---|---|
|Precommit boundaries/clock/payload/route/overhead/limits|Plan/ADR precommitted. Runtime clock interpretation now requires investigation;no calibrated frequency established.|
|Board-free API/inventory/schema/refusals;Watcher first attempt|Qualified before run,Watcher attached in the first approved attempt;echo workers themselves did not execute.|
|Approved raw measurement OR bounded stop with health/cleanup|Bounded-stop option satisfied:one attempt,clock assertion,raw evidence,healthy pre/post and clean termination.|
|RTT distribution/max,count,overhead/uncertainty|No measured distribution;N=0 and all statistics/overhead unavailable. Numerical RTT criterion remains open.|
|One-way only with B6;host visibility only with B5|Deferred explicitly,no such values or claims. B5/B6 unresolved.|
|Separate clock/NoC/queue/dispatch from wire time|No latency attribution;fixture/init/capture durations not RTT or pure JIT.|
|Update design/open issues,next separately approved work|Updated;Issue207 source/API/counter-domain study before proposing any new instrumented run.|

No source fix is made in this record. A future candidate needs a reviewed clock
invariant and renewed board-free qualification,then new exact-head owner scope
and fresh discovery;neither consumed approval authorizes another invocation.
Formal review is performed separately once after publishing this record;findings
are recorded without applying them. Issue199 remains referenced,not closed.

RED:N/A (measurement and documentation only,no production change).
