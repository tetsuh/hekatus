# Issues #207 / #208: invariants before RED and implementation

1. Board-free only: no board telemetry, device mapping/opening, tt-smi write,
   workload or setting change. Preserve all #205 records, consumed approvals,
   idle-health gates, Watcher and 40/50/60-second caps. This owner-requested
   combined PR and `fix/207-208-rtt-clock-and-guards` branch are the explicit
   exception to the usual branch/bundling convention, not a process change.
2. The wall counter follows AICLK, not idle telemetry. The pinned API reads
   current AICLK, not a calibration. Record positive typed API observations
   before and after the program; never require either 800 or 1350 MHz.
   Keep raw results in ticks, with no time conversion absent interval-bound
   in-run frequency evidence and uncertainty. Idle pre/post 800 MHz remains
   a separate admission/health observation. Light echo does not exclude DVFS.
3. Read only get_timestamp_32b(), extending unsigned low-word deltas in
   software as in Issue120. Read often in polling; flag half-range ambiguity.
   Connection-open waits are outside the measurement epoch. Synthetic values
   immediately across wrap must produce the exact delta, not a 2^32 jump.
   The 80M-tick refusal is a cycle budget, never a nominal 100 ms timeout.
4. Every request owns its masks/environment. Retain full normalized positive
   and negative requests and a recursive diff: exactly one named factor.
   Normalize only attempt identity and attempt-owned capture paths; bind
   source/dependency changes separately by complete inventory byte comparison.
5. Live evidence must identify both echo role build keys through invocation
   args, generated include, object and paired dephash; generic initialization
   evidence is insufficient even if enclosing manifests are coherently rebound.
6. Launcher and receipt share complete compile-row validation: compiler argv,
   stdout/stderr digests, object/dependency-file digests and nonempty hashed
   dependency inventory. Id/exit-only rows refuse. Host build streams/argv and
   the deliberate missing-API negative are also mandatory.
7. Compiler snapshots use strict closure, unlike checkout verification: no
   .git or unused gitlink content. Only the explicit UMD graft is permitted,
   independently byte/closure verified before preparation/compile and again
   at host configure and completion.
8. Clear inherited GIT_* variables for source/control Git subprocesses. Install
   the bootstrap import blocker before module execution and inspect fromlist;
   direct and from-import regressions both fail at module load.
9. RED precedes implementation. Renew device-free compile, controls and receipt
   under out/. Full tests run from a clean checkout without out/, plus ruff,
   CI and exact-head Sonar 0 unresolved / 0 hotspots / OK / matching SHA.
   No new B4-L0 proposal is written until all those checks finish. No /tidd-pr,
   no merge, rebase or amend; at most two pushes.
