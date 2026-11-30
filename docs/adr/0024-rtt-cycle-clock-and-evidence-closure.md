# ADR-0024: bind RTT to cycle-clock observations and closed echo build evidence

- Status: **Accepted** — 2026-11-29
- Date: 2026-11-29

## Context

The first B4-L0 attempt stopped before echo creation: initialized-device API1350
was compared with idle800. Existing #121 measurements already link wall-counter
ticks to AICLK; #12/#104 establish the low/high read defect and the successful
low32/software-wrap control. The source chain and limits are documented with
pinned file/line citations in the [RTT plan](../measurements/issue199-rtt-plan.md).
The #205 review also found shared-mask controls, generic initialization artifacts
accepted as echo proof, incomplete compile rows and checkout exclusions reused
for compiler snapshot closure. No RTT sample was recorded by that attempt.

## Options considered

- Replace800 with1350, remove clock evidence or change settings: rejected;
  idle health, active API observations and counter conversion are distinct.
- Keep64-bit low/high reads because exchanges are short: rejected; the known
  defect is a read at a wrap boundary, not an exchange-duration limitation.
- Keep permissive artifact existence/checkout closure checks: rejected; unrelated
  initialization evidence and unverified snapshot additions can pass.
- Preserve ticks and observed API clocks, use low32 extension, require both echo
  identities and strict snapshots with isolated negative controls: selected.

## Decision

ADR-0023's phase, one-clock RTT boundaries, authority separation and existing
health/Watcher/caps stay in force. Raw-v2 stores software-extended uint64 values
and typed positive API AICLK observations before/after the program. Interpretation
emits ticks only and no time conversion. In-run trace coverage and a justified
frequency/uncertainty model are prerequisites for any later conversion; neither
idle800 nor initialized1350 is calibration. Light work does not exclude DVFS.

The low32 extension follows Issue120: unsigned differences, frequent polling,
and refusal on observed half-range ambiguity. Connection setup is outside the
measurement epoch. Whole missed wraps remain an explicit limitation of low32;
the external watchdog is not proof of that sampling assumption. The80M limit
remains a cycle-domain refusal budget, not a wall-time conversion.

Live judgment requires role0/role1 echo build keys with matching invocation
arguments, generated source include, BRISC object and paired dephash in the
bound manifest. Launcher and receipt use the same complete compile-row validator.
Compiler snapshots have strict closure independent of checkout exclusions; only
the explicit, independently verified UMD graft is allowed. Each control owns its
request and retains a complete normalized positive/negative request comparison,
one named factor and (for snapshot changes) complete file-inventory comparison.
Git subprocesses clear inherited GIT_* state; bootstrap dependency controls apply
before module-level imports, including fromlist imports.

## Consequences

Historical raw-v1/qualifications and #205 records stay immutable and do not
qualify this instrument. New compile/link and actual device-free bootstrap/
refusal evidence are necessary, not hardware correctness or timing proof.
No firmware, host settings, board telemetry or workload is changed/executed here.

A renewed run proposal follows full clean-checkout tests, ruff, all CI checks
and exact-head Sonar0/0/OK/matching analysis commit, never before. Fresh discovery,
new exact-head owner scope and manual gates remain required for later hardware.
No merge or run authority is supplied by this decision or its receipt.

## Status history

- 2026-11-29: Recorded the owner-requested #207/#208 board-free correction;
  Accepted takes effect only on owner merge of the carrying PR. ADR-0023 is
  supplemented, not rewritten, and no consumed approval is renewed.
