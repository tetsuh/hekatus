# ADR-0023: isolate the finite RTT phase from historical smoke authority

- Status: **Accepted** — effective at owner merge
- Date: 2026-11-29

## Context

Issue #199 requests board-free preparation for a new two-card worker echo
instrument. The official five-packet smoke and its old owner scopes cannot
qualify that instrument or authorize another invocation. Issue #30's transport
and evidence gates were hardened in PRs #195/#202/#204. They must not be relaxed
or replaced by success markers from a different workload.

## Options considered

- Reuse the consumed smoke approval and interpret test duration as latency:
  rejected; both authority and measurement boundaries are wrong.
- Replace the persistent ERISC implementation: rejected; the official fabric
  worker API already supports finite echo traffic.
- Add a separately identified experimental phase with same-clock worker RTT,
  independent artifact qualification and owner approval: selected for preparation.

## Decision

B4-L0 uses pinned official strict 1D fabric and a minimal BRISC echo worker.
Both RTT endpoints are on the initiating worker. It retains raw uint64 counters,
sequence/content/completion evidence, overhead pairs and observed routes.
No calibrated one-way, host visibility, physical propagation or production
receive-path decision follows. B5/B6 remain open.

The phase preserves the existing transport/admission/Watcher/fresh raw evidence
requirements. Its new kernel/binary and phase-specific receipt cannot inherit
historical native qualification. Missing qualification or owner authority refuses
before device mapping. All raw bytes live under worktree out/. Earlier evidence,
receipts and source-bound measurement ancestors remain immutable.

## Consequences

Board-free compilation and CPU controls can qualify preparation but cannot
establish device execution or latency. New phase approval, current link/health
inputs and a clean pushed tested head remain mandatory. The first new-kernel
invocation requires Watcher and the unchanged40/50/60s caps; controls and retries
need separate decisions. The owner alone authorizes a run or merge.

## Status history

- 2026-11-29: Recorded Issue #199 preparation direction. Accepted takes effect
  only when the owner merges the carrying PR; no separate run approval implied.
