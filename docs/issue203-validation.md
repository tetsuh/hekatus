# Issue 203: bounded board-free wrapper corrections

This inventory precedes implementation. Only the nine Issue 203 findings are
in scope. No device, telemetry command, daemon, native binary or image is run.
Existing measurements, archives and receipts remain unchanged.

## Invariants and planned controls

| Issue item | Invariant | Positive / single mutation / specific refusal |
| --- | --- | --- |
| 1. Watcher launch fields | Launch syntax equals the pinned Blackhole producer: mode/NOC/state, per-core enable letters, minimum-width decimal host ID and per-core subordinate state count. | Complete synthetic worker/Ethernet/DRAM rows; mutate one launch field; `watcher_dump`. |
| 2. Replay negative binding | The semantic Watcher negative binds mutated bytes through manifest, execution and review, including Watcher digest. | Accepted synthetic B; delete only one completion line and rebind fingerprints; `watcher` with matching review digest. |
| 3. Topology classification | Candidate chip/link/retrain rows cannot evade strict parsing through wrapping, indentation, extra tokens or line-separator normalization. | Accepted source-shaped report; add/change one candidate row or separator; `peer_links`, `chip_identity` or `retrain`. Unrelated legitimate logger messages remain valid. |
| 4. Modern clocks | Captures with `create_status` require a clock and both request pairs for an identified, started execution. | Complete bound clock; remove clock or one request field/pair; `dram_capture_clock`. Historical executions without the modern marker retain only historical checks. |
| 5. curl configuration | Every API invocation disables user configuration before other options. | Mock API GET/POST/DELETE; remove first `--disable` in a test control; argv assertion identifies the defect. No real daemon. |
| 6. Create/decode | No request means `not_requested` and no recorded create boundary; possibly dispatched create without identity means `unknown`. Deep JSON decode errors become `evidence_json`. | Successful mock create; expire budget during preparation or lose response; named timeout/uncertainty. Valid JSON then excessive nesting; `evidence_json`. |
| 7. Preparation test | The create-age mutation occurs during create payload serialization, not admission; no create subprocess runs. | Both-phase successful capture; advance clocks only while serializing create; `dram_launch_freshness`. Start stderr-open control unchanged. |
| 8. Watcher cap control | The over-cap negative stays monotonically ordered, independently testing the bound. | Complete dump; append 90000.000s event; `watcher_time`. |
| 9. Receipt count | Described source counts agree with the selected receipt; historical receipts are immutable. | Check actual v16 inventory and documentation before disposition; successor inventory count is checked against source hashes. |

## Source authority and boundary

Watcher grammar is derived from tt-metal commit
`d9a68815f5fcf08a5bfbffb6f1f811823fba8edd`:
`tt_metal/impl/debug/watcher_device_reader.cpp` (`Core::Create`,
`DumpRunState`, `SetEnableFlags`, `DumpLaunchMessage`),
`tt_metal/impl/debug/debug_helpers.hpp` (`get_enable_symbols_info`), and
`tt_metal/llrt/hal/tt-1xx/blackhole/bh_hal_{tensix,active_eth,idle_eth,dram}.cpp`.
Worker enables are B/b N/n T/t with four subordinate states; idle Ethernet uses
two E/e flags and one subordinate. Active Ethernet supports one E/e flag with no
subordinate or two flags with one subordinate, as configured by the pinned HAL;
DRAM uses DR/dr and no subordinate.
The host ID uses `%3d`, not arbitrary spaces or zero padding. Waypoint syntax is
not broadened into a new validation class by this issue.

`create_status` is the modern capture discriminator already emitted by the
wrapper. None of the four retained historical executions contains it. This
correction implements existing mandatory-clock provenance, not fabricated old
request times or a new timing parameter. The 60s, 1ms and 40/50/60s values stay
unchanged; ADR-0021/0022 authority and missing-raw limitations remain in force.

## Operator-authorized single correction pass after formal review

The operator authorizes only ADV-204-TOPOLOGY-RETRAIN-ROWS (item3),
ADV-204-CREATE-UNDISPATCHED-SPAWN (item6), ADV-204-WATCHER-HOST-ID-DOMAIN
(item1), and the new v17 lineage/label correction. No further formal review.

- Retrain invariant: the pinned direct row has exactly one leading tab, one
  zero-count row immediately after each UP row, and no duplicate/orphan row.
  Committed historical stdout bytes are the positive; add one tab or duplicate
  only one row and require `retrain`. Synthetic source-shaped fixtures must
  retain the same producer tab; ordinary tests never read retained out/ inputs.
- Spawn invariant: a confirmed curl startup failure leaves `not_requested` and
  no create clock pair. A timeout, failed/lost response or otherwise ambiguous
  error remains `unknown`. Capture-level controls change only the create result
  after a successful positive, for both phases and observed/device-free paths.
- Host-ID invariant: retain the existing nonnegative-token grammar, within the
  uint32 field and the pinned signed `%3d` formatter's nonnegative int32 domain;
  canonical minimum width is three, not a three-digit maximum. Historical
  Watcher bytes are the positive; change only a host-ID token and require
  `watcher_dump`. No newly admitted negative spelling is introduced.
- Record invariant: only new v17 supersedes/label text changes to v16/V17;
  historical receipts, native measurements, assets and numeric parameters stay
  byte-identical. Source/evidence fingerprints are refreshed truthfully.

Correction-pass RED: `uv run --no-sync pytest -q tests/test_issue203.py -k
review_` reported40 failed/16 passed/75 deselected before implementation:
38 behavioral failures plus two static lineage/label failures. The existing
possible-dispatch controls already passed. Sixteen additional spawn-errno cases
and four coherent replay integration cases are co-developed regression, not
fabricated pre-implementation RED. The resulting76 targeted controls pass.
Both committed historical A reports and both historical B Watcher files are
positive controls, without out/ dependencies. The real-data audit preserves all
four conclusions, eight existing refusal reasons, four earlier final-fix
controls and78 original fingerprints, and adds four coherently rebound original-
copy refusals (double-tab, duplicate/orphan retrain and out-of-domain host ID).
Spawn proof is synthetic host-only capture evidence, not an invented historical
observation of a process that never started. Raw20 loss remains unavailable.
One push is reserved for the completed pass and its validation records. There
is no further formal review or MERGE_READY claim; the owner decides any merge.

## Separately approved Sonar S6353 syntax cleanup

After the single correction pass, the operator explicitly permits one additional
push for S6353, outside the correction-round count, and no formal review. The
host-ID mutation selector is a bytes regex: its existing ASCII digit language
must not widen. Confirm/add explicit `re.ASCII` before replacing `[0-9]` with
`\d`. A historical single-row positive is changed only at its host-ID field;
full-width, Arabic-Indic, Devanagari, superscript and mixed ASCII/non-ASCII digit
tokens must remain refused as `missing positive Watcher host ID`, at this exact
selector rather than by an unrelated downstream parser. A call-site flag guard
requires explicit `re.ASCII`. Those negative behaviors already hold with the
old bytes pattern; only the explicit-flag guard is expected to be RED before
cleanup, not a newly discovered Unicode-acceptance defect. All original-data
replay results must remain identical, including the four conclusions and all
existing/current refusal and binding proofs. Native parameters/assets and
historical receipts are not modified.

## Dispositions and evidence

All production findings and the two test-isolation findings are corrected in
scope. Item 9's historical numeric premise no longer describes the final main:
V16 binds 47 sources; V17 binds 48 sources. The late #202 addition of
`tests/test_issue202_final_fix.py` accounts for 46 becoming 47. There is no
remaining 45-source statement in the current wrapper documentation. Historical
receipts and measurement documents are not rewritten; the corrected count is
recorded here and guarded against the actual inventories. V17 adds only the
Issue203 test file to the source inventory.

- Initial RED: `uv run --no-sync pytest -q tests/test_issue203.py` reported
  42 failed / 29 passed before implementation. Thirty-nine failures expose the
  listed implementation/test-isolation holes. Two deep-JSON inputs did not
  trigger recursion on Python 3.14's C decoder; the corrected controls use the
  stdlib recursive scanner explicitly. One failure was an incorrect assumption
  that the final historical inventory still had 46 sources; it actually has 47,
  so this is a factual inventory correction, not an invented production RED.
- Same-item topology prefix RED: `uv run --no-sync pytest -q
  tests/test_issue203.py -k prefix_` reported 3 failed / 72 deselected before
  correction. Candidate classification now uses the first row marker, including
  extra-token prefixes, without misclassifying an UP row's peer Unique ID.
  The existing unresolved-peer positive caught that intermediate regression.
- Corrected decode retrospective reproduction against unchanged main in an
  external checkout reported 2 failures with `RecursionError`; this confirmation
  followed implementation, and is not claimed as pre-implementation RED.
- Existing-refusal controls (including partial clock-pair removal and malformed
  mode/NOC/state) are regression coverage, not newly discovered failures.
- Watcher replay now deletes exactly the first completion line, retaining its
  valid start/device records and all other original bytes. Manifest, execution
  and separate review digests, including `watcher_sha256`, are rebound together.
  Synthetic integration observes that coherence before the semantic refusal.
- Original archive SHA256:
  `546ee991ad3a880325c54365466e654c8359de8f4ff12bfab5a987dece07dec0`.
  Originals are retained in `out/issue30`, not only temporary task storage.
  Four scoped conclusions and eight existing refusal reasons are unchanged;
  four additional #202 final-fix controls also retain their refusals. The audit
  checks 78 original files unchanged and intentionally exits 3. The twenty raw
  November 25 telemetry files remain unavailable, not validated or replaced by
  public derivatives. No audit result is admission-eligible.

Before formal review, public Sonar reported one S3776 replay-helper complexity
finding and three S5778 exception-test preparation findings. The binding check
is extracted without changing its order or conditions; test identity/decode
preparation moves outside the exception context, retaining the same inputs and
specific refusals. This is analyzer-driven behavior-preserving cleanup, not a
new behavioral RED. Focused tests, original-data audit and clean-checkout full
suite are rerun; no issue is accepted, muted or excluded.

The new receipt/qualification/audit files record final verification separately
from immutable v16 evidence. Full-suite clean-checkout and exact-head CI/Sonar
results belong to the PR/operator report; no acceptance, muting, merge-readiness
fabrication or hardware authorization follows from this qualification.
