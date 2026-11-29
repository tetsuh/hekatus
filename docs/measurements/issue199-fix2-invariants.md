# Issue199/206 second bounded correction invariants

This pass has one additional push, no board/telemetry/device workload, image or
package change, formal review, reset, merge or unapproved follow-up correction.
Refs #199; bootstrap work also addresses Issue206, raised while PR205 was open.

1. The actual production bootstrap uses only stdlib before exec, retains the
   existing identity grammar, and binds argv identity to the sealed request's
   expected identity. Check identity before preparation/output. Missing pinned
   runtime dependencies refuse before exec. The no-device/discovery-masked
   positive must reach the actual native zero-chip refusal, not a replacement
   bootstrap or a fake hardware success. Retain exact argv/environment, raw
   streams, inspected termination and ID-only cleanup for each control.
2. Compiler object/dependency filenames have one constant each; no suppression.
3. Build includes use readonly verified snapshots, not mutable original include
   roots. Verify tracked bytes and reject extra files (including Git-ignored
   headers) before snapshot creation and again inside the sandbox before any
   compile. Git metadata/unused gitlinks are never copied into the include tree.
   Original ignored fixture shadow must refuse before configure/compiler launch.
4. Both launcher completion and later qualification use one strict provenance
   validator: exact COMPILE_INPUTS digests, pinned source/dependency inventories,
   positive integer verification counts and closed-input evidence are mandatory.
   Missing fields never imply success, even with exit0/all_passed=true.
5. Every mounted build dependency is copied only after pinned tracked-byte and
   closure checks, including GoogleTest at the existing build-receipt pin.
   Verify snapshot bytes before configure and after build, record verification
   in the report, and require it at completion/receipt qualification. Header
   byte edits, ignored extras, wrong pins or absent provenance refuse explicitly.
6. Positives and single-mutation negatives precede implementation. Test-first
   failures versus missing-new-helper scaffolding are reported honestly. Full
   clean-checkout tests, no-device compile, ruff and exact-head CI/Sonar precede
   completion; only the three approved new threads are replied/resolved. Later
   comments are listed, not applied; startup or false-verdict blockers stop.

B4-L0 remains an approval proposal only. Fresh A and the first new-kernel B4-L0
are distinct one-use approval units with inherited gates and Watcher40/50/60s.
No implicit retry, overhead subtraction, RTT/2, B5/B6 or timing result.
