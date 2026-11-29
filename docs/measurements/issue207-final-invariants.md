# Issue #207 / #208: final operator-authorized correction

Recorded before the new RED run. The operator permits one final push only.

1. Board-free only; no device mapping/opening, board telemetry, tt-smi write,
   workload, reset or settings change. Preserve the clock implementation and
   all historical #205 records. No formal review or merge.
2. Keep the tracked source inventory at65. The source-count regression must
   agree with program_sources() and the current documented receipt count;
   changing a tracked test also renews its receipt hash.
3. Compiler-control equality is recursively type-sensitive: bool/int/float
   substitutions are additional mutations, even where Python == says equal.
4. Strict snapshot traversal fails closed on os.walk errors. A known readable
   blob does not prove that a directory was enumerable. Test clean/listable
   positive first, then one list-permission or injected traversal-error factor.
5. Derive normalized compiler argv from each recorded argv, using only the
   producer's attempt-owned case-directory substitution. Check both control
   rows and both echo roles. Mismatched recorded/normalized argv refuses.
6. Exactly one compile-time role argument must match echo-role-0/1; the
   missing-API negative remains role0. Duplicate/wrong/missing role refuses.
7. Host configure/build rows identify their own cmake steps, not merely a
   nonempty argv. Preserve complete stream/object/dependency evidence.
8. Replace only the exact ISSUE199_COMPILE_ATTEMPT environment entry, leaving
   every other key/value unchanged, even for valid attempt names1 or scratch.
   Whole normalized Docker requests must retain their one-mount difference.
9. Cross-root CSV behavior is NOT changed. Study the pinned root-key chain and
   the fixed two-card configuration before proceeding; report and stop if that
   configuration can produce multiple roots. General heterogeneous-device
   support is not inferred from identical-device source inputs.
10. Renew affected compile/control/receipt evidence. Complete clean-checkout
    full tests and ruff BEFORE the final permitted push; after it, require all
    CI checks and Sonar0/0/OK/exact SHA before writing an approval proposal.
    Reply to the seven original threads with SHA/tests; resolve only the six
    repaired threads. Keep cross-root unresolved. List, but do not repair, any
    CodeRabbit feedback after the final push.
