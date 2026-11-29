# Issue199: operator-authorized seven-finding correction

This is one board-free correction pass, authorized by the operator after the
preparation report. No physical invocation, formal review, reset, firmware,
telemetry or merge is authorized. One push only after local qualification.

## Invariants fixed before RED

1. Compile both programs for their actual unit MeshDevices before launching
   either worker. Use the pinned official CompileProgram API; later fixture
   enqueue must hit the same program/build-key compile cache. No cross-attempt
   cache prewarm. JIT cannot consume the worker receive deadline or RTT.
2. Live judgment requires nonempty, fingerprint-bound invocation arguments,
   generated inputs, objects, dependency hashes, mapping configuration and
   runtime layout. Coherently removing storage AND manifest entries refuses.
   Dependency evidence follows the pinned producer: .d is converted into
   .dephash and removed, so do not demand a file the producer deletes.
3. Before any compilation, verify clean pinned TT-Metal/UMD on the host and
   verify their actual bytes against frozen Git tree inventories inside the
   no-device sandbox. An edited fixture or UMD header refuses before build.
   A later clean checkout cannot establish bytes used by an earlier build.
4. Compile-launch success requires confirmed exited state, successful attach,
   zero integer exit and this attempt's source-bound passing report/binary.
   Created/nonrunning/exit0 alone is not completion.
5. Open exclusive raw stdout/stderr files before each compiler/CMake spawn.
   A timeout remains failure and retains already-written diagnostics.
6. Validate/save the returned container ID before response publication and
   place publication inside ID-only cleanup's try/finally. Never remove an
   unidentified or unrelated container.
7. Preserve both overhead arrays and add each card's min/median/max. Never
   subtract these values from RTT samples or infer calibrated one-way time.

## Validation shape

Every refusal control starts with a positive, mutates one property, checks a
specific reason, and restores the positive where useful. Tests use synthetic or
committed data, not retained out/. The cold-JIT ordering helper is exercised by
a CPU C++ callback harness and the real host link is requalified device-free.
All26 prior device compile cases and the one-symbol negative are repeated.
Raw evidence stays under worktree out/. Historical proofs/receipts are immutable;
this PR's unmerged successor metadata is renewed with the corrected sources.
