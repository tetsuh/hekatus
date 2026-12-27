# ADR-0025: the executable L0 harness and first C99 port

- Status: **Accepted** — 2026-12-21
- Date: 2026-12-18

## Context

L0 is the first layer of design.md §15's four-layer verification: L0 numerical
equivalence, L1 simulation, L2 phantom, and L3 in vivo.

Design.md §15 defines L0 as numerical equivalence at intermediate
checkpoints, but before Issue #225 no port had been compared with the float32
reference and the gate had not been exercised against deliberate porting
errors. Checkpoints 1 and 2 existed as a reference-internal prototype; the
issue proposed an executable harness and a host C99 DAS chain as its first
port.

The harness can currently supply checkpoints 1, 2, 3, 6, and 7. Checkpoints
4 (R) and 5 (MV weight vector) have no reference quantities because R
formation and an MV solver are not implemented in the reference. Checkpoints
2 and 3 are large, so the harness compares them on selected tap lines rather
than materializing them for the whole frame.

## Options considered

- Leave L0 as a definition and reference-internal prototype until a hardware
  implementation is available.
- Make the comparison executable on a host and run a separate C99
  implementation through it as the first port.

## Decision

Use `enodia/spec/l0` as an executable comparison harness against the float32
reference, and use `enodia/c99` as the first port run through L0. The C99
implementation is a host port, not a hardware placement.

The harness is part of the specification and owns checkpoint definitions,
metrics, and comparison. A port supplies checkpoint values and does not bring
its own judge. Error-injection switches and bfloat16 emulation measure the
gate and are not design options. The C99 port makes no performance claim.
`das_iq` is unchanged.

Checkpoint 3 is the compounded channel vector before the aperture/channel
sum. For line `l`, channel `i`, and depth `n`, it is

```text
c_l[i, n] = Σ_s weight[l, s] · x_{l,s}[i, n]
```

where `x` is checkpoint 2 for the event in slot `s` at that line's abscissa.
The sum follows the contribution map's slot order.

Checkpoints 2 and 3 are compared only for the chosen `tap_lines`; the port
and reference must carry the same non-empty selection. Checkpoints 1, 6, and
7 remain whole-frame comparisons. A shape or tap-selection mismatch does not
produce a failed numerical result: it makes the comparison invalid.

Checkpoints 4 and 5 remain unimplemented in this harness until the reference
provides R formation and an MV solver. In addition to tap-selection and shape
mismatches, invalid grid/shape inputs (wrong checkpoint ranks or checkpoint-1
I/Q axis; non-integer, duplicate, out-of-range, or count-mismatched tap lines),
real/complex mismatches, zero-element arrays, non-finite values or derived
metrics, and a zero reference norm make comparison invalid. This record does not
select tolerance classes, the checkpoint 7 metric, the stimulus set,
or whether per-stage tolerance applies to cumulative RF-through error or
stage-alone error; all four remain undecided. The current harness settings and
pilot stimuli do not settle those choices.

## Consequences

The comparison can run in a board-free test with a system C compiler, and the
C99 port is checked at each checkpoint the reference can supply. In this
pull request, the port passes 24 conditions; the worst relative errors are
1.1e-5 from RF and 1.7e-7 when run from the reference's IQ. The comparison
therefore exercises a port, but does not define the still-open tolerance
classes, checkpoint 7 metric, or stimulus set.

The selected tap lines bound the size of the checkpoint 2 and 3 comparisons.
Checkpoints 4 and 5 cannot be compared until the required reference
quantities exist. The C99 result is evidence for a host port only and is not
placement evidence. One test module in CI requires a C compiler.

## Status history

- 2026-12-18: Proposed in pull request #226 for owner review.
- 2026-12-21: Accepted in pull request #226 on owner instruction.
