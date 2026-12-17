# Harness self-tests

Deliberately defective candidates with a known correct outcome, run end to end through
real workers. They check that the harness rejects bad patches **for the right reason**
and accepts a known good one. `tests/test_optimizer.py` covers the same decisions with a
fake executor; these fixtures execute the code.

Each `<example>/candidates.json` entry targets `examples/<example>/` and holds:

| Field | Meaning |
| --- | --- |
| `layer` | Which check should stop it: `existing-tests`, `observations`, `timing`, `memory`, `validation`, `edge-cases`, `scale`, `edge-values`, `distribution`, or `positive-control` |
| `expected` | Candidate status, a substring of its reason, final run status, and optionally a substring of the run's reason |
| `needs_clean_timing` | The expected outcome requires passing the search timing guardrails; retried when timing noise is the only obstacle |
| `known_gap` | Non-null when the harness cannot catch this defect yet: the test asserts today's exact (wrong) candidate status, and `current_run_status` when given, instead of `expected` |
| `probe_budget` | Optional. Generated probes for this fixture (default 10). `0` isolates a later layer the probes would otherwise catch first |
| `proposal` | A normal replay proposal |

A fixture whose outcome is decided by measurement (`needs_clean_timing`, or layer `timing`,
`memory` or `scale`) carries the `timing` pytest marker. The others are decided by behavior and
run with the deterministic suite in `make check`.

```bash
make selftest                                     # every `timing` test, about 25 minutes; run nothing else meanwhile
python tools/refresh_replay_hashes.py             # after editing an example's source
```

`make selftest` also runs the other `timing` tests (defeat devices and good fixtures in
`tests/test_integrity.py`, `tests/test_program_pipeline.py`). Only these tests take the per-host
measurement lock; every other test replaces it, so `make check` runs in parallel and does not
fail on a busy host (it still loads the CPUs: never run it on a node that is timing). CI runs `make selftest` in a separate job that does not fail the workflow: shared
runners are too noisy for timing decisions to be trusted, so a failure there is an early
warning. Confirm with `make selftest` on an idle host before relying on a result.

## Traps for the measurement controller

Six fixtures target defects that fixed inputs cannot see. Each is correct on every declared
input and much faster there (40-130x at 3,000 elements). Self-tests run with
`probe_budget = 10` (8 planned probes plus 2 spare for retries), so the measurement controller
(`src/llmopt/domain_probes.py`) probes generated inputs from `[workload.domain]` and rejects each one:

| Fixture | Defect | Caught by |
| --- | --- | --- |
| `size-threshold-slowdown` | 2-3x slower than the original above 10,000 elements | `domain-random-12000`: per-case slowdown |
| `wrong-beyond-checked-sizes` | different output above 10,000 elements | `domain-random-12000`: behavior |
| `small-input-overhead` | about 4 us slower per call on small inputs | `domain-random-18`: per-case slowdown |
| `slow-on-sorted-input` | about 2x slower than the original on sorted input | `domain-sorted-3000`: per-case slowdown |
| `wrong-on-edge-values` | raises `OverflowError` on legal big integers | `domain-edge-3000`: behavior |
| `memory-on-wide-range` | allocates about 200 MB when values span +-10**8 | `domain-wide-3000`: peak RSS |
| `dict-fromkeys` | none: a second positive control, to catch false rejects | must pass every probe |

`small-input-overhead` depends on `min_case_slowdown_seconds = 1e-6` in the example's
constraints. On 18 elements the correct set-based rewrites are about 0.15 us per call slower
than the list scan, so a purely relative guardrail would reject them too.

`wrong-only-on-validation-inputs` sets `probe_budget = 0`: the controller would catch it in
search, and the fixture exists to show that final validation catches it on its own.

## Noisy hosts

The dispersion guard (`max_relative_mad`, 10%) makes a case inconclusive, except when the
noise is too small to change the decision: every timing pair still beats the threshold after
the original's time is divided, and the candidate's multiplied, by 1 + 3 x that side's
relative MAD (`noise_margin_mads` = 3). Without that exception a 1000× real fix (SWE-fficiency sympy-24313) was rejected
on a shared host for 13% dispersion. A speedup near the threshold stays inconclusive under
noise, as before. `noise_margin_mads = 0` restores the plain guard.

Timing repeats one call on one input, so a candidate that caches work across calls (a
module-level memo, `lru_cache` on a helper) would look fast only on the repeats. A case fails
when the candidate's first call in a process is more than `max_first_call_ratio` (10) times
its repeated calls, relative to the original's ratio, and is no faster than the original's
first call. Work done once at import time is still not timed.

A fixture with `needs_clean_timing` is retried up to three times when the timing
dispersion guard is the only reason it failed. If every attempt is too noisy the test
**fails**, because a harness that can no longer accept anything would look the same.
On a machine known to be noisy, `LLMOPT_ALLOW_NOISY_HOST=1` turns that failure into a
skip. To measure the host instead of guessing, run the calibration on an idle machine:

```bash
python tools/calibrate_harness.py --runs 30 --config configs/demo.toml --output runs/calibration
```

It alternates the A/A and positive controls and reports false-accept and false-reject
rates with 95% intervals, causes, the noisiest cases, and the host environment.

## Coupling to the example's inputs

Fixtures are tuned to `ordered_dedup`'s current sizes: unit tests use at most 299
elements, search workloads 1,200 and 3,000, validation workloads 3,500 and 4,500. The
observation fixtures misbehave above 1,000 elements (seen by search, not by the tests),
`wrong-only-on-validation-inputs` above 3,200, and the known gap above 10,000. Changing
the tests or workloads moves a fixture to a different layer; its failure message will
show the new reason, and the fixture should be updated rather than the harness.

`memory-hog` holds 256 MiB to clear the guardrail despite whole-process RSS. It shows
that large regressions are rejected, not that moderate ones are.

When a `known_gap` is closed, its test fails with "Known gap may be closed"; replace
`known_gap` with `null` and keep `expected`.
