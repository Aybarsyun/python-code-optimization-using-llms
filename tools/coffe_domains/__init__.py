"""Legal input domains for COFFE tasks, one module per task, embedded by coffe_to_tasks.py.

Each module defines:
  DOMAIN    - [workload.domain] values: size, min_size, max_size, kinds, max_original_seconds
  generate  - generate(size, kind, rng) -> list of positional arguments for the entry point
  DOMAIN may also set element_paths (for example ["0[*]"]): where the compared elements are in
  generate's result, for the small-scope prover; the task's adapter then gets entry(project).
  DOMAIN may also set oracle_kinds (for example ["wide"]): kinds that generate also builds but
  only the behavior oracle draws (v2 runs, and the referee from REFEREE_VERSION 3). Declared
  cases, probes, the contract and hidden inputs never use them, so v1 is unchanged. "wide"
  keeps the task's structure with integers near 2**70, beyond any fixed-width representation.
  DOMAIN may also set reference = "memoize" with reference_max_size (> max_size): for a pure
  recursive original too slow beyond max_size, the oracle's Extended inputs (v2) compare sizes up
  to reference_max_size against the original's functions rebound to functools.cache. Keep the
  memoized recursion depth well under ~3,000 (CPython 3.12+ stops near 3,333) and the cache small.
and its docstring records why the task was selected. generate must return only inputs that
are legal under the task's own description, and must be deterministic for a given rng seed.
The converter copies generate's source into the task's workload.py (workers only receive that
file), so it may use only the standard library modules imported inside it.
"""
