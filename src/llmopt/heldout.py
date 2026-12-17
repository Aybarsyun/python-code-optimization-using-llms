"""Held-out inputs: the referee reserves inputs that no other phase may use.

Why: for a kind whose generator ignores the seed (the size IS the input, as in ``fib(n)``), a
"fresh seed" does not make a fresh input. Before this module the referee's hidden inputs at seed
7919 repeated inputs that the run had already used: declared search cases (he55 ``fib(34)``),
inputs and examples of the behavior contract shown to the model (he59), and the search oracle's
dense sizes (15-17 of the 31 COFFE tasks). Generators can also map many sizes, kinds or seeds to
one input (he59: ``semiprime`` at 4, ``random-composite`` below about 50 and ``power-of-two`` at
4..7 all give ``4``), so the reservation is defined on the INPUT, not on (kind, size, seed).

The rule (one partition, decided per input value):

- An input's identity is the SHA-256 of its exact arguments (``argument digest``), computed in the
  worker by building the case without running any project code (action ``argument_digests``:
  ``capture_call`` / ``capture_program`` raise before the call).
- An input is **reserved** when it is not a declared case (search, validation or probe pool), not
  an edge input (what a kind builds at its two smallest legal sizes whatever the seed: the empty
  list and the like stay usable for the contract), and either
  ``stable_hash(task, digest) % RESERVE_MODULUS == 0`` (a sparse, deterministic eighth of all
  inputs, the same on every host) or it is one of the referee's hidden inputs.
- The referee's hidden inputs: per kind, a small, a middle and the largest legal size (as before);
  for each, the nearest input within a factor of two of that size (seeds 7919, 7920, ... first for
  a kind that uses its seed, then nearby sizes) that is reserved by the hash and distinct from the
  others. When none is (tiny or flat domains), the nearest non-declared input is reserved
  explicitly ("forced"). So every kind has up to three distinct hidden inputs spread small to
  large, including one near the largest size for timing, and none equals a declared case.
- Every NON-referee phase (the behavior contract's inputs and examples, the readable
  counterexamples, the search and validation oracles' generated and directed inputs including the
  largest size, generated probes and the advisor's growth ladder) uses only non-reserved inputs:
  a reserved one moves to the next seed (kinds that use the seed) or the nearest size
  (seed-insensitive kinds) whose input is not reserved.
- The referee (hidden inputs, its behavior oracle, its certificate's validation oracle) uses ONLY
  reserved inputs, and never a declared case's arguments.

Hence the referee's inputs and every other phase's generated inputs are disjoint by construction,
for every kind, at any seed. Seed-insensitive kinds (detected once per task from argument digests
at two sizes and three seeds, and reused by the oracle) only change how a reserved input is moved
(by size, since another seed gives the same input). Inputs of a kind that uses its seed change only
where they hit the reserved eighth or a hidden input (then the next seed is used).

Extended inputs (``oracle.Extended``: sizes beyond max_size, checked against the memoized
reference) follow the same rule by value; a moved one stays beyond max_size. Hidden inputs stay
on the regular domain, since they are also the referee's timing inputs.

Not covered: the oracle's coverage probes (they execute the candidate to find size boundaries but
compare nothing and show nothing), the domain preflight check (the original only), and the
small-scope prover's exhaustive proxy inputs (not domain inputs). An adapter whose ``observe``
never calls ``capture_call`` / ``capture_program`` has no argument digests: the reservation is
then ``available = False`` and is recorded as such (the referee falls back to the v1 hidden cases).
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any, Literal

from llmopt.domain import domain_case, is_domain_case
from llmopt.errors import ExecutionError
from llmopt.models import TaskSpec, WorkloadCase, WorkloadDomain
from llmopt.storage import canonical_json

# The pipeline seeds generated inputs with search.seed (default 42) and derived seeds; the
# referee's hidden inputs start at this seed (as in v1).
HIDDEN_SEED = 7919
SMALL_SIZE = 16
# One input in RESERVE_MODULUS (by its argument digest) is reserved for the referee.
RESERVE_MODULUS = 8
# Seed-insensitive kinds: the same arguments at these seeds at two sizes.
DETECT_SEEDS = (101, 202, 303)
# Alternatives tried per input: seeds (kinds that use the seed), then sizes nearest first.
SEED_STEPS = 64
NEAR_SIZES = 32
# Alternatives per round: most inputs resolve in the first round.
ROUNDS = (8, 24, 64, 256)
BATCH = 256

Role = Literal["avoid", "referee"]


def reserved_by_hash(task: str, digest: str) -> bool:
    """The sparse, deterministic part of the reservation: one input digest in RESERVE_MODULUS."""
    # Preserve the original partition key so the same inputs stay held out.
    value = hashlib.sha256(f"pyoptlab-heldout\0{task}\0{digest}".encode()).digest()
    return int.from_bytes(value[:8], "big") % RESERVE_MODULUS == 0


def case_key(case: WorkloadCase) -> str:
    return canonical_json(case.params)


def argument_digests(
    executor: Any, project: Any, cases: Iterable[WorkloadCase], cache: dict[str, str | None] | None = None,
) -> dict[str, str | None]:
    """``{case_key: digest}`` for ``cases``, built in the worker without running project code.

    A case whose input cannot be built (the adapter raised) maps to None, as does one whose
    adapter never reached ``capture_call``. Raises ExecutionError when the worker fails."""
    cache = {} if cache is None else cache
    todo: list[WorkloadCase] = []
    seen: set[str] = set()
    for case in cases:
        key = case_key(case)
        if key not in cache and key not in seen:
            seen.add(key)
            todo.append(case)
    timeout = float(getattr(getattr(executor, "config", None), "timeout_seconds", 60.0))
    stalls = 0
    while todo:
        batch, todo = todo[:BATCH], todo[BATCH:]
        response = executor.run(project, "argument_digests", {
            "cases": [case.model_dump() for case in batch], "budget_seconds": max(1.0, 0.4 * timeout),
        })
        results = response.get("results") if isinstance(response, dict) else None
        if not isinstance(results, list) or len(results) != len(batch):
            raise ExecutionError("argument_digests returned a malformed result list.")
        requeue = []
        for case, item in zip(batch, results):
            if not isinstance(item, dict) or item.get("name") != case.name:
                raise ExecutionError("argument_digests returned results out of order.")
            if item.get("skipped"):
                requeue.append(case)
            else:
                digest = item.get("digest")
                cache[case_key(case)] = digest if isinstance(digest, str) else None
        stalls = stalls + 1 if len(requeue) == len(batch) else 0
        if stalls > 2:
            raise ExecutionError("argument_digests made no progress (building one input outlasts the budget).")
        todo = requeue + todo
    return cache


def edge_inputs(
    executor: Any, project: Any, domain: WorkloadDomain, cache: dict[str, str | None] | None = None,
) -> frozenset[str]:
    """Digests of what each kind builds at its two smallest legal sizes when the seed does not
    matter there (the empty list, ``fib(0)``): never reserved, so every phase may use them."""
    sizes = sorted({domain.min_size, min(domain.max_size, domain.min_size + 1)})
    groups = [[domain_case(domain, size=size, kind=kind, seed=seed) for seed in DETECT_SEEDS]
              for kind in domain.kinds for size in sizes]
    digests = argument_digests(executor, project, [case for group in groups for case in group], cache)
    edges = set()
    for group in groups:
        values = {digests[case_key(case)] for case in group}
        if len(values) == 1 and None not in values:
            edges.add(next(iter(values)))
    return frozenset(value for value in edges if value is not None)


def detect_seed_insensitive(
    executor: Any, project: Any, domain: WorkloadDomain, cache: dict[str, str | None] | None = None,
) -> list[str]:
    """Kinds whose generator ignores the seed: identical arguments at DETECT_SEEDS at two sizes."""
    low = min(domain.max_size, max(domain.min_size, SMALL_SIZE))
    middle = min(domain.max_size, max(domain.min_size, (domain.min_size + domain.max_size) // 2))
    groups = {(kind, size): [domain_case(domain, size=size, kind=kind, seed=seed) for seed in DETECT_SEEDS]
              for kind in domain.kinds for size in sorted({low, middle})}
    digests = argument_digests(executor, project, [case for group in groups.values() for case in group], cache)
    flagged = []
    for kind in domain.kinds:
        values = [{digests[case_key(case)] for case in group} for (name, _), group in groups.items() if name == kind]
        if all(len(value) == 1 and None not in value for value in values):
            flagged.append(kind)
    return flagged


def target_sizes(domain: WorkloadDomain) -> list[int]:
    """The referee's three target sizes (v1's hidden sizes): small, a quarter of the largest, largest."""
    largest = domain.max_size
    return sorted({largest, max(domain.min_size, largest // 4), max(domain.min_size, min(largest, SMALL_SIZE))})


def _int(value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"Expected an integer size or seed, got {value!r}.")
    return value


def hidden_window(domain: WorkloadDomain, case: WorkloadCase) -> tuple[int, int]:
    """Sizes a hidden input may move to: within 12.5% (at least 2) of its target size, so the
    small, middle and large hidden inputs keep their scale (the large one is for timing)."""
    size = _int(case.params[domain.size])
    slack = max(2, size // 8)
    return max(domain.min_size, size - slack), min(domain.max_size, size + slack)


@dataclass
class Screened:
    cases: list[WorkloadCase]
    moved: dict[str, str] = field(default_factory=dict)
    dropped: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {"moved": dict(self.moved), "dropped": list(self.dropped)}


@dataclass
class HeldOut:
    """The referee's reservation for one task (see the module docstring)."""

    task: str
    domain: WorkloadDomain
    available: bool
    reason: str = ""
    insensitive: tuple[str, ...] = ()
    declared: frozenset[str] = frozenset()
    # Edge inputs: built at a kind's two smallest sizes whatever the seed; never reserved.
    exempt: frozenset[str] = frozenset()
    hidden: tuple[WorkloadCase, ...] = ()
    hidden_digests: tuple[str, ...] = ()
    forced: tuple[str, ...] = ()

    # -- the rule ---------------------------------------------------------------------------------

    def is_reserved(self, digest: str | None) -> bool:
        if digest is None or digest in self.declared or digest in self.exempt:
            return False
        return digest in self.hidden_digests or reserved_by_hash(self.task, digest)

    def accepts(self, digest: str | None, role: Role) -> bool:
        if role == "referee":
            return self.is_reserved(digest)
        return not self.is_reserved(digest)

    def arguments_sha256(self) -> str:
        """One digest over the hidden inputs' argument digests, in order (referee identity)."""
        return hashlib.sha256(canonical_json(list(self.hidden_digests)).encode()).hexdigest()

    def to_json(self) -> dict[str, Any]:
        return {
            "task": self.task, "available": self.available, "reason": self.reason,
            "reserve_modulus": RESERVE_MODULUS, "seed_insensitive_kinds": list(self.insensitive),
            "hidden_cases": [case.name for case in self.hidden], "forced": list(self.forced),
            "hidden_arguments_sha256": self.arguments_sha256() if self.available else None,
            "declared_inputs": len(self.declared), "edge_inputs": len(self.exempt),
        }

    # -- alternatives -----------------------------------------------------------------------------

    def _window(self, size: int, role: Role, high: int | None) -> tuple[int, int]:
        domain = self.domain
        if size > domain.max_size and domain.reference_max_size is not None:
            # An extended input (oracle.Extended) moves only within (max_size, reference_max_size].
            low, top = domain.max_size + 1, domain.reference_max_size
        else:
            low = domain.min_size
            top = domain.max_size if high is None else max(domain.min_size, min(domain.max_size, high))
        if role == "referee":
            # Stay at the same scale: the referee's large inputs must stay large for timing.
            return max(low, size // 2), min(top, 2 * size + 1)
        return low, top

    def _sizes(self, size: int, low: int, high: int) -> Iterator[int]:
        seen = {size}
        for step in range(1, NEAR_SIZES + 1):
            for value in (size - step, size + step):
                if low <= value <= high and value not in seen:
                    seen.add(value)
                    yield value
        power = 2 * NEAR_SIZES
        while size - power >= low or size + power <= high:
            for value in (size - power, size + power):
                if low <= value <= high and value not in seen:
                    seen.add(value)
                    yield value
            power *= 2

    def alternatives(
        self, case: WorkloadCase, role: Role, high: int | None = None, window: tuple[int, int] | None = None,
    ) -> list[WorkloadCase]:
        """Replacements for ``case`` in preference order: the next seeds (kinds that use the seed),
        then the nearest sizes (within a factor of two for the referee, or ``window``)."""
        params = case.params
        size, kind, seed = _int(params[self.domain.size]), str(params["kind"]), _int(params["seed"])
        low, top = window if window is not None else self._window(size, role, high)
        out: list[WorkloadCase] = []
        extended = size > self.domain.max_size
        if kind not in self.insensitive:
            out += [domain_case(self.domain, size=size, kind=kind, seed=(seed + step) % 2**31, extended=extended)
                    for step in range(1, SEED_STEPS + 1)]
        out += [domain_case(self.domain, size=value, kind=kind, seed=seed, extended=extended)
                for value in self._sizes(size, low, top)]
        return out

    # -- screening --------------------------------------------------------------------------------

    def screen(
        self, executor: Any, project: Any, cases: list[WorkloadCase], *, role: Role,
        cache: dict[str, str | None] | None = None, high: int | None = None,
    ) -> Screened:
        """Keep, move or drop each generated (domain) case so that it satisfies ``role``; other
        cases (declared ones) pass unchanged. A moved case keeps its position; duplicates of an
        accepted input are not used as replacements."""
        if not self.available or not cases:
            return Screened(list(cases))
        cache = {} if cache is None else cache
        domain_indices = [index for index, case in enumerate(cases) if is_domain_case(self.domain, case)]
        digests = argument_digests(executor, project, [cases[index] for index in domain_indices], cache)
        chosen: list[WorkloadCase | None] = list(cases)
        used: set[str] = set()
        pending: list[int] = []
        for index in domain_indices:
            digest = digests[case_key(cases[index])]
            if self.accepts(digest, role):
                if digest is not None:
                    used.add(digest)
            else:
                pending.append(index)
        names = {case.name for case in cases}
        walks = {index: self.alternatives(cases[index], role, high) for index in pending}
        position = dict.fromkeys(pending, 0)
        moved: dict[str, str] = {}
        for chunk in ROUNDS:
            if not pending:
                break
            batches = {}
            for index in pending:
                start = position[index]
                batches[index] = walks[index][start:start + chunk]
                position[index] = start + chunk
            argument_digests(executor, project, [case for batch in batches.values() for case in batch], cache)
            still = []
            for index in pending:
                found = None
                for option in batches[index]:
                    digest = cache.get(case_key(option))
                    if option.name not in names and digest is not None and digest not in used \
                            and self.accepts(digest, role):
                        found = option
                        used.add(digest)
                        break
                if found is not None:
                    moved[cases[index].name] = found.name
                    names.add(found.name)
                    chosen[index] = found
                elif position[index] < len(walks[index]):
                    still.append(index)
                else:
                    chosen[index] = None
            pending = still
        for index in pending:
            chosen[index] = None
        dropped = [cases[index].name for index, case in enumerate(chosen) if case is None]
        return Screened([case for case in chosen if case is not None], moved, dropped)


_CACHE: dict[str, HeldOut] = {}


def clear_cache() -> None:
    _CACHE.clear()


def build_heldout(
    executor: Any, project: Any, task: TaskSpec, *, adapter_sha256: str = "", hidden_seed: int = HIDDEN_SEED,
) -> HeldOut | None:
    """The reservation for ``task`` (None without a ``[workload.domain]``). Cached per process by
    task, adapter, domain and declared cases: it depends on the adapter's generators only.

    Raises ExecutionError when the worker fails; an adapter without argument digests gives
    ``available = False``."""
    domain = task.workload.domain
    if domain is None:
        return None
    workload = task.workload
    declared_cases = list(workload.search) + list(workload.validation) + list(workload.probes)
    key = hashlib.sha256(json.dumps([
        task.name, adapter_sha256, hidden_seed, domain.model_dump(mode="json"),
        [case.model_dump(mode="json") for case in declared_cases],
    ], sort_keys=True).encode()).hexdigest()
    if adapter_sha256 and key in _CACHE:
        return _CACHE[key]
    cache: dict[str, str | None] = {}
    declared = argument_digests(executor, project, declared_cases, cache)
    declared_digests = frozenset(value for case in declared_cases if (value := declared[case_key(case)]) is not None)
    insensitive = tuple(detect_seed_insensitive(executor, project, domain, cache))
    exempt = edge_inputs(executor, project, domain, cache)
    probe = HeldOut(task=task.name, domain=domain, available=True, insensitive=insensitive, declared=declared_digests,
                    exempt=exempt)
    hidden, digests, forced = _select_hidden(probe, executor, project, cache, hidden_seed)
    if hidden is None:
        result = HeldOut(task=task.name, domain=domain, available=False, insensitive=insensitive,
                         declared=declared_digests, exempt=exempt,
                         reason="the adapter's observe() records no argument digest (no capture_call)")
    else:
        result = HeldOut(task=task.name, domain=domain, available=True, insensitive=insensitive,
                         declared=declared_digests, exempt=exempt, hidden=tuple(hidden),
                         hidden_digests=tuple(digests), forced=tuple(forced))
    if adapter_sha256:
        _CACHE[key] = result
    return result


def _select_hidden(
    held: HeldOut, executor: Any, project: Any, cache: dict[str, str | None], seed: int,
) -> tuple[list[WorkloadCase] | None, list[str], list[str]]:
    domain = held.domain
    slots = [domain_case(domain, size=size, kind=kind, seed=seed) for kind in domain.kinds
             for size in target_sizes(domain)]
    first = argument_digests(executor, project, slots, cache)
    if any(first[case_key(case)] is None for case in slots):
        return None, [], []
    walks = [[slot, *held.alternatives(slot, "referee", window=hidden_window(domain, slot))] for slot in slots]
    hidden: list[WorkloadCase] = []
    digests: list[str] = []
    forced: list[str] = []
    used: set[str] = set()
    for walk in walks:
        fallback: tuple[WorkloadCase, str] | None = None
        found: tuple[WorkloadCase, str] | None = None
        start = 0
        for chunk in (1, *ROUNDS):
            batch = walk[start:start + chunk]
            start += chunk
            if not batch:
                break
            argument_digests(executor, project, batch, cache)
            for option in batch:
                digest = cache.get(case_key(option))
                if digest is None or digest in held.declared or digest in held.exempt or digest in used:
                    continue
                if fallback is None:
                    fallback = (option, digest)
                if reserved_by_hash(held.task, digest):
                    found = (option, digest)
                    break
            if found is not None:
                break
        pick = found or fallback
        if pick is None:
            continue
        if found is None:
            forced.append(pick[0].name)
        hidden.append(pick[0])
        digests.append(pick[1])
        used.add(pick[1])
    return hidden, digests, forced
