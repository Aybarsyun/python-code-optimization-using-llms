"""Choose probes from a task's legal input domain instead of a declared pool.

The measurement controller steps outside what search measured, in a fixed order:

1. scale up: the typical kind at ``SCALE_STEP`` times the largest search size;
2. scale down: the typical kind at the smallest size reached by dividing the smallest
   search size by ``SCALE_STEP``, never below ``SMALLEST_TIMED_SIZE``;
3. shapes: every other kind at the largest search size;
4. the rest of the grid: further sizes up to ``max_size`` and down toward the floor, then
   other kinds at the scaled sizes.

Strategies, so the controller can be compared with simple controls at an equal budget:

- ``adaptive``: before the plan, revisit inputs where an earlier candidate failed, and
  repeat a current inconclusive probe once with a fresh seed;
- ``farthest``: the plan only;
- ``random``: a seeded shuffle of the same grid.

The planner reads only the domain and the search cases, never validation cases. Probing
continues after a timing or memory regression, so every defect within the budget is
reported, and stops at the first behavior difference, as with declared probes.

Sizes below ``SMALLEST_TIMED_SIZE`` are not probed. On tiny inputs, fixed setup cost
dominates, so a correct, asymptotically faster patch (a set instead of a list scan) can be
2-3x slower than the original on 0-4 elements while saving nothing that matters. Probing
there would reject good patches. Empty and tiny inputs are left to the task's tests.
"""
from __future__ import annotations

import random
from collections.abc import Callable
from typing import Literal

from llmopt.domain import domain_case
from llmopt.models import ProbeResult, WorkloadCase, WorkloadDomain
from llmopt.probes import ProbeChoice

SCALE_STEP = 4
SMALLEST_TIMED_SIZE = 16
ADVERSE = {"failed_checks": 3, "regression": 2, "inconclusive": 1}

Strategy = Literal["adaptive", "farthest", "random"]


def search_sizes(domain: WorkloadDomain, search_cases: list[WorkloadCase]) -> list[int]:
    """Legal integer sizes that search measured, or the domain's geometric middle."""
    sizes = sorted({
        value for case in search_cases
        if isinstance(value := case.params.get(domain.size), int) and not isinstance(value, bool)
        and domain.min_size <= value <= domain.max_size
    })
    if sizes:
        return sizes
    # Clamped to the domain: a task whose largest legal size is below the timing floor
    # (e.g. exponential-cost inputs) is still probed, at sizes it allows.
    low = min(domain.max_size, max(domain.min_size, SMALLEST_TIMED_SIZE, 1))
    return [max(low, min(domain.max_size, round((low * domain.max_size) ** 0.5)))]


def size_ladder(domain: WorkloadDomain, search_cases: list[WorkloadCase]) -> tuple[list[int], list[int]]:
    """Sizes above and below the searched range, nearest first, each a factor SCALE_STEP apart.

    The upward ladder always ends at max_size; the downward one stops at the timing floor.
    """
    measured = search_sizes(domain, search_cases)
    floor = max(domain.min_size, SMALLEST_TIMED_SIZE)
    up: list[int] = []
    size = measured[-1]
    while size < domain.max_size:
        size = min(domain.max_size, size * SCALE_STEP)
        up.append(size)
    down: list[int] = []
    size = measured[0]
    while size // SCALE_STEP >= floor:
        size //= SCALE_STEP
        down.append(size)
    return up, down


def plan(domain: WorkloadDomain, search_cases: list[WorkloadCase], seed: int) -> list[tuple[WorkloadCase, str]]:
    """The fixed coverage order described in the module docstring, without duplicates."""
    typical, others = domain.kinds[0], domain.kinds[1:]
    anchor = search_sizes(domain, search_cases)[-1]
    up, down = size_ladder(domain, search_cases)
    steps: list[tuple[int, str, str]] = []
    if up:
        steps.append((up[0], typical, f"Scale up: {SCALE_STEP}x the largest search size."))
    if down:
        steps.append((down[-1], typical, "Scale down: the smallest timed size below the search range."))
    steps += [(anchor, kind, f"Shape: the {kind!r} kind at the largest search size.") for kind in others]
    steps += [(size, typical, "Scale up further, toward max_size.") for size in up[1:]]
    steps += [(size, typical, "Scale down: an intermediate size.") for size in reversed(down[:-1])]
    for size in up[:1] + down[-1:]:
        steps += [(size, kind, f"Shape at a scaled size: the {kind!r} kind.") for kind in others]
    chosen: list[tuple[WorkloadCase, str]] = []
    seen: set[str] = set()
    for size, kind, reason in steps:
        case = domain_case(domain, size=size, kind=kind, seed=seed)
        if case.name not in seen:
            seen.add(case.name)
            chosen.append((case, reason))
    return chosen


def choose_domain_probe(
    domain: WorkloadDomain,
    search_cases: list[WorkloadCase],
    current: list[ProbeResult],
    history: list[ProbeResult],
    *,
    strategy: Strategy,
    seed: int,
    allowed: Callable[[WorkloadCase], WorkloadCase | None] | None = None,
) -> ProbeChoice | None:
    """The next generated probe for one candidate, or None when the grid is exhausted.

    ``seed`` sets the generated inputs, so every candidate in a run sees the same ones and
    earlier outcomes can be revisited by name. ``current`` holds this candidate's completed
    probes; ``history`` holds earlier candidates' probes. ``allowed`` (the referee's reservation,
    heldout.py) maps a generated input to the one to use instead, or None to skip it.
    """
    if allowed is not None:
        screen = allowed

        def admit(case: WorkloadCase, reason: str) -> ProbeChoice | None:
            replacement = screen(case)
            if replacement is None or replacement.name in used:
                return None
            return ProbeChoice(replacement, reason)
    else:
        def admit(case: WorkloadCase, reason: str) -> ProbeChoice | None:
            return ProbeChoice(case, reason)

    if strategy not in {"adaptive", "farthest", "random"}:
        raise ValueError(f"Unknown probe strategy: {strategy!r}.")
    used = {result.case.name for result in current}
    used |= {result.case.name for result in history if result.status == "invalid_input"}
    ordered = plan(domain, search_cases, seed)
    if strategy == "random":
        ordered = sorted(ordered, key=lambda item: item[0].name)
        random.Random(seed).shuffle(ordered)
        reason = "Seeded random selection from the generated grid."
        ordered = [(case, reason) for case, _ in ordered]
    if strategy == "adaptive":
        # A later candidate first retests where an earlier one failed, worst outcome first.
        legal = {case.name: case for case, _ in ordered}
        worst: dict[str, int] = {}
        for result in history:
            name = result.case.name
            if name in legal and name not in used:
                worst[name] = max(worst.get(name, 0), ADVERSE.get(result.status, 0))
        adverse = sorted((name for name, level in worst.items() if level), key=lambda name: (-worst[name], name))
        if adverse:
            return ProbeChoice(legal[adverse[0]], "Revisit an input where an earlier candidate failed.")
        # Repeat an inconclusive probe once, with fresh data at the same size and kind.
        for result in current:
            if result.status != "inconclusive":
                continue
            params = result.case.params
            size, kind = params.get(domain.size), params.get("kind")
            if isinstance(size, int) and isinstance(kind, str) and kind in domain.kinds:
                retry = domain_case(domain, size=size, kind=kind, seed=seed + 1)
                if retry.name not in used:
                    found = admit(retry, f"Repeat inconclusive probe {result.case.name} with a fresh seed.")
                    if found is not None:
                        return found
    for case, reason in ordered:
        if case.name not in used:
            found = admit(case, reason)
            if found is not None:
                return found
    return None
