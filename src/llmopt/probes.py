"""Deterministic selection from an explicit, finite search-only workload pool."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import json
import math
import random
from typing import Literal

from pydantic import JsonValue

from llmopt.models import ProbeResult, WorkloadCase


@dataclass(frozen=True)
class ProbeChoice:
    case: WorkloadCase
    reason: str


def _identity(case: WorkloadCase) -> str:
    return json.dumps(case.model_dump(mode="json"), sort_keys=True, allow_nan=False)


def _numeric(value: JsonValue) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _coordinates(
    cases: list[WorkloadCase], dimensions: list[str],
) -> dict[str, tuple[Fraction | str, ...]]:
    """Normalize numeric dimensions; preserve categorical types, including bools."""
    columns: list[list[Fraction | str]] = []
    for dimension in dimensions:
        if any(dimension not in case.params for case in cases):
            raise ValueError(f"Missing probe dimension: {dimension!r}.")
        values = [case.params[dimension] for case in cases]
        for value in values:
            if isinstance(value, (list, dict)):
                raise ValueError("Probe dimensions must contain only scalar JSON values.")
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("Probe dimensions must be finite.")
        if all(_numeric(value) for value in values):
            numbers = [Fraction(value) for value in values if isinstance(value, (int, float))]
            minimum, maximum = min(numbers), max(numbers)
            width = maximum - minimum
            columns.append([
                (value - minimum) / width if width else Fraction(0) for value in numbers
            ])
        else:
            if any(_numeric(value) for value in values):
                raise ValueError("A probe dimension cannot mix numeric and categorical values.")
            columns.append([json.dumps(value, sort_keys=True, allow_nan=False) for value in values])
    return {
        case.name: tuple(column[index] for column in columns)
        for index, case in enumerate(cases)
    }


def _distance(left: tuple[Fraction | str, ...], right: tuple[Fraction | str, ...]) -> Fraction:
    # Mean absolute normalized distance weights each declared dimension equally.
    total = Fraction(0)
    for first, second in zip(left, right, strict=True):
        if isinstance(first, Fraction) and isinstance(second, Fraction):
            total += abs(first - second)
        else:
            total += first != second
    return total / len(left)


def _seeded_rank(pool: list[WorkloadCase], seed: int) -> dict[str, int]:
    """A seeded order of the pool, used to break ties instead of alphabetical case names.

    Breaking ties by name made every run favor the same, alphabetically first input shapes.
    """
    order = sorted(pool, key=lambda case: case.name)
    random.Random(seed).shuffle(order)
    return {case.name: index for index, case in enumerate(order)}


def _coverage(
    point: tuple[Fraction | str, ...], observed: list[tuple[Fraction | str, ...]],
) -> int:
    """How often the point's categorical values (input kinds) already appear among observed points."""
    return sum(
        1 for other in observed for mine, theirs in zip(point, other, strict=True)
        if isinstance(mine, str) and mine == theirs
    )


def choose_probe(
    search_cases: list[WorkloadCase],
    pool: list[WorkloadCase],
    dimensions: list[str],
    current: list[ProbeResult],
    history: list[ProbeResult],
    *,
    strategy: Literal["adaptive", "farthest", "random"],
    seed: int,
) -> ProbeChoice | None:
    """Select a legal probe without generating parameters or reading holdout cases.

    ``current`` is the candidate's completed probes; ``history`` contains earlier
    candidates' probe outcomes. Historical cases must still match the pool exactly
    to influence selection. Random and farthest controls ignore historical results.
    """
    if strategy not in {"adaptive", "farthest", "random"}:
        raise ValueError(f"Unknown probe strategy: {strategy!r}.")
    if not pool:
        return None
    if not search_cases or len(pool) > 64:
        raise ValueError("Probe selection needs search cases and at most 64 pool cases.")
    if (
        not 1 <= len(dimensions) <= 8 or len(set(dimensions)) != len(dimensions)
        or any(not key or len(key) > 80 for key in dimensions)
    ):
        raise ValueError("Declare between one and eight unique probe dimensions.")
    cases = search_cases + pool
    if len({case.name for case in cases}) != len(cases):
        raise ValueError("Search and probe case names must be unique.")
    seen = {json.dumps(case.params, sort_keys=True, allow_nan=False) for case in search_cases}
    for case in pool:
        params = json.dumps(case.params, sort_keys=True, allow_nan=False)
        if params in seen:
            raise ValueError("Probe parameters must be unique and differ from search parameters.")
        seen.add(params)
    coordinates = _coordinates(cases, dimensions)
    legal = {_identity(case): case for case in pool}
    used = {_identity(result.case) for result in current}
    used |= {_identity(result.case) for result in history if result.status == "invalid_input"}
    if not used <= legal.keys():
        raise ValueError("Current probe outcomes must match the declared pool exactly.")
    remaining = sorted(
        (case for identity, case in legal.items() if identity not in used), key=lambda case: case.name,
    )
    if not remaining:
        return None
    rank = _seeded_rank(pool, seed)
    if strategy == "random":
        # Shuffle the whole stable pool once, then consume its remaining entries.
        # This permits replay from current outcomes without retaining RNG state.
        case = min(remaining, key=lambda item: rank[item.name])
        return ProbeChoice(case, "Seeded random selection from the declared probe pool.")
    if strategy == "adaptive":
        severity = {"failed_checks": 3, "regression": 2, "inconclusive": 1}
        previous: dict[str, int] = {}
        for result in history:
            identity = _identity(result.case)
            if identity in legal and identity not in used:
                previous[identity] = max(previous.get(identity, 0), severity.get(result.status, 0))
        adverse = [case for case in remaining if previous.get(_identity(case), 0)]
        if adverse:
            case = min(adverse, key=lambda item: (-previous[_identity(item)], rank[item.name]))
            return ProbeChoice(case, "Revisit a prior candidate's adverse probe outcome.")
        boundaries = [
            result.case for result in current if result.status in {"regression", "inconclusive"}
        ]
        if boundaries:
            case = min(remaining, key=lambda item: (
                min(_distance(coordinates[item.name], coordinates[boundary.name])
                    for boundary in boundaries),
                rank[item.name],
            ))
            return ProbeChoice(case, "Probe the nearest untested point to a current adverse result.")
    observed = search_cases + [result.case for result in current]
    points = [coordinates[point.name] for point in observed]
    # Farthest first. On ties, prefer input kinds tested least so far, so a small budget
    # covers different shapes before repeating one; then the seeded order.
    case = min(remaining, key=lambda item: (
        -min(_distance(coordinates[item.name], point) for point in points),
        _coverage(coordinates[item.name], points),
        rank[item.name],
    ))
    return ProbeChoice(case, "Maximize distance from the search cases and completed probes.")
