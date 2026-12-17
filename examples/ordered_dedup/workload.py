import random
from pathlib import Path
from typing import Any, Callable

from llmopt.runtime.observations import capture_call

# Extreme but legal integers: zero, signs, machine-word edges and big ints.
EDGE_VALUES = [0, 1, -1, 2**31 - 1, -(2**31), 2**63 - 1, -(2**63), 2**64, -(2**64), 10**30, -(10**30)]


def _values(params: dict[str, Any]) -> list[int]:
    rng = random.Random(params["seed"])
    size = params["size"]
    kind = params.get("kind")
    if kind is None:
        # Declared cases: an absolute number of distinct values, as before.
        return [rng.randrange(-params["distinct"], params["distinct"]) for _ in range(size)]
    # Generated cases ([workload.domain]): distinct values scale with size, so the
    # duplicate rate stays the same as inputs grow.
    span = max(1, int(size * params["distinct_ratio"]))
    if kind == "random":
        return [rng.randrange(-span, span) for _ in range(size)]
    if kind in {"sorted", "reversed"}:
        return sorted((rng.randrange(-span, span) for _ in range(size)), reverse=kind == "reversed")
    if kind == "duplicates":
        return [rng.randrange(8) for _ in range(size)]
    if kind == "distinct":
        values = list(range(-(size // 2), size - size // 2))
        rng.shuffle(values)
        return values
    if kind == "edge":
        return [rng.choice(EDGE_VALUES) for _ in range(size)]
    if kind == "wide":
        # Values spread over +-10**8: same counts, very wide value range.
        return [rng.randrange(-(10**8), 10**8) for _ in range(size)]
    raise ValueError(f"Unknown input kind: {kind!r}")


def prepare(project: Path, params: dict[str, Any]) -> Callable[[], object]:
    from dedup import unique_in_order

    values = _values(params)
    return lambda: unique_in_order(values)


def observe(project: Path, params: dict[str, Any]) -> dict[str, Any]:
    from dedup import unique_in_order

    return capture_call(unique_in_order, (_values(params),))
