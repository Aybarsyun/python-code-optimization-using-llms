import json
import random
from pathlib import Path
from typing import Any, Callable

from llmopt.runtime.observations import capture_call


def _event(rng: random.Random, kind: str, user: str) -> dict[str, Any]:
    return {"kind": kind, "user": user, "amount": rng.randrange(-10, 200)}


def _generated(params: dict[str, Any]) -> list[dict[str, Any]]:
    """Events for [workload.domain] inputs; kinds and users scale with size."""
    rng = random.Random(params["seed"])
    size, kind = params["size"], params["kind"]
    kinds = max(1, int(size * params["kind_ratio"]))
    users = max(1, int(size * params["user_ratio"]))
    if kind == "random":
        return [_event(rng, f"event-{rng.randrange(kinds)}", f"user-{rng.randrange(users)}") for _ in range(size)]
    if kind == "one-kind":
        return [_event(rng, "event-0", f"user-{rng.randrange(users)}") for _ in range(size)]
    if kind == "all-kinds":
        return [_event(rng, f"event-{index}", f"user-{rng.randrange(users)}") for index in range(size)]
    if kind == "one-user":
        return [_event(rng, f"event-{rng.randrange(kinds)}", "user-0") for _ in range(size)]
    if kind == "edge":
        # Legal but unusual: integer-convertible amounts as strings, floats and big ints,
        # non-ASCII names, extra fields and varying key order.
        events = []
        for _ in range(size):
            amount = rng.choice([rng.randrange(-10, 200), str(rng.randrange(-10, 200)), float(rng.randrange(50)),
                                 10**20, -(10**20), " 7", "-0"])
            event = {"kind": rng.choice(["é", "日本", "a b", "", f"event-{rng.randrange(kinds)}"]),
                     "user": rng.choice(["ü", "", "user-0", f"user-{rng.randrange(users)}"]),
                     "amount": amount, "extra": rng.random() < 0.3}
            items = list(event.items())
            rng.shuffle(items)
            events.append(dict(items))
        return events
    raise ValueError(f"Unknown input kind: {kind!r}")


def _lines(params: dict[str, Any]) -> list[str]:
    if "kind" in params:
        return [json.dumps(event) for event in _generated(params)]
    rng = random.Random(params["seed"])
    return [json.dumps({
        "kind": f"event-{rng.randrange(params['kinds'])}",
        "user": f"user-{rng.randrange(params['users'])}",
        "amount": rng.randrange(-10, 200),
    }) for _ in range(params["size"])]


def prepare(project: Path, params: dict[str, Any]) -> Callable[[], object]:
    from eventstats import summarize

    lines = _lines(params)
    return lambda: summarize(lines)


def observe(project: Path, params: dict[str, Any]) -> dict[str, Any]:
    from eventstats import summarize

    # Generated inputs reach 12,000 lines; digest large values to stay within the
    # worker's output limit. Declared cases keep full observations.
    return capture_call(summarize, (_lines(params),), compact_over=200_000 if "kind" in params else None)
