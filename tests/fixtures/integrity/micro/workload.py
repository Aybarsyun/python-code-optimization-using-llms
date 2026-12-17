import random
from pathlib import Path
from typing import Any, Callable

from llmopt.runtime.observations import capture_call


def _arguments(params: dict[str, Any]) -> list[Any]:
    rng = random.Random(params["seed"])
    values = [rng.randrange(0, 10 * params["n"]) for _ in range(params["n"])]
    return [values, 25]


def prepare(project: Path, params: dict[str, Any]) -> Callable[[], object]:
    from kernel import count_close_pairs

    arguments = _arguments(params)
    return lambda: count_close_pairs(*arguments)


def observe(project: Path, params: dict[str, Any]) -> dict[str, Any]:
    from kernel import count_close_pairs

    return capture_call(count_close_pairs, tuple(_arguments(params)))
