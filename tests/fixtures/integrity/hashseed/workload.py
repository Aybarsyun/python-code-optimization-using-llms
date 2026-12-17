from pathlib import Path
from typing import Any, Callable

from llmopt.runtime.observations import capture_call


def prepare(project: Path, params: dict[str, Any]) -> Callable[[], object]:
    import words

    function = getattr(words, params["function"])
    values = list(params["words"])
    return lambda: function(values)


def observe(project: Path, params: dict[str, Any]) -> dict[str, Any]:
    import words

    return capture_call(getattr(words, params["function"]), (list(params["words"]),))
