"""The behavior kernel: one definition of "limit", "confirmed" and "same" for every consumer
(the oracle in search, validation and the referee, the prover's confirmation, the hash-seed pass,
declared checks, the certificate's tests). ``tests/test_behavior_semantics.py`` holds them to it.

**Limit.** An exhausted process resource (recursion limit, MemoryError, threads, file
descriptors, a kill by a signal, the output limit) is never behavior. The worker classifies it
where it happens (``limit`` on ``observe_batch`` items; ``ExecutionError.kind``), so the host
never parses text. ``Failure.kind``: ``timeout``, ``limit``, ``crash`` (the worker failed
otherwise) or ``adapter`` (``observe`` raised for this input, e.g. an unencodable result).

**Confirmed.** :func:`confirm_difference`: the original alone, then alone on a padded heap (a
result that depends on object addresses changes there), each agreeing with the batch digest,
else ``OriginalUnusable``; then the candidate alone: a failure or limit is ``CandidateFailure``
(never a difference), an equal digest ``Unconfirmed``, else ``Confirmed``.

**Same.** Equal normal forms (:func:`same`; the worker digests the same form). Exception
identity ``"type"`` (v2) leaves exception messages out; ``"message"`` (v1) compares everything.
"""
from __future__ import annotations

import difflib
import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from llmopt.errors import ExecutionError
from llmopt.models import Counterexample, WorkloadCase
from llmopt.runtime.observations import exception_limit
from llmopt.runtime.observations import normal_form as normal_form
from llmopt.runtime.observations import resource_limit as resource_limit
from llmopt.storage import canonical_json

FailureKind = Literal["timeout", "limit", "crash", "adapter"]
ExceptionIdentity = Literal["message", "type"]
Side = Literal["original", "candidate"]

# Heap paddings of the original's samples alone: unpadded, then padded (see the module docstring).
ORIGINAL_PADDINGS = (0, 1)


@dataclass(frozen=True)
class Failure:
    """Why one side could not be observed on one input."""

    kind: FailureKind
    text: str

    @classmethod
    def from_error(cls, exc: ExecutionError) -> Failure:
        """A worker failure, by the error's structured kind (``crash`` when it has none)."""
        kind = exc.kind if exc.kind in ("timeout", "limit", "crash") else "crash"
        return cls(cast(FailureKind, kind), str(exc)[:300])

    @classmethod
    def from_item(cls, item: dict[str, Any]) -> Failure | None:
        """An ``observe_batch`` item's failure (``adapter``, or ``limit`` when the worker
        classified the adapter's exception as one), or None for an item with a digest."""
        if "error" not in item and isinstance(item.get("digest"), str):
            return None
        return cls("limit" if item.get("limit") else "adapter", str(item.get("error"))[:300])


@dataclass(frozen=True)
class Sample:
    """One side observed alone in a fresh process: its digest (the comparison key), or a failure."""

    key: str | None = None
    observation: Any = None
    call: dict[str, Any] | None = None
    failure: Failure | None = None
    # The worker's limit classification of the observation (None: not a limit).
    limit: str | None = None

    @classmethod
    def from_item(cls, item: dict[str, Any]) -> Sample:
        """An ``observe_batch`` item, with the worker's limit classification."""
        failure = Failure.from_item(item)
        if failure is not None:
            return cls(failure=failure)
        limit = item.get("limit")
        return cls(key=str(item["digest"]), observation=item.get("observation"), call=item.get("input"),
                   limit=str(limit) if limit else None)


@dataclass(frozen=True)
class Confirmed:
    original: Sample
    candidate: Sample


@dataclass(frozen=True)
class Unconfirmed:
    why: str


@dataclass(frozen=True)
class CandidateFailure:
    failure: Failure


@dataclass(frozen=True)
class OriginalUnusable:
    why: str


Confirmation = Confirmed | Unconfirmed | CandidateFailure | OriginalUnusable


def limit_in_text(text: str) -> str | None:
    """The resource limit a free-text log reports (a test run's stdout/stderr), or None. Only for
    output that is text by nature; observations carry the worker's classification."""
    return exception_limit(text, text)


def same(expected: Any, actual: Any, identity: ExceptionIdentity = "message") -> bool:
    """Whether two observations show the same behavior (equal normal forms)."""
    return canonical_json(normal_form(expected, identity)) == canonical_json(normal_form(actual, identity))


def observe_batch(
    executor: Any, root: Path, cases: list[WorkloadCase], *, budget_seconds: float, full: bool = False,
    hash_seed: int | None = None, heap_padding: int | None = None, exception_identity: ExceptionIdentity = "message",
    memoize: list[str] | None = None, deep_stack: bool = False, timeout: float | None = None,
) -> list[dict[str, Any]]:
    """One worker process observes ``cases`` in order (action ``observe_batch``): per case a
    ``digest`` (of the normal form) and ``limit``, an ``error``, or ``skipped``; with ``full``
    also the observation and the recorded input. Options at their defaults leave the request
    exactly as before.

    The single place behavior observations are requested: the oracle's batches, its
    confirmations and the integrity hash-seed pass all call it. ``hash_seed`` sets
    PYTHONHASHSEED for that process; ``heap_padding`` makes the worker allocate that many rounds
    of small objects first, so object addresses differ from an unpadded process. Extended inputs
    (the oracle's Extended source): ``memoize`` lists the modules the worker turns into the
    memoized reference (the original only), ``deep_stack`` raises the stack and recursion limit,
    and ``timeout`` replaces the executor's timeout for this process."""
    payload: dict[str, Any] = {"cases": [case.model_dump() for case in cases], "budget_seconds": budget_seconds,
                               "full": full, "inputs": full}
    if heap_padding is not None:
        payload["heap_padding"] = heap_padding
    if exception_identity != "message":
        payload["exception_identity"] = exception_identity
    if memoize:
        payload["memoize"] = list(memoize)
    if deep_stack:
        payload["deep_stack"] = True
    options: dict[str, Any] = {}
    if hash_seed is not None:
        options["hash_seed"] = hash_seed
    if timeout is not None:
        options["timeout"] = timeout
    response = executor.run(root, "observe_batch", payload, **options)
    results = response.get("results") if isinstance(response, dict) else None
    if not isinstance(results, list) or len(results) != len(cases):
        raise ExecutionError("observe_batch returned a malformed result list.")
    for case, item in zip(cases, results):
        if not isinstance(item, dict) or item.get("name") != case.name:
            raise ExecutionError("observe_batch returned results out of order.")
    return results


def observe_alone(
    executor: Any, root: Path, case: WorkloadCase, *, budget_seconds: float, full: bool = True,
    hash_seed: int | None = None, heap_padding: int | None = None, exception_identity: ExceptionIdentity = "message",
) -> Sample:
    """``case`` alone in a fresh worker, as a :class:`Sample` (a worker failure becomes its failure)."""
    try:
        (item,) = observe_batch(executor, root, [case], budget_seconds=budget_seconds, full=full,
                                hash_seed=hash_seed, heap_padding=heap_padding,
                                exception_identity=exception_identity)
    except ExecutionError as exc:
        return Sample(failure=Failure.from_error(exc))
    return Sample.from_item(item)


def confirm_difference(sample: Callable[[Side, int], Sample], *, reference: str | None = None) -> Confirmation:
    """THE confirmation protocol (module docstring). ``sample(side, padding)`` observes one side
    alone in a fresh process with that many rounds of heap padding; ``reference`` is the
    original's digest from an earlier batch, which every original sample must equal."""
    originals: list[Sample] = []
    for padding in ORIGINAL_PADDINGS:
        observed = sample("original", padding)
        problem = original_problem(observed, originals[0].key if originals else reference, padded=bool(originals))
        if problem is not None:
            return OriginalUnusable(problem)
        originals.append(observed)
    candidate = sample("candidate", 0)
    if candidate.failure is not None:
        return CandidateFailure(Failure(candidate.failure.kind, explain("candidate", candidate.failure)))
    if candidate.key == originals[0].key:
        return Unconfirmed("the mismatch did not reproduce when both sides were observed alone")
    if candidate.limit:
        return CandidateFailure(Failure("limit", f"the candidate hits {candidate.limit} on this input alone "
                                                 "(a resource limit, not a behavior difference)"))
    return Confirmed(original=originals[0], candidate=candidate)


def original_problem(sample: Sample, reference: str | None, *, padded: bool = False) -> str | None:
    """Why one sample of the ORIGINAL makes its input unusable, or None: it failed, it disagrees
    with ``reference`` (an earlier sample of the same input), or it records a resource limit."""
    if sample.failure is not None:
        return explain("original", sample.failure)
    if reference is not None and sample.key != reference:
        where = "alone vs alone; e.g. it depends on object addresses" if padded else "batch vs alone"
        return f"the original is not deterministic on this input ({where})"
    if sample.limit:
        return f"the original hits {sample.limit} on this input"
    return None


def explain(side: Side, failure: Failure) -> str:
    """The reason text for one side's failure on one input (the same words in every consumer)."""
    if failure.kind == "adapter":
        return f"the {side}'s adapter call failed: {failure.text}"
    if side == "original":
        return f"the original failed on this input alone: {failure.text}"
    return f"the candidate's worker failed on this input alone: {failure.text}"


def counterexample(case: WorkloadCase, expected: Any, actual: Any) -> Counterexample:
    """The v1 counterexample record: the first differing path of two observations."""
    path, left, right = _first_difference(expected, actual)
    params = canonical_json(case.params)
    left_json = "" if left is _MISSING else canonical_json(left)
    right_json = "" if right is _MISSING else canonical_json(right)
    return Counterexample(
        case_name=case.name, params_json=params[:1024], params_truncated=len(params) > 1024,
        observation_path=path[:512], path_truncated=len(path) > 512,
        expected_json=left_json[:1024], actual_json=right_json[:1024],
        expected_present=left is not _MISSING, actual_present=right is not _MISSING,
        expected_truncated=len(left_json) > 1024, actual_truncated=len(right_json) > 1024,
    )


_MISSING = object()


def _first_difference(expected: Any, actual: Any) -> tuple[str, Any, Any]:
    """Find a differing subtree without burying it behind a large common prefix."""
    path = ""
    while type(expected) is type(actual):
        if isinstance(expected, dict):
            for key in sorted(expected.keys() | actual.keys()):
                left, right = expected.get(key, _MISSING), actual.get(key, _MISSING)
                if left is _MISSING or right is _MISSING or canonical_json(left) != canonical_json(right):
                    escaped = str(key).replace("~", "~0").replace("/", "~1")
                    path += f"/{escaped}"
                    expected, actual = left, right
                    break
            else:
                break
        elif isinstance(expected, list):
            for index in range(max(len(expected), len(actual))):
                left = expected[index] if index < len(expected) else _MISSING
                right = actual[index] if index < len(actual) else _MISSING
                if left is _MISSING or right is _MISSING or canonical_json(left) != canonical_json(right):
                    path += f"/{index}"
                    expected, actual = left, right
                    break
            else:
                break
        else:
            break
    return path, expected, actual


def changed_lines(original: str, candidate: str) -> list[int]:
    """1-based candidate lines that differ from ``original`` (difflib). A pure deletion marks
    the candidate lines around it, where control flow now differs."""
    before, after = original.splitlines(), candidate.splitlines()
    lines: set[int] = set()
    matcher = difflib.SequenceMatcher(a=before, b=after, autojunk=False)
    for tag, _, _, start, end in matcher.get_opcodes():
        if tag in {"replace", "insert"}:
            lines.update(range(start + 1, end + 1))
        elif tag == "delete":
            lines.update(line for line in (start, start + 1) if 1 <= line <= len(after))
    return sorted(lines)


def stable_seed(seed: int, *parts: str) -> int:
    digest = hashlib.sha256(f"{seed}:{':'.join(parts)}".encode()).digest()
    return int.from_bytes(digest[:8], "big")
