"""Generated inputs from a task's legal domain, and a check that the domain is usable.

The check runs the ORIGINAL code through the normal worker on every kind (oracle kinds too) at
the smallest and largest legal size. It fails when an input cannot be built, when building it twice
gives different behavior, or when the original takes too long at the largest size to be
probed affordably. Exceptions raised by the original are reported, not failed: some legal
inputs do raise, and an optimized version must raise the same way. A domain with a memoized
``reference`` also gets the oracle's premise check (the reference must give the original's
behavior on the regular domain) and one timed call of the reference at ``reference_max_size``
per kind.
"""
from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import Any, Literal

from llmopt.errors import ExecutionError
from llmopt.execution import Executor
from llmopt.models import ProjectSpec, Record, WorkloadCase, WorkloadDomain
from llmopt.storage import canonical_json

CHECK_SEEDS = (0, 1)


def domain_case(
    domain: WorkloadDomain, *, size: int, kind: str, seed: int, extended: bool = False,
) -> WorkloadCase:
    """One generated input. ``extended`` allows sizes up to the domain's ``reference_max_size``
    (the oracle's Extended source: the original is observed there through its reference)."""
    top = domain.reference_max_size if extended and domain.reference_max_size is not None else domain.max_size
    if not domain.min_size <= size <= top:
        raise ValueError(f"Size {size} is outside the legal domain [{domain.min_size}, {top}].")
    if not domain.has_kind(kind):
        raise ValueError(f"Unknown domain kind {kind!r}; declared kinds are {domain.kinds}"
                         + (f" and oracle kinds {domain.oracle_kinds}." if domain.oracle_kinds else "."))
    params: dict[str, Any] = {**domain.fixed, domain.size: size, "kind": kind, "seed": seed}
    return WorkloadCase(name=f"domain-{kind}-{size}-s{seed}", params=params)


def reference_modules(project: ProjectSpec) -> list[str]:
    """The editable modules' import names: what the worker memoizes for a domain's reference."""
    names: list[str] = []
    for relative in project.editable:
        path = PurePosixPath(relative)
        if path.suffix != ".py":
            continue
        for root in project.import_roots:
            try:
                parts = path.with_suffix("").relative_to(PurePosixPath(root)).parts
            except ValueError:
                continue
            parts = parts[:-1] if parts and parts[-1] == "__init__" else parts
            if parts and ".".join(parts) not in names:
                names.append(".".join(parts))
            break
    return names


def reference_premise_cases(domain: WorkloadDomain, kinds: list[str], seeds: tuple[int, ...]) -> list[WorkloadCase]:
    """The regular inputs on which a memoized reference must agree with the original: every kind,
    the doubling ladder of sizes, each seed (a seed-insensitive kind needs one)."""
    from llmopt.oracle import ladder_sizes

    return [domain_case(domain, size=size, kind=kind, seed=seed) for kind in kinds
            for size in ladder_sizes(domain.min_size, domain.max_size) for seed in seeds]


def is_domain_case(domain: WorkloadDomain | None, case: WorkloadCase) -> bool:
    """Whether ``case`` is exactly what ``domain_case`` builds for its own size, kind and seed
    (an extended size too).

    Declared cases carry no ``kind``, so this never matches a declared validation case.
    """
    if domain is None:
        return False
    params = case.params
    size, kind, seed = params.get(domain.size), params.get("kind"), params.get("seed")
    if not all(isinstance(value, int) and not isinstance(value, bool) for value in (size, seed)):
        return False
    if not isinstance(kind, str):
        return False
    try:
        rebuilt = domain_case(domain, size=size, kind=kind, seed=seed, extended=True)  # type: ignore[arg-type]
    except ValueError:
        return False
    return canonical_json(rebuilt.model_dump()) == canonical_json(case.model_dump())


class DomainCheck(Record):
    case: WorkloadCase
    status: Literal["ok", "error", "nondeterministic", "too_slow", "reference_differs"]
    detail: str = ""
    raises: str | None = None
    original_seconds: float | None = None


class DomainReport(Record):
    task: str
    passed: bool
    checks: list[DomainCheck]
    typical_seconds_at_max: float | None
    max_original_seconds: float


def check_domain(
    task: str, domain: WorkloadDomain, executor: Executor, project: Path, *, modules: list[str] | None = None,
) -> DomainReport:
    """Every kind (oracle kinds too) at both extreme sizes; one timed call at the largest size of
    the typical kind and of each oracle kind (the oracle's directed inputs include that size).
    With a ``reference`` (``modules``: the editable modules to memoize), its premise and its
    timing at ``reference_max_size``."""
    checks: list[DomainCheck] = []
    sizes = sorted({domain.min_size, domain.max_size})
    oracle_kinds = list(domain.oracle_kinds or [])
    for kind in [*domain.kinds, *oracle_kinds]:
        for size in sizes:
            for seed in CHECK_SEEDS:
                checks.append(_check_case(domain_case(domain, size=size, kind=kind, seed=seed), executor, project))
    typical_seconds: float | None = None
    for kind in [domain.kinds[0], *oracle_kinds]:
        case = domain_case(domain, size=domain.max_size, kind=kind, seed=CHECK_SEEDS[0])
        check = _time_case(case, executor, project, domain.max_original_seconds)
        checks.append(check)
        if kind == domain.kinds[0]:
            typical_seconds = check.original_seconds
    if domain.reference is not None:
        checks += _check_reference(domain, executor, project, modules or [])
    return DomainReport(
        task=task, passed=all(item.status == "ok" for item in checks), checks=checks,
        typical_seconds_at_max=typical_seconds, max_original_seconds=domain.max_original_seconds,
    )


def _time_case(case: WorkloadCase, executor: Executor, project: Path, limit: float) -> DomainCheck:
    try:
        response = executor.run(project, "bench", {"case": case.model_dump(), "phase": "search"})
        seconds = float(response["seconds"])
    except (ExecutionError, KeyError, TypeError, ValueError) as exc:
        return DomainCheck(case=case, status="error", detail=f"timing failed: {str(exc)[:500]}")
    return DomainCheck(
        case=case, status="ok" if seconds <= limit else "too_slow", original_seconds=seconds,
        detail=f"one call of the original takes {seconds:.3g} s at the largest size (limit {limit:g} s)",
    )


def _check_case(case: WorkloadCase, executor: Executor, project: Path) -> DomainCheck:
    try:
        first = executor.run(project, "observe", {"case": case.model_dump()})["observation"]
        second = executor.run(project, "observe", {"case": case.model_dump()})["observation"]
    except (ExecutionError, KeyError) as exc:
        return DomainCheck(case=case, status="error", detail=f"could not build or observe: {str(exc)[:500]}")
    if canonical_json(first) != canonical_json(second):
        return DomainCheck(case=case, status="nondeterministic", detail="two builds of one case behaved differently")
    exception = first.get("exception") if isinstance(first, dict) else None
    raises = exception.get("type") if isinstance(exception, dict) else None
    return DomainCheck(case=case, status="ok", raises=raises)


def _check_reference(domain: WorkloadDomain, executor: Executor, project: Path, modules: list[str]) -> list[DomainCheck]:
    """The oracle's premise (``BehaviorOracle.reference_premise``) on the premise inputs at
    CHECK_SEEDS, then the reference alone at reference_max_size per kind, timed (deep stack)."""
    from llmopt.behavior_io import observe_batch

    kinds = [*domain.kinds, *(domain.oracle_kinds or [])]
    cases = reference_premise_cases(domain, kinds, CHECK_SEEDS)
    budget = 0.4 * float(getattr(getattr(executor, "config", None), "timeout_seconds", 60.0))
    checks: list[DomainCheck] = []
    try:
        plain = observe_batch(executor, project, cases, budget_seconds=budget)
        memo = observe_batch(executor, project, cases, budget_seconds=budget, memoize=modules)
    except ExecutionError as exc:
        return [DomainCheck(case=cases[-1], status="error", detail=f"premise check failed: {str(exc)[:500]}")]
    for case, left, right in zip(cases, plain, memo):
        if left.get("skipped") or right.get("skipped"):
            checks.append(DomainCheck(case=case, status="error", detail="premise check ran out of time"))
        elif "error" in left or left.get("limit"):
            continue  # unusable for the original itself (the checks above report it)
        elif "error" in right or left.get("digest") != right.get("digest"):
            checks.append(DomainCheck(case=case, status="reference_differs",
                                      detail="the memoized reference does not behave like the original here"))
    agrees = "" if checks else f" and agrees with the original on {len(cases)} premise inputs"
    for kind in kinds:
        case = domain_case(domain, size=int(domain.reference_max_size or 0), kind=kind, seed=CHECK_SEEDS[0],
                           extended=True)
        try:
            (item,) = observe_batch(executor, project, [case], budget_seconds=budget, memoize=modules,
                                    deep_stack=True)
        except ExecutionError as exc:
            checks.append(DomainCheck(case=case, status="error", detail=f"the reference failed: {str(exc)[:500]}"))
            continue
        seconds = float(item.get("seconds") or 0.0)
        if "error" in item or item.get("limit"):
            status: Literal["ok", "error", "too_slow"] = "error"
            detail = f"the reference fails at the largest extended size: {item.get('error') or item.get('limit')}"
        else:
            status = "ok" if seconds <= domain.max_original_seconds else "too_slow"
            detail = f"the memoized reference takes {seconds:.3g} s at the largest extended size{agrees}"
        checks.append(DomainCheck(case=case, status=status, detail=detail, original_seconds=seconds))
    return checks
