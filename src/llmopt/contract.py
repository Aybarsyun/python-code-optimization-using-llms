"""Behavior contract: facts measured from the ORIGINAL that every correct rewrite must keep.

``build_contract`` runs the original (never a candidate) on the task's declared search cases
and on inputs generated from its ``[workload.domain]`` with the run seed, through the normal
worker (action ``contract``, see ``runtime/contract_probe.py``). From those observations it
states facts about argument mutation, returned argument objects, exceptions, result and element
types, element provenance (int stays int, the same mutable objects), stdout and the order of
equal values of different types, each with honest counts. A fact that claims something for all
inputs ("never", "every") is stated only from at least ``MIN_UNIVERSAL`` usable inputs; with
fewer, facts are stated as counts only. ``check_contract`` re-checks every fact on fresh
inputs, and ``breaks_contract`` names the facts a confirmed counterexample breaks.

Search-phase only: inputs come from the declared search cases and the run seed, never from
validation cases or the validation/referee seeds. With the referee's reservation (``heldout``,
see heldout.py) the generated inputs also avoid every input reserved for the referee, so neither
the facts nor the examples shown to the model can repeat a referee input (for kinds whose
generator ignores the seed, the run seed alone does not ensure that).
"""
from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from llmopt.behavior_io import stable_seed
from llmopt.domain import domain_case
from llmopt.errors import ExecutionError
from llmopt.execution import Executor
from llmopt.models import TaskSpec, WorkloadCase
from llmopt.readable import decode, literal
from llmopt.storage import canonical_json

MIN_UNIVERSAL = 10
CONTRACT_SIZES = (0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32, 48, 64, 96, 128, 256)
FRESH_SIZES = (0, 1, 2, 3, 7, 9, 11, 14, 20, 28, 40, 56, 80, 112, 160, 200, 300, 500)
MAX_EXAMPLES = 6
EXAMPLE_CHARS = 160
# Argument types that cannot change in place: a "never modified" fact about them is noise.
IMMUTABLE_TYPES = frozenset({"int", "float", "complex", "bool", "str", "bytes", "NoneType", "range", "frozenset"})
# The prover's premise check (original against itself): its proxy inputs per pass; k = 6 for one
# list argument, about 2-4 s. Its tier L3 means "only compares elements" (hashing one caps it at L2).
PREMISE_MAX_INPUTS = 5_317
OP_TEXT = {"eq": "==", "ne": "!=", "lt": "<", "le": "<=", "gt": ">", "ge": ">=",
           "eq_none": "== None", "ne_none": "!= None"}


# ---------------------------------------------------------------- readable values
# Values are rendered by the oracle's readable.py (``literal``, ``decode``), so the contract, the
# oracle's counterexamples and the repair feedback show values the same way.

def _call_text(function: str, record: dict[str, Any], limit: int = EXAMPLE_CHARS) -> str:
    arguments = [literal(item, limit) for item in record.get("args_before", [])]
    arguments += [f"{name}={literal(value, limit)}" for name, value in record.get("kwargs_before", {}).items()]
    return f"{function}({', '.join(arguments)})"


def _is_large(encoded: Any) -> bool:
    return "digest" in canonical_json(encoded)[:4000] or len(canonical_json(encoded)) > 4 * EXAMPLE_CHARS


# ---------------------------------------------------------------- inputs

def plan_inputs(
    task: TaskSpec, seed: int, *, sizes: tuple[int, ...] = CONTRACT_SIZES, seeds_per_size: int = 1,
    salt: str = "contract", include_declared: bool | None = None,
) -> list[WorkloadCase]:
    """Generated legal inputs (small first, every kind at each size). The declared search cases are
    added when the task has no domain (``include_declared=None``): they are large stress inputs, and
    leaving them out keeps the contract cheap and the same on every host (no budget-dependent cut)."""
    cases: list[WorkloadCase] = []
    domain = task.workload.domain
    if domain is not None:
        legal = sorted({size for size in sizes if domain.min_size <= size <= domain.max_size} | {domain.min_size})
        for size in legal:
            for kind in domain.kinds:
                for index in range(seeds_per_size):
                    case_seed = stable_seed(seed, salt, kind, str(size), str(index)) % 2**31
                    cases.append(domain_case(domain, size=size, kind=kind, seed=case_seed))
    if include_declared or (include_declared is None and domain is None):
        cases.extend(task.workload.search)
    return cases


def probe(
    executor: Executor, project: Path, cases: list[WorkloadCase], *, budget_seconds: float,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Observe ``project`` on ``cases`` (action ``contract``). A failing batch is split and retried,
    so one input the code cannot handle (timeout, crash) is unusable, never a fact."""
    deadline = time.monotonic() + budget_seconds
    results: dict[str, dict[str, Any]] = {}
    notes: list[str] = []
    failures = {"consecutive": 0}

    def run(batch: list[WorkloadCase]) -> None:
        remaining = deadline - time.monotonic()
        if remaining <= 0.5 or failures["consecutive"] >= 4:
            # Out of time, or the worker fails whatever it is given (a broken adapter): stop splitting.
            reason = "budget" if remaining <= 0.5 else "worker keeps failing"
            for case in batch:
                results.setdefault(case.name, {"case": case.name, "status": "skipped", "reason": reason})
            return
        try:
            response = executor.run(project, "contract", {
                "cases": [case.model_dump() for case in batch], "budget_seconds": max(0.5, remaining - 1.0),
            }, timeout=remaining + 15)
            items = response.get("results")
            if not isinstance(items, list) or len(items) != len(batch):
                raise ExecutionError("contract worker returned a malformed result list")
            for case, item in zip(batch, items, strict=True):
                if not isinstance(item, dict) or item.get("case") != case.name:
                    raise ExecutionError("contract worker results are out of order")
                results[case.name] = item
            failures["consecutive"] = 0
        except ExecutionError as exc:
            failures["consecutive"] += 1
            if len(batch) == 1:
                results[batch[0].name] = {"case": batch[0].name, "status": "unusable", "reason": str(exc)[:300]}
                return
            notes.append(f"a batch of {len(batch)} inputs failed ({str(exc)[:120]}); retried in halves")
            middle = len(batch) // 2
            run(batch[:middle])
            run(batch[middle:])

    if cases:
        run(cases)
    return [results.get(case.name, {"case": case.name, "status": "skipped"}) for case in cases], notes


# ---------------------------------------------------------------- facts

@dataclass
class Fact:
    id: str
    kind: str
    text: str
    check: dict[str, Any]
    holds: int
    of: int

    def as_dict(self) -> dict[str, Any]:
        return {"id": self.id, "kind": self.kind, "text": self.text, "check": self.check,
                "holds": self.holds, "of": self.of}


@dataclass
class Observed:
    case: WorkloadCase
    record: dict[str, Any]

    @property
    def weight(self) -> int:
        return len(canonical_json(self.record.get("args_before", []))) + len(
            canonical_json(self.record.get("kwargs_before", {})))

    @property
    def kind(self) -> str | None:
        value = self.case.params.get("kind")
        return value if isinstance(value, str) else None

    def length(self, index: int) -> int | None:
        profiles = self.record.get("argument_profiles", [])
        if index < len(profiles):
            value = profiles[index].get("length")
            return value if isinstance(value, int) else None
        return None

    def mutated(self, index: int) -> bool:
        before, after = self.record.get("args_before", []), self.record.get("args_after", [])
        return canonical_json(before[index]) != canonical_json(after[index])

    @property
    def raised(self) -> str | None:
        exception = self.record.get("exception")
        return exception.get("type") if isinstance(exception, dict) else None


def _short_type(name: str) -> str:
    return name.removeprefix("builtins.")


def _arg_label(index: int, parameters: list[str]) -> str:
    name = parameters[index] if index < len(parameters) else None
    return f"argument {index + 1}" + (f" ({name})" if name else "")


def _sorted_after(item: Observed, index: int) -> bool | None:
    """Does the argument hold its own elements in ascending order after the call? None: unknown."""
    flags = item.record.get("sorted_after")
    if isinstance(flags, list):  # measured in the worker on the live objects (any size)
        return flags[index] if index < len(flags) and isinstance(flags[index], bool) else None
    try:
        before = decode(item.record["args_before"][index])
        after = decode(item.record["args_after"][index])
    except (ValueError, TypeError, KeyError, IndexError):
        return None
    if not isinstance(before, list) or not isinstance(after, list):
        return None
    try:
        ordered = sorted(before)
    except TypeError:
        return None
    # Same values in ascending order, and the same multiset of (type, value): the argument holds its
    # own elements sorted. Which of two equal values of different types comes first is the ties fact.
    return after == ordered and sorted(after, key=_type_key) == sorted(before, key=_type_key)


def _sort_like(in_order: int, out_of_order: int) -> bool:
    """A sort that is sometimes incomplete: of at least MIN_UNIVERSAL rearranging calls, some leave
    elements out of order and at least twice as many leave them sorted (not a custom order like he70's)."""
    return out_of_order > 0 and in_order >= 2 * out_of_order and in_order + out_of_order >= MIN_UNIVERSAL


def _type_key(value: Any) -> tuple[str, str]:
    return type(value).__name__, repr(value)


def _after_equals_result(item: Observed, index: int) -> bool:
    record = item.record
    return "result" in record and canonical_json(record["args_after"][index]) == canonical_json(record["result"])


@dataclass
class BehaviorContract:
    function: str
    parameters: list[str]
    facts: list[Fact]
    examples: list[dict[str, Any]]
    inputs: dict[str, Any]
    notes: list[str] = field(default_factory=list)
    seconds: float = 0.0
    # The original's raw records and cases by case name (for repair feedback; not serialized).
    records: dict[str, dict[str, Any]] = field(default_factory=dict, repr=False)
    cases: dict[str, WorkloadCase] = field(default_factory=dict, repr=False)

    def to_context(self, *, max_examples: int = MAX_EXAMPLES) -> dict[str, Any]:
        """What the model sees: plain sentences and real calls, no harness internals."""
        examples = []
        for example in self.examples[:max_examples]:
            shown = {key: value for key, value in example.items() if key not in {"case", "shows"}}
            facts = [tag for tag in example.get("shows", []) if tag.startswith("F")]
            if facts:
                shown["shows"] = facts
            examples.append(shown)
        return {
            "about": (
                f"Facts measured by running the ORIGINAL {self.function} on {self.inputs['usable']} inputs "
                f"({self.inputs['describe']}). Every rewrite must keep every fact; counts say how often "
                "the original did it. Examples are real "
                + ("runs of the original program (stdin and stdout as Python strings)." if self.function == "program"
                   else "calls of the original.")
            ),
            "facts": [f"{fact.id}: {fact.text}" for fact in self.facts],
            "examples": examples,
        }

    def to_json(self) -> dict[str, Any]:
        return {
            "function": self.function, "parameters": self.parameters,
            "facts": [fact.as_dict() for fact in self.facts], "examples": self.examples,
            "inputs": self.inputs, "notes": self.notes, "seconds": round(self.seconds, 3),
        }

    def fact(self, kind: str, **match: Any) -> Fact | None:
        for item in self.facts:
            if item.kind == kind and all(item.check.get(key) == value for key, value in match.items()):
                return item
        return None


def usable(results: list[dict[str, Any]], cases: list[WorkloadCase]) -> list[Observed]:
    by_name = {case.name: case for case in cases}
    return [Observed(by_name[item["case"]], item["record"]) for item in results
            if item.get("status") == "ok" and item.get("case") in by_name]


def summarize(
    observed: list[Observed], *, function: str = "", parameters: list[str] | None = None,
    comparison: dict[str, Any] | None = None,
) -> list[Fact]:
    """State facts that are TRUE of every observation in ``observed`` (counts, or "every"/"never"
    claims from at least MIN_UNIVERSAL inputs). ``comparison`` is the prover's PROOF that the
    original only compares elements (``comparison_premise``); without it, no comparison-only fact
    and no tie-order fact is stated."""
    facts: list[Fact] = []
    total = len(observed)
    if not total:
        return facts
    universal = total >= MIN_UNIVERSAL
    params = parameters or []
    arity = max(len(item.record.get("args_before", [])) for item in observed)
    returned = [item for item in observed if item.raised is None]

    def add(kind: str, text: str, check: dict[str, Any], holds: int, of: int) -> None:
        facts.append(Fact(f"F{len(facts) + 1}", kind, text, check, holds, of))

    def smallest(items: list[Observed]) -> Observed:
        return min(items, key=lambda item: (item.weight, item.case.name))

    # Argument mutation.
    for index in range(arity):
        label = _arg_label(index, params)
        present = [item for item in observed if index < len(item.record.get("args_before", []))]
        mutated = [item for item in present if item.mutated(index)]
        if not mutated:
            immutable = all(
                (item.record.get("argument_profiles") or [{}] * (index + 1))[index].get("type") in IMMUTABLE_TYPES
                for item in present)
            if len(present) >= MIN_UNIVERSAL and not immutable:
                add("mutation", f"{label} is never modified (unchanged after the call on all {len(present)} inputs).",
                    {"kind": "mutation", "arg": index, "claim": "never"}, len(present), len(present))
            continue
        nonempty = [item for item in present if (item.length(index) or 0) > 0 and item.raised is None]
        emptied = [item for item in nonempty if (item.record.get("lengths_after") or [None] * arity)[index] == 0]
        detail = []
        claims: list[dict[str, Any]] = []
        if nonempty and len(emptied) == len(nonempty) and len(nonempty) >= MIN_UNIVERSAL:
            detail.append(f"the original EMPTIES it: length 0 after every call on the {len(nonempty)} inputs "
                          "where it had elements")
            claims.append({"claim": "empties_nonempty"})
        elif emptied:
            detail.append(f"it is left empty after {len(emptied)} of those calls")
        # Undecodable (digested, very large) values are unknown, not evidence either way.
        sorted_all = [flag for flag in (_sorted_after(item, index) for item in present if item.raised is None)
                      if flag is not None]
        if len(sorted_all) >= MIN_UNIVERSAL and all(sorted_all):
            detail.append("whenever the call rearranges its elements it leaves them in ascending order (sorted in "
                          f"place, on all {len(sorted_all)} such inputs)")
            claims.append({"claim": "sorted_after"})
        same_as_result = [item for item in mutated if _after_equals_result(item, index)]
        if mutated and len(same_as_result) == len(mutated):
            detail.append("after the call it equals the returned value")
        text = f"{label} is MODIFIED IN PLACE on {len(mutated)} of {len(present)} inputs"
        if detail:
            text += "; " + "; ".join(detail)
        witness = smallest([item for item in mutated if (item.length(index) or 0) >= 2] or mutated)
        add("mutation", text + ".", {"kind": "mutation", "arg": index, "claim": "sometimes",
                                     "witness": witness.case.name}, len(mutated), len(present))
        for claim in claims:
            facts[-1].check.setdefault("also", []).append(claim["claim"])
        # An in-place sort that is not always complete (mbpp71's comb sort stops after one gap-1 pass).
        unsorted = [item for item in present if item.raised is None and _sorted_after(item, index) is False]
        in_order = sum(1 for flag in sorted_all if flag)
        if _sort_like(in_order, len(unsorted)):
            witness = smallest(unsorted)
            add("order", f"{label} is NOT always left in ascending order: on {len(unsorted)} of the {len(sorted_all)} "
                f"inputs where the call rearranges its elements, out-of-order elements remain (sorted on the other "
                f"{in_order}), e.g. {_call_text(function, witness.record, 200)} leaves it as "
                f"{literal(witness.record['args_after'][index], 200)}. A complete sort (list.sort(), sorted()) would "
                "differ on those inputs.",
                {"kind": "order", "target": "argument", "arg": index, "claim": "not_always_sorted",
                 "witness": witness.case.name}, len(unsorted), len(sorted_all))

    # Result aliasing (the result object IS an argument).
    mutable_results = [item for item in returned if item.record.get("result_type") in {"list", "dict", "set", "bytearray"}]
    for index in range(arity):
        label = _arg_label(index, params)
        aliased = [item for item in returned if index in item.record.get("result_is_argument", [])]
        if not aliased:
            continue
        others = [item for item in mutable_results if index not in item.record.get("result_is_argument", [])]
        text = f"returns {label} ITSELF (the same object, not a copy) on {len(aliased)} of {len(returned)} returning inputs"
        check: dict[str, Any] = {"kind": "aliasing", "arg": index, "claim": "sometimes",
                                 "witness": smallest(aliased).case.name}
        lengths_aliased = [item.length(index) for item in aliased]
        lengths_other = [item.length(index) for item in others]
        if others and all(value is not None for value in lengths_aliased + lengths_other):
            top = max(value for value in lengths_aliased if value is not None)
            if top < min(value for value in lengths_other if value is not None) and len(returned) >= MIN_UNIVERSAL:
                name = params[index] if index < len(params) else "argument"
                text += f": exactly the inputs where len({name}) <= {top}; on the other {len(others)} it returns a new object"
                check = {"kind": "aliasing", "arg": index, "claim": "exactly_len_le", "threshold": top,
                         "witness": smallest(aliased).case.name}
        elif not others and len(returned) >= MIN_UNIVERSAL and len(aliased) == len(returned):
            text = f"always returns {label} ITSELF (the same object, not a copy): on all {len(returned)} returning inputs"
            check = {"kind": "aliasing", "arg": index, "claim": "always"}
        add("aliasing", text + ". A caller who changes the result changes the argument.", check,
            len(aliased), len(returned))
    if mutable_results and len(mutable_results) >= MIN_UNIVERSAL and not any(
        item.record.get("result_is_argument") for item in mutable_results
    ):
        add("aliasing", f"returns a NEW {_short_type(mutable_results[0].record['result_type'])} "
            f"(never one of its arguments) on all {len(mutable_results)} inputs where it returns a mutable container.",
            {"kind": "aliasing", "claim": "never"}, len(mutable_results), len(mutable_results))

    # Exceptions.
    raising = [item for item in observed if item.raised is not None]
    by_type: dict[str, list[Observed]] = {}
    for item in raising:
        by_type.setdefault(str(item.raised), []).append(item)
    for name, items in sorted(by_type.items()):
        witness = smallest(items)
        message = (witness.record.get("exception") or {}).get("message", "")
        add("exception", f"raises {_short_type(name)} on {len(items)} of {total} inputs, e.g. "
            f"{_call_text(function, witness.record)} raises {_short_type(name)}({message[:80]!r}).",
            {"kind": "exception", "claim": "raises", "type": name, "witness": witness.case.name}, len(items), total)
    if universal and not raising:
        add("exception", f"raises no exception on any of the {total} inputs.",
            {"kind": "exception", "claim": "none"}, total, total)

    # Result types.
    if returned:
        types = Counter(str(item.record.get("result_type")) for item in returned)
        element_types = sorted({name for item in returned for name in item.record.get("result_element_types", [])})
        if len(types) == 1:
            (name, count), = types.items()
            text = f"returns {_short_type(name)}"
            if element_types:
                text += " whose elements are " + " or ".join(_short_type(item) for item in element_types)
            text += f" on all {count} returning inputs"
            if name == "bool":
                text += " (True/False, not 0/1 or None)"
            elif name == "int":
                text += " (an int, never a float or bool)"
            elif name == "float":
                text += " (a float, never an int)"
            check = {"kind": "result_type", "claim": "only", "types": [name], "element_types": element_types}
            if len(returned) < MIN_UNIVERSAL:
                text = text.replace("on all", "on the")
                check["claim"] = "observed"
            add("result_type", text + ".", check, count, len(returned))
        else:
            parts = []
            for name, count in types.most_common():
                witness = smallest([item for item in returned if item.record.get("result_type") == name])
                parts.append(f"{_short_type(name)} on {count} (e.g. {_call_text(function, witness.record, 60)} "
                             f"returns {literal(witness.record.get('result'), 60)})")
            add("result_type", "returns different types by input: " + "; ".join(parts) + ".",
                {"kind": "result_type", "claim": "only" if universal else "observed", "types": sorted(types),
                 "element_types": element_types}, len(returned), len(returned))

    # A NEW result that rearranges an argument but is not always in ascending order.
    flagged = [item for item in returned if isinstance(item.record.get("result_sorted"), bool)]
    unsorted_results = [item for item in flagged if item.record["result_sorted"] is False]
    if _sort_like(len(flagged) - len(unsorted_results), len(unsorted_results)):
        witness = smallest(unsorted_results)
        add("order", f"the result is NOT always in ascending order: on {len(unsorted_results)} of the {len(flagged)} inputs "
            f"where it returns an argument's elements rearranged, some are out of order (sorted on the other "
            f"{len(flagged) - len(unsorted_results)}), e.g. {_call_text(function, witness.record, 200)} returns "
            f"{literal(witness.record.get('result'), 200)}. A complete sort would differ on those inputs.",
            {"kind": "order", "target": "result", "claim": "not_always_sorted", "witness": witness.case.name},
            len(unsorted_results), len(flagged))

    # Element provenance: numbers keep the type of the equal input element; mutable elements are shared.
    checked = [item for item in returned if (item.record.get("provenance") or {}).get("numbers_checked")]
    # Type provenance matters only where ints and floats meet in one input.
    mixing = any({"int", "float"} <= set(profile.get("element_types", []))
                 for item in checked for profile in item.record.get("argument_profiles", []))
    if checked and mixing:
        kept = [item for item in checked if item.record["provenance"]["numbers_kept"]
                == item.record["provenance"]["numbers_checked"]]
        ambiguous = sum(1 for item in checked if item.record["provenance"]["numbers_ambiguous"])
        if len(kept) == len(checked) and len(checked) >= MIN_UNIVERSAL:
            text = (f"every number in the result keeps the type of the equal input element (an int stays int, a float "
                    f"stays float; checked on {len(checked)} inputs")
            text += f", {ambiguous} of them mixing equal int and float values like 1 and 1.0)." if ambiguous else ")."
            add("provenance", text, {"kind": "provenance", "claim": "numbers_kept"}, len(kept), len(checked))
        elif len(kept) < len(checked):
            witness = smallest([item for item in checked if item not in kept])
            add("provenance", f"on {len(checked) - len(kept)} of {len(checked)} inputs the result contains numbers "
                f"whose type differs from the equal input element, e.g. {_call_text(function, witness.record, 60)} "
                f"returns {literal(witness.record.get('result'), 60)}.",
                {"kind": "provenance", "claim": "numbers_changed", "witness": witness.case.name},
                len(checked) - len(kept), len(checked))
    shared = [item for item in returned if (item.record.get("provenance") or {}).get("mutable_elements")]
    if shared:
        same = [item for item in shared if item.record["provenance"]["mutable_shared"]
                == item.record["provenance"]["mutable_elements"]]
        if len(same) == len(shared) and len(shared) >= MIN_UNIVERSAL:
            add("provenance", f"mutable elements of the result (lists, dicts) are the input's own element objects, "
                f"not copies (on all {len(shared)} inputs that return them).",
                {"kind": "provenance", "claim": "mutable_shared"}, len(same), len(shared))

    # Inputs: what the legal inputs contain (counts over the observed inputs).
    mixed_inputs = 0
    for index in range(arity):
        label = _arg_label(index, params)
        profiles = [item.record["argument_profiles"][index] for item in observed
                    if index < len(item.record.get("argument_profiles", []))]
        containers = [profile for profile in profiles if "element_types" in profile]
        if not containers:
            continue
        unhashable = sum(1 for profile in containers if profile.get("unhashable_elements"))
        mixed = sum(1 for profile in containers if profile.get("equal_int_float"))
        mixed_inputs += mixed
        element_types = sorted({name for profile in containers for name in profile["element_types"]})
        if not (unhashable or mixed):
            continue
        parts = []
        if unhashable:
            parts.append(f"has UNHASHABLE elements (e.g. lists) on {unhashable} of {len(containers)} inputs, so it "
                         "cannot always go into a set or dict")
        if mixed:
            parts.append(f"contains equal int and float values (like 1 and 1.0, which compare and hash equal) on "
                         f"{mixed} of {len(containers)} inputs")
        add("input", f"{label} (elements: {', '.join(_short_type(name) for name in element_types)}) "
            + " and ".join(parts) + ".",
            {"kind": "input", "arg": index, "claim": "observed", "unhashable": unhashable, "mixed": mixed},
            unhashable or mixed, len(containers))

    across = [item for item in observed if item.record.get("equal_int_float")]
    if across and not mixed_inputs and arity > 1:
        add("input", f"the arguments together contain equal int and float values (like 0 in one argument and 0.0 in "
            f"another, which compare and hash equal) on {len(across)} of {total} inputs.",
            {"kind": "input", "claim": "observed", "unhashable": 0, "mixed": len(across)}, len(across), total)

    # Comparison-only, proven by the small-scope prover's premise check on the original.
    if comparison is not None:
        sequences = any(item.record.get("result_type") in ("list", "tuple") for item in returned)
        ops = ", ".join(OP_TEXT.get(op, op) for op in comparison["ops"]) or "no operator"
        add("comparison", f"the original uses the elements ONLY in comparisons ({ops}), nothing else "
            f"(no arithmetic, no conversion, no hashing): proven by enumerating every input shape with up to "
            f"{comparison['k']} elements under all orders of equal and distinct values. So only their order "
            "matters to it" + (", and which of two equal values (1 and 1.0) ends up where in the result is "
                               "behavior." if sequences else "."),
            {"kind": "comparison", "claim": "proven", "tier": comparison["tier"], "k": comparison["k"],
             "ops": list(comparison["ops"])}, comparison["inputs"], comparison["inputs"])

    # Tie order: equal numbers of different types when the result permutes an argument. Stated
    # only for proven comparison-only code, where tie order is the one freedom a rewrite has.
    tied = [item for item in returned if item.record.get("ties")]
    if tied and comparison is not None:
        stable = [item for item in tied if item.record["ties"]["order"] == "stable"]
        if len(stable) == len(tied):
            add("ties", f"when the result reorders an argument, equal values of different types (1 and 1.0) keep "
                f"their input order (stable) on all {len(tied)} inputs with such ties.",
                {"kind": "ties", "claim": "stable" if len(tied) >= MIN_UNIVERSAL else "observed"},
                len(tied), len(tied))
        else:
            unstable = [item for item in tied if item not in stable]
            witness = smallest(unstable)
            add("ties", f"equal values of different types (1 and 1.0) do NOT keep their input order on "
                f"{len(unstable)} of {len(tied)} inputs with such ties (not a stable sort): "
                f"{_call_text(function, witness.record, 70)} returns {literal(witness.record.get('result'), 70)}. "
                "sorted()/list.sort() are stable and would differ.",
                {"kind": "ties", "claim": "not_stable", "witness": witness.case.name}, len(unstable), len(tied))

    # Output streams.
    printing = [item for item in observed if item.record.get("stdout_chars")]
    if printing:
        witness = smallest(printing)
        add("stdout", f"prints to stdout on {len(printing)} of {total} inputs, e.g. {witness.record['stdout'][:80]!r}.",
            {"kind": "stdout", "claim": "prints", "witness": witness.case.name}, len(printing), total)
    elif universal:
        add("stdout", f"prints nothing (stdout empty on all {total} inputs).",
            {"kind": "stdout", "claim": "none"}, total, total)
    return facts


# ---------------------------------------------------------------- examples

def choose_examples(
    observed: list[Observed], facts: list[Fact], function: str, parameters: list[str],
    *, limit: int = MAX_EXAMPLES,
) -> list[dict[str, Any]]:
    """3-6 real calls chosen to show the facts: an exception, a mutating call (argument after the
    call), a returned argument, unstable ties, the smallest input, then one input per kind."""
    small = [item for item in observed if not _is_large(item.record.get("args_before"))
             and not _is_large(item.record.get("result", ["none"]))
             and not _is_large(item.record.get("args_after"))]
    small.sort(key=lambda item: (item.weight, item.case.name))
    chosen: list[tuple[Observed, list[str]]] = []

    def pick(candidates: list[Observed], shows: list[str]) -> None:
        names = {item.case.name for item, _ in chosen}
        for item in candidates:
            if item.case.name in names:
                for existing, tags in chosen:
                    if existing.case.name == item.case.name:
                        tags.extend(tag for tag in shows if tag not in tags)
                return
            chosen.append((item, list(shows)))
            return

    by_id = {fact.id: fact for fact in facts}
    for fact in facts:
        if fact.kind == "exception" and fact.check.get("claim") == "raises":
            pick([item for item in small if item.raised == fact.check["type"]], [fact.id])
    for fact in facts:
        if fact.kind == "mutation" and fact.check.get("claim") == "sometimes":
            index = fact.check["arg"]
            mutated = [item for item in small if index < len(item.record.get("args_before", [])) and item.mutated(index)]
            preferred = [item for item in mutated if (item.length(index) or 0) >= 3] or mutated
            pick(preferred, [fact.id])
    for fact in facts:
        if fact.kind == "order":
            pick([item for item in small if _order_flag(item, fact) is False], [fact.id])
    for fact in facts:
        if fact.kind == "aliasing" and fact.check.get("arg") is not None:
            pick([item for item in small if fact.check["arg"] in item.record.get("result_is_argument", [])], [fact.id])
    for fact in facts:
        if fact.kind == "ties" and fact.check.get("claim") == "not_stable":
            pick([item for item in small if (item.record.get("ties") or {}).get("order") not in (None, "stable")],
                 [fact.id])
        if fact.kind == "input" and fact.check.get("mixed"):
            pick([item for item in small if item.record.get("equal_int_float")], [fact.id])
        if fact.kind == "input" and fact.check.get("unhashable"):
            pick([item for item in small if any(profile.get("unhashable_elements") and (profile.get("length") or 0) >= 2
                                                for profile in item.record.get("argument_profiles", []))], [fact.id])
        if fact.kind == "result_type" and len(fact.check.get("types", [])) > 1:
            for name in fact.check["types"]:
                pick([item for item in small if item.record.get("result_type") == name], [fact.id])
    if small and len(chosen) < limit:
        pick(small[:1], ["smallest input"])
    kinds = sorted({item.kind for item in small if item.kind})
    for kind in kinds:
        if len(chosen) >= limit:
            break
        if any(item.kind == kind for item, _ in chosen):
            continue
        sized = [item for item in small if item.kind == kind]
        preferred = [item for item in sized if 3 <= min(
            (profile.get("length") or 0) for profile in item.record.get("argument_profiles", [{}])) <= 6] or sized
        pick(preferred, [f"input kind {kind}"])
    # Few kinds (fib(n), f(n)): add inputs spread over the small sizes so the mapping is visible.
    target = min(limit, 4)
    if len(chosen) < target and small:
        names = {item.case.name for item, _ in chosen}
        rest = [item for item in small if item.case.name not in names]
        for position in range(target - len(chosen)):
            if not rest:
                break
            index = min(len(rest) - 1, (position + 1) * len(rest) // (target - len(chosen) + 1))
            pick([rest.pop(index)], ["another size"])
    chosen = chosen[:limit]
    examples = []
    for item, shows in chosen:
        record = item.record
        example: dict[str, Any] = {"call": _call_text(function, record)}
        if item.raised is not None:
            message = (record.get("exception") or {}).get("message", "")
            example["raises"] = f"{_short_type(item.raised)}: {message[:100]}"
        else:
            example["returns"] = literal(record.get("result"), EXAMPLE_CHARS)
            aliased = record.get("result_is_argument") or []
            if aliased:
                example["returns"] += f"  (the same object as argument {aliased[0] + 1})"
        for index in range(len(record.get("args_before", []))):
            if item.mutated(index):
                name = parameters[index] if index < len(parameters) else f"argument {index + 1}"
                example[f"{name} after the call"] = literal(record["args_after"][index], EXAMPLE_CHARS)
        if item.kind:
            example["input kind"] = item.kind
        example["case"] = item.case.name
        example["shows"] = [tag for tag in shows if tag in by_id or not tag.startswith("F")]
        examples.append(example)
    return examples


# ---------------------------------------------------------------- whole programs (stdin -> stdout)

def _is_program(item: Observed) -> bool:
    return bool(item.record.get("program"))


def _line_relation(observed: list[Observed]) -> tuple[str, dict[str, Any]] | None:
    """How many lines the program prints, as one exact rule true of every input (or None)."""
    counts = [item.record.get("stdout_lines") for item in observed]
    if any(not isinstance(count, int) for count in counts):
        return None
    if len(set(counts)) == 1:
        (count,) = set(counts)
        return f"exactly {count} line{'s' if count != 1 else ''}", {"relation": "constant", "offset": count}
    for key, words in (("stdin_first_int", "the first number of the input"), ("stdin_lines", "the input's lines")):
        bases = [item.record.get(key) for item in observed]
        if all(isinstance(base, int) for base in bases):
            offsets = {count - base for count, base in zip(counts, bases)}  # type: ignore[operator]
            if len(offsets) == 1:
                (offset,) = offsets
                sign = f" + {offset}" if offset > 0 else f" - {-offset}" if offset < 0 else ""
                return f"as many lines as {words}{sign}", {"relation": key, "offset": offset}
    return None


def summarize_program(observed: list[Observed]) -> list[Fact]:
    """Facts about a whole program's exit code, uncaught exceptions, stderr and stdout layout,
    each TRUE of every observed input (universal claims need at least MIN_UNIVERSAL inputs)."""
    facts: list[Fact] = []
    total = len(observed)
    if not total:
        return facts

    def add(kind: str, text: str, check: dict[str, Any], holds: int, of: int) -> None:
        facts.append(Fact(f"F{len(facts) + 1}", kind, text, check, holds, of))

    universal = total >= MIN_UNIVERSAL
    codes = Counter(item.record.get("exit_code") for item in observed)
    if len(codes) == 1 and universal:
        (code,) = codes
        add("exit", f"exits with code {code} on all {total} inputs.", {"kind": "exit", "claim": "always", "code": code},
            total, total)
    elif len(codes) > 1:
        shown = ", ".join(f"{code} on {count}" for code, count in sorted(codes.items(), key=lambda pair: str(pair[0])))
        add("exit", f"exit codes vary: {shown} of {total} inputs.", {"kind": "exit", "claim": "observed"}, total, total)
    raised = [item for item in observed if item.raised is not None]
    if raised:
        types = sorted({_short_type(str(item.raised)) for item in raised})
        add("exception", f"ends with an uncaught exception ({', '.join(types)}) on {len(raised)} of {total} inputs; "
            "the traceback's last line on stderr and the exit code are behavior too.",
            {"kind": "exception", "claim": "observed"}, len(raised), total)
    elif universal:
        add("exception", f"never ends with an uncaught exception (all {total} inputs).",
            {"kind": "exception", "claim": "none"}, total, total)
    if universal and all(item.record.get("stderr_chars") == 0 for item in observed):
        add("stderr", f"writes nothing to stderr (all {total} inputs).", {"kind": "stderr", "claim": "none"},
            total, total)
    texts = [item for item in observed if item.record.get("stdout_chars") is not None]
    if universal and len(texts) == total and all(item.record["stdout_chars"] for item in texts):
        if all(item.record.get("ends_newline") and not item.record.get("ends_blank_line") for item in texts):
            add("output", f"stdout ends with exactly one newline ('\\n', no blank line after it) on all {total} "
                "inputs: print() adds it; sys.stdout.write() does not.",
                {"kind": "output", "claim": "ends_newline"}, total, total)
        if all(item.record.get("trailing_space_lines") == 0 for item in texts):
            add("output", f"no output line ends with a space or tab (all {total} inputs); output is compared byte "
                "for byte, so ' '.join(...) and print(*values) must not add one.",
                {"kind": "output", "claim": "no_trailing_whitespace"}, total, total)
        relation = _line_relation(texts)
        if relation is not None:
            words, check = relation
            add("output", f"prints {words} (all {total} inputs).",
                {"kind": "output", "claim": "lines", **check}, total, total)
    if universal and all(item.record.get("repeat_same") is True for item in observed):
        add("deterministic", f"run twice on the same input, prints byte-identical stdout, the same stderr and exit "
            f"code (all {total} inputs).", {"kind": "deterministic", "claim": "same"}, total, total)
    return facts


def _stdin_text(record: dict[str, Any], limit: int = EXAMPLE_CHARS) -> str:
    stdin = str(record.get("stdin", ""))
    text = stdin if len(stdin) <= limit else stdin[: max(0, limit - 3)] + "..."
    return repr(text)


def choose_program_examples(observed: list[Observed], *, limit: int = 4) -> list[dict[str, Any]]:
    """A few short real runs: the smallest input, then one per input kind."""
    small = sorted((item for item in observed if (item.record.get("stdin_chars") or 0) <= 4 * EXAMPLE_CHARS
                    and (item.record.get("stdout_chars") or 0) <= 4 * EXAMPLE_CHARS),
                   key=lambda item: (item.record.get("stdin_chars") or 0, item.case.name))
    chosen: list[Observed] = small[:1]
    # Then one input per kind, preferring a few lines (the mapping is visible, the text short).
    preferred = sorted(small, key=lambda item: (not 4 <= (item.record.get("stdin_lines") or 0) <= 8,
                                                item.record.get("stdin_chars") or 0, item.case.name))
    for item in preferred:
        if len(chosen) >= limit:
            break
        if item.kind is not None and all(other.kind != item.kind for other in chosen[1:]) and item not in chosen:
            chosen.append(item)
    examples = []
    for item in chosen:
        record = item.record
        example: dict[str, Any] = {"stdin": _stdin_text(record)}
        preview = record.get("stdout_preview")
        example["stdout"] = repr(preview if isinstance(preview, str) else "")
        if record.get("exit_code"):
            example["exit code"] = record["exit_code"]
        if item.kind:
            example["input kind"] = item.kind
        example["case"] = item.case.name
        examples.append(example)
    return examples


# ---------------------------------------------------------------- build / check / explain

def _describe_inputs(observed: list[Observed], task: TaskSpec) -> str:
    domain = task.workload.domain
    generated = [item for item in observed if item.kind is not None]
    declared = len(observed) - len(generated)
    parts = []
    if generated and domain is not None:
        sizes = [item.case.params.get(domain.size) for item in generated]
        numeric = [size for size in sizes if isinstance(size, int)]
        parts.append(f"{len(generated)} generated legal inputs, {domain.size}={min(numeric)}..{max(numeric)}, "
                     f"kinds {', '.join(domain.kinds)}" if numeric else f"{len(generated)} generated inputs")
    if declared:
        parts.append(f"{declared} declared search workloads")
    return "; ".join(parts) or "no inputs"


def comparison_premise(
    executor: Executor, original_root: Path, task: TaskSpec, *, budget_seconds: float = 20.0,
) -> tuple[dict[str, Any] | None, str]:
    """Is the original comparison-only? The small-scope prover's premise check on the original
    against itself (``small_scope_evidence(original, original)``): tier L3 means that on every
    input shape up to size k the original only compares elements (hashing one, in a set or dict,
    caps the tier at L2: not a comparison).

    Returns ``(proof, note)``: ``proof`` is ``{tier, k, ops, inputs}`` only when PROVEN (no
    harness error, no soundness alarm), else None with the reason in ``note``. Skipped (no cost)
    when the task declares no ``element_paths``. Briefing only: a wrong fact costs feedback
    quality, never soundness (no verdict reads it). Never raises."""
    domain = task.workload.domain
    if domain is None or not domain.element_paths:
        return None, "comparison-only not checked: the task declares no element paths"
    from types import SimpleNamespace

    from llmopt.smallscope import SmallScopeSettings, small_scope_evidence

    settings = SmallScopeSettings(
        max_inputs=PREMISE_MAX_INPUTS, max_seconds=max(5.0, budget_seconds),
        worker_timeout_seconds=max(10.0, budget_seconds),
    )
    try:
        evidence = small_scope_evidence(SimpleNamespace(executor=executor, task=task), original_root, original_root,
                                        settings)
    except Exception as exc:  # noqa: BLE001 - a prover failure only leaves the fact out
        return None, f"comparison-only not checked: the prover failed ({type(exc).__name__}: {str(exc)[:200]})"
    if evidence.errors or evidence.soundness_alarm or evidence.k is None:
        why = evidence.errors[0][:200] if evidence.errors else "soundness alarm" if evidence.soundness_alarm else "no k"
        return None, f"comparison-only not stated: the prover's premise check was incomplete ({why})"
    if evidence.premise_tier != "L3":
        why = evidence.premise_violation or (evidence.reasons[0] if evidence.reasons else "not proven")
        return None, f"comparison-only not stated (prover tier {evidence.premise_tier}): {why[:200]}"
    return ({"tier": evidence.premise_tier, "k": evidence.k, "ops": sorted(evidence.ops), "inputs": evidence.inputs},
            f"comparison-only proven by the prover (tier {evidence.premise_tier}, k={evidence.k}, "
            f"{evidence.seconds:.1f} s)")


def contract_inputs(
    executor: Executor, original_root: Path, task: TaskSpec, seed: int, *,
    cases: list[WorkloadCase] | None = None, heldout: Any = None,
) -> tuple[list[WorkloadCase], list[str]]:
    """The contract's inputs (``cases``, else ``plan_inputs``), moved off the referee's reserved
    inputs when ``heldout`` is given (heldout.py), and notes on what the screen did."""
    planned = cases if cases is not None else plan_inputs(task, seed)
    notes: list[str] = []
    if heldout is not None:
        try:
            screened = heldout.screen(executor, original_root, planned, role="avoid")
        except ExecutionError as exc:
            return planned, [f"held-out screen unavailable: {str(exc)[:200]}"]
        planned = screened.cases
        if screened.moved or screened.dropped:
            notes.append(f"{len(screened.moved)} inputs moved and {len(screened.dropped)} dropped: "
                         "reserved for the referee (heldout.py)")
    return planned, notes


def build_contract(
    evaluator: Any, original_root: Path, task: TaskSpec, *, seed: int, budget_seconds: float = 20.0,
    cases: list[WorkloadCase] | None = None, prove: bool = True, heldout: Any = None,
) -> BehaviorContract:
    """Measure the original's behavior contract. ``evaluator`` needs only an ``executor`` attribute
    (an ``Evaluator``) or may itself be an ``Executor``. With ``prove`` (and element paths), the
    comparison-only and tie-order facts come from the prover's premise check
    (``comparison_premise``); without a proof they are not stated."""
    started = time.monotonic()
    executor: Executor = getattr(evaluator, "executor", evaluator)
    planned, screen_notes = contract_inputs(executor, original_root, task, seed, cases=cases, heldout=heldout)
    results, notes = probe(executor, original_root, planned, budget_seconds=budget_seconds)
    notes = screen_notes + notes
    comparison: dict[str, Any] | None = None
    if prove:
        comparison, premise_note = comparison_premise(
            executor, original_root, task, budget_seconds=budget_seconds)
        notes.append(premise_note)
    observed = usable(results, planned)
    statuses = Counter(str(item.get("status")) for item in results)
    if statuses.get("unusable"):
        notes.append(f"{statuses['unusable']} inputs were unusable (the original could not run them; not facts)")
    if statuses.get("skipped"):
        notes.append(f"{statuses['skipped']} planned inputs were skipped for the time budget")
    if observed and all(_is_program(item) for item in observed):
        # A whole program: facts about its streams and exit code (no functions, no element paths).
        function, parameters = "program", []
        facts = summarize_program(observed)
        examples = choose_program_examples(observed)
    else:
        observed = [item for item in observed if not _is_program(item)]
        function = next((str(item.record.get("function")) for item in observed), "function")
        parameters = next((list(item.record.get("parameters", [])) for item in observed), [])
        facts = summarize(observed, function=function, parameters=parameters, comparison=comparison)
        examples = choose_examples(observed, facts, function, parameters)
    contract = BehaviorContract(
        function=function, parameters=parameters, facts=facts, examples=examples,
        inputs={"planned": len(planned), "usable": len(observed), "statuses": dict(statuses),
                "describe": _describe_inputs(observed, task)},
        notes=notes, seconds=time.monotonic() - started,
        records={item.case.name: item.record for item in observed},
        cases={item.case.name: item.case for item in observed},
    )
    return contract


def check_contract(contract: BehaviorContract, observed: list[Observed]) -> list[dict[str, Any]]:
    """Every violation of a universal claim on ``observed`` (fresh inputs), plus witnesses that no
    longer show their fact when re-run. An empty list means every fact held."""
    violations: list[dict[str, Any]] = []
    by_name = {item.case.name: item for item in observed}

    def violated(fact: Fact, item: Observed, why: str) -> None:
        violations.append({"fact": fact.id, "text": fact.text, "case": item.case.name, "why": why})

    for fact in contract.facts:
        check = fact.check
        claim = check.get("claim")
        index: int = check.get("arg", -1) if isinstance(check.get("arg"), int) else -1
        for item in observed:
            returned = item.raised is None
            args = item.record.get("args_before", [])
            if fact.kind == "mutation" and 0 <= index < len(args):
                if claim == "never" and item.mutated(index):
                    violated(fact, item, "argument was modified")
                for extra in check.get("also", []):
                    if extra == "empties_nonempty" and returned and (item.length(index) or 0) > 0 and (
                        (item.record.get("lengths_after") or [None] * (index + 1))[index] != 0
                    ):
                        violated(fact, item, "argument not emptied")
                    if extra == "sorted_after" and returned and _sorted_after(item, index) is False:
                        violated(fact, item, "argument not sorted after the call")
            elif fact.kind == "aliasing" and returned:
                aliased = item.record.get("result_is_argument", [])
                if claim == "never" and aliased:
                    violated(fact, item, "result is an argument")
                if claim == "always" and index not in aliased:
                    violated(fact, item, "result is not the argument")
                if claim == "exactly_len_le":
                    length = item.length(index)
                    is_mutable = item.record.get("result_type") in {"list", "dict", "set", "bytearray"}
                    if length is not None and is_mutable and (index in aliased) != (length <= check["threshold"]):
                        violated(fact, item, f"aliasing={index in aliased} at length {length}")
            elif fact.kind == "exception" and claim == "none" and not returned:
                violated(fact, item, f"raised {item.raised}")
            elif fact.kind == "result_type" and claim == "only" and returned:
                if item.record.get("result_type") not in check["types"]:
                    violated(fact, item, f"returned {item.record.get('result_type')}")
                extra_types = set(item.record.get("result_element_types", [])) - set(check.get("element_types", []))
                if extra_types:
                    violated(fact, item, f"result elements of type {sorted(extra_types)}")
            elif fact.kind == "provenance" and returned:
                provenance = item.record.get("provenance") or {}
                if claim == "numbers_kept" and provenance.get("numbers_kept") != provenance.get("numbers_checked"):
                    violated(fact, item, "a result number changed type")
                if claim == "mutable_shared" and provenance.get("mutable_shared") != provenance.get("mutable_elements"):
                    violated(fact, item, "a mutable result element is a copy")
            elif fact.kind == "ties" and claim == "stable" and returned:
                ties = item.record.get("ties")
                if ties and ties.get("order") != "stable":
                    violated(fact, item, f"tie order {ties.get('order')}")
            elif fact.kind == "stdout" and claim == "none" and item.record.get("stdout_chars"):
                violated(fact, item, "printed to stdout")
            elif fact.kind in PROGRAM_KINDS:
                why = _program_violation(fact, item.record)
                if why:
                    violated(fact, item, why)
        witness = check.get("witness")
        if witness is not None and witness in by_name:
            item = by_name[witness]
            ok = _witness_holds(fact, item, index)
            if not ok:
                violated(fact, item, "witness no longer shows the fact when re-run")
    return violations


PROGRAM_KINDS = frozenset({"exit", "stderr", "output", "deterministic"})


def _program_violation(fact: Fact, record: dict[str, Any]) -> str | None:
    """Why one program record breaks a universal program fact (None: it keeps it, or unknown)."""
    check, claim = fact.check, fact.check.get("claim")
    if fact.kind == "exit" and claim == "always" and record.get("exit_code") != check["code"]:
        return f"exit code {record.get('exit_code')}"
    if fact.kind == "stderr" and claim == "none" and record.get("stderr_chars"):
        return "wrote to stderr"
    if fact.kind == "deterministic" and record.get("repeat_same") is False:
        return "a second run printed something else"
    if fact.kind != "output" or record.get("stdout_chars") is None:
        return None
    if claim == "ends_newline" and (not record.get("ends_newline") or record.get("ends_blank_line")):
        return "stdout does not end with exactly one newline"
    if claim == "no_trailing_whitespace" and record.get("trailing_space_lines"):
        return f"{record['trailing_space_lines']} line(s) end with a space or tab"
    if claim == "lines":
        base = 0 if check["relation"] == "constant" else record.get(check["relation"])
        if isinstance(base, int) and record.get("stdout_lines") != base + check["offset"]:
            return f"printed {record.get('stdout_lines')} lines"
    return None


def _witness_holds(fact: Fact, item: Observed, index: int) -> bool:
    provenance = item.record.get("provenance") or {}
    if fact.kind == "mutation":
        return 0 <= index < len(item.record.get("args_before", [])) and item.mutated(index)
    if fact.kind == "aliasing":
        return index in item.record.get("result_is_argument", [])
    if fact.kind == "exception":
        return item.raised == fact.check.get("type")
    if fact.kind == "ties":
        return (item.record.get("ties") or {}).get("order") not in (None, "stable")
    if fact.kind == "order":
        return _order_flag(item, fact) is False
    if fact.kind == "provenance":
        return bool(provenance.get("numbers_kept") != provenance.get("numbers_checked"))
    if fact.kind == "stdout":
        return bool(item.record.get("stdout_chars"))
    return True


def _order_flag(item: Observed, fact: Fact) -> bool | None:
    """The sortedness an ``order`` fact is about, for one observation (None: unknown)."""
    if fact.check.get("target") == "result":
        flag = item.record.get("result_sorted")
        return flag if isinstance(flag, bool) else None
    index = fact.check.get("arg")
    return _sorted_after(item, index) if isinstance(index, int) else None


def _difference_parts(expected: dict[str, Any], actual: dict[str, Any]) -> list[str]:
    if expected.get("program") or actual.get("program"):
        return [part for part in ("exception", "exit_code", "stderr", "stdout")
                if canonical_json(expected.get(PROGRAM_PARTS[part])) != canonical_json(actual.get(PROGRAM_PARTS[part]))]
    parts = []
    if canonical_json(expected.get("exception")) != canonical_json(actual.get("exception")):
        parts.append("exception")
    for index, (left, right) in enumerate(zip(expected.get("args_after", []), actual.get("args_after", []),
                                              strict=False)):
        if canonical_json(left) != canonical_json(right):
            parts.append(f"args_after/{index}")
    if canonical_json(expected.get("result")) != canonical_json(actual.get("result")):
        parts.append("result")
    if sorted(expected.get("result_is_argument") or []) != sorted(actual.get("result_is_argument") or []):
        parts.append("result_is_argument")
    if expected.get("stdout") != actual.get("stdout") or expected.get("stdout_chars") != actual.get("stdout_chars"):
        parts.append("stdout")
    return parts


_NO_CASE = WorkloadCase(name="record", params={})
# Program records: the field that decides each difference part (stdout by its exact digest).
PROGRAM_PARTS = {"exception": "exception", "exit_code": "exit_code", "stderr": "stderr_text", "stdout": "stdout_sha256"}


def _broken_program_facts(contract: BehaviorContract, part: str, candidate: dict[str, Any]) -> list[Fact]:
    """Program facts the candidate's record itself breaks, for one differing part."""
    kinds = {"exit_code": {"exit"}, "exception": {"exception", "exit"}, "stderr": {"stderr"},
             "stdout": {"output"}}[part]
    found = []
    for fact in contract.facts:
        if fact.kind not in kinds:
            continue
        if fact.kind == "exception":
            if fact.check.get("claim") == "none" and candidate.get("exception"):
                found.append(fact)
        elif _program_violation(fact, candidate):
            found.append(fact)
    return found


def _broken_facts(contract: BehaviorContract, part: str, original: dict[str, Any], candidate: dict[str, Any]) -> list[Fact]:
    """The contract facts one observed difference (``part`` of ``_difference_parts``) breaks."""
    if original.get("program"):
        return _broken_program_facts(contract, part, candidate)
    found: list[Fact | None] = []
    if part.startswith("args_after/"):
        index = int(part.split("/")[1])
        found.append(contract.fact("mutation", arg=index))
        order = contract.fact("order", arg=index)
        if order is not None and _order_flag(Observed(_NO_CASE, original), order) is False and (
            _order_flag(Observed(_NO_CASE, candidate), order) is True
        ):
            found.append(order)
    elif part == "result_is_argument":
        aliased = set(original.get("result_is_argument") or []) | set(candidate.get("result_is_argument") or [])
        found.append(next((fact for fact in contract.facts if fact.kind == "aliasing" and fact.check.get("arg") in aliased),
                          contract.fact("aliasing")))
    elif part == "exception":
        raised = (original.get("exception") or {}).get("type")
        found.append(contract.fact("exception", type=raised) if raised else contract.fact("exception", claim="none"))
    elif part == "stdout":
        found.append(contract.fact("stdout"))
    elif part == "result" and not candidate.get("exception") and not original.get("exception"):
        # (When one side raised, the exception part names the fact; no result exists to judge.)
        found.extend(_result_fact(contract, original, candidate))
        order = contract.fact("order", target="result")
        if order is not None and original.get("result_sorted") is False and candidate.get("result_sorted") is True:
            found.append(order)
    return [fact for fact in found if fact is not None]


_TAG_TYPES = {"none": "NoneType", "int-hex": "int"}


def _observation_record(observation: dict[str, Any]) -> dict[str, Any]:
    """A contract-record view of a ``capture_call`` or program observation (what the oracle compares)."""
    from llmopt.runtime.program import is_program_observation

    if is_program_observation(observation):
        return _program_view(observation)
    encoded = observation.get("args_after")
    arguments = encoded[1] if isinstance(encoded, list) and len(encoded) == 2 and encoded[0] in {"tuple", "list"} else []
    record: dict[str, Any] = {
        "exception": observation.get("exception"), "args_after": arguments,
        "result_is_argument": observation.get("result_is_argument") or [],
        "stdout": str(observation.get("stdout", ""))[:400], "stdout_chars": len(str(observation.get("stdout", ""))),
    }
    if observation.get("exception") is None and "result" in observation:
        record["result"] = observation["result"]
        tag = observation["result"][0] if isinstance(observation["result"], list) and observation["result"] else None
        if isinstance(tag, str) and tag not in {"digest", "unsupported"}:
            record["result_type"] = _TAG_TYPES.get(tag, tag)
    return record


def facts_broken(contract: BehaviorContract, original: dict[str, Any], candidate: dict[str, Any]) -> list[str]:
    """The contract facts ("Fk: ...") that the differences between two contract records of one
    input (the original's, the candidate's) break."""
    found = [f"{fact.id}: {fact.text}" for part in _difference_parts(original, candidate)
             for fact in _broken_facts(contract, part, original, candidate)]
    return list(dict.fromkeys(found))


def breaks_contract(contract: BehaviorContract | None, expected: dict[str, Any], actual: dict[str, Any]) -> list[str]:
    """The contract facts ("Fk: ...") a candidate broke, from two ``capture_call`` observations of
    one input (the original's, the candidate's): for the oracle's readable counterexamples. Empty
    when the difference is not about a stated fact (a plain wrong value) or cannot be located."""
    if contract is None:
        return []
    return facts_broken(contract, _observation_record(expected), _observation_record(actual))


def annotate_readable(text: str, contract: BehaviorContract | None, expected: dict[str, Any], actual: dict[str, Any],
                      *, limit: int = 2000) -> str:
    """``text`` (a readable counterexample) plus the contract facts it breaks, within ``limit`` chars."""
    broken = breaks_contract(contract, expected, actual)
    if not broken:
        return text[:limit]
    extra = "\nThis breaks the behavior contract: " + " | ".join(broken)
    return (text[: max(0, limit - len(extra))] + extra)[:limit]


def _result_fact(contract: BehaviorContract, original: dict[str, Any], candidate: dict[str, Any]) -> list[Fact | None]:
    found: list[Fact | None] = []
    if original.get("result_type") != candidate.get("result_type"):
        found.append(contract.fact("result_type"))
    elif set(candidate.get("result_element_types") or []) - set(original.get("result_element_types") or []) or (
        (candidate.get("provenance") or {}).get("numbers_kept") != (candidate.get("provenance") or {}).get("numbers_checked")
    ):
        found.append(contract.fact("provenance") or contract.fact("result_type"))
    try:
        left, right = decode(original.get("result")), decode(candidate.get("result"))
        if isinstance(left, list) and isinstance(right, list) and left == right and left != [] and (
            [type(x) for x in left] != [type(x) for x in right]
        ):
            found.append(contract.fact("ties") or contract.fact("comparison"))
    except (ValueError, TypeError):
        pass
    return found


# ---------------------------------------------------------------- repair feedback

def small_inputs(contract: BehaviorContract, limit: int = 40) -> list[WorkloadCase]:
    """The contract's smallest generated inputs (search-side: the run seed, screened off the
    referee's reservation): the first inputs a failed candidate's counterexamples are sought on,
    so the model sees the smallest confirmed difference."""
    small = sorted((Observed(contract.cases[name], record) for name, record in contract.records.items()
                    if name in contract.cases and contract.cases[name].params.get("kind") is not None),
                   key=lambda item: (item.weight, item.case.name))
    return [item.case for item in small[:limit]]


def _program_view(observation: dict[str, Any], record: dict[str, Any] | None = None) -> dict[str, Any]:
    from llmopt.runtime.contract_probe import program_features

    view = {**(record or {}), **program_features(observation)}
    view["stderr_text"] = observation.get("stderr")
    view["observation"] = observation
    return view


# ---------------------------------------------------------------- briefing assembly

# The context sections the guidance adds (``guidance_sections``).
GUIDANCE_SECTIONS = ("behavior_contract", "performance_advice", "line_profile")


def guidance_sections(
    mode: str, contract: BehaviorContract | None, advice: dict[str, Any] | None, original: Path, task: TaskSpec,
    *, max_examples: int = MAX_EXAMPLES, max_findings: int = 8, line_profile: bool = True,
) -> dict[str, Any]:
    """The context sections for a guidance mode ("contract", "advice", "full")."""
    from llmopt import performance_advisor

    sections: dict[str, Any] = {}
    if mode in {"contract", "full"} and contract is not None and contract.facts:
        sections["behavior_contract"] = contract.to_context(max_examples=max_examples)
    if mode in {"advice", "full"} and advice is not None:
        sections["performance_advice"] = performance_advisor.to_context(advice, max_findings=max_findings)
        profile = performance_advisor.line_profile_context(advice, original, task) if line_profile else None
        if profile is not None:
            sections["line_profile"] = profile
    return sections


def contract_briefing(
    executor: Any, original_root: Path, task: TaskSpec, *, seed: int, budget_seconds: float = 20.0,
    heldout: Any = None,
) -> tuple[dict[str, Any], BehaviorContract]:
    """The behavior contract as context sections, for a method outside the optimizer (a baseline
    ablation "B3 + contract"): merge the sections into that method's context and build its messages
    with ``providers.base.messages``, whose system prompt then adds the contract line. Harness compute
    only (the original runs in the worker on inputs generated with ``seed``); no model call.
    ``heldout``: the referee's reservation, which the generated inputs avoid (heldout.py); None
    builds it here (a worker failure leaves the inputs unscreened, noted in the contract)."""
    notes: list[str] = []
    if heldout is None and task.workload.domain is not None:
        from llmopt.heldout import build_heldout

        try:
            heldout = build_heldout(getattr(executor, "executor", executor), original_root, task)
        except ExecutionError as exc:
            notes.append(f"held-out reservation unavailable: {str(exc)[:200]}")
    contract = build_contract(executor, original_root, task, seed=seed, budget_seconds=budget_seconds,
                              heldout=heldout)
    contract.notes[:0] = notes
    return guidance_sections("contract", contract, None, original_root, task), contract


def fit_guidance(
    context: dict[str, Any], mode: str, contract: BehaviorContract | None, advice: dict[str, Any] | None,
    original: Path, task: TaskSpec, size: Any, max_chars: int,
) -> tuple[dict[str, Any], list[str]]:
    """Add the guidance sections, trimming (examples first, then the line profile, then findings,
    then whole sections) until ``size(context)`` fits ``max_chars``."""
    # (mode, max_examples, line_profile, max_findings), least trimmed first.
    steps: list[tuple[str, int, bool, int]] = [
        (mode, MAX_EXAMPLES, True, 8), (mode, 3, True, 8), (mode, 3, False, 8), (mode, 1, False, 3),
        (mode, 0, False, 1), ("contract" if mode == "full" else mode, 0, False, 1),
    ]
    trims: list[str] = []
    for step_mode, examples, profile, findings in steps:
        sections = guidance_sections(step_mode, contract, advice, original, task, max_examples=examples,
                                     line_profile=profile, max_findings=findings)
        candidate = {**context, **sections}
        if size(candidate) <= max_chars:
            return candidate, trims
        trims.append(f"Guidance trimmed to fit max_context_chars (mode {step_mode}, {examples} examples, "
                     f"line profile {'on' if profile else 'off'}, {findings} findings).")
    trims.append("guidance dropped: it does not fit max_context_chars")
    return dict(context), trims
