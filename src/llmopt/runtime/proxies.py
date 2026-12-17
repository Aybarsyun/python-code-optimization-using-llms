"""Worker side of the small-scope prover (controller: ``llmopt.smallscope``).

Runs one version of the code on many small inputs in one worker process and returns digests,
so the controller can compare versions without moving every observation across processes.

Inputs come from *skeletons*: a generated argument list whose element positions (the task's
``element_paths``) are replaced by holes. A hole is filled with

- a rank proxy (weak-order enumeration, random weak orders): an object that supports only
  comparisons with proxies of its own family (``< <= > >= == !=``) and ``== None``. ``hash``
  is recorded but not raised (it caps the tier at evidence; the run goes on and can still
  refute). Everything else is recorded, then raised as ``PremiseViolation`` (a BaseException,
  so ``except Exception`` in code under test cannot swallow it);
- a real value (lattice inputs, explicit inputs), observed with the harness's own
  ``capture_call``.

Proxies are family-shaped: a numeric proxy has numeric slots and no container slots, a list
proxy has container slots and no numeric conversions, so C code that branches on a slot check
without calling a method (``'' % x`` checks PyMapping_Check) takes the branch a real value of that
family would take. A TypeError that escapes a call made with proxies is a premise violation:
it usually means C code rejected the proxy where it would have accepted a real value.
"""
from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import itertools
import json
import math
import random
from collections.abc import Callable, Iterator, MutableSequence
from pathlib import Path
from types import ModuleType
from typing import Any

from llmopt.runtime.observations import MUTABLE_CONTAINERS, UnsupportedObservation, capture_call, encode

SUPPORTED_FAMILIES = ("number", "list")
NUMERIC_TYPES = (int, float, bool)


class PremiseViolation(BaseException):
    """Code under test did something with an element other than comparing it."""


class _Recorder:
    """Per-input record of what the code did with proxies."""

    def __init__(self) -> None:
        self.ops: set[str] = set()
        self.violations: list[str] = []

    def reset(self) -> None:
        self.ops = set()
        self.violations = []


RECORDER = _Recorder()
_get = object.__getattribute__
_set = object.__setattr__


def _violate(op: str) -> Any:
    RECORDER.violations.append(op)
    raise PremiseViolation(op)


def _kind(value: Any) -> str:
    return "None" if value is None else type(value).__name__


def _comparison(name: str, compare: Callable[[int, int], bool]) -> Callable[[Any, Any], bool]:
    def method(self: Any, other: Any) -> bool:
        if type(other) is type(self):
            RECORDER.ops.add(name)
            return compare(_get(self, "_r"), _get(other, "_r"))
        if other is None and name in ("eq", "ne"):
            RECORDER.ops.add(f"{name}_none")
            return name == "ne"
        return _violate(f"{name}:{_kind(other)}")  # type: ignore[no-any-return]

    method.__name__ = f"__{name}__"
    return method


def _violating(name: str) -> Callable[..., Any]:
    def method(self: Any, *args: Any, **kwargs: Any) -> Any:
        return _violate(name)

    method.__name__ = f"__{name}__"
    return method


def _getattribute(self: Any, name: str) -> Any:
    return _violate(f"getattr:{name}")


def _setattr(self: Any, name: str, value: Any) -> None:
    _violate(f"setattr:{name}")


def _delattr(self: Any, name: str) -> None:
    _violate(f"delattr:{name}")


def _hash(self: Any) -> int:
    # Recorded, not raised, so the run goes on and can still refute; the controller demotes any
    # input that hashes an element below L3 (a hash is not a comparison, and no finite set of
    # hash functions stands for every real one).
    RECORDER.ops.add("hash")
    return int(_get(self, "_r")) + 1


_COMPARISONS = {
    "lt": lambda a, b: a < b, "le": lambda a, b: a <= b, "gt": lambda a, b: a > b,
    "ge": lambda a, b: a >= b, "eq": lambda a, b: a == b, "ne": lambda a, b: a != b,
}
# Methods every proxy family turns into violations. No container or numeric slots here:
# those are family-specific so that slot checks in C code see the family's real shape.
_COMMON = ("str", "repr", "format", "bytes", "dir", "sizeof", "reduce", "reduce_ex", "bool")
# int and float both have these slots (PyNumber_Check, PyIndex_Check for int). A numeric
# proxy must NOT have __getitem__/__len__/__iter__/__contains__: `'' % x` checks
# PyMapping_Check without calling anything, so a list-shaped proxy would silently pass where
# a real int raises TypeError.
_NUMERIC = (
    "add", "radd", "iadd", "sub", "rsub", "isub", "mul", "rmul", "imul", "truediv", "rtruediv",
    "itruediv", "floordiv", "rfloordiv", "ifloordiv", "mod", "rmod", "imod", "divmod", "rdivmod",
    "pow", "rpow", "ipow", "lshift", "rlshift", "ilshift", "rshift", "rrshift", "irshift", "and",
    "rand", "iand", "xor", "rxor", "ixor", "or", "ror", "ior", "neg", "pos", "abs", "invert",
    "int", "float", "index", "complex", "round", "trunc", "floor", "ceil",
)
# A real list's slots: sequence/mapping access, concatenation and repetition, no hash.
_LIST = (
    "len", "iter", "reversed", "contains", "getitem", "setitem", "delitem", "add", "radd",
    "iadd", "mul", "rmul", "imul", "hash",
)


def _family_class(name: str, violating: tuple[str, ...], hashable: bool) -> type:
    namespace: dict[str, Any] = {"__slots__": ("_r", "_p")}
    for op, compare in _COMPARISONS.items():
        namespace[f"__{op}__"] = _comparison(op, compare)
    for op in _COMMON + violating:
        namespace[f"__{op}__"] = _violating(op)
    if hashable:
        namespace["__hash__"] = _hash
    namespace["__getattribute__"] = _getattribute
    namespace["__setattr__"] = _setattr
    namespace["__delattr__"] = _delattr
    return type(name, (), namespace)


NumberProxy = _family_class("NumberProxy", _NUMERIC, hashable=True)
ListProxy = _family_class("ListProxy", _LIST, hashable=False)
# A real list carries the sequence flag that `match` checks without calling anything
# (case [a, b]); registering sets it, so a sequence pattern calls len() and is recorded.
MutableSequence.register(ListProxy)
PROXY_CLASSES = {"number": NumberProxy, "list": ListProxy}
_PROXY_TYPES = frozenset(PROXY_CLASSES.values())


def make_proxy(family: str, rank: int, position: int) -> Any:
    proxy: Any = object.__new__(PROXY_CLASSES[family])
    _set(proxy, "_r", rank)
    _set(proxy, "_p", position)
    return proxy


# ---- encoded values (the observations.encode format) and skeletons ----

HOLE = ["hole"]


def decode(value: Any) -> Any:
    tag = value[0]
    if tag == "none":
        return None
    if tag in ("bool", "str"):
        return value[1]
    if tag == "int":
        return int(value[1])
    if tag == "int-hex":
        return int(value[1], 16)
    if tag == "float":
        return math.nan if value[1] == "nan" else float.fromhex(value[1])
    if tag == "bytes":
        return base64.b64decode(value[1])
    if tag == "list":
        return [decode(item) for item in value[1]]
    if tag == "tuple":
        return tuple(decode(item) for item in value[1])
    if tag == "dict":
        return {decode(key): decode(item) for key, item in value[1]}
    if tag == "set":
        return {decode(item) for item in value[1]}
    if tag == "frozenset":
        return frozenset(decode(item) for item in value[1])
    raise ValueError(f"Cannot decode {tag!r}.")


def parse_path(path: str) -> tuple[int, int]:
    """'0[*][*]' -> (argument 0, depth 2)."""
    index, _, rest = path.partition("[")
    depth = path.count("[*]")
    if not index.isdigit() or "[" + rest != "[*]" * depth or depth < 1:
        raise ValueError(f"Invalid element path {path!r}; expected e.g. '0[*]' or '1[*][*]'.")
    return int(index), depth


def _leaves(value: Any, depth: int, found: list[Any]) -> Any:
    """Replace the items ``depth`` container levels down by holes, collecting them."""
    if type(value) not in (list, tuple):
        raise ValueError(f"Element path crosses a {type(value).__name__}, not a list or tuple.")
    if depth == 1:
        found.extend(value)
        return type(value)(HOLE for _ in value)
    return type(value)(_leaves(item, depth - 1, found) for item in value)


def skeleton_of(arguments: list[Any], paths: list[str]) -> tuple[Any, list[Any]]:
    """Encoded skeleton with holes, and the element values in hole order."""
    arguments = list(arguments)
    elements: list[Any] = []
    holes: dict[int, Any] = {}
    for path in paths:
        index, depth = parse_path(path)
        if index >= len(arguments) or index in holes:
            raise ValueError(f"Element path {path!r} does not match the arguments.")
        found: list[Any] = []
        holes[index] = _leaves(arguments[index], depth, found)
        elements.extend(found)
    encoded = []
    for index, argument in enumerate(arguments):
        encoded.append(_encode_with_holes(holes[index]) if index in holes else encode(argument))
    return ["list", encoded], elements


def element_types(arguments: list[Any], paths: list[str]) -> list[list[str]]:
    """Per element path, the sorted type names of the elements found there: the value-type
    signature of one input ([["int"], ["float"]] for ints in argument 0 and floats in 1)."""
    signature = []
    for path in paths:
        index, depth = parse_path(path)
        found: list[Any] = []
        if index < len(arguments):
            _leaves(arguments[index], depth, found)
        signature.append(sorted({type(item).__name__ for item in found}))
    return signature


def legal(signature: list[list[str]], signatures: list[list[list[str]]] | None) -> bool:
    """Whether some mined input had, at every path, at least these element types: a concrete
    counterexample must look like an input the domain generates (no float where it emits only
    ints), or a refutation would rest on an illegal input."""
    if signatures is None:
        return True
    return any(all(set(mine) <= set(theirs) for mine, theirs in zip(signature, other)) for other in signatures)


def _encode_with_holes(value: Any) -> Any:
    if value is HOLE:
        return HOLE
    return [type(value).__name__, [_encode_with_holes(item) for item in value]]


def builder(skeleton: Any) -> Callable[[Iterator[Any]], list[Any]]:
    """A function that builds fresh arguments from the skeleton, filling holes in order."""
    def build(node: Any, values: Iterator[Any]) -> Any:
        tag = node[0]
        if tag == "hole":
            return next(values)
        if tag == "list":
            return [build(item, values) for item in node[1]]
        if tag == "tuple":
            return tuple(build(item, values) for item in node[1])
        return decode(node)

    def make(values: Iterator[Any]) -> list[Any]:
        return list(build(skeleton, values))

    return make


def family_of(elements: list[Any]) -> str:
    if not elements:
        return "none"
    kinds = set()
    for item in elements:
        if type(item) in NUMERIC_TYPES:
            kinds.add("number")
        elif type(item) is list:
            kinds.add("list")
        elif type(item) is tuple:
            kinds.add("tuple")
        elif type(item) is str:
            kinds.add("str")
        else:
            kinds.add("other")
    return kinds.pop() if len(kinds) == 1 else "mixed"


# ---- weak orders ----

_WEAK_ORDERS: dict[int, list[tuple[int, ...]]] = {}


def _set_partitions(size: int) -> Iterator[list[int]]:
    """Restricted growth strings: block index per position, blocks numbered by first use."""
    if size == 0:
        yield []
        return
    current = [0] * size

    def extend(position: int, blocks: int) -> Iterator[list[int]]:
        if position == size:
            yield list(current)
            return
        for block in range(blocks + 1):
            current[position] = block
            yield from extend(position + 1, max(blocks, block + 1))

    current[0] = 0
    yield from extend(1, 1)


def weak_orders(size: int) -> list[tuple[int, ...]]:
    """Every weak order (ordered set partition) of ``size`` positions as dense rank vectors,
    in a fixed canonical order. len(weak_orders(n)) is the ordered Bell number of n."""
    if size not in _WEAK_ORDERS:
        orders = []
        for partition in _set_partitions(size):
            blocks = max(partition, default=-1) + 1
            for ranking in itertools.permutations(range(blocks)):
                orders.append(tuple(ranking[block] for block in partition))
        _WEAK_ORDERS[size] = orders
    return _WEAK_ORDERS[size]


def random_weak_order(size: int, rng: random.Random) -> tuple[int, ...]:
    if size == 0:
        return ()
    blocks = size if rng.random() < 0.5 else rng.randint(1, size)
    raw = [rng.randrange(blocks) for _ in range(size)]
    dense = {value: rank for rank, value in enumerate(sorted(set(raw)))}
    return tuple(dense[value] for value in raw)


# ---- observing one call ----

def _proxy_encode(value: Any, positions: bool, active: set[int]) -> Any:
    kind = type(value)
    if kind in _PROXY_TYPES:
        return ["e", _get(value, "_p") if positions else _get(value, "_r")]
    if value is None or kind in (bool, int, str, float, bytes):
        return encode(value)
    if id(value) in active:
        raise UnsupportedObservation("Cyclic values require a task-specific observer.")
    active.add(id(value))
    try:
        if kind in (list, tuple):
            return [kind.__name__, [_proxy_encode(item, positions, active) for item in value]]
        if kind is dict:
            return ["dict", [[_proxy_encode(key, positions, active), _proxy_encode(item, positions, active)]
                             for key, item in value.items()]]
        if kind in (set, frozenset):
            items = [_proxy_encode(item, positions, active) for item in value]
            return [kind.__name__, sorted(items, key=lambda item: json.dumps(item))]
        raise UnsupportedObservation(f"{kind.__module__}.{kind.__qualname__} needs a task-specific observer.")
    finally:
        active.discard(id(value))


def _safe_message(exc: BaseException) -> str:
    try:
        return str(exc)
    except PremiseViolation:
        return "<message uses an element>"


def proxy_call(function: Callable[..., Any], arguments: list[Any]) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    """Call with proxy arguments: (rank observation, position observation, violations)."""
    RECORDER.reset()
    stdout, stderr = io.StringIO(), io.StringIO()
    result: Any = None
    error: dict[str, str] | None = None
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        try:
            result = function(*arguments)
        except PremiseViolation:
            pass  # recorded where it was raised
        except RecursionError:
            # Proxy methods add Python frames that real comparisons do not.
            RECORDER.violations.append("recursion-limit")
        except TypeError as exc:
            RECORDER.violations.append("typeerror-escaped")
            error = {"type": f"{type(exc).__module__}.{type(exc).__qualname__}", "message": _safe_message(exc)}
        except Exception as exc:
            error = {"type": f"{type(exc).__module__}.{type(exc).__qualname__}", "message": _safe_message(exc)}
        except BaseException as exc:  # SystemExit, GeneratorExit, ...: not plausible behavior
            RECORDER.violations.append(f"base-exception:{type(exc).__name__}")
    observations = []
    for positions in (False, True):
        try:
            encoded_result = _proxy_encode(result, positions, set())
        except UnsupportedObservation as exc:
            encoded_result = ["unsupported", str(exc)[:200]]
            if "unsupported-result" not in RECORDER.violations:
                RECORDER.violations.append("unsupported-result")
        observation: dict[str, Any] = {
            "result": encoded_result, "exception": error,
            "args_after": _proxy_encode(tuple(arguments), positions, set()),
            "kwargs_after": ["dict", []], "stdout": stdout.getvalue(), "stderr": stderr.getvalue(),
        }
        if type(result) not in _PROXY_TYPES and isinstance(result, MUTABLE_CONTAINERS):
            observation["result_is_argument"] = [index for index, value in enumerate(arguments) if value is result]
        observations.append(observation)
    return observations[0], observations[1], list(RECORDER.violations)


def real_call(function: Callable[..., Any], arguments: list[Any]) -> dict[str, Any]:
    try:
        return capture_call(function, tuple(arguments))
    except UnsupportedObservation as exc:
        return {"unsupported": str(exc)[:200]}


def digest(value: Any) -> bytes:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).digest()


# ---- input sources ----

def _inputs(source: dict[str, Any]) -> list[tuple[int, Any]]:
    """(group index, ranks or value indices) per input, in canonical order."""
    kind = source["kind"]
    groups = source["groups"]
    items: list[tuple[int, Any]] = []
    if kind == "weak_orders":
        for number, group in enumerate(groups):
            items.extend((number, ranks) for ranks in weak_orders(group["m"]))
    elif kind == "random_orders":
        rng = random.Random(source["seed"])
        for number, group in enumerate(groups):
            items.extend((number, random_weak_order(group["m"], rng)) for _ in range(group["count"]))
    elif kind == "lattice":
        rng = random.Random(source["seed"])
        for number, group in enumerate(groups):
            width = len(source["values"][group["family"]]) if group["m"] else 1
            if group.get("count") is None:
                items.extend((number, choice) for choice in itertools.product(range(width), repeat=group["m"]))
            else:
                items.extend(
                    (number, tuple(rng.randrange(width) for _ in range(group["m"]))) for _ in range(group["count"])
                )
    elif kind == "explicit":
        items.extend((number, None) for number in range(len(groups)))
    else:
        raise ValueError(f"Unknown small-scope source {kind!r}.")
    return items


def _execution_order(total: int, order: str, first: int | None) -> list[int]:
    if order == "ascending":
        return list(range(total))
    if order == "descending":
        # A non-empty mid-size input first, so state carried from the first call of a fresh
        # process shows up on an input the ascending pass reached only after many calls.
        rest = [index for index in range(total - 1, -1, -1) if index != first]
        return ([first] if first is not None else []) + rest
    raise ValueError(f"Unknown order {order!r}.")


class _Runner:
    def __init__(self, function: Callable[..., Any], source: dict[str, Any]) -> None:
        self.function = function
        self.source = source
        self.kind = source["kind"]
        self.proxies = self.kind in ("weak_orders", "random_orders")
        groups = source["groups"]
        if self.kind == "explicit":
            self.builders = [builder(["list", item]) for item in groups]
        else:
            self.builders = [builder(group["skeleton"]) for group in groups]
        self.values = {family: [decode(item) for item in items] for family, items in source.get("values", {}).items()}
        self.items = _inputs(source)

    def arguments(self, index: int) -> list[Any]:
        number, choice = self.items[index]
        build = self.builders[number]
        if self.kind == "explicit":
            return build(iter(()))
        group = self.source["groups"][number]
        if self.proxies:
            family = group["family"]
            return build(make_proxy(family, rank, position) for position, rank in enumerate(choice))
        values = self.values.get(group["family"], [])
        return build(iter([values[item] for item in choice]))

    def run(self, index: int) -> tuple[Any, Any, list[str]]:
        arguments = self.arguments(index)
        if self.proxies:
            return proxy_call(self.function, arguments)
        if self.kind == "lattice" and "signatures" in self.source and not legal(
            element_types(arguments, self.source["paths"]), self.source["signatures"],
        ):
            # Not an input the domain generates (a float where it emits only ints): skipped,
            # identically for both versions.
            skipped = {"skipped": "outside the domain's element types"}
            return skipped, skipped, []
        observation = real_call(self.function, arguments)
        flags = ["unsupported-result"] if "unsupported" in observation else []
        return observation, observation, flags

    def describe(self, index: int) -> dict[str, Any]:
        number, choice = self.items[index]
        return {"group": number, "choice": list(choice) if choice is not None else None}


def run_inputs(function: Callable[..., Any], spec: dict[str, Any]) -> dict[str, Any]:
    source = spec["source"]
    runner = _Runner(function, source)
    total = len(runner.items)
    output = spec.get("output", "chunks")
    if output == "detail":
        details = []
        for index in spec["indices"]:
            rank, position, violations = runner.run(index)
            detail = {
                "index": index, **runner.describe(index), "rank": rank, "position": position,
                "violations": violations,
            }
            if runner.kind == "explicit":
                detail["arguments"] = source["groups"][detail["group"]]
            details.append(detail)
        return {"total": total, "details": details}
    order = _execution_order(total, spec.get("order", "ascending"), spec.get("first"))
    rank_digests: list[bytes] = [b""] * total
    position_digests: list[bytes] = [b""] * total
    violated = bytearray(total)
    ops: dict[str, int] = {}
    first_violations: list[dict[str, Any]] = []
    violation_ops: dict[str, int] = {}
    for index in order:
        rank, position, violations = runner.run(index)
        rank_digests[index] = digest(rank)
        position_digests[index] = digest(position) if runner.proxies else rank_digests[index]
        for op in RECORDER.ops if runner.proxies else ():
            ops[op] = ops.get(op, 0) + 1
        if violations:
            violated[index] = 1
            for op in set(violations):
                violation_ops[op] = violation_ops.get(op, 0) + 1
            if len(first_violations) < 5:
                first_violations.append({"index": index, **runner.describe(index), "violations": violations[:5]})
    chunk = int(spec.get("chunk", 256))
    result: dict[str, Any] = {
        "total": total, "ops": ops, "violation_count": sum(violated), "violation_ops": violation_ops,
        "first_violations": first_violations,
    }
    if output == "digests":
        result["rank"] = [item.hex()[:32] for item in rank_digests]
        result["position"] = [item.hex()[:32] for item in position_digests]
        result["violated"] = [index for index in range(total) if violated[index]]
        return result
    result["rank_chunks"] = [
        hashlib.sha256(b"".join(rank_digests[start:start + chunk])).hexdigest() for start in range(0, total, chunk)
    ]
    result["position_chunks"] = [
        hashlib.sha256(b"".join(position_digests[start:start + chunk])).hexdigest()
        for start in range(0, total, chunk)
    ]
    result["violated_chunks"] = [
        start // chunk for start in range(0, total, chunk) if any(violated[start:start + chunk])
    ]
    return result


# ---- mining the domain ----

def _frozen(value: Any) -> Any:
    """A hashable stand-in that is equal exactly when the values are (lists become tuples)."""
    if type(value) in (list, tuple):
        return (type(value) is list, tuple(_frozen(item) for item in value))
    return value


def _generate(adapter: ModuleType, spec: dict[str, Any], size: int, kind: str, seed: int) -> list[Any]:
    params = {**spec.get("fixed", {}), spec["size"]: size, "kind": kind, "seed": seed}
    if hasattr(adapter, "arguments"):
        return list(adapter.arguments(params))
    return list(adapter.generate(size, kind, random.Random(seed)))


def generated(adapter: ModuleType, source: dict[str, Any]) -> dict[str, Any]:
    """Real domain inputs as an explicit source: {"cases": [[size, kind, seed], ...], "size", "fixed"}."""
    groups = [[encode(item) for item in _generate(adapter, source, size, kind, seed)]
              for size, kind, seed in source["cases"]]
    return {"kind": "explicit", "groups": groups}


def _totally_ordered(value: Any) -> bool:
    """A list whose comparisons with other such lists form a total preorder: lists all the way
    down to finite int/float/bool leaves (a tuple next to a list would raise TypeError)."""
    if type(value) is list:
        return all(_totally_ordered(item) for item in value)
    return type(value) in NUMERIC_TYPES and (type(value) is not float or math.isfinite(value))


def mine(adapter: ModuleType, spec: dict[str, Any]) -> dict[str, Any]:
    """Skeletons per size, element families, value classes and equal-but-distinct twins."""
    paths = spec["element_paths"]
    kinds = spec["kinds"]

    def arguments(size: int, kind: str, seed: int) -> list[Any]:
        return _generate(adapter, spec, size, kind, seed)

    skeletons: dict[str, list[dict[str, Any]]] = {}
    saturated: dict[str, bool] = {}
    signatures: dict[str, list[list[str]]] = {}
    for size in spec["sizes"]:
        seen: dict[str, dict[str, Any]] = {}
        late_new = False
        seeds = spec["seeds_small"] if size <= spec["small_limit"] else spec["seeds_large"]
        for seed in range(seeds):
            for kind in kinds:
                generated = arguments(size, kind, seed)
                signature = element_types(generated, paths)
                signatures.setdefault(json.dumps(signature), signature)
                skeleton, elements = skeleton_of(generated, paths)
                family = family_of(elements)
                key = json.dumps([skeleton, family], sort_keys=True)
                if key not in seen:
                    seen[key] = {"skeleton": skeleton, "family": family, "m": len(elements)}
                    if seed >= seeds // 2:
                        late_new = True
        skeletons[str(size)] = sorted(seen.values(), key=lambda item: json.dumps(item, sort_keys=True))
        saturated[str(size)] = not late_new
    # Element values: classes of equal values per family with every encoding seen (1, 1.0 and
    # True are one class). Twins are distinct encodings of one class seen together in one
    # input: then which of two equal elements a version returns is visible to the oracle.
    classes: dict[str, dict[Any, dict[str, Any]]] = {}
    twins: dict[str, list[Any]] = {}
    nonfinite = False
    for size in spec["value_sizes"]:
        for seed in range(spec["value_seeds"]):
            for kind in kinds:
                generated = arguments(size, kind, 10_000 + seed)
                signature = element_types(generated, paths)
                signatures.setdefault(json.dumps(signature), signature)
                _, elements = skeleton_of(generated, paths)
                family = family_of(elements)
                if family in ("none", "mixed", "other"):
                    continue
                together: dict[Any, dict[str, Any]] = {}
                for item in elements:
                    if family == "number" and type(item) is float and not math.isfinite(item):
                        nonfinite = True
                        continue
                    if family == "list" and not _totally_ordered(item):
                        # [nan] or [1, 'a'] or [[1], (1,)]: list comparison is not a total preorder.
                        nonfinite = True
                        continue
                    try:
                        key = _frozen(item)
                        hash(key)
                    except TypeError:
                        continue
                    encoded = encode(item)
                    text = json.dumps(encoded, sort_keys=True)
                    together.setdefault(key, {})[text] = encoded
                    entry = classes.setdefault(family, {}).setdefault(key, {"value": item, "encodings": {}})
                    entry["encodings"][text] = encoded
                for group in together.values():
                    if len(group) > 1:
                        twins.setdefault(f"{family}:{sorted(group)}", [group[text] for text in sorted(group)])
    value_classes: dict[str, list[list[Any]]] = {}
    for family, bucket in classes.items():
        entries = list(bucket.values())
        try:
            entries.sort(key=lambda entry: entry["value"])
        except TypeError:
            entries.sort(key=lambda entry: json.dumps(encode(entry["value"])))
        value_classes[family] = [
            [entry["encodings"][text] for text in sorted(entry["encodings"])] for entry in entries
        ]
    return {
        "skeletons": skeletons, "saturated": saturated, "value_classes": value_classes,
        "twins": list(twins.values())[:256], "nonfinite": nonfinite,
        # Only the maximal signatures matter for legal(); keep them all (they are few).
        "signatures": [signatures[key] for key in sorted(signatures)],
    }


def execute(project: Path, adapter: ModuleType, spec: dict[str, Any]) -> dict[str, Any]:
    if spec["mode"] == "mine":
        if not hasattr(adapter, "entry"):
            raise ValueError("The adapter has no entry(project) function; small-scope checks need one.")
        entry = adapter.entry(project)
        result = mine(adapter, spec)
        result["entry"] = getattr(entry, "__name__", "entry")
        return result
    if spec["mode"] == "run":
        function = adapter.entry(project)
        if spec["source"]["kind"] == "generated":
            spec = {**spec, "source": generated(adapter, spec["source"])}
        return run_inputs(function, spec)
    raise ValueError(f"Unknown small-scope mode {spec['mode']!r}.")
