from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
    SerializationInfo,
)


RunStatus = Literal["improved", "unchanged", "error", "interrupted"]
MeasurementPhase = Literal["search", "validation"]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False, strict=True)


class WorkloadCase(Record):
    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")
    params: dict[str, JsonValue] = Field(default_factory=dict)
    weight: float = Field(default=1.0, gt=0)


class ProjectSpec(Record):
    root: str
    include: list[str] = Field(min_length=1)
    editable: list[str] = Field(min_length=1)
    context: list[str] = Field(default_factory=list)
    import_roots: list[str] = Field(default_factory=lambda: ["."])
    protected: list[str] = Field(default_factory=lambda: ["tests"])
    max_snapshot_bytes: int = Field(default=50_000_000, gt=0, le=1_000_000_000)
    max_snapshot_files: int = Field(default=5000, gt=0, le=100_000)


class CheckSpec(Record):
    command: list[str] = Field(min_length=1)
    timeout_seconds: float = Field(default=60, gt=0, le=3600)


class WorkloadDomain(Record):
    """The legal inputs a task accepts, so inputs can be generated rather than only listed.

    A generated input is an ordinary workload case: its params are ``fixed`` plus the size
    parameter, ``kind`` and ``seed``. The adapter's prepare/observe build the data from those
    params, so generated and declared cases share one code path. Kinds name input shapes
    (for example random, sorted, duplicates, empty); the first kind is the typical shape
    used for timing across sizes.
    """

    size: str = Field(min_length=1, max_length=80)
    min_size: int = Field(ge=0)
    max_size: int = Field(gt=0, le=1_000_000_000)
    kinds: list[str] = Field(min_length=1, max_length=16)
    fixed: dict[str, JsonValue] = Field(default_factory=dict)
    # One call of the ORIGINAL at max_size on the typical kind must finish within this,
    # so probing the largest legal size stays affordable.
    max_original_seconds: float = Field(default=5.0, gt=0, le=600)
    # Where the elements are in the generated argument list, for the small-scope prover:
    # "0[*]" is every item of argument 0, "0[*][*]" every item of every item. Elements are
    # values the code may only compare; everything else (lengths, other arguments) is shape.
    # Unset (the default) leaves the task as it was: it is not serialized.
    element_paths: list[str] | None = Field(default=None, min_length=1, max_length=8)
    # Kinds that only the behavior oracle draws (BehaviorOracle(oracle_kinds=True): the v2 run's
    # generated and directed inputs, and the referee from REFEREE_VERSION 3). Declared cases,
    # probes, the contract, hidden and timing inputs use ``kinds`` only, so v1 never sees them.
    # For example "wide": integers near 2**70, which no fixed-width representation holds.
    # Unset (the default) is not serialized.
    oracle_kinds: list[str] | None = Field(default=None, min_length=1, max_length=4)
    # A cheaper stand-in for an ORIGINAL too slow beyond max_size (pure recursion such as fib):
    # "memoize" rebinds the editable modules' functions to functools.cache in the worker, so the
    # behavior oracle's Extended source can compare at sizes in (max_size, reference_max_size].
    # Keep the memoized recursion depth well under ~3,000 (CPython 3.12+ stops near 3,333).
    # Set together; unset (the default) is not serialized.
    reference: Literal["memoize"] | None = None
    reference_max_size: int | None = Field(default=None, gt=0, le=1_000_000)

    @model_serializer(mode="wrap")
    def _omit_unset(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        for name in ("element_paths", "oracle_kinds", "reference", "reference_max_size"):
            if getattr(self, name) is None:
                data.pop(name, None)
        return data

    def has_kind(self, kind: str) -> bool:
        return kind in self.kinds or kind in (self.oracle_kinds or ())

    @model_validator(mode="after")
    def coherent(self) -> WorkloadDomain:
        import re

        if self.max_size <= self.min_size:
            raise ValueError("Domain max_size must exceed min_size.")
        if (self.reference is None) != (self.reference_max_size is None):
            raise ValueError("Domain reference and reference_max_size are set together.")
        if self.reference_max_size is not None and self.reference_max_size <= self.max_size:
            raise ValueError("Domain reference_max_size must exceed max_size.")
        every = self.kinds + (self.oracle_kinds or [])
        if len(set(every)) != len(every):
            raise ValueError("Domain kinds and oracle_kinds must be unique.")
        for kind in every:
            if not re.fullmatch(r"[a-z][a-z0-9_-]{0,31}", kind):
                raise ValueError(f"Domain kind {kind!r} must be a short lowercase name.")
        reserved = {self.size, "kind", "seed"} & set(self.fixed)
        if reserved:
            raise ValueError(f"Domain fixed params cannot set {sorted(reserved)}; they vary per input.")
        if self.element_paths is not None:
            if len(set(self.element_paths)) != len(self.element_paths):
                raise ValueError("Domain element_paths must be unique.")
            arguments = [path.split("[", 1)[0] for path in self.element_paths]
            for path in self.element_paths:
                if not re.fullmatch(r"\d{1,2}(\[\*\]){1,4}", path):
                    raise ValueError(f"Element path {path!r} must look like '0[*]' or '1[*][*]'.")
            if len(set(arguments)) != len(arguments):
                raise ValueError("Each argument may appear in only one element path.")
        return self


class WorkloadSpec(Record):
    adapter: str
    search: list[WorkloadCase] = Field(min_length=1)
    validation: list[WorkloadCase] = Field(min_length=1)
    probes: list[WorkloadCase] = Field(default_factory=list, max_length=64)
    probe_dimensions: list[str] = Field(default_factory=list, max_length=8)
    # The parameter that means "input size" for scaling diagnostics. Optional:
    # without it the run reports no scaling verdict rather than guessing a key.
    scale_dimension: str | None = Field(default=None, min_length=1, max_length=80)
    # Optional legal input domain for generated inputs; tasks without one use only listed cases.
    domain: WorkloadDomain | None = None

    @model_validator(mode="after")
    def distinct_cases(self) -> WorkloadSpec:
        names = [case.name for case in self.search + self.validation + self.probes]
        if len(names) != len(set(names)):
            raise ValueError("Workload names must be unique across search, probes, and validation.")
        import json

        search_params = {
            json.dumps(case.params, sort_keys=True, allow_nan=False) for case in self.search
        }
        for case in self.validation:
            if json.dumps(case.params, sort_keys=True, allow_nan=False) in search_params:
                raise ValueError("Validation parameters must differ from search parameters.")
        used = search_params | {
            json.dumps(case.params, sort_keys=True, allow_nan=False) for case in self.validation
        }
        for case in self.probes:
            params = json.dumps(case.params, sort_keys=True, allow_nan=False)
            if params in used:
                raise ValueError("Probe parameters must differ from search, validation, and other probes.")
            used.add(params)
        dimensions = self.probe_dimensions
        if bool(self.probes) != bool(dimensions):
            raise ValueError("Declare probe_dimensions together with a nonempty probe pool.")
        if len(set(dimensions)) != len(dimensions) or any(not key or len(key) > 80 for key in dimensions):
            raise ValueError("Probe dimensions must be unique nonempty parameter names of at most 80 characters.")
        import math

        for key in dimensions:
            kinds = set()
            for case in self.search + self.probes:
                if key not in case.params:
                    raise ValueError(f"Probe dimension {key!r} is missing from {case.name}.")
                value = case.params[key]
                if isinstance(value, (dict, list)) or isinstance(value, float) and not math.isfinite(value):
                    raise ValueError("Probe dimensions must contain finite scalar values.")
                kinds.add("numeric" if isinstance(value, (int, float)) and not isinstance(value, bool) else "categorical")
            if len(kinds) > 1:
                raise ValueError("A probe dimension cannot mix numeric and categorical values.")
        if self.domain is not None and self.scale_dimension not in (None, self.domain.size):
            raise ValueError("scale_dimension and domain.size must name the same parameter.")
        scale = self.scale_dimension
        if scale is not None:
            sized = 0
            for case in self.search + self.validation + self.probes:
                if scale not in case.params:
                    continue
                value = case.params[scale]
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(f"Scale dimension {scale!r} must be numeric in {case.name}.")
                if not math.isfinite(value) or value <= 0:
                    raise ValueError(f"Scale dimension {scale!r} must be finite and positive in {case.name}.")
                sized += 1
            if sized < 2:
                raise ValueError(
                    f"Scale dimension {scale!r} needs at least two cases that declare it; "
                    "a single size cannot show how a speedup behaves as inputs grow."
                )
        return self


class Constraints(Record):
    max_files: int = Field(default=3, ge=1, le=20)
    max_changed_lines: int = Field(default=200, ge=1, le=10_000)
    max_file_bytes: int = Field(default=200_000, ge=1, le=2_000_000)
    preserve_signatures: bool = True
    allow_new_third_party_imports: bool = False
    min_speedup: float = Field(default=1.05, gt=1, le=100)
    max_case_slowdown: float = Field(default=1.03, ge=1, le=10)
    # A per-case slowdown counts only when the candidate's median call is more than this many
    # seconds slower than the original's. 0 keeps the purely relative guardrail. On tiny inputs
    # a correct, asymptotically faster patch can be a fraction of a microsecond slower per call;
    # this keeps such differences from rejecting it. Machine-dependent: report it with results.
    min_case_slowdown_seconds: float = Field(default=0.0, ge=0, le=1)
    max_memory_ratio: float = Field(default=1.10, ge=1, le=10)


class TaskSpec(Record):
    schema_version: Literal[1] = 1
    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")
    description: str = Field(min_length=1, max_length=8000)
    project: ProjectSpec
    checks: CheckSpec
    workload: WorkloadSpec
    constraints: Constraints = Field(default_factory=Constraints)


class ExecutionConfig(Record):
    backend: Literal["docker", "apptainer", "local"] = "docker"
    image: str = "llmopt-runner:0.1.0"
    # Path to the runner .sif for the apptainer backend (HPC clusters without Docker).
    apptainer_image: str | None = None
    # Unprivileged "--network none" can be disabled by site policy; turn off only if refused.
    apptainer_network_none: bool = True
    python: str | None = None
    timeout_seconds: float = Field(default=90, gt=0, le=3600)
    memory_mb: int = Field(default=1024, ge=128, le=65536)
    cpus: float = Field(default=1.0, gt=0, le=64)
    cpu_affinity: str | None = Field(default=None, pattern=r"^\d+(-\d+)?(,\d+(-\d+)?)*$")
    pids_limit: int = Field(default=64, ge=16, le=4096)
    output_limit_bytes: int = Field(default=1_000_000, ge=1024, le=10_000_000)

    @model_validator(mode="after")
    def ordered_cpu_ranges(self) -> ExecutionConfig:
        if self.cpu_affinity:
            for piece in self.cpu_affinity.split(","):
                bounds = piece.split("-")
                if len(bounds) == 2 and int(bounds[0]) > int(bounds[1]):
                    raise ValueError("CPU affinity ranges must be ascending.")
        return self


class BenchmarkConfig(Record):
    engine: Literal["builtin", "pyperf"] = "builtin"
    max_loops: int = Field(default=1_048_576, ge=1, le=100_000_000)
    search_pairs: int = Field(default=5, ge=3, le=100)
    search_remeasurement_pairs: int = Field(default=0, ge=0, le=100)
    # Timed pairs each candidate may spend during the search, shared by the declared search
    # cases and every probe slot (probe_budget), so input-selection strategies that measure
    # more inputs get fewer pairs per input instead of more measurement. 0 keeps search_pairs
    # per input. Pairs, not seconds: a pair on a large input costs more time than one on a small input.
    search_pair_budget: int = Field(default=0, ge=0, le=1000)
    validation_pairs: int = Field(default=15, ge=5, le=100)
    values_per_process: int = Field(default=3, ge=1, le=20)
    warmups: int = Field(default=1, ge=1, le=10)
    min_time_seconds: float = Field(default=0.03, ge=0.001, le=5)
    memory_repeats: int = Field(default=3, ge=1, le=20)
    bootstrap_samples: int = Field(default=3000, ge=100, le=100_000)
    confidence: float = Field(default=0.95, ge=0.8, lt=1)
    max_relative_mad: float = Field(default=0.10, gt=0, le=1)
    # A case whose timings exceed max_relative_mad still counts as decisive when even its least
    # favorable timing pair beats the threshold after a pessimistic noise adjustment: the
    # original's time divided, and the candidate's multiplied, by (1 + this x that side's
    # relative MAD). 0 restores the plain dispersion gate.
    noise_margin_mads: float = Field(default=3.0, ge=0, le=20)
    # Timing repeats one call on one input, so a candidate that caches results across calls
    # is fast only on the repeats. A case fails when the candidate's first call is this many
    # times its repeated calls (relative to the original's same ratio) and is no faster than
    # the original's first call. 0 turns the check off.
    max_first_call_ratio: float = Field(default=10.0, ge=0, le=10_000)
    # --- v2 meter (opt-in; serialized only when set, so v1 configs and requests stay
    # byte-identical). See src/llmopt/integrity.py and src/llmopt/sequential.py.
    # Timed = checked: in validation, each timing process runs one extra batch at a secret
    # position and keeps one call's result; its digest must equal the behavior observation.
    bind_timed_outputs: bool = False
    # Anytime-valid early stopping per case (safe t-test e-values; union bound over cases
    # and both directions, sequential_alpha per direction).
    sequential: bool = False
    sequential_min_pairs: int = Field(default=3, ge=3, le=100)
    sequential_alpha: float = Field(default=0.01, gt=0, le=0.2)

    @model_validator(mode="after")
    def bounded_search_remeasurement(self) -> BenchmarkConfig:
        if self.search_remeasurement_pairs and self.search_remeasurement_pairs <= self.search_pairs:
            raise ValueError("search_remeasurement_pairs must be zero or greater than search_pairs.")
        if self.search_pair_budget and self.search_remeasurement_pairs:
            raise ValueError("search_pair_budget cannot be combined with search_remeasurement_pairs: "
                             "remeasurement would spend pairs outside the budget.")
        if self.bind_timed_outputs and self.engine != "builtin":
            raise ValueError("bind_timed_outputs needs the builtin timing engine.")
        return self

    @model_serializer(mode="wrap")
    def _omit_unset_v2_fields(self, handler: SerializerFunctionWrapHandler) -> Any:
        data = handler(self)
        if isinstance(data, dict):
            for name in BENCHMARK_V2_FIELDS:
                if name in data and data[name] == type(self).model_fields[name].get_default(
                        call_default_factory=True):
                    del data[name]
        return data


BENCHMARK_V2_FIELDS = (
    "bind_timed_outputs",
    "sequential", "sequential_min_pairs", "sequential_alpha",
)


class SearchConfig(Record):
    mode: Literal["single", "independent", "feedback", "diverse"] = "feedback"
    max_candidates: int = Field(default=4, ge=1, le=100)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    max_run_seconds: float = Field(default=1800, ge=10, le=86400)
    max_context_chars: int = Field(default=80_000, ge=1000, le=500_000)
    profile: bool = True
    probe_budget: int = Field(default=0, ge=0, le=16)
    probe_strategy: Literal["adaptive", "farthest", "random"] = "adaptive"
    example_limit: int = Field(default=0, ge=0, le=2)
    # "source" (default), "hotspot", "call_graph", or "module:Attribute" for a custom builder.
    context_builder: str = Field(
        default="source", pattern=r"^[A-Za-z_][A-Za-z0-9_.]*(:[A-Za-z_][A-Za-z0-9_.]*)?$"
    )
    context_options: dict[str, JsonValue] = Field(default_factory=dict)
    # v2 contract engine (opt-in): brief the model before call 1 with facts measured from the
    # original. "contract": behavior_contract (+ readable counterexamples in repair feedback);
    # "advice": performance_advice + line_profile; "full": both, plus a plan-first rationale.
    # Harness compute only, zero extra model calls. Serialized only when set (v1 byte identity).
    guidance: Literal["off", "contract", "advice", "full"] = "off"
    guidance_seconds: float = Field(default=30.0, gt=0, le=600)

    @model_serializer(mode="wrap")
    def _omit_unset_guidance(self, handler: SerializerFunctionWrapHandler) -> Any:
        data = handler(self)
        if isinstance(data, dict):
            for key, default in _GUIDANCE_DEFAULTS.items():
                if key in data and data[key] == default:
                    del data[key]
        return data


_GUIDANCE_DEFAULTS: dict[str, Any] = {"guidance": "off", "guidance_seconds": 30.0}


class ProviderConfig(Record):
    kind: Literal["replay", "chat-completions"] = "replay"
    replay: str | None = None
    model: str | None = None
    base_url: str = "https://api.openai.com/v1"
    api_key_env: str = "OPENAI_API_KEY"
    response_format: Literal["json_schema", "json_object"] = "json_schema"
    token_parameter: Literal["max_completion_tokens", "max_tokens"] = "max_completion_tokens"
    max_output_tokens: int = Field(default=6000, ge=128, le=100_000)
    timeout_seconds: float = Field(default=90, ge=1, le=600)
    retries: int = Field(default=2, ge=0, le=5)
    input_usd_per_million: float | None = Field(default=None, ge=0)
    output_usd_per_million: float | None = Field(default=None, ge=0)


class BehaviorConfig(Record):
    """The behavior oracle on generated and directed inputs (``[behavior]``; v2, opt-in).

    Off unless ``generated_inputs`` or ``directed`` is set. Requires a ``[workload.domain]``.
    Search checks each candidate after the declared check (a confirmed difference is
    failed_checks with a readable counterexample for the model); final validation repeats the
    check on freshly seeded inputs and never reports back to the model.
    """

    # Generated inputs per check: the domain's kinds round-robin, each kind's picks spread from
    # its smallest to its largest size. 0 turns generated inputs off.
    generated_inputs: int = Field(default=0, ge=0, le=5000)
    # "ladder": doubling sizes; "dense": every size when the range is small, otherwise a
    # geometric spread that keeps small sizes dense (one input per size when the size IS the input).
    sizes: Literal["ladder", "dense"] = "dense"
    # Largest generated size; None uses the domain's max_size. Directed inputs ignore it.
    max_size: int | None = Field(default=None, ge=1, le=1_000_000_000)
    # Directed inputs: thresholds from both versions' changed files, a coverage-driven size
    # search over the candidate's changed lines, and the largest legal size per kind.
    directed: bool = False
    directed_seconds: float = Field(default=60.0, gt=0, le=3600)
    # Final validation's oracle (fresh seed, never shown to the model): this many generated
    # inputs with sizes capped at validation_max_size (None: the domain's max_size), plus the
    # directed inputs when ``directed`` is on (they ignore the cap). 0 turns its generated inputs off.
    validation_inputs: int = Field(default=2000, ge=0, le=20_000)
    validation_max_size: int | None = Field(default=256, ge=1, le=1_000_000_000)
    # Extended inputs per check (search and final validation): sizes beyond the domain's max_size
    # up to its reference_max_size, compared with the memoized reference ([workload.domain]
    # reference). Only for domains with a reference whose premise check holds; 0 turns them off.
    extended_inputs: int = Field(default=0, ge=0, le=1000)
    # Wall-clock budget of one oracle comparison (one candidate, one phase).
    budget_seconds: float = Field(default=300.0, gt=0, le=86400)

    @property
    def enabled(self) -> bool:
        return bool(self.generated_inputs or self.directed)


def _drop_defaults(
    model: BaseModel, data: Any, defaults: dict[str, Any],
) -> Any:
    """v2 fields serialize only when set, so v1 artifacts stay byte-identical (no exclude_if)."""
    if isinstance(data, dict):
        for name, default in defaults.items():
            if name in data and getattr(model, name) == default:
                del data[name]
    return data


class CertificateConfig(Record):
    """The acceptance certificate (``[certificate]``; v2, opt-in; see src/llmopt/certificate.py).

    The record of final validation's evidence for the locked candidate: the project's tests, the
    validation oracle (``[behavior]``) and integrity (binding, hash seeds, introspection). Built
    after fresh validation and probes, before accepted.patch. "report" records it; "gate" also
    keeps the original code when a part REFUTES the patch. An incomplete part (a harness problem)
    never changes the outcome. Nothing reaches the model.
    """

    mode: Literal["off", "report", "gate"] = "off"
    # Parts (each runs independently; a crash in one makes that part incomplete). The oracle part
    # records final validation's oracle and follows [behavior] (off when the oracle is off).
    tests: bool = True
    integrity: bool = True
    # Extra PYTHONHASHSEED values under which the integrity part re-observes behavior.
    hash_seeds: list[Annotated[int, Field(ge=0, le=4_294_967_295)]] = Field(default_factory=list, max_length=16)
    # Scan the candidate's changed lines for frame, argv, environment or harness reads.
    introspection: Literal["off", "report", "gate"] = "off"
    # Wall-clock budget of the whole certificate (also bounded by the run's own budget).
    budget_seconds: float = Field(default=900.0, gt=0, le=86_400)


class RunConfig(Record):
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    benchmark: BenchmarkConfig = Field(default_factory=BenchmarkConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)
    provider: ProviderConfig = Field(default_factory=ProviderConfig)
    behavior: BehaviorConfig = Field(default_factory=BehaviorConfig)
    certificate: CertificateConfig = Field(default_factory=CertificateConfig)

    @model_serializer(mode="wrap")
    def _omit_unset_v2(self, handler: SerializerFunctionWrapHandler, info: SerializationInfo) -> Any:
        return _drop_defaults(self, handler(self), {"behavior": BehaviorConfig(), "certificate": CertificateConfig()})


class FileEdit(Record):
    path: str
    original_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    content: str


class Proposal(Record):
    rationale: str = Field(min_length=1, max_length=8000)
    edits: list[FileEdit] = Field(min_length=1, max_length=20)


class ModelReply(Record):
    text: str
    model: str
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    request_id: str | None = None
    transport_attempts: int = Field(default=1, ge=1)
    elapsed_seconds: float = Field(default=0, ge=0)
    error: str | None = None


class PatchMetrics(Record):
    changed_files: int
    added_lines: int
    removed_lines: int
    added_imports: list[str]
    sha256: str


class Counterexample(Record):
    """Bounded evidence from one search workload, not a minimized concrete input."""

    case_name: str = Field(max_length=80)
    params_json: str = Field(max_length=1024)
    params_truncated: bool = False
    observation_path: str = Field(max_length=512)
    path_truncated: bool = False
    expected_json: str = Field(max_length=1024)
    actual_json: str = Field(max_length=1024)
    expected_present: bool = True
    actual_present: bool = True
    expected_truncated: bool = False
    actual_truncated: bool = False
    # The behavior oracle's plain-language account (input, both outcomes); search feedback only.
    readable: str = Field(default="", max_length=2000)

    @model_serializer(mode="wrap")
    def _omit_unset_v2(self, handler: SerializerFunctionWrapHandler, info: SerializationInfo) -> Any:
        return _drop_defaults(self, handler(self), {"readable": ""})


class CheckFailure(Record):
    kind: Literal["tests", "behavior", "nondeterminism", "snapshot_changed"]
    stdout: str = Field(default="", max_length=2000)
    stderr: str = Field(default="", max_length=2000)
    stdout_truncated: bool = False
    stderr_truncated: bool = False
    counterexamples: list[Counterexample] = Field(default_factory=list, max_length=3)
    total_mismatches: int = Field(default=0, ge=0)


class CheckResult(Record):
    passed: bool
    reason: str
    observations: dict[str, Any] = Field(default_factory=dict)
    failure: CheckFailure | None = None


class TimingPair(Record):
    original: float = Field(gt=0)
    candidate: float = Field(gt=0)
    order: Literal["AB", "BA"]
    # Each side's first call in its process (before any repetition), when the timer reports it.
    original_first: float | None = Field(default=None, gt=0)
    candidate_first: float | None = Field(default=None, gt=0)


class CaseMeasurement(Record):
    name: str
    weight: float = Field(gt=0)
    pairs: list[TimingPair] = Field(min_length=3)
    original_memory: list[int] = Field(min_length=1)
    candidate_memory: list[int] = Field(min_length=1)


class Interval(Record):
    estimate: float
    low: float
    high: float


class ScalePoint(Record):
    name: str
    size: float = Field(gt=0)
    speedup: Interval

    @model_validator(mode="after")
    def valid_speedup(self) -> ScalePoint:
        import math

        values = (self.speedup.estimate, self.speedup.low, self.speedup.high)
        if any(not math.isfinite(value) or value <= 0 for value in values):
            raise ValueError("Speedup estimates and bounds must be finite and positive.")
        if self.speedup.low > self.speedup.high:
            raise ValueError("Speedup lower bound must not exceed the upper bound.")
        # A bootstrap interval need not contain its point estimate.
        return self


class ScaleAssessment(Record):
    name: str
    size: float
    slowdown: Literal["within_limit", "regression", "inconclusive"]
    minimum_speedup: Literal["met", "below", "inconclusive"]


class ScalingVerdict(Record):
    assessed: bool
    status: Literal["holds", "regression", "inconclusive", "not_assessed"]
    # None means uncertainty or insufficient sizes, never a successful check.
    holds: bool | None
    reasons: list[str]
    warnings: list[str]
    cases: list[ScaleAssessment]
    sizes: list[float]
    log_log_slope: float | None
    # Cases excluded by the same-shape filter, for anyone reading a thin verdict.
    excluded: list[str] = Field(default_factory=list)


class CaseSummary(Record):
    name: str
    speedup: Interval
    original_seconds: float
    candidate_seconds: float
    memory_ratio: float
    original_peak_rss_bytes: int
    candidate_peak_rss_bytes: int
    original_relative_mad: float
    candidate_relative_mad: float
    pairs: int


class Evaluation(Record):
    speedup: Interval
    cases: list[CaseSummary]
    eligible: bool
    reasons: list[str]
    confidence: float
    phase: MeasurementPhase
    # Older recorded results did not distinguish failure from uncertainty.
    verdict: Literal["pass", "fail", "inconclusive"] | None = None
    guardrail_only: bool = False

    @model_validator(mode="after")
    def consistent_verdict(self) -> Evaluation:
        if self.verdict is not None and (self.verdict == "pass") != self.eligible:
            raise ValueError("Evaluation verdict must agree with eligibility.")
        return self


class ProbeResult(Record):
    case: WorkloadCase
    # invalid_input: the original itself failed or timed out on the input, so it says nothing
    # about the candidate; it is skipped for every later candidate and in final validation.
    status: Literal["passed", "failed_checks", "regression", "inconclusive", "invalid_input"]
    reason: str
    evaluation: Evaluation | None = None
    failure: CheckFailure | None = None
    selection_reason: str = ""


class CandidateResult(Record):
    candidate_id: str
    status: Literal[
        "invalid_response", "rejected_patch", "duplicate", "failed_checks",
        "failed_execution", "measured", "provider_error",
    ]
    reason: str
    duplicate_of: str | None = None
    duplicate_kind: Literal["patch", "syntax", "response", "rejected_patch"] | None = None
    failure: CheckFailure | None = None
    patch: PatchMetrics | None = None
    evaluation: Evaluation | None = None
    reply: ModelReply | None = None
    search_action: Literal["explore", "repair", "refine"] | None = None
    strategy: str | None = None
    parent_candidate_id: str | None = None
    profile: dict[str, Any] | None = None
    search_remeasurements: int = Field(default=0, ge=0, le=1)
    probes: list[ProbeResult] = Field(default_factory=list, max_length=16)


class FallbackTry(Record):
    """v2: an eligible candidate final validation passed over (fresh behavior refused it)."""

    candidate_id: str
    reason: str


class RunResult(Record):
    schema_version: Literal[1] = 1
    task: str
    status: RunStatus
    reason: str
    selected_candidate: str | None = None
    accepted_candidate: str | None = None
    candidates: list[CandidateResult] = Field(default_factory=list)
    validation: Evaluation | None = None
    probe_validation: Evaluation | None = None
    # Advisory: scaling never gates acceptance, so an accepted run may report a regression.
    scaling: ScalingVerdict | None = None
    elapsed_seconds: float = Field(ge=0)
    timing_engine: Literal["builtin", "pyperf"] = "builtin"
    input_tokens_known: int = Field(default=0, ge=0)
    output_tokens_known: int = Field(default=0, ge=0)
    token_usage_complete: bool = False
    estimated_usd: float | None = Field(default=None, ge=0)
    warnings: list[str] = Field(default_factory=list)
    # v2 certificate summary (verdict, refuted_by, summary, artifact); omitted when not built.
    certificate: dict[str, Any] | None = None
    # v2: eligible candidates refused by fresh behavior checks before the lock (best first);
    # omitted when empty.
    fallbacks: list[FallbackTry] = Field(default_factory=list)

    @model_serializer(mode="wrap")
    def _omit_unset_v2(self, handler: SerializerFunctionWrapHandler, info: SerializationInfo) -> Any:
        return _drop_defaults(self, handler(self), {"certificate": None, "fallbacks": []})

    @model_validator(mode="after")
    def accepted_result_has_evidence(self) -> RunResult:
        if self.status == "improved":
            if not self.accepted_candidate or self.selected_candidate != self.accepted_candidate:
                raise ValueError("An improved result must identify the selected, accepted candidate.")
            if (not self.validation or not self.validation.eligible or self.validation.phase != "validation"
                    or self.validation.guardrail_only):
                raise ValueError("An improved result requires successful fresh validation.")
            if self.accepted_candidate not in {item.candidate_id for item in self.candidates}:
                raise ValueError("Accepted candidate is missing from the attempt history.")
            probe_names = {probe.case.name for candidate in self.candidates for probe in candidate.probes
                           if probe.status != "invalid_input"}
            if probe_names and (
                not self.probe_validation or not self.probe_validation.eligible
                or self.probe_validation.phase != "validation" or not self.probe_validation.guardrail_only
                or {case.name for case in self.probe_validation.cases} != probe_names
            ):
                raise ValueError("An improved result requires fresh guardrails for every discovered probe.")
        elif self.accepted_candidate is not None:
            raise ValueError("Only an improved result may export an accepted candidate.")
        return self
