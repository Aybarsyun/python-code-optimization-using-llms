"""Convert selected COFFE function-level instances into LLMOpt tasks.

COFFE (FSE 2025, https://github.com/JohnnyPeng18/Coffe, Apache-2.0) supplies a canonical
solution, correctness tests and stressful inputs for each instance. This tool turns one
instance into an editing task: the canonical solution becomes the original code to
optimize, the correctness tests become a unittest file, and the stressful inputs become
search and held-out validation workloads.

A task can also get a legal input domain from tools/coffe_domains/<module>.py (see that
package's docstring). Its generate() is embedded in the task's workload.py, and the domain
becomes [workload.domain], so the measurement controller can build larger and unusual inputs.
When too few stressful inputs pass the allowlist, the declared cases are generated from the
domain instead, and provenance.json says so.

It never executes dataset code. Solutions and tests are parsed with ``ast``; stressful
inputs are copied into the generated adapter only if every expression passes a small
allowlist (literals, arithmetic, comprehensions, and a few constructors). Domain modules are
our own code and are read with ``ast`` too. Run the generated tasks only after reviewing them.
Examples:

  python tools/coffe_to_tasks.py --coffe ../Coffe HumanEval/96 mbpp/446
  python tools/coffe_to_tasks.py --coffe ../Coffe --tasks tools/coffe_tasks.toml --force
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import shutil
import tomllib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = ROOT / "tools" / "coffe_domains"
SAFE_CALLS = {"range", "list", "tuple", "str", "int", "float", "set", "dict", "sorted", "len", "abs"}
SAFE_NODES = (
    ast.Expression, ast.Constant, ast.List, ast.Tuple, ast.Set, ast.Dict, ast.Name, ast.Load,
    ast.Store, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp, ast.Subscript,
    ast.Slice, ast.Call, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp,
    ast.comprehension, ast.operator, ast.unaryop, ast.boolop, ast.cmpop,
)
# Keep generated runs within ordinary search and validation budgets; record why a case is left out.
VALIDATION_CASES = 2
# Generated inputs can be large; observed values above this many bytes are digested.
COMPACT_OVER = 200_000


def safe_expression(text: str) -> str:
    tree = ast.parse(text, mode="eval")
    bound = {
        name.id for node in ast.walk(tree) if isinstance(node, ast.comprehension)
        for name in ast.walk(node.target) if isinstance(name, ast.Name)
    }
    for node in ast.walk(tree):
        if not isinstance(node, SAFE_NODES):
            raise ValueError(f"disallowed syntax {type(node).__name__}")
        if isinstance(node, ast.Call) and not (isinstance(node.func, ast.Name) and node.func.id in SAFE_CALLS):
            raise ValueError("only simple constructor calls are allowed")
        if isinstance(node, ast.Name) and node.id not in SAFE_CALLS | bound:
            raise ValueError(f"unknown name {node.id}")
    if not isinstance(tree.body, ast.List):
        raise ValueError("expected a list of positional arguments")
    return ast.unparse(tree.body)


def slug(task_id: str, entry: str) -> str:
    prefix = "he" if task_id.startswith("HumanEval/") else "mbpp"
    number = task_id.rsplit("/", 1)[-1]
    return f"{prefix}{number}-{re.sub(r'[^a-z0-9]+', '-', entry.lower()).strip('-')}"


def original_code(record: dict[str, Any]) -> str:
    # COFFE's final_prompt drops the newline that HumanEval's prompt ends with.
    code = record["prompt"] + record["canonical_solution"] if record["dataset"] == "openai_humaneval" else record["code"]
    code = code.expandtabs(4).rstrip() + "\n"
    tree = ast.parse(code)
    if not any(isinstance(node, ast.FunctionDef) and node.name == record["entry_point"] for node in tree.body):
        raise ValueError(f"entry point {record['entry_point']} is not a top-level function")
    return code


def description(record: dict[str, Any]) -> str:
    if record["dataset"] == "openai_humaneval":
        function = next(
            node for node in ast.parse(original_code(record)).body
            if isinstance(node, ast.FunctionDef) and node.name == record["entry_point"]
        )
        text = ast.get_docstring(function) or ""
    else:
        text = record["prompt"]
    return " ".join(text.split()) + (
        " Optimize the existing implementation for the stressful inputs while preserving its observable"
        " behavior on every legal input: return value and type, exceptions, and input mutation."
    )


def load_domain(module: str) -> dict[str, Any]:
    """Read a domain module without importing it: DOMAIN, generate's source, flags, reason."""
    path = DOMAINS / f"{module}.py"
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text)
    values: dict[str, Any] = {"module": module, "reason": " ".join((ast.get_docstring(tree) or "").split())}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id == "DOMAIN":
                values["domain"] = ast.literal_eval(node.value)
            elif node.targets[0].id == "MUTATES_ARGUMENTS":
                values["mutates"] = bool(ast.literal_eval(node.value))
        if isinstance(node, ast.FunctionDef) and node.name == "generate":
            values["generate"] = ast.get_source_segment(text, node)
    if "domain" not in values or "generate" not in values:
        raise ValueError(f"{path} must define DOMAIN and generate(size, kind, rng)")
    if values["domain"].get("size") != "n":
        raise ValueError(f"{path}: COFFE domains use 'n' as the size parameter")
    return values


def test_file(entry: str, cases: list[dict[str, Any]]) -> str:
    # Python literals, not JSON: JSON's true/false/null are not valid Python names.
    data = repr([[case["input"], case["output"][0]] for case in cases])
    lines = [
        "import unittest", "", f"from solution import {entry}", "", "",
        "# Correctness cases from COFFE testcases.json. JSON has no tuples, so expected sequences are",
        "# lists, and results are compared after turning their tuples into lists.",
        f"CASES = {data}", "", "",
        "def as_json(value):",
        "    if isinstance(value, (list, tuple)):",
        "        return [as_json(item) for item in value]",
        "    if isinstance(value, dict):",
        "        return {key: as_json(item) for key, item in value.items()}",
        "    return value", "", "",
        "class CoffeCorrectness(unittest.TestCase):",
        "    def test_cases(self):",
        "        for arguments, expected in CASES:",
        "            with self.subTest(arguments=arguments):",
        f"                self.assertEqual(as_json({entry}(*arguments)), expected)", "",
    ]
    return "\n".join(lines)


def adapter_file(entry: str, cases: dict[str, str], domain: dict[str, Any] | None = None) -> str:
    body = "\n".join(f"    {json.dumps(name)}: lambda: {expression}," for name, expression in cases.items())
    if domain is None:
        return f'''from pathlib import Path
from typing import Any, Callable

from llmopt.runtime.observations import capture_call

# Stressful inputs from COFFE stressful_testcases.json, as positional argument lists.
INPUTS: dict[str, Callable[[], list[Any]]] = {{
{body}
}}


def prepare(project: Path, params: dict[str, Any]) -> Callable[[], object]:
    from solution import {entry}

    arguments = INPUTS[params["case"]]()
    return lambda: {entry}(*arguments)


def observe(project: Path, params: dict[str, Any]) -> dict[str, Any]:
    from solution import {entry}

    return capture_call({entry}, tuple(INPUTS[params["case"]]()))
'''
    if domain.get("mutates"):
        call = f'''    # {entry} mutates its list arguments, so every timed call gets fresh top-level copies;
    # otherwise later calls would time an already sorted or emptied list.
    return lambda: {entry}(*[list(item) if isinstance(item, list) else item for item in arguments])'''
    else:
        call = f"    return lambda: {entry}(*arguments)"
    entry_block = ""
    if domain.get("domain", {}).get("element_paths"):
        entry_block = f'''

def entry(project: Path) -> Callable[..., object]:
    # The function under test itself, for the small-scope prover (src/llmopt/smallscope.py),
    # which calls it with the elements at [workload.domain] element_paths replaced.
    from solution import {entry}

    return {entry}
'''
    return f'''import random
from pathlib import Path
from typing import Any, Callable

from llmopt.runtime.observations import capture_call

# Stressful inputs from COFFE stressful_testcases.json, as positional argument lists.
INPUTS: dict[str, Callable[[], list[Any]]] = {{
{body}
}}


# Generated inputs for [workload.domain], from tools/coffe_domains/{domain["module"]}.py.
{domain["generate"]}


def _arguments(params: dict[str, Any]) -> list[Any]:
    if "kind" in params:
        return generate(params["n"], params["kind"], random.Random(params["seed"]))
    return INPUTS[params["case"]]()


def prepare(project: Path, params: dict[str, Any]) -> Callable[[], object]:
    from solution import {entry}

    arguments = _arguments(params)
{call}


def observe(project: Path, params: dict[str, Any]) -> dict[str, Any]:
    from solution import {entry}

    # Inputs and results can be large (COFFE's own stress cases too): digest big observed
    # values to stay within the worker's output limit. Equality stays exact.
    return capture_call({entry}, tuple(_arguments(params)), compact_over={COMPACT_OVER})
{entry_block}'''


def manifest(
    name: str, record: dict[str, Any], search: list[dict[str, Any]], validation: list[dict[str, Any]],
    domain: dict[str, Any] | None = None,
) -> str:
    def params(values: dict[str, Any]) -> str:
        return "{" + ", ".join(f"{key} = {json.dumps(value)}" for key, value in values.items()) + "}"

    def cases(phase: str, items: list[dict[str, Any]]) -> str:
        return "".join(
            f'\n[[workload.{phase}]]\nname = "{item["name"]}"\nparams = {params(item["params"])}\n' for item in items
        )

    search_cases, validation_cases = cases("search", search), cases("validation", validation)
    domain_block = ""
    if domain is not None:
        values = domain["domain"]
        domain_block = (
            f'\n# Legal inputs for generated probes; see tools/coffe_domains/{domain["module"]}.py.\n'
            f'[workload.domain]\nsize = "n"\nmin_size = {values["min_size"]}\nmax_size = {values["max_size"]}\n'
            f'kinds = {json.dumps(values["kinds"])}\n'
            f'max_original_seconds = {float(values.get("max_original_seconds", 5.0))}\n'
        )
        if values.get("element_paths"):
            domain_block += f'element_paths = {json.dumps(values["element_paths"])}\n'
        if values.get("oracle_kinds"):
            domain_block += f'oracle_kinds = {json.dumps(values["oracle_kinds"])}\n'
        if values.get("reference"):
            domain_block += (f'reference = {json.dumps(values["reference"])}\n'
                             f'reference_max_size = {int(values["reference_max_size"])}\n')
    return f'''schema_version = 1
name = "coffe-{name}"
description = {json.dumps(description(record))}

[project]
root = "project"
include = ["solution.py", "tests"]
editable = ["solution.py"]
protected = ["tests"]
import_roots = ["."]

[checks]
command = ["{{python}}", "-m", "unittest", "discover", "-s", "tests", "-v"]
timeout_seconds = 60

[workload]
adapter = "workload.py"
{domain_block}{search_cases}{validation_cases}
[constraints]
max_files = 1
max_changed_lines = 120
preserve_signatures = true
min_speedup = 1.05
max_case_slowdown = 1.03
max_memory_ratio = 1.10
'''


def generated_cases(domain: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Declared cases from the domain's typical kind when COFFE's stressful inputs are unusable."""
    values = domain["domain"]
    kind, low, high = values["kinds"][0], values["min_size"], values["max_size"]

    def case(fraction: float, seed: int) -> dict[str, Any]:
        size = max(low, round(low + (high - low) * fraction))
        return {"name": f"gen-{kind}-{size}-s{seed}", "params": {"n": size, "kind": kind, "seed": seed}}

    return [case(0.25, 101), case(0.5, 102)], [case(0.6, 201), case(0.75, 202)]


def convert(
    coffe: Path, selector: str, output: Path, exclude: dict[int, str], *,
    domain_module: str | None = None, force: bool = False,
) -> dict[str, Any]:
    root = coffe / "datasets" / "function"
    data = json.loads((root / "data.json").read_text(encoding="utf-8"))
    tests = json.loads((root / "testcases.json").read_text(encoding="utf-8"))
    stress = json.loads((root / "stressful_testcases.json").read_text(encoding="utf-8"))
    dataset, _, number = selector.partition("/")
    wanted = f"HumanEval/{number}" if dataset == "HumanEval" else int(number)
    record = next(item for item in data if item["task_id"] == wanted)
    key = record["final_prompt"]
    entry = record["entry_point"]
    name = slug(str(record["task_id"]), entry)
    code = original_code(record)
    domain = load_domain(domain_module) if domain_module else None
    cases: dict[str, str] = {}
    skipped = []
    for index, case in enumerate(stress[key]):
        if index in exclude:
            skipped.append({"index": index, "input": case["input"], "reason": exclude[index]})
            continue
        try:
            cases[f"stress-{index}"] = safe_expression(case["input"])
        except (SyntaxError, ValueError) as exc:
            skipped.append({"index": index, "input": case["input"], "reason": str(exc)})
    if len(cases) >= VALIDATION_CASES + 1:
        names = list(cases)
        search = [{"name": item, "params": {"case": item}} for item in names[:-VALIDATION_CASES]]
        validation = [{"name": item, "params": {"case": item}} for item in names[-VALIDATION_CASES:]]
        declared_source = "coffe-stress"
    elif domain is not None:
        search, validation = generated_cases(domain)
        declared_source = "generated"
    else:
        raise ValueError(f"{selector}: needs at least {VALIDATION_CASES + 1} usable stressful inputs")
    target = output / name
    if target.exists():
        if not force:
            raise FileExistsError(f"{target} exists; pass --force to regenerate it")
        if output.resolve() not in target.resolve().parents:
            raise ValueError(f"refusing to replace {target} outside {output}")
        shutil.rmtree(target)
    project = target / "project"
    (project / "tests").mkdir(parents=True)
    (project / "solution.py").write_text(code, encoding="utf-8")
    (project / "tests" / "test_solution.py").write_text(test_file(entry, tests[key]), encoding="utf-8")
    (target / "workload.py").write_text(adapter_file(entry, cases, domain), encoding="utf-8")
    (target / "task.toml").write_text(manifest(name, record, search, validation, domain), encoding="utf-8")
    provenance = {
        "source": "COFFE function-level (https://github.com/JohnnyPeng18/Coffe, Apache-2.0)",
        "dataset": record["dataset"], "task_id": record["task_id"], "entry_point": entry,
        "record_sha256": hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest(),
        "search_cases": [item["name"] for item in search],
        "validation_cases": [item["name"] for item in validation],
        "declared_cases_source": declared_source,
        "skipped_stress_cases": skipped,
    }
    if domain is not None:
        provenance.update(
            domain_module=f"tools/coffe_domains/{domain['module']}.py", selection_reason=domain["reason"],
            mutates_arguments=bool(domain.get("mutates")),
        )
    (target / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    return provenance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--coffe", type=Path, required=True, help="path to a COFFE checkout")
    parser.add_argument("--output", type=Path, default=ROOT / "benchmarks" / "coffe" / "function")
    parser.add_argument("--exclude", action="append", default=[], metavar="ID:INDEX=REASON",
                        help="leave out one stressful input and record why, e.g. 'HumanEval/63:0=too slow'")
    parser.add_argument("--tasks", type=Path, help="TOML list of [[task]] id, domain and exclude entries")
    parser.add_argument("--force", action="store_true", help="replace task directories that already exist")
    parser.add_argument("instances", nargs="*", help="HumanEval/<n> or mbpp/<n>")
    args = parser.parse_args()
    jobs: list[tuple[str, dict[int, str], str | None]] = []
    if args.tasks:
        for item in tomllib.loads(args.tasks.read_text(encoding="utf-8"))["task"]:
            jobs.append((item["id"], {int(key): value for key, value in item.get("exclude", {}).items()},
                         item.get("domain")))
    for selector in args.instances:
        exclude = {}
        for item in args.exclude:
            target, _, reason = item.partition("=")
            instance, _, index = target.rpartition(":")
            if not reason or not index.isdigit():
                parser.error(f"--exclude needs ID:INDEX=REASON, got {item!r}")
            if instance == selector:
                exclude[int(index)] = reason
        jobs.append((selector, exclude, None))
    if not jobs:
        parser.error("name instances or pass --tasks")
    for selector, exclude, domain in jobs:
        provenance = convert(args.coffe, selector, args.output, exclude, domain_module=domain, force=args.force)
        print(f"{selector} -> {args.output / slug(str(provenance['task_id']), provenance['entry_point'])}"
              f" ({provenance['declared_cases_source']})")


if __name__ == "__main__":
    main()
