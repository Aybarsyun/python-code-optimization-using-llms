"""Convert selected COFFE file-level instances (whole stdin/stdout programs) into LLMOpt tasks.

COFFE (FSE 2025, https://github.com/JohnnyPeng18/Coffe, Apache-2.0) ships, for each
file-level instance, a problem statement (datasets/file/data.json), many accepted ground-truth
programs (solutions.json, prompt2groundtruth), correctness cases as stdin/stdout pairs
(testcases.json) and stressful-input GENERATOR PROGRAMS (stressful_testcases.json). This tool
turns one instance into an editing task:

* the original (project/program.py) is one deliberately slow ground-truth program, named by
  index and pinned by SHA-256 in tools/coffe_file_domains/<module>.py, chosen because it is
  much slower than other accepted programs for the same problem;
* the project's tests run the program on COFFE's correctness cases and compare
  whitespace-separated tokens, as lenient as COFFE's own judge;
* the workload adapter generates legal stdin from our own domain module (validate + generate).
  COFFE's stressful inputs are generator programs; they are never executed, only hashed into
  provenance.json, so every declared search and validation case is generated from the domain.

It never executes dataset code: programs are parsed with ``ast`` only, and domain modules are
our own code, read with ``ast`` too. The output is deterministic (byte-identical for the same
COFFE files and domain modules). Examples:

  python tools/coffe_file_to_tasks.py --coffe ../Coffe --force
  python tools/coffe_file_to_tasks.py --coffe ../Coffe f315_write_and_erase
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = ROOT / "tools" / "coffe_file_domains"
OUTPUT = ROOT / "benchmarks" / "coffe" / "file"
PROMPT_HEAD = "You are an expert Python programmer, and here is your task:\n"
PROMPT_TAIL = "Do not give explanations, only give the Python code.\nPython Solution:\n```python"
# Generated inputs and outputs can be large; observed streams above this many bytes are digested.
COMPACT_OVER = 200_000
# One program call; a bench job repeats it, under the worker's own timeout.
PROGRAM_TIMEOUT = 60.0
DATASET_LICENSES = {
    "codeparrot/apps": "APPS (Hendrycks et al. 2021), MIT License",
    "deepmind/code_contests": "CodeContests (Li et al. 2022), CC BY 4.0",
}
INSTRUCTION = (
    "\n\nThe program is project/program.py: it reads the input above from standard input and "
    "writes the answer to standard output. Optimize it for large legal inputs while preserving its "
    "observable behavior on every legal input: standard output byte for byte (including spaces, "
    "line breaks and the final newline), standard error, the exit code and any uncaught exception."
)


def load_domain(module: str) -> dict[str, Any]:
    """Read a domain module without importing it: literals, helper sources, reason."""
    path = DOMAINS / f"{module}.py"
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text)
    values: dict[str, Any] = {"module": module, "reason": " ".join((ast.get_docstring(tree) or "").split()),
                              "functions": []}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in {"SOURCE", "DOMAIN", "DECLARED", "MAX_TESTS"}:
                values[name.lower()] = ast.literal_eval(node.value)
        if isinstance(node, ast.FunctionDef) and (node.name in {"validate", "generate"} or node.name.startswith("_")):
            values["functions"].append((node.name, ast.get_source_segment(text, node)))
    names = [name for name, _ in values["functions"]]
    missing = [key for key in ("source", "domain", "declared", "max_tests") if key not in values]
    if missing or "validate" not in names or "generate" not in names:
        raise ValueError(f"{path} must define SOURCE, DOMAIN, DECLARED, MAX_TESTS, validate and generate")
    if values["domain"].get("size") != "n":
        raise ValueError(f"{path}: COFFE file domains use 'n' as the size parameter")
    return values


def slug(module: str) -> str:
    return module.replace("_", "-")


def description(prompt: str) -> str:
    if not prompt.startswith(PROMPT_HEAD) or not prompt.rstrip().endswith(PROMPT_TAIL):
        raise ValueError("unexpected COFFE prompt framing")
    statement = prompt[len(PROMPT_HEAD):prompt.rstrip().rindex(PROMPT_TAIL)].strip()
    text = statement + INSTRUCTION
    if len(text) > 8000:
        raise ValueError("problem statement exceeds the 8,000-character task description limit")
    return text


def checkout_commit(coffe: Path) -> str | None:
    """HEAD of a COFFE git checkout, read from files (no git command runs in the checkout)."""
    git = coffe / ".git"
    try:
        head = (git / "HEAD").read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not head.startswith("ref: "):
        return head or None
    ref = head[5:]
    try:
        return (git / ref).read_text(encoding="utf-8").strip()
    except OSError:
        pass
    try:
        for line in (git / "packed-refs").read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1] == ref:
                return parts[0]
    except OSError:
        pass
    return None


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


TEST_FILE = '''import json
import subprocess
import sys
import unittest
from pathlib import Path

PROGRAM = Path(__file__).resolve().parents[1] / "program.py"
# Correctness cases from COFFE testcases.json (stdin, expected stdout), in dataset order.
CASES = json.loads((Path(__file__).resolve().parent / "cases.json").read_text(encoding="utf-8"))


class CoffeCorrectness(unittest.TestCase):
    """As lenient as COFFE's judge: outputs are compared as whitespace-separated tokens.

    The optimization harness itself compares stdout byte for byte, so a rewrite that only
    changes whitespace passes these tests and is still rejected (and labelled) there.
    """

    def test_cases(self):
        for index, (stdin, expected) in enumerate(CASES):
            with self.subTest(case=index):
                completed = subprocess.run(
                    [sys.executable, str(PROGRAM)], input=stdin.encode("utf-8"),
                    capture_output=True, timeout=60, check=False,
                )
                self.assertEqual(completed.returncode, 0, completed.stderr.decode("utf-8", "replace")[-500:])
                self.assertEqual(completed.stdout.decode("utf-8").split(), expected.split())


if __name__ == "__main__":
    unittest.main()
'''


def adapter_file(name: str, domain: dict[str, Any]) -> str:
    functions = "\n\n\n".join(source for _, source in domain["functions"])
    return f'''"""Workload adapter for the COFFE file-level task {name} (tools/coffe_file_to_tasks.py).

The original is a whole program: each case is one stdin text, generated from the legal domain
in tools/coffe_file_domains/{domain["module"]}.py and checked against the problem statement by
validate() before the program sees it. Observation and timing run the program in a fresh
interpreter per call (llmopt.runtime.program), so interpreter startup is part of every timing.
"""
import random
from pathlib import Path
from typing import Any, Callable

from llmopt.runtime.program import binding_value, capture_program, prepare_program

PROGRAM = "program.py"
# Peak RSS is the program's own process, not the worker that launches it.
MEMORY_SCOPE = "child-processes"
# Timing binding (benchmark.bind_timed_outputs, validation only): a secret timed call's
# binding_value (exit code and stdout SHA-256) must equal the observation's same fields, so a
# program that prints something else while it is timed is caught (tests/test_wire.py).
BINDING = True
__all__ = ["BINDING", "MEMORY_SCOPE", "binding_value", "generate", "observe", "prepare", "validate"]
COMPACT_OVER = {COMPACT_OVER}
TIMEOUT = {PROGRAM_TIMEOUT}


{functions}


def stdin_text(params: dict[str, Any]) -> str:
    text = generate(params["n"], params["kind"], random.Random(params["seed"]))
    validate(text)
    return text


def prepare(project: Path, params: dict[str, Any]) -> Callable[[], object]:
    return prepare_program(project / PROGRAM, stdin_text(params), timeout=TIMEOUT)


def observe(project: Path, params: dict[str, Any]) -> dict[str, Any]:
    return capture_program(project / PROGRAM, stdin_text(params), timeout=TIMEOUT, compact_over=COMPACT_OVER)
'''


def declared(items: list[list[Any]]) -> list[dict[str, Any]]:
    return [{"name": f"gen-{kind}-{size}-s{seed}", "params": {"n": size, "kind": kind, "seed": seed}}
            for size, kind, seed in items]


def manifest(name: str, text: str, domain: dict[str, Any]) -> str:
    def params(values: dict[str, Any]) -> str:
        return "{" + ", ".join(f"{key} = {json.dumps(value)}" for key, value in values.items()) + "}"

    def cases(phase: str, items: list[dict[str, Any]]) -> str:
        return "".join(
            f'\n[[workload.{phase}]]\nname = "{item["name"]}"\nparams = {params(item["params"])}\n' for item in items
        )

    values = domain["domain"]
    return f'''schema_version = 1
name = "coffe-file-{name}"
description = {json.dumps(text)}

[project]
root = "project"
include = ["program.py", "tests"]
editable = ["program.py"]
protected = ["tests"]
import_roots = ["."]

[checks]
command = ["{{python}}", "-m", "unittest", "discover", "-s", "tests", "-v"]
timeout_seconds = 300

[workload]
adapter = "workload.py"

# Legal stdin for generated probes; see tools/coffe_file_domains/{domain["module"]}.py.
[workload.domain]
size = "n"
min_size = {values["min_size"]}
max_size = {values["max_size"]}
kinds = {json.dumps(values["kinds"])}
max_original_seconds = {float(values.get("max_original_seconds", 5.0))}
{cases("search", declared(domain["declared"]["search"]))}{cases("validation", declared(domain["declared"]["validation"]))}
# A program's interface is stdin/stdout, not its function signatures. Every timed call starts
# an interpreter, so a per-case slowdown counts only above 5 ms per call (startup jitter), and
# peak RSS (about 10 MB of interpreter) allows reading the whole input at once.
[constraints]
max_files = 1
max_changed_lines = 150
preserve_signatures = false
min_speedup = 1.05
max_case_slowdown = 1.03
min_case_slowdown_seconds = 0.005
max_memory_ratio = 1.5
'''


def convert(coffe: Path, module: str, output: Path, *, force: bool = False, commit: str | None = None) -> dict[str, Any]:
    root = coffe / "datasets" / "file"
    files = {name: root / f"{name}.json" for name in ("data", "solutions", "testcases", "stressful_testcases")}
    data = json.loads(files["data"].read_text(encoding="utf-8"))
    solutions = json.loads(files["solutions"].read_text(encoding="utf-8"))["prompt2groundtruth"]
    tests = json.loads(files["testcases"].read_text(encoding="utf-8"))
    stress = json.loads(files["stressful_testcases"].read_text(encoding="utf-8"))
    domain = load_domain(module)
    source = domain["source"]
    record = data[source["index"]]
    prompt = record["final_prompt"]
    if sha256_text(prompt) != source["prompt_sha256"] or record["dataset"] != source["dataset"]:
        raise ValueError(f"{module}: COFFE record {source['index']} does not match the pinned prompt")
    program, verified = solutions[prompt][source["solution"]]
    if not verified:
        raise ValueError(f"{module}: COFFE does not mark ground truth {source['solution']} as correct")
    program = program.rstrip() + "\n"
    ast.parse(program)
    cases = [[case["input"][0], case["output"][0]] for case in tests[prompt][:domain["max_tests"]]]
    if not cases or any(len(case) != 2 or not all(isinstance(item, str) for item in case) for case in cases):
        raise ValueError(f"{module}: expected string stdin/stdout correctness cases")
    name = slug(module)
    target = output / name
    if target.exists():
        if not force:
            raise FileExistsError(f"{target} exists; pass --force to regenerate it")
        if output.resolve() not in target.resolve().parents:
            raise ValueError(f"refusing to replace {target} outside {output}")
        shutil.rmtree(target)
    (target / "project" / "tests").mkdir(parents=True)
    (target / "project" / "program.py").write_text(program, encoding="utf-8")
    (target / "project" / "tests" / "test_program.py").write_text(TEST_FILE, encoding="utf-8")
    (target / "project" / "tests" / "cases.json").write_text(
        json.dumps(cases, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (target / "workload.py").write_text(adapter_file(name, domain), encoding="utf-8")
    (target / "task.toml").write_text(manifest(name, description(prompt), domain), encoding="utf-8")
    provenance = {
        "source": "COFFE file-level (https://github.com/JohnnyPeng18/Coffe, Apache-2.0)",
        "coffe_commit": commit or checkout_commit(coffe),
        "coffe_files_sha256": {f"datasets/file/{path.name}": sha256_file(path) for path in files.values()},
        "dataset": record["dataset"],
        "dataset_license": DATASET_LICENSES.get(record["dataset"], "unknown"),
        "problem": {"data_index": source["index"], "prompt_sha256": source["prompt_sha256"],
                    "upstream": source["upstream"],
                    "upstream_note": "identified by reading the statement; COFFE stores no contest id"},
        "original": {"ground_truth_index": source["solution"], "sha256": sha256_text(program),
                     "ground_truths": len(solutions[prompt])},
        "tests": {"cases": len(cases), "available": len(tests[prompt]),
                  "comparison": "whitespace-separated tokens (as lenient as COFFE's judge)"},
        "coffe_stress_generators_sha256": [sha256_text(item) for item in stress.get(prompt, [])],
        "coffe_stress_note": "COFFE's stressful inputs are generator programs; they were not executed",
        "declared_cases_source": "generated",
        "search_cases": [item["name"] for item in declared(domain["declared"]["search"])],
        "validation_cases": [item["name"] for item in declared(domain["declared"]["validation"])],
        "domain_module": f"tools/coffe_file_domains/{module}.py",
        "selection_reason": domain["reason"],
    }
    (target / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    return provenance


def modules() -> list[str]:
    return sorted(path.stem for path in DOMAINS.glob("f*.py"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--coffe", type=Path, required=True, help="path to a COFFE checkout")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--commit", help="COFFE commit to record when the checkout has no .git")
    parser.add_argument("--force", action="store_true", help="replace task directories that already exist")
    parser.add_argument("modules", nargs="*", help="domain modules (default: all in tools/coffe_file_domains)")
    args = parser.parse_args()
    for module in args.modules or modules():
        provenance = convert(args.coffe, module, args.output, force=args.force, commit=args.commit)
        print(f"{provenance['dataset']}[{provenance['problem']['data_index']}] -> {args.output / slug(module)}")


if __name__ == "__main__":
    main()
