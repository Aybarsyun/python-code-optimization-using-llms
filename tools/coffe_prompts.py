"""Extract COFFE's own generation prompts for the tasks in benchmarks/coffe/function.

The B0 "coffe-generate" baseline (docs/methods.md) asks the model to write each function from
scratch with the prompt COFFE itself uses. COFFE stores one prompt per instance in
datasets/function/prompts.json; datasets/function/data.json holds the same prompt as each
record's ``final_prompt`` next to its task ID, which is how a prompt is mapped to a task. Every
task's provenance.json names its dataset and task ID, and its record_sha256 must match the
record found here, so a prompt can never be paired with the wrong task.

The templates come from coffe/dataset.py (``Dataset.get_prompt``):
- MBPP: "You are an expert Python programmer, and here is your task: {prompt} Please write a
  Python function {signature} for the task.\\n```python", then stripped.
- HumanEval: the instance's prompt (signature and docstring to complete), stripped.
The tool checks that every extracted prompt is in prompts.json and equals what the template
gives for its record, then writes benchmarks/coffe/coffe-prompts.json with the COFFE commit and
the SHA-256 of each file it read. It reads JSON only and never executes dataset code.

    git clone https://github.com/JohnnyPeng18/Coffe ../Coffe
    python tools/coffe_prompts.py --coffe ../Coffe
    python tools/coffe_prompts.py --coffe ../Coffe --check    # verify the stored file
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / "benchmarks" / "coffe" / "function"
OUTPUT = ROOT / "benchmarks" / "coffe" / "coffe-prompts.json"
MBPP_TEMPLATE = ("You are an expert Python programmer, and here is your task: {} Please write a Python "
                 "function {} for the task.\n```python")


def mbpp_signature(record: dict[str, Any]) -> str | None:
    """coffe/dataset.py get_function_signature for MBPP: the entry point's def line, without def and colons."""
    for line in record["code"].splitlines():
        if line.startswith("def") and record["entry_point"] in line:
            return line.replace("def", "").replace(":", "").strip()
    return None


def expected_prompt(record: dict[str, Any]) -> str:
    if record["dataset"] == "openai_humaneval":
        return str(record["prompt"]).strip()
    signature = mbpp_signature(record)
    return MBPP_TEMPLATE.format(record["prompt"], signature if signature else "").strip()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(coffe: Path) -> dict[str, Any]:
    root = coffe / "datasets" / "function"
    data = json.loads((root / "data.json").read_text(encoding="utf-8"))
    prompts = set(json.loads((root / "prompts.json").read_text(encoding="utf-8")))
    commit = subprocess.run(
        ["git", "-C", str(coffe), "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
    ).stdout.strip()
    tasks: dict[str, Any] = {}
    for directory in sorted(path for path in SUITE.iterdir() if (path / "provenance.json").is_file()):
        provenance = json.loads((directory / "provenance.json").read_text(encoding="utf-8"))
        matches = [item for item in data if item["task_id"] == provenance["task_id"]
                   and item["dataset"] == provenance["dataset"]]
        if len(matches) != 1:
            raise ValueError(f"{directory.name}: {len(matches)} COFFE records for {provenance['task_id']}")
        record = matches[0]
        digest = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
        if digest != provenance["record_sha256"]:
            raise ValueError(f"{directory.name}: the COFFE record changed since the task was converted")
        prompt = record["final_prompt"]
        if prompt not in prompts:
            raise ValueError(f"{directory.name}: final_prompt is not in prompts.json")
        if prompt != expected_prompt(record):
            raise ValueError(f"{directory.name}: final_prompt does not match COFFE's template")
        tasks[directory.name] = {
            "dataset": record["dataset"], "task_id": record["task_id"], "entry_point": record["entry_point"],
            "record_sha256": digest, "prompt": prompt,
        }
    return {
        "source": "COFFE function-level (https://github.com/JohnnyPeng18/Coffe, Apache-2.0)",
        "commit": commit,
        "files": {name: sha256(root / name) for name in ("data.json", "prompts.json")},
        "templates": {
            "mbpp": MBPP_TEMPLATE,
            "openai_humaneval": "{prompt} (the HumanEval signature and docstring), stripped",
            "defined_in": "coffe/dataset.py Dataset.get_prompt; the chat request is "
                          "[{'role': 'user', 'content': prompt}] (Dataset.get_chat)",
        },
        "generated_by": "tools/coffe_prompts.py",
        "tasks": tasks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--coffe", type=Path, required=True, help="path to a COFFE checkout")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--check", action="store_true", help="compare with the stored file instead of writing")
    args = parser.parse_args()
    built = build(args.coffe)
    text = json.dumps(built, indent=2, ensure_ascii=False) + "\n"
    if args.check:
        stored = json.loads(args.output.read_text(encoding="utf-8"))
        if stored["tasks"] != built["tasks"]:
            print(f"{args.output} differs from COFFE {built['commit']}", file=sys.stderr)
            return 1
        print(f"{args.output}: {len(built['tasks'])} prompts match COFFE {built['commit']}")
        return 0
    args.output.write_text(text, encoding="utf-8")
    print(f"Wrote {len(built['tasks'])} prompts from COFFE {built['commit']} to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
