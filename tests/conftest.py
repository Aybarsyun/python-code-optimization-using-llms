from __future__ import annotations

import copy
import json
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import pytest

from llmopt.config import load_task
from llmopt.models import ModelReply, Proposal, RunConfig

ROOT = Path(__file__).resolve().parents[1]

# Fixture projects carry their own tests, which the harness runs inside their snapshots.
collect_ignore_glob = ["fixtures/*"]


@pytest.fixture(autouse=True)
def no_measurement_lock(request, monkeypatch):
    """Only `timing` tests take the per-host measurement lock; the rest run in parallel (xdist)."""
    if request.node.get_closest_marker("timing") is None and "real_measurement_lock" not in request.fixturenames:
        monkeypatch.setattr("llmopt.evaluator.measurement_lock", nullcontext)


@pytest.fixture
def real_measurement_lock():
    """The lock itself, for tests of the lock (the autouse fixture above leaves it in place)."""
    from llmopt.evaluator import measurement_lock

    return measurement_lock


@pytest.fixture(autouse=True)
def fresh_heldout_cache():
    """The referee's reservation is cached per process (heldout.py); tests start without it."""
    from llmopt import heldout

    heldout.clear_cache()
    yield
    heldout.clear_cache()


@pytest.fixture
def task():
    return load_task(ROOT / "examples/ordered_dedup/task.toml")


@pytest.fixture
def good_proposal():
    values = json.loads((ROOT / "examples/ordered_dedup/replay.json").read_text())
    return Proposal.model_validate(values[1])


@pytest.fixture
def config():
    return RunConfig.model_validate({
        "execution": {"backend": "local"},
        "search": {"max_candidates": 1, "max_run_seconds": 120, "profile": True},
        "benchmark": {
            "search_pairs": 3, "validation_pairs": 5, "values_per_process": 1,
            "min_time_seconds": 0.001, "memory_repeats": 1, "bootstrap_samples": 100,
        },
    })


class FakeProvider:
    def __init__(self, proposals):
        self.proposals = proposals
        self.calls: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
        self.closed = False

    def generate(self, context, feedback, *, timeout):
        self.calls.append((copy.deepcopy(context), copy.deepcopy(feedback)))
        value = self.proposals[(len(self.calls) - 1) % len(self.proposals)]
        if isinstance(value, ModelReply):
            return value
        if isinstance(value, Proposal):
            value = value.model_dump_json()
        return ModelReply(text=value, model="unit-test", input_tokens=100, output_tokens=40)

    def close(self):
        self.closed = True


class FakeExecutor:
    def __init__(self):
        self.calls = []
        self.original_fails = False
        self.failed_candidates: set[str] = set()
        self.mismatch_names: set[str] = set()
        self.validation_slowdown = False
        self.memory_ratio = 1.0
        self.on_run = None

    def run(self, project, action, payload, *, timeout=None, hash_seed=None):
        candidate = project.name != "original"
        candidate_id = project.parent.name if candidate else "original"
        self.calls.append((candidate_id, action, copy.deepcopy(payload)))
        if self.on_run:
            self.on_run(project, action, payload)
        if action == "environment":
            return {"python": "test", "packages": []}
        if action == "checks":
            return {
                "passed": not ((self.original_fails and not candidate) or candidate_id in self.failed_candidates),
                "stderr": "test failure" if candidate_id in self.failed_candidates else "",
            }
        if action == "observe":
            name = payload["case"]["name"]
            return {"observation": [name, candidate and name in self.mismatch_names]}
        if action == "observe_batch":
            # The behavior oracle's action (the referee's correctness checks): the same observations.
            import hashlib

            results = []
            for case in payload["cases"]:
                observation = [case["name"], candidate and case["name"] in self.mismatch_names]
                item = {"name": case["name"], "digest": hashlib.sha256(json.dumps(observation).encode()).hexdigest()}
                results.append(item | ({"observation": observation} if payload.get("full") else {}))
            return {"results": results}
        if action == "argument_digests":
            # Every input distinct (the params are the input): the referee's reservation (heldout.py).
            import hashlib

            return {"results": [{"name": case["name"], "digest": hashlib.sha256(
                json.dumps(case["params"], sort_keys=True).encode()).hexdigest()} for case in payload["cases"]]}
        if action == "profile":
            return {"hotspots": [{"file": "dedup.py", "function": "unique_in_order", "line": 1}]}
        if action == "memory":
            return {"peak_rss_bytes": int(10_000_000 * (self.memory_ratio if candidate else 1))}
        if action == "bench":
            seconds = 0.5 if candidate else 1.0
            if candidate and payload["phase"] == "validation" and self.validation_slowdown:
                seconds = 2.0
            return {"seconds": seconds, "artifact": "unit-test"}
        raise AssertionError(action)
