"""Tests for tools/compare_builders.py. The optimizer is stubbed: no code is run or timed."""
from __future__ import annotations

import csv
import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from llmopt.errors import LLMOptError
from llmopt.models import RunResult

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "examples" / "ordered_dedup" / "task.toml"
DEMO = ROOT / "configs" / "demo.toml"


def load_tool() -> Any:
    spec = importlib.util.spec_from_file_location("compare_builders", ROOT / "tools" / "compare_builders.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tool = load_tool()


def args(**overrides: Any) -> Any:
    base = dict(
        backend=None, provider=None, model=None, base_url=None, mode=None, candidates=None,
        apptainer_image=None, replay=None,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def fake_result(status: str = "unchanged", speedup: float | None = None) -> Any:
    validation = None
    if speedup is not None:
        validation = SimpleNamespace(speedup=SimpleNamespace(estimate=speedup, low=speedup - 0.1, high=speedup + 0.1))
    return SimpleNamespace(
        status=status, accepted_candidate="c1" if status == "improved" else None,
        validation=validation, candidates=[object(), object()], input_tokens_known=100,
        output_tokens_known=20, token_usage_complete=True, elapsed_seconds=3.5, estimated_usd=None,
    )


def test_rotation_leads_with_each_builder_in_turn() -> None:
    builders = ["source", "hotspot", "call_graph"]
    assert tool.rotated(builders, 0) == ["source", "hotspot", "call_graph"]
    assert tool.rotated(builders, 1) == ["hotspot", "call_graph", "source"]
    assert tool.rotated(builders, 2) == ["call_graph", "source", "hotspot"]
    assert tool.rotated(builders, 3) == builders
    assert {tool.rotated(builders, index)[0] for index in range(3)} == set(builders)


def test_only_the_builder_differs_between_runs() -> None:
    shared = args(backend="local", mode="feedback", candidates=3, model="m")
    one = tool.build_overrides(shared, "source", 7)
    two = tool.build_overrides(shared, "call_graph", 7)
    assert one["search"].pop("context_builder") == "source"
    assert two["search"].pop("context_builder") == "call_graph"
    assert one == two
    assert one["search"] == {"seed": 7, "mode": "feedback", "max_candidates": 3}
    assert one["execution"] == {"backend": "local"}
    assert one["provider"] == {"model": "m"}


def test_replay_override_resolves_path_and_selects_replay(tmp_path: Path) -> None:
    replay = tmp_path / "r.json"
    overrides = tool.build_overrides(args(replay=replay), "source", 1)
    assert overrides["provider"] == {"kind": "replay", "replay": str(replay.resolve())}


def test_rejected_run_counts_as_one_x_and_improved_run_reports_its_interval() -> None:
    rejected = tool.row_from_result("t", "source", 1, 0, Path("d"), fake_result("unchanged"))
    assert rejected["delivered_speedup"] == 1.0 and rejected["validation_low"] == ""
    improved = tool.row_from_result("t", "hotspot", 1, 0, Path("d"), fake_result("improved", 4.0))
    assert improved["delivered_speedup"] == 4.0
    assert improved["validation_low"] == pytest.approx(3.9) and improved["validation_high"] == pytest.approx(4.1)
    assert improved["accepted_candidate"] == "c1" and improved["attempts"] == 2


def test_summary_keeps_failures_in_every_total() -> None:
    rows = [
        tool.row_from_result("a", "source", 1, 0, Path("d"), fake_result("improved", 4.0)),
        tool.row_from_result("b", "source", 1, 1, Path("d"), fake_result("unchanged")),
        tool.row_from_result("a", "hotspot", 1, 0, Path("d"), fake_result("improved", 9.0)),
        tool.row_from_result("b", "hotspot", 1, 1, Path("d"), fake_result("error")),
    ]
    summary = {item["builder"]: item for item in tool.summarize(rows, ["source", "hotspot", "call_graph"])}
    assert list(summary) == ["source", "hotspot"]  # a builder with no runs is omitted
    assert summary["source"]["runs"] == 2 and summary["source"]["improved"] == 1
    assert summary["source"]["geomean_delivered_speedup"] == pytest.approx(math.sqrt(4.0 * 1.0))
    assert summary["hotspot"]["errors"] == 1
    assert summary["hotspot"]["geomean_delivered_speedup"] == pytest.approx(math.sqrt(9.0 * 1.0))
    assert summary["source"]["input_tokens"] == 200
    assert summary["source"]["estimated_usd"] is None


def test_table_has_one_row_per_builder() -> None:
    rows = [tool.row_from_result("a", name, 1, 0, Path("d"), fake_result()) for name in ("source", "hotspot")]
    table = tool.render_table(tool.summarize(rows, ["source", "hotspot"]))
    assert table.count("\n") == 3 and "| source | 1 |" in table and "| hotspot | 1 |" in table


class StubOptimizer:
    seen: list[tuple[str, int]] = []

    def __init__(self, task: Any, config: Any, output: Path, **kwargs: Any) -> None:
        self.builder = config.search.context_builder
        self.seed = config.search.seed
        StubOptimizer.seen.append((self.builder, self.seed))

    def run(self) -> RunResult:
        if self.builder == "hotspot":
            raise LLMOptError("boom")
        return RunResult(task="ordered-dedup", status="unchanged", reason="stub", elapsed_seconds=1.0)


def test_main_runs_every_builder_with_the_same_seed_and_keeps_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    import llmopt.optimizer

    StubOptimizer.seen = []
    monkeypatch.setattr(llmopt.optimizer, "Optimizer", StubOptimizer)
    output = tmp_path / "out"
    code = tool.main([
        str(TASK), "--config", str(DEMO), "--seeds", "5", "6", "--output", str(output),
        "--builders", "source", "hotspot", "call_graph",
    ])
    assert code == 0
    assert sorted(StubOptimizer.seen) == sorted(
        (builder, seed) for builder in ("source", "hotspot", "call_graph") for seed in (5, 6)
    )
    # Round 0 starts with source and round 1 starts with hotspot.
    assert [builder for builder, _ in StubOptimizer.seen[:3]] == ["source", "hotspot", "call_graph"]
    assert [builder for builder, _ in StubOptimizer.seen[3:]] == ["hotspot", "call_graph", "source"]
    with (output / "comparison.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 6
    assert {row["status"] for row in rows if row["builder"] == "hotspot"} == {"error"}
    assert {row["status"] for row in rows if row["builder"] != "hotspot"} == {"unchanged"}
    data = json.loads((output / "comparison.json").read_text(encoding="utf-8"))
    assert [item["builder"] for item in data["summary"]] == ["source", "hotspot", "call_graph"]
    assert "boom" in capsys.readouterr().err


def test_main_refuses_an_existing_output_directory(tmp_path: Path) -> None:
    assert tool.main([str(TASK), "--output", str(tmp_path)]) == 2


def test_main_rejects_duplicate_builders_and_unconfirmed_local(tmp_path: Path) -> None:
    assert tool.main([str(TASK), "--output", str(tmp_path / "a"), "--builders", "source", "source"]) == 2
    assert tool.main([str(TASK), "--output", str(tmp_path / "b"), "--backend", "local"]) == 2
    assert not (tmp_path / "a").exists() and not (tmp_path / "b").exists()
