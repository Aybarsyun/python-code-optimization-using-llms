"""The scaling verdict a full run reports, using faked workers.

Scaling is advisory: these runs are accepted or rejected by the existing
guardrails, and the verdict only describes what the measurements showed.
"""
from __future__ import annotations

import json

from conftest import FakeExecutor, FakeProvider
from llmopt.optimizer import Optimizer


class SizedExecutor(FakeExecutor):
    """Times the candidate by input size, so scaling behavior can be chosen."""

    def __init__(self, seconds_for):
        super().__init__()
        self.seconds_for = seconds_for

    def run(self, project, action, payload, *, timeout=None):
        if action == "bench":
            self.calls.append((project.name, action, dict(payload)))
            candidate = project.name != "original"
            size = payload["case"]["params"]["size"]
            return {
                "seconds": self.seconds_for(size) if candidate else 1.0,
                "artifact": "unit-test",
            }
        return super().run(project, action, payload, timeout=timeout)


def run_with(task, config, tmp_path, proposal, executor):
    return Optimizer(
        task, config, tmp_path / "run", executor=executor, provider=FakeProvider([proposal]),
    ).run()


def test_uniform_speedup_holds_across_sizes(task, config, tmp_path, good_proposal):
    result = run_with(
        task, config, tmp_path, good_proposal, SizedExecutor(lambda size: 0.5),
    )
    assert result.status == "improved"
    scaling = result.scaling
    assert scaling is not None and scaling.assessed
    assert scaling.status == "holds" and scaling.holds is True
    # The declared family is distinct=800, seed=17 at three sizes.
    assert scaling.sizes == [400, 1200, 4800]
    assert "duplicate-heavy" in scaling.excluded
    assert "unseen-scale" in scaling.excluded


def test_regression_at_large_sizes_is_reported_without_blocking(
    task, config, tmp_path, good_proposal,
):
    """Fast on every searched size, slower on a larger one only validation sees.

    This is the motivating failure: search covers sizes up to 3000 and the patch
    wins on all of them, so it is selected; the regression only appears at 4800.
    """
    result = run_with(
        task, config, tmp_path, good_proposal,
        SizedExecutor(lambda size: 0.3 if size <= 3000 else 3.0),
    )
    scaling = result.scaling
    assert scaling is not None
    assert scaling.status == "regression" and scaling.holds is False
    assert any("slower than the original" in reason for reason in scaling.reasons)
    assert any("Speedup decreases" in warning for warning in scaling.warnings)
    assert scaling.log_log_slope is not None and scaling.log_log_slope < 0
    # Advisory only: acceptance is still the guardrails' decision, and they
    # rejected this patch on its own terms rather than because of scaling.
    assert result.status == "unchanged"
    assert not any("scaling" in reason.lower() for reason in [result.reason])


def test_verdict_is_written_as_an_artifact_and_event(
    task, config, tmp_path, good_proposal,
):
    result = run_with(
        task, config, tmp_path, good_proposal, SizedExecutor(lambda size: 0.5),
    )
    assert result.status == "improved"
    saved = json.loads((tmp_path / "run/validation/scaling.json").read_text(encoding="utf-8"))
    assert saved["status"] == result.scaling.status
    assert saved["sizes"] == result.scaling.sizes
    events = [
        json.loads(line)
        for line in (tmp_path / "run/events.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    checked = next(event for event in events if event["event"] == "scaling.checked")
    assert checked["dimension"] == "size"
    assert checked["status"] == "holds"


def test_report_describes_the_verdict(task, config, tmp_path, good_proposal):
    run_with(task, config, tmp_path, good_proposal, SizedExecutor(lambda size: 0.5))
    report = (tmp_path / "run/report.md").read_text(encoding="utf-8")
    assert "## Scaling across input sizes" in report
    assert "advisory" in report
    assert "did not affect acceptance" in report


def test_task_without_a_scale_dimension_reports_nothing(
    task, config, tmp_path, good_proposal,
):
    spec = task.spec.model_copy(update={
        "workload": task.spec.workload.model_copy(update={"scale_dimension": None}),
    })
    result = Optimizer(
        task.__class__(spec, task.manifest, task.project, task.adapter),
        config, tmp_path / "run", executor=FakeExecutor(), provider=FakeProvider([good_proposal]),
    ).run()
    assert result.status == "improved"
    assert result.scaling is None
    assert not (tmp_path / "run/validation/scaling.json").exists()


def test_regression_warning_is_added_once_and_names_the_selected_patch(
    task, config, tmp_path, good_proposal,
):
    """The verdict can be recomputed after probes; the warning must not repeat.

    The run is rejected, so the warning must not call the patch accepted.
    """
    optimizer = Optimizer(
        task, config, tmp_path / "run",
        executor=SizedExecutor(lambda size: 0.3 if size <= 3000 else 3.0),
        provider=FakeProvider([good_proposal]),
    )
    result = optimizer.run()
    assert result.status == "unchanged"
    scaling_warnings = [warning for warning in result.warnings if "validation/scaling.json" in warning]
    assert len(scaling_warnings) == 1
    assert "selected patch" in scaling_warnings[0]
    assert "accepted patch" not in scaling_warnings[0]
    # Recomputing the verdict, as the probe path does, adds no further warnings.
    before = list(optimizer.warnings)
    assert optimizer.final is not None
    optimizer.final._check_scaling()
    assert optimizer.warnings == before
