import json

import pytest

from conftest import FakeExecutor, FakeProvider

from llmopt.call_graph import CallGraphContext
from llmopt.cli import main
from llmopt.config import load_config
from llmopt.context import SourceContext
from llmopt.context_factory import BUILTIN_BUILDERS, create_context_builder
from llmopt.errors import ConfigurationError
from llmopt.hotspot_context import HotspotContext
from llmopt.models import RunConfig, RunResult, SearchConfig
from llmopt.optimizer import Optimizer
from llmopt.providers.base import messages
from llmopt.storage import canonical_json


class RecordingBuilder:
    """A custom builder, importable as ``<this test module>:RecordingBuilder``."""

    def __init__(self, max_chars, label="default"):
        self.max_chars, self.label = max_chars, label

    def build(self, task, original, profile):
        return {"label": self.label}


class NotABuilder:
    def __init__(self, max_chars):
        pass


CUSTOM = f"{__name__}:RecordingBuilder"


def search(**values):
    return SearchConfig.model_validate(values)


def test_default_is_the_unchanged_source_builder():
    builder = create_context_builder(search(max_context_chars=5000))
    assert type(builder) is SourceContext
    assert builder.max_chars == 5000
    assert RunConfig().model_dump()["search"]["context_builder"] == "source"


@pytest.mark.parametrize("name,cls", [
    ("source", SourceContext), ("hotspot", HotspotContext), ("call_graph", CallGraphContext),
])
def test_builtin_names_select_the_builder(name, cls):
    assert type(create_context_builder(search(context_builder=name))) is cls
    assert set(BUILTIN_BUILDERS) == {"source", "hotspot", "call_graph"}


def test_options_reach_the_builder():
    builder = create_context_builder(search(
        context_builder="call_graph", context_options={"top_n": 2, "max_neighbors": 4},
    ))
    assert (builder.top_n, builder.max_neighbors) == (2, 4)


def test_custom_builder_by_import_path_gets_budget_and_options():
    builder = create_context_builder(search(
        context_builder=CUSTOM, max_context_chars=7000, context_options={"label": "mine"},
    ))
    assert type(builder) is RecordingBuilder
    assert (builder.max_chars, builder.label) == (7000, "mine")


@pytest.mark.parametrize("values,message", [
    ({"context_builder": "nope"}, "Unknown context builder"),
    ({"context_builder": "no_such_module_xyz:Thing"}, "Cannot load context builder"),
    ({"context_builder": f"{__name__}:Missing"}, "Cannot load context builder"),
    ({"context_builder": CUSTOM, "context_options": {"bogus": 1}}, "Cannot create context builder"),
    ({"context_builder": "hotspot", "context_options": {"top_n": "x"}},
     "Cannot create context builder"),
    ({"context_builder": f"{__name__}:NotABuilder"}, "no build"),
])
def test_bad_selection_is_a_configuration_error(values, message):
    with pytest.raises(ConfigurationError, match=message):
        create_context_builder(search(**values))


def test_invalid_builder_syntax_is_rejected_when_the_config_loads():
    with pytest.raises(ConfigurationError):
        load_config(None, {"search": {"context_builder": "not valid!"}})


def test_toml_config_selects_the_builder(tmp_path):
    path = tmp_path / "run.toml"
    path.write_text('[search]\ncontext_builder = "call_graph"\n'
                    "[search.context_options]\ntop_n = 3\n")
    config = load_config(path)
    assert config.search.context_builder == "call_graph"
    assert create_context_builder(config.search).top_n == 3


def _with_builder(config, name):
    return RunConfig.model_validate({
        **config.model_dump(), "search": {**config.search.model_dump(), "context_builder": name},
    })


def test_optimizer_uses_the_configured_builder(task, config, tmp_path):
    chosen = Optimizer(task, _with_builder(config, "call_graph"), tmp_path / "a")
    assert type(chosen.context_builder) is CallGraphContext
    assert type(Optimizer(task, config, tmp_path / "b").context_builder) is SourceContext


def test_explicit_injection_still_wins_over_config(task, config, tmp_path):
    injected = RecordingBuilder(1000)
    optimizer = Optimizer(task, _with_builder(config, "call_graph"), tmp_path / "run",
                          context_builder=injected)
    assert optimizer.context_builder is injected


def test_bad_builder_leaves_no_output_directory_behind(task, config, tmp_path):
    output = tmp_path / "run"
    with pytest.raises(ConfigurationError, match="Unknown context builder"):
        Optimizer(task, _with_builder(config, "nope"), output)
    assert not output.exists()


def test_cli_flag_sets_the_builder(task, tmp_path, monkeypatch):
    captured = {}

    class StubOptimizer:
        def __init__(self, task, config, output, **kwargs):
            captured["config"] = config

        def run(self):
            return RunResult(task="t", status="unchanged", reason="fixture", elapsed_seconds=1)

    monkeypatch.setattr("llmopt.cli.Optimizer", StubOptimizer)
    assert main(["run", str(task.manifest), "--backend", "local", "--allow-unsafe-local",
                 "--context-builder", "hotspot", "--output", str(tmp_path / "run")]) == 0
    assert captured["config"].search.context_builder == "hotspot"
    assert main(["run", str(task.manifest), "--backend", "local", "--allow-unsafe-local",
                 "--output", str(tmp_path / "run2")]) == 0
    assert captured["config"].search.context_builder == "source"


def test_cli_reports_an_unknown_builder_without_running(task, tmp_path, capsys):
    output = tmp_path / "run"
    code = main(["run", str(task.manifest), "--backend", "local", "--allow-unsafe-local",
                 "--context-builder", "nope", "--output", str(output)])
    assert code == 2
    assert "Unknown context builder" in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize(("name", "option"), [
    ("hotspot", "top_n"), ("call_graph", "top_n"), ("call_graph", "max_neighbors"),
    ("llmopt.hotspot_context:HotspotContext", "top_n"),
    ("llmopt.call_graph:CallGraphContext", "max_neighbors"),
])
@pytest.mark.parametrize("value", ["five", -1, 1.5, True, None])
def test_invalid_builtin_options_fail_before_any_work(
    task, config, tmp_path, good_proposal, name, option, value,
):
    configured = load_config(None, {"search": {
        "context_builder": name, "context_options": {option: value},
    }})
    executor, provider = FakeExecutor(), FakeProvider([good_proposal])
    output = tmp_path / "run"
    with pytest.raises(ConfigurationError, match=f"{option} must be a non-negative integer"):
        Optimizer(task, configured, output, executor=executor, provider=provider)
    assert not output.exists()
    assert executor.calls == provider.calls == []


@pytest.mark.parametrize("name", ["source", "hotspot", "call_graph", CUSTOM])
def test_budget_cannot_be_overridden_in_options(name):
    with pytest.raises(ConfigurationError, match="search.max_context_chars"):
        create_context_builder(search(context_builder=name, context_options={"max_chars": 1}))


@pytest.mark.parametrize("name", ["source", "hotspot", "call_graph"])
def test_unknown_builtin_option_is_rejected(name):
    with pytest.raises(ConfigurationError, match="Cannot create context builder"):
        create_context_builder(search(context_builder=name, context_options={"typo": 1}))


def test_falsey_explicit_builder_still_wins(task, config, tmp_path):
    class FalseyBuilder(RecordingBuilder):
        def __bool__(self):
            return False

    injected = FalseyBuilder(1000)
    optimizer = Optimizer(
        task, _with_builder(config, "nope"), tmp_path / "run", context_builder=injected,
    )
    assert optimizer.context_builder is injected


@pytest.mark.parametrize(("name", "option"), [
    ("hotspot", "top_n"), ("call_graph", "top_n"), ("call_graph", "max_neighbors"),
])
def test_cli_rejects_invalid_options_before_creating_output(task, tmp_path, capsys, name, option):
    path = tmp_path / "run.toml"
    path.write_text(f'[search]\ncontext_builder = "{name}"\n[search.context_options]\n{option} = true\n')
    output = tmp_path / "run"
    assert main([
        "run", str(task.manifest), "--config", str(path), "--output", str(output),
    ]) == 2
    assert f"{option} must be a non-negative integer" in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize("name", ["hotspot", "call_graph"])
def test_zero_hotspot_limit_keeps_base_context(task, name):
    profile = {"hotspots": [{"file": "dedup.py", "function": "unique_in_order", "line": 1}]}
    builder = create_context_builder(search(context_builder=name, context_options={"top_n": 0}))
    context = builder.build(task.spec, task.project, profile)
    base = SourceContext(100000).build(task.spec, task.project, profile)
    assert {key: context[key] for key in base} == base
    assert context["hotspot_summary"]["user_code"] == []
    if name == "call_graph":
        assert context["call_neighborhood"]["hotspots"] == []


@pytest.mark.parametrize("name", ["source", "hotspot", "call_graph"])
def test_configured_builder_reaches_provider_and_preserves_validation(
    task, config, tmp_path, good_proposal, monkeypatch, name,
):
    provider = FakeProvider([good_proposal])
    result = Optimizer(
        task, _with_builder(config, name), tmp_path / "run", executor=FakeExecutor(), provider=provider,
    ).run()
    assert result.status == "improved" and result.validation.eligible
    context = provider.calls[0][0]
    base = SourceContext(100000).build(task.spec, task.project, context["profile"])
    assert {key: context[key] for key in base} == base
    assert ("hotspot_summary" in context) == (name != "source")
    assert ("call_neighborhood" in context) == (name == "call_graph")
    assert "unseen-scale" not in canonical_json(context)
    assert "duplicate-heavy" not in canonical_json(context)


@pytest.mark.parametrize("name", ["source", "hotspot", "call_graph"])
def test_configured_builder_respects_total_request_budget(
    task, config, tmp_path, good_proposal, name,
):
    selected = _with_builder(config, name)
    context = create_context_builder(selected.search).build(task.spec, task.project, {})
    limit = len(canonical_json(messages(context, []))) - 1
    assert limit > len(canonical_json(context))
    selected = load_config(None, {"search": {
        **selected.search.model_dump(), "max_context_chars": limit, "profile": False,
    }})
    provider = FakeProvider([good_proposal])
    result = Optimizer(task, selected, tmp_path / "run", executor=FakeExecutor(), provider=provider).run()
    assert result.status == "error" and "Initial model request exceeds" in result.reason
    assert provider.calls == []


@pytest.mark.integration
@pytest.mark.parametrize("name", ["source", "hotspot", "call_graph"])
def test_cli_builder_selection_with_real_workers_and_replay(task, tmp_path, name):
    # The replay is intentionally not a proposal, so this integration exercises
    # preparation, profiling and model context without a noisy timing assertion.
    replay = tmp_path / "replay.json"
    replay.write_text(json.dumps(["not a proposal"]))
    output = tmp_path / "run"
    assert main([
        "run", str(task.manifest), "--backend", "local", "--allow-unsafe-local",
        "--context-builder", name, "--replay", str(replay), "--mode", "single",
        "--output", str(output),
    ]) == 0
    context = json.loads((output / "context.json").read_text())
    request = json.loads((output / "candidates/001/messages.json").read_text())
    result = json.loads((output / "result.json").read_text())
    assert result["candidates"][0]["status"] == "invalid_response"
    assert context["profile"]["hotspots"]
    assert ("hotspot_summary" in context) == (name != "source")
    assert ("call_neighborhood" in context) == (name == "call_graph")
    assert "unseen-scale" not in canonical_json(request)
    assert "duplicate-heavy" not in canonical_json(request)
