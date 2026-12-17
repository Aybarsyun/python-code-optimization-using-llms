from pathlib import Path

import pytest

from llmopt.call_graph import CallGraphContext, summarize_call_neighborhood
from llmopt.config import load_task
from llmopt.context import SourceContext
from llmopt.errors import ConfigurationError
from llmopt.hotspot_context import HotspotContext, summarize_hotspots
from llmopt.storage import canonical_json

ROOT = Path(__file__).resolve().parents[1]


def entry(path, source, editable=True):
    return {"path": path, "editable": editable, "source": source, "symbols": []}


def hot(file, line, rank=1):
    return {"rank": rank, "file": file, "line": line, "function": "f"}


def neighborhood(files, hotspots, roots=("."), **kwargs):
    summary = {"user_code": hotspots}
    return summarize_call_neighborhood(summary, files, list(roots), **kwargs)["hotspots"]


def names(items):
    return [(item["symbol"], item["call_sites"]) for item in items]


def test_same_file_callers_and_callees():
    source = (
        "def leaf(x):\n"        # 1
        "    return x\n"        # 2
        "\n"
        "def mid(x):\n"         # 4
        "    return leaf(x) + leaf(x)\n"  # 5
        "\n"
        "def top(x):\n"         # 7
        "    return mid(x)\n"   # 8
    )
    out = neighborhood([entry("m.py", source)], [hot("m.py", 4)])[0]
    assert out["symbol"] == "mid"
    assert names(out["callers"]) == [("top", 1)]
    assert names(out["callees"]) == [("leaf", 2)]
    assert out["unresolved_calls"] == 0


def test_cross_file_from_import_and_in_editable_flag():
    files = [
        entry("pkg/helpers.py", "def parse(x):\n    return int(x)\n", editable=False),
        entry("pkg/pipeline.py", "from pkg.helpers import parse\n\n\ndef run(xs):\n"
                                 "    return [parse(x) for x in xs]\n", editable=True),
    ]
    out = neighborhood(files, [hot("pkg/helpers.py", 1)])[0]
    assert out["callers"] == [{
        "symbol": "run", "file": "pkg/pipeline.py", "line": 4,
        "in_editable_file": True, "call_sites": 1,
    }]
    run = neighborhood(files, [hot("pkg/pipeline.py", 4)])[0]
    assert run["callees"][0]["in_editable_file"] is False
    assert run["unresolved_calls"] == 0  # int() is counted below, parse resolved
    # int(x) inside parse is unresolved for the helpers hotspot
    assert out["unresolved_calls"] == 1


def test_relative_imports_and_module_alias_forms():
    files = [
        entry("pkg/__init__.py", ""),
        entry("pkg/helpers.py", "def f():\n    return 1\n"),
        entry("pkg/a.py", "from .helpers import f\n\n\ndef via_relative():\n    return f()\n"),
        entry("pkg/b.py", "from . import helpers\n\n\ndef via_module():\n    return helpers.f()\n"),
        entry("pkg/c.py", "import pkg.helpers as h\n\n\ndef via_alias():\n    return h.f()\n"),
        entry("pkg/d.py", "import pkg.helpers\n\n\ndef via_dotted():\n    return pkg.helpers.f()\n"),
    ]
    out = neighborhood(files, [hot("pkg/helpers.py", 1)])[0]
    assert sorted(item["symbol"] for item in out["callers"]) == [
        "via_alias", "via_dotted", "via_module", "via_relative"]


def test_reexport_through_package_init_is_followed():
    files = [
        entry("eventstats/__init__.py", "from eventstats.pipeline import summarize\n"),
        entry("eventstats/pipeline.py", "def summarize(x):\n    return x\n"),
        entry("app.py", "from eventstats import summarize\n\n\ndef main():\n    return summarize(1)\n"),
    ]
    out = neighborhood(files, [hot("eventstats/pipeline.py", 1)])[0]
    assert names(out["callers"]) == [("main", 1)]


def test_import_roots_strip_the_source_prefix():
    files = [
        entry("src/pkg/helpers.py", "def f():\n    return 1\n"),
        entry("src/pkg/main.py", "from pkg.helpers import f\n\n\ndef g():\n    return f()\n"),
    ]
    assert neighborhood(files, [hot("src/pkg/helpers.py", 1)], roots=["src"])[0]["callers"]
    # With the wrong root the module cannot be located, so nothing is claimed.
    assert neighborhood(files, [hot("src/pkg/helpers.py", 1)], roots=["."])[0]["callers"] == []


def test_methods_self_calls_and_class_construction():
    source = (
        "class Box:\n"                       # 1
        "    def __init__(self, n):\n"       # 2
        "        self.n = self.clean(n)\n"   # 3
        "\n"
        "    def clean(self, n):\n"          # 5
        "        return int(n)\n"            # 6
        "\n"
        "    def other(self):\n"             # 8
        "        return Box(1)\n"            # 9
    )
    files = [entry("box.py", source)]
    clean = neighborhood(files, [hot("box.py", 5)])[0]
    assert clean["symbol"] == "Box.clean"
    assert names(clean["callers"]) == [("Box.__init__", 1)]
    init = neighborhood(files, [hot("box.py", 2)])[0]
    assert names(init["callers"]) == [("Box.other", 1)]
    assert names(init["callees"]) == [("Box.clean", 1)]


def test_unresolvable_calls_are_counted_not_guessed():
    source = (
        "def f(obj, cb):\n"
        "    obj.method()\n"
        "    cb()\n"
        "    helper()().x()\n"
        "    len(obj)\n"
    )
    out = neighborhood([entry("m.py", source)], [hot("m.py", 1)])[0]
    assert out["callees"] == []
    assert out["unresolved_calls"] == 6  # method, cb, helper(), helper()(), .x(), len


def test_decorated_function_matches_decorator_line_and_decorators_are_not_calls():
    source = (
        "import functools\n"                               # 1
        "\n"
        "def other():\n"                                   # 3
        "    return 1\n"
        "\n"
        "@functools.lru_cache(maxsize=None)\n"             # 6
        "def hot(n=other()):\n"                            # 7
        "    return n\n"
        "\n"
        "def caller():\n"                                  # 10
        "    return hot()\n"
    )
    out = neighborhood([entry("m.py", source)], [hot("m.py", 6)])[0]
    assert out["symbol"] == "hot"
    assert names(out["callers"]) == [("caller", 1)]
    assert out["callees"] == []  # other() is a default value, not executed when hot runs


def test_nested_function_calls_belong_to_the_enclosing_definition():
    source = (
        "def leaf():\n    return 1\n\n"
        "def outer():\n"                  # 4
        "    def inner():\n"              # 5
        "        return leaf()\n"         # 6
        "    return inner()\n"
    )
    out = neighborhood([entry("m.py", source)], [hot("m.py", 6)])[0]
    assert out["symbol"] == "outer"
    assert names(out["callees"]) == [("leaf", 1)]


def test_neighbors_are_capped_and_ordered_with_omitted_counts():
    defs = "def target():\n    return 1\n\n"
    callers = "".join(f"def c{i}():\n" + "    target()\n" * (i + 1) + "\n" for i in range(5))
    out = neighborhood([entry("m.py", defs + callers)], [hot("m.py", 1)], max_neighbors=3)[0]
    assert names(out["callers"]) == [("c4", 5), ("c3", 4), ("c2", 3)]
    assert out["callers_omitted"] == 2


def test_rows_in_the_same_function_are_merged_with_all_their_ranks():
    source = (
        "def leaf():\n    return 1\n\n"
        "def outer(xs):\n"                         # 4
        "    return sum(leaf() for _ in xs)\n"     # 5 (generator expression row)
    )
    files = [entry("m.py", source)]
    out = neighborhood(files, [hot("m.py", 4, rank=1), hot("m.py", 5, rank=4)])
    assert len(out) == 1
    assert out[0]["symbol"] == "outer"
    assert out[0]["ranks"] == [1, 4]
    assert names(out[0]["callees"]) == [("leaf", 1)]


def test_hotspots_without_a_function_are_skipped():
    files = [entry("m.py", "x = 1\n")]
    assert neighborhood(files, [hot("m.py", 1), hot("missing.py", 1)]) == []


def test_unparseable_and_sourceless_files_do_not_crash():
    files = [entry("bad.py", "def broken(:\n"), {"path": "n.py", "editable": True}]
    assert neighborhood(files, [hot("bad.py", 1)]) == []


# --- integration with the real log_pipeline example -------------------------------------

@pytest.fixture
def log_task():
    return load_task(ROOT / "examples/log_pipeline/task.toml")


def _line_of(task, relative, needle):
    text = (task.project / relative).read_text().splitlines()
    return next(i for i, line in enumerate(text, start=1) if needle in line)


def _profile(task):
    def spot(relative, needle, cumulative):
        return {"file": relative, "line": _line_of(task, relative, needle), "function": needle,
                "calls": 1, "primitive_calls": 1, "self_seconds": cumulative / 2,
                "cumulative_seconds": cumulative}
    return {"hotspots": [
        spot("eventstats/helpers.py", "def unique_in_order", 0.9),
        spot("eventstats/pipeline.py", "def summarize", 1.0),
    ]}


def test_log_pipeline_neighborhood_spans_two_files(log_task):
    context = CallGraphContext(100_000).build(log_task.spec, log_task.project, _profile(log_task))
    by_symbol = {h["symbol"]: h for h in context["call_neighborhood"]["hotspots"]}
    unique = by_symbol["unique_in_order"]
    assert names(unique["callers"]) == [("summarize", 2)]
    assert unique["callers"][0]["file"] == "eventstats/pipeline.py"
    summarize = by_symbol["summarize"]
    assert sorted(names(summarize["callees"])) == [("parse_line", 1), ("unique_in_order", 2)]


def test_call_graph_context_only_adds_a_key(log_task):
    profile = _profile(log_task)
    base = SourceContext(100_000).build(log_task.spec, log_task.project, profile)
    hotspot = HotspotContext(100_000).build(log_task.spec, log_task.project, profile)
    full = CallGraphContext(100_000).build(log_task.spec, log_task.project, profile)
    assert {k: full[k] for k in hotspot} == hotspot
    assert {k: full[k] for k in base} == base
    assert set(full) - set(hotspot) == {"call_neighborhood"}
    assert hotspot["hotspot_summary"] == summarize_hotspots(profile, full["files"])


def test_call_neighborhood_must_fit_the_context_budget(log_task):
    profile = _profile(log_task)
    hotspot = HotspotContext(100_000).build(log_task.spec, log_task.project, profile)
    with pytest.raises(ConfigurationError, match="exceeds max_context_chars"):
        CallGraphContext(len(canonical_json(hotspot))).build(
            log_task.spec, log_task.project, profile)


def test_empty_profile_yields_an_empty_neighborhood(log_task):
    context = CallGraphContext(100_000).build(log_task.spec, log_task.project, {})
    assert context["call_neighborhood"]["hotspots"] == []


def test_zero_neighbor_limit_retains_omitted_counts(log_task):
    context = CallGraphContext(100_000, max_neighbors=0).build(
        log_task.spec, log_task.project, _profile(log_task),
    )
    hotspots = context["call_neighborhood"]["hotspots"]
    assert hotspots
    assert all(item["callers"] == item["callees"] == [] for item in hotspots)
    assert any(item["callers_omitted"] > 0 for item in hotspots)
    assert any(item["callees_omitted"] > 0 for item in hotspots)
