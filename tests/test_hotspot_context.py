import copy
from pathlib import Path

import pytest

from llmopt.context import SourceContext
from llmopt.errors import ConfigurationError
from llmopt.hotspot_context import HotspotContext, summarize_hotspots
from llmopt.storage import canonical_json

# Shape copied from the real ordered-dedup run (messages.json).
PROFILE = {"hotspots": [
    {"calls": 1, "cumulative_seconds": 0.014216, "file": "dedup.py",
     "function": "unique_in_order", "line": 1, "primitive_calls": 1, "self_seconds": 0.014124671},
    {"calls": 2161, "cumulative_seconds": 9.1537e-05, "file": "~",
     "function": "<method 'append' of 'list' objects>", "line": 0,
     "primitive_calls": 2161, "self_seconds": 9.1537e-05},
    {"calls": 1, "cumulative_seconds": 1.2541e-05, "file": "~",
     "function": "<method 'disable' of '_lsprof.Profiler' objects>", "line": 0,
     "primitive_calls": 1, "self_seconds": 1.2541e-05},
]}
FILES = [{"path": "dedup.py", "editable": True,
          "symbols": [{"name": "unique_in_order", "line": 1, "end_line": 6}]}]


def test_drops_builtins_and_keeps_user_code():
    out = summarize_hotspots(PROFILE, FILES)
    assert [h["function"] for h in out["user_code"]] == ["unique_in_order"]
    assert out["builtin_entries_omitted"] == 2


def test_maps_hotspot_to_symbol_and_editable_flag():
    hot = summarize_hotspots(PROFILE, FILES)["user_code"][0]
    assert hot["rank"] == 1
    assert hot["symbol"] == "unique_in_order"
    assert hot["in_editable_file"] is True
    assert 0.99 < hot["share_of_self_time"] <= 1.0


def test_ranks_by_cumulative_time():
    profile = {"hotspots": [
        {"file": "a.py", "function": "small", "line": 1, "calls": 1,
         "self_seconds": 0.1, "cumulative_seconds": 0.1},
        {"file": "a.py", "function": "big", "line": 10, "calls": 1,
         "self_seconds": 0.2, "cumulative_seconds": 0.9},
    ]}
    out = summarize_hotspots(profile, [])
    assert [h["function"] for h in out["user_code"]] == ["big", "small"]
    assert out["user_code"][0]["symbol"] is None  # no matching file entry


def test_picks_innermost_symbol():
    files = [{"path": "m.py", "editable": False, "symbols": [
        {"name": "Outer", "line": 1, "end_line": 20},
        {"name": "method", "line": 5, "end_line": 9}]}]
    profile = {"hotspots": [{"file": "m.py", "function": "method", "line": 5, "calls": 3,
                             "self_seconds": 1.0, "cumulative_seconds": 1.0}]}
    hot = summarize_hotspots(profile, files)["user_code"][0]
    assert hot["symbol"] == "method"
    assert hot["in_editable_file"] is False


def test_absolute_profile_path_matches_relative_source_path():
    files = [{"path": "pkg/mod.py", "editable": True,
              "symbols": [{"name": "f", "line": 1, "end_line": 3}]}]
    profile = {"hotspots": [{"file": "/tmp/work/pkg/mod.py", "function": "f", "line": 1,
                             "calls": 1, "self_seconds": 1.0, "cumulative_seconds": 1.0}]}
    assert summarize_hotspots(profile, files)["user_code"][0]["symbol"] == "f"


@pytest.mark.parametrize("reverse_files", [False, True])
def test_exact_path_wins_over_shorter_suffix(reverse_files):
    files = [
        {"path": "helpers.py", "editable": False,
         "symbols": [{"name": "wrong", "line": 1, "end_line": 2}]},
        {"path": "pkg/helpers.py", "editable": True,
         "symbols": [{"name": "right", "line": 1, "end_line": 10}]},
    ]
    if reverse_files:
        files.reverse()
    profile = {"hotspots": [{"file": "pkg/helpers.py", "function": "right", "line": 1}]}
    hot = summarize_hotspots(profile, files)["user_code"][0]
    assert hot["symbol"] == "right"
    assert hot["in_editable_file"] is True


def test_relative_path_does_not_fall_back_to_another_files_suffix():
    files = [{"path": "helpers.py", "editable": True,
              "symbols": [{"name": "wrong", "line": 1, "end_line": 2}]}]
    profile = {"hotspots": [{"file": "pkg/helpers.py", "function": "right", "line": 1}]}
    hot = summarize_hotspots(profile, files)["user_code"][0]
    assert hot["symbol"] is None
    assert hot["in_editable_file"] is None


def test_ambiguous_absolute_path_is_not_attributed_to_either_file():
    files = [
        {"path": "helpers.py", "editable": False,
         "symbols": [{"name": "wrong", "line": 1, "end_line": 2}]},
        {"path": "pkg/helpers.py", "editable": True,
         "symbols": [{"name": "right", "line": 1, "end_line": 10}]},
    ]
    profile = {"hotspots": [{"file": "/tmp/work/pkg/helpers.py", "function": "right", "line": 1}]}
    hot = summarize_hotspots(profile, files)["user_code"][0]
    assert hot["symbol"] is None
    assert hot["in_editable_file"] is None


@pytest.mark.parametrize("editable", [False, True])
def test_editability_does_not_require_a_symbol_match(editable):
    files = [{"path": "m.py", "editable": editable, "source": "f = lambda: 1\n"}]
    profile = {"hotspots": [{"file": "m.py", "function": "<lambda>", "line": 1}]}
    hot = summarize_hotspots(profile, files)["user_code"][0]
    assert hot["symbol"] is None
    assert hot["in_editable_file"] is editable


def test_top_n_limits_output():
    profile = {"hotspots": [
        {"file": "a.py", "function": f"f{i}", "line": i, "calls": 1,
         "self_seconds": 0.1, "cumulative_seconds": float(i)} for i in range(1, 10)]}
    assert len(summarize_hotspots(profile, [], top_n=3)["user_code"]) == 3


def test_empty_profile_does_not_crash():
    out = summarize_hotspots({"hotspots": []}, [])
    assert out == {"total_self_seconds": 0, "user_code": [], "builtin_entries_omitted": 0}
    assert summarize_hotspots({}, [])["user_code"] == []


def test_build_only_adds_a_key(monkeypatch):
    base = {"task": "t", "profile": copy.deepcopy(PROFILE), "files": copy.deepcopy(FILES),
            "constraints": {}}
    monkeypatch.setattr(SourceContext, "build",
                        lambda self, task, original, profile: copy.deepcopy(base))
    ctx = HotspotContext(max_chars=10_000).build(None, Path("."), base["profile"])
    for key, value in base.items():
        assert ctx[key] == value            # existing keys untouched
    assert "hotspot_summary" in ctx
    assert ctx["profile"] == PROFILE        # raw profile not mutated


def test_summary_must_fit_the_context_budget(task):
    base = SourceContext(100_000).build(task.spec, task.project, PROFILE)
    limit = len(canonical_json(base))
    with pytest.raises(ConfigurationError, match="exceeds max_context_chars"):
        HotspotContext(limit).build(task.spec, task.project, PROFILE)


def test_complete_context_fits_exact_budget_without_changing_base_keys(task):
    base = SourceContext(100_000).build(task.spec, task.project, PROFILE)
    expected = HotspotContext(100_000).build(task.spec, task.project, PROFILE)
    limit = len(canonical_json(expected))
    actual = HotspotContext(limit).build(task.spec, task.project, PROFILE)
    assert actual == expected
    assert len(canonical_json(actual)) == limit
    assert {key: actual[key] for key in base} == base


DECORATED = '''import functools

@functools.lru_cache(maxsize=None)
def hot(n):
    return sum(range(n))


class Box:
    @staticmethod
    def helper(x):
        return x
'''


def _files_with_source(source, editable=True):
    # Mirrors SourceContext: "symbols" holds the def line only, "source" is the file text.
    return [{"path": "deco.py", "editable": editable, "source": source,
             "symbols": [{"name": "hot", "line": 4, "end_line": 5},
                         {"name": "Box", "line": 8, "end_line": 11},
                         {"name": "helper", "line": 10, "end_line": 11}]}]


def test_decorated_function_maps_from_decorator_line():
    # cProfile reports the first decorator line (3), not the def line (4).
    profile = {"hotspots": [{"file": "deco.py", "function": "hot", "line": 3, "calls": 5,
                             "self_seconds": 1.0, "cumulative_seconds": 1.0}]}
    hot = summarize_hotspots(profile, _files_with_source(DECORATED))["user_code"][0]
    assert hot["symbol"] == "hot"
    assert hot["in_editable_file"] is True


def test_decorated_method_maps_to_method_not_class():
    profile = {"hotspots": [{"file": "deco.py", "function": "helper", "line": 9, "calls": 1,
                             "self_seconds": 1.0, "cumulative_seconds": 1.0}]}
    hot = summarize_hotspots(profile, _files_with_source(DECORATED))["user_code"][0]
    assert hot["symbol"] == "helper"


def test_unparseable_source_falls_back_to_symbols():
    files = _files_with_source("def broken(:\n")
    profile = {"hotspots": [{"file": "deco.py", "function": "hot", "line": 4, "calls": 1,
                             "self_seconds": 1.0, "cumulative_seconds": 1.0}]}
    assert summarize_hotspots(profile, files)["user_code"][0]["symbol"] == "hot"


def test_real_cprofile_line_for_decorated_function():
    import cProfile
    import pstats
    ns = {}
    exec(compile(DECORATED, "deco.py", "exec"), ns)
    func = ns["hot"].__wrapped__  # the undecorated function the profiler sees
    prof = cProfile.Profile()
    prof.runcall(func, 1000)
    stats = pstats.Stats(prof)
    (filename, line, name), _ = next(
        (k, v) for k, v in stats.stats.items() if k[0] == "deco.py" and k[2] == "hot")
    profile = {"hotspots": [{"file": filename, "function": name, "line": line, "calls": 1,
                             "self_seconds": 1.0, "cumulative_seconds": 1.0}]}
    assert summarize_hotspots(profile, _files_with_source(DECORATED))["user_code"][0]["symbol"] == "hot"
