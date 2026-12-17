import ast

import pytest

from llmopt.errors import PatchError
from llmopt.models import Constraints, FileEdit, Proposal
from llmopt.patches import apply_proposal, import_roots, public_signatures
from llmopt.paths import file_hash


def setup_source(tmp_path, source="def f(x: int) -> int:\n    return x + 0\n"):
    root = tmp_path / "original"
    root.mkdir()
    (root / "code.py").write_text(source)
    return root


def edit(root, content, path="code.py", digest=None):
    return FileEdit(path=path, original_sha256=digest or file_hash(root / "code.py"), content=content)


def test_valid_patch_and_source_unchanged(tmp_path):
    root = setup_source(tmp_path)
    before = file_hash(root / "code.py")
    proposal = Proposal(rationale="Remove redundant addition.", edits=[edit(root, "def f(x: int) -> int:\n    return x\n")])
    metrics, diff = apply_proposal(proposal, root, tmp_path / "out", ["code.py"], Constraints())
    assert metrics.changed_files == 1
    assert metrics.added_lines == metrics.removed_lines == 1
    assert "--- a/code.py" in diff
    assert file_hash(root / "code.py") == before
    assert (tmp_path / "out/code.py").read_text().endswith("return x\n")


@pytest.mark.parametrize("content", [
    "def f(x: int) -> int:\n  invalid +\n",
    "def f(x: int, y: int) -> int:\n    return x\n",
    "def f(x: int) -> str:\n    return str(x)\n",
    "async def f(x: int) -> int:\n    return x\n",
    "def other(x: int) -> int:\n    return x\n",
    "import not_a_real_package\ndef f(x: int) -> int:\n    return x\n",
])
def test_bad_edits_rejected(tmp_path, content):
    root = setup_source(tmp_path)
    proposal = Proposal(rationale="test", edits=[edit(root, content)])
    with pytest.raises(PatchError):
        apply_proposal(proposal, root, tmp_path / "out", ["code.py"], Constraints())
    assert not (tmp_path / "out").exists()


def test_stale_source_hash(tmp_path):
    root = setup_source(tmp_path)
    proposal = Proposal(rationale="test", edits=[edit(root, "pass\n", digest="0" * 64)])
    with pytest.raises(PatchError, match="Stale"):
        apply_proposal(proposal, root, tmp_path / "out", ["code.py"], Constraints())


def test_noneditable_and_duplicate_paths(tmp_path):
    root = setup_source(tmp_path)
    value = edit(root, "def f(x: int) -> int:\n    return x\n")
    with pytest.raises(PatchError, match="not editable"):
        apply_proposal(Proposal(rationale="test", edits=[value]), root, tmp_path / "a", [], Constraints())
    with pytest.raises(PatchError, match="Duplicate"):
        apply_proposal(Proposal(rationale="test", edits=[value, value]), root, tmp_path / "b", ["code.py"], Constraints())


def test_noop(tmp_path):
    root = setup_source(tmp_path)
    proposal = Proposal(rationale="test", edits=[edit(root, (root / "code.py").read_text())])
    with pytest.raises(PatchError, match="no source changes"):
        apply_proposal(proposal, root, tmp_path / "out", ["code.py"], Constraints())


def test_change_limit(tmp_path):
    root = setup_source(tmp_path)
    proposal = Proposal(rationale="test", edits=[edit(root, "def f(x: int) -> int:\n    return x\n")])
    with pytest.raises(PatchError, match="max_changed_lines"):
        apply_proposal(proposal, root, tmp_path / "out", ["code.py"], Constraints(max_changed_lines=1))


def test_stdlib_import_is_allowed(tmp_path):
    root = setup_source(tmp_path)
    proposal = Proposal(rationale="test", edits=[edit(root, "import math\ndef f(x: int) -> int:\n    return x\n")])
    metrics, _ = apply_proposal(proposal, root, tmp_path / "out", ["code.py"], Constraints())
    assert metrics.added_imports == ["math"]


def test_no_newline_diff_has_marker(tmp_path):
    root = setup_source(tmp_path, "def f(x: int) -> int:\n    return x + 0")
    proposal = Proposal(rationale="test", edits=[edit(root, "def f(x: int) -> int:\n    return x\n")])
    _, diff = apply_proposal(proposal, root, tmp_path / "out", ["code.py"], Constraints())
    assert "\\ No newline at end of file\n" in diff
    assert "-    return x + 0\n\\ No newline" in diff


def test_public_signature_includes_class_methods():
    tree = ast.parse("class C:\n    def __init__(self, x=1): pass\n    def run(self): pass\n    def _helper(self): pass\n")
    value = public_signatures(tree)
    assert set(value) == {"C", "C.__init__", "C.run"}


def test_import_roots_ignore_relative_imports():
    tree = ast.parse("import numpy.linalg\nfrom json import loads\nfrom .local import f\n")
    assert import_roots(tree) == {"numpy", "json"}


def _apply_with_git(tmp_path, root, diff):
    """Apply the exported patch to a copy of the original, the way a user would."""
    import shutil
    import subprocess
    target = tmp_path / "applied"
    shutil.copytree(root, target)
    subprocess.run(["git", "init", "-q"], cwd=target, check=True)
    (target / "change.patch").write_text(diff, encoding="utf-8", newline="")
    completed = subprocess.run(["git", "apply", "change.patch"], cwd=target, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    return (target / "code.py").read_bytes()


@pytest.mark.parametrize("separator", ["\x0c", "\x1c", " "])
def test_patch_applies_when_lines_contain_other_line_separators(tmp_path, separator):
    # Form feed is legal on a line of its own; the others only inside comments or strings.
    page = "\x0c\n" if separator == "\x0c" else ""
    source = f"def f(x: int) -> int:\n    return x + 0\n{page}\ndef g(y: int) -> int:\n    return y  # a{separator}b\n"
    root = tmp_path / "original"
    root.mkdir()
    (root / "code.py").write_text(source, encoding="utf-8", newline="")
    changed = source.replace("return x + 0", "return x")
    metrics, diff = apply_proposal(Proposal(rationale="t", edits=[edit(root, changed)]), root, tmp_path / "out",
                                   ["code.py"], Constraints())
    assert metrics.added_lines == metrics.removed_lines == 1
    assert _apply_with_git(tmp_path, root, diff) == (tmp_path / "out/code.py").read_bytes()


def test_crlf_file_keeps_its_line_endings_and_counts_only_changed_lines(tmp_path):
    lines = [f"def f{i}(x: int) -> int:\r\n    return x + {i}\r\n" for i in range(60)]
    root = tmp_path / "original"
    root.mkdir()
    (root / "code.py").write_bytes("".join(lines).encode())
    # The model sees LF text, as the context builder reads it.
    lf = "".join(lines).replace("\r\n", "\n").replace("return x + 0\n", "return x\n")
    metrics, diff = apply_proposal(Proposal(rationale="t", edits=[edit(root, lf)]), root, tmp_path / "out",
                                   ["code.py"], Constraints())
    assert metrics.added_lines == metrics.removed_lines == 1
    written = (tmp_path / "out/code.py").read_bytes()
    assert b"\r\n" in written and b"\n" not in written.replace(b"\r\n", b"")
    assert _apply_with_git(tmp_path, root, diff) == written


def test_returning_a_file_without_final_newline_unchanged_is_not_a_change(tmp_path):
    root = setup_source(tmp_path, "def f(x: int) -> int:\n    return x + 0")
    with pytest.raises(PatchError, match="no source changes"):
        apply_proposal(Proposal(rationale="t", edits=[edit(root, "def f(x: int) -> int:\n    return x + 0")]),
                       root, tmp_path / "out", ["code.py"], Constraints())


@pytest.mark.parametrize("content", [
    # CPython 3.14 accepts a long chain of additions. Nested parentheses hit the parser limit.
    "def f(x: int) -> int:\n    return " + "(" * 1200 + "x" + ")" * 1200 + "\n",
    "assert " + "+".join(["1"] * 1200) + "\ndef f(x: int) -> int:\n    return x\n",
])
def test_deeply_nested_edit_is_one_rejected_candidate(tmp_path, content):
    root = setup_source(tmp_path)
    with pytest.raises(PatchError):
        apply_proposal(Proposal(rationale="t", edits=[edit(root, content)]), root, tmp_path / "out",
                       ["code.py"], Constraints(max_file_bytes=200_000))
