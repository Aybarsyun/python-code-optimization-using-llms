import pytest

from llmopt.errors import ConfigurationError
from llmopt.models import ProjectSpec
from llmopt.paths import contained_path, file_hash, relative_path, snapshot_project, tree_hashes


@pytest.mark.parametrize("value", [
    "", ".", "..", "./a.py", "../a.py", "/tmp/a.py", "a/../b.py", "a//b.py", "a/",
    "C:a.py", "C:/a.py", "a\\b.py", "a\x00.py", "a\n.py",
])
def test_invalid_relative_paths(value):
    with pytest.raises(ValueError):
        relative_path(value)


def test_valid_nested_path(tmp_path):
    assert contained_path(tmp_path, "src/code.py") == tmp_path / "src/code.py"


def test_symlink_file_rejected(tmp_path):
    (tmp_path / "real.py").write_text("pass\n")
    (tmp_path / "link.py").symlink_to(tmp_path / "real.py")
    with pytest.raises(ValueError, match="Symlink"):
        contained_path(tmp_path, "link.py", must_exist=True)


def test_symlink_parent_rejected(tmp_path):
    (tmp_path / "real").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "real", target_is_directory=True)
    with pytest.raises(ValueError, match="Symlink"):
        contained_path(tmp_path, "link/a.py")


def test_snapshot_is_separate_and_excludes_secret_files(tmp_path):
    root = tmp_path / "project"
    (root / "src").mkdir(parents=True)
    (root / "src/code.py").write_text("x = 1\n")
    (root / "src/.env").write_text("TOKEN=secret")
    (root / "src/key.pem").write_text("secret")
    spec = ProjectSpec(root="project", include=["src"], editable=["src/code.py"])
    target = tmp_path / "snapshot"
    hashes = snapshot_project(root, target, spec)
    assert list(hashes) == ["src/code.py"]
    assert hashes["src/code.py"] == file_hash(root / "src/code.py")
    assert (target / "src/code.py").stat().st_ino != (root / "src/code.py").stat().st_ino


def test_snapshot_limit_and_missing_include(tmp_path):
    root = tmp_path / "p"
    root.mkdir()
    (root / "a.py").write_text("pass\n")
    spec = ProjectSpec(root="p", include=["a.py"], editable=["a.py"], max_snapshot_bytes=1)
    with pytest.raises(ConfigurationError, match="limit"):
        snapshot_project(root, tmp_path / "s", spec)


def test_snapshot_symlink_rejected(tmp_path):
    root = tmp_path / "p"
    (root / "src").mkdir(parents=True)
    (root / "src/a.py").write_text("pass\n")
    (root / "src/b.py").symlink_to(root / "src/a.py")
    spec = ProjectSpec(root="p", include=["src"], editable=["src/a.py"])
    with pytest.raises(ConfigurationError, match="Symlink"):
        snapshot_project(root, tmp_path / "s", spec)


def test_tree_hash_detects_modification(tmp_path):
    path = tmp_path / "a.py"
    path.write_text("a = 1\n")
    before = tree_hashes(tmp_path)
    path.write_text("a = 2\n")
    assert tree_hashes(tmp_path) != before
