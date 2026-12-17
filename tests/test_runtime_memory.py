from pathlib import Path

import pytest

from llmopt.runtime.common import peak_rss_bytes, peak_rss_method


def test_linux_rss_uses_executable_high_water(monkeypatch):
    monkeypatch.setattr("llmopt.runtime.common.sys.platform", "linux")
    monkeypatch.setattr(Path, "read_text", lambda self: "Name:\tpython\nVmHWM:\t12345 kB\n")
    assert peak_rss_bytes() == 12_345 * 1024
    assert peak_rss_method() == "proc-status-VmHWM"


def test_missing_linux_high_water_fails(monkeypatch):
    monkeypatch.setattr("llmopt.runtime.common.sys.platform", "linux")
    monkeypatch.setattr(Path, "read_text", lambda self: "Name:\tpython\n")
    with pytest.raises(RuntimeError, match="VmHWM"):
        peak_rss_bytes()


def test_bad_linux_rss_unit_fails(monkeypatch):
    monkeypatch.setattr("llmopt.runtime.common.sys.platform", "linux")
    monkeypatch.setattr(Path, "read_text", lambda self: "VmHWM:\t12345 bytes\n")
    with pytest.raises(RuntimeError, match="unit"):
        peak_rss_bytes()
