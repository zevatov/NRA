"""Skip versus fail for optional adapters and NRA."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

from bench.harvest.corpus import make_corpus
from bench.harvest.runner import _prepare


class _Optional:
    name = "webdataset"
    import_name = "webdataset"
    required = False

    def supports_encryption(self, mode: str) -> bool:
        return mode == "plain"

    def pack(self, samples, directory: Path, mode: str) -> Path:
        raise RuntimeError("pack exploded after import")

    def container_bytes(self, container: Path) -> int:
        return 0


class _Required:
    name = "nra"
    import_name = "nra"
    required = True

    def supports_encryption(self, mode: str) -> bool:
        return True

    def pack(self, samples, directory: Path, mode: str) -> Path:
        raise RuntimeError("nra pack failed")

    def container_bytes(self, container: Path) -> int:
        return 0


def test_missing_module_is_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    def _missing(name: str):
        raise ModuleNotFoundError(f"No module named {name!r}", name=name)

    monkeypatch.setattr(importlib, "import_module", _missing)
    prepared = _prepare(_Optional(), make_corpus(), Path("."), "plain")
    assert prepared["status"] == "skipped"
    assert prepared["skip_reason"].startswith("dependency_missing")


def test_exception_after_import_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(importlib, "import_module", lambda name: object())
    prepared = _prepare(_Optional(), make_corpus(), Path("."), "plain")
    assert prepared["status"] == "failed"
    assert prepared["error"]


def test_nra_error_is_not_skip(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(importlib, "import_module", lambda name: object())
    prepared = _prepare(_Required(), make_corpus(), Path("."), "plain")
    assert prepared["status"] == "failed"
    assert prepared["status"] != "skipped"


def test_failed_cell_exits_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from bench.harvest import runner

    class _Boom:
        name = "nra"
        import_name = "nra"
        required = True

        def supports_encryption(self, mode: str) -> bool:
            return True

        def pack(self, samples, directory: Path, mode: str) -> Path:
            raise RuntimeError("nra identity failed")

        def container_bytes(self, container: Path) -> int:
            return 1

        def open(self, container: Path, mode: str):
            raise AssertionError("open must not run after pack failure")

    monkeypatch.setattr(runner, "ADAPTERS", (_Boom(),))
    monkeypatch.setattr(importlib, "import_module", lambda name: object())
    code = runner.run_harvest(tmp_path, ["python3", "-m", "bench.harvest", "--out", str(tmp_path)])
    assert code == 1
