"""On-disk artifacts for one local-fixture-v1 run."""

from __future__ import annotations

import json
import platform
import re
import shlex
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
_RUN_ID_RE = re.compile(r"^[0-9]{8}T[0-9]{6}Z-(?:[0-9a-f]{12}|nogit)$")


@dataclass(frozen=True)
class GitInfo:
    commit: str | None
    dirty: bool
    status_porcelain: str
    rev_parse_head: str
    ok: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "commit": self.commit,
            "dirty": self.dirty,
            "rev_parse_HEAD": self.rev_parse_head,
            "status_porcelain": self.status_porcelain,
        }


def command_line(argv: list[str]) -> str:
    return shlex.join(str(part) for part in argv)


def hardware_info() -> dict[str, str]:
    return {
        "machine": platform.machine(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
    }


def read_git(worktree: Path) -> GitInfo:
    head = _git(worktree, ["rev-parse", "HEAD"])
    status = _git(worktree, ["status", "--porcelain"])
    if head.returncode != 0 or status.returncode != 0:
        return GitInfo(
            commit=None,
            dirty=True,
            status_porcelain=status.stdout,
            rev_parse_head=head.stdout,
            ok=False,
        )
    commit = head.stdout.strip()
    if _COMMIT_RE.fullmatch(commit) is None:
        return GitInfo(
            commit=None,
            dirty=True,
            status_porcelain=status.stdout,
            rev_parse_head=head.stdout,
            ok=False,
        )
    dirty = status.stdout.strip() != ""
    return GitInfo(
        commit=commit,
        dirty=dirty,
        status_porcelain=status.stdout,
        rev_parse_head=head.stdout,
        ok=True,
    )


def make_run_id(commit: str | None, now: datetime | None = None) -> str:
    moment = now or datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    moment = moment.astimezone(timezone.utc)
    stamp = moment.strftime("%Y%m%dT%H%M%SZ")
    if commit and _COMMIT_RE.fullmatch(commit):
        run_id = f"{stamp}-{commit[:12]}"
    else:
        run_id = f"{stamp}-nogit"
    if _RUN_ID_RE.fullmatch(run_id) is None:
        raise RuntimeError(f"invalid run_id: {run_id}")
    return run_id


def write_run(
    run_dir: Path,
    *,
    command: str,
    git_info: GitInfo,
    hardware: dict[str, str],
    corpus_manifest: dict,
    sample_rows: list[dict],
    run_rows: list[dict],
    summary: dict,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "command.txt").write_text(command + "\n", encoding="utf-8")
    _dump_json(run_dir / "git.json", git_info.as_dict())
    _dump_json(run_dir / "hardware.json", hardware)
    _dump_json(run_dir / "corpus_manifest.json", corpus_manifest)
    _dump_jsonl(run_dir / "samples.jsonl", sample_rows)
    _dump_jsonl(run_dir / "runs.jsonl", run_rows)
    _dump_json(run_dir / "summary.json", summary)


def _git(worktree: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(worktree), *args],
        check=False,
        capture_output=True,
        text=True,
    )


def _dump_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _dump_jsonl(path: Path, rows: list[dict]) -> None:
    lines = [
        json.dumps(row, ensure_ascii=True, sort_keys=True, allow_nan=False) for row in rows
    ]
    text = ("\n".join(lines) + "\n") if lines else ""
    path.write_text(text, encoding="utf-8")
