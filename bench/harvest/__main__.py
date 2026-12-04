"""Entry point: python3 -m bench.harvest --out bench/harvest/artifacts."""

from __future__ import annotations

import sys
from pathlib import Path

from bench.harvest.runner import HarvestError, run_harvest


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv if argv is None else argv)
    if len(args) != 3 or args[1] != "--out":
        return 2
    out = Path(args[2])
    if not out.as_posix() or out.as_posix().startswith("-"):
        return 2
    try:
        return run_harvest(out, args)
    except HarvestError:
        return 1
    except Exception:
        return 1


if __name__ == "__main__":
    sys.exit(main())
