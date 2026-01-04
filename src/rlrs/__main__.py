"""Module entrypoint for `python -m rlrs`."""

from __future__ import annotations

import sys


def main() -> int:
    try:
        from rlrs.cli import app
    except Exception:
        print("CLI entrypoint not implemented yet.", file=sys.stderr)
        return 1

    app(prog_name="rlrs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
