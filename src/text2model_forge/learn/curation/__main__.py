"""``python -m text2model_forge.learn.curation --run DIR [--sources DIR] <step> [step args]``."""
from __future__ import annotations

import argparse
import importlib
import sys

from . import STEPS, configure


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        prog="python -m text2model_forge.learn.curation",
        description="Run one data-curation step on one run directory (docs/data-curation-plan.md).",
        # No prefix matching: the convert step has its own --source, which must not read as --sources.
        allow_abbrev=False,
    )
    parser.add_argument("--run", required=True, help="the dataset's run directory")
    parser.add_argument("--sources", help="the run whose sources/ holds the downloads (default: --run)")
    parser.add_argument("step", choices=STEPS)
    args, rest = parser.parse_known_args(argv)
    configure(args.run, args.sources)
    result = importlib.import_module(f"{__package__}.{args.step}").main(rest)
    return int(result or 0)


if __name__ == "__main__":
    raise SystemExit(main())
