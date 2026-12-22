"""Run the tests side by side, all of them or only those a change can reach.

    python scripts/run_tests.py               every test, spread over several processes
    python scripts/run_tests.py --changed     tests that load a file changed since the last commit
    python scripts/run_tests.py --changed main

`--changed` is for the minutes in which you work on something. It follows imports, so it does not see a test that reaches the
change in another way. Run everything before you push. Files are shared out by the time they took in the last run.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ElementTree
from collections import defaultdict
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE, TRAINING, TESTS = ROOT / "src", ROOT / "resources" / "training", ROOT / "tests"
TIMES = ROOT / ".pytest_cache" / "seconds.json"
BUILT_IN = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)


@cache
def _modules() -> dict[str, Path]:
    named = {}
    for root in (SOURCE, TRAINING):
        for path in root.rglob("*.py"):
            named[".".join(path.relative_to(root).with_suffix("").parts).removesuffix(".__init__")] = path
    for path in (*TESTS.glob("*.py"), *(ROOT / "scripts").glob("*.py")):
        named[path.stem] = path
    return named


@cache
def _imports(path: Path) -> tuple[set[Path], set[Path]]:
    """Files this one loads when it is loaded, and files it loads later, inside a function."""
    named = _modules()
    package = next((path.relative_to(root).parent.parts for root in (SOURCE, TRAINING) if root in path.parents), ())
    now, later = set(), set()

    def visit(node, found):
        for child in ast.iter_child_nodes(node):
            names = []
            if isinstance(child, ast.Import):
                names = [alias.name for alias in child.names]
            elif isinstance(child, ast.ImportFrom):
                stem = [*package[:len(package) - child.level + 1]] if child.level else []
                base = ".".join([*stem, *([child.module] if child.module else [])])
                names = [base, *(f"{base}.{alias.name}" for alias in child.names)]
            found.update(named[name] for name in names if name in named)
            visit(child, later if isinstance(child, BUILT_IN) else found)

    visit(ast.parse(path.read_text(encoding="utf-8")), now)
    return now, later


def reached(changed: set[Path]) -> list[Path]:
    """Test files that load a changed file or name it.

    A command loads nearly everything, but only when it is asked to. So what a test imports itself is followed into its functions,
    and everything behind that only as far as it loads at once."""
    links = {path: _imports(path) for path in set(_modules().values())}
    # A picture, a manifest or a script is not imported. A test that uses one has its name in it.
    others = [path.name for path in changed if path not in links or path.parent == ROOT / "scripts"]
    found = []
    for test in sorted(TESTS.glob("test_*.py")):
        seen, ahead = {test}, [(near, True) for near in links[test][0] | links[test][1]]
        while ahead:
            path, direct = ahead.pop()
            if path in seen and not direct:
                continue
            seen.add(path)
            ahead += [(near, False) for near in links[path][0] | (links[path][1] if direct else set()) if near not in seen]
        if seen & changed or any(name in test.read_text(encoding="utf-8") for name in others):
            found.append(test)
    return found


def _changed(since: str) -> set[Path]:
    def git(*arguments):
        return subprocess.run(["git", *arguments], cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()

    start = git("merge-base", since, "HEAD")[0]
    return {ROOT / name for name in git("diff", "--name-only", start) + git("ls-files", "--others", "--exclude-standard")}


def shares(files: list[Path], count: int, seconds: dict[str, float]) -> list[list[Path]]:
    """The slowest files first, each to the process that has the least to do."""
    usual = sorted(seconds.values())[len(seconds) // 2] if seconds else 1.0
    out = [(0.0, i, []) for i in range(min(count, len(files)))]
    for path in sorted(files, key=lambda p: -seconds.get(p.name, usual)):
        load, i, share = min(out, key=lambda entry: entry[:2])
        share.append(path)
        out[i] = load + seconds.get(path.name, usual), i, share
    return [share for _, _, share in out]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--changed", nargs="?", const="HEAD", metavar="COMMIT", help="only tests that load what changed since this commit, default the last one")
    parser.add_argument("--processes", type=int, default=max(1, min(8, (os.cpu_count() or 2) // 2)))
    args, passed_on = parser.parse_known_args()
    files = sorted(TESTS.glob("test_*.py"))
    if args.changed:
        files = reached(_changed(args.changed))
        if not files:
            print("no test loads what changed")
            return 0
        print(f"{len(files)} test files: {' '.join(p.stem.removeprefix('test_') for p in files)}", flush=True)
    seconds = json.loads(TIMES.read_text(encoding="utf-8")) if TIMES.is_file() else {}
    room, started = Path(tempfile.mkdtemp(prefix="forge-tests-")), time.monotonic()
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, (str(SOURCE), os.environ.get("PYTHONPATH"))))}
    running = []
    for i, share in enumerate(shares(files, args.processes, seconds)):
        with (room / f"{i}.txt").open("w", encoding="utf-8") as log:
            running.append(subprocess.Popen(
                [sys.executable, "-m", "pytest", *map(str, share), "-q", "-p", "no:cacheprovider", f"--basetemp={room / str(i)}", f"--junitxml={room / f'{i}.xml'}", *passed_on],
                cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT))
    codes, totals, took = [process.wait() for process in running], defaultdict(int), defaultdict(float)
    for i, code in enumerate(codes):
        log = (room / f"{i}.txt").read_text(encoding="utf-8", errors="replace")
        for count, word in re.findall(r"(\d+) (passed|failed|skipped|errors?)\b", log.strip().splitlines()[-1] if log.strip() else ""):
            totals[word.removesuffix("s") if word.startswith("error") else word] += int(count)
        if code not in (0, 5):
            print(log)
        if (room / f"{i}.xml").is_file():
            for case in ElementTree.parse(room / f"{i}.xml").iter("testcase"):
                if file := re.search(r"\btest_\w+", case.get("classname", "")):
                    took[file[0] + ".py"] += float(case.get("time", 0))
    TIMES.parent.mkdir(exist_ok=True)
    TIMES.write_text(json.dumps({**seconds, **{name: round(value, 2) for name, value in took.items()}}, indent=1, sort_keys=True), encoding="utf-8")
    shutil.rmtree(room, ignore_errors=True)
    print(", ".join(f"{count} {word}" for word, count in totals.items()) or "nothing ran", f"in {time.monotonic() - started:.0f} s with {len(codes)} processes")
    return int(any(code not in (0, 5) for code in codes))


if __name__ == "__main__":
    raise SystemExit(main())
