"""Replay D8 painting on saved cleaned meshes at several sampler step counts (plan §3, test tier T3).

Each saved run must hold its D3 ``candidate.blend`` and the D8 ``effective_asset_spec.json`` it was painted with. For
every run and step count this repaints from scratch with the same checkpoint, seed and denoise, and records the wall
time, whether the paint gate passed, the measured paint change, and the review board, so the boards can be compared
by eye before any default changes.

    python scripts/replay_d8.py --runs RUN_DIR [RUN_DIR ...] --steps 28 16 10 --out OUT \\
        --blender PATH/blender.exe --checkpoint sd_xl_base_1.0.safetensors
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _latest(run: Path, pattern: str) -> Path:
    found = sorted(run.glob(pattern))
    if not found:
        raise FileNotFoundError(f"{run}: nothing matches {pattern}")
    return found[-1]


def replay(run: Path, steps: int, out: Path, args: argparse.Namespace) -> dict:
    master = _latest(run, "D3_cleanup/iteration-*/blender/candidate.blend")
    spec = _latest(run, "D8_surface/iteration-*/effective_asset_spec.json")
    target = out / run.name / f"steps-{steps:02d}"
    command = [
        sys.executable, str(REPO / "resources" / "adapters" / "bake_surface.py"),
        "--master", str(master), "--asset-spec", str(spec), "--output-directory", str(target),
        "--blender", str(args.blender), "--repo-root", str(REPO / "resources"), "--comfy-url", args.comfy_url,
        "--checkpoint", args.checkpoint, "--denoise", str(args.denoise), "--steps", str(steps), "--force",
    ]
    started = time.perf_counter()
    completed = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    seconds = time.perf_counter() - started
    validation = target / "surface_validation.json"
    report = json.loads(validation.read_text(encoding="utf-8")) if validation.is_file() else {}
    return {
        "run": run.name, "steps": steps, "seconds": round(seconds, 1), "returncode": completed.returncode,
        "gate_passed": report.get("automatic_gate_passed"),
        "paint_delta": (report.get("image_metrics") or {}).get("mean_absolute_paint_delta"),
        "failures": report.get("hard_failures"),
        "board": report.get("review_board"),
        "error": completed.stderr[-600:] if completed.returncode else "",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--steps", type=int, nargs="+", default=[28, 16, 10])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--blender", type=Path, required=True)
    parser.add_argument("--checkpoint", default="sd_xl_base_1.0.safetensors")
    parser.add_argument("--comfy-url", default="http://127.0.0.1:8188")
    parser.add_argument("--denoise", type=float, default=0.8)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    for run in args.runs:
        for steps in args.steps:
            row = replay(run, steps, args.out, args)
            results.append(row)
            print(json.dumps(row), flush=True)
            (args.out / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
