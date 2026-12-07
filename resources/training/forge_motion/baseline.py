"""The UniMate baseline on the frozen exam set (``docs/data-curation-plan.md`` section 11, D5).

    python -m forge_motion.baseline --exam-set ~/t2mf-native/train/exam-set-v1 [--device cpu] [--limit N]

For every rig of ``exam_set.json`` × its family's prompts × the seeds, UniMate generates one clip on the
rig (``resources/adapters/unimate_motion.py``: ``asset`` once per rig, then ``sample``). Each clip is
saved under ``<exam-set>/baseline-unimate/`` and measured with the exam's own rules
(``forge_motion.exam.measure`` and ``passes``, for the actions those rules cover). The result,
``baseline-unimate/baseline.json``, is what M4's gate compares T2 against ("action checks pass at least
as often as UniMate").

The clips are research-only (UniMate's checkpoint is CC BY-NC 4.0). They are a yardstick, never
training data: their files are listed in ``excluded_hashes`` so no dataset can absorb them.

``exam_set.json`` (written by the D5 step)::

    {"version": "exam-set-v1", "seeds": [1, 2, 3],
     "rigs": [{"id": "warrior", "family": "humanoid", "file": "rigs/warrior.json", "sha256": "..."}, ...],
     "prompts": {"humanoid": {"walk_forward": "A person walks forward.", ...}, "quadruped": {...}},
     "excluded_hashes": ["...", ...]}

Rig files are ``ArticulationSpec`` JSON. A rig whose file hash does not match is refused, never used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from text2model_forge.articulation.contracts import ArticulationSpec
from text2model_forge.articulation.motion import MotionClip

from .exam_rules import score
from .manifest import data_root

ADAPTER = Path(__file__).resolve().parents[2] / "adapters" / "unimate_motion.py"
LICENCE = "CC-BY-NC-4.0 (UniMate checkpoint): research only, evaluation baseline, never training data"


@dataclass(frozen=True)
class Pair:
    rig: str
    family: str
    action: str
    prompt: str
    seed: int

    @property
    def stem(self) -> str:
        return f"{self.rig}_{self.action}_s{self.seed}"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_exam_set(folder: Path) -> tuple[dict, dict[str, Path], list[str]]:
    """The exam set, its verified rig files by id, and the ids refused for a hash mismatch."""
    exam = json.loads((folder / "exam_set.json").read_text(encoding="utf-8"))
    rigs, refused = {}, []
    for rig in exam.get("rigs", []):
        path = folder / rig["file"]
        if not path.is_file() or _sha256(path) != rig.get("sha256"):
            refused.append(rig["id"])
            continue
        rigs[rig["id"]] = path
    return exam, rigs, refused


def plan_pairs(exam: dict, rigs: dict[str, Path]) -> list[Pair]:
    pairs = []
    for rig in exam.get("rigs", []):
        if rig["id"] not in rigs:
            continue
        for action, prompt in sorted(exam.get("prompts", {}).get(rig["family"], {}).items()):
            for seed in exam.get("seeds", [1, 2, 3]):
                pairs.append(Pair(rig=rig["id"], family=rig["family"], action=action, prompt=prompt, seed=int(seed)))
    return pairs


Sampler = Callable[[Pair, Path, Path], Path]
"""``sampler(pair, rig_spec_json, out_clip_npz) -> the clip path written``."""


def unimate_sampler(*, unimate: Path, exp_dir: Path, device: str = "cpu", cfg: float = 3.0, work: Path,
                    python: str = sys.executable) -> Sampler:
    """A sampler that runs the UniMate adapter (one asset per rig, one sampling call per pair)."""
    assets: dict[str, Path] = {}

    def run(arguments: list[str]) -> None:
        command = [python, str(ADAPTER), "--unimate", str(unimate), *arguments]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise RuntimeError(f"unimate_motion {arguments[0]} failed:\n{result.stderr[-3000:]}")

    def sample(pair: Pair, spec_json: Path, out: Path) -> Path:
        if pair.rig not in assets:
            name = pair.rig.replace("-", "_")  # UniMate refuses object types containing "-"
            asset = work / "assets" / name
            if not (asset / "cond.npy").exists():
                run(["asset", "--spec", str(spec_json), "--out", str(asset), "--name", name])
            assets[pair.rig] = asset
        out.parent.mkdir(parents=True, exist_ok=True)
        run(["sample", "--asset", str(assets[pair.rig]), "--exp-dir", str(exp_dir), "--prompt", pair.prompt,
             "--out", str(out), "--device", device, "--seed", str(pair.seed), "--cfg", str(cfg)])
        return out

    return sample


def run_baseline(folder: Path, sampler: Sampler, *, limit: int | None = None, log=print) -> dict:
    """Generate, measure and record every pair; resumes by skipping clips already on disk."""
    exam, rigs, refused = load_exam_set(folder)
    out = folder / "baseline-unimate"
    out.mkdir(parents=True, exist_ok=True)
    pairs = plan_pairs(exam, rigs)[:limit] if limit else plan_pairs(exam, rigs)
    rows, started = [], time.monotonic()
    for number, pair in enumerate(pairs, 1):
        clip_path = out / pair.rig / f"{pair.stem}.npz"
        if not clip_path.exists():
            clip_path.parent.mkdir(parents=True, exist_ok=True)
            sampler(pair, rigs[pair.rig], clip_path)
        spec = ArticulationSpec.model_validate_json(rigs[pair.rig].read_text(encoding="utf-8"))
        row = {"rig": pair.rig, "family": pair.family, "action": pair.action, "prompt": pair.prompt,
               "seed": pair.seed, "clip": clip_path.relative_to(folder).as_posix(), "sha256": _sha256(clip_path)}
        # Every family through the exam's rules (exam_rules.score): M1's for human locomotion, D2.1's where one
        # exists, otherwise unruled (pass None, the owner's look decides, with the D6 judge's check as information).
        verdict = score(spec, pair.family, pair.action, MotionClip.load(clip_path))
        row.update({"measured": verdict["pass"] is not None, "pass": verdict["pass"], "rule": verdict["rule"],
                    **verdict["numbers"], **({"d6_action_check": verdict["d6_action_check"]} if "d6_action_check" in verdict else {})})
        rows.append(row)
        log(f"[{number}/{len(pairs)}] {pair.stem}: " + ("not measured" if row["pass"] is None
                                                         else "pass" if row["pass"] else "fail"))
    rates: dict[str, dict[str, list[int]]] = {}
    for row in rows:
        if row["measured"]:
            cell = rates.setdefault(row["rig"], {}).setdefault(row["action"], [0, 0])
            cell[0] += int(row["pass"])
            cell[1] += 1
    result = {"exam_set": exam.get("version"), "licence": LICENCE, "refused_rigs": refused,
              "pairs": len(pairs), "pass_counts": rates, "seconds": round(time.monotonic() - started, 1),
              "clip_hashes": sorted(row["sha256"] for row in rows), "samples": rows}
    (out / "baseline.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    root = data_root()
    parser = argparse.ArgumentParser(prog="python -m forge_motion.baseline", description=__doc__.splitlines()[0])
    parser.add_argument("--exam-set", type=Path, default=root / "train" / "exam-set-v1")
    parser.add_argument("--unimate", type=Path, default=root / "providers" / "UniMate")
    parser.add_argument("--exp-dir", type=Path, default=root / "data" / "unimate-ckpt" / "unimate_uniml3d_f60_v3")
    parser.add_argument("--device", default="cpu", help="cpu (default) or cuda; check free GPU memory first")
    parser.add_argument("--cfg", type=float, default=3.0)
    parser.add_argument("--limit", type=int, help="only the first N pairs (smoke run)")
    args = parser.parse_args(argv)
    sampler = unimate_sampler(unimate=args.unimate, exp_dir=args.exp_dir, device=args.device, cfg=args.cfg,
                              work=args.exam_set / "baseline-unimate" / "_work")
    result = run_baseline(args.exam_set, sampler, limit=args.limit)
    print(json.dumps({k: v for k, v in result.items() if k not in ("samples", "clip_hashes")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
