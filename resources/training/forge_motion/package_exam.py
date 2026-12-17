"""The motion exam package (plan W5): the frozen exam's skeletons, its known sentences and the development set of new
sentences, which rule judges each case, and the baselines scored so far. The 50 reserved sentences stay out: they are
scored once, on a release candidate.

    python -m forge_motion.package_exam --out <new folder> [--baseline NAME=RESULT.json ...]

A model is scored by writing its clips as ``clips/<rig>/<rig>_<action>_<seed>.npz`` (``MotionClip.save``) and running
``python -m forge_motion.exam_rules`` from Text2Model Forge on the package folder (``score.py`` here says how)."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from text2model_forge.articulation.contracts import ArticulationSpec
from text2model_forge.articulation.motion import MotionClip

from .baseline import load_exam_set
from .exam_rules import score
from .manifest import data_root
from .package_dataset import private_text

SCORE = '''"""Score a model's clips on this exam with Text2Model Forge's rules (pip install it from the commit in exam_set.json).

    python score.py CLIPS_FOLDER        # clips as CLIPS_FOLDER/<rig>/<rig>_<action>_<seed>.npz (MotionClip.save)

A case passes when two of its three tries pass their rule."""
import json, sys
from pathlib import Path
from forge_motion.exam_rules import run_exam_set

result = run_exam_set(Path(__file__).resolve().parent, Path(sys.argv[1]))
cases = [cell for rig in result["counts"].values() for cell in rig.values() if cell["scored"]]
print(json.dumps({"cases": len(cases), "passed": sum(3 * cell["pass"] >= 2 * cell["scored"] for cell in cases)}))
'''


def rules_used(exam: dict, rigs: dict[str, Path]) -> dict[str, str | None]:
    """Which rule judges each body and action, as ``exam_rules.score`` picks it (on the rig's rest pose; the choice does not
    depend on the motion)."""
    out = {}
    for rig in exam["rigs"]:
        spec = ArticulationSpec.model_validate_json(rigs[rig["id"]].read_text(encoding="utf-8"))
        rest = MotionClip.rest(spec)
        still = MotionClip(fps=30.0, joint_ids=rest.joint_ids, rotations=np.repeat(rest.rotations, 30, axis=0),
                           root_translation=np.zeros((30, 3)))
        for action in sorted(exam["prompts"][rig["family"]]):
            out.setdefault(f"{rig['family']}/{action}", score(spec, rig["family"], action, still)["rule"])
    return out


def build(out: Path, *, baselines: dict[str, Path] | None = None, commit: str = "") -> dict:
    if out.exists():
        raise SystemExit(f"{out} exists; name a new folder")
    train = data_root() / "train"
    exam, rigs, refused = load_exam_set(train / "exam-set-v1")
    if refused:
        raise ValueError(f"frozen rigs changed: {refused}")
    wording = json.loads((train / "exam-wording-v1/wording.json").read_text(encoding="utf-8"))
    (out / "rigs").mkdir(parents=True)
    for rig in exam["rigs"]:
        shutil.copyfile(rigs[rig["id"]], out / rig["file"])
    package = {"version": exam["version"], "seeds": exam["seeds"], "rigs": exam["rigs"], "prompts": exam["prompts"],
               "new_sentences": {"version": wording["version"], "dev": wording["dev"]}, "rules": rules_used(exam, rigs),
               "forge_commit": commit}
    (out / "exam_set.json").write_text(json.dumps(package, indent=1), encoding="utf-8")
    (out / "score.py").write_text(SCORE, encoding="utf-8")
    if baselines:
        (out / "baselines").mkdir()
        for name, path in baselines.items():
            shutil.copyfile(path, out / "baselines" / f"{name}.json")
    files = sorted(p for p in out.rglob("*") if p.is_file())
    for path in files:
        found = private_text(path)
        if found:
            raise ValueError(f"{path.relative_to(out)} holds a private path ({found})")
    manifest = {p.relative_to(out).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    cases = sum(len(exam["prompts"][r["family"]]) for r in exam["rigs"])
    new = sum(len(v) for family in wording["dev"].values() for v in family.values())
    return {"rigs": len(exam["rigs"]), "cases": cases, "new_sentences": new, "files": len(manifest)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline", action="append", default=[], help="NAME=RESULT.json")
    parser.add_argument("--commit", default="", help="the Text2Model Forge commit whose rules score this exam")
    args = parser.parse_args()
    print(json.dumps(build(args.out, baselines=dict(item.split("=", 1) for item in args.baseline), commit=args.commit)))


if __name__ == "__main__":
    main()
