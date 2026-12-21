"""A cache whose captions name the side each clip really turns to, and everything else unchanged (21 December).

Curation read a turn from the first and the last pose alone, so a turn past 180 degrees was written with the opposite side: a
200 degree turn to the left said "turning right". Of 4,899 windows whose caption says "turning left" or "turning right", 1,063
named the wrong side, nearly all of them people, and T2 learned from them that the two words mean the same.
``profile_d21.measure`` follows the turn through every frame now; this step corrects a cache made before that:

    python -m forge_motion.turn_sides --cache CACHE --out NEW_CACHE [--device cpu]

Motion files stay where they are. Only the words after "turning" change, in the caption and its other wordings; the side a
person steps to ("to the left") was always read along the path and is right."""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from text2model_forge.articulation.contracts import ArticulationSpec
from text2model_forge.articulation.motion import MotionClip, quat_to_matrix
from text2model_forge.learn.motion_features import features_to_clip

from .mirror import SIDE_WORDS, copy_with_sentences

TURNING = re.compile(r"\b(turning\s+(?:to\s+the\s+)?)(left|right)\b", re.IGNORECASE)
LEAST_DEG = 20.0                  # a smaller net turn has no side worth naming; its caption is left alone
WORDINGS = ("paraphrases", "persona_captions")


def net_turn(spec: ArticulationSpec, clip: MotionClip) -> float:
    """Degrees the hips turn over the clip, followed frame by frame (positive: to the character's left)."""
    root = next(n for n, joint in enumerate(spec.joints) if joint.parent_id is None)
    ahead = quat_to_matrix(clip.rotations[:, clip.joint_ids.index(spec.joints[root].joint_id)]) @ np.array([0.0, -1.0, 0.0])
    heading = np.unwrap(np.arctan2(ahead[:, 0], -ahead[:, 1]))
    return float(np.degrees(heading[-1] - heading[0]))


def said_side(text: str) -> str | None:
    found = TURNING.search(text or "")
    return found.group(2).lower() if found else None


def with_side(text: str, side: str) -> str:
    return TURNING.sub(lambda found: found.group(1) + side, text)


def corrected(clip: dict, turned: float) -> dict | None:
    """The index entry with the measured side, or None when its caption is right, or too small a turn to say."""
    said = said_side(clip["caption"])
    if said is None or abs(turned) < LEAST_DEG:
        return None
    side = "left" if turned > 0 else "right"
    if side == said:
        return None
    assert SIDE_WORDS[said] == side
    return {**clip, "caption": with_side(clip["caption"], side), "turn_side_corrected": round(turned, 1),
            **{key: [with_side(text, side) for text in clip[key]] for key in WORDINGS if clip.get(key)}}


def build(cache: Path, out: Path, *, device: str = "cpu", log=print) -> dict:
    cache, out = Path(cache), Path(out)
    index = json.loads((cache / "index.json").read_text(encoding="utf-8"))
    specs: dict[str, ArticulationSpec] = {}
    clips, read, changed = [], 0, Counter()
    for clip in index["clips"]:
        fixed = None
        if said_side(clip["caption"]):
            key = clip["skeleton"]
            if key not in specs:
                with np.load(cache / index["skeletons"][key]["file"], allow_pickle=False) as data:
                    specs[key] = ArticulationSpec.model_validate_json(str(data["spec_json"]))
            features = np.load(cache / clip["file"]).astype(np.float64)
            fixed = corrected(clip, net_turn(specs[key], features_to_clip(specs[key], features, name=clip["row_id"])))
            read += 1
        if fixed is not None:
            changed[f"{clip['family']} {clip['action']}"] += 1
        clips.append(fixed or clip)
    sentences = {text for clip in clips if "turn_side_corrected" in clip for text in (clip["caption"], *(t for key in WORDINGS for t in clip.get(key) or []))}
    census = {"captions_with_a_turn": read, "corrected": sum(changed.values()), "by_cell": dict(changed.most_common())}
    new = copy_with_sentences(cache, out, index, clips, sentences, {"turn_sides": census}, device=device)
    census["new_sentences"] = new
    log(json.dumps(census))
    return census


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    build(args.cache, args.out, device=args.device)


if __name__ == "__main__":
    main()
