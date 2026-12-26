"""Real recordings for what the motion model does not show.

The model knows the plain actions. Asked for a detail it mostly makes the plain action: the asked detail was in 17% of the clips of its
36 detailed sentences (24 December), "A person claps." in none. A detail is what a recording has for certain, and carrying one onto
another person's body is solved (``manifest.retarget_window``). So a bundle takes a few recordings of every sentence along, all under
licences that allow handing them on, and the director (``direct.candidates``) uses them in two places: where a request asks for a detail,
and where no try of the model comes out without a fault. The result says which recording it is and whose.

``recordings.npz``: the turns of every joint (16 bits a number), the root's path and ``about``, a JSON text with the skeletons and, for each
clip, its sentence, skeleton, credit and licence. ``recordings_build.py`` chooses them.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from text2model_forge.articulation.contracts import ArticulationSpec
from text2model_forge.articulation.motion import MotionClip

FILE = "recordings.npz"
WHOLE = 32767.0


def carried(source: ArticulationSpec, clip: MotionClip, target: ArticulationSpec, action: str) -> MotionClip | None:
    """The recording on another person's body, finished as every clip is, or None where that body cannot take it."""
    from .deliver import finish_for_delivery
    from .manifest import retarget_window

    moved, _ = retarget_window(source, clip, target, by_leg=True)
    return None if moved is None else finish_for_delivery(target, action, moved)


def pack(clips: list[dict], out: Path) -> dict:
    """``clips``: dicts of ``action``, ``sentence``, ``ruled``, ``spec``, ``clip``, ``credit``, ``licence``, ``url`` and ``row`` (the window's name in
    the training data), best first within a sentence."""
    skeletons: dict[str, int] = {}
    about, turns, roots = [], [], []
    for entry in clips:
        spec, clip = entry["spec"], entry["clip"]
        order = [clip.joint_ids.index(joint.joint_id) for joint in spec.joints]
        turns.append(np.round(clip.rotations[:, order] * WHOLE).astype(np.int16).reshape(-1, 4))
        roots.append(clip.root_translation.astype(np.float32))
        about.append({"action": entry["action"], "sentence": entry["sentence"], "ruled": bool(entry["ruled"]), "frames": clip.frames,
                      "fps": clip.fps, "skeleton": skeletons.setdefault(spec.model_dump_json(), len(skeletons)),
                      **{key: entry[key] for key in ("credit", "licence", "url", "row")}})
    np.savez_compressed(out, turns=np.concatenate(turns), roots=np.concatenate(roots),
                        about=np.array(json.dumps({"format": 1, "skeletons": [json.loads(s) for s in skeletons], "clips": about})))
    return {"sentences": len({(c["action"], c["sentence"]) for c in about}), "clips": len(about), "skeletons": len(skeletons)}


class Recordings:
    def __init__(self, path: Path):
        with np.load(path, allow_pickle=False) as data:
            about, self._turns, self._roots = json.loads(str(data["about"])), data["turns"], data["roots"]
        if about.get("format") != 1:
            raise ValueError("Unsupported recordings file")
        self._skeletons: list = about["skeletons"]
        self._by: dict[tuple[str, str], list[dict]] = defaultdict(list)
        turn = root = 0
        for entry in about["clips"]:
            joints = len(self._skeletons[entry["skeleton"]]["joints"])
            self._by[entry["action"], entry["sentence"]].append({**entry, "turn": turn, "root": root, "joints": joints})
            turn, root = turn + entry["frames"] * joints, root + entry["frames"]

    @classmethod
    def beside(cls, folder: Path | None) -> Recordings | None:
        """The recordings of a bundle or a run, or None where it has none."""
        path = Path(folder) / FILE if folder is not None else None
        return cls(path) if path is not None and path.exists() else None

    def sentences(self) -> dict[str, dict[str, float | None]]:
        """Action and sentence, as ``taught.json`` has them: 1 where the action's rule reads the recordings, 0 where it does not."""
        out: dict = defaultdict(dict)
        for (action, sentence), found in self._by.items():
            out[action][sentence] = float(found[0]["ruled"])
        return dict(out)

    def clip(self, entry: dict) -> tuple[ArticulationSpec, MotionClip]:
        spec = self._skeletons[entry["skeleton"]]
        if isinstance(spec, dict):
            spec = self._skeletons[entry["skeleton"]] = ArticulationSpec.model_validate(spec)
        frames, joints = entry["frames"], entry["joints"]
        turns = self._turns[entry["turn"]:entry["turn"] + frames * joints].reshape(frames, joints, 4).astype(np.float64)
        return spec, MotionClip(fps=entry["fps"], joint_ids=[joint.joint_id for joint in spec.joints],
                                rotations=turns / np.linalg.norm(turns, axis=-1, keepdims=True),
                                root_translation=self._roots[entry["root"]:entry["root"] + frames].astype(np.float64),
                                name=entry["sentence"], source="recording", licence=entry["licence"])

    def on(self, spec: ArticulationSpec, action: str, sentence: str, *, seed: int = 1) -> Iterator[tuple[MotionClip, dict]]:
        """The sentence's recordings on this person's body, those that come out whole: carried over, by the action's rule still what
        they are, and without a measured fault. ``seed`` says with which one to begin."""
        from .check import check
        from .exam_rules import score

        found = self._by.get((action, sentence), [])
        start = (seed - 1) % len(found) if found else 0
        for entry in found[start:] + found[:start]:
            try:
                moved = carried(*self.clip(entry), spec, action)
            except (ValueError, KeyError, StopIteration):               # a body without the joints the recording needs
                continue
            if moved is None or (entry["ruled"] and score(spec, "humanoid", action, moved)["pass"] is False) or check(spec, moved, action)["faults"]:
                continue
            yield moved, {"source": "recording", "caption": sentence, "credit": entry["credit"], "licence": entry["licence"], "url": entry["url"],
                          "checked": entry["ruled"], "way_shown": True}
