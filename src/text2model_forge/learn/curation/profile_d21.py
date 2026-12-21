"""D2.1's profile of the window step (``window --profile d2.1``) and its contract check (``verify --profile d2.1``).

Plan: ``docs/data-curation-plan.md`` 8.0a (steps 2-11), 8.2, 8.3, 8.5-8.7. D1.1's profile in :mod:`.window` is
untouched. The step reads the run's converted takes and writes labelled, split windows:

1. **Takes.** ``converted/<source>/*.npz``, plus ``--converted-extra`` folders (8.0a step 1 reuses v2's UniML3D
   and ACCAD takes). Takes that failed the run's D2.1 gate (``gate --profile d2.1``: rest and skeleton checks, ``gate_failures.jsonl``) and
   sources it stopped are left out. Every take
   runs the general checks of step 2.
2. **Family** from the skeleton (:mod:`.anatomy`, rule 1.12). A shape-only family, or one that disagrees with
   UniML3D's category, goes to the review queue.
3. **Action, by reading** (step 4). ``--prepare-reading`` writes ``reading/batch_NNN.jsonl``, 40 takes each, for
   the data AI, which writes ``caption_ai.jsonl``: one ``{"take_id", "action", "secondary", "style",
   "in_place", "confidence"}`` per take. Code accepts the AI's action when it is one of the keyword candidates
   or when its measurement rule (8.3) passes on the take; otherwise the take goes to the review queue. ``other``
   and actions outside the taxonomy are dropped and counted (step 8). Actions without a rule are flagged
   ``visual_required`` (8.3).
4. **Windows** (8.5): 120 frames (``standard``) and 240 (``long``), stride half a window, at most 6 per take and
   length. Each window starts at the origin, facing -Y. A take shorter than 120 frames but at least
   ``MIN_FRAMES`` long is one ``short`` window. Locomotion actions with a rule must pass it per window.
5. **Measured attributes** (8.0, step 5): speed, direction, turn, in place (root range at most 0.075 h), and for
   cyclic actions the cycle period and loop error. ``walk_in_place`` is ``walk_forward`` with ``in_place: true``.
6. **Captions**, words only (step 7), from :func:`.taxonomy.caption`; speed by tercile within the action.
7. **Splits** (step 10): groups are performers or objects; val and test each hold at least 10% of groups or 3;
   every action with 3 or more groups has test rows; one rig per non-humanoid family is held out for test.
8. **Balance** (8.7): no action above 15% of train windows; the cut rows are recorded.

The numbers below come from the plan where it gives them (8.0a, 8.3, 8.5, 8.7). The others are first values for
the reviewer, marked "proposal": the short-take minimum, the walk rule's forward distance, the flight-phase and
take-off heights, the big-group split guard, and the D6 judge's strike and flap speeds reused as rules.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from text2model_forge.articulation.contracts import ArticulationSpec
from text2model_forge.articulation.motion import MotionClip, clip_world, joint_positions

from . import convert as pc
from . import rights as rights_step
from . import archetypes as A
from .benchmarks import is_benchmark_reference
from . import taxonomy as T
from .anatomy import agrees_with_hint, family_from_anatomy
from .gate import GATE_VERSION_D21, THRESHOLDS_D21, _inversion
from .paths import RunPaths

PROFILE = "d2.1"
WINDOWS = {"standard": 120, "long": 240}                  # 8.5
MAX_WINDOWS_PER_TAKE = 6                                  # 8.5
MIN_FRAMES = 30                                           # proposal: shorter takes are dropped, longer ones kept whole
IN_PLACE_RANGE_H = 0.075                                  # 8.0a step 5
RUN_SPEED_H_S = 1.6                                       # 8.3
BACKWARD_DF_H = -0.25                                     # 8.3
FORWARD_DF_H = 0.25                                       # proposal: the walk rule's mirror of 8.3's backward rule
FLIGHT_PHASE_H = 0.02                                     # proposal: both feet this far above their lowest = airborne
STRIKE_SPEED_H_S = 1.5                                    # proposal: the D6 code judge's strike speed
FLAP_H = 0.15                                             # proposal: the D6 code judge's wing-tip stroke
TAKE_OFF_LIFT_H = 0.3                                     # proposal
ROOT_JUMP_H = 0.25                                        # 8.0a step 2
BELOW_GROUND_H, BELOW_GROUND_SHARE = -0.05, 0.05          # 8.0a step 2
BONE_TOLERANCE = 0.01                                     # 8.0a step 2
ACTION_CAP = 0.15                                         # 8.7
SPLIT_SHARE, MIN_SPLIT_GROUPS = 0.10, 3                   # 8.0a step 10
BIG_GROUP_SHARE = 0.10                                    # proposal: a group with more of the windows, and
BIG_GROUP_MEDIANS = 5.0                                   # more than this many median groups, stays in train
LOOP_ACTIONS = {"walk_forward", "run", "jog", "idle", "trot", "gallop", "fly_flap", "slither"}   # 8.0 "Loops"
RULED = {"walk_forward", "walk_backward", "run", "fly_flap", "take_off"} | {
    "attack_strike", "attack_thrust", "punch", "kick", "bite", "strike", "tail_swing", "claw"}
BATCH = 40                                                # 8.0a step 4
# Reviewer rulings of 6 December (data-curation-plan 8.0a item 8):
# Sources with no text to read (ids only: the motion-matching data, SAM) are labelled window by window from
# measurement; the data AI looks at a rendered sample of 20 windows instead of reading them.
MEASURED_SOURCES = {"motion-matching-env", "sam"}
# A reading may say ``measured``: the take changes action, so each window is labelled by measurement (11 December).
MEASURED_READING = "measured"
TURN_DEG_MIN, TURN_RANGE_MAX_H = 90.0, 0.5                # ruled: a turn is at least 90 degrees within 0.5 h of root range
# The idle rule is D1.1's (thresholds v1.1r1, 7A.2), not a new one:
IDLE_RANGE_MAX_H, IDLE_HEADING_MAX_DEG, IDLE_CONTACT_MIN = 0.06, 30.0, 0.90
LIFT_H, LIFT_REARM_H = 0.02, 0.005                        # lift_height_h and its hysteresis
CONTACT_H, CONTACT_SPEED_H_S = 0.02, 0.15
# Reviewer ruling of 6 December, night (8.0a item 9, "Reviewer ruling: measured labels"): which actions a caption-less
# source may give by measurement, and the checks a measured window must pass. A window that fails is dropped with its
# reason (it has no text to read; the 20-window visual sample per action still checks what is kept).
MEASURED_ACTIONS = {"motion-matching-env": {"walk_forward", "run", "turn", "idle"},
                    "sam": {"turn", "idle"},                   # SAM is reactions to sounds: its "walks" are not walks
                    # Reviewer, 11 December: RoboMoCap windows are measured only where the reader marked a walking or
                    # running task ``measured`` (walk, stop, turn, walk on); its manipulation tasks are never measured.
                    "robomocap": {"walk_forward", "run", "turn", "idle"}}
WALK_PACE_H_S = 0.3                                            # a frame walks when its pace along the facing (0.5 s mean) is this
WALK_SHARE_MIN = 0.5                                           # a measured walk walks in at least this share of its frames
IDLE_UPPER_MAX_H = 0.10                                        # a measured idle's hands and head move at most this (facing frame)
TURN_LAST_QUARTER_MAX = 0.6                                    # a measured turn is not a startle: at most this share of it is in the last quarter
# A performer who is a child: the take's caption says "A child" (Adult2Child names them `child013`).
CHILD_PERFORMERS = {"adult2child": re.compile(r"-child\d+$", re.IGNORECASE)}
BANNED = ("mixamo", "truebones")
# 6A ruling, 7 December (labels against text): a source caption that names another gait, an apparatus or terrain is not
# a plain walk or run, and the closed style list has no word for it, so the take is dropped rather than captioned as
# one. 100STYLE is exempt: its own style phrase carries the gait into the caption (8.0a item 9).
NOT_PLAIN_LOCOMOTION = re.compile(r"\b(?:skip(?:s|ping)?|beam|step(?:s|ping)? over|uneven terrain|stairs?|ladder"
                                  r"|march(?:es|ing)?)\b", re.IGNORECASE)
STYLE_PHRASE_SOURCES = {"100style"}
# Reviewer ruling of 6 December, evening (data-curation-plan 8.0a item 9): D2.1's gate keeps only rest and skeleton checks
# per take; what the motion does is judged per window, here, with a recorded reason for every drop.
FROZEN_RANGE_H = 0.005          # no joint moves this far in the window: dead mocap (the stillest real idle moves 0.019 h)
FLOATING_MEDIAN_H = 0.25        # the lowest joint's median height above this: hanging in the air, or on a structure the data lacks
SUNK_MEDIAN_H = -0.10           # ... below this: the body sunk through the ground
SPIKE_SPEED_H_S = 20.0          # any joint faster than this: a fit or capture glitch (the fastest clean motion measured is 10.9)
# Locomotion and idle keep D1.1's inversion thresholds, per window; every other action keeps those frames (they are the motion).
INVERSION_ACTIONS = {name for name, action in T.ACTIONS.items() if action.locomotion} | {"idle", "turn"}
# Human mocap sources: their readers map named human skeletons, so the family is humanoid by source (8.0a item 9). An
# anatomy result that disagrees holds the take in the review queue instead of relabelling it.
HUMAN_SOURCES = {"cmu-mocap", "accad-open-motion", "100style", "aistpp", "adult2child", "motion-matching-env", "sam",
                 "robomocap"}

RUN_ROOT: Path = None  # type: ignore[assignment]


def configure(paths: RunPaths) -> None:
    global RUN_ROOT
    RUN_ROOT = paths.run_root


# --------------------------------------------------------------------------- takes


@dataclass
class Take:
    path: Path
    source_id: str
    take_id: str
    performer_id: str
    rig_id: str
    caption: str
    provenance: dict[str, Any]
    spec: ArticulationSpec
    clip: MotionClip
    h: float
    positions: np.ndarray = field(repr=False)

    def release(self) -> "Take":
        """Drop the take's motion arrays and keep what rows need (spec, ids, caption, fps, joint ids). The run keeps
        thousands of takes: RoboMoCap's hours-long takes held 42 GB until the GPU guard stopped a run (11 December).
        ``load_take(self.path)`` gives the arrays back."""
        self.clip = MotionClip(fps=self.clip.fps, joint_ids=list(self.clip.joint_ids),
                               rotations=np.zeros((0, len(self.clip.joint_ids), 4)), root_translation=np.zeros((0, 3)),
                               name=self.clip.name)
        self.positions = np.zeros(0)
        return self


def load_take(path: Path) -> Take:
    with np.load(path, allow_pickle=False) as data:
        spec = ArticulationSpec.model_validate_json(str(data["spec_json"]))
        clip = MotionClip(fps=float(data["fps"]), joint_ids=[str(j) for j in data["joint_ids"]],
                          rotations=data["rotations"].astype(np.float64),
                          root_translation=data["root_translation"].astype(np.float64), name=str(data["take_id"]))
        provenance = json.loads(str(data["provenance"])) if "provenance" in data else {}
        take = Take(path, str(data["source_id"]), str(data["take_id"]), str(data["performer_id"]), str(data["rig_id"]),
                    str(data["caption_original"]), provenance, spec, clip, float(data["rest_height"]) or 1.0,
                    np.zeros(0))
    take.positions = joint_positions(clip_world(spec, clip))
    return take


def general_checks(take: Take) -> list[str]:
    """8.0a step 2's checks for every family: finite, bones constant, no root jump, not under the ground."""
    p = take.positions / take.h
    problems = []
    if not np.isfinite(p).all():
        return ["non_finite"]
    index = {j.joint_id: n for n, j in enumerate(take.spec.joints)}
    for joint in take.spec.joints:
        if joint.parent_id is None:
            continue
        length = np.linalg.norm(p[:, index[joint.joint_id]] - p[:, index[joint.parent_id]], axis=1)
        if length.mean() > 1e-6 and np.ptp(length) > BONE_TOLERANCE * length.mean():
            problems.append(f"bone_length:{joint.joint_id}")
            break
    root = index[next(j.joint_id for j in take.spec.joints if j.parent_id is None)]
    if len(p) > 1 and np.linalg.norm(np.diff(p[:, root], axis=0), axis=1).max() > ROOT_JUMP_H:
        problems.append("root_jump")
    if (p[..., 2].min(axis=1) < BELOW_GROUND_H).mean() > BELOW_GROUND_SHARE:
        problems.append("below_ground")
    return problems


# --------------------------------------------------------------------------- measuring


def _match(spec: ArticulationSpec, pattern: str) -> list[int]:
    regex = re.compile(pattern)
    return [n for n, j in enumerate(spec.joints) if regex.search(f"{j.semantic or ''} {j.joint_id}".lower())]


def _feet(spec: ArticulationSpec) -> list[int]:
    return _match(spec, r"(?:^|\s)(?:foot_[lr]|front_foot_[lr]|back_foot_[lr])\b")


def _facing(spec: ArticulationSpec, positions: np.ndarray) -> np.ndarray:
    """Unit facing in XY at each frame: from the thighs for humanoids (left minus right, turned), else head - root."""
    sem = {j.semantic: n for n, j in enumerate(spec.joints) if j.semantic}
    if "thigh_l" in sem and "thigh_r" in sem:
        left = positions[:, sem["thigh_l"], :2] - positions[:, sem["thigh_r"], :2]
        facing = np.stack([left[:, 1], -left[:, 0]], axis=1)       # left +X -> facing -Y
    else:
        head = _match(spec, r"head")
        root = next(n for n, j in enumerate(spec.joints) if j.parent_id is None)
        facing = positions[:, head[0], :2] - positions[:, root, :2] if head else np.tile([0.0, -1.0], (len(positions), 1))
    return facing / np.maximum(np.linalg.norm(facing, axis=1, keepdims=True), 1e-9)


def subject_for(take: "Take", family: str) -> str | None:
    """The caption's subject where it is not the family's: "A child" for a child performer's human takes."""
    pattern = CHILD_PERFORMERS.get(take.source_id)
    return T.CHILD_SUBJECT if family == "humanoid" and pattern and pattern.search(take.performer_id) else None


def _lift_events(height: np.ndarray) -> int:
    events, armed = 0, True
    for value in height:
        if armed and value > LIFT_H:
            events, armed = events + 1, False
        elif not armed and value < LIFT_REARM_H:
            armed = True
    return events


def _is_idle(spec: ArticulationSpec, positions: np.ndarray, h: float, fps: float, m: dict[str, Any]) -> bool:
    """D1.1's idle rule on a window: little root range and heading change, no foot lifts, both feet planted."""
    feet = _feet(spec)
    if len(feet) < 2 or len(positions) < 3:
        return False
    if m["root_range_h"] > IDLE_RANGE_MAX_H or abs(m["turn_deg"]) > IDLE_HEADING_MAX_DEG:
        return False
    p = positions / h
    height = p[:, feet, 2] - np.percentile(p[:, feet, 2], 5, axis=0)
    if any(_lift_events(height[:, k]) for k in range(height.shape[1])):
        return False
    speed = np.linalg.norm(np.diff(p[:, feet, :2], axis=0), axis=-1) * fps
    planted = (height[1:] < CONTACT_H) & (speed < CONTACT_SPEED_H_S)
    return float(planted.all(axis=1).mean()) >= IDLE_CONTACT_MIN


def measured_action(spec: ArticulationSpec, positions: np.ndarray, h: float, fps: float, m: dict[str, Any]) -> str | None:
    """A window's action from measurement alone, or None (reviewer, 6 December, 8.0a item 8).

    run and walk_forward are 8.3's rules; turn is a heading change of at least 90 degrees within 0.5 h of root
    range; idle is D1.1's idle rule. Run is tried first (it needs a flight phase), then walk, turn and idle."""
    if rule_passes("run", m) and m["d_f_h"] >= FORWARD_DF_H:
        return "run"
    if not m["in_place"] and rule_passes("walk_forward", m):
        return "walk_forward"
    if abs(m["turn_deg"]) >= TURN_DEG_MIN and m["root_range_h"] <= TURN_RANGE_MAX_H:
        return "turn"
    if _is_idle(spec, positions, h, fps, m):
        return "idle"
    return None


def upper_body_excursion_h(spec: ArticulationSpec, positions: np.ndarray, h: float) -> float | None:
    """Upper-body motion relative to the root, measured in the actor's facing frame."""
    upper = _match(spec, r"(?:^|\s)(?:hand_[lr]|forearm_[lr]|head)\b")
    if not upper:
        return None
    root = next(n for n, joint in enumerate(spec.joints) if joint.parent_id is None)
    relative = (positions[:, upper] - positions[:, [root]]) / h
    forward = _facing(spec, positions)
    left = np.column_stack((-forward[:, 1], forward[:, 0]))
    xy = relative[..., :2]
    local = np.stack(((xy * left[:, None]).sum(axis=-1), (xy * forward[:, None]).sum(axis=-1), relative[..., 2]), axis=-1)
    low, high = np.percentile(local, [5, 95], axis=0)
    return float(np.linalg.norm(high - low, axis=-1).max())


def walking_share(spec: ArticulationSpec, positions: np.ndarray, h: float, fps: float) -> float:
    """The share of a window's frames in which the body walks: its pace along its own facing, averaged over 0.5 s,
    is at least ``WALK_PACE_H_S`` (body heights a second). A step and a stop, a duck or a flail has a low share."""
    root = next(n for n, joint in enumerate(spec.joints) if joint.parent_id is None)
    xy = positions[:, root, :2] / h
    if len(xy) < 2:
        return 0.0
    pace = (np.diff(xy, axis=0) * _facing(spec, positions)[:-1]).sum(axis=1) * fps
    width = max(1, int(0.5 * fps))
    smooth = np.convolve(pace, np.ones(width) / width, mode="same")
    return float((smooth >= WALK_PACE_H_S).mean())


def turn_last_quarter_share(spec: ArticulationSpec, positions: np.ndarray) -> float:
    """The share of a window's heading change that falls in its last quarter (a startle spins at the very end)."""
    facing = _facing(spec, positions)
    heading = np.degrees(np.unwrap(np.arctan2(facing[:, 1], facing[:, 0])))
    total = heading[-1] - heading[0]
    if abs(total) < 1e-6:
        return 0.0
    return float((heading[-1] - heading[len(heading) * 3 // 4]) / total)


def measured_window_defect(source_id: str, action: str, spec: ArticulationSpec, positions: np.ndarray, h: float,
                           fps: float) -> str | None:
    """Why a window measured as ``action`` in a caption-less source is dropped, or None (reviewer, 8.0a item 9).

    The reason carries its numbers in parentheses, so a summary groups the drops by what the rule says."""
    if action not in MEASURED_ACTIONS.get(source_id, set()):
        name = "walk" if action == "walk_forward" else action
        return f"measured {name} not used for a reaction source ({source_id}, 8.0a item 9)"
    if action == "walk_forward":
        share = walking_share(spec, positions, h, fps)
        if share < WALK_SHARE_MIN:
            return f"measured walk is not sustained (walking {share:.0%} of the window, at least {WALK_SHARE_MIN:.0%})"
    elif action == "idle":
        upper = upper_body_excursion_h(spec, positions, h)
        if upper is None:
            return "measured idle has no upper-body joints to check"
        if upper > IDLE_UPPER_MAX_H:
            return f"measured idle has upper-body movement ({upper:.2f} h, at most {IDLE_UPPER_MAX_H:.2f} h)"
    elif action == "turn":
        late = turn_last_quarter_share(spec, positions)
        if late > TURN_LAST_QUARTER_MAX:
            return f"measured turn happens in the last quarter of the window ({late:.0%}, at most {TURN_LAST_QUARTER_MAX:.0%})"
    return None


def _cycle(positions: np.ndarray, root: int, h: float, fps: float) -> tuple[int | None, float | None]:
    """The best period (frames) of the root-relative pose by autocorrelation, and the loop error at it (h)."""
    pose = (positions - positions[:, [root]]) / h
    flat = pose.reshape(len(pose), -1)
    flat = flat - flat.mean(axis=0)
    lags = range(int(0.25 * fps), min(len(flat) // 2, int(3 * fps)) + 1)
    best, best_score = None, -1.0
    for lag in lags:
        a, b = flat[:-lag], flat[lag:]
        score = float((a * b).sum() / max(np.sqrt((a * a).sum() * (b * b).sum()), 1e-12))
        if score > best_score:
            best, best_score = lag, score
    if best is None or best_score < 0.5:
        return None, None
    error = np.linalg.norm(pose[:-best] - pose[best:], axis=2).mean(axis=1)
    return best, float(error.min())


def measure(spec: ArticulationSpec, positions: np.ndarray, h: float, fps: float) -> dict[str, Any]:
    """A window's (or take's) attributes, in body heights and seconds, relative to its first frame's facing."""
    root = next(n for n, j in enumerate(spec.joints) if j.parent_id is None)
    p = positions / h
    xy = p[:, root, :2]
    facing0 = _facing(spec, positions[:1])[0]
    side0 = np.array([-facing0[1], facing0[0]])                       # the body's left
    move = xy[-1] - xy[0]
    facing = _facing(spec, positions)
    seconds = max((len(p) - 1) / fps, 1e-9)
    steps = np.linalg.norm(np.diff(xy, axis=0), axis=1) if len(p) > 1 else np.zeros(1)
    # Followed through every frame: from the first and last pose alone, 200 degrees to the left reads as 160 to the right, and
    # 1,063 of 4,899 captions named the wrong side of a turn (21 December).
    heading = np.unwrap(np.arctan2(facing[:, 1], facing[:, 0]))
    turn = float(np.degrees(heading[-1] - heading[0]))
    # Progress along the body's own facing at each frame: a walk that curves is still a walk forward (8.3's d_f,
    # measured on D1's 2 s windows as a straight displacement, undercounts curving 4-8 s windows).
    delta = np.diff(xy, axis=0) if len(xy) > 1 else np.zeros((1, 2))
    lefts = np.stack([-facing[:-1, 1], facing[:-1, 0]], axis=1) if len(xy) > 1 else np.zeros((1, 2))
    d_f = float((delta * facing[:-1]).sum()) if len(xy) > 1 else 0.0
    d_side = float((delta * lefts).sum()) if len(xy) > 1 else 0.0
    direction = ""
    if max(abs(d_f), abs(d_side)) >= FORWARD_DF_H:
        direction = ("forward" if d_f > 0 else "backward") if abs(d_f) >= abs(d_side) else ("to the left" if d_side > 0 else "to the right")
    feet = _feet(spec)
    airborne = False
    if len(feet) >= 2:
        heights = p[:, feet, 2] - p[:, feet, 2].min(axis=0)
        up = (heights > FLIGHT_PHASE_H).all(axis=1)
        airborne = bool((up[1:] & up[:-1]).any())
    ends = _match(spec, r"hand|foot|head|jaw|tail|paw")
    end_speed = float((np.linalg.norm(np.diff(p[:, ends], axis=0), axis=2) * fps).max()) if ends and len(p) > 1 else 0.0
    wings = _match(spec, r"wing")
    stroke = float(np.ptp(p[:, wings, 2] - p[:, [root], 2], axis=0).max()) if wings else 0.0
    out = {"speed_h_s": float(steps.sum() / seconds), "d_f_h": d_f, "d_side_h": d_side, "direction": direction,
           "net_d_f_h": float(move @ facing0), "net_d_side_h": float(move @ side0),
           "turn_deg": turn, "root_range_h": float(np.ptp(xy, axis=0).max()) if len(xy) else 0.0,
           "flight_phase": airborne, "end_speed_h_s": end_speed, "wing_stroke_h": stroke,
           "root_lift_h": float(p[-1, root, 2] - p[0, root, 2])}
    out["in_place"] = out["root_range_h"] <= IN_PLACE_RANGE_H
    return out


def rule_passes(action: str, m: dict[str, Any]) -> bool | None:
    """8.3's measurement rule for ``action`` on measured attributes, or None when the action has no rule."""
    if action == "walk_forward":
        return (m["d_f_h"] >= FORWARD_DF_H or m["in_place"]) and m["speed_h_s"] <= RUN_SPEED_H_S
    if action == "walk_backward":
        return m["d_f_h"] <= BACKWARD_DF_H
    if action == "run":
        return (m["speed_h_s"] > RUN_SPEED_H_S or m["in_place"]) and m["flight_phase"]
    if action == "fly_flap":
        return m["wing_stroke_h"] >= FLAP_H
    if action == "take_off":
        return m["wing_stroke_h"] >= FLAP_H and m["root_lift_h"] >= TAKE_OFF_LIFT_H
    if action in RULED:
        return m["end_speed_h_s"] >= STRIKE_SPEED_H_S
    return None


# --------------------------------------------------------------------------- reading (caption_ai)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.exists() else []


def prepare_reading(takes: list[Take], families: dict[str, str]) -> int:
    """reading/batch_NNN.jsonl for the data AI (8.0a step 4), and reading/INSTRUCTIONS.md."""
    folder = RUN_ROOT / "reading"
    folder.mkdir(parents=True, exist_ok=True)
    done = {row["take_id"] for row in _read_jsonl(RUN_ROOT / "caption_ai.jsonl")}
    todo = [t for t in takes if t.take_id not in done and t.source_id not in MEASURED_SOURCES]
    for n in range(0, len(todo), BATCH):
        with (folder / f"batch_{n // BATCH:04d}.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
            for take in todo[n:n + BATCH]:
                family = families[take.take_id]
                stream.write(json.dumps({"take_id": take.take_id, "source_id": take.source_id, "family": family,
                                         "caption_original": take.caption,
                                         "candidates": T.propose_actions(take.caption, family),
                                         "style_hint": T.detect_style(take.caption, family)}, ensure_ascii=False) + "\n")
    actions = sorted(T.ACTIONS)
    (folder / "INSTRUCTIONS.md").write_text(
        "# Reading the takes (docs/data-curation-plan.md 8.0a step 4)\n\n"
        "Read each line's `caption_original` yourself. The `candidates` are keyword guesses: use them as hints, never "
        "as the answer. For every take append one line to `caption_ai.jsonl` in the run folder:\n\n"
        '```\n{"take_id": "...", "action": "...", "secondary": [], "style": "neutral", "in_place": false, "confidence": 0.9}\n```\n\n'
        f"`action` is one of: {', '.join(actions)}; or `other` when none fits (the take is then dropped and counted).\n\n"
        f"`style` is one of: neutral, {', '.join(T.STYLES)}, or animal:<name> for a person imitating an animal.\n\n"
        "Rules: \"dances ... throwing its arms up\" is dance; \"runs in place\" is run with in_place true; \"flaps its "
        "arms like a bird\" is gesture with style animal:bird; \"walks like a zombie\" is walk_forward with style zombie. "
        "Never invent an action the text does not say.\n", encoding="utf-8")
    return len(todo)


# --------------------------------------------------------------------------- windows


@dataclass
class Row:
    take: Take
    action: str
    secondary: list[str]
    style: str
    family: str
    anatomy: dict[str, Any]
    subset: str
    start: int
    end: int
    clip: MotionClip
    transform: np.ndarray
    measurement: dict[str, Any]
    caption_ai: dict[str, Any]
    visual_required: bool
    review: list[str]
    group_id: str = ""
    split: str = ""
    row_id: str = ""
    caption: str = ""
    array_sha256: str = ""
    persona: list[str] = field(default_factory=list)


TPOSE_LEVEL_H = 0.06            # 6A ruling, 7 December: both hands within this of their shoulder's height ...
TPOSE_SPREAD = 0.92             # ... and the hands this far apart, as a share of the arms' full span: a T-pose
CALIBRATION_GAP_FRAMES = 15     # a T-pose run at a take's end lasts until the pose is gone this long
CALIBRATION_MARGIN_FRAMES = 15  # and the arms coming down (or going up) is skipped too


def tpose_frames(spec: ArticulationSpec, positions: np.ndarray, h: float) -> np.ndarray | None:
    """Per frame, whether both arms are held straight out at shoulder height (a capture's calibration pose). None when
    the rig names no arms. The shoulder is the parent of the lower arm, which every humanoid reader names."""
    sem = {j.semantic: n for n, j in enumerate(spec.joints) if j.semantic}
    index = {j.joint_id: n for n, j in enumerate(spec.joints)}
    if not all(k in sem for k in ("lower_arm_l", "lower_arm_r", "hand_l", "hand_r")):
        return None
    shoulder = [index.get(spec.joints[sem[f"lower_arm_{side}"]].parent_id) for side in "lr"]
    if None in shoulder:
        return None
    sl, sr = positions[:, shoulder[0]], positions[:, shoulder[1]]
    hl, hr = positions[:, sem["hand_l"]], positions[:, sem["hand_r"]]
    level = (np.abs(hl[:, 2] - sl[:, 2]) < TPOSE_LEVEL_H * h) & (np.abs(hr[:, 2] - sr[:, 2]) < TPOSE_LEVEL_H * h)
    span = np.linalg.norm(hl - sl, axis=1) + np.linalg.norm(hr - sr, axis=1) + np.linalg.norm(sl[:, :2] - sr[:, :2], axis=1)
    return level & (np.linalg.norm(hl[:, :2] - hr[:, :2], axis=1) > TPOSE_SPREAD * span)


def _run_end(mask: np.ndarray) -> int:
    """Where a T-pose run that opens ``mask`` ends: the frame after its last T-pose before a gap of the set length."""
    last, gap = -1, 0
    for k, on in enumerate(mask):
        if on:
            last, gap = k, 0
        else:
            gap += 1
            if gap >= CALIBRATION_GAP_FRAMES:
                break
    return last + 1


def calibration_span(spec: ArticulationSpec, positions: np.ndarray, h: float) -> tuple[int, int]:
    """Frames [start, end) of a take outside the calibration T-pose it opens or ends in (6A ruling, 7 December):
    Kinder-Gator takes open in one, and windows cut from their start held it. A T-pose later in a take is motion."""
    frames = len(positions)
    mask = tpose_frames(spec, positions, h)
    if mask is None or not mask.any():
        return 0, frames
    start = _run_end(mask) + CALIBRATION_MARGIN_FRAMES if mask[:3].any() else 0
    end = frames - _run_end(mask[::-1]) - CALIBRATION_MARGIN_FRAMES if mask[-3:].any() else frames
    return (start, end) if end > start else (0, 0)


def _starts(frames: int, length: int) -> list[int]:
    starts = list(range(0, frames - length + 1, length // 2))
    if len(starts) <= MAX_WINDOWS_PER_TAKE:
        return starts
    pick = np.linspace(0, len(starts) - 1, MAX_WINDOWS_PER_TAKE).round().astype(int)
    return [starts[i] for i in pick]


def _turn_root(spec: ArticulationSpec, clip: MotionClip, yaw: np.ndarray) -> MotionClip:
    """``clip`` turned by ``yaw`` about the world Z axis, through the root only; the rig's rest is unchanged.

    Root world = T(root_translation) · bind · delta. Turning the whole motion by Y with the bind kept gives
    delta' = R_b⁻¹ Y R_b delta and root_translation' = Y (root_translation + t_b) - t_b; the children are untouched.
    (Reviewer, 5 December: D1.1's window_yaw_v1 turns the rest with the motion. Training's canonical_root turns
    humanoid rests back, but it finds no thigh pair on a creature, whose windows would keep a turned rest.)
    """
    from text2model_forge.articulation.motion import bind_matrices, matrix_to_quat, quat_multiply

    root = next(n for n, j in enumerate(spec.joints) if j.parent_id is None)
    bind = bind_matrices(spec)[root]
    r_b, t_b = bind[:3, :3], bind[:3, 3]
    turn = matrix_to_quat(r_b.T @ yaw @ r_b)
    rotations = np.array(clip.rotations, dtype=np.float64, copy=True)
    column = clip.joint_ids.index(spec.joints[root].joint_id)
    rotations[:, column] = quat_multiply(np.broadcast_to(turn, (clip.frames, 4)), rotations[:, column])
    root_translation = (np.asarray(clip.root_translation, dtype=np.float64) + t_b) @ yaw.T - t_b
    return MotionClip(fps=clip.fps, joint_ids=list(clip.joint_ids), rotations=rotations,
                      root_translation=root_translation, name=clip.name)


def _window(take: Take, start: int, end: int) -> tuple[MotionClip, np.ndarray]:
    """The take's frames [start, end) turned to face -Y at its first frame, root XY at the origin; rest unchanged."""
    positions = take.positions[start:end]
    facing = _facing(take.spec, positions[:1])[0]
    yaw = pc._yaw_to_forward(facing)
    clip = MotionClip(fps=take.clip.fps, joint_ids=list(take.clip.joint_ids), rotations=take.clip.rotations[start:end],
                      root_translation=take.clip.root_translation[start:end], name=take.take_id)
    clip = _turn_root(take.spec, clip, yaw)
    root = next(n for n, j in enumerate(take.spec.joints) if j.parent_id is None)
    world = joint_positions(clip_world(take.spec, clip))
    shift = world[0, root, :2].copy()
    root_t = clip.root_translation.copy()
    root_t[:, :2] -= shift
    transform = np.eye(4)
    transform[:3, :3] = yaw
    transform[:2, 3] = -shift
    return MotionClip(fps=clip.fps, joint_ids=clip.joint_ids, rotations=clip.rotations, root_translation=root_t,
                      name=clip.name), transform


def _array_hash(clip: MotionClip) -> str:
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(np.round(clip.rotations, 6), dtype=np.float32).tobytes())
    digest.update(np.ascontiguousarray(np.round(clip.root_translation, 6), dtype=np.float32).tobytes())
    return digest.hexdigest()


def window_defect(spec: ArticulationSpec, positions: np.ndarray, h: float, fps: float, action: str) -> str | None:
    """Why a window is not usable motion (8.0a item 9), or None. ``positions`` are the window's world joint positions."""
    p = positions / h
    if len(p) >= 2 and float(np.ptp(p, axis=0).max()) < FROZEN_RANGE_H:
        return f"window is frozen (no joint moves {FROZEN_RANGE_H} h)"
    lowest = float(np.median(p[..., 2].min(axis=1)))
    if lowest > FLOATING_MEDIAN_H:
        return f"window is floating (its lowest joint's median height is {lowest:.2f} h)"
    if lowest < SUNK_MEDIAN_H:
        return f"window is sunk (its lowest joint's median height is {lowest:.2f} h)"
    if len(p) >= 2:
        fastest = float(np.linalg.norm(np.diff(p, axis=0), axis=-1).max()) * fps
        if fastest > SPIKE_SPEED_H_S:
            return f"window has a joint spike ({fastest:.0f} h/s)"
    if action in INVERSION_ACTIONS:
        inversion = _inversion(positions, spec, h)
        if inversion["head_below_hips_fraction"] > THRESHOLDS_D21["max_head_below_hips_fraction"]:
            return f"window is inverted for a {action} (head below the hips in {inversion['head_below_hips_fraction']:.0%} of frames)"
        if inversion["knee_above_hip_fraction"] > THRESHOLDS_D21["max_knee_above_hip_fraction"]:
            return f"window has a knee above its hip for a {action} ({inversion['knee_above_hip_fraction']:.0%} of frames)"
    return None


def windows_of(take: Take, action: str | None, reading: dict[str, Any], family: str, anatomy: dict[str, Any],
               visual_required: bool, review: list[str]) -> tuple[list[Row], list[dict[str, Any]]]:
    """The take's windows. ``action=None`` (a measured source) gives each window its own measured action."""
    rows, dropped = [], []
    first, last = calibration_span(take.spec, take.positions, take.h)     # a calibration T-pose is never a window
    frames = last - first
    spans = [(subset, first + s, first + s + length) for subset, length in WINDOWS.items() for s in _starts(frames, length)]
    if frames < WINDOWS["standard"]:
        spans = [("short", first, last)] if frames >= MIN_FRAMES else []
        if not spans:
            dropped.append({"take_id": take.take_id, "reason": f"shorter than {MIN_FRAMES} frames"
                            + (" outside its calibration T-pose" if (first, last) != (0, take.clip.frames) else "")})
    style = reading.get("style") if reading.get("style") in ({"neutral"} | set(T.STYLES)) or str(
        reading.get("style", "")).startswith("animal:") else T.detect_style(take.caption, family)
    for subset, start, end in spans:
        clip, transform = _window(take, start, end)
        spec_w = take.spec                                          # the rest stays canonical (_turn_root)
        positions = joint_positions(clip_world(spec_w, clip))
        m = measure(spec_w, positions, take.h, clip.fps)
        chosen, window_reading, window_visual = action, reading, visual_required
        if chosen is None:
            chosen = measured_action(spec_w, positions, take.h, clip.fps, m)
            if chosen is None or family not in T.ACTIONS[chosen].tier:
                dropped.append({"take_id": take.take_id, "start": start, "subset": subset,
                                "reason": "window matches no measured rule (8.0a item 8)"})
                continue
            window_reading = {**reading, "action": chosen, "label_source": "measured"}
            window_visual = rule_passes(chosen, m) is None
        defect = window_defect(spec_w, positions, take.h, clip.fps, chosen)
        if defect:
            dropped.append({"take_id": take.take_id, "start": start, "subset": subset, "reason": defect})
            continue
        if T.ACTIONS[chosen].locomotion and chosen in RULED and rule_passes(chosen, m) is False:
            dropped.append({"take_id": take.take_id, "start": start, "subset": subset,
                            "reason": f"window fails the {chosen} rule (8.3)"})
            continue
        if action is None:
            why = measured_window_defect(take.source_id, chosen, spec_w, positions, take.h, clip.fps)
            if why:
                dropped.append({"take_id": take.take_id, "source_id": take.source_id, "start": start, "end": end,
                                "subset": subset, "proposed_action": chosen, "reason": why})
                continue
        if chosen in LOOP_ACTIONS:
            root = next(n for n, j in enumerate(spec_w.joints) if j.parent_id is None)
            m["cycle_period_frames"], m["loop_error_h"] = _cycle(positions, root, take.h, clip.fps)
        rows.append(Row(take, chosen, list(window_reading.get("secondary") or []), style, family, anatomy, subset, start,
                        end, clip, transform, m, window_reading, window_visual, list(review)))
    return rows, dropped


# --------------------------------------------------------------------------- splits and balance


def _rank(seed: int, key: str) -> str:
    return hashlib.sha1(f"{seed}:{key}".encode()).hexdigest()


def assign_splits(rows: list[Row], seed: int = 1729) -> dict[str, str]:
    groups = sorted({row.group_id for row in rows})
    order = sorted(groups, key=lambda g: _rank(seed, g))
    size = Counter(row.group_id for row in rows)
    # One outsized group (100STYLE's single performer) stays in train rather than take a split with it.
    median = float(np.median(list(size.values()))) if size else 0.0
    too_big = {g for g in groups if size[g] > BIG_GROUP_SHARE * len(rows) and size[g] > BIG_GROUP_MEDIANS * median}
    target = max(MIN_SPLIT_GROUPS, math.ceil(SPLIT_SHARE * len(groups)))
    split: dict[str, str] = {}
    by_action: dict[str, set[str]] = defaultdict(set)
    by_family: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        by_action[row.action].add(row.group_id)
        by_family[row.family].add(row.group_id)

    def take(name: str, pool: set[str]) -> None:
        for group in order:
            if group in pool and group not in split and group not in too_big:
                split[group] = name
                return

    for family, pool in sorted(by_family.items()):              # one whole rig per non-humanoid family (8.4)
        if family != "humanoid" and len(pool) >= 2:
            take("test", pool)
    for action, pool in sorted(by_action.items(), key=lambda kv: len(kv[1])):    # every action with 3+ groups
        if len(pool) >= MIN_SPLIT_GROUPS:
            if not any(split.get(g) == "test" for g in pool):
                take("test", pool)
            if not any(split.get(g) == "val" for g in pool):
                take("val", pool)
    for name in ("test", "val"):
        while sum(1 for v in split.values() if v == name) < min(target, len(groups) // 3):
            before = len(split)
            take(name, set(groups))
            if len(split) == before:
                break
    return {group: split.get(group, "train") for group in groups}


def cap_actions(rows: list[Row], seed: int = 1729) -> tuple[list[Row], list[dict[str, Any]]]:
    """8.7: no action above ACTION_CAP of the train windows; the cut train rows are returned for the record."""
    train = [row for row in rows if row.split == "train"]
    counts = Counter(row.action for row in train)
    if len(counts) < math.ceil(1 / ACTION_CAP):     # fewer actions than the cap allows for (a small run): no cap
        return rows, []
    keep = dict(counts)
    for _ in range(20):
        total = sum(keep.values())
        over = {a: n for a, n in keep.items() if n > ACTION_CAP * total}
        if not over:
            break
        rest = total - sum(over.values())
        for action in over:
            keep[action] = max(1, int(ACTION_CAP * rest / (1 - ACTION_CAP * len(over))))
    cut: list[dict[str, Any]] = []
    out = [row for row in rows if row.split != "train"]
    for action, n in counts.items():
        mine = sorted((r for r in train if r.action == action), key=lambda r: _rank(seed, r.row_id))
        out += mine[:keep[action]]
        cut += [{"row_id": r.row_id, "take_id": r.take.take_id, "action": action, "reason": f"action cap {ACTION_CAP:.0%} (8.7)"}
                for r in mine[keep[action]:]]
    return out, cut


def speed_words(rows: list[Row]) -> None:
    """Speed by tercile within (family, action), for locomotion actions only (8.0a step 7)."""
    by_cell: dict[tuple[str, str], list[Row]] = defaultdict(list)
    for row in rows:
        by_cell[(row.family, row.action)].append(row)
    for (family, action), cell in by_cell.items():
        speeds = np.array([row.measurement["speed_h_s"] for row in cell])
        low, high = (np.percentile(speeds, 33.3), np.percentile(speeds, 66.7)) if len(cell) >= 3 else (-1, 1e9)
        for row in cell:
            words = ""
            if T.ACTIONS[action].locomotion and not row.measurement["in_place"]:
                words = "slowly" if row.measurement["speed_h_s"] < low else "quickly" if row.measurement["speed_h_s"] > high else ""
            row.measurement["speed_word"] = words
            # 100STYLE's own style, as a phrase (8.0a item 9): the closed style list misses most of its 100 styles.
            phrase = T.style_phrase_100style(row.take.caption) if row.take.source_id == "100style" else None
            # A reading may describe what the body does besides the action, in words ("carrying a box in both
            # hands"; RoboMoCap, 11 December): a walk with a box is not a plain walk, and its caption says so.
            phrase = phrase or reading_phrase(row.caption_ai)
            row.caption = T.caption(family, action, style=row.style, speed=words,
                                    direction="" if row.measurement["in_place"] else row.measurement["direction"],
                                    turn_deg=row.measurement["turn_deg"], subject=subject_for(row.take, family),
                                    phrase=phrase or "")
            persona_captions(row, words, phrase or "")


def reading_phrase(reading: dict[str, Any] | None) -> str | None:
    """The reading's ``phrase``: lower-case words only, or None."""
    phrase = (reading or {}).get("phrase")
    if not isinstance(phrase, str) or not phrase.strip():
        return None
    phrase = phrase.strip().rstrip(".")
    if re.search(r"[0-9()]", phrase) or phrase != phrase.lower():
        raise ValueError(f"a reading's phrase must be lower-case words only: {phrase!r}")
    return phrase


def style_100(caption: str) -> str | None:
    """A 100STYLE take's style key ("heavyset") from its original caption."""
    match = re.match(r"\s*([a-z ]+?) style\b", (caption or "").lower())
    return re.sub(r"[^a-z]", "", match.group(1)) if match else None


def persona_captions(row: Row, speed: str, phrase: str) -> None:
    """Persona captions (11B D7.4): a 100STYLE window whose style seeds an archetype, and whose measured movement shows
    that style (``archetypes.fits_style``), also says who moves so: "An ogre lumbers forward." At most two, and the
    plain caption stays. The window's movement qualities are kept in its measurements."""
    if row.take.source_id != "100style":
        return
    style = style_100(row.take.caption)
    names = A.seeds_100style(style) if style else []
    if not names:
        return
    from ..motion_qualities import measure as measure_qualities

    qualities = measure_qualities(row.take.spec, row.clip, h=row.take.h)
    row.measurement["qualities"] = {k: (round(v, 4) if v == v else None) for k, v in qualities.items()}
    if not A.fits_style(style, row.action, qualities):
        return
    direction = "" if row.measurement["in_place"] else row.measurement["direction"]
    for k, name in enumerate(names[:2]):
        if A.lexicon()[name]["family"] != row.family:
            continue
        row.persona.append(A.persona_caption(name, row.family, row.action, key=row.row_id or row.take.take_id, k=k,
                                             style=row.style, speed=speed, direction=direction, phrase=phrase,
                                             turn_deg=row.measurement["turn_deg"]))


# --------------------------------------------------------------------------- writing


def _rights(take: Take, rights: dict[str, Any], handcheck: dict[str, Any] | None) -> dict[str, Any]:
    prov = take.provenance
    out = {"source_id": take.source_id, "licence": prov.get("licence"), "bucket": prov.get("bucket") or prov.get("use"),
           "terms_url": prov.get("terms_url"), "attribution": prov.get("attribution"), "item_id": take.take_id}
    if take.source_id == rights_step.SOURCE_ID:
        bucket, note = rights_step.bucket_for(take.performer_id, rights, handcheck)
        record = rights.get(take.performer_id, {})
        out.update(bucket=bucket, bucket_reason=note, item_licence=record.get("licence"),
                   attribution=record.get("attribution") or out["attribution"])
    return out


def _row_json(row: Row, path: Path, sha: str, rights: dict[str, Any], handcheck: dict[str, Any] | None) -> dict[str, Any]:
    take = row.take
    detailed = re.sub(r"^An object\b", T.FAMILY_SUBJECT.get(row.family, "A creature"), take.caption) if take.caption.startswith("An object") else None
    return {
        "profile": PROFILE, "row_id": row.row_id, "window_id": row.row_id, "action": row.action,
        "compat_action": "walk_in_place" if row.action == "walk_forward" and row.measurement["in_place"] else row.action,
        "secondary": row.secondary, "style": row.style, "in_place": bool(row.measurement["in_place"]),
        # Held items the reading names (11B D7.8's form: category, hand, grip): T2's prop tokens.
        "props": [dict(p) for p in (row.caption_ai or {}).get("props") or []],
        "family": row.family, "anatomy": row.anatomy, "tier": T.tier_of(row.family, row.action),
        "source_id": take.source_id, "take_id": take.take_id, "performer_id": take.performer_id, "rig_id": take.rig_id,
        "group_id": row.group_id, "split": row.split, "subset": row.subset,
        "rights": {**_rights(take, rights, handcheck), "window_sha256": row.array_sha256},
        "text": {"caption_canonical": row.caption, "caption_original": take.caption, "caption_detailed": detailed,
                 "caption_ai": row.caption_ai, "persona_captions": row.persona},
        "measurements": row.measurement,
        "flags": {"visual_required": row.visual_required, "review": row.review, "derived": False},
        "lineage": {"derived": False, "parent_row_id": None},
        "window": {"start_frame": row.start, "end_frame": row.end, "frames": row.end - row.start, "fps": 30.0},
        "conversion": {"rest_height": take.h, "transform": row.transform.tolist(), "transform_version": "window_root_yaw_v2"},
        "file": path.relative_to(RUN_ROOT).as_posix(), "file_sha256": sha,
    }


def _write_window(row: Row, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    spec = row.take.spec
    np.savez_compressed(path, spec_json=np.array(spec.model_dump_json()), joint_ids=np.array(row.clip.joint_ids),
                        rotations=row.clip.rotations.astype(np.float32),
                        root_translation=row.clip.root_translation.astype(np.float32), fps=np.array(30.0, np.float32),
                        start_frame=np.array(row.start, np.int32), end_frame=np.array(row.end, np.int32),
                        rest_height=np.array(row.take.h, np.float32), action=np.array(row.action),
                        family=np.array(row.family), row_id=np.array(row.row_id), group_id=np.array(row.group_id),
                        split=np.array(row.split), source_id=np.array(row.take.source_id),
                        take_id=np.array(row.take.take_id), caption=np.array(row.caption),
                        transform=row.transform.astype(np.float32))
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------------------- the step


def _gate_state() -> tuple[set[str], dict[str, str]]:
    """The takes the run's gate refused and the sources it stopped. A gate that is not ``d2.1-v1`` is refused: D1.1's
    gate drops sit, lie, crawl, get_up, fall, jump, kick and dance takes (8.0a item 9)."""
    gate_path = RUN_ROOT / "gate.json"
    if not gate_path.exists():
        return {row.get("take_id") for row in _read_jsonl(RUN_ROOT / "gate_failures.jsonl")}, {}
    version = json.loads(gate_path.read_text(encoding="utf-8")).get("gate_version")
    if version != GATE_VERSION_D21:
        raise SystemExit(f"gate.json is {version!r}: D2.1 needs `gate --profile d2.1` (data-curation-plan 8.0a item 9)")
    policy_path = RUN_ROOT / "gate_policy.json"
    stopped = {e["source_id"]: e["reason"] for e in json.loads(policy_path.read_text(encoding="utf-8")).get("stopped_sources", [])} \
        if policy_path.exists() else {}
    return {row.get("take_id") for row in _read_jsonl(RUN_ROOT / "gate_failures.jsonl")}, stopped


def run(converted_dirs: list[Path], *, prepare: bool = False, seed: int = 1729, overwrite: bool = False) -> dict[str, Any]:
    gate_failed, stopped_sources = _gate_state()
    readings = {row["take_id"]: row for row in _read_jsonl(RUN_ROOT / "caption_ai.jsonl")}
    rights = json.loads((RUN_ROOT / "rights.json").read_text(encoding="utf-8")) if (RUN_ROOT / "rights.json").exists() else {}
    handcheck = json.loads((RUN_ROOT / "rights_handcheck.json").read_text(encoding="utf-8")) \
        if (RUN_ROOT / "rights_handcheck.json").exists() else None
    takes, families, anatomies = [], {}, {}
    review: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    for folder in converted_dirs:
        for path in sorted(Path(folder).glob("*.npz")):
            take = load_take(path)
            if take.source_id in stopped_sources:
                dropped.append({"take_id": take.take_id, "reason": f"source stopped by the 4.5 gate ({stopped_sources[take.source_id]})"})
                continue
            if take.take_id in gate_failed:
                dropped.append({"take_id": take.take_id, "reason": "failed the 4.5 gate (rest or skeleton check)"})
                continue
            if any(word in f"{take.take_id} {take.caption} {' '.join(take.clip.joint_ids)}".lower() for word in BANNED):
                dropped.append({"take_id": take.take_id, "reason": "banned source token (rule 1.1)"})
                continue
            take_rights = _rights(take, rights, handcheck)
            if take_rights["bucket"] == "excluded":       # the rights step excluded it (8.0a step 9): never a row
                dropped.append({"take_id": take.take_id, "reason": f"rights excluded: {take_rights.get('bucket_reason') or 'source bucket'}"})
                continue
            problems = general_checks(take)
            if problems:
                dropped.append({"take_id": take.take_id, "reason": f"general checks (8.0a step 2): {problems}"})
                continue
            anatomy = family_from_anatomy(take.spec)
            family = anatomy.family
            if take.source_id in HUMAN_SOURCES:
                if family != "humanoid":
                    review.append({"take_id": take.take_id, "family": family, "reason":
                                   f"anatomy reads {family} but {take.source_id} is human mocap: held for review, not relabelled"})
                    continue
            families[take.take_id], anatomies[take.take_id] = family, anatomy.as_dict()
            takes.append(take.release())                    # its arrays are read again, one take at a time, below
    if prepare:
        return {"to_read": prepare_reading(takes, families), "takes": len(takes)}

    rows: list[Row] = []
    agreement = Counter()
    for light in takes:
        take = load_take(light.path)
        try:
            made_rows = _rows_of_take(take, families[take.take_id], anatomies[take.take_id], readings, review, dropped,
                                      agreement)
        finally:
            take.release()                                  # rows keep their own window copies and the take's metadata
        rows += made_rows
    return _finish(rows, dropped, review, agreement, rights, handcheck, seed, overwrite, stopped_sources)


def _rows_of_take(take: Take, family: str, anatomy: dict[str, Any], readings: dict[str, Any], review: list,
                  dropped: list, agreement: Counter) -> list[Row]:
    """One take's rows (its windows), with its review and drop records appended to the run's lists."""
    rows: list[Row] = []
    notes = []
    if not anatomy["confident"]:
        notes.append("family by shape only")
    if agrees_with_hint(family_from_anatomy(take.spec), take.provenance.get("category")) is False:
        notes.append(f"family {family} disagrees with the source's category {take.provenance.get('category')!r}")
    if take.source_id in MEASURED_SOURCES:            # no text to read: each window is labelled by measurement
        agreement["measured_source"] += 1
        if notes:
            review.append({"take_id": take.take_id, "reason": "; ".join(notes), "family": family, "rows_kept": True})
        made, cut = windows_of(take, None, {"style": "neutral", "confidence": 1.0}, family, anatomy, True, notes)
        rows += made
        dropped += cut
        return rows
    reading = readings.get(take.take_id)
    if reading is None:
        review.append({"take_id": take.take_id, "reason": "not read yet (caption_ai.jsonl)"})
        return rows
    action = str(reading.get("action", "other"))
    if action == MEASURED_READING:
        # The reader saw a take that changes action (walk, stop, turn, walk on; RoboMoCap, 11 December): each
        # window is labelled by measurement, as for a source with no text (8.0a item 8).
        agreement["measured_reading"] += 1
        if notes:
            review.append({"take_id": take.take_id, "reason": "; ".join(notes), "family": family, "rows_kept": True})
        made, cut = windows_of(take, None, {**reading, "style": reading.get("style", "neutral")}, family, anatomy, True,
                               notes)
        rows += made
        dropped += cut
        return rows
    if action not in T.ACTIONS:
        dropped.append({"take_id": take.take_id, "reason": f"action {action!r} is not in the taxonomy (step 8)"})
        agreement["other"] += 1
        return rows
    if (T.ACTIONS[action].locomotion and take.source_id not in STYLE_PHRASE_SOURCES and not reading_phrase(reading)
            and NOT_PLAIN_LOCOMOTION.search(take.caption or "")):
        dropped.append({"take_id": take.take_id, "reason": f"caption names a gait, apparatus or terrain {action} does not "
                                                           f"cover (6A ruling): {take.caption[:60]!r}"})
        return rows
    if family not in T.ACTIONS[action].tier:
        review.append({"take_id": take.take_id, "reason": f"no ({family}, {action}) cell in the taxonomy", "family": family})
        return rows
    candidates = T.propose_actions(take.caption, family)
    rule = rule_passes(action, measure(take.spec, take.positions, take.h, take.clip.fps))
    agreement["agrees" if action in candidates else "measured" if rule else "unconfirmed"] += 1
    if action not in candidates and not rule:
        review.append({"take_id": take.take_id, "reason": "the AI's action is neither a keyword candidate nor measured",
                       "action": action, "candidates": candidates, "rule": rule})
        return rows
    if notes:
        review.append({"take_id": take.take_id, "reason": "; ".join(notes), "family": family, "rows_kept": True})
    made, cut = windows_of(take, action, reading, family, anatomy, rule is None, notes)
    rows += made
    dropped += cut
    return rows


def _finish(rows: list[Row], dropped: list, review: list, agreement: Counter, rights: dict[str, Any],
            handcheck: dict[str, Any] | None, seed: int, overwrite: bool, stopped_sources: dict[str, str]) -> dict[str, Any]:
    """Duplicates, ids, splits, balance and captions over every take's rows; then the manifest and its records."""

    seen: set[str] = set()
    unique = []
    for row in rows:
        row.array_sha256 = _array_hash(row.clip)
        if row.array_sha256 in seen:
            dropped.append({"take_id": row.take.take_id, "start": row.start, "reason": "exact duplicate window"})
            continue
        seen.add(row.array_sha256)
        unique.append(row)
    rows = unique
    for row in rows:
        row.group_id = f"{row.take.source_id}:{row.take.performer_id}"
        row.row_id = f"{pc._safe_id(row.take.take_id)}-{row.subset[0]}{row.start:05d}"
    splits = assign_splits(rows, seed)
    for row in rows:
        row.split = splits[row.group_id]
    rows, cut = cap_actions(rows, seed)
    dropped += cut
    speed_words(rows)

    manifest = RUN_ROOT / "manifest.jsonl"
    if manifest.exists() and not overwrite:
        raise SystemExit(f"{manifest} exists; pass --overwrite to rebuild it")
    out_rows = []
    for row in sorted(rows, key=lambda r: r.row_id):
        path = RUN_ROOT / "windows" / row.split / f"{row.row_id}.npz"
        sha = _write_window(row, path)
        out_rows.append(_row_json(row, path, sha, rights, handcheck))
    written = {(RUN_ROOT / "windows" / row.split / f"{row.row_id}.npz").resolve() for row in rows}
    for stale in (RUN_ROOT / "windows").glob("*/*.npz"):     # a rebuild leaves no window its manifest does not list
        if stale.resolve() not in written:
            stale.unlink()
    manifest.write_text("".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in out_rows), encoding="utf-8")
    for name, items in (("review_queue.jsonl", review), ("dropped.jsonl", dropped)):
        (RUN_ROOT / name).write_text("".join(json.dumps(i, sort_keys=True, default=str) + "\n" for i in items), encoding="utf-8")
    (RUN_ROOT / "splits.json").write_text(json.dumps(splits, indent=1, sort_keys=True), encoding="utf-8")
    summary = summarize(out_rows, review, dropped, agreement)
    summary["stopped_sources"] = stopped_sources
    (RUN_ROOT / "profile_d21_summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True), encoding="utf-8")
    return summary


def summarize(rows: list[dict[str, Any]], review: list[dict[str, Any]], dropped: list[dict[str, Any]], agreement: Counter) -> dict[str, Any]:
    groups_by_action: dict[str, set[str]] = defaultdict(set)
    test_actions = {row["action"] for row in rows if row["split"] == "test"}
    for row in rows:
        groups_by_action[row["action"]].add(row["group_id"])
    read = sum(agreement.values())
    return {
        "profile": PROFILE, "rows": len(rows),
        "by_split": dict(Counter(r["split"] for r in rows)), "by_family": dict(Counter(r["family"] for r in rows)),
        "by_action": dict(Counter(r["action"] for r in rows)), "by_source": dict(Counter(r["source_id"] for r in rows)),
        "by_subset": dict(Counter(r["subset"] for r in rows)), "by_bucket": dict(Counter(str(r["rights"]["bucket"]) for r in rows)),
        "visual_required_rows": sum(r["flags"]["visual_required"] for r in rows),
        "reading": {**dict(agreement), "agreement_rate": round(agreement["agrees"] / read, 3) if read else None},
        "review_queue": len(review), "review_reasons": dict(Counter(i["reason"].split(":")[0] for i in review)),
        "dropped": len(dropped), "dropped_reasons": dict(Counter(re.sub(r"\(.*", "", i["reason"]).strip() for i in dropped)),
        "actions_with_no_rows": sorted(set(T.ACTIONS) - set(groups_by_action)),
        "actions_without_test_rows": sorted(a for a, g in groups_by_action.items() if len(g) >= MIN_SPLIT_GROUPS and a not in test_actions),
    }


# --------------------------------------------------------------------------- verify --profile d2.1


SOURCE_STYLES = ("mocap", "keyframed", "synthetic")
PROP_HANDS = ("l", "r", "both")


def duplicate_motion_errors(rows: list[dict[str, Any]]) -> list[str]:
    """A row with the same motion as another on the same rig is a copy, not a variant (rows that record `motion_sha256`)."""
    first: dict[tuple[str, str], str] = {}
    errors = []
    for row in rows:
        motion = row.get("motion_sha256")
        if not motion:
            continue
        key = (str(row.get("rig_id")), motion)
        if key in first:
            errors.append(f"row {row.get('row_id')}: the same motion as {first[key]} on rig {key[0]}")
        else:
            first[key] = str(row.get("row_id"))
    return errors


def benchmark_errors(row: dict[str, Any]) -> list[str]:
    """Rule 1.3: a row made from a benchmark clip (its reference, lead-in idle or held-arms layer) is refused."""
    lineage = row.get("lineage") or {}
    params = lineage.get("params") or {}
    made_from = [lineage.get("reference"), params.get("lead_idle"), params.get("hold")]
    return [f"row {row.get('row_id')}: made from a benchmark clip ({clip}), evaluation only (rule 1.3)"
            for clip in made_from if is_benchmark_reference(clip)]


def character_errors(row: dict[str, Any]) -> list[str]:
    """The character fields' contract (data plan 11B D7.8), on rows that have them:

    - persona captions are words only, end with a full stop, and never name an archetype exam's held-out word;
    - each held item has a category, a hand (``l``, ``r`` or ``both``) and a grip;
    - the source style is mocap, keyframed or synthetic;
    - a body names its bank id, build and height."""
    rid, out = row.get("row_id"), []
    held_out = A.held_out_words()
    for caption in [(row.get("text") or {}).get("caption_canonical") or ""] + list((row.get("text") or {}).get("persona_captions") or []):
        words = set(re.findall(r"[a-z]+", caption.lower()))
        if words & held_out:
            out.append(f"row {rid}: a caption names a held-out archetype word {sorted(words & held_out)} (11B D7.4)")
    for caption in (row.get("text") or {}).get("persona_captions") or []:
        if re.search(r"[0-9()]", caption) or not caption.endswith("."):
            out.append(f"row {rid}: persona caption is not words only: {caption!r}")
    for prop in row.get("props") or []:
        if not (isinstance(prop, dict) and prop.get("category") and prop.get("hand") in PROP_HANDS and prop.get("grip")):
            out.append(f"row {rid}: held item {prop!r} needs a category, a hand (l, r, both) and a grip (11B D7.8)")
    if "source_style" in row and row["source_style"] not in SOURCE_STYLES:
        out.append(f"row {rid}: source_style {row['source_style']!r} is not one of {SOURCE_STYLES}")
    body = row.get("body")
    if body is not None and not (isinstance(body, dict) and body.get("bank_id") and body.get("build")
                                 and isinstance(body.get("height_m"), (int, float)) and body["height_m"] > 0):
        out.append(f"row {rid}: body {body!r} needs a bank id, a build and a height (11B D7.8)")
    return out


def verify(exam_hashes: set[str] | None = None) -> dict[str, Any]:
    """The D2.1 contract (rule 1.13): errors block the dataset, warnings are reported."""
    errors: list[str] = []
    warnings: list[str] = []
    rows = _read_jsonl(RUN_ROOT / "manifest.jsonl")
    if not rows:
        errors.append("manifest.jsonl is missing or empty")
    group_splits: dict[str, set[str]] = defaultdict(set)
    groups_by_action: dict[str, set[str]] = defaultdict(set)
    test_actions = set()
    errors += duplicate_motion_errors(rows)
    for row in rows:
        rid = row.get("row_id")
        for key in ("row_id", "action", "family", "split", "group_id", "file", "file_sha256", "text", "rights"):
            if row.get(key) in (None, ""):
                errors.append(f"row {rid}: missing {key}")
        if row.get("action") not in T.ACTIONS:
            errors.append(f"row {rid}: action {row.get('action')!r} is not in the taxonomy")
        elif row.get("family") not in T.ACTIONS[row["action"]].tier:
            errors.append(f"row {rid}: no ({row.get('family')}, {row.get('action')}) cell")
        if row.get("split") not in ("train", "val", "test"):
            errors.append(f"row {rid}: split {row.get('split')!r}")
        caption = (row.get("text") or {}).get("caption_canonical") or ""
        if re.search(r"[0-9()]", caption) or not caption.endswith("."):
            errors.append(f"row {rid}: caption is not words only: {caption!r}")
        rights = row.get("rights") or {}
        for key in ("licence", "bucket", "terms_url"):   # an unconfirmed source has no terms_url until it is confirmed
            if not rights.get(key):
                errors.append(f"row {rid}: missing rights.{key}")
        if rights.get("bucket") == "excluded":
            errors.append(f"row {rid}: an excluded item is in the manifest")
        text = json.dumps(row).lower()
        for word in BANNED:
            if word in text:
                errors.append(f"row {rid}: banned token {word!r}")
        errors += character_errors(row)
        errors += benchmark_errors(row)
        path = RUN_ROOT / str(row.get("file", ""))
        if not path.exists():
            errors.append(f"row {rid}: missing window file")
            continue
        if hashlib.sha256(path.read_bytes()).hexdigest() != row.get("file_sha256"):
            errors.append(f"row {rid}: file hash mismatch")
        with np.load(path, allow_pickle=False) as data:
            frames = data["rotations"].shape[0]
            if frames != (row.get("window") or {}).get("frames"):
                errors.append(f"row {rid}: {frames} frames, the manifest says {(row.get('window') or {}).get('frames')}")
            if not (np.isfinite(data["rotations"]).all() and np.isfinite(data["root_translation"]).all()):
                errors.append(f"row {rid}: non-finite arrays")
            spec = ArticulationSpec.model_validate_json(str(data["spec_json"]))
            clip = MotionClip(fps=30.0, joint_ids=[str(j) for j in data["joint_ids"]], rotations=data["rotations"][:1].astype(np.float64),
                              root_translation=data["root_translation"][:1].astype(np.float64))
            root = next(n for n, j in enumerate(spec.joints) if j.parent_id is None)
            if np.abs(joint_positions(clip_world(spec, clip))[0, root, :2]).max() > 1e-4:
                errors.append(f"row {rid}: frame 0's root is not at the origin")
            if exam_hashes and hashlib.sha256(str(data["spec_json"]).encode()).hexdigest() in exam_hashes:
                errors.append(f"row {rid}: uses a D5 exam rig (section 11)")
        group_splits[row["group_id"]].add(row["split"])
        groups_by_action[row["action"]].add(row["group_id"])
        if row["split"] == "test":
            test_actions.add(row["action"])
    for group, splits in group_splits.items():
        if len(splits) > 1:
            errors.append(f"group {group} is in several splits: {sorted(splits)}")
    for action, groups in groups_by_action.items():
        if len(groups) >= MIN_SPLIT_GROUPS and action not in test_actions:
            errors.append(f"action {action} has {len(groups)} groups but no test rows (8.0a step 10)")
    train = Counter(r["action"] for r in rows if r.get("split") == "train")
    total = sum(train.values())
    for action, n in train.items() if len(train) >= math.ceil(1 / ACTION_CAP) else ():
        if total and n > ACTION_CAP * total + 1:
            errors.append(f"action {action} is {n / total:.0%} of train windows (cap {ACTION_CAP:.0%}, 8.7)")
    for action in sorted(set(T.ACTIONS) - set(groups_by_action)):
        warnings.append(f"no rows for {action}")
    result = {"ok": not errors, "errors": errors[:200], "error_count": len(errors), "warnings": warnings, "rows": len(rows)}
    (RUN_ROOT / "verify_d21.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    RunPaths.require(RUN_ROOT)
    parser = argparse.ArgumentParser(description="D2.1 windows (plan 8.0a): read, label, window, split, write.")
    parser.add_argument("--profile", choices=(PROFILE,), required=True)
    parser.add_argument("--converted-extra", action="append", default=[],
                        help="more folders of converted takes (e.g. v2's converted/uniml3d-objaverse), reused as 8.0a says")
    parser.add_argument("--prepare-reading", action="store_true", help="write reading/batch_NNN.jsonl for the data AI")
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    dirs = sorted(p for p in (RUN_ROOT / "converted").glob("*") if p.is_dir()) + [Path(p) for p in args.converted_extra]
    result = run(dirs, prepare=args.prepare_reading, seed=args.seed, overwrite=args.overwrite)
    print(json.dumps(result, indent=1)[:4000])
    return 0
