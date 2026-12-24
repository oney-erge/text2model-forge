"""Training windows cut around the movement they are named after, with the limb and the side in the sentence (23 December).

T2 answers "A person kicks." by standing still in half its tries, although 85% and more of the windows it learned from show a
kick. "Claw", from one performance whose movement always comes in the middle of the window, passes 84%; "kick", from 100
performances, 48%, and there the kick comes anywhere in the four seconds and with either foot. "Turns around" passes 16 tries of 32
and "turns around, turning left" 26. A sentence that several opposite motions answer is learned as their mean, and the mean of
kicks at different moments with different feet is a person who stands.

So a one-shot action is cut again from its whole take: one window for each time the movement happens, the movement always at the
same place in the window, and a sentence that names the limb or the side. The plain sentence stays among the wordings.

``events`` finds the movements of a take, ``cut`` makes the window and ``sentence`` names it. ``event_cache.py`` builds the cache."""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from text2model_forge.articulation.contracts import ArticulationSpec
from text2model_forge.articulation.motion import MotionClip
from text2model_forge.learn.curation import profile_d21

from . import exam_rules as R

WINDOW = 120


@dataclass(frozen=True)
class Movement:
    """How the movement of an action shows: ``by`` a fast "foot" or "hand", the hips going "down" or "up", the head's way
    "aside", or the hands drawn apart ("draw"); "told": the source says when. ``least``: the smallest that counts (body heights a second; for the others body heights). ``at``: the
    frame of the window it is put on. ``apart_s``: two movements nearer than this are one."""

    by: str
    least: float
    at: int
    apart_s: float = 1.0


MOVEMENTS = {
    "kick": Movement("foot", 1.8, 45), "punch": Movement("hand", 1.8, 50), "block": Movement("told", 0.0, 50), "throw": Movement("hand", 1.8, 50), "attack_strike": Movement("hand", 1.8, 50),
    "shoot_bow": Movement("draw", 0.45, 60, 2.0), "dodge": Movement("aside", 0.16, 45),
    "crouch": Movement("down", 0.12, 40, 1.5), "sit": Movement("down", 0.15, 45, 2.0), "lie": Movement("down", 0.3, 45, 2.0),
    "pick_up": Movement("down", 0.12, 40, 1.5), "get_up": Movement("up", 0.3, 65, 2.0), "stand_up": Movement("up", 0.15, 55, 2.0),
    "hit_react": Movement("foot", 1.0, 50, 2.5),          # the step that catches a lost balance
}


@dataclass(frozen=True)
class Event:
    frame: int
    size: float
    side: str = ""                # "left" or "right": the limb that moved, or the way the head went (the person's own)
    low: float = 0.0              # how far the hips were under their usual height at the movement


def _path(spec: ArticulationSpec, positions: np.ndarray, h: float) -> np.ndarray:
    """Joint positions in body heights, each the mean of 5 frames."""
    p = positions / h
    padded = np.pad(p, ((2, 2), (0, 0), (0, 0)), mode="edge")
    total = np.cumsum(np.concatenate([np.zeros((1, *p.shape[1:])), padded]), axis=0)
    return (total[5:] - total[:-5]) / 5.0


def _peaks(size: np.ndarray, least: float, apart: int) -> list[int]:
    """The frames of the largest values, no two nearer than ``apart``, none under ``least``."""
    left, found = size.copy(), []
    while left.size and left.max() >= least:
        at = int(left.argmax())
        if size[at] >= size[max(0, at - 1)] and size[at] >= size[min(len(size) - 1, at + 1)]:
            found.append(at)
        left[max(0, at - apart):at + apart + 1] = -np.inf
    return sorted(found)


def events(spec: ArticulationSpec, positions: np.ndarray, h: float, fps: float, action: str, *, share: float = 0.55) -> list[Event]:
    """Every time the action's movement happens in a take, in order. ``share``: a movement smaller than this part of the take's
    largest ones is a preparation, not the movement."""
    move = MOVEMENTS[action]
    if move.by == "told":
        return []
    p, root, apart = _path(spec, positions, h), R.body_root(spec), int(move.apart_s * fps)
    hips = p[:, root, 2]
    usual = float(np.percentile(hips, 90))
    if move.by in ("foot", "hand"):
        ends = R._ends(spec, move.by)
        if not ends:
            return []
        speed = np.linalg.norm(np.diff(p[:, ends] - p[:, root][:, None], axis=0), axis=-1) * fps
        size = speed.max(axis=1)
        least = max(move.least, share * float(np.percentile(size, 99.5)))
        names = [spec.joints[e].semantic or spec.joints[e].joint_id for e in ends]
        out = []
        for at in _peaks(size, least, apart):
            name = names[int(speed[at].argmax())]
            out.append(Event(at, float(size[at]), "left" if name.endswith("_l") else "right" if name.endswith("_r") else "",
                             usual - float(hips[at])))
        return out
    if move.by == "draw":
        hands = R._ends(spec, "hand")
        if len(hands) != 2:
            return []
        size = np.linalg.norm(p[:, hands[0]] - p[:, hands[1]], axis=1)
        return [Event(at, float(size[at])) for at in _peaks(size, max(move.least, 0.85 * float(np.percentile(size, 98))), apart)]
    if move.by == "aside":
        head, feet = R._find(spec, "head"), R._ends(spec, "foot")
        if head is None or not feet:
            return []
        away = p[:, head, :2] - p[:, feet, :2].mean(axis=1)
        away = away - np.median(away, axis=0)
        facing = profile_d21._facing(spec, positions)[:, :2]
        to_left = away[:, 0] * -facing[:, 1] + away[:, 1] * facing[:, 0]
        size = np.maximum(np.linalg.norm(away, axis=1), usual - hips)
        return [Event(at, float(size[at]), "left" if to_left[at] > 0.08 else "right" if to_left[at] < -0.08 else "", usual - float(hips[at]))
                for at in _peaks(size, max(move.least, share * float(np.percentile(size, 98))), apart)]
    # The hips on their way down or up: where they cross the middle between high and low.
    low = float(np.percentile(hips, 3))
    if usual - low < move.least:
        return []
    middle, under = (usual + low) / 2, hips < (usual + low) / 2
    turns = np.flatnonzero(np.diff(under.astype(int)) == (1 if move.by == "down" else -1)) + 1
    out: list[Event] = []
    for at in turns:
        around = hips[max(0, at - int(1.5 * fps)):at + int(1.5 * fps)]
        if around.max() < middle + 0.25 * (usual - low) or around.min() > middle - 0.25 * (usual - low):
            continue                                                  # a wobble about the middle is no going down
        if not out or at - out[-1].frame >= apart:
            out.append(Event(int(at), usual - low, "", usual - low))
    return out


def cut(take: profile_d21.Take, event: Event, action: str, *, jitter: int = 0) -> MotionClip | None:
    """The window with the movement at its place, turned to face forward at its first frame; None where the take is too short."""
    start = event.frame - MOVEMENTS[action].at + jitter
    if start < 0 or start + WINDOW > len(take.positions):
        return None
    return profile_d21._window(take, start, start + WINDOW)[0]


_TURNING = re.compile(r", turning (?:left|right)(?=[.,]|$)")


def sentence(plain: str, action: str, event: Event, turn_deg: float = 0.0) -> str:
    """``plain`` ("A person kicks.") with the limb or the side the window shows, and a turn only where this window turns."""
    words = _TURNING.sub("", plain).rstrip(".")
    if action in ("kick",) and event.side:
        words += f" with the {event.side} foot"
    elif action in ("throw", "attack_strike") and event.side and "hand" not in words and "sword" not in words:
        words += f" with the {event.side} hand"
    elif action == "dodge":
        words += (f" to the {event.side}" if event.side else "") + (", ducking" if event.low > 0.10 else "")
    if abs(turn_deg) > 45 and action not in ("dodge", "lie", "get_up"):
        words += f", turning {'left' if turn_deg > 0 else 'right'}"
    return words + "."


def spread(found: list[Event], most: int) -> list[Event]:
    """At most ``most`` of them, evenly over the take."""
    if len(found) <= most:
        return found
    return [found[int(i)] for i in np.linspace(0, len(found) - 1, most).round()]
