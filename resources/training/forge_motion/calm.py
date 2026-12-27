"""The model's tremble taken out of a clip, and its motion left in (24 December).

Every sampled clip carries the same small noise at every frame, in every joint: hands and feet of a person of 1.75 m buzzed by 2 to 4 mm
in the clips as delivered, where recordings show 0.2 mm (a body lying asleep: 3.7 against 0.02). ``movement.settle`` smooths a whole clip with
one strength until it is inside the limits of real clips, and those are set by the wildest recordings, so most clips were left as they were.

Here each joint decides for itself, frame by frame. How loud its noise is can be read from the clip: noise is as strong between neighbouring
frames as it is over a second, motion is not. Then the widest average is taken that still agrees, within that noise, with every narrower
one (the rule of intersecting confidence intervals): a joint at rest is averaged over half a second, a punch keeps its speed.
A clip without noise comes back as it was, to a hundredth of a degree.
"""

from __future__ import annotations

import numpy as np

from text2model_forge.articulation.motion import MotionClip

WINDOWS = (0.0, 0.7, 1.0, 1.5, 2.2, 3.3, 5.0)        # frames (at 30 a second), narrowest first
AGREE = 1.0                                           # how many noise widths two averages may lie apart
FEWEST = 16                                           # frames: fewer do not tell noise from motion


def _average(values: np.ndarray, sigma: float) -> tuple[np.ndarray, float]:
    """A Gaussian average over time (T, ...), and how much of the noise it leaves. Past the ends there is nothing, and nothing is made up."""
    if not sigma:
        return values, 1.0
    radius = int(np.ceil(3 * sigma))
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    size = len(values)
    padded = np.concatenate([np.zeros((radius, *values.shape[1:])), values, np.zeros((radius, *values.shape[1:]))])
    there = np.concatenate([np.zeros(radius), np.ones(size), np.zeros(radius)])
    out, weight = np.zeros_like(values), np.zeros(size)
    for n, k in enumerate(kernel):
        out += k * padded[n:n + size]
        weight += k * there[n:n + size]
    return out / weight.reshape(-1, *[1] * (values.ndim - 1)), float(np.sqrt((kernel ** 2).sum()))


def noise_of(values: np.ndarray) -> np.ndarray:
    """The noise's size (one axis, one frame) of each channel group (T, N, 3 or 4): the fourth difference is all noise for anything a body does."""
    fourth = np.linalg.norm(np.diff(values, n=4, axis=0), axis=-1)
    return np.median(fourth, axis=0) / (1.538 * np.sqrt(70.0))        # the middle of a three-axis normal's length, and the difference's own gain


def calmed(values: np.ndarray, agree: float = AGREE) -> np.ndarray:
    """(T, N, C): each group averaged as widely as its own noise allows, frame by frame."""
    noise = noise_of(values)
    levels = [_average(values, sigma) for sigma in WINDOWS]
    frames, groups = values.shape[:2]
    best, open_ = np.zeros((frames, groups)), np.ones((frames, groups), dtype=bool)
    for k in range(1, len(levels)):
        for j in range(k):
            apart = np.linalg.norm(levels[k][0] - levels[j][0], axis=-1)
            open_ &= apart <= agree * np.sqrt(3.0) * noise * (levels[k][1] + levels[j][1])
        best[open_] = k
    near = np.pad(best, ((2, 2), (0, 0)), mode="edge")                # a window that is right here is not yet right two frames on
    best = np.lib.stride_tricks.sliding_window_view(near, 5, axis=0).min(axis=-1)
    best = _average(best, 1.5)[0]
    low = np.clip(np.floor(best).astype(int), 0, len(levels) - 2)
    share = (best - low)[..., None]
    stack = np.stack([level[0] for level in levels])
    t, n = np.meshgrid(np.arange(frames), np.arange(groups), indexing="ij")
    return (1.0 - share) * stack[low, t, n] + share * stack[low + 1, t, n]


def without_tremble(clip: MotionClip, agree: float = AGREE) -> MotionClip:
    """``clip`` with the noise of every joint's turn and of the root's path averaged away where nothing fast happens."""
    if clip.frames < FEWEST:
        return clip
    turns = clip.rotations.copy()
    for t in range(1, len(turns)):                                    # a quaternion and its negative are one turn: keep one sign
        turns[t][np.sum(turns[t] * turns[t - 1], axis=-1) < 0] *= -1
    turns = calmed(turns, agree)
    turns /= np.linalg.norm(turns, axis=-1, keepdims=True)
    path = calmed(clip.root_translation[:, None], agree)[:, 0]
    return MotionClip(fps=clip.fps, joint_ids=list(clip.joint_ids), rotations=turns, root_translation=path, name=clip.name, source=clip.source,
                      licence=clip.licence, translations=None if clip.translations is None else calmed(clip.translations, agree),
                      contacts=clip.contacts, contact_ids=list(clip.contact_ids))
