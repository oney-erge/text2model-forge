"""Remove isolated retargeting snaps from the torso and arms during a jump."""

from dataclasses import replace

import numpy as np

from ..articulation.motion import quat_normalize, quat_slerp


def smooth_rotations(raw, fps, sigma=.065):
    if len(raw) <= 2:
        return raw.copy()
    # Keep equivalent q and -q on one hemisphere before temporal averaging.
    adjacent = np.sum(raw[1:] * raw[:-1], axis=-1)
    path = raw.copy()
    path[1:] *= np.cumprod(np.where(adjacent < 0, -1., 1.), axis=0)[..., None]
    width = min(fps * sigma, (len(raw) - 1) * .075)
    radius = int(np.ceil(3 * width))
    kernel = np.exp(-.5 * (np.arange(-radius, radius + 1) / width) ** 2)
    padded = np.pad(path, ((radius, radius), (0, 0), (0, 0)), mode="edge")
    views = np.lib.stride_tricks.sliding_window_view(padded, len(kernel), axis=0)
    target = quat_normalize(views @ (kernel / kernel.sum()))
    # Pin both phase seams. Leave the pelvis and legs to the support solver.
    edge = np.arange(len(raw))
    t = np.clip(np.minimum(edge, edge[::-1]) / (2 * width), 0., 1.)
    result = quat_slerp(raw, target, t*t*(3-2*t))
    result[[0, -1]] = raw[[0, -1]]
    return result


def condition_jumps(clip, program):
    phases, duration = program.motion_phases()
    upper = [i for i, name in enumerate(clip.joint_ids)
             if name in {"chest", "neck", "head"}
             or name.startswith(("clavicle_", "upper_arm_", "lower_arm_", "hand_", "spine_"))]
    if not upper or not any(p.intent.action == "jump" for p in phases):
        return clip
    rotations = clip.rotations.copy()
    for phase in phases:
        if phase.intent.action != "jump":
            continue
        start = round(phase.start_fraction * duration * clip.fps)
        end = round(phase.end_fraction * duration * clip.fps)
        raw = rotations[start:end + 1, upper]
        rotations[start:end+1, upper] = smooth_rotations(raw, clip.fps)
    return replace(clip, rotations=rotations)
