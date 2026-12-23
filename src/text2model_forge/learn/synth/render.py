"""What the visual judge sees: a contact sheet (side, front and top views over 8 frames) and a GIF.

Limbs are coloured by side (left blue, right red, centre black), the ground is drawn, every frame is
numbered, and all panels share one scale, so the judge can say "the left front leg does not lift in frames
10-20". The side and front views follow the body, so it fills the panel however far it travels; ground ticks
every quarter body size scroll past to show the travel. The top view shows the whole path. Faint trails show
where the hands, feet, head and tail tips moved since the previous panel (relative to the body), so a strike or
a lunge that falls between two sampled frames still shows. ``layout="b"`` is the second look of 11A: other frames, other view order and a grid instead of
columns, so two passes are not the same picture.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ...articulation.contracts import ArticulationSpec
from ...articulation.motion import MotionClip, clip_world, joint_positions
from .rigs import body_scale

VIEWS = {"side": (1, 2, "side (forward is left)"), "front": (0, 2, "front"),
         "top": (0, 1, "top (forward is up, x = start)")}


def _colours(spec: ArticulationSpec) -> list[str]:
    out = []
    for joint in spec.joints:
        side = joint.side or ("l" if (joint.semantic or "").endswith("_l") else "r" if (joint.semantic or "").endswith("_r") else "c")
        out.append({"l": "tab:blue", "r": "tab:red"}.get(side, "black"))
    return out


def standing(world: np.ndarray, h: float) -> np.ndarray:
    """Joint positions as the sheets draw them, above a ground line at zero. A rig centred on its hips, as the product's own is, had
    its legs cut off below the line, and a judge or a person saw half a body (22 December): it is lifted onto the ground."""
    low = float(world[..., 2].min())
    return world - np.array([0.0, 0.0, low]) if low < -0.1 * h else world


def contact_sheet(spec: ArticulationSpec, clip: MotionClip, out: Path | str, *, title: str = "", layout: str = "a",
                  frames: int = 8) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out)
    world = joint_positions(clip_world(spec, clip))
    h = body_scale(spec)
    world = standing(world, h)
    count = clip.frames
    if layout == "a":
        picks = np.linspace(0, count - 1, frames).round().astype(int)
        views = ["side", "front", "top"]
    else:
        picks = np.linspace(count / (2 * frames), count - 1, frames).round().astype(int)
        views = ["front", "side", "top"]
    names = [j.joint_id for j in spec.joints]
    parents = [names.index(j.parent_id) if j.parent_id in names else -1 for j in spec.joints]
    colours = _colours(spec)
    centre = world[:, :, :2].reshape(-1, 2).mean(axis=0)
    span = max(float(np.ptp(world.reshape(-1, 3), axis=0).max()), 0.5 * h) * 0.6
    follow = world[:, :, :2].mean(axis=1)  # per-frame body centre, for the side and front views
    reach = max(float(np.abs(world[:, :, :2] - follow[:, None]).max()) * 1.15, 0.4 * h)
    zmax = max(float(world[..., 2].max()), 0.5 * h) * 1.08
    tick = 0.25 * h
    # Trails: leaf joints (ears skipped) plus any joint the rig calls a hand, foot or head.
    has_child = {parent for parent in parents if parent >= 0}
    tips = [n for n, j in enumerate(spec.joints) if (n not in has_child and "ear" not in j.joint_id.lower())
            or (j.semantic or "").split("_")[0] in ("hand", "foot", "head")]
    fig, axes = plt.subplots(len(views), frames, figsize=(2.0 * frames, 2.2 * len(views)), squeeze=False)
    for r, view in enumerate(views):
        a, b, label = VIEWS[view]
        for c, f in enumerate(picks):
            ax = axes[r, c]
            p = world[f]
            gap = int(picks[1] - picks[0]) if len(picks) > 1 else 0
            start = int(picks[c - 1]) if c > 0 else max(0, int(f) - gap)
            if f > start:
                path = world[start:f + 1][:, tips].copy()
                if view != "top":  # follow the body: show limb motion relative to it, not the travel
                    path[:, :, a] -= (follow[start:f + 1, a] - follow[f, a])[:, None]
                for k, joint in enumerate(tips):
                    ax.plot(path[:, k, a], path[:, k, b], "-", color=colours[joint], lw=1.2, alpha=0.5, zorder=1)
            for child, parent in enumerate(parents):
                if parent >= 0:
                    ax.plot([p[parent, a], p[child, a]], [p[parent, b], p[child, b]], "-", color=colours[child], lw=1.6)
            ax.scatter(p[:, a], p[:, b], s=4, c=colours, zorder=3)
            if view != "top":
                lo = follow[f, a]
                ax.axhline(0.0, color="0.6", lw=0.8)
                marks = np.arange(np.floor((lo - reach) / tick), np.ceil((lo + reach) / tick) + 1) * tick
                ax.vlines(marks, -0.04 * zmax, 0.0, color="0.6", lw=0.8)
                ax.set_xlim(lo - reach, lo + reach)
                ax.set_ylim(-0.06 * zmax, zmax)
            else:
                ax.plot(follow[:, 0], follow[:, 1], "-", color="0.75", lw=1.0, zorder=1)
                ax.plot(follow[0, 0], follow[0, 1], "x", color="0.45", ms=7, mew=1.5, zorder=2)
                ax.set_xlim(centre[0] - span, centre[0] + span)
                ax.set_ylim(centre[1] - span, centre[1] + span)
                ax.invert_yaxis()
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(f"frame {f}", fontsize=8)
            if c == 0:
                ax.set_ylabel(label, fontsize=8)
    fig.suptitle(title[:120] + "   (left = blue, right = red; faint lines = paths since the previous frame)", fontsize=9)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=80)
    plt.close(fig)
    return out


def gif(spec: ArticulationSpec, clip: MotionClip, out: Path | str, *, title: str = "") -> Path:
    from ..previews import motion_gif

    return motion_gif((spec, clip), out, size_px=320, title=title[:60] or None)
