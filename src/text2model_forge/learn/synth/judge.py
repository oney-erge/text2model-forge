"""The code judge of D6 (``docs/data-curation-plan.md`` 11A): numbers every accepted clip must pass.

Measurements are in body sizes ``h`` and seconds. The thresholds are a first calibration (5 December) and are
reviewer decisions; ``JudgeLimits`` holds them in one place. Every failed check becomes a plain-words issue the
generator can act on ("foot_l slides 0.4 h/s while planted in frames 12-20").
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ...articulation.contracts import ArticulationSpec
from ...articulation.motion import MotionClip, clip_world, joint_positions
from ..motion_features import clip_features
from .briefs import GAIT_SPEED
from .engine import Report
from .rigs import body_scale, legs, match_joints

LOCOMOTION = {"walk", "walk_forward", "run", "jog", "trot", "gallop", "canter", "walk_backward", "strafe", "crawl",
              "slither", "swim", "scuttle", "hop"}
STATIONARY = {"idle", "stand", "sit", "lie", "sleep", "crouch"}
STRIKES = {"attack", "attack_strike", "attack_thrust", "punch", "kick", "bite", "strike", "tail_swing", "claw", "peck"}
FALLS = {"die", "fall", "lie_down"}
FLIGHT = {"fly", "fly_flap", "hover", "take_off", "land", "glide", "dive"}


@dataclass
class JudgeLimits:
    root_jump_h: float = 0.25            # per frame
    angular_speed: float = 30.0          # rad/s
    # A contact is a foot within 0.005 h of its lowest height for >= 5 frames; its slide is the median horizontal
    # speed over the contact. D1.1 real walks: p50 0.04, p95 0.47, max 0.66 h/s; a body gliding at 0.8 h/s reads 0.8.
    slide_h_s: float = 0.7
    contact_h: float = 0.005
    contact_frames: int = 5
    step_lift_h: float = 0.02            # each foot of a legged locomotion clip must lift at least this much
    penetration_h: float = 0.03
    penetration_frames: float = 0.05
    clamped_frames: float = 0.10         # share of joint-frames the synthesizer clamped
    clamp_deg: float = 30.0
    # Smooth = p95 jerk under the limit, OR no spikes relative to the clip's own level: fast cycles (a 0.4 s trot)
    # are smooth but jerk scales with frequency cubed. D1.1 real walks: jerk max 534; spike ratio p95 6.0, max 11.9.
    jerk_h_s3: float = 600.0
    spike_ratio: float = 12.0
    duplicate_cosine: float = 0.98
    travel_h: float = 0.25               # locomotion over the clip (unless in place)
    # Most an in-place action (a strike, a wave) may travel. First calibration from the pilot (5 Dec): accepted
    # strikes stepped in up to 0.9 h, one glided 1.2 h and one charged 2.7 h. A reviewer decision like the rest.
    in_place_travel_h: float = 1.0
    # Reviewer rulings of 5 December (data-curation-plan 11A item 10), first values:
    style_speed_tolerance: float = 0.10   # share of the gait's GAIT_SPEED range allowed outside the style's third
    two_handed_gap_h: float = 0.15        # two-handed: hands this close from 20% to 80% of the clip
    bow_out_h: float = 0.30               # shoot_bow: the bow hand this far out from the pelvis, horizontally
    bow_up_h: float = 0.20                # ... and this far above it
    bow_draw_h: float = 0.15              # ... while the draw hand is this close to the head
    bow_hold_s: float = 0.20              # ... for at least this long
    idle_range_h: float = 0.10
    strike_speed_h_s: float = 1.5
    fall_drop_h: float = 0.3
    flap_h: float = 0.15                 # up-down travel of a wing tip relative to the root


@dataclass
class Verdict:
    passed: bool
    checks: dict[str, bool]
    numbers: dict[str, float]
    issues: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [f"{k}: {'ok' if v else 'FAIL'}" for k, v in self.checks.items()]
        lines += [f"{k} = {v:.3g}" for k, v in self.numbers.items()]
        return "; ".join(lines)


def _runs(flags: np.ndarray) -> list[tuple[int, int]]:
    out, start = [], None
    for n, flag in enumerate(list(flags) + [False]):
        if flag and start is None:
            start = n
        elif not flag and start is not None:
            out.append((start, n - 1))
            start = None
    return out


def feature_vector(spec: ArticulationSpec, clip: MotionClip, frames: int = 30) -> np.ndarray:
    """A fixed-length summary for near-duplicate checks (features resampled in time)."""
    features = clip_features(spec, clip)
    pick = np.linspace(0, len(features) - 1, frames).round().astype(int)
    vector = features[pick].reshape(-1)
    return vector / max(float(np.linalg.norm(vector)), 1e-9)


def _longest_run(flags: np.ndarray) -> int:
    return max((b - a + 1 for a, b in _runs(flags)), default=0)


def judge(spec: ArticulationSpec, clip: MotionClip, *, action: str, in_place: bool = False,
          report: Report | None = None, accepted: list[np.ndarray] | None = None,
          limits: JudgeLimits | None = None, style: str = "", grip: str = "") -> Verdict:
    limits = limits or JudgeLimits()
    h = body_scale(spec)
    world = clip_world(spec, clip)
    p = joint_positions(world) / h
    dt = 1.0 / clip.fps
    checks: dict[str, bool] = {}
    numbers: dict[str, float] = {}
    issues: list[str] = []
    index = {j.joint_id: i for i, j in enumerate(spec.joints)}
    root = index[next(j.joint_id for j in spec.joints if j.parent_id is None)]

    finite = bool(np.isfinite(p).all())
    jumps = np.linalg.norm(np.diff(p[:, root], axis=0), axis=1) if len(p) > 1 else np.zeros(1)
    rot = world[:, :, :3, :3]
    if len(p) > 1:
        cos = (np.einsum("tjab,tjab->tj", rot[1:], rot[:-1]) - 1) / 2
        ang_speed = np.arccos(np.clip(cos, -1, 1)) / dt
    else:
        ang_speed = np.zeros((1, 1))
    numbers["root_jump_h"] = float(jumps.max())
    numbers["angular_speed_max"] = float(ang_speed.max())
    checks["no_glitch"] = finite and numbers["root_jump_h"] <= limits.root_jump_h and numbers["angular_speed_max"] <= limits.angular_speed
    if not checks["no_glitch"]:
        # Name the joint and the angle: "keep changes gradual" alone left the generator guessing (pilot, 5 Dec).
        if finite and numbers["root_jump_h"] <= limits.root_jump_h:
            frame, joint = (int(x) for x in np.unravel_index(np.argmax(ang_speed), ang_speed.shape))
            issues.append(f"a glitch (spin): {spec.joints[joint].joint_id} turns {np.degrees(ang_speed[frame, joint] * dt):.0f} "
                          f"deg in one frame near frame {frame} (limit {np.degrees(limits.angular_speed * dt):.0f}): lower "
                          "the amplitudes that move it or lengthen the cycle")
        else:
            issues.append(f"a glitch (jump): the body moves {numbers['root_jump_h']:.2f} h in one frame near frame "
                          f"{int(np.argmax(jumps))}: keep changes gradual")

    # A parentless bone with no body role (the Quaternius mannequin's ``root``) only marks where the character stands. Grounding
    # a captured clip lowers it with the body so the ankles land right; it is not a body part that can go through the floor
    # (13 of 18 everyday person requests failed on it with their feet on the floor, 16 December).
    body = [i for i, j in enumerate(spec.joints) if j.parent_id is not None or j.semantic]
    z = p[:, body, 2]
    ground = float(np.percentile(z.min(axis=1), 5))
    below = (z < ground - limits.penetration_h).any(axis=1) | (z < -limits.penetration_h).any(axis=1)
    numbers["penetration_frames"] = float(below.mean())
    checks["no_penetration"] = numbers["penetration_frames"] <= limits.penetration_frames
    if not checks["no_penetration"]:
        runs = _runs(below)
        issues.append(f"body goes below the ground in frames {runs[0][0]}-{runs[0][1]}: raise the root or shorten the reach")

    worst_slide, worst_foot, worst_run = 0.0, None, None
    for leg in legs(spec):
        z = p[:, index[leg.effector], 2]
        xy = p[:, index[leg.effector], :2]
        speed = np.r_[0.0, np.linalg.norm(np.diff(xy, axis=0), axis=1) / dt]
        planted = z < np.percentile(z, 5) + limits.contact_h
        for a, b in _runs(planted):
            if b - a + 1 >= limits.contact_frames:
                # The median ignores landing and lift-off, when a real ankle is low but still moving.
                slide = float(np.median(speed[a + 1: b + 1])) if b > a else 0.0
                if slide > worst_slide:
                    worst_slide, worst_foot, worst_run = slide, leg.effector, (a, b)
    numbers["planted_slide_h_s"] = worst_slide
    # An in-place gait is a treadmill (a forward walk with the travel removed), so its feet slide by design; a
    # falling body may skid its feet; an in-place flap or glide has no ground to plant on. Every other in-place
    # action (a strike, a wave, a turn) keeps planted feet still: the pilot (5 Dec) accepted a strike that glided
    # 1.2 h on straight legs because in_place used to skip this check.
    base_action = action.split(":")[-1]
    falling = base_action in FALLS
    treadmill = in_place and (base_action in LOCOMOTION or base_action in FLIGHT or base_action.endswith("_in_place"))
    checks["feet_planted"] = treadmill or falling or worst_slide <= limits.slide_h_s
    if not checks["feet_planted"]:
        issues.append(f"{worst_foot} slides {worst_slide:.2f} h/s while planted in frames {worst_run[0]}-{worst_run[1]}: "
                      "match stride to speed (stride = speed x cycle) or keep the root still")

    if report is not None:
        joint_frames = max(1, clip.frames * len(spec.joints))
        numbers["clamped_share"] = sum(report.clamps.values()) / joint_frames
        numbers["clamp_deg"] = report.max_clamp_deg
        checks["within_limits"] = numbers["clamped_share"] <= limits.clamped_frames and report.max_clamp_deg <= limits.clamp_deg
        if not checks["within_limits"]:
            worst = sorted(report.clamps.items(), key=lambda kv: -kv[1])[:3]
            issues.append(f"joints pushed past their limits ({', '.join(f'{j} {n} frames' for j, n in worst)}; up to "
                          f"{report.max_clamp_deg:.0f} deg over): use smaller angles or the other bend direction")

    if len(p) >= 4:
        jerk = np.linalg.norm(np.diff(p, n=3, axis=0), axis=2) / dt ** 3
        numbers["jerk_p95"] = float(np.percentile(jerk, 95))
        per_frame = jerk.max(axis=1)
        numbers["spike_ratio"] = float(per_frame.max() / max(float(np.median(per_frame)), 1e-9))
    else:
        numbers["jerk_p95"], numbers["spike_ratio"] = 0.0, 1.0
    checks["smooth"] = numbers["jerk_p95"] <= limits.jerk_h_s3 or numbers["spike_ratio"] <= limits.spike_ratio
    if not checks["smooth"]:
        frame = int(np.argmax(np.linalg.norm(np.diff(p, n=3, axis=0), axis=2).max(axis=1)))
        issues.append(f"motion is jerky around frame {frame}: space the keys further apart or lower amplitudes")

    root_xy = p[:, root, :2]
    travel = float(np.linalg.norm(root_xy[-1] - root_xy[0]))
    numbers["travel_h"] = travel
    if in_place and not ({base_action} & (LOCOMOTION | FLIGHT | STATIONARY)):
        # A strike may step in; a charge across the room is another brief. Stationary actions have their own,
        # tighter drift limit below.
        checks["stays_in_place"] = travel <= limits.in_place_travel_h
        if not checks["stays_in_place"]:
            issues.append(f"the body travels {travel:.2f} h; this {base_action} stays where it is (a step of up to "
                          f"{limits.in_place_travel_h:.1f} h is fine): use root.path 'still' or one short step")
    if base_action in LOCOMOTION:
        lifts = [float(np.ptp(p[:, index[leg.effector], 2])) for leg in legs(spec)]
        numbers["min_foot_lift_h"] = min(lifts) if lifts else 0.0
        steps = not lifts or min(lifts) >= limits.step_lift_h
        moves = in_place or travel >= limits.travel_h
        checks["action"] = steps and moves
        if not moves:
            issues.append(f"the body travels only {travel:.2f} h; a {base_action} should move along its path")
        if not steps:
            issues.append(f"a foot lifts only {min(lifts):.3f} h: the legs must step (use a gait), not glide")
        if style in ("slowly", "quickly") and base_action in GAIT_SPEED and not in_place:
            # A contact sheet cannot show timing (ruling 3): the measured speed must lie in the style's third.
            low, high = GAIT_SPEED[base_action]
            third, tolerance = (high - low) / 3, limits.style_speed_tolerance * (high - low)
            band = (low, low + third) if style == "slowly" else (high - third, high)
            speed = travel / max(clip.frames / clip.fps, 1e-9)
            numbers["root_speed_h_s"] = speed
            checks["style_speed"] = band[0] - tolerance <= speed <= band[1] + tolerance
            if not checks["style_speed"]:
                issues.append(f"the body moves at {speed:.2f} h/s; '{style}' asks for {band[0]:.1f}-{band[1]:.1f} h/s: "
                              "set root.speed_h_s in that range")
    elif base_action in STATIONARY:
        span = float(np.ptp(root_xy, axis=0).max())
        numbers["root_range_h"] = span
        checks["action"] = span <= limits.idle_range_h
        if not checks["action"]:
            issues.append(f"the body drifts {span:.2f} h; a {base_action} stays in place")
    elif base_action == "shoot_bow":
        # Ruling 5: a held aim, one hand out at the target and the other at the face, for a moment.
        hands = [index[j] for j in ("hand_l", "hand_r") if j in index]
        head = index.get("head")
        best = 0
        if len(hands) == 2 and head is not None:
            for bow, draw in (hands, hands[::-1]):
                out = np.linalg.norm(p[:, bow, :2] - p[:, root, :2], axis=1)
                up = p[:, bow, 2] - p[:, root, 2]
                near = np.linalg.norm(p[:, draw] - p[:, head], axis=1)
                best = max(best, _longest_run((out >= limits.bow_out_h) & (up >= limits.bow_up_h) & (near <= limits.bow_draw_h)))
        numbers["aim_hold_s"] = best * dt
        checks["action"] = numbers["aim_hold_s"] >= limits.bow_hold_s
        if not checks["action"]:
            issues.append(f"no held aim: for at least {limits.bow_hold_s:.1f} s one hand must be out at the target "
                          f"({limits.bow_out_h:.1f} h from the hips, {limits.bow_up_h:.1f} h above them) while the other "
                          f"is at the face (within {limits.bow_draw_h:.2f} h of the head): key bow_draw and hold it")
    elif base_action in STRIKES:
        ends = [index[j] for j in match_joints(spec, ["hand_?", "foot_?", "head", "jaw", "tail_*", "front_foot_?"]) if j in index]
        speed = np.linalg.norm(np.diff(p[:, ends], axis=0), axis=2) / dt if ends else np.zeros((1, 1))
        numbers["strike_speed_h_s"] = float(speed.max())
        checks["action"] = numbers["strike_speed_h_s"] >= limits.strike_speed_h_s
        if not checks["action"]:
            issues.append(f"no fast strike: the fastest limb reaches {numbers['strike_speed_h_s']:.2f} h/s; "
                          "make the action phase short (0.1-0.25 s) after a wind-up")
    elif base_action in FALLS:
        drop = float(p[0, root, 2] - p[-1, root, 2])
        up0, up1 = world[0, root, :3, 2], world[-1, root, :3, 2]
        turned = float(np.degrees(np.arccos(np.clip(up0 @ up1, -1.0, 1.0))))
        numbers["root_drop_h"], numbers["body_turned_deg"] = drop, turned
        # A tall body falls (its root drops); a flat one (a spider, a snake) dies by rolling over.
        checks["action"] = drop >= limits.fall_drop_h or turned >= 60.0
        if not checks["action"]:
            issues.append(f"the body drops only {drop:.2f} h and turns {turned:.0f} deg; it should end on the ground "
                          "(lying down or rolled over)")
    elif base_action in FLIGHT:
        tips = [index[j] for j in match_joints(spec, ["wing_tip_?", "wing_digit_1_0?_?", "wing_hand_?"])]
        relative = p[:, tips, 2] - p[:, [root], 2] if tips else np.zeros((len(p), 1))
        numbers["wing_tip_travel_h"] = float(np.ptp(relative, axis=0).max())
        checks["action"] = numbers["wing_tip_travel_h"] >= limits.flap_h or base_action == "glide"
        if not checks["action"]:
            issues.append(f"wing tips move only {numbers['wing_tip_travel_h']:.2f} h up and down; flapping needs a "
                          "clear stroke (raise gait.amplitude_deg)")
    else:
        # The fastest part counts: a bite or a roar moves the head while the rest stays still.
        moving = float(np.linalg.norm(np.diff(p, axis=0), axis=2).max(axis=1).mean() / dt) if len(p) > 1 else 0.0
        numbers["mean_joint_speed_h_s"] = moving
        checks["action"] = moving >= 0.02
        if not checks["action"]:
            issues.append("almost nothing moves")

    if grip == "two" and "hand_l" in index and "hand_r" in index:
        # Ruling 5: both hands on the weapon from 20% to 80% of the clip.
        window = slice(int(0.2 * len(p)), max(int(0.8 * len(p)), int(0.2 * len(p)) + 1))
        gap = np.linalg.norm(p[window, index["hand_l"]] - p[window, index["hand_r"]], axis=1)
        numbers["hands_apart_h"] = float(gap.max())
        checks["two_handed"] = numbers["hands_apart_h"] <= limits.two_handed_gap_h
        if not checks["two_handed"]:
            issues.append(f"the hands come {numbers['hands_apart_h']:.2f} h apart; a two-handed grip keeps them within "
                          f"{limits.two_handed_gap_h:.2f} h: use guard_2h, wind_up_overhead_2h, strike_down_2h or thrust_2h")

    if accepted:
        vector = feature_vector(spec, clip)
        best = max(float(vector @ other) for other in accepted if other.shape == vector.shape) if any(
            other.shape == vector.shape for other in accepted) else 0.0
        numbers["max_cosine_to_accepted"] = best
        checks["novel"] = best < limits.duplicate_cosine
        if not checks["novel"]:
            issues.append("nearly the same as a clip already accepted: vary timing, amplitudes or style")
    return Verdict(passed=all(checks.values()), checks=checks, numbers=numbers, issues=issues)
