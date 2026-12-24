"""One support clock for foot placement, weight transfer, gaze and arm counter-swing."""
from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
import tomllib
from typing import Annotated, Literal, Self

import numpy as np
from pydantic import Field, StrictFloat, StrictInt, model_validator

from ..schemas import StrictModel
from ..articulation.motion import axis_angle_to_quat, quat_multiply, rest_world


MAX_TURN_PER_TRANSFER = 20.
COORDINATION = tomllib.loads(Path(__file__).with_name("coordination.toml").read_text(encoding="utf-8"))


def _cycle_steps(angle, preferred):
    """Smallest even count that covers the requested yaw and cadence."""
    if not math.isfinite(angle) or abs(angle) > 180:
        raise ValueError("split turns larger than 180 degrees")
    n = max(4, preferred, math.ceil(abs(angle)/MAX_TURN_PER_TRANSFER)+1)
    return min(32, n+n%2)


class Gait(StrictModel):
    """A step is one transfer of load. Distances are fractions of measured leg reach."""
    steps: Annotated[StrictInt, Field(ge=3, le=32)] = 4
    stride: Annotated[StrictFloat, Field(ge=0, le=.78, allow_inf_nan=False)] = .63
    lift: Annotated[StrictFloat, Field(ge=.04, le=.18, allow_inf_nan=False)] = .092
    swing: Annotated[StrictFloat, Field(ge=0, le=36, allow_inf_nan=False)] = 19.
    turn: Annotated[StrictFloat, Field(ge=-180, le=180, allow_inf_nan=False)] = 0.
    lead: Literal["left", "right", "auto"] = "auto"

    @model_validator(mode="after")
    def valid(self) -> Self:
        if self.stride == 0 and not self.turn:
            raise ValueError("a stationary pivot needs a turn angle")
        if abs(self.turn) > MAX_TURN_PER_TRANSFER*(self.steps-1):
            raise ValueError("too much turn per step, add steps")
        return self

    def fields(self):
        return [token for k, v in self.model_dump().items() for token in (k, str(v))]

    def first(self, loaded="l"):
        """Finish with the occupied side in front unless the author specifies the lead."""
        if self.lead != "auto":
            return 1 if self.lead == "left" else -1
        return (1 if loaded == "l" else -1) * (1 if self.steps % 2 else -1)

    def sample(self, u, first):
        k = np.clip(np.asarray(u, float), 0., 1.)*self.steps
        edge = np.minimum(k, self.steps-k)
        ramp = np.minimum(edge, 1.)
        # Integral of cubic velocity. Starts and finishes at rest.
        travel = np.where(edge < 1., ramp**3*(1-.5*ramp), edge-.5)
        travel = np.where(k > self.steps/2, self.steps-1-travel, travel)
        envelope = ramp*ramp*(3-2*ramp)
        opposite = -first*np.cos(np.pi*k)*envelope
        weight = -first*np.sin(np.pi*k)*envelope
        return k, travel, opposite, weight, envelope


def transfer(u):
    """Move the foot only after lifting. Horizontal jerk and vertical clearance
    share one clock, with zero horizontal velocity and acceleration at contact.
    """
    u = np.clip(u, 0., 1.)
    return u**3 * (10 + u*(6*u - 15)), 16*u**2*(1-u)**2


def swing_fraction(step):
    # Reserve 16% of a step for double support, centred at the transfer.
    return np.clip((step - .08)/.84, 0., 1.)


def gait_fields(tokens):
    if len(tokens) % 2 or len(set(tokens[::2]))*2 != len(tokens):
        raise ValueError("expected unique gait parameter/value pairs")
    return {name: (int(x) if name == "steps" else x if name == "lead" else float(x))
            for name, x in zip(tokens[::2], tokens[1::2])}


def new_gait(tokens):
    fields = gait_fields(tokens)
    if "turn" in fields and "steps" not in fields:
        fields["steps"] = _cycle_steps(fields["turn"], Gait.model_fields["steps"].default)
    return Gait(**fields)


def carried_side(program):
    return next((p.socket[-1] for p in program.parts if p.kind == "rigid_held" and p.socket), None)


def coordinated(program):
    return any(p.gait for p in program.phases)


def schedule(program, times):
    """Yield sampled locomotion windows on the same clock used by score and support."""
    phases, duration = program.motion_phases()
    for phase, intent in zip(program.phases, phases):
        if phase.gait:
            start, end = intent.start_fraction*duration, intent.end_fraction*duration
            mask = (times >= start-1.e-7) & (times <= end+1.e-7)
            g = phase.gait
            first = g.first(carried_side(program) or "l")
            yield phase, mask, first, g.sample((times[mask]-start)/(end-start), first)


def walking_beats(phase, part, ready):
    """The held hand has less excursion, with the same phase as the free shoulder."""
    gait = phase.gait
    first = gait.first(part.socket[-1])
    side = 1 if part.socket == "hand_l" else -1
    u = np.arange(1, gait.steps, dtype=float)/gait.steps
    signal = side*gait.sample(u, first)[2]
    # Scale the lever excursion in units of arm length. Long upright tools
    # keep their original direction, including the authored roll.
    for index, (t, amount) in enumerate(zip(u, signal), 1):
        grip = np.array(ready.grip)
        grip[1] -= .46*np.sin(np.radians(gait.swing))*amount
        grip[2] += .035*abs(amount)*gait.swing/19
        yield ready.model_copy(update=dict(phase=phase.id, name=f"stride{index}", t=float(t), grip=tuple(grip)))


def coordinate_body(program, rig, clip, *, whole_body=False):
    """Author locomotor roles before the constrained tool arm and leg solves."""
    if not whole_body and not coordinated(program):
        if any(t.channel == "jump.drive" for t in program.tracks):
            raise ValueError("jump.drive requires a coordinated gait or program perform")
        return clip
    q = clip.rotations.copy()
    times = np.arange(clip.frames)/clip.fps
    loaded = carried_side(program)
    n = clip.frames
    body = np.zeros((n, 7))
    for phase, mask, first, (k, distance, opposite, weight, envelope) in schedule(program, times):
        g = phase.gait
        # The pelvis follows the leading foot. The shoulder girdle faces the
        # opposite way. Dividing among spinal links keeps the gaze stable.
        body[mask] = np.column_stack((opposite, weight, envelope,
                                     g.swing*opposite, np.zeros_like(k),
                                     np.sin(np.pi*k*2)*envelope,
                                     np.full_like(k, g.turn/(g.steps-1))*envelope))
    phases, duration = program.motion_phases()
    for phase in phases:
        if phase.intent.action != "jump":
            continue
        u = (times/duration-phase.start_fraction)/(phase.end_fraction-phase.start_fraction)
        # A single windup, lift and absorption with zero speed at both joins.
        from .controls import _sample, control
        fractions = np.clip(u, 0., 1.)
        values = control(program, phase.name, phase.intent.target, "jump.drive", fractions)
        if values is None:
            values = _sample(tuple(map(tuple, COORDINATION["jump_drive"])), fractions, "value")
        body[:, 4] += values
    forward, sway, move, sweep, spring, nod, curve = body.T
    ids = {name:i for i,name in enumerate(clip.joint_ids)}
    def rot(axis, degrees):
        return axis_angle_to_quat(np.array(axis, float), np.broadcast_to(np.radians(degrees), n))
    def drive(name, x=0., y=0., z=0.):
        if name in ids:
            q[:, ids[name]] = quat_multiply(rot([0,0,1],z),
                                            quat_multiply(rot([1,0,0],x),rot([0,1,0],y)))
    # A sparse linear map for the unconstrained pose. Its only inputs are
    # the shared phase signals and measured limb geometry.
    signals = dict(bias=1., moving=move, sway=sway, opposite=forward,
                   bounce=nod, steering=curve, drive=spring)

    def angle(role, axis):
        return sum((gain * signals[k] for k,gain in COORDINATION[role].get(axis, {}).items()), 0.)

    def pose(name, role, *, share=1, mirror=1, yaw_sign=1):
        drive(name, angle(role,"pitch")/share, mirror*angle(role,"roll")/share,
              yaw_sign*angle(role,"yaw")/share)

    pose("pelvis", "pelvis")
    spine = [j for j in ("spine_01","spine_02","chest") if j in ids]
    for j in spine:
        pose(j, "spine", share=len(spine))
    for j in ("neck", "head"):
        pose(j, "gaze")
    bind = rest_world(rig)
    lookup = {j.joint_id:i for i,j in enumerate(rig.joints)}
    for side, s in (("l",1),("r",-1)):
        pose("clavicle_"+side, "clavicle", mirror=s)
        if side == loaded and program.motion:
            continue
        arm, elbow, wrist = ("upper_arm_"+side,"lower_arm_"+side,"hand_"+side)
        if not {arm, elbow, wrist} <= ids.keys():
            raise ValueError("walk needs both complete arm chains")
        hinge = rig.joint(elbow)
        if hinge.kind != "revolute" or hinge.axis is None:
            raise ValueError("walk needs an identified elbow axis")
        # Measure the rest splay. A digitized A-pose can have very different
        # shoulders from a fitted, arms-down reference.
        lever = bind[lookup[wrist],:3,3]-bind[lookup[arm],:3,3]
        lateral = np.degrees(np.arctan2(s*lever[0], -lever[2]))
        signals.update(swing=s*sweep, splay=lateral)
        pose(arm, "free_arm", mirror=s, yaw_sign=s)
        bend = np.clip(angle("elbow","flex"), np.degrees(hinge.lower), np.degrees(hinge.upper))
        q[:,ids[elbow]] = rot(hinge.axis, bend)
        pose(wrist, "wrist")
    return replace(clip, rotations=q)



def audit_walk(program, rig, clip):
    """Measure the solved walk, independently of its requested joint curves.

    Use the local navigation frame so a turn or net forward motion can't
    masquerade as counter-swing. Joint excursions are relative to the parent.
    """
    from ..articulation.motion import clip_world

    times = np.arange(clip.frames) / clip.fps
    world = clip_world(rig, clip)
    index = {j.joint_id: i for i, j in enumerate(rig.joints)}
    report = {"phases": {}, "issues": []}
    for phase, mask, _, _ in schedule(program, times):
        def point(name):
            return world[mask, index[name], :3, 3]

        def angle_range(name):
            q = clip.rotations[mask, clip.joint_ids.index(name)]
            # Twice the geodesic deviation from the initial position is
            # inaccurate for asymmetric motion. Use a farthest pair instead.
            a = np.argmin(abs(q @ q[0]))
            return float(2*np.degrees(np.arccos(np.clip(abs(q @ q[a]).min(), 0, 1))))

        if mask.sum() < phase.gait.steps*2:
            raise ValueError("insufficient samples to inspect gait")
        hip = point("pelvis")
        measurement = {"arms": {}, "pelvis_deg": angle_range("pelvis")}
        report["phases"][phase.id] = measurement
        if measurement["pelvis_deg"] < 1.:
            report["issues"].append(f"{phase.id} has a fixed pelvis")
        for side in ("l", "r"):
            upper, elbow, wrist = ("upper_arm_"+side, "lower_arm_"+side, "hand_"+side)
            loaded = side == carried_side(program)
            length = sum(np.linalg.norm(rig.joint(j).translation) for j in (elbow, wrist))
            travel = (point(wrist)-hip)[:, 1]
            foot = (point("foot_"+side)-hip)[:, 1]
            corr = float(np.corrcoef(travel, foot)[0, 1]) if min(np.std(travel), np.std(foot)) > 1e-6 else None
            arm = dict(loaded=loaded, upper_arm_deg=angle_range(upper), elbow_deg=angle_range(elbow),
                       wrist_travel_m=float(np.ptp(travel)), same_side_foot_correlation=corr)
            measurement["arms"][side] = arm
            # Occupied hands can hold a guard or track an authored prop.
            # Turning in place does not require appreciable sagittal foot travel.
            if not loaded and phase.gait.swing:
                if (arm["upper_arm_deg"] < phase.gait.swing or
                        arm["wrist_travel_m"] < .5*length*np.sin(np.radians(phase.gait.swing))):
                    report["issues"].append(f"{phase.id} lacks requested free arm swing on {side}")
                if phase.gait.stride >= .2 and not phase.gait.turn and (corr is None or corr >= 0):
                    report["issues"].append(f"{phase.id} lacks opposition of {wrist} and foot_{side}")
    report["passed"] = not report["issues"]
    return report



class Segment(StrictModel):
    """A planner can choose intent, never joints, meshes or a different actor."""
    action: Literal["walk", "turn"]
    steps: Annotated[StrictInt, Field(ge=3, le=32)]
    seconds: Annotated[StrictFloat, Field(gt=0, le=60)]
    degrees: Annotated[StrictFloat, Field(ge=-180, le=180)]

    @classmethod
    def spoken(cls, clause):
        """Recognize a complete instruction, or defer the entire request to the planner."""
        import re

        match = re.fullmatch(
            r"(?:walk(?: forward| again)?|turn (left|right)(?: (\d+(?:\.\d+)?) ?(?:degrees?|°))?)"
            r"(?:(?: in)? (\d+) steps)?(?: (?:in|over|for) (\d+(?:\.\d+)?) seconds?)?", clause)
        if not match:
            return None
        direction, angle, count, seconds = match.groups()
        degrees = (float(angle or 90) if direction else 0.) * (-1 if direction == "right" else 1)
        if seconds and not 0. < float(seconds) <= 60.:
            raise ValueError("each move must take more than zero and at most 60 seconds")
        # Choose complete left/right cycles at a common cadence, preserving
        # explicit counts. Longer turns may need more load transfers.
        steps = int(count) if count else _cycle_steps(degrees, round(float(seconds)/.4) if seconds else 6)
        return cls(action="turn" if direction else "walk", steps=steps, degrees=degrees,
                   seconds=float(seconds) if seconds else .4*steps)


class Directions(StrictModel):
    segments: list[Segment] = Field(max_length=16)
    unresolved: str = Field(max_length=300)


def directions(request, template, model_factory=None):
    """Replace only an unarmed ground route. Recognize complete commands offline."""
    import re

    from .program import Phase, Program

    if (not request.strip() or len(request)>2000 or template.tracks or template.motion
            or template.anatomy or any(p.action != "walk" for p in template.phases)):
        raise ValueError("use a short request on a plain ground route or its resting body")
    root = next(p for p in template.parts if not p.parent)
    quad = root.shape == "drake"
    if root.kind != "skin" or (len(template.parts) != 1 and not (
            quad and len(template.parts)==2 and
            any(p.socket == "shoulders" and p.shape == "membrane" for p in template.parts))):
        raise ValueError("use a single skin or a winged drake")
    rows = []
    for clause in re.split(r"\s*(?:,\s*(?:then )?|\bthen\b)\s*", request.lower().strip().rstrip(".")):
        row = Segment.spoken(clause)
        if row is None:
            if model_factory is None:
                raise ValueError("unrecognized route, specify direction, steps and duration")
            client, model = model_factory()
            result = client.request(
                model=model, response_model=Directions, temperature=0, max_attempts=2,
                messages=[{"role":"system","content":
                    "Plan only ordered forward walks or turns on the spot. Steps are load transfers. "
                    "Choose even counts from 4 to 32, no more than four per second. Degrees are "
                    "zero for walking, positive left or negative right on a turn, at most 20 per "
                    "transfer after the first. If omitted, use six steps and .4 seconds per step. "
                    "If any part cannot be represented, return no segments and explain in unresolved. "
                    "Otherwise return all segments with unresolved empty."},
                    {"role":"user","content":request}])
            if result.unresolved or not result.segments:
                raise ValueError("unresolved route: "+result.unresolved)
            rows = result.segments
            break
        rows.append(row)
    phases = []
    for i, row in enumerate(rows, 1):
        pivot = row.action=="turn"
        if (bool(row.degrees) != pivot or quad and (row.steps < 4 or row.steps%2)):
            raise ValueError("turns require a nonzero heading change and drakes need even steps")
        g = Gait(steps=row.steps, turn=row.degrees, stride=0. if pivot else .54,
                 lift=.08 if pivot else .09, swing=12 if pivot else 18)
        phases.append(Phase(id=f"{row.action}{i}", words=row.action, target=root.id,
                            action="walk", seconds=row.seconds, gait=g))
    if sum(p.seconds for p in phases)>60:
        raise ValueError("split ground routes longer than one minute")
    return Program.model_validate({**template.model_dump(), "phases":phases})
