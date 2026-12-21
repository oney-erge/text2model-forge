"""A portable, actor-independent performance with weighted objectives and hard bounds."""
from __future__ import annotations

from hashlib import sha256
import json
import math
from pathlib import Path
import re

from .controls import CHANNELS, Track, validate_clock
from .locomotion import Segment, gait_fields, new_gait
from .program import Phase, Program, WeaponMotion, SHAPE_PROFILE
from .syntax import _beat, _rows, _track

# These are maximum delivery tolerances. A score can tighten a bound but cannot
# disable the ordinary grip, anatomical, support or collision checks.
LIMITS = {"sole.slip": (3., "mm"), "mount.drift": (1., "mm"),
          "blade.rms": (3., "deg"), "grip.rms": (.05, "arm")}
# Optional limits require a specific actuator, contact or measured surface.
# A missing measurement must never read as zero error.
OPTIONAL_LIMITS = {"edge.max": (45., "deg"), "cloth.stretch": (20., "pct"),
                   "sole.height": (3., "mm"), "wrist.free": (45., "deg")}
ALL_LIMITS = {**LIMITS, **OPTIONAL_LIMITS}
PREFERENCES = {"measured": .8, "authored": .2}
ACTIONS = {"walk": "walk", "turn": "walk", "strike": "swing", "wait": "wait", "jump": "jump"}
SPOKEN_SECONDS = {"strike": 1.35, "wait": .65, "jump": 1.6}
EXTRA = {"strike": {"stagger": "stance.stagger"}, "jump": {"height": "jump.height", "tuck": "jump.tuck"}}


def _words(text, *, equipped=None):
    """Accept only complete clauses. Other requests need an explicit plan."""
    words = re.sub(r"^open and (?=grip\b)", "", " ".join(text.lower().split()).removesuffix("."))
    clauses = re.split(r"\s*(?:,\s*(?:(?:and )?then |and )?|\b(?:and then|then|and)\b)\s*", words)
    target = r"(?: (?:the |my )?(" + "|".join(map(re.escape, SHAPE_PROFILE)) + r"|weapon|tool|it))?"

    def accepts(verbs, clause):
        match = re.fullmatch(r"(?:"+verbs+r")"+target, clause)
        if not match:
            return False
        named = match[1]
        if equipped and named in SHAPE_PROFILE and named != equipped:
            raise ValueError(f"requested {named}, but this actor holds a {equipped}")
        return True

    if accepts("grip|grab", clauses[0]):
        clauses.pop(0)
    if clauses and accepts("release|drop", clauses[-1]):
        clauses.pop()
    lines = ["performance 1", "grip"]
    for i, clause in enumerate(clauses, 1):
        segment = Segment.spoken(clause)
        if segment:
            verb = segment.action
            angle = f" {segment.degrees:g}" if verb == "turn" else ""
            lines.append(f"{verb} {verb}{i} {segment.seconds:.12g}{angle} steps {segment.steps}")
            continue
        # Normalise a named swing only after checking the actor's held tool.
        swing = re.fullmatch(r"(swing.*?)((?: for| in| over)? \d+(?:\.\d+)? (?:seconds?|s))?", clause)
        if swing and accepts("swing", swing[1]):
            clause = "strike"+(swing[2] or "")
        match = re.fullmatch(r"(strike|attack|jump|wait|pause|rest)"
                             r"(?:(?: for| in| over)? (\d+(?:\.\d+)?) (?:seconds?|s))?", clause)
        if not match:
            raise ValueError(f"unknown or misplaced instruction {clause!r}, specify each action in order")
        verb, seconds = match.groups()
        verb = "jump" if verb == "jump" else "wait" if verb in {"pause","wait","rest"} else "strike"
        lines.append(f"{verb} {verb}{i} {seconds or SPOKEN_SECONDS[verb]}")
    return "\n".join([*lines, "release"])


def _number(s):
    v = float(s)
    if not math.isfinite(v):
        raise ValueError("expected a finite number")
    return v


def _parse(text, *, equipped=None):
    if not isinstance(text, str) or not 0 < len(text) <= 4096:
        raise ValueError("enter up to 4096 characters of directions or one performance")
    rows = list(_rows(text))
    if rows and rows[0][1] != "performance":
        rows = list(_rows(_words(text, equipped=equipped)))
    if not rows or rows[0][1:] != ("performance", ["1"]):
        raise ValueError("start the score with performance 1")
    limits, weights, scoped = {}, {}, {}
    steps, lines, tracks, beats = [], [], [], []
    started = False
    for line, verb, args in rows[1:]:
        try:
            if not started:
                if verb == "prefer":
                    name, raw, *scope = args
                    v = _number(raw)
                    if name not in PREFERENCES or not 0 <= v <= 1:
                        raise ValueError("specify each measured or authored weight once in [0,1]")
                    if scope:
                        if len(scope)!=2 or scope[0]!="on" or scope[1] in scoped:
                            raise ValueError("use one prefer SOURCE WEIGHT on PHASE per action")
                        scoped[scope[1]] = v if name=="measured" else 1.-v
                    elif name in weights:
                        raise ValueError("duplicate motion preference")
                    else:
                        weights[name] = v
                elif verb == "require":
                    metric, raw, unit = args
                    v = _number(raw)
                    if (metric not in ALL_LIMITS or metric in limits or unit != ALL_LIMITS[metric][1]
                            or not 0 < v <= ALL_LIMITS[metric][0]):
                        raise ValueError(f"invalid or duplicate constraint, allowed maximums {ALL_LIMITS}")
                    limits[metric] = v
                elif verb == "grip" and not args:
                    started = True
                else:
                    raise ValueError("expected a preference, constraint or grip")
                continue
            if verb == "release" and not args and line == rows[-1][0]:
                break
            if verb in ("track", "beat"):
                phase = next((p for p, _ in steps if args and p.id == args[0]), None)
                if phase is None:
                    raise ValueError("declare the phase before its curve")
                if verb == "beat":
                    pose = _beat(args)
                    if phase.action != "swing":
                        raise ValueError("use beats on strikes and tracks for other phases")
                    beats.append(pose)
                    lines.append(" ".join(map(str, ("beat",pose.phase,pose.name,pose.t,"grip",*pose.grip,
                                                    "aim",*pose.aim,"turn",pose.turn,"sink",pose.sink,
                                                    "lean",pose.lean))))
                else:
                    curve = _track(args)
                    spec = CHANNELS[curve.channel]
                    role = {"body":"body", "weapon":"weapon", "cloth":"cape"}.get(spec["target"])
                    if (phase.action not in spec["actions"] or curve.part != role
                            or spec["rule"] == "constant"):
                        raise ValueError("incompatible track, set stagger, height and tuck on the action")
                    if any(t.address == curve.address for t in tracks):
                        raise ValueError("duplicate physical track")
                    tracks.append(curve)
                    lines.append(curve.line())
                continue
            if verb not in ACTIONS:
                raise ValueError("use walk, turn, strike, jump or wait between grip and release")
            name, span, *params = args
            seconds = _number(span)
            if seconds < (.1 if verb == "wait" else .4):
                raise ValueError("action duration is too short")
            g, controls = None, {}
            words = [verb, name, str(seconds)]
            if verb in ("walk", "turn"):
                if verb == "turn":
                    yaw, *params = params
                    params = ["stride", "0", "turn", yaw, *params]
                params = gait_fields(params)
                if "stride" not in params:
                    params["stride"] = .54
                params.setdefault("swing", 12. if verb == "turn" else 18.)
                params.setdefault("lift", .08 if verb == "turn" else .09)
                g = new_gait([str(a) for kv in params.items() for a in kv])
                if g.steps > 4*seconds or verb == "walk" and g.stride == 0:
                    raise ValueError("allow at least 0.25 seconds per step and use turn for a pivot")
                if verb == "turn":
                    words.append(str(g.turn))
                for k, v in g.model_dump().items():
                    if verb != "turn" or k not in {"turn", "stride"}:
                        words.extend((k, str(v)))
            else:
                if len(params)%2:
                    raise ValueError("expected parameter and value pairs")
                for k, raw in zip(params[::2],params[1::2]):
                    if k not in EXTRA.get(verb, {}) or k in controls:
                        raise ValueError(f"unknown or duplicate {verb} parameter {k}")
                    controls[k] = _number(raw)
                if verb == "jump":
                    controls.setdefault("height", .14)
                for k, value in controls.items():
                    channel = EXTRA[verb][k]
                    lo, hi = CHANNELS[channel]["range"]
                    if not lo <= value <= hi:
                        raise ValueError(f"{k} must be in [{lo}, {hi}]")
                    words.extend((k, str(value)))
            phase = Phase(id=name, seconds=seconds, target="tool" if verb=="strike" else "body",
                          words=verb, action=ACTIONS[verb], gait=g)
            if any(p.id == name for p, _ in steps):
                raise ValueError(f"duplicate phase {name}")
            steps.append((phase, controls))
            lines.append(" ".join(words))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"line {line} ({verb}) {exc}") from exc
    else:
        raise ValueError("end the performance with release")
    if not 1 <= len(steps) <= 16 or sum(p.seconds for p,_ in steps) > 20:
        raise ValueError("use 1 to 16 actions totalling at most 20 seconds")
    # Validate the order even before a weapon profile is available.
    WeaponMotion(part="weapon", profile="auto", beats=beats)
    validate_clock({p.id:p for p,_ in steps}, tracks)
    if not weights:
        weights = PREFERENCES.copy()
    if len(weights) == 1:
        missing, = set(PREFERENCES)-weights.keys()
        weights[missing] = 1.-sum(weights.values())
    if not sum(weights.values()):
        raise ValueError("at least one motion preference must have positive weight")
    if set(scoped) - {p.id for p,_ in steps if p.gait or p.action=="jump"}:
        raise ValueError("a scoped preference needs a named walk, turn or jump")
    for track in tracks:
        if track.channel == "jump.drive":
            if scoped.get(track.phase, 0.) != 0.:
                raise ValueError("an explicit jump drive conflicts with measured timing on that phase")
            scoped[track.phase] = 0.
    if "edge.max" in limits and not any(p.action=="swing" for p,_ in steps):
        raise ValueError("edge.max requires a strike")
    constraints = [dict(metric=k,limit=limits.get(k,v),unit=u) for k,(v,u) in ALL_LIMITS.items()
                   if k in LIMITS or k in limits]
    score = "\n".join(["performance 1", *(f"prefer {k} {weights[k]}" for k in PREFERENCES),
                       *(f"prefer measured {v} on {name}" for name,v in sorted(scoped.items())),
                       *("require {metric} {limit} {unit}".format(**c) for c in constraints),
                       "grip", *lines, "release", ""])
    if len(score) > 4096:
        raise ValueError("expanded performance exceeds 4096 characters, split it into shorter takes")
    total = sum(p.seconds for p,_ in steps)
    phases = []
    time = 0.
    for p, _ in steps:
        phases.append(dict(id=p.id, verb=p.words, action=p.action, start=time/total, end=(time+p.seconds)/total,
                           turn=p.gait.turn if p.gait else 0.))
        if p.id in scoped:
            phases[-1]["measured"] = scoped[p.id]
        time += p.seconds
    return (steps, tracks, beats), dict(source=text, score=score, phases=phases, preferences=weights,
                       seconds=total, constraints=constraints, score_sha256=sha256(score.encode()).hexdigest(),
                       source_text_sha256=sha256(text.encode()).hexdigest())


def describe_performance(text: str, *, actor=None) -> dict:
    """Resolve a complete score without loading the avatar or a model."""
    if actor is not None:
        from .syntax import parse
        design = parse(actor)
        bound = binding_program(design)
        recipe, info = _parse(text, equipped=bound.parts[1].shape)
        program = _bind(bound, recipe, design=design)
        validate_requirements(program, info)
        info.update(actor=design.asset, actor_sha256=sha256(actor.encode("utf-8")).hexdigest())
        return info
    return _parse(text)[1]


def validate_requirements(program, info):
    """Check declared physical quantities against the actual actor before solving."""
    from .weapon_mechanics import EDGED
    required = {row["metric"] for row in info["constraints"]}
    if "cloth.stretch" in required and not any(p.kind=="cloth" for p in program.parts):
        raise ValueError("cloth.stretch requires a simulated garment")
    prop = next(p for p in program.parts if p.id==program.motion.part)
    if "edge.max" in required and prop.shape not in EDGED:
        raise ValueError("edge.max requires a tool with a cutting edge")


def propose_performance(request, model_factory):
    """A draft cannot build, select an actor or approve a take.

    request_check matches supported instructions against the deterministic parser.
    Free prose always needs review. Numeric seconds, step counts and angles can
    disprove a draft, but matching numbers cannot prove action order, intent or
    quantities spelled out in words.
    """
    from pydantic import Field
    from ..schemas import StrictModel

    class Proposal(StrictModel):
        score: str = Field(max_length=4096)
        unresolved: str = Field(max_length=500)

    if not request.strip() or len(request) > 4096:
        raise ValueError("supply a nonempty request up to 4096 characters")
    grammar = """Translate the user's directions into executable motion instructions.
Return the lines of code in score. Leave unresolved empty for supported actions.
If any instruction cannot be expressed, leave score empty and name that instruction in unresolved.
Preserve the requested actions in order, including repeated actions. Never add actions.
Always wrap the actions with grip and release. A pivot is an in-place turn.
The user need only name the actions. Invent unique phase IDs and apply the timing defaults.
Omit optional weights, limits, tracks and controls unless the user explicitly requests them.
Only one already fitted handheld tool is available. No editing the character or environment.
First line: performance 1
Optional lines before grip: prefer measured WEIGHT or prefer authored WEIGHT (0 to 1).
Optionally append 'on ID' for a specific walk, turn or jump. Only one override per phase.
Hard maxima may only be tightened with 'require METRIC VALUE UNIT'. Available maxima: """
    grammar += json.dumps(ALL_LIMITS if any(k in request for k in OPTIONAL_LIMITS) else LIMITS)
    grammar += """
Next line: grip
Then 1 to 16 actions totalling at most 20 seconds. ID is a unique lower-case identifier.
walk ID SECONDS steps COUNT [stride LEG_FRACTION] [swing DEGREES]
turn ID SECONDS SIGNED_DEGREES steps COUNT
strike ID SECONDS [stagger SIGNED_LEG_FRACTION]
jump ID SECONDS [height BODY_FRACTION] [tuck BODY_FRACTION]
wait ID SECONDS
Brackets mean optional. Do not print brackets. Default strike 1.35 s, jump 1.6 s, height .14.
Use 3 to 32 steps. SECONDS is total duration, independent of the number of steps.
Copy requested seconds exactly. If omitted, use 0.4 seconds times the step count.
Turning left always needs a positive angle. Turning right always needs a minus sign.
Use at most 180 degrees and at most 20 degrees per step after the first. Turns are in place.
For explicit controls only, after the phase use 'track ID TARGET CHANNEL UNIT 0 0 .5 VALUE 1 0'.
Use the units and ranges below. A turn uses walk controls and strike uses swing.
Last line: release
Channels: """
    grammar += json.dumps({k: {x: v[x] for x in ("target","actions","range","unit")}
                           for k,v in CHANNELS.items() if v["target"] in {"body","weapon"}
                           and v["rule"]!="constant" and set(v["actions"]) & set(ACTIONS.values())})
    examples = (
        ("Step forward 5 times in 1.8 seconds. Turn right 75 degrees in 5 steps over 2.1 seconds.",
         "performance 1\ngrip\nwalk approach 1.8 steps 5\nturn face 2.1 -75 steps 5\nrelease", ""),
        ("Pivot left by 45 degrees in 5 steps and strike twice.",
         "performance 1\ngrip\nturn pivot 2 45 steps 5\nstrike first 1.35\nstrike second 1.35\nrelease", ""),
        ("Jump, pause for a second and take eight steps forward over 4 seconds.",
         "performance 1\ngrip\njump vault 1.6\nwait settle 1\nwalk depart 4 steps 8\nrelease", ""),
        ("Wait, then become invisible.", "", "become invisible"),
        ("Take 3 steps. Pivot right by 30 degrees in 4 steps, then hold still 0.8 seconds.",
         "performance 1\ngrip\nwalk enter 1.2 steps 3\nturn look 1.6 -30 steps 4\nwait hold 0.8\nrelease", ""),
    )
    messages = [{"role":"system","content":grammar}]
    for directions, score, unresolved in examples:
        messages.extend([{"role":"user","content":directions},
                         {"role":"assistant","content":json.dumps(dict(score=score, unresolved=unresolved))}])
    messages.append({"role":"user","content":request})
    # A legal right turn and a legal left turn are different instructions.
    # Compare the physical meaning independent of names invented for spoken phases.
    def physical(recipe, info):
        steps, tracks, beats = recipe
        phases = [(p.words, p.seconds, p.gait, controls, row.get("measured"))
                  for (p, controls), row in zip(steps, info["phases"], strict=True)]
        return phases, tracks, beats, info["preferences"], info["constraints"]

    expected = None
    if request.lstrip().startswith("performance "):
        expected = _parse(request)
    else:
        try:
            literal = _words(request)
        except ValueError:
            pass  # Free-form prose has no independent interpretation to compare.
        else:
            expected = _parse(literal)

    def missing_quantity(recipe, info):
        # Quantities in the same clause can identify a phase even when the
        # action is expressed in unfamiliar words. This is a partial check.
        steps, tracks, beats = recipe
        facts = {p.id: {"second": [p.seconds], "step": [p.gait.steps] if p.gait else [],
                        "degree": [abs(p.gait.turn), p.gait.swing] if p.gait else [],
                        "heading": [p.gait.turn] if p.gait and p.gait.turn else []} for p, _ in steps}
        for track in tracks:
            if track.unit == "deg":
                facts[track.phase]["degree"].extend(abs(y) for _, y in track.keys)
        for beat in beats:
            facts[beat.phase]["degree"].extend([abs(beat.turn), abs(beat.lean)])
        labels = {"second": "SECONDS", "step": "COUNT", "heading": "SIGNED_DEGREES", "degree": "angle"}
        for clause in re.split(r"[,;!?\n]|\.(?!\d)|\b(?:then|and)\b", request.lower()):
            sides = set(re.findall(r"\b(?:left|right)\b", clause))
            anchors = []
            for match in re.finditer(r"(?<![\w.])(\d*\.?\d+)\s*(second|step|degree)s?\b", clause):
                number, unit = float(match[1]), match[2]
                if unit == "degree" and len(sides) == 1 and any(row["heading"] for row in facts.values()):
                    unit = "heading"
                    number *= -1 if "right" in sides else 1
                matches = {k for k, row in facts.items() if any(math.isclose(number, x) for x in row[unit])}
                if unit == "second" and math.isclose(number, info["seconds"]):
                    continue
                anchors.append((unit, number, match[0], matches))
            # Avoid imposing a shared phase on a clause spanning several times.
            distinct = len({unit for unit, *_ in anchors}) == len(anchors)
            for unit, number, text, matches in sorted(anchors, key=lambda item: len(item[-1])):
                candidates = {k for k, row in facts.items() if row[unit]}
                if distinct:
                    for other, _, _, found in anchors:
                        if other != unit and found:
                            candidates &= found
                if not matches or len(candidates) == 1 and not candidates.intersection(matches):
                    target = f" in phase {next(iter(candidates))}" if len(candidates) == 1 else ""
                    return text, f"Set {labels[unit]} to {number:g}{target}."

    client, model = model_factory()
    for attempt in range(2):
        draft = client.request(model=model, response_model=Proposal, max_attempts=2, temperature=0,
                               messages=messages)
        if draft.unresolved.strip() or not draft.score.strip().startswith("performance 1"):
            raise ValueError("unresolved performance request: "+(draft.unresolved or "missing score"))
        actual, result = _parse(draft.score)
        if expected:
            if physical(actual, result) != physical(*expected):
                raise ValueError("the proposed score changed the requested motion or rules. Use --check without --propose.")
        elif mismatch := missing_quantity(actual, result):
            missing, target = mismatch
            if attempt:
                raise ValueError(f"the proposed score omitted {missing}. Specify the motion in Forge.")
            correction = (f"The score is missing {missing} from my directions. {target} "
                          "Duration is the first number after the phase ID. "
                          "Keep every action and ID. Do not add lines. Return the complete corrected score.")
            messages.extend([{"role":"assistant", "content":draft.model_dump_json()},
                             {"role":"user", "content":correction}])
            continue
        return dict(result, request=request, status="draft", model=model,
                    request_check="matched" if expected else "needs_review")


def binding_program(design):
    """Resolve the fitted components of a static actor, deferring simulated surfaces."""
    if design.phases or design.motion or design.anatomy or design.tracks:
        raise ValueError("the actor file holds only the character and equipment, keep actions in the score")
    body = [p for p in design.parts if p.kind=="skin"]
    tools = [p for p in design.parts if p.kind=="rigid_held"]
    fabric = [p for p in design.parts if p.kind=="cloth"]
    if (len(body)!=1 or len(tools)!=1 or len(fabric)>1 or len(design.parts)!=2+len(fabric)
            or body[0].parent or tools[0].parent!=body[0].id):
        raise ValueError("equip one skinned actor with a handheld tool and optionally one cape")
    for cape in fabric:
        if (cape.parent!=body[0].id or cape.socket!="chest" or not re.search(r"\bcape\b", cape.shape, re.I)
                or not re.fullmatch("#[0-9a-fA-F]{6}", cape.paint)):
            raise ValueError("use a chest-pinned cape with a six-digit #RRGGBB material")
    return Program.model_validate({**design.model_dump(), "parts":[body[0],tools[0]],
        "phases":[Phase(id="hold", action="wait", target=body[0].id,
                        seconds=SPOKEN_SECONDS["wait"], words="Hold")],
        "motion":WeaponMotion(part=tools[0].id, profile="auto", beats=[])})


def _bind(bound, recipe, *, design=None):
    steps, curves, beats = recipe
    if not bound.motion:
        raise ValueError("this score requires a fitted handheld prop")
    body, = [p.id for p in bound.parts if p.kind=="skin"]
    phases, tracks = [], []
    for p, values in steps:
        phases.append(p.model_copy(update={"target":bound.motion.part if p.action=="swing" else body}))
        for k, value in values.items():
            channel = EXTRA[p.words][k]
            tracks.append(Track(phase=p.id, part=body, channel=channel, unit=CHANNELS[channel]["unit"],
                                keys=((0.,value),(1.,value))))
    roles = {"weapon":bound.motion.part, "body":body}
    parts = list(bound.parts)
    if design is not None:
        neutral = binding_program(design)
        if (neutral.asset!=bound.asset or neutral.parts!=bound.parts or neutral.brief!=bound.brief
                or neutral.reference_sha256!=bound.reference_sha256):
            raise ValueError("actor or fitted equipment changed, rebuild the binding")
        for part in design.parts:
            if part.kind=="cloth":
                roles["cape"] = part.id
                parts.append(part)
    if any(t.part not in roles for t in curves):
        raise ValueError("a cape track needs a chest-pinned cape on this actor")
    tracks.extend(t.model_copy(update={"part":roles[t.part]}) for t in curves)
    motion = WeaponMotion(part=bound.motion.part, profile=bound.motion.profile, beats=beats)
    return Program.model_validate({**bound.model_dump(), "parts":parts, "phases":phases, "tracks":tracks, "motion":motion})


def audit_delivery(info, program, source, result, report, rig):
    """Measure a skin with the delivered glTF ancestors, not just local leg IK."""
    import numpy as np
    from ..articulation.motion import rest_world
    from .handling import _world
    from .timing import _read
    from .transfer import TO_SOLVER
    from .walk_contact import foot_surfaces

    clip = _read(result, program.asset)
    event, = [e for e in report["events"] if e["phase"]=="perform"]
    local = np.linspace(0., info["seconds"], 2*(info["motion_samples"]-1)+1)
    times = event["start"]+local*(event["end"]-event["start"])/info["seconds"]
    nodes = {clip.doc["nodes"][i]["name"]:i for i in clip.doc["skins"][0]["joints"]}
    feet, _ = foot_surfaces(source, rig)
    skin = np.zeros((len(times),len(rig.joints),4,4))
    inverse = np.linalg.inv(rest_world(rig))
    for index in np.unique(np.concatenate([foot._coefficients[0] for foot in feet])):
        pos, rot = _world(clip, nodes[rig.joints[index].joint_id], times)
        skin[:,index,:3,:] = TO_SOLVER @ np.concatenate((rot, pos[...,None]), axis=2) @ inverse[index]
    slip, height_error = 0., 0.
    route = info["route"]
    for foot in feet:
        centre, floor = foot.observe(skin)
        windows = [window for window in route["plants"] if window["foot"] == foot.name]
        if not windows:
            raise ValueError(f"no stance evidence for {foot.name}")
        for window in windows:
            active = (local >= window["start"]-1.e-7) & (local <= window["end"]+1.e-7)
            planted = centre[active,:2]
            drift = float(np.linalg.norm(planted-planted[0], axis=1).max())*1000
            slip = max(slip, drift)
            height_error = max(height_error, float(abs(floor[active]-.001).max())*1000)
            window.update(slip_mm=drift, samples=len(planted))
    carry = route["carry"]
    free = route["actions"].get("free_wrist")
    bend = None
    if free:
        def direction(joint, axis):
            _, rot = _world(clip, nodes[joint], times)
            # Axes are joint-local. The glTF root already applies the basis
            # change and navigation rotation to both vectors.
            return rot @ np.asarray(axis)
        palm = direction(free["socket"], free["palm_axis"])
        arm = direction(free["parent"], free["forearm_axis"])
        angles = np.degrees(np.arccos(np.clip((arm*palm).sum(axis=1), -1., 1.)))
        bend = float(angles.max())
        free.update(peak_deg=bend, median_deg=float(np.median(angles)), samples=len(times))
    garment = report.get("cape", {}).get("contact", {})
    metrics = {"sole.slip":slip, "mount.drift":1000*report["carried_error_m"],
               "blade.rms":carry["rms_aim_deg"], "grip.rms":carry["rms_grip_arm"],
               "sole.height":height_error, "edge.max":carry.get("max_edge_error_deg"), "wrist.free":bend,
               "cloth.stretch":100*garment["max_stretch_fraction"] if garment else None}
    for row in info["constraints"]:
        actual = metrics[row["metric"]]
        if actual is None or not math.isfinite(actual):
            raise ValueError(f"missing physical measurement for {row['metric']}")
        row.update(value=actual, passed=bool(0<=actual<=row["limit"]))
    info.update(max_plant_height_error_mm=height_error, delivery_samples=len(times),
                passed=height_error<=3 and all(row["passed"] for row in info["constraints"]))
    return info


def compile_performance(text: str, build: Path, output: Path, *, handling: str | None = None, actor=None):
    """Re-use only a verified actor, never its original timetable or navigation."""
    from ..articulation.contracts import ArticulationSpec
    from .handling import deliver
    from .handling_score import parse_handling
    from .navigation import humanoid
    from .syntax import parse

    if output.exists():
        raise ValueError("choose a new output directory to preserve previous takes")
    bound = Program.model_validate_json((build/"program.json").read_bytes())
    held = next((p.shape for p in bound.parts if p.kind=="rigid_held"), None)
    recipe, info = _parse(text, equipped=held)
    design = parse(actor) if actor is not None else None
    program = _bind(bound, recipe, design=design)
    validate_requirements(program, info)
    if design is not None:
        info["actor_sha256"] = sha256(actor.encode("utf-8")).hexdigest()
    if handling is None:
        handling = (Path(__file__).with_name("independent.forge").read_text(encoding="utf-8")
                    .replace(" weapon ", " "+program.motion.part+" "))
    grip = parse_handling(handling)
    if grip.part != program.motion.part:
        raise ValueError("finger score targets a different object from the fitted mount")
    if grip.rate != 1 and any(p.action=="jump" for p in program.phases):
        raise ValueError("keep perform 1 for ballistic jumps and edit the phase durations instead")
    raw = (build/"rig.json").read_bytes()
    rig = ArticulationSpec.model_validate_json(raw)
    skin = json.loads((build/"skin.json").read_bytes())
    if sha256(raw).hexdigest() != skin["rig_sha256"]:
        raise ValueError("measured rig and skin do not match")
    scoped = {p["id"]:p["measured"] for p in info["phases"] if "measured" in p}
    from .performance_cape import body_score
    data, proof = humanoid(body_score(program), build, carry=True,
                           preferences=info["preferences"], overrides=scoped)
    info.update(source_revision=bound.revision, motion_samples=proof["samples"],
                motion_sha256=proof["sha256"], route=proof["route"])
    report = deliver(data, program, rig, handling, output, proof["source_sha256"], skin,
                     proof["sha256"], performance=info)
    if design is not None:
        (output/"actor.forge").write_bytes(actor.encode("utf-8"))
    return report
