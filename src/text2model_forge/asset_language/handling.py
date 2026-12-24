"""Apply a handling score to a measured, fitted performance without altering the source."""
import hashlib
import json
import math

import numpy as np

from ..articulation.contracts import ArticulationSpec
from ..articulation.motion import matrix_to_quat, quat_to_matrix
from .drop_motion import fall, flight_clock
from .finger_pose import sample_grip
from .handling_score import aperture, finger_weights, parse_handling
from .mount_sampling import adaptive_mount
from .program import Program
from .rig_import import BASIS
from .texture_regions import _array
from .timing import _pack_glb, _read
from .transfer import audit_body_tracks


def _one(items, what):
    items = list(items)
    if len(items) != 1:
        raise ValueError(f"expected one {what}")
    return items[0]


def _world(clip, index, times):
    """Sample an unscaled TRS hierarchy in glTF axes."""
    nodes = clip.doc["nodes"]
    parents = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}
    seen = set()
    p = np.zeros((len(times), 3))
    r = np.broadcast_to(np.eye(3), (len(times), 3, 3))
    n = index
    while n is not None:
        if (n in seen or "matrix" in nodes[n] or (n, "scale") in clip.tracks
                or n != index and not np.allclose(nodes[n].get("scale", [1.]*3), 1.)):
            raise ValueError("expected a unit-scale socket hierarchy")
        seen.add(n)
        local = quat_to_matrix(clip.sample(n, "rotation", times, (0, 0, 0, 1)))
        p = (local @ p[..., None])[..., 0] + clip.sample(n, "translation", times, (0, 0, 0))
        r = local @ r
        n = parents.get(n)
    return p, r


def _continuous(q):
    signs = np.where((q[1:]*q[:-1]).sum(axis=1) < 0, -1, 1)
    return q * np.cumprod(np.r_[1, signs])[:, None]


def _bake(performance, program, rig, score, *, first_clear=False):
    part = _one((p for p in program.parts if p.kind == "rigid_held" and p.id == score.part), "held part")
    clip = _read(performance, program.asset)
    doc, binary = clip.doc, bytearray(clip.blob)
    actors, meshes = doc["nodes"], doc["meshes"]
    anim = doc["animations"][clip.index]
    def named(name):
        return _one((i for i, n in enumerate(actors) if n.get("name") == name), name)
    socket, prop = named(part.socket), named(part.id)
    weapon = actors[prop]
    offset = np.asarray(weapon["translation"])
    if prop not in actors[socket].get("children", []) or any(i == prop for i, _ in clip.tracks):
        raise ValueError("expected the verified rigid mount before release")
    if len(doc["scenes"]) != 1 or clip.grid[0] != 0:
        raise ValueError("handling needs a zero-based single-scene performance")
    roots = doc["scenes"][0]["nodes"]
    duration = float(clip.grid[-1])
    events = score.intervals(duration)
    start = events[3]["start"]
    detach = events[-1]["start"]
    fps = 120
    sampled = sample_grip(performance, rig, part.socket, grasp=score.grasp)
    times = clip.grid
    mount, r = _world(clip, prop, times)
    rotations = _continuous(matrix_to_quat(r))
    hand_r = _world(clip, socket, times[-1:])[1][0]
    skin = doc["skins"][0]
    bind = _array(doc, clip.blob, skin["inverseBindMatrices"], 16).reshape(-1, 4, 4)
    wrist = bind[skin["joints"].index(socket)].T
    frame = hand_r @ wrist[:3, :3] @ BASIS.T
    direction = frame @ sampled["exit_direction"]
    direction /= np.linalg.norm(direction)
    from .handling_audit import release_probe
    from .presentation import support
    from .stance_entry import prepend_stance

    old_mesh = sampled["mesh_index"]
    parent = _one((i for i, n in enumerate(actors) if n.get("mesh") == old_mesh), "skinned body")
    preferred = frame @ sampled["axes"] @ score.grasp.exit if score.grasp else None
    probe = release_probe(clip, parent, sampled, prop)
    shaft = frame @ sampled["shaft_direction"]

    def flight(seconds, launch=None):
        return fall(doc, clip.blob, weapon, mount[-1], rotations[-1], direction,
                    sampled["report"]["closed_contact_radius_m"], seconds, fps,
                    preferred=preferred, shaft=shaft, collision=probe, launch=launch)

    horizon = max(score.releasing, score.falling) if first_clear else score.falling
    positions, quats, dynamics = flight(horizon)
    # Grip keys need to preserve every performance boundary and every authored pose.
    # Only finger weights change during the first and last gestures.
    active = start + times.astype(float)/score.rate
    before = np.linspace(0, start, math.ceil(fps*start)+1)[:-1]
    after = np.linspace(active[-1], detach, math.ceil(fps*score.releasing)+1)[1:]
    fall_times = detach + flight_clock(score.falling, fps)
    ticks = np.r_[before, active, after, fall_times[1:]]
    if (np.diff(ticks.astype("<f4")) <= 0).any():
        raise ValueError("motion keys closer than float32 precision after retiming")
    if score.digits:
        from .digit_motion import channels, corrections, digit_curves, inspect

        bounds = np.array([d.interval(events) for d in score.digits]).ravel()
        # Preserve one key at each authored hold boundary at GLB precision.
        stamps = np.r_[ticks, events[1]["start"], bounds]
        _, unique = np.unique(stamps.astype("<f4"), return_index=True)
        ticks = stamps[unique]
    close = aperture(ticks, events)
    curves = {}
    if score.digits:
        curves = digit_curves(sampled, score.digits, events, ticks)
        labels, controls, masks = channels(sampled, close, curves)
    else:
        labels = [f"open_{i:02}" for i in range(1, len(sampled["levels"]))]
        controls = finger_weights(sampled["levels"], close)
    driven = np.clip((ticks-start)*score.rate, 0, duration)
    # Keep the original body and corrective weights; isolate finger keys on a small mesh.
    if parent not in roots or actors[parent].get("skin") != 0:
        raise ValueError("fitted skin must be a scene root")
    base = meshes[old_mesh]
    primitive = base["primitives"].pop(sampled["primitive_index"])
    targets = primitive.setdefault("targets", [])
    original = len(targets)
    if original:
        old_weights = clip.sample(parent, "weights", driven, tuple(base.get("weights", [0.]*original)))
        controls = np.column_stack([old_weights, controls])

    def store(array, kind, integer=False):
        data = np.ascontiguousarray(array, dtype="<u2" if integer else "<f4")
        if kind == "SCALAR":
            data = data.reshape(-1)
        if not np.isfinite(data).all():
            raise ValueError("non-finite handling output")
        view = len(doc["bufferViews"])
        doc["bufferViews"].append(dict(buffer=0, byteOffset=len(binary), byteLength=data.nbytes))
        binary.extend(data.tobytes())
        entry = dict(bufferView=view, componentType=5123 if integer else 5126, type=kind, count=len(data))
        if kind != "MAT4":
            entry.update(min=np.atleast_1d(data.min(0)).tolist(), max=np.atleast_1d(data.max(0)).tolist())
        doc["accessors"].append(entry)
        return len(doc["accessors"])-1

    def drive(node, path, keys, values):
        index = len(anim["samplers"])
        kind = {"weights":"SCALAR", "rotation":"VEC4", "translation":"VEC3"}[path]
        anim["samplers"].append(dict(input=keys, output=store(values, kind), interpolation="LINEAR"))
        anim["channels"].append(dict(sampler=index, target=dict(node=node, path=path)))

    name = "articulated_hand"
    names = [f"corrective_{i:02}" for i in range(original)]
    names += labels
    hand = len(actors)
    actors.append({**actors[parent], "name":name, "mesh":len(meshes)})
    actors[-1].pop("children", None)
    actors[-1].pop("weights", None)
    roots.append(hand)
    meshes.append(dict(name=name, primitives=[primitive], weights=controls[0].tolist(),
                       extras=dict(targetNames=names)))
    shifted = {i:store(start+t/score.rate, "SCALAR") for i,t in clip.times.items()}
    for sampler in anim["samplers"]:
        sampler["input"] = shifted[sampler["input"]]
    grip_clock = store(ticks, "SCALAR")
    hand_rig = dict(joints=0, driver="Surface motion")
    if score.grasp:
        from .finger_chain import bind_chain
        hand_rig = bind_chain(doc, clip.blob, primitive, sampled, score.grasp, socket, hand,
                              store, drive, grip_clock, close, curves=curves)
    changes = corrections(sampled, masks) if curves else zip(sampled["deltas"][1:], sampled["normals"][1:])
    for dp, dn in changes:
        targets.append(dict(POSITION=store(dp, "VEC3"), NORMAL=store(dn, "VEC3")))
    drive(hand, "weights", grip_clock, controls)
    if first_clear:
        from .handling_audit import release_window

        doc["buffers"][0]["byteLength"] = len(binary)
        window = release_window(_read(_pack_glb(doc, binary), program.asset),
                                hand, prop, events[-2], positions, quats, fps)
        detach = window["detach_s"]
        # Retain the original physical clock and simulate the extra settling
        # time. Retiming a shorter fall would change gravity and exit speed.
        span = score.falling + window["overlap_s"]
        if span != horizon:
            old = dynamics
            positions, quats, dynamics = flight(span, old["separation_velocity_m_s"])
            dynamics.update(recheck_attempts=dynamics["launch_attempts"], launch_attempts=old["launch_attempts"])
            if dynamics["separation_velocity_m_s"] != old["separation_velocity_m_s"]:
                raise ValueError("longer release changed the collision-free exit direction")
        dynamics.update(window)
        fall_times = detach + flight_clock(span, fps)
    rack_mesh, rack = support(doc, binary, weapon, mount[0], r[0])
    stand = len(actors)
    actors.append(dict(name="presentation_rack", mesh=len(meshes)))
    meshes.append(rack_mesh)
    roots.append(stand)
    u = np.linspace(0., 1., math.ceil(score.retract*fps)+1)
    down = np.zeros((len(u), 3))
    down[:, 1] = -rack["height_m"] * u**3*(10 + u*(6*u - 15))
    drive(stand, "translation", store(events[2]["start"]+score.retract*u, "SCALAR"), down)

    # Root-space keys give a real change of ownership without reparenting at runtime.
    actors[socket]["children"].remove(prop)
    if not actors[socket]["children"]:
        del actors[socket]["children"]
    roots.append(prop)
    grid, p, rot, mount_report = adaptive_mount(clip, socket, weapon, start, score.rate)
    prop_clock = store(np.r_[0., grid, fall_times], "SCALAR")
    drive(prop, "translation", prop_clock, np.vstack([p[0],p,positions]))
    q = matrix_to_quat(rot)
    drive(prop, "rotation", prop_clock, _continuous(np.vstack([q[0],q,quats])))
    weapon["translation"], weapon["rotation"] = p[0].tolist(), q[0].tolist()
    doc["buffers"][0]["byteLength"] = len(binary)
    result = _pack_glb(doc, binary)
    result, stance = prepend_stance(result, program.asset, events, rig=rig)
    saved = _read(result, program.asset)
    if score.digits:
        hand_rig["independent"] = inspect(saved, events, score.digits)
    check_times = np.linspace(start, events[3]["end"], math.ceil(duration*480)+1)
    held, _ = _world(saved, prop, check_times)
    expected, expected_r = _world(clip, socket, (check_times-start)*score.rate)
    # Use actual donor offset for the verification, including its fitted origin.
    delta = held - (expected + (expected_r @ offset[:, None])[..., 0])
    drift = float(np.linalg.norm(delta,axis=1).max())
    if drift > .001:
        raise ValueError(f"baked mount moved {drift:.6f} m during carry")
    final = saved.sample(prop, "translation", np.array([ticks[-1]]), (0,0,0))[0]
    distance = float(np.linalg.norm(final-mount[-1]))
    if distance < sampled["report"]["closed_contact_radius_m"]:
        raise ValueError("prop failed to leave hand")
    return result, dict(events=events, seconds=events[-1]["end"], part=part.id, socket=part.socket,
                        hand=sampled["report"], hand_rig=hand_rig, rack=rack, drop=dynamics, carried_error_m=drift,
                        release_travel_m=distance, prop_samples=len(grid), hand_samples=len(ticks),
                        mount_sampling=mount_report, stance=stance, performance_seconds=duration,
                        grip_targets=len(targets)-original)


def compile_handling(score_path, build, output):
    score_text = score_path.read_text(encoding="utf-8-sig")
    program = Program.model_validate_json((build/"program.json").read_bytes())
    rig_data = (build/"rig.json").read_bytes()
    rig = ArticulationSpec.model_validate_json(rig_data)
    skin = json.loads((build/"skin.json").read_bytes())
    if hashlib.sha256(rig_data).hexdigest() != skin.get("rig_sha256"):
        raise ValueError("skin and rig must have matching bind evidence")
    source = (build/"asset.glb").read_bytes()
    receipt = json.loads((build/"build.json").read_bytes())
    sha = hashlib.sha256(source).hexdigest()
    if receipt.get("revision") != program.revision or receipt.get("asset_sha256") != sha:
        raise ValueError("performance does not match the build receipt")
    return deliver(source, program, rig, score_text, output, sha, skin, receipt.get("movement_sha256"))


def deliver(source, program, rig, score_text, output, sha, skin, movement, *, performance=None):
    """Bake, verify and publish a fresh take. A failed take has no playable asset."""
    score = parse_handling(score_text)
    result, report = _bake(source, program, rig, score, first_clear=performance is not None)
    fabrics = [part for part in program.parts if part.kind == "cloth"]
    if performance is not None and fabrics:
        from .performance_cape import bake_performance_cape
        cape, = fabrics
        result, report["cape"] = bake_performance_cape(result, program, rig, report, part_id=cape.id)
    report.update(asset=program.asset, revision=program.revision, source_sha256=sha,
                  score_sha256=hashlib.sha256(score_text.encode()).hexdigest(),
                  rig_sha256=skin["rig_sha256"], movement_sha256=movement,
                  asset_sha256=hashlib.sha256(result).hexdigest(), status="unreviewed", visual_approval=False)
    from .handling_audit import verify

    report["contact"] = verify(result, report)
    report["body_dof"] = audit_body_tracks(_read(result, program.asset), rig)
    if performance is not None:
        from .performance import audit_delivery
        report["performance"] = audit_delivery(performance, program, source, result, report, rig)
        if not report["performance"]["passed"]:
            report["status"] = "blocked"
    if (not report["contact"]["passed"] or not report["body_dof"]["passed"]
            or (performance is not None and fabrics and not report.get("cape", {}).get("passed"))
            or not report["hand_rig"].get("independent", {}).get("passed", True)):
        report["status"] = "blocked"
    output.mkdir(parents=True, exist_ok=False)
    if performance is not None:
        for name, field in (("performance.forge","score"), ("request.txt","source")):
            (output/name).write_bytes(performance[field].encode("utf-8"))
        (output/"program.json").write_text(program.model_dump_json(indent=2), encoding="utf-8")
    if report["status"] != "blocked":
        (output/"asset.glb").write_bytes(result)
    (output/"handling.forge").write_text(score_text, encoding="utf-8")
    (output/"handling.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report
