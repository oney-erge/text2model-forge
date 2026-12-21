"""Plan support in world space, with navigation yaw independent of joint twist."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def rotate(yaw, xy):
    """Plan coordinates are positive left and forward. Positive yaw goes left."""
    x, y = np.moveaxis(np.asarray(xy), -1, 0)
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack((c*x+s*y, c*y-s*x), axis=-1)


def _path(start, yaw, distance, angle):
    # Circular arc, including the zero-curvature and pivot limits.
    chord = distance*np.sinc(angle/(2*np.pi))
    return start+rotate(yaw+angle/2, np.stack([np.zeros_like(chord),chord], axis=-1))


@dataclass
class Route:
    times: np.ndarray
    centre: np.ndarray
    yaw: np.ndarray
    offsets: np.ndarray
    feet_yaw: np.ndarray
    lift: np.ndarray
    contact: np.ndarray
    wave: np.ndarray
    weight: np.ndarray
    strength: np.ndarray
    anticipation: np.ndarray
    flight: np.ndarray | None = None

    def measure(self, actual):
        original = self.centre[:,None] + rotate(self.yaw[:,None], self.offsets)
        gap = np.linalg.norm(actual-original, axis=-1)
        planted = self.contact[1:] & self.contact[:-1]
        airborne = ~self.contact.any(axis=1)
        if (not np.array_equal(airborne, self.flight if self.flight is not None else np.zeros_like(airborne))
                or not np.all(planted.any(axis=0))):
            raise ValueError("route has missing ground support")
        if len(actual) < 3 or not np.isfinite(actual).all():
            raise ValueError("invalid route samples")
        slip = []
        for i, mask in enumerate(self.contact.T):
            ranges = np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)
            for a,b in ranges:
                slip.append(float(np.linalg.norm(actual[a:b,i]-actual[a,i],axis=-1).max()))
        return dict(final_heading_deg=float(np.degrees(self.yaw[-1])),
                    path_bounds_m=[self.centre.min(axis=0).tolist(), self.centre.max(axis=0).tolist()],
                    travel_m=float(np.linalg.norm(np.diff(self.centre,axis=0),axis=1).sum()),
                    max_plant_slip_mm=1000*max(slip), foot_count=actual.shape[1],
                    max_plant_error_mm=float(gap[self.contact].max()*1000),
                    min_support=int(np.min(self.contact.sum(axis=1))))


def plan(program, times, home, leg, *, performance=False):
    """home rows L,R for bipeds or rear L,R then front L,R for quadrupeds."""
    from .locomotion import schedule, swing_fraction, transfer

    if not program.phases or (not performance and any(not p.gait for p in program.phases)):
        raise ValueError("a ground route requires a gait on each phase")
    if (program.tracks and not performance) or program.anatomy or (program.motion and len(home) != 2):
        raise ValueError("ground routes take gait directives only")
    home = np.asarray(home, float)
    if home.shape not in ((2,2),(4,2)) or leg<=0:
        raise ValueError("expected two or four measured contact offsets and positive leg reach")
    quad = len(home)==4
    n = len(times)
    points = np.zeros((n,len(home),2))
    lift, angles = np.zeros((2,n,len(home)))
    centre = np.zeros((n,2))
    yaw, wave, weight, strength, lead = np.zeros((5,n))
    start, heading = np.zeros(2), 0.
    cursor = 0
    def stand_until(end):
        # Root and both supports keep the previous world pose between gaits.
        centre[cursor:end] = start
        yaw[cursor:end] = heading
        points[cursor:end] = start+rotate(heading, home)

    for phase, mask, first, (k, distance, opposite, sway, power) in schedule(program,times):
        interval = np.flatnonzero(mask)
        if not len(interval):
            raise ValueError("motion clock skipped a whole gait")
        stand_until(interval[0])
        cursor = interval[-1]+1
        g = phase.gait
        if quad and (g.steps < 4 or g.steps%2):
            raise ValueError("four-legged motion requires an even number of steps, at least four")
        slope = np.radians(g.turn)/(g.steps-1)
        pitch = g.stride*leg
        centre[mask] = _path(start,heading,pitch*distance,slope*distance)
        yaw[mask] = heading+slope*distance
        wave[mask], weight[mask] = opposite, sway
        strength[mask] = power*g.swing/19
        lead[mask] = power*slope
        # Each foot leaves its world anchor only inside an unloaded window.
        # Four limbs transfer twice per step with half a step of overlap.
        for i,offset in enumerate(home):
            side = 1 if i%2==0 else -1
            lag = float(side!=first) + (.5 if i>=2 else 0.)
            mid = (k*(g.steps+.5)/g.steps if quad else k)
            progress = np.zeros_like(k)
            height = np.zeros_like(k)
            for step in np.arange(lag, g.steps, 2):
                w, rise = transfer(swing_fraction(mid-step))
                height += rise
                # Mid-stance is directly over the anchor. Each foot's last
                # transfer finishes in the next phase's neutral placement.
                target = g.steps-1 if step+2>=g.steps else (
                    g.sample((step+1.5)/(g.steps+.5 if quad else g.steps),first)[1])
                progress += w*(target-progress)
            aim = heading+slope*progress
            points[mask,i] = _path(start,heading,pitch*progress,slope*progress)+rotate(aim,offset)
            angles[mask,i] = aim-yaw[mask]
            lift[mask,i] = height*leg*g.lift
        start = _path(start,heading,pitch*(g.steps-1),np.radians(g.turn))
        heading += np.radians(g.turn)
    stand_until(n)
    offsets = rotate(-yaw[:,None],points-centre[:,None])
    return Route(times,centre,yaw,offsets,angles,lift,lift<=1.e-12,wave,weight,strength,lead)


def _actions(program, route, clip, height, leg):
    """Plant a leading boot for the cut and reserve unsupported time for flight."""
    from .action_support import STANCE, _brace, _stance, ballistic
    from .controls import control
    from .locomotion import transfer

    phases, duration = program.motion_phases()
    times = route.times
    roots = np.zeros_like(clip.root_translation)
    route.flight = np.zeros(len(times), bool)
    evidence = {"jumps": [], "braces": []}
    _brace(program, times, phases, duration, leg, route.contact, roots, -route.offsets[0,:,1])
    for phase in phases:
        start, end = duration*phase.start_fraction, duration*phase.end_fraction
        active = (times >= start-1.e-7) & (times <= end+1.e-7)
        t = times[active]
        if phase.intent.action == "jump":
            rise = control(program, phase.name, phase.intent.target, "jump.height", 0.)
            tuck = control(program, phase.name, phase.intent.target, "jump.tuck", 0.)
            z, lift, record = ballistic(t, (start+end)/2, height, requested_height=rise, tuck=tuck,
                                        continuous_soles=True)
            evidence["jumps"].append(dict(phase=phase.name, **record))
            roots[active, 2] = z
            route.lift[active] = lift[:,None]
            route.flight[active] = (t > record["takeoff_s"]+1.e-8) & (t < record["landing_s"]-1.e-8)
            route.contact[active] = ~route.flight[active,None]
        elif phase.intent.action == "swing":
            _, _, lead, gap = _stance(program, phase)
            desired = (STANCE["gap_leg"] if gap is None else abs(gap))*leg
            # The rear sole anchors the body while the lead advances and
            # returns. There is no teleport into a mirrored lunge stance.
            present = route.offsets[active,lead,1]-route.offsets[active,1-lead,1]
            span = min(STANCE["plant_s"], .25*(end-start))
            weight, lift = transfer(np.minimum(t-start,end-t)/span)
            route.offsets[active,lead,1] += (desired-present)*weight
            route.lift[active,lead] = lift*STANCE["step_height"]*np.minimum(1., abs(desired-present)/(.1*leg))
            route.contact[active,lead] = route.lift[active,lead] <= 1.e-10
            roots[active,1] -= (desired-present)*weight/2
            evidence["braces"].append(dict(phase=phase.name,lead="left" if lead==0 else "right",
                                           separation_m=desired, plant_s=start+span, return_s=end-span))
        elif phase.intent.action not in {"wait","walk"}:
            raise ValueError(f"no contact model for {phase.intent.action}")
    clip.root_translation[:] += roots
    return evidence


def quadruped(program, times):
    """Use the same route clock, four stance anchors and the flight rig's leg solver."""
    from .flight_motion import _REST, _State, pose

    names = ["ankle_l","ankle_r","wrist_l","wrist_r"]
    home = np.array([_REST[name][[0,2]] for name in names])
    # The safe horizontal excursion is limited by a leg's rest height.
    lengths = []
    for hip, knee, foot in [("front_l","elbow_l","wrist_l"), ("rear_l","knee_l","ankle_l")]:
        total = np.linalg.norm(_REST[hip]-_REST[knee])+np.linalg.norm(_REST[knee]-_REST[foot])
        lengths.append(np.sqrt(total**2-(_REST[hip][1]-_REST[foot][1])**2))
    route = plan(program,times,home,min(lengths))
    frames = []
    for i,t in enumerate(times):
        phase = np.arctan2(-route.weight[i],-route.wave[i])/(2*np.pi)
        state = _State(z=route.centre[i,1], x=route.centre[i,0], heading=route.yaw[i],
                       walk=route.strength[i], step=phase, sway=route.weight[i],
                       height=-.024*route.wave[i]**2, pitch=.022*route.wave[i])
        goals = {}
        for k, name in enumerate(names):
            x,z = route.offsets[i,k]
            goals[name] = (np.array([x,_REST[name][1]+route.lift[i,k],z+state.z]),route.feet_yaw[i,k])
        frames.append(pose(t, [], grounded=(state,goals,route.anticipation[i])))
    actual = np.array([[f[name][[0,2],3] for name in names] for f in frames])
    report = route.measure(actual)
    if report["min_support"]<2 or report["max_plant_error_mm"]>.01:
        raise ValueError("unsteady quadruped stance")
    return frames, report



def navigation_frame(route, origin):
    """Map solver coordinates into the moving, Y-up glTF world about the root."""
    from ..articulation.motion import axis_angle_to_quat, quat_to_matrix
    from .transfer import TO_SOLVER

    rotation = quat_to_matrix(axis_angle_to_quat([0., 0., 1.], route.yaw))
    offset = np.column_stack((route.centre[:,0], -route.centre[:,1], np.zeros(len(route.yaw))))
    # Matrices below act on columns. The offset array stores points as rows.
    return TO_SOLVER.T @ rotation, (offset + origin - rotation @ origin) @ TO_SOLVER


def _carry_route(program, folder, *, performance=False):
    """Bind a plain ground route to the exact saved wrist, hand mesh and rigid prop."""
    import hashlib
    import json
    from ..articulation.motion import quat_to_matrix
    from .program import Program
    from .props import rigid_node
    from .timing import _unpack_glb

    if not performance and (program.motion or program.tracks or program.anatomy
                            or any(not p.gait for p in program.phases)):
        raise ValueError("carry requires a plain ground route")
    bound = Program.model_validate_json((folder / "program.json").read_bytes())
    receipt = json.loads((folder / "build.json").read_bytes())
    source = (folder / "asset.glb").read_bytes()
    if (receipt["revision"] != bound.revision or receipt["asset_sha256"] != hashlib.sha256(source).hexdigest()
            or len(bound.parts) != 2 or not bound.motion or len(receipt["attachments"]) != 1):
        raise ValueError("carry requires a verified single-prop reference build")
    body, = [p for p in bound.parts if p.kind == "skin"]
    prop = next(p for p in bound.parts if p.id == bound.motion.part)
    attachment = receipt["attachments"][0]
    if (attachment["socket"] != prop.socket or attachment["part"] != prop.id
            or not attachment["grip_fit"]["passed"]):
        raise ValueError("missing verified grip on this socket")
    doc, blob = _unpack_glb(source)
    if (len(doc.get("animations", [])) != 1 or len(doc.get("skins", [])) != 1
            or any(p.get("targets") for m in doc["meshes"] for p in m["primitives"])):
        raise ValueError("carry needs one skin without animation-dependent corrective shapes")
    slot, rigid = rigid_node(doc, prop.id, prop.socket)
    rotation = quat_to_matrix(np.asarray(rigid["rotation"]))
    wrist, = [n for n in doc["nodes"] if slot in n.get("children", [])]
    frame = wrist.get("extras", {}).get("forge_grasp")
    if not frame:
        raise ValueError("no measured hand frame in saved skin")
    if (not np.allclose(frame["offset_m"], rigid["translation"], atol=1e-6)
            or not np.allclose(frame["shaft"], rotation[:, 1], atol=1e-6)
            or not np.isclose(np.linalg.norm(frame["hand_axis"]), 1.)):
        raise ValueError("saved grip and rigid mount disagree")
    # Replace only the performance. The normalized score selects the shoulder
    # and lead foot from the saved socket, never from an actor or mesh name.
    if performance:
        rigid = [part for part in program.parts if part.kind != "cloth"]
        if rigid != bound.parts or program.asset != bound.asset or not program.motion:
            raise ValueError("the performance must use the measured cast and mount")
        delivered = program
    else:
        delivered = Program.model_validate({
            **bound.model_dump(), "phases": [dict(p.model_dump(), target=body.id) for p in program.phases],
            "tracks": [], "motion": dict(part=prop.id, profile=bound.motion.profile, beats=[]),
        })
    doc.pop("animations")
    doc["asset"].setdefault("extras", {})["revision"] = delivered.revision
    return delivered, source, doc, blob, (prop, slot, frame, rotation)


def humanoid(program, folder, *, carry=False, preferences=None, overrides=None):
    """Turn the navigation frame above the skeleton. Never spend pelvis twist on steering."""
    import hashlib
    import json

    from ..articulation.contracts import ArticulationSpec
    from ..articulation.dof import audit_dof
    from ..articulation.ik import two_bone_ik
    from ..articulation.motion import (MotionClip, axis_angle_to_quat, clip_world, matrix_to_quat,
                                       rest_world)
    from .handling import _world
    from .locomotion import audit_walk, coordinate_body
    from .timing import _read, _unpack_glb
    from .transfer import _append_animation, _binding
    from .walk_contact import foot_surfaces, _observe

    staged = preferences is not None
    if staged and not carry:
        raise ValueError("a handling performance requires a fitted mount")
    if not staged and (len(program.parts) != 1 or program.parts[0].kind != "skin"):
        raise ValueError("a body route requires one skin without props")
    source = (folder/"skinned.glb").read_bytes()
    open_skin = source
    rig_bytes = (folder/"rig.json").read_bytes()
    skin = json.loads((folder/"skin.json").read_bytes())
    if (skin["sha256"] != hashlib.sha256(source).hexdigest()
            or skin["rig_sha256"] != hashlib.sha256(rig_bytes).hexdigest()):
        raise ValueError("skin or rig changed since binding")
    rig = ArticulationSpec.model_validate_json(rig_bytes)
    doc, blob = _unpack_glb(source)
    nodes = _binding(doc, blob, rig)
    if rig.family != "humanoid" or doc.get("animations"):
        raise ValueError("a body route needs a neutral humanoid binding")
    if program.reference_sha256 and program.reference_sha256 != skin["sha256"]:
        raise ValueError("route references a different neutral skin")
    intent = program.revision
    mount = None
    if carry:
        program, source, doc, blob, mount = _carry_route(program, folder, performance=staged)
        nodes = _binding(doc, blob, rig)
    elif (folder/"program.json").is_file():
        from .program import Program
        from .shell import inspect_shell

        actor = Program.model_validate_json((folder/"program.json").read_bytes())
        protected = next(p for p in actor.parts if p.parent is None).protect
        if "closed_torso" in protected or "closed_helmet" in protected:
            source, _ = inspect_shell(source, rig, torso="closed_torso" in protected,
                                      closed="closed_helmet" in protected, articulated=True)
            doc, blob = _unpack_glb(source)
            nodes = _binding(doc, blob, rig)
    _, seconds = program.motion_phases()
    frames = int(np.ceil(seconds*120))+1
    if frames > 7201:
        raise ValueError("split ground routes longer than one minute")
    times = np.linspace(0,seconds,frames)
    clip = MotionClip.rest(rig, frames=frames, fps=(frames-1)/seconds)
    index = {name:i for i,name in enumerate(clip.joint_ids)}
    bind = rest_world(rig)
    root, = [j.joint_id for j in rig.joints if not j.parent_id]
    origin = bind[index[root],:3,3]
    feet, height = foot_surfaces(source,rig)
    stance, chains = [], []
    for foot in feet:
        ankle = rig.joint(foot.name)
        knee = rig.joint(ankle.parent_id)
        hip = rig.joint(knee.parent_id)
        if knee.kind!="revolute":
            raise ValueError("a measured knee is required")
        leg = np.linalg.norm(knee.translation)+np.linalg.norm(ankle.translation)
        chains.append((index[hip.joint_id],leg))
        rest = foot.points[foot.sole,:2].mean(axis=0)
        base = bind[index[hip.joint_id],:2,3]
        delta = bind[index[foot.name],:2,3]-base
        ankle_offset = rest-delta*np.array([.73,1.])-origin[:2]
        stance.append(ankle_offset*[1.,-1.])
    reach = min(r for _,r in chains)
    route = plan(program,times,stance,reach,performance=staged)
    clip = coordinate_body(program,rig,clip,whole_body=staged)
    clip.root_translation[:,0] = .052*reach*route.weight
    clip.root_translation[:,2] = -.015*height-.043*reach*route.wave**2
    if staged:
        actions = _actions(program, route, clip, height, reach)
        strength = preferences["measured"]/sum(preferences.values())
        prior = {"strength":strength, "method":"authored"}
        if (strength or overrides) and any(p.gait or p.action == "jump" for p in program.phases):
            from .motion_prior import apply_prior

            clip, prior = apply_prior(program, rig, clip, strength, jumps=actions["jumps"], overrides=overrides)
        elif strength:
            prior.update(strength=0., reason="capture covers only gait and jump")
    if mount:
        from .weapon_path import solve_path

        prop, slot, frame, grip_rotation = mount
        clip, _ = solve_path(rig, clip, program, prop, frame, whole_body=staged)
    if staged:
        from .controls import orient_joints
        clip = orient_joints(program, rig, clip)
        if mount:
            from .hand_fit import _body_triangles, _palm, free_wrist_frame
            other = "hand_r" if prop.socket=="hand_l" else "hand_l"
            palm = _palm(rig, other, *_body_triangles(open_skin,rig)[:3])
            clip, actions["free_wrist"] = free_wrist_frame(rig, clip, palm)
    goals = np.empty((frames,2,3))
    goals[:,:,:2] = origin[:2]+route.offsets*[1.,-1.]
    goals[:,:,2] = .001+route.lift
    base = clip_world(rig,clip)
    for i,foot in enumerate(feet):
        knee = rig.joint(foot.name).parent_id
        hip = rig.joint(knee).parent_id
        parent = rig.joint(hip).parent_id
        clip.rotations[:,index[hip]] = matrix_to_quat(base[:,index[parent],:3,:3].transpose(0,2,1))
        clip.rotations[:,index[foot.name]] = axis_angle_to_quat([0.,0.,1.],route.feet_yaw[:,i])

    for _ in range(4):
        world, centres, low = _observe(feet,rig,clip)
        targets = []
        drop = np.zeros(frames)
        for i,(foot,(hip,length)) in enumerate(zip(feet,chains)):
            ankle = world[:,index[foot.name],:3,3]
            target = ankle+goals[:,i]-centres[:,i]
            target[:,2] = ankle[:,2]+goals[:,i,2]-low[:,i]
            targets.append(target)
            delta = world[:,hip,:3,3]-target
            limit = np.sqrt(np.maximum(0.,(.985*length)**2-np.sum(delta[:,:2]**2,axis=1)))
            drop = np.maximum(drop,delta[:,2]-limit)
        if drop.max()>.15*reach:
            raise ValueError("unreachable step, reduce stride or turn per step")
        clip.root_translation[:,2] -= drop
        for foot,target in zip(feet,targets):
            clip = two_bone_ik(clip,rig,foot.name,target,np.ones(frames))
    audit = audit_dof(rig,clip)
    if not audit["passed"]:
        raise ValueError("ground route exceeds a local joint limit: "+" / ".join(audit["issues"]))
    world, centres, low = _observe(feet,rig,clip)
    actual = route.centre[:,None]+rotate(route.yaw[:,None],(centres[:,:,:2]-origin[:2])*[1.,-1.])
    evidence = route.measure(actual)
    if staged:
        evidence.update(actions=actions, prior=prior)
        from .walk_contact import _intervals
        evidence["plants"] = [
            dict(foot=foot.name, start=float(times[rows[0]]), end=float(times[rows[-1]]))
            for foot, mask in zip(feet, route.contact.T) for rows in _intervals(mask)
        ]
    body = audit_walk(program, rig, clip)
    if not body["passed"]:
        raise ValueError(" / ".join(body["issues"]))
    evidence["locomotion"] = body
    evidence["floor_error_mm"] = 1000*float(abs(low-goals[:,:,2]).max())
    if max(evidence[k] for k in ("max_plant_slip_mm","max_plant_error_mm","floor_error_mm"))>3:
        raise ValueError(f"unsteady planted sole {evidence}")
    nav, = [i for i,node in enumerate(doc["nodes"]) if nodes[root] in node.get("children",[])]
    basis, displacement = navigation_frame(route, origin)
    if mount and staged:
        from .hand_fit import _component_boxes
        from .weapon_trace import impact_frame

        rigid = doc["nodes"][slot]
        length = _component_boxes(doc, blob, rigid)[:, 1, 1].max()*rigid.get("scale", [1])[0]
        grip_rotation, before = impact_frame(program, rig, world, times, prop, rigid, length)
        if before:
            rigid["rotation"] = matrix_to_quat(grip_rotation).tolist()
            evidence["bound_contacts"] = before

    class NavigationTracks:
        def tracks(self, motion):
            yield "__navigation", matrix_to_quat(basis), displacement
            for i,j in enumerate(rig.joints):
                yield j.joint_id, motion.rotations[:,i], (motion.root_translation + j.translation
                                                         if j.parent_id is None else None)

    data = _append_animation(program,doc,blob,rig,{**nodes,"__navigation":nav},clip,times,NavigationTracks())
    decoded = _read(data,program.asset)
    if mount:
        from .hand_fit import audit_grip
        from .weapon_trace import read_path

        path = read_path(program, data)
        if path["reasons"]:
            raise ValueError(" / ".join(path["reasons"]))
        grip = audit_grip(program, data, prop)
        if not grip["passed"]:
            raise ValueError(" / ".join(grip["reasons"]))
        check_times = np.sort(np.r_[times, (times[1:]+times[:-1])*.5])
        hand, orientation = _world(decoded, nodes[prop.socket], check_times)
        weapon, orientation_prop = _world(decoded, slot, check_times)
        drift = np.linalg.norm(weapon - hand - orientation @ frame["offset_m"], axis=1)
        if drift.max() > 1e-5 or not np.allclose(orientation_prop, orientation @ grip_rotation, atol=1e-5):
            raise ValueError("export changed the grip or prop orientation")
        evidence["carry"] = dict(socket=prop.socket, shape=prop.shape, samples=len(check_times),
                                 min_floor_margin_m=grip["min_floor_margin_m"],
                                 min_body_clearance_m=grip["sampled_body_support_gap_m_capped_at_5cm"],
                                 max_mount_drift_mm=float(drift.max()*1000),
                                 rms_grip_arm=path["rms_grip_error_m"]/path["arm_m"],
                                 rms_aim_deg=path["rms_aim_error_deg"],
                                 rms_grip_mm=1000*path["rms_grip_error_m"])
        if "mechanics" in path:
            evidence["carry"]["mechanics"] = path["mechanics"]
            contacts = path["mechanics"]["contacts"].values()
            peak = max((c["edge_error_deg"] for c in contacts), default=None)
            evidence["carry"]["max_edge_error_deg"] = peak
            if staged and peak is not None and peak >= 45.:
                raise ValueError("no single rigid roll can strike edge-first at every contact")
    # Measure anchors in the exported coordinate system, independently of
    # the animation writer. A shared sign error can pass a pose round-trip.
    pos, axes = _world(decoded, nav, times)
    soles = pos[:,None] + centres @ axes.transpose(0,2,1)
    plan_xy = soles[:,:,[0,2]] - origin[[0,1]]*[1.,-1.]
    delivery = route.measure(plan_xy)
    if max(delivery["max_plant_error_mm"],delivery["max_plant_slip_mm"]) > 3:
        raise ValueError(f"exported sole anchors differ from the route {delivery}")
    evidence["decoded_sole_centres"] = delivery
    gap = 0.
    for name,i in index.items():
        p, r = _world(decoded,nodes[name],times)
        expected = (basis @ world[:,i,:3,3,None])[...,0]+displacement
        gap = max(gap,float(np.linalg.norm(p-expected,axis=1).max()))
        if not np.allclose(r,basis@world[:,i,:3,:3],atol=1e-4):
            raise ValueError(f"{name} orientation differs in baked GLB")
    if gap>1e-5:
        raise ValueError("navigation transforms changed after GLB export")
    return data, dict(status="unreviewed",visual_approval=False,revision=program.revision,
                      source_sha256=hashlib.sha256(source).hexdigest(),intent_revision=intent,
                      samples=frames,route=evidence,
                      decoded_joint_error_mm=1000*gap,sha256=hashlib.sha256(data).hexdigest())
