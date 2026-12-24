"""Bake released props with mesh-derived inertia and ground contact."""
import math
import numpy as np

from ..articulation.motion import quat_slerp, quat_to_matrix
from .texture_regions import _array

# Uniform game-prop material shared by carry scoring and rigid-body release.
DENSITY_KG_M3 = 1000.


def _components(doc, blob, mesh, scale):
    import trimesh
    for prim in mesh["primitives"]:
        xyz = _array(doc, blob, prim["attributes"]["POSITION"], 3)*scale
        tri = _array(doc, blob, prim["indices"], 1).reshape(-1, 3)
        # Guard and pommel can share a material despite being separate solids.
        for ids in trimesh.graph.connected_components(trimesh.geometry.faces_to_edges(tri),
                                                       min_len=4, engine="scipy"):
            yield xyz[ids]


def _floor_lift(points, positions, rotations):
    """Keep the rigid mesh above the floor between quaternion keys.

    At constant angular speed each point's vertical acceleration over a
    normalized interval is bounded by radius times angle squared. The gap
    between an arc and its chord is bounded by one eighth of that value.
    Subdivide each arc to tighten this bound where the blade touches down.
    """
    m = quat_to_matrix(rotations)
    y = positions[:, 1]
    low = y + (m[:, 1] @ points.T).min(axis=1)
    key_lift = np.maximum(-low, 0.)
    y = y + key_lift
    subdivisions = 8
    dot = np.abs(np.sum(rotations[1:]*rotations[:-1], axis=1))
    angle = 2*np.arccos(np.clip(dot, 0., 1.))
    radius = np.linalg.norm(points, axis=1).max()
    bound = radius*(angle/subdivisions)**2 / 8.
    gap = np.minimum(low[:-1]+key_lift[:-1], low[1:]+key_lift[1:])
    for j in range(1, subdivisions):
        u = j/subdivisions
        q = quat_slerp(rotations[:-1], rotations[1:], u)
        h = (quat_to_matrix(q)[:, 1] @ points.T).min(axis=1)
        gap = np.minimum(gap, h + y[:-1]*(1-u) + y[1:]*u)
    extra = np.maximum(bound-gap, 0.)
    lift = key_lift + np.maximum(np.r_[0., extra], np.r_[extra, 0.])
    return low, lift


def _launches(direction, radius, shaft=None):
    """Test natural separation first, then bias down and to either side.

    One diameter of palm-normal travel during a half-radius of gravitational
    fall sets the speed scale. All trials keep a positive outward component.
    """
    normal = np.asarray(direction, dtype=float)
    if normal.shape != (3,) or not np.isclose(np.linalg.norm(normal), 1., atol=1.e-6):
        raise ValueError("expected a unit palm exit vector")
    speed = 2*math.sqrt(9.81*radius)
    yield normal * speed
    down = np.array([0., -1., 0.])
    down -= normal*(normal @ down)
    if np.linalg.norm(down) < 1.e-6:
        down = np.cross(normal, [1., 0., 0.])
    down /= np.linalg.norm(down)
    side = np.cross(normal, down)
    for scale in (.5, .75, 1.):
        if scale < 1.:
            yield normal * (scale*speed)
        for slope in (45, 30, 55):
            a = math.radians(slope)
            for bias in (0, 30, -30, 60, -60, 90, -90):
                b = math.radians(bias)
                lateral = math.cos(b)*down + math.sin(b)*side
                yield scale*speed*(math.cos(a)*normal + math.sin(a)*lateral)

    # An inward-facing palm may point into the thigh. Search the two
    # longitudinal exits in the measured grip frame. A handle must travel
    # away from the fingers as it slides along the shaft.
    if shaft is not None:
        tangent = np.asarray(shaft, dtype=float)
        tangent = tangent - normal*(normal @ tangent)
        if not np.isfinite(tangent).all() or np.linalg.norm(tangent) < 1.e-6:
            raise ValueError("invalid shaft in the grip frame")
        tangent /= np.linalg.norm(tangent)
        across = np.cross(tangent, normal)
        for along in (2., 1., 3., .5):
            for bias in (0., .25, -.25, .5, -.5):
                for sign in (1., -1.):
                    v = normal + sign*along*tangent + bias*across
                    yield speed*v/np.linalg.norm(v)


def flight_clock(seconds, fps):
    """Use physical timesteps, shortening only a fractional last frame."""
    frames = seconds*fps
    n = round(frames)
    if abs(frames-n) > 4*math.ulp(frames):
        n = math.ceil(frames)
    return np.r_[np.arange(n)/fps, seconds]


def fall(doc, blob, node, origin, rotation, direction, radius, seconds, fps, *, collision=None, shaft=None,
         preferred=None, launch=None):
    """Single free joint in glTF world axes. MuJoCo uses wxyz."""
    try:
        import mujoco
        from scipy.spatial import ConvexHull
    except ImportError as exc:
        raise ValueError("install the handling extra for rigid-body release") from exc

    parts = list(_components(doc, blob, doc["meshes"][node["mesh"]], node.get("scale", [1.]*3)))
    if not parts or len(parts) > 64:
        raise ValueError("expected a rigid donor with bounded solid components")
    assets, geoms = [], []
    for i, part in enumerate(parts):
        points = part[ConvexHull(part).vertices]
        coords = " ".join(format(float(x), ".9g") for x in points.ravel())
        assets.append(f'<mesh name="solid{i}" vertex="{coords}" inertia="convex"/>')
        geoms.append(f'<geom type="mesh" mesh="solid{i}" />')
    model = mujoco.MjModel.from_xml_string(f"""
    <mujoco>
      <option gravity="0 -9.81 0" timestep="{1/(fps*6)}" integrator="implicitfast"/>
      <default><geom density="{DENSITY_KG_M3}" friction="0.7 0.01 0.002" solref="0.005 1" solimp="0.98 0.999 0.001"/></default>
      <asset>{''.join(assets)}</asset>
      <worldbody>
        <geom type="plane" size="0 0 .1" quat="1 -1 0 0"/>
        <body><freejoint/>{''.join(geoms)}</body>
      </worldbody>
    </mujoco>""")
    vertices = np.vstack(parts)
    candidates = list(_launches(direction, radius, shaft))
    if preferred is not None:
        preferred = np.asarray(preferred) / np.linalg.norm(preferred)
        candidates.insert(0, 2*math.sqrt(9.81*radius)*preferred)
        candidates.sort(key=lambda v: -(v @ preferred)/np.linalg.norm(v))
    if launch is not None:
        # Extending a previously tested fall must preserve its exact exit.
        # Simulate every instant again, skipping only rejected alternatives.
        candidates = [v for v in candidates if np.array_equal(v, launch)][:1]
        if not candidates:
            raise ValueError("release launch does not belong to this grip")
    clock = flight_clock(seconds, fps)
    for attempt, velocity in enumerate(candidates, start=1):
        model.opt.timestep = 1/(fps*6)
        state = mujoco.MjData(model)
        state.qpos[:3] = origin
        state.qpos[3:] = np.roll(rotation, 1)
        state.qvel[:3] = velocity
        keys = [state.qpos.copy()]
        contact = None
        for k in range(1,len(clock)):
            if k == len(clock)-1:
                model.opt.timestep = (clock[k]-clock[k-1])/6
            mujoco.mj_step(model, state, nstep=6)
            keys.append(state.qpos.copy())
            if contact is None and state.ncon:
                contact = float(state.time)
        if not contact:
            raise ValueError("drop ends before floor contact")
        data = np.array(keys)
        positions = data[:, :3].copy()
        rotations = np.roll(data[:, 3:], -1, axis=1)
        matrices = quat_to_matrix(rotations)
        low, lift = _floor_lift(vertices, positions, rotations)
        if not np.isfinite(data).all() or low.min() < -0.01:
            raise ValueError("invalid rigid-body contact solution")
        positions[:, 1] += lift
        # Reject contact on the actual mesh throughout the fall, including
        # the first separation step, the floor rebound and the resting pose.
        if collision is not None and any(collision(p, r) for p, r in zip(positions, matrices)):
            continue
        # Reconstruct the simulator's inertia at the grip for independent
        # comparison with the held geometry, including non-centred tools.
        mass = float(model.body_mass[1])
        centre = model.body_ipos[1]
        local = quat_to_matrix(np.roll(model.body_iquat[1], -1))
        inertia = (local**2) @ model.body_inertia[1]+mass*(centre@centre-centre**2)
        return positions, rotations, dict(engine="MuJoCo", version=mujoco.__version__,
            mass_kg=mass, centre_m=centre.tolist(), grip_inertia_diagonal_kg_m2=inertia.tolist(),
            collision_shapes=len(parts), gravity_m_s2=9.81, separation_velocity_m_s=velocity.tolist(),
            projected_exit_error_deg=(float(np.degrees(np.arccos(np.clip(
                velocity @ preferred/np.linalg.norm(velocity), -1., 1.)))) if preferred is not None else None),
            first_contact_s=contact, max_floor_correction_m=float(lift.max()),
            terminal_clearance_m=float(low[-1]+lift[-1]), terminal_speed_m_s=float(np.linalg.norm(state.qvel[:3])),
            environment="horizontal floor only", launch_attempts=attempt,
            actor_mesh_samples=len(positions) if collision is not None else 0)
    raise ValueError("no collision-free drop from the current palm and stance")
