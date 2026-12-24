"""Shared FK preview for the anatomy editor and its one-hot skinned GLB.

The geometric links are rig inspection aids. Their size and appearance do
not imply a measured exterior surface, mass or contact clearance.
"""
from __future__ import annotations

import numpy as np

from ..articulation.contracts import ArticulationSpec
from ..articulation.motion import (
    MotionClip, clip_world, quat_angle, quat_multiply, quat_to_matrix,
    rest_world, swing_twist, topological_order,
)
from .rig_import import BASIS
from .timing import _pack_glb


def _tracks(spec, clip):
    """Expand a partial clip into local transforms in specification order."""
    if clip.frames < 1:
        raise ValueError("expected at least one motion sample")
    by_name = {j.joint_id: i for i, j in enumerate(spec.joints)}
    slots = {name: i for i, name in enumerate(clip.joint_ids)}
    if not slots.keys() <= by_name.keys():
        raise ValueError("motion names an unknown joint")
    parents = [by_name.get(j.parent_id, -1) for j in spec.joints]
    t = np.empty((clip.frames, len(spec.joints), 3))
    q = np.empty((clip.frames, len(spec.joints), 4))
    values = np.zeros((clip.frames, len(spec.joints)))
    for i, j in enumerate(spec.joints):
        t[:, i] = j.translation
        q[:, i] = j.rotation_xyzw
        if j.parent_id is None:
            t[:, i] += clip.root_translation
        if j.joint_id not in slots:
            continue
        k = slots[j.joint_id]
        if clip.translations is not None:
            delta = clip.translations[:, k]
            t[:, i] += delta @ quat_to_matrix(j.rotation_xyzw).T
            if j.kind == "prismatic":
                values[:, i] = 1000.*(delta @ j.axis)
        if j.kind != "fixed":
            delta = clip.rotations[:, k]
            if np.linalg.norm(delta, axis=1).min() < 1.e-9:
                raise ValueError("invalid orientation in motion")
            q[:, i] = quat_multiply(j.rotation_xyzw, delta)
            if j.kind == "revolute":
                angles = np.unwrap(swing_twist(delta, j.axis)[1])
                # A first sample exactly on the positive half-turn may wrap
                # to -pi. Resolve the branch using the declared travel.
                shift = np.ceil((j.lower-angles.min()-1.e-7)/(2*np.pi))
                if angles.max()+shift*(2*np.pi) <= j.upper + 1.e-7:
                    angles += shift*(2*np.pi)
                values[:, i] = np.degrees(angles)
            if j.kind == "ball":
                values[:, i] = np.degrees(quat_angle(delta))
    # Keep all sampled quaternions on a continuous hemisphere.
    dots = np.sum(q[1:]*q[:-1], axis=2)
    q[1:] *= np.cumprod(np.where(dots < 0, -1., 1.), axis=0)[:, :, None]
    return parents, t, q, values


def _joint_metadata(joint):
    if joint.kind == "prismatic":
        limits = [joint.lower*1000., joint.upper*1000.]
    elif joint.kind == "revolute":
        limits = np.degrees([joint.lower, joint.upper]).tolist()
    else:
        limits = None
    return dict(id=joint.joint_id, kind=joint.kind, axis=joint.axis, limits=limits,
                unit="mm" if joint.kind == "prismatic" else "deg",
                confidence=joint.confidence, group=joint.group, semantic=joint.semantic,
                bind_translation=joint.translation, bind_rotation=joint.rotation_xyzw)


def preview_data(spec: ArticulationSpec, clip: MotionClip) -> dict:
    """Return serializable local transforms and a stable view of the full motion."""
    parents, t, q, values = _tracks(spec, clip)
    world = clip_world(spec, clip)[:, :, :3, 3]
    center = (world[0].max(axis=0)+world[0].min(axis=0))*.5
    radius = float(np.linalg.norm(world-center, axis=2).max())
    return dict(name=clip.name, family=spec.family, fps=clip.fps,
                seconds=(clip.frames-1)/clip.fps, frames=clip.frames,
                parent=parents, order=topological_order(spec),
                joints=[_joint_metadata(j) for j in spec.joints],
                center=center.tolist(), radius=radius or .05,
                position=t.tolist(), rotation=q.tolist(), value=values.tolist())


def _spindle(start, end, radius, tip):
    """Closed beveled link between two fixed joint origins, in bind axes."""
    import trimesh

    direction = end-start
    length = np.linalg.norm(direction)
    axis = direction/length
    x = np.cross(axis, np.eye(3)[np.abs(axis).argmin()])
    x /= np.linalg.norm(x)
    y = np.cross(axis, x)
    # One ring on each end of the long taper and a chamfer at each end.
    angles = np.arange(16)*2.*np.pi/16
    circle = np.outer(np.cos(angles), x) + np.outer(np.sin(angles), y)
    verts = np.vstack([start + direction*u + circle*r for u, r in
                       ((.04, .68*radius), (.12, radius), (.87, tip), (.96, .68*tip))])
    faces = []
    for i in range(16):
        k = (i+1) % 16
        for h in (0, 16, 32):
            faces.extend([[h+i, h+k, h+i+16], [h+i+16, h+k, h+k+16]])
        if 0 < i < 15:
            faces.extend([[0, i+1, i], [48, 48+i, 48+i+1]])
    return trimesh.Trimesh(verts, faces, process=False)


def _geometry(spec, parents, bind):
    import trimesh

    pos = bind[:, :3, 3]
    distances = np.array([np.linalg.norm(pos[i]-pos[p]) if p >= 0 else 0.
                          for i, p in enumerate(parents)])
    nonzero = distances[distances > 1.e-9]
    radius = .135 * (np.median(nonzero) if len(nonzero) else .05)
    vertices, normals, faces, bones, colors = [], [], [], [], []
    count = 0

    def add(mesh, owner, color):
        nonlocal count
        vertices.append(mesh.vertices @ BASIS)
        # Compute our own area-weighted normals to keep the preview independent of SciPy.
        a, b, c = np.asarray(mesh.vertices)[mesh.faces].transpose(1, 0, 2)
        area = np.cross(b-a, c-a)
        n = np.zeros((len(mesh.vertices), 3))
        for column in mesh.faces.T:
            np.add.at(n, column, area)
        normals.append((n / np.linalg.norm(n, axis=1, keepdims=True)) @ BASIS)
        faces.append(mesh.faces+count)
        bones.append(np.full(len(mesh.vertices), owner))
        colors.append(np.tile(color, (len(mesh.vertices), 1)))
        count += len(mesh.vertices)

    for i, j in enumerate(spec.joints):
        p, length = parents[i], distances[i]
        if length > 1.e-9:
            r = min(radius, .18*length)
            add(_spindle(pos[p], pos[i], r, .70*r), p, (.62, .77, .88))
        if j.kind == "prismatic":
            axis = bind[i, :3, :3] @ j.axis
            if p >= 0 and j.upper > j.lower:
                add(_spindle(pos[i]+axis*j.lower, pos[i]+axis*j.upper, radius*.48, radius*.48),
                    p, (.34, .43, .54))
        if j.kind != "fixed" and j.axis is not None:
            # Distinct local shafts keep coincident pivots inspectable.
            axis = bind[i, :3, :3] @ j.axis
            add(_spindle(pos[i]-axis*radius*1.85, pos[i]+axis*radius*1.85, radius*.48, radius*.48),
                i, (.90, .50, .18))
        # Draw just one hub at a stack of coincident hinges. Retain every
        # joint in the skeleton even when there is no span at rest.
        if p < 0 or length > 1.e-9 or j.kind == "prismatic":
            sphere = trimesh.creation.icosphere(subdivisions=2, radius=radius*(1.23 if j.kind != "fixed" else .90))
            sphere.apply_translation(pos[i])
            add(sphere, i, (.10, .77, .59) if j.kind != "fixed" else (.20, .31, .45))
    return np.vstack(vertices), np.vstack(normals), np.vstack(colors), np.concatenate(bones), np.vstack(faces)


def preview_glb(spec: ArticulationSpec, clip: MotionClip) -> bytes:
    """Export the inspection model with ordinary joint tracks in glTF Y-up."""
    parents, t, q, _ = _tracks(spec, clip)
    if len(spec.joints) > 65535:
        raise ValueError("too many joints for skin indices")
    bind = rest_world(spec)
    xyz, normal, color, owner, tri = _geometry(spec, parents, bind)
    binary = bytearray()
    accessors, views = [], []

    def store(data, kind, component=5126, bounds=False):
        dtype = {5126: "<f4", 5123: "<u2", 5125: "<u4"}[component]
        arr = np.ascontiguousarray(data, dtype=dtype)
        if not np.isfinite(arr).all():
            raise ValueError("unrepresentable GLB sample")
        entry = dict(bufferView=len(views), componentType=component, type=kind, count=len(arr))
        if bounds:
            entry.update(min=np.atleast_1d(arr.min(axis=0)).tolist(), max=np.atleast_1d(arr.max(axis=0)).tolist())
        accessors.append(entry)
        views.append(dict(buffer=0, byteOffset=len(binary), byteLength=arr.nbytes))
        binary.extend(arr.tobytes())
        binary.extend(bytes(-len(binary) % 4))
        return len(accessors)-1

    nodes = []
    for i, joint in enumerate(spec.joints):
        node = dict(name=joint.joint_id, translation=joint.translation, rotation=joint.rotation_xyzw,
                    extras={"forge_joint": _joint_metadata(joint)})
        children = [k for k, parent in enumerate(parents) if parent == i]
        if children:
            node["children"] = children
        nodes.append(node)
    root, base = parents.index(-1), len(nodes)
    nodes.append(dict(name="Forge basis", rotation=[-2**-.5, 0., 0., 2**-.5], children=[root]))
    nodes.append(dict(name="Joint inspection", mesh=0, skin=0))
    transform = np.eye(4)
    transform[:3, :3] = BASIS.T
    inv = np.linalg.inv(transform @ bind).transpose(0, 2, 1).reshape(-1, 16)
    skin = dict(joints=list(range(base)), skeleton=root, inverseBindMatrices=store(inv, "MAT4"))
    slots = np.zeros((len(xyz), 4), dtype=np.uint16)
    slots[:, 0] = owner
    attrs = dict(POSITION=store(xyz, "VEC3", bounds=True), NORMAL=store(normal, "VEC3"),
                 COLOR_0=store(color, "VEC3"), JOINTS_0=store(slots, "VEC4", 5123),
                 WEIGHTS_0=store(np.tile([1., 0., 0., 0.], (len(xyz), 1)), "VEC4"))
    mesh = dict(primitives=[dict(attributes=attrs, indices=store(tri.ravel(), "SCALAR", 5125), material=0)])
    times = (np.arange(clip.frames)/clip.fps).astype("<f4")
    if not np.all(np.diff(times) > 0):
        raise ValueError("the GLB clock lost precision")
    clock = store(times, "SCALAR", bounds=True)
    channels, samplers = [], []
    for i, joint in enumerate(spec.joints):
        for path, track, kind, rest in (("translation", t[:, i], "VEC3", joint.translation),
                                        ("rotation", q[:, i], "VEC4", joint.rotation_xyzw)):
            if np.array_equal(track, np.broadcast_to(rest, track.shape)) and not (i == root and path == "translation"):
                continue
            channels.append(dict(sampler=len(samplers), target=dict(node=i, path=path)))
            samplers.append(dict(input=clock, output=store(track, kind), interpolation="LINEAR"))
    doc = dict(asset=dict(version="2.0", extras=dict(preview=True, source_sha256=spec.source_sha256)),
               scene=0, scenes=[dict(nodes=[base, base+1])], nodes=nodes, skins=[skin], meshes=[mesh],
               materials=[dict(name="Enamel", pbrMetallicRoughness=dict(metallicFactor=.2, roughnessFactor=.43))],
               animations=[dict(name=clip.name or "motion", channels=channels, samplers=samplers)],
               buffers=[dict(byteLength=len(binary))], bufferViews=views, accessors=accessors)
    return _pack_glb(doc, binary)
