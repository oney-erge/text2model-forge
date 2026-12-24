"""Bind a Forge joint program to a named subtree on a neutral glTF skin."""

from __future__ import annotations

import hashlib

import numpy as np

from ..articulation.motion import clip_world, matrix_to_quat
from .handling import _world
from .rig_import import BASIS, _proper_rotation, _world_matrices
from .timing import _read, _unpack_glb
from .transfer import _append_animation, _read_view


class SkinBinding:
    """The solver has aligned axes. A skin can have arbitrary local bone rolls."""

    def __init__(self, program, source):
        if not program.anatomy or program.anatomy.fits:
            raise ValueError("a skin supplies rest markers only, fit requires a measured motion")
        self.doc, self.blob = _unpack_glb(source)
        if self.doc.get("animations") or len(self.doc.get("skins", [])) != 1:
            raise ValueError("provide one neutral skin without animation")
        nodes = self.doc["nodes"]
        skin = self.doc["skins"][0]
        joints = skin["joints"]
        if not joints or len(joints) != len(set(joints)) or any(
                type(i) is not int or not 0 <= i < len(nodes) for i in joints):
            raise ValueError("invalid skin joint list")
        parents, self.world = _world_matrices(nodes)
        self.rotations = _proper_rotation(self.world[joints, :3, :3])
        self.rotations = dict(zip(joints, self.rotations))
        if "inverseBindMatrices" not in skin:
            raise ValueError("supply explicit inverse bind matrices")
        binds = _read_view(self.doc, self.blob, skin["inverseBindMatrices"], 16).reshape(-1, 4, 4)
        if len(binds) != len(joints) or not np.allclose(
                self.world[joints] @ binds.transpose(0, 2, 1), np.eye(4), atol=1.e-4):
            raise ValueError("skin does not match its inverse bind matrices")
        self.mapping, markers = {}, {}
        for p in program.anatomy.points:
            if not isinstance(p.rest, str):
                raise ValueError(f"{p.id}: use @bone for every point on a supplied skin")
            name = p.rest[1:]
            match = [i for i in joints if nodes[i].get("name") == name]
            if len(match) != 1 or name in markers:
                raise ValueError(f"{name}: expected one unique matching skin joint")
            node = match[0]
            if p.parent and parents.get(node) != self.mapping[p.parent]:
                raise ValueError(f"{name}: program parent differs from skin")
            if not p.parent:
                self.outer = parents.get(node)
                ancestor = self.outer
                while ancestor is not None:
                    if "matrix" in nodes[ancestor] or not np.allclose(nodes[ancestor].get("scale", 1.), 1.):
                        raise ValueError("expected a unit-scale TRS hierarchy")
                    ancestor = parents.get(ancestor)
            if "matrix" in nodes[node] or not np.allclose(nodes[node].get("scale", 1.), 1.):
                raise ValueError(f"{name}: expected an unscaled TRS bone")
            self.mapping[p.id] = node
            markers[name] = (BASIS @ self.world[node, :3, 3]).tolist()
        self.observations = dict(format="named3d", frames=[markers],
                                 source_sha256=hashlib.sha256(source).hexdigest())

    def tracks(self, clip):
        # Collapse coincident serial coordinates into the original bone.
        for name, (pos, rot) in self.desired.items():
            parent = self.parents[name]
            if parent is None:
                outer = np.eye(4) if self.outer is None else self.world[self.outer]
                base, frame = outer[:3, 3], outer[:3, :3]
            else:
                base, frame = self.desired[parent]
            inverse = np.swapaxes(frame, -1, -2)
            offset = (inverse @ (pos-base)[..., None])[..., 0]
            yield name, matrix_to_quat(inverse @ rot), offset

    def bake(self, program, rig, clip, report):
        pose = clip_world(rig, clip)
        self.parents = {p.id: p.parent for p in program.anatomy.points}
        self.desired = {}
        for name, node in self.mapping.items():
            transform = pose[:, clip.joint_ids.index(name)]
            self.desired[name] = (transform[:, :3, 3] @ BASIS,
                                  BASIS.T @ transform[:, :3, :3] @ BASIS @ self.rotations[node])
        times = np.arange(clip.frames)/clip.fps
        data = _append_animation(program, self.doc, self.blob, rig, self.mapping, clip, times, imported=self)
        decoded = _read(data, program.asset)
        mm = rad = 0.
        for name, node in self.mapping.items():
            p, r = _world(decoded, node, times)
            pos, rot = self.desired[name]
            mm = max(mm, float(np.linalg.norm(p-pos, axis=-1).max()*1000))
            chord = np.linalg.norm(r-rot, axis=(-1, -2))/(2*np.sqrt(2))
            rad = max(rad, float(2*np.arcsin(chord.clip(0, 1)).max()))
        if mm > .01 or rad > 1.e-4:
            raise ValueError("decoded skin motion differs from solved joint motion")
        report.update(preview="existing weighted skin, joint transforms verified at sample times",
                      binding=dict(mapping=self.mapping, source_sha256=self.observations["source_sha256"],
                                   max_position_mm=mm, max_rotation_rad=rad))
        return data
