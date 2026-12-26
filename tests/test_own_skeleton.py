"""A person's own character in, the same character animated out (22 December). The written file is read back here by a small player
of its own, so a mistake in the writer cannot hide in the reader."""
import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion.check import check  # noqa: E402
from forge_motion.own_skeleton import NEEDED, _build, _read_gltf, add_animation, animations, load_skeleton, read_animation, read_bvh_motion, root_on_the_floor, under_marker  # noqa: E402
from forge_motion.package_dataset import write_bvh  # noqa: E402
from text2model_forge.articulation.motion import MotionClip, clip_world, matrix_to_quat, quat_to_matrix, rest_world  # noqa: E402
from text2model_forge.learn.synth.rigs import make_rig  # noqa: E402

TO_FILE = np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])           # z-up, facing -y -> y-up, facing +z
MIXAMO_LIKE = {"pelvis": "Hips", "spine_01": "Spine", "chest": "Spine2", "neck": "Neck", "head": "Head"}


def _bone(name: str) -> str:
    part, _, side = name.rpartition("_")
    parts = {"upper_arm": "Arm", "lower_arm": "ForeArm", "hand": "Hand", "thigh": "UpLeg", "calf": "Leg", "foot": "Foot", "toe": "ToeBase", "clavicle": "Shoulder"}
    return MIXAMO_LIKE.get(name) or ({"l": "Left", "r": "Right"}.get(side, "") + parts[part] if part in parts else name)


def _marked(spec):
    """The same body under a bone on the floor, as Unreal's mannequin and most game characters have it."""
    hips = next(j for j in spec.joints if j.parent_id is None)
    root = hips.model_copy(update={"joint_id": "root", "semantic": None, "translation": (0.0, 0.0, 0.0), "rotation_xyzw": (0.0, 0.0, 0.0, 1.0)})
    return spec.model_copy(update={"joints": [root] + [j.model_copy(update={"parent_id": "root"}) if j is hips else j for j in spec.joints]})


def _own_way(n: int) -> np.ndarray:
    q = np.random.default_rng(n).normal(size=4)
    return quat_to_matrix(q / np.linalg.norm(q))


def _without(spec, parts):
    """The same body without some bones: what hung on one hangs on the bone above it."""
    world, kept = rest_world(spec)[:, :3, 3], {}
    index = {joint.joint_id: n for n, joint in enumerate(spec.joints)}
    for joint in spec.joints:
        above = joint.parent_id
        while above is not None and spec.joints[index[above]].semantic in parts:
            above = spec.joints[index[above]].parent_id
        if joint.semantic not in parts:
            place = world[index[joint.joint_id]] - (world[index[above]] if above else 0.0)
            kept[joint.joint_id] = joint.model_copy(update={"parent_id": above, "translation": tuple(map(float, place))})
    return spec.model_copy(update={"joints": list(kept.values())})


def _glb(path: Path, *, scale: float = 0.01, turned: bool = True, between: bool = True, matrix: bool = False, own_ways: bool = True, marker: bool = False,
         called: dict | None = None, without: tuple = (), beside: bool = False, extra: tuple = ()):
    """A character as artists export it: centimetres under a scaled and turned armature, a helper node between two bones.

    ``called``: other names for body parts. ``without``: parts the rig does not have. ``beside``: the feet hang on the top bone and
    not on their legs, as rigs that place a foot by hand have them. ``extra``: bones beside the tree, as (name, the part it lies at,
    whether it carries surface, the name of a bone under it or None). With ``beside`` or ``extra`` the file has a skinned mesh."""
    spec = _marked(make_rig("humanoid", seed=4)) if marker else make_rig("humanoid", seed=4)
    spec = _without(spec, without) if without else spec
    world, names = rest_world(spec), [(called or {}).get(j.semantic) or _bone(j.semantic or j.joint_id) for j in spec.joints]
    half = np.sqrt(0.5)
    armature = {"name": "Armature", "scale": [scale] * 3, "rotation": [half, 0, 0, half] if turned else [0, 0, 0, 1], "translation": [0.3, 0.0, -0.2], "children": []}
    holder = quat_to_matrix(np.array(armature["rotation"]))
    nodes, place = [armature], {}
    ids = [j.joint_id for j in spec.joints]
    turns, spots = [], []
    for n, joint in enumerate(spec.joints):
        turns.append(TO_FILE @ world[n, :3, :3] @ (_own_way(n) if own_ways else np.eye(3)))
        spots.append(TO_FILE @ world[n, :3, 3])
    for n, joint in enumerate(spec.joints):
        parent = ids.index(joint.parent_id) if joint.parent_id else None
        if beside and (joint.semantic or "").startswith("foot"):
            parent = 0
        above = holder if parent is None else turns[parent]
        origin = np.array(armature["translation"]) if parent is None else spots[parent]
        node = {"name": names[n], "translation": (above.T @ (spots[n] - origin) / scale).tolist(), "rotation": matrix_to_quat((above.T @ turns[n])[None])[0].tolist()}
        under = 0 if parent is None else place[parent]
        if between and joint.semantic == "neck":                    # a helper node, turned, that is no bone of the skin
            nodes.append({"name": "helper", "rotation": [0.0, half, 0.0, half], "children": []})
            nodes[under].setdefault("children", []).append(len(nodes) - 1)
            under, turn = len(nodes) - 1, quat_to_matrix(np.array([0.0, half, 0.0, half]))
            node = {**node, "translation": (turn.T @ np.array(node["translation"])).tolist(),
                    "rotation": matrix_to_quat((turn.T @ quat_to_matrix(np.array(node["rotation"])))[None])[0].tolist()}
        if matrix:
            m = np.eye(4)
            m[:3, :3], m[:3, 3] = quat_to_matrix(np.array(node["rotation"])), node["translation"]
            node = {"name": node["name"], "matrix": m.T.ravel().tolist()}
        nodes.append(node)
        place[n] = len(nodes) - 1
        nodes[under].setdefault("children", []).append(place[n])
    body, joints, carrying = b"\x01\x02\x03\x04", list(place.values()), list(range(len(place)))
    for name, at, carries, under in extra:                          # bones beside the tree, under the armature itself
        spot = spots[next(n for n, joint in enumerate(spec.joints) if joint.semantic == at)] + TO_FILE @ np.array([0.0, 0.0, -0.02])
        nodes.append({"name": name, "translation": (holder.T @ (spot - np.array(armature["translation"])) / scale).tolist()})
        nodes[0]["children"].append(len(nodes) - 1)
        joints.append(len(nodes) - 1)
        if carries:
            carrying.append(len(joints) - 1)
        if under:
            nodes.append({"name": under, "translation": [0.0, 1.0, 0.0]})
            nodes[-2]["children"] = [len(nodes) - 1]
            joints.append(len(nodes) - 1)
            carrying.append(len(joints) - 1)
    gltf = {"asset": {"version": "2.0"}, "scenes": [{"nodes": [0]}], "nodes": nodes, "skins": [{"joints": joints}],
            "buffers": [{"byteLength": 4}], "bufferViews": [{"buffer": 0, "byteLength": 4}], "materials": [{"name": "keep me"}]}
    if beside or extra:                                             # one point of surface on each bone that carries any
        count = len(carrying)
        held = np.zeros((count, 4), "<u2")
        held[:, 0] = carrying
        share = np.zeros((count, 4), "<f4")
        share[:, 0] = 1.0
        gltf["accessors"] = []
        for rows, kind, number in ((np.zeros((count, 3), "<f4"), "VEC3", 5126), (held, "VEC4", 5123), (share, "VEC4", 5126)):
            gltf["bufferViews"].append({"buffer": 0, "byteOffset": len(body), "byteLength": rows.nbytes})
            gltf["accessors"].append({"bufferView": len(gltf["bufferViews"]) - 1, "componentType": number, "count": count, "type": kind})
            body += rows.tobytes()
        gltf["meshes"] = [{"primitives": [{"attributes": {"POSITION": 0, "JOINTS_0": 1, "WEIGHTS_0": 2}}]}]
        nodes.append({"name": "surface", "mesh": 0, "skin": 0})
        gltf["scenes"][0]["nodes"].append(len(nodes) - 1)
        gltf["buffers"][0]["byteLength"] = len(body)
    head = json.dumps(gltf).encode()
    head += b" " * (-len(head) % 4)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(head) + len(body)) + struct.pack("<I4s", len(head), b"JSON") + head
                     + struct.pack("<I4s", len(body), b"BIN\0") + body)
    return spec, names


def _played(path: Path, name: str) -> dict[str, np.ndarray]:
    """World positions (T, 3) of every named node while an animation of the file plays."""
    gltf, data = _read_gltf(path)
    move = next(a for a in gltf["animations"] if a["name"] == name)

    def values(n: int) -> np.ndarray:
        accessor = gltf["accessors"][n]
        view = gltf["bufferViews"][accessor["bufferView"]]
        wide = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}[accessor["type"]]
        return np.frombuffer(data, "<f4", accessor["count"] * wide, view.get("byteOffset", 0)).reshape(accessor["count"], wide).astype(float)

    tracks = {(c["target"]["node"], c["target"]["path"]): values(move["samplers"][c["sampler"]]["output"]) for c in move["channels"]}
    frames = len(next(iter(tracks.values())))
    out: dict[str, np.ndarray] = {}

    def visit(n: int, above: np.ndarray) -> None:
        node = gltf["nodes"][n]
        local = np.tile(np.eye(4), (frames, 1, 1))
        turn = tracks.get((n, "rotation"), np.tile(node.get("rotation", [0, 0, 0, 1]), (frames, 1)))
        local[:, :3, :3] = quat_to_matrix(turn / np.linalg.norm(turn, axis=1, keepdims=True)) @ np.diag(node.get("scale", [1, 1, 1]))
        local[:, :3, 3] = tracks.get((n, "translation"), np.tile(node.get("translation", [0, 0, 0]), (frames, 1)))
        world = above @ local
        out[node["name"]] = world[:, :3, 3]
        for child in node.get("children", []):
            visit(child, world)

    visit(gltf["scenes"][0]["nodes"][0], np.tile(np.eye(4), (frames, 1, 1)))
    return out


def _moving(spec) -> MotionClip:
    rng = np.random.default_rng(0)
    turns = np.concatenate([np.cumsum(rng.normal(size=(20, len(spec.joints), 3)) * 0.04, axis=0), np.ones((20, len(spec.joints), 1))], axis=-1)
    return MotionClip(fps=30, joint_ids=[j.joint_id for j in spec.joints], rotations=turns, root_translation=np.cumsum(rng.normal(size=(20, 3)) * 0.02, axis=0))


@pytest.mark.parametrize("odd", [{}, {"between": False, "turned": False, "scale": 1.0}, {"matrix": True}, {"own_ways": False}])
def test_a_character_file_comes_back_moving_as_the_clip_says(tmp_path, odd) -> None:
    truth, names = _glb(tmp_path / "me.glb", **odd)
    own = load_skeleton(tmp_path / "me.glb")
    rest, same = rest_world(own.spec)[:, :3, 3], rest_world(truth)[:, :3, 3]
    order = [names.index(j.joint_id) for j in own.spec.joints]
    assert np.abs((rest - rest.mean(0)) - (same[order] - same[order].mean(0))).max() < 1e-5        # upright, same size, facing the same way
    assert rest[:, 2].min() == pytest.approx(0.0, abs=1e-9)
    assert all(j.rotation_xyzw == (0.0, 0.0, 0.0, 1.0) for j in own.spec.joints)                    # as every skeleton the models were trained on
    clip = _moving(own.spec)
    add_animation(own, clip, tmp_path / "moved.glb", name="dance")
    played = _played(tmp_path / "moved.glb", "dance")
    want = ((clip_world(own.spec, clip)[..., :3, 3] - own.shift) / own.scale) @ own.turn
    for n, joint in enumerate(own.spec.joints):
        assert np.abs(played[joint.joint_id] - want[:, n]).max() < 1e-4, joint.joint_id
    gltf, data = _read_gltf(tmp_path / "moved.glb")
    assert gltf["materials"] == [{"name": "keep me"}] and data[:4] == b"\x01\x02\x03\x04"             # the rest of the file is as it was


JOINT_NAMES = {"pelvis": "hips", "spine_01": "spine", "spine_02": "waist", "upper_arm_l": "shoulder_l", "upper_arm_r": "shoulder_r",
               "lower_arm_l": "elbow_l", "lower_arm_r": "elbow_r", "hand_l": "wrist_l", "hand_r": "wrist_r", "thigh_l": "hip_l", "thigh_r": "hip_r",
               "calf_l": "knee_l", "calf_r": "knee_r", "foot_l": "ankle_l", "foot_r": "ankle_r", "clavicle_l": "collar_l", "clavicle_r": "collar_r"}
NO_NAMES = {part: f"b{n}x{7 * n % 13}" for n, part in enumerate(j.semantic for j in make_rig("humanoid", seed=4).joints)}


def _parts(own) -> dict[str, str]:
    return {joint.semantic: joint.joint_id for joint in own.spec.joints if joint.semantic in NEEDED}


@pytest.mark.parametrize("collars", [True, False])
def test_a_rig_that_names_its_bones_after_its_joints_is_read(tmp_path, collars) -> None:
    """The Forge's own characters call the upper arm a shoulder and the thigh a hip, and were refused (24 December)."""
    without = () if collars else ("clavicle_l", "clavicle_r")
    truth, names = _glb(tmp_path / "me.glb", called=JOINT_NAMES, without=without)
    own = load_skeleton(tmp_path / "me.glb")
    assert _parts(own) == {joint.semantic: names[n] for n, joint in enumerate(truth.joints) if joint.semantic in NEEDED}


@pytest.mark.parametrize("seen_from", ["the body", "the front"])
@pytest.mark.parametrize("about", [0.0, 180.0])
def test_left_is_the_bodys_own_left_whatever_the_bones_are_called(seen_from, about) -> None:
    """The Forge's own rigs call "left" what a viewer sees on the left. Read as the body's left, the knight walked with its back ahead
    and kicked with the other leg (26 December). The toes tell which way a body faces; a heel bone does not."""
    spec = make_rig("humanoid", seed=4)
    world = rest_world(spec)[:, :3, 3]
    parts, parents = [joint.semantic for joint in spec.joints], [next((n for n, other in enumerate(spec.joints) if other.joint_id == joint.parent_id), -1)
                                                                 for joint in spec.joints]
    places = list(world)
    for side in "lr":
        foot = parts.index(f"foot_{side}")
        for name, way in ((f"end_{side}", [0.0, -0.1, -0.02]), (f"heel_{side}", [0.0, 0.14, -0.02])):
            parts.append(name)
            parents.append(foot)
            places.append(world[foot] + way)
    other = {"l": "r", "r": "l"}
    named = [part[:-1] + other[part[-1]] if seen_from == "the front" and part[-2:] in ("_l", "_r") else part for part in parts]
    turned = np.radians(about)
    stand = np.array([[np.cos(turned), -np.sin(turned), 0], [np.sin(turned), np.cos(turned), 0], [0, 0, 1.0]])
    built, *_ = _build(named, parents, np.array(places) @ stand.T, digest="0" * 64, family="humanoid", up=np.array([0.0, 0, 1]), roles=None)
    role = {joint.semantic: named.index(joint.joint_id) for joint in built.joints if joint.semantic in NEEDED}
    assert role == {part: parts.index(part) for part in NEEDED}
    stood = rest_world(built)[:, :3, 3]
    assert stood[parts.index("end_l"), 1] < stood[parts.index("foot_l"), 1]                           # the toes point ahead, to -y
    assert stood[role["thigh_l"], 0] > stood[role["thigh_r"], 0]


@pytest.mark.parametrize("without", [(), ("clavicle_l", "clavicle_r", "hand_l", "hand_r", "foot_l", "foot_r")])
def test_bones_whose_names_say_nothing_are_read_from_the_shape_of_the_tree(tmp_path, without) -> None:
    """A generated rig calls its bones "zv5gzc": 232 free characters of one maker were all refused (24 December). The limbs of two
    bones that such rigs have get an end that only the model sees, and the file still comes back moving as the clip says."""
    truth, names = _glb(tmp_path / "me.glb", called=NO_NAMES, without=without)
    own = load_skeleton(tmp_path / "me.glb")
    real = {joint.semantic: names[n] for n, joint in enumerate(truth.joints) if joint.semantic in NEEDED}
    added = {part: part for part in NEEDED if part not in real}
    assert _parts(own) == {**real, **added} and not set(added) & set(own.nodes)
    assert next(j for j in own.spec.joints if j.semantic == "thigh_l").translation[0] > 0                # left is where a glTF file has it
    clip = _moving(own.spec)
    add_animation(own, clip, tmp_path / "moved.glb", name="dance")
    played = _played(tmp_path / "moved.glb", "dance")
    want = ((clip_world(own.spec, clip)[..., :3, 3] - own.shift) / own.scale) @ own.turn
    for n, joint in enumerate(own.spec.joints):
        if joint.joint_id in own.nodes:
            assert np.abs(played[joint.joint_id] - want[:, n]).max() < 1e-4, joint.joint_id
    back = read_animation(load_skeleton(tmp_path / "moved.glb"), "dance")
    assert np.abs(clip_world(own.spec, back)[..., :3, 3] - clip_world(own.spec, clip)[..., :3, 3]).max() < 1e-4


@pytest.mark.parametrize("given", [False, True])
def test_the_pelvis_is_the_bone_that_carries_the_legs(given) -> None:
    """A bone "Hips" beside the legs, all under a bone "Body": the body turned round and the legs stayed behind."""
    from forge_motion.own_skeleton import _build

    bones = [("Root", -1, (0, 0, 0)), ("Body", 0, (0, 0, 0.95)), ("Hips", 1, (0, 0, 0.93)), ("Chest", 1, (0, 0, 1.3)), ("Head", 3, (0, 0, 1.6))]
    for side, x in (("L", 1), ("R", -1)):
        n = len(bones)
        bones += [(f"UpperLeg.{side}", 1, (0.1 * x, 0, 1.0)), (f"LowerLeg.{side}", n, (0.1 * x, 0, 0.5)), (f"Foot.{side}", n + 1, (0.1 * x, 0, 0.0)),
                  (f"UpperArm.{side}", 3, (0.2 * x, 0, 1.3)), (f"LowerArm.{side}", n + 3, (0.4 * x, 0, 1.3)), (f"Hand.{side}", n + 4, (0.6 * x, 0, 1.3))]
    ids, parents, places = (list(column) for column in zip(*bones))
    names = dict(zip(("pelvis", "head", "upper_arm_l", "upper_arm_r", "lower_arm_l", "lower_arm_r", "hand_l", "hand_r", "thigh_l", "thigh_r", "calf_l", "calf_r", "foot_l", "foot_r"),
                     ("Hips", "Head", "UpperArm.L", "UpperArm.R", "LowerArm.L", "LowerArm.R", "Hand.L", "Hand.R", "UpperLeg.L", "UpperLeg.R", "LowerLeg.L", "LowerLeg.R", "Foot.L", "Foot.R")))
    roles = {bone: role for role, bone in names.items()} if given else None
    build = lambda at: _build(ids, parents, np.array(at, float), digest="a" * 64, family="humanoid", up=np.array([0.0, 0.0, 1.0]), roles=roles)[0]      # noqa: E731
    role = {joint.joint_id: joint.semantic for joint in build(places).joints}
    assert role["Hips" if given else "Body"] == "pelvis" and list(role.values()).count("pelvis") == 1          # a role given by the person stays
    if not given:                                                       # a bone on the floor carries the legs too, and is no pelvis
        places[1] = (0, 0, 0.1)
        assert {joint.joint_id: joint.semantic for joint in build(places).joints}["Hips"] == "pelvis"


def test_a_foot_that_hangs_beside_its_leg_stays_at_the_end_of_its_shin(tmp_path) -> None:
    """Rigs that place a foot by hand hang it on the top bone. The model must see it as the leg's last bone, or the foot stays behind
    when the leg swings; in the file it stays where the rig has it (a free orc, 24 December)."""
    _glb(tmp_path / "me.glb", beside=True)
    own = load_skeleton(tmp_path / "me.glb")
    assert {j.joint_id: j.parent_id for j in own.spec.joints if j.semantic in ("foot_l", "foot_r")} == {"LeftFoot": "LeftLeg", "RightFoot": "RightLeg"}
    assert own.moved == {"LeftFoot", "RightFoot"}
    add_animation(own, _moving(own.spec), tmp_path / "moved.glb", name="dance")
    gltf, _ = _read_gltf(tmp_path / "moved.glb")
    foot, top = (next(n for n, node in enumerate(gltf["nodes"]) if node["name"] == name) for name in ("LeftFoot", "Hips"))
    assert foot in gltf["nodes"][top]["children"]                                                        # the file's own tree is untouched
    played = _played(tmp_path / "moved.glb", "dance")
    shin = np.linalg.norm(played["LeftFoot"] - played["LeftLeg"], axis=1)
    assert np.ptp(shin) < 1e-4 * shin.mean() and np.ptp(np.linalg.norm(played["LeftFoot"] - played["Hips"], axis=1)) > 0.01 * shin.mean()


def test_a_bone_that_only_steers_is_left_alone_and_a_paw_beside_the_tree_joins_its_leg(tmp_path) -> None:
    """A free wolf has five roots: the body, and four paws that its rig places by hand. It was refused (24 December)."""
    _glb(tmp_path / "me.glb", extra=(("PoleTarget.L", "calf_l", False, None), ("IKPaw.L", "foot_l", True, "Pad.L"), ("IKPaw.R", "foot_r", True, None)))
    own = load_skeleton(tmp_path / "me.glb", family="quadruped")
    parents = {joint.joint_id: joint.parent_id for joint in own.spec.joints}
    assert sum(parent is None for parent in parents.values()) == 1 and "PoleTarget.L" not in parents
    assert (parents["IKPaw.L"], parents["Pad.L"], parents["IKPaw.R"]) == ("LeftFoot", "IKPaw.L", "RightFoot")
    add_animation(own, _moving(own.spec), tmp_path / "moved.glb", name="dance")
    played = _played(tmp_path / "moved.glb", "dance")
    assert np.ptp(np.linalg.norm(played["IKPaw.L"] - played["LeftFoot"], axis=1)) < 1e-5


def test_a_bvh_goes_in_and_out(tmp_path) -> None:
    spec = make_rig("humanoid", seed=4)
    write_bvh(spec, MotionClip.rest(spec, 2), tmp_path / "me.bvh")
    own = load_skeleton(tmp_path / "me.bvh")
    a, b = rest_world(own.spec)[:, :3, 3], rest_world(spec)[:, :3, 3]
    assert np.abs(np.ptp(a, axis=0) / np.ptp(a[:, 2]) - np.ptp(b, axis=0) / np.ptp(b[:, 2])).max() < 0.02
    left = next(n for n, j in enumerate(own.spec.joints) if j.semantic == "thigh_l")
    assert a[left, 0] > 0.0


def test_what_the_reader_cannot_tell_is_named_in_the_error_and_can_be_given(tmp_path) -> None:
    _glb(tmp_path / "me.glb")
    gltf, data = _read_gltf(tmp_path / "me.glb")
    next(n for n in gltf["nodes"] if n["name"] == "LeftUpLeg")["name"] = "Quux"
    head = json.dumps(gltf).encode()
    head += b" " * (-len(head) % 4)
    (tmp_path / "odd.glb").write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(head) + 4) + struct.pack("<I4s", len(head), b"JSON") + head + struct.pack("<I4s", 4, b"BIN\0") + data)
    assert _parts(load_skeleton(tmp_path / "odd.glb"))["thigh_l"] == "Quux"                              # the bone above a shin is the thigh
    _glb(tmp_path / "one.glb", called=NO_NAMES, without=("thigh_l", "calf_l", "foot_l"))                  # no names, and no person's tree
    with pytest.raises(ValueError, match="thigh_l.*The bones are"):
        load_skeleton(tmp_path / "one.glb")
    truth, names = _glb(tmp_path / "me.glb", called=NO_NAMES)                                             # a file that faces the other way
    other = {names[n]: joint.semantic[:-1] + ("r" if joint.semantic.endswith("l") else "l") for n, joint in enumerate(truth.joints)
             if joint.semantic in NEEDED and joint.semantic[-2:] in ("_l", "_r")}
    assert {name: part for part, name in _parts(load_skeleton(tmp_path / "me.glb", roles=other)).items() if name in other} == other


def test_a_file_that_points_outside_its_folder_is_refused(tmp_path) -> None:
    (tmp_path / "in").mkdir()
    (tmp_path / "secret.bin").write_bytes(b"0000")
    (tmp_path / "in/me.gltf").write_text(json.dumps({"asset": {"version": "2.0"}, "nodes": [], "buffers": [{"uri": "../secret.bin", "byteLength": 4}]}))
    with pytest.raises(ValueError, match="outside"):
        load_skeleton(tmp_path / "in/me.gltf")


@pytest.mark.parametrize("odd", [{}, {"matrix": True}])
def test_an_animation_is_read_back_as_the_clip_that_was_written(tmp_path, odd) -> None:
    _glb(tmp_path / "me.glb", **odd)
    own = load_skeleton(tmp_path / "me.glb")
    clip = _moving(own.spec)
    add_animation(own, clip, tmp_path / "moved.glb", name="dance")
    again = load_skeleton(tmp_path / "moved.glb")
    assert animations(again) == ["dance"] and animations(own) == []
    back = read_animation(again, "dance")
    assert back.frames == clip.frames
    assert np.abs(clip_world(again.spec, back)[..., :3, 3] - clip_world(own.spec, clip)[..., :3, 3]).max() < 1e-4
    with pytest.raises(ValueError, match="dance"):
        read_animation(again, "walk")


def test_the_motion_of_a_bvh_is_read_with_its_skeleton(tmp_path) -> None:
    spec = make_rig("humanoid", seed=4)
    clip = _moving(spec)
    write_bvh(spec, clip, tmp_path / "me.bvh")
    own = load_skeleton(tmp_path / "me.bvh")
    back = read_bvh_motion(own, tmp_path / "me.bvh")
    a, b = clip_world(own.spec, back)[..., :3, 3], clip_world(spec, clip)[..., :3, 3] 
    names = [j.joint_id for j in spec.joints]
    order = [next(n for n, j in enumerate(own.spec.joints) if own.names[j.joint_id] == name) for name in names]
    a = a[:, order] / np.ptp(rest_world(own.spec)[:, 2, 3]) * np.ptp(rest_world(spec)[:, 2, 3])
    assert np.abs((a - a[:1, :1]) - (b - b[:1, :1])).max() < 2e-3


def test_the_same_clip_moves_two_files_alike_whichever_way_their_bones_point(tmp_path) -> None:
    # What the model says must not depend on how an artist turned the bones: before, each rig read its rotations differently.
    places = []
    for name, own_ways in (("aligned", False), ("artist", True)):
        _glb(tmp_path / f"{name}.glb", own_ways=own_ways)
        own = load_skeleton(tmp_path / f"{name}.glb")
        add_animation(own, _moving(own.spec), tmp_path / f"{name}-moved.glb", name="dance")
        played = _played(tmp_path / f"{name}-moved.glb", "dance")
        places.append(np.stack([played[joint.joint_id] for joint in own.spec.joints], axis=1))
    assert np.abs(places[0] - places[1]).max() < 1e-4


def _crouch(spec, *, lean: float = 1.2) -> MotionClip:
    """Down by 0.4 while walking off, turning left and leaning over, as the model writes it: the root bone goes with the hips."""
    t = np.linspace(0, 1, 90)
    turn, tip = quat_to_matrix(np.stack([0 * t, 0 * t, np.sin(t), np.cos(t)], 1)), quat_to_matrix(np.stack([np.sin(lean * t / 2), 0 * t, 0 * t, np.cos(lean * t / 2)], 1))
    rotations = np.tile([0.0, 0.0, 0.0, 1.0], (90, len(spec.joints), 1))
    rotations[:, 0] = matrix_to_quat(turn @ tip)
    return MotionClip(fps=30, joint_ids=[j.joint_id for j in spec.joints], rotations=rotations, root_translation=np.stack([0.5 * t, -t, -0.4 * t], 1))


@pytest.mark.parametrize("odd", [{}, {"between": False, "turned": False, "scale": 1.0}, {"matrix": True}, {"own_ways": False}])
def test_a_root_bone_on_the_floor_stays_there_and_the_body_moves_as_the_clip_says(tmp_path, odd) -> None:
    """24 December: asked to take a knee, a game character's root bone sank 0.42 body heights into the ground."""
    _glb(tmp_path / "me.glb", marker=True, **odd)
    own = load_skeleton(tmp_path / "me.glb")
    root, body = own.spec.joints[0].joint_id, under_marker(own.spec)
    assert body == 1 and own.spec.joints[0].semantic is None
    for clip in (_crouch(own.spec), _moving(own.spec)):
        add_animation(own, clip, tmp_path / "moved.glb", name="crouch")
        played = {name: own.turn @ place.T * own.scale + own.shift[:, None] for name, place in _played(tmp_path / "moved.glb", "crouch").items()}
        want = clip_world(own.spec, clip)[..., :3, 3]
        assert np.abs(played[root][2]).max() < 1e-4                                                  # never under the floor, never over it
        for n, joint in enumerate(own.spec.joints[1:], 1):
            assert np.abs(played[joint.joint_id].T - want[:, n]).max() < 1e-4, joint.joint_id
        again = load_skeleton(tmp_path / "moved.glb")                                                # a still root and moving hips are read whole
        back = clip_world(again.spec, read_animation(again, "crouch"))[..., :3, 3]
        assert np.abs(back[:, 1:] - want[:, 1:]).max() < 1e-4


def test_the_bone_on_the_floor_travels_and_turns_with_the_body() -> None:
    spec = _marked(make_rig("humanoid", seed=4))
    clip = _crouch(spec, lean=0.0)
    settled = root_on_the_floor(spec, clip)
    assert np.allclose(settled.root_translation[:, :2], clip.root_translation[:, :2]) and np.allclose(settled.root_translation[:, 2], 0.0)
    assert np.allclose(np.abs((settled.rotations[:, 0] * clip.rotations[:, 0]).sum(1)), 1.0)
    leaning = root_on_the_floor(spec, _crouch(spec))
    assert np.abs(leaning.rotations[:, 0, :2]).max() < 1e-6                                          # it turns, it never tips over
    plain = make_rig("humanoid", seed=4)
    same = _crouch(plain)
    assert under_marker(plain) is None and root_on_the_floor(plain, same) is same                    # hips on top: nothing to do


def test_the_bone_on_the_floor_is_no_body_part_to_the_checker() -> None:
    spec = _marked(make_rig("humanoid", seed=4))
    names, clip = [j.semantic for j in spec.joints], _crouch(spec, lean=0.0)
    for side in "lr":                                                                                # knees bend, so the feet stay where they are
        for part, sign in (("thigh", 1.0), ("calf", -2.0), ("foot", 1.0)):
            angle = sign * np.linspace(0, 1, 90) * 0.7
            clip.rotations[:, names.index(f"{part}_{side}")] = np.stack([np.sin(angle / 2), 0 * angle, 0 * angle, np.cos(angle / 2)], 1)
    assert not [f for f in check(spec, clip, "crouch")["faults"] if f["joint"] == "root"]
