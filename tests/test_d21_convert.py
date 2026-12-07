"""D2.1 conversion (data-curation-plan 8.0a): source listings, converters, the creature canonicaliser and anatomy."""
from __future__ import annotations

import json
import pickle
import zipfile
from pathlib import Path

import numpy as np
import pytest

from text2model_forge.articulation.contracts import ArticulationSpec
from text2model_forge.articulation.motion import MotionClip, clip_world, joint_positions, rest_world
from text2model_forge.learn.curation import configure
from text2model_forge.learn.curation import convert_d21 as D
from text2model_forge.learn.curation.anatomy import agrees_with_hint, family_from_anatomy
from text2model_forge.learn.synth.briefs import EXAMPLES
from text2model_forge.learn.synth.engine import synthesize
from text2model_forge.learn.synth.program import parse
from text2model_forge.learn.synth.rigs import SYNTH_FAMILIES, make_rig

from test_d21_tools import _coco

# A Holden-style skeleton (100STYLE's names) in centimetres, BVH convention: Y up, facing +Z, left on +X.
HOLDEN = [("Hips", None, (0, 0, 0)), ("Chest", "Hips", (0, 13, 0)), ("Chest2", "Chest", (0, 10, 0)),
          ("Chest3", "Chest2", (0, 9, 0)), ("Chest4", "Chest3", (0, 9, 0)), ("Neck", "Chest4", (0, 13, 0)),
          ("Head", "Neck", (0, 9, 0))]
for _side, _x in (("Left", 1), ("Right", -1)):
    HOLDEN += [(f"{_side}Collar", "Chest4", (3 * _x, 7, 0)), (f"{_side}Shoulder", f"{_side}Collar", (12 * _x, 0, 0)),
               (f"{_side}Elbow", f"{_side}Shoulder", (28 * _x, 0, 0)), (f"{_side}Wrist", f"{_side}Elbow", (25 * _x, 0, 0)),
               (f"{_side}Hip", "Hips", (9 * _x, 0, 0)), (f"{_side}Knee", f"{_side}Hip", (0, -43, 0)),
               (f"{_side}Ankle", f"{_side}Knee", (0, -42, 0)), (f"{_side}Toe", f"{_side}Ankle", (0, -8, 13))]


def _bvh(frames: int = 40, scale: float = 1.0, fps: float = 60.0) -> str:
    children: dict[str | None, list] = {}
    for name, parent, offset in HOLDEN:
        children.setdefault(parent, []).append((name, offset))

    def block(name: str, offset, depth: int) -> list[str]:
        pad = " " * depth
        head = f"{pad}ROOT {name}" if depth == 0 else f"{pad}JOINT {name}"
        channels = "CHANNELS 6 Xposition Yposition Zposition Yrotation Xrotation Zrotation" if depth == 0 else \
            "CHANNELS 3 Yrotation Xrotation Zrotation"
        lines = [head, pad + "{", f"{pad} OFFSET {' '.join(str(v * scale) for v in offset)}", f"{pad} {channels}"]
        kids = children.get(name, [])
        for kid, kid_offset in kids:
            lines += block(kid, kid_offset, depth + 1)
        if not kids:
            lines += [f"{pad} End Site", pad + " {", f"{pad}  OFFSET 0 {5 * scale} 0", pad + " }"]
        return lines + [pad + "}"]

    lines = ["HIERARCHY", *block("Hips", (0, 0, 0), 0), "MOTION", f"Frames: {frames}", f"Frame Time: {1 / fps:.6f}"]
    joints = len(HOLDEN)
    for f in range(frames):
        swing = 20 * np.sin(f / 6)
        values = [0, 93 * scale, 2.0 * f * scale, 0, 0, 0] + [0.0] * (3 * (joints - 1))
        names = [name for name, _, _ in HOLDEN]
        order = []

        def walk(name):
            order.append(name)
            for kid, _ in children.get(name, []):
                walk(kid)
        walk("Hips")
        for side, sign in (("Left", 1), ("Right", -1)):
            values[6 + 3 * (order.index(f"{side}Hip") - 1) + 1] = sign * swing   # X rotation: a leg swing
        lines.append(" ".join(f"{v:.4f}" for v in values))
        del names
    return "\n".join(lines) + "\n"


def _write_100style(root: Path, *, zipped: bool = False) -> None:
    files = {
        "100STYLE/Dataset_List.csv": "Style Name,Description,Stochastic,Symmetric,Notes\nKick,Kick with every step,No,Yes,\n",
        "100STYLE/Frame_Cuts.csv": "STYLE_NAME,FW_START,FW_STOP,ID_START,ID_STOP\nKick,10,29,N/A,N/A\n",
        "100STYLE/Kick/Kick_FW.bvh": _bvh(),
        "100STYLE/Kick/Kick_ID.bvh": _bvh(frames=20),
    }
    if zipped:
        with zipfile.ZipFile(root / "100STYLE.zip", "w") as archive:
            for name, text in files.items():
                archive.writestr(name, text)
            archive.writestr("__MACOSX/100STYLE/._Kick", "junk")
        return
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")


def _load(path: Path) -> tuple[ArticulationSpec, dict]:
    data = np.load(path, allow_pickle=False)
    meta = {key: str(data[key]) for key in ("caption_original", "provenance", "flags", "measurements", "take_id")}
    meta["frames"] = int(data["rotations"].shape[0])
    return ArticulationSpec.model_validate_json(str(data["spec_json"])), meta


@pytest.mark.parametrize("zipped", [False, True])
def test_100style_takes_are_trimmed_named_and_captioned(tmp_path: Path, zipped: bool) -> None:
    configure(tmp_path / "run")
    _write_100style(tmp_path, zipped=zipped)
    refs = {ref.take_id: ref for ref in D.list_100style(tmp_path)}
    assert set(refs) == {"100style-Kick_FW", "100style-Kick_ID"}
    assert refs["100style-Kick_FW"].trim == (10, 29) and refs["100style-Kick_ID"].trim is None
    assert refs["100style-Kick_FW"].caption_original == "kick style: Kick with every step. walking forwards."
    result = D.convert_take(refs["100style-Kick_FW"])
    assert result.written, result.flags
    spec, meta = _load(result.output)
    semantics = {j.joint_id: j.semantic for j in spec.joints}
    assert semantics["LeftHip"] == "thigh_l" and semantics["RightShoulder"] == "upper_arm_r" and semantics["Chest4"] is None
    assert meta["frames"] == 11       # frames 10-29 at 60 fps span 0.317 s: 11 frames at 30 fps
    measured = json.loads(meta["measurements"])
    assert 1.5 < measured["rest_height"] < 1.7 and measured["units_to_m"] == 0.01   # head joint at 1.56 m
    assert measured["anatomy"]["family"] == "humanoid"
    assert json.loads(meta["provenance"])["licence"].startswith("CC BY 4.0")
    rest = joint_positions(rest_world(spec))
    assert rest[:, 2].min() > -1e-6 and rest[[j.semantic for j in spec.joints].index("thigh_l"), 0] > 0   # left on +X


def test_bvh_units_come_from_the_rest_size(tmp_path: Path) -> None:
    for scale, unit in ((1.0, 0.01), (0.01, 1.0), (10.0, 0.001)):
        path = tmp_path / f"take_{scale}.bvh"
        path.write_text(_bvh(frames=4, scale=scale), encoding="utf-8")
        assert D._auto_units(path) == unit
    path = tmp_path / "tiny.bvh"
    path.write_text(_bvh(frames=4, scale=1e-5), encoding="utf-8")
    assert D._auto_units(path) is None
    configure(tmp_path / "run")
    (tmp_path / "set" / "performer_a").mkdir(parents=True)
    (tmp_path / "set" / "performer_a" / "WalkFast_03.bvh").write_text(_bvh(frames=12, scale=0.01), encoding="utf-8")
    ref = D.list_bvh_folder(tmp_path / "set", "edinburgh-locomotion", names="holden")[0]
    assert (ref.take_id, ref.performer_id, ref.caption_original) == (
        "edinburgh-locomotion-performer_a-WalkFast_03", "edinburgh-locomotion-performer_a", "walk fast")
    result = D.convert_take(ref)
    assert result.written and result.measurements["units_to_m"] == 1.0, result.flags
    assert json.loads(_load(result.output)[1]["provenance"])["use"] == "research"   # unconfirmed licence


def test_hdm05_takes_pair_with_their_actor_rig(tmp_path: Path) -> None:
    configure(tmp_path / "run")
    for name in ("HDM_bd.asf", "HDM_bd_walk2StepsLstart_001_120.amc", "HDM_bd_01-01_01_120.amc", "HDM_mm_kickRSide1Reps_002_120.amc"):
        (tmp_path / name).write_text("x", encoding="utf-8")
    refs = {ref.take_id: ref for ref in D.list_hdm05(tmp_path)}
    walk, scene, kick = refs["hdm05-HDM_bd_walk2StepsLstart_001_120"], refs["hdm05-HDM_bd_01-01_01_120"], refs["hdm05-HDM_mm_kickRSide1Reps_002_120"]
    assert walk.caption_original == "walk 2 steps lstart" and walk.fps == 120.0 and walk.asf_member == "HDM_bd.asf"
    assert scene.caption_original == "HDM05 scene 01-01_01" and scene.extra["motion_class"] is None
    assert kick.asf is None and D.convert_take(kick).reason == "FileNotFoundError"


CMU_ZIP = Path("C:/Users/oneye/t2mf-native/train/t2-loco-data-v1/sources/cmu-mocap/allasfamc.zip")


@pytest.mark.skipif(not CMU_ZIP.exists(), reason="needs the local CMU download (ASF/AMC like HDM05's)")
def test_hdm05_converts_with_the_asf_amc_reader(tmp_path: Path) -> None:
    configure(tmp_path / "run")
    with zipfile.ZipFile(CMU_ZIP) as archive:
        (tmp_path / "HDM_bd.asf").write_bytes(archive.read("all_asfamc/subjects/02/02.asf"))
        (tmp_path / "HDM_bd_walk4StepsRstart_001_120.amc").write_bytes(archive.read("all_asfamc/subjects/02/02_01.amc"))
    result = D.convert_take(D.list_hdm05(tmp_path)[0])
    assert result.written, result.flags
    assert result.measurements["anatomy"]["family"] == "humanoid" and result.measurements["height_check"] == "ok"


def test_aistpp_keypoints_become_a_forge_take(tmp_path: Path) -> None:
    configure(tmp_path / "run")
    spec0 = make_rig("humanoid", seed=3)
    clip0, _ = synthesize(parse(EXAMPLES["humanoid"][0])[0], spec0)
    kp = _coco(spec0, clip0)[..., [0, 2, 1]] * np.array([1, 1, -1]) * 100.0      # AIST++: Y up, centimetres
    (tmp_path / "keypoints3d").mkdir()
    for name in ("gWA_sBM_cAll_d26_mWA0_ch01", "gBR_sFM_cAll_d04_mBR0_ch02"):
        with (tmp_path / "keypoints3d" / f"{name}.pkl").open("wb") as stream:
            pickle.dump({"keypoints3d": kp, "keypoints3d_optim": kp}, stream)
    (tmp_path / "ignore_list.txt").write_text("gBR_sFM_cAll_d04_mBR0_ch02\n", encoding="utf-8")
    refs = D.list_aistpp(tmp_path)
    assert [r.take_id for r in refs] == ["aistpp-gWA_sBM_cAll_d26_mWA0_ch01"]
    assert refs[0].caption_original == "a dancer performs basic waack dance moves" and refs[0].performer_id == "aistpp-d26"
    result = D.convert_take(refs[0])
    assert result.written, result.flags
    assert result.measurements["anatomy"]["family"] == "humanoid" and 1.3 < result.measurements["rest_height"] < 2.1


def _creature_clip(yaw_deg: float, lift: float) -> tuple[ArticulationSpec, MotionClip]:
    from text2model_forge.learn.curation import convert as pc
    spec = make_rig("quadruped", seed=2)
    clip, _ = synthesize(parse(EXAMPLES["quadruped"][0])[0], spec)
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    spec, clip = pc._rotate_spec(spec, turn), pc._rotate_clip(clip, turn)
    return spec, pc._shift_root_z(clip, -lift)


def test_creatures_are_turned_to_face_minus_y_and_grounded() -> None:
    spec, clip = _creature_clip(yaw_deg=100.0, lift=0.3)
    out = D.canonicalize_creature(spec, clip)
    rest = joint_positions(rest_world(out["spec"]))
    ids = [j.joint_id for j in out["spec"].joints]
    assert rest[ids.index("head"), 1] < rest[ids.index("pelvis"), 1] - 0.2       # head toward -Y
    assert abs(rest[ids.index("head"), 0]) < 0.02
    world = joint_positions(clip_world(out["spec"], out["clip"]))
    assert abs(np.percentile(world[:, :, 2], 5)) < 1e-6 and not out["flags"]["lr_mismatch"]
    assert out["measurements"]["height_check"] == "ok"


def test_game_packs_need_a_licence_and_give_one_take_per_action(tmp_path: Path) -> None:
    configure(tmp_path / "run")
    pack = tmp_path / "pack"
    pack.mkdir()
    (pack / "Fox.glb").write_bytes(b"glb")
    spec, clip = _creature_clip(yaw_deg=180.0, lift=0.0)

    def importer(path, *, blender, family, licence):
        return {"spec": spec, "clips": {"Walk": clip, "Idle_Sit": clip}, "fps": 30.0}

    with pytest.raises(SystemExit):
        D.convert_assets(pack, "quaternius-animated", blender=Path("blender"), importer=importer)
    (pack / "licence.json").write_text(json.dumps({"licence": "CC0 1.0", "url": "https://quaternius.com/"}), encoding="utf-8")
    results = D.convert_assets(pack, "quaternius-animated", blender=Path("blender"), importer=importer)
    assert [r.take_id for r in results] == ["quaternius-animated-Fox-Walk", "quaternius-animated-Fox-Idle_Sit"]
    assert all(r.written for r in results)
    _, meta = _load(results[0].output)
    assert meta["caption_original"] == "fox: walk" and json.loads(meta["provenance"])["bucket"] == "commercial"
    assert json.loads(meta["measurements"])["anatomy"]["family"] == "quadruped"


@pytest.mark.parametrize("family", SYNTH_FAMILIES)
def test_family_comes_from_the_skeleton(family: str) -> None:
    anatomy = family_from_anatomy(make_rig(family))      # four legs and wings: dragon (reviewer, 5 December)
    assert anatomy.family == family, anatomy.evidence


def test_a_long_tail_on_two_legs_is_a_kaiju_and_a_short_one_stays_a_humanoid() -> None:
    # 7 December: D2.1's raptor-like rigs (tails 0.85-1.21 of their height) lunge with their jaws; its people with
    # tails (0.47-0.52) walk and gesture. Both read humanoid before the rule.
    base = make_rig("humanoid")
    pelvis = next(j for j in base.joints if j.semantic == "pelvis")

    def with_tail(length_h: float):
        from text2model_forge.articulation.motion import standing_height
        step = length_h * standing_height(base) / 4      # four bones; the length is what counts, not the direction
        tail, parent = [], pelvis.joint_id
        for n in range(1, 5):
            tail.append(pelvis.model_copy(update={"joint_id": f"tail_{n:02d}", "semantic": f"tail_{n:02d}",
                                                  "parent_id": parent, "translation": (0.0, step, 0.0),
                                                  "rotation_xyzw": (0.0, 0.0, 0.0, 1.0)}))
            parent = f"tail_{n:02d}"
        return base.model_copy(update={"joints": [*base.joints, *tail]})

    short, long = family_from_anatomy(with_tail(0.5)), family_from_anatomy(with_tail(1.0))
    assert short.family == "humanoid", short.evidence
    assert long.family == "kaiju", long.evidence


def test_family_without_names_is_counted_by_shape_and_not_confident() -> None:
    for family in ("humanoid", "quadruped", "arthropod", "serpent"):
        spec = make_rig(family)
        ids = [j.joint_id for j in spec.joints]
        joints = [j.model_copy(update={"joint_id": f"j{n:02d}", "semantic": None, "side": None,
                                       "parent_id": None if j.parent_id is None else f"j{ids.index(j.parent_id):02d}"})
                  for n, j in enumerate(spec.joints)]
        anatomy = family_from_anatomy(spec.model_copy(update={"joints": joints}))
        assert anatomy.family == family and not anatomy.confident, (family, anatomy.evidence)


def test_quadrupeds_on_biped_skeletons_and_winged_insects() -> None:
    spec = make_rig("quadruped")
    rename = {"front_upper_leg_l": "LeftArm", "front_lower_leg_l": "LeftForeArm", "front_foot_l": "LeftHand",
              "front_upper_leg_r": "RightArm", "front_lower_leg_r": "RightForeArm", "front_foot_r": "RightHand",
              "back_thigh_l": "LeftUpLeg", "back_thigh_r": "RightUpLeg"}
    joints = [j.model_copy(update={"joint_id": rename.get(j.joint_id, j.joint_id), "semantic": None,
                                   "parent_id": rename.get(j.parent_id, j.parent_id)}) for j in spec.joints]
    anatomy = family_from_anatomy(spec.model_copy(update={"joints": joints}))
    assert anatomy.family == "quadruped" and any("front legs" in e for e in anatomy.evidence)
    insect = make_rig("arthropod")
    winged = insect.model_copy(update={"joints": [*insect.joints, insect.joints[1].model_copy(
        update={"joint_id": "wing_l", "parent_id": insect.joints[0].joint_id, "semantic": None})]})
    assert family_from_anatomy(winged).family == "arthropod"
    assert agrees_with_hint(family_from_anatomy(make_rig("bird")), "avian") is True
    assert agrees_with_hint(family_from_anatomy(make_rig("bird")), "unknown") is None


def test_adult2child_performers_come_from_the_file_name(tmp_path) -> None:
    """Every adult sits in bvh/adult/; the folder would make them one performer (reviewer, 6 December)."""
    import zipfile

    from text2model_forge.learn.curation.convert_d21 import list_bvh_folder

    archive = tmp_path / "Kinder.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for name in ("zenodo/bvh/adult/POSE-adult001-jog-001_01.bvh", "zenodo/bvh/adult/POSE-adult002-jog-001.bvh",
                     "zenodo/bvh/child/POSE-child013-fast_punch_left-002.bvh"):
            z.writestr(name, "HIERARCHY\n")
    refs = list_bvh_folder(tmp_path, "adult2child")
    assert sorted(r.performer_id for r in refs) == ["adult2child-adult001", "adult2child-adult002", "adult2child-child013"]
    other = list_bvh_folder(tmp_path, "sam")
    assert {r.performer_id for r in other} == {"sam-adult", "sam-child"}          # other sets keep the folder rule


def test_a_bvh_recorded_in_a_z_up_world_is_turned_back_to_y_up(tmp_path) -> None:
    """Six Adult2Child performers bake a +90 degree X tilt into the root: the body stands along +Z, and the gate saw
    it upside down (reviewer, 6 December). The root turns back; a normal Y-up take is left alone."""
    import numpy as np

    from text2model_forge.articulation.motion import clip_world
    from text2model_forge.learn.curation import convert_d21 as C

    def bvh(root_rotation_x: float, root_y: float, root_z: float) -> bytes:
        return f"""HIERARCHY
ROOT Subject001:Hips
{{
  OFFSET 0 0 0
  CHANNELS 6 Xposition Yposition Zposition Xrotation Yrotation Zrotation
  JOINT Subject001:Head
  {{
    OFFSET 0 60 0
    CHANNELS 3 Xrotation Yrotation Zrotation
    End Site
    {{
      OFFSET 0 10 0
    }}
  }}
  JOINT Subject001:LeftUpLeg
  {{
    OFFSET 10 0 0
    CHANNELS 3 Xrotation Yrotation Zrotation
    End Site
    {{
      OFFSET 0 -80 0
    }}
  }}
}}
MOTION
Frames: 2
Frame Time: 0.0083333
0 {root_y} {root_z} {root_rotation_x} 0 0 0 0 0 0 0 0
0 {root_y} {root_z} {root_rotation_x} 0 0 0 0 0 0 0 0
""".encode()

    results = {}
    for label, text in (("y_up", bvh(0, 90, 5)), ("z_up", bvh(90, 5, 90))):
        ref = C.TakeRef("adult2child", label, label, label, "stand", "bvh", lambda t=text: t, f"{label}.bvh")
        motion, unit, up = C._read(ref, tmp_path)
        w = clip_world(motion.spec, motion.clip)[0, :, :3, 3]
        results[label] = (w[1] - w[0], w[0] / unit)        # the root back in file units
    for label in ("y_up", "z_up"):
        head_minus_hips, hips = results[label]
        assert head_minus_hips[1] > 0.5 and abs(head_minus_hips[2]) < 1e-6, (label, head_minus_hips)
    np.testing.assert_allclose(results["z_up"][1], [0.0, 90.0, -5.0], atol=1e-6)   # (x, y, z) -> (x, z, -y)
    np.testing.assert_allclose(results["y_up"][1], [0.0, 90.0, 5.0], atol=1e-6)    # untouched


def test_a_z_up_take_whose_performer_bends_for_a_while_is_still_turned_back(tmp_path) -> None:
    """The up axis is a vote over frames. Seven SAM takes, whose performers duck or bend for 20-40% of the take, moved
    the mean head direction far enough along Y that the old rule (mean z above twice mean |y|) kept them lying on their
    side, and the gate saw them inverted (reviewer, 6 December)."""
    from text2model_forge.articulation.motion import clip_world
    from text2model_forge.learn.curation import convert_d21 as C

    tilts = [90] * 6 + [20] * 4                 # upright along +Z for 6 frames, then bent far over for 4
    lines = "\n".join(f"0 5 90 {x} 0 0 0 0 0" for x in tilts)
    text = f"""HIERARCHY
ROOT Hips
{{
  OFFSET 0 0 0
  CHANNELS 6 Xposition Yposition Zposition Xrotation Yrotation Zrotation
  JOINT Head
  {{
    OFFSET 0 60 0
    CHANNELS 3 Xrotation Yrotation Zrotation
    End Site
    {{
      OFFSET 0 10 0
    }}
  }}
}}
MOTION
Frames: {len(tilts)}
Frame Time: 0.0083333
{lines}
""".encode()
    ref = C.TakeRef("sam", "sam-0000000", "sam-0000000", "subject_1", "react", "bvh", lambda: text, "0000000.bvh")
    motion, _, _ = C._read(ref, tmp_path)
    head_minus_hips = clip_world(motion.spec, motion.clip)[0, 1, :3, 3] - clip_world(motion.spec, motion.clip)[0, 0, :3, 3]
    assert head_minus_hips[1] > 0.5 and abs(head_minus_hips[2]) < 1e-6, head_minus_hips   # upright in BVH's Y-up again


def test_a_skeleton_that_is_itself_z_up_turns_whole_so_its_rest_pose_stands_too(tmp_path) -> None:
    """SAM's offsets run along Z. Turning only the root stood the motion up but left the rest pose lying flat, and the
    anatomy check called every SAM skeleton a quadruped (reviewer, 6 December). Offsets turn and rotations are
    conjugated: the rest stands along Y, and every joint's world position is the old one turned the same way."""
    import numpy as np

    from text2model_forge.articulation.motion import clip_world, rest_world
    from text2model_forge.learn.curation import convert_d21 as C
    from text2model_forge.learn.mocap_formats import read_bvh

    frames = [(5, 3, 90, 0, 0, 0, 10, 0, 0, -20, 15, 0), (6, 3, 91, 5, 0, 0, 0, 10, 0, 30, 0, 5)]
    text = """HIERARCHY
ROOT Hips
{
  OFFSET 0 0 0
  CHANNELS 6 Xposition Yposition Zposition Xrotation Yrotation Zrotation
  JOINT Head
  {
    OFFSET 0 0 60
    CHANNELS 3 Xrotation Yrotation Zrotation
    End Site
    {
      OFFSET 0 0 10
    }
  }
  JOINT LeftUpLeg
  {
    OFFSET 10 0 0
    CHANNELS 3 Xrotation Yrotation Zrotation
    End Site
    {
      OFFSET 0 0 -80
    }
  }
}
MOTION
Frames: 2
Frame Time: 0.0083333
""" + "\n".join(" ".join(str(v) for v in f) for f in frames) + "\n"
    ref = C.TakeRef("sam", "sam-0000001", "sam-0000001", "sam-subject_1", "a person reacts", "bvh", lambda: text.encode(), "0000001.bvh")
    motion, unit, _ = C._read(ref, tmp_path)
    (tmp_path / "raw.bvh").write_text(text, encoding="utf-8")
    raw = read_bvh(tmp_path / "raw.bvh", source_sha256="0" * 64, scale=unit, source="sam", clip_name="raw")
    rest = rest_world(motion.spec)[:, :3, 3]
    assert rest[1, 1] - rest[0, 1] > 0.5 and abs(rest[1, 2] - rest[0, 2]) < 1e-9          # head above hips along Y at rest
    turned = clip_world(raw.spec, raw.clip)[..., :3, 3] @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])  # (x, y, z) -> (x, z, -y)
    np.testing.assert_allclose(clip_world(motion.spec, motion.clip)[..., :3, 3], turned, atol=1e-9)


def test_sam_captions_and_performers_come_from_the_dataset_index_files(tmp_path) -> None:
    """SAM's takes are 7-digit ids; the setting, performer and ignore list come from its three index files."""
    from text2model_forge.learn.curation.convert_d21 import list_sam, sam_caption, sam_classes, sam_subjects

    folder = tmp_path / "extracted" / "sam"
    (folder / "bvh").mkdir(parents=True)
    (tmp_path / "audio.txt").write_text("005 bark 3\n072 thunder 1\n\n066 siren 1\n", encoding="utf-8")
    (folder / "subject_ids.txt").write_text("subject_1\n0050010\n0050012\n0720301\n\nsubject_2\n0660000\n", encoding="utf-8")
    (folder / "ignore_list.txt").write_text("0050012\n", encoding="utf-8")
    for take in ("0050010", "0050012", "0720301", "0660000", "0010000"):        # the last has no performer
        (folder / "bvh" / f"{take}.bvh").write_text("HIERARCHY\n", encoding="utf-8")
    assert sam_classes((tmp_path / "audio.txt").read_text(encoding="utf-8")) == {"005": "bark", "072": "thunder", "066": "siren"}
    assert sam_subjects((folder / "subject_ids.txt").read_text(encoding="utf-8"))["0660000"] == "sam-subject_2"
    classes = {"005": "bark", "072": "thunder"}
    # id digits: 0-2 audio clip, 3 direction (0 front), 4 speaker, 5 distance (1 far), 6 genre (0 insensitive, 2 sensitive)
    assert sam_caption("0050010", classes) == "a person reacts a little to a dog barking in front of them, far away"
    assert sam_caption("0720301", classes) == "a person reacts to thunder in front of them, close by"
    assert sam_caption("0723112", classes) == "a person reacts strongly to thunder behind them, far away"
    refs = {r.take_id: r for r in list_sam(tmp_path)}
    assert sorted(refs) == ["sam-0050010", "sam-0660000", "sam-0720301"]          # ignored and performer-less takes are out
    assert refs["sam-0720301"].performer_id == "sam-subject_1" and refs["sam-0660000"].performer_id == "sam-subject_2"
    assert refs["sam-0050010"].caption_original.startswith("a person reacts") and "dog barking" in refs["sam-0050010"].caption_original


def test_shards_are_disjoint_complete_and_their_reports_merge(tmp_path, monkeypatch) -> None:
    from text2model_forge.learn.curation import convert_d21 as C

    refs = [C.TakeRef("x", f"x-{n}", "p", "r", "c", "bvh", lambda: b"", f"{n}.bvh") for n in range(10)]
    monkeypatch.setitem(C.LISTINGS, "x", lambda root: refs)
    seen = []
    monkeypatch.setattr(C, "convert_take", lambda ref, overwrite=False: seen.append(ref.take_id) or C.pc.ConversionResult(
        take_id=ref.take_id, output=tmp_path / "o.npz", written=ref.take_id != "x-3", reason="" if ref.take_id != "x-3" else "bad"))
    slices = []
    for k in (1, 2, 3):
        seen.clear()
        results = C.convert_source("x", tmp_path, shard=(k, 3))
        slices.append(list(seen))
        C.write_report(results, tmp_path / f"conversion_x.shard{k}of3.json")
    assert sorted(sum(slices, [])) == sorted(r.take_id for r in refs) and all(len(set(a) & set(b)) == 0 for a in slices for b in slices if a is not b)
    merged = C.merge_shard_reports(tmp_path, "x")
    assert merged["takes"] == 10 and merged["written"] == 9 and merged["not_written"] == {"bad": 1}
    assert (tmp_path / "conversion_x.json").exists() and len(merged["shards"]) == 3
    assert C.parse_shard("2/4") == (2, 4) and C.parse_shard(None) is None
    import pytest

    for bad in ("0/4", "5/4", "two"):
        with pytest.raises(ValueError):
            C.parse_shard(bad)


def test_robomocap_lists_one_take_per_valid_episode_with_its_instruction(tmp_path) -> None:
    """RoboMoCap (CC BY 4.0): the BVH, the instruction as the caption, the participant as the performer."""
    import json as _json

    from text2model_forge.learn.curation import convert_d21 as C

    session = tmp_path / "actions" / "locomotion" / "L001" / "session_001"
    (session / "raw" / "mocap").mkdir(parents=True)
    (session / "raw" / "mocap" / "Body0.bvh").write_text("HIERARCHY\n", encoding="utf-8")
    (session / "meta.json").write_text(_json.dumps({"participant": "Alex B", "session_id": "s001"}), encoding="utf-8")
    (session / "annotations.json").write_text(_json.dumps({"primitive": "L001", "instruction": "Walk to the cone.", "episodes": [
        {"id": "a", "quality": "valid", "t_start": 1.0, "t_end": 3.5, "instruction": "Walk to the cone and back."},
        {"id": "b", "quality": "invalid", "t_start": 4.0, "t_end": 6.0}]}), encoding="utf-8")
    (tmp_path / "actions" / "empty").mkdir()
    (tmp_path / "actions" / "empty" / "annotations.json").write_text("{}", encoding="utf-8")       # no BVH: skipped
    refs = C.list_robomocap(tmp_path)
    assert len(refs) == 1
    ref = refs[0]
    assert ref.source_id == "robomocap" and ref.performer_id == "robomocap-Alex_B"           # pc._safe_id(participant)
    assert ref.trim == (120, 420) and ref.fps == 120.0 and ref.caption_original == "Walk to the cone and back."
    assert ref.member.endswith("raw/mocap/Body0.bvh") and "robomocap" in C.SOURCE_UNITS
