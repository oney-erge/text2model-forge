"""Exercise independent controls on a fitted surface, including decoded skin."""
from pathlib import Path

import numpy as np
import pytest

from scripts.handling_studio import retiming_only
from test_finger_pose import _skin
from text2model_forge.asset_language.digit_motion import channels, corrections, digit_curves, inspect, verify_import
from text2model_forge.asset_language.finger_chain import DIGITS, bind_chain
from text2model_forge.asset_language.finger_pose import sample_grip
from text2model_forge.asset_language.handling_audit import _matrices, _skin as decoded_skin
from text2model_forge.asset_language.handling_score import aperture, parse_handling
from text2model_forge.asset_language.timing import _pack_glb, _read, _unpack_glb


SOURCE = (Path(__file__).parents[1]/"examples/asset-language/handling/digits.forge").read_text()


@pytest.mark.parametrize("old,new", [
    ("handling 3", "handling 2"), ("digit thumb grip", "digit claw grip"),
    ("digit thumb grip", "digit thumb perform"), ("digit thumb grip", "digit index grip"),
    ("digit index grip 0 0.55", "digit index grip nan 0.55"), ("0.55 1", "0.55 1.1"),
    ("digit thumb release 0 0.45", "digit thumb release 0.45 0.45"),
])
def test_invalid_edited_surface_score(old, new):
    with pytest.raises(ValueError):
        parse_handling(SOURCE.replace(old, new))


def test_editing_finger_timing_requires_a_new_skin_clip():
    score = parse_handling(SOURCE)
    assert retiming_only(parse_handling(SOURCE.replace("grip weapon 0.85", "grip weapon 1.5")), score)
    assert not retiming_only(parse_handling(SOURCE.replace("index grip 0", "index grip 0.2")), score)
    with pytest.raises(ValueError, match="at least one"):
        parse_handling("\n".join(s for s in SOURCE.splitlines() if not s.startswith("digit ")))


def _bake(sign):
    """Supply only a wrist skin and one animation, no body walk or physics."""
    source, rig, socket, *_ = _skin(.017, sign)
    score = parse_handling(SOURCE)
    sample = sample_grip(source, rig, socket, grasp=score.grasp)
    doc, buf = _unpack_glb(source)
    binary = bytearray(buf)
    anim = dict(name="fingers", samplers=[], channels=[])
    doc["animations"] = [anim]

    def store(values, kind, integer=False):
        arr = np.ascontiguousarray(values, dtype="<u2" if integer else "<f4")
        doc["bufferViews"].append(dict(buffer=0, byteOffset=len(binary), byteLength=arr.nbytes))
        binary.extend(arr.tobytes())
        doc["accessors"].append(dict(bufferView=len(doc["bufferViews"])-1, type=kind,
                                     count=arr.size if kind == "SCALAR" else len(arr),
                                     componentType=5123 if integer else 5126))
        return len(doc["accessors"])-1

    def drive(node, path, keys, values):
        output = store(values, "VEC4" if path == "rotation" else "SCALAR")
        anim["channels"].append(dict(sampler=len(anim["samplers"]), target=dict(node=node, path=path)))
        anim["samplers"].append(dict(input=keys, output=output))

    doc["nodes"].append(dict(name="articulated_hand", mesh=0, skin=0))
    doc["skins"] = [dict(joints=[0], inverseBindMatrices=store(np.eye(4).reshape(1, 16), "MAT4"))]
    mesh = doc["meshes"][0]
    primitive, = mesh["primitives"]
    count = len(sample["meta"])
    primitive["attributes"].update(JOINTS_0=store(np.zeros((count, 4)), "VEC4", integer=True),
                                   WEIGHTS_0=store(np.tile([1, 0, 0, 0], (count, 1)), "VEC4"))
    events = score.intervals(.4)
    t = np.unique(np.r_[np.arange(0., events[-1]["end"], 1/60),
                        np.array([d.interval(events) for d in score.digits]).ravel()])
    clock = store(t, "SCALAR")
    common = aperture(t, events)
    curves = digit_curves(sample, score.digits, events, t)
    labels, weights, masks = channels(sample, common, curves)
    assert labels[::8] == ["open_01", "index_01", "thumb_01"]
    assert weights.shape == (len(t), len(labels))
    np.testing.assert_array_equal(np.sum(masks, axis=0), 1)
    with pytest.raises(ValueError, match="lengthen"):
        digit_curves(sample, score.digits, events, t[::60])
    bind_chain(doc, binary, primitive, sample, score.grasp, 0, 1, store, drive, clock, common, curves=curves)
    mesh["weights"] = weights[0].tolist()
    mesh["extras"] = dict(targetNames=labels)
    primitive["targets"] = [dict(POSITION=store(dp, "VEC3"), NORMAL=store(dn, "VEC3"))
                            for dp, dn in corrections(sample, masks)]
    drive(1, "weights", clock, weights)
    doc["buffers"][0]["byteLength"] = len(binary)
    return _read(_pack_glb(doc, binary), anim["name"]), score, events, sample["meta"][:, 0]


@pytest.mark.parametrize("sign", [-1, 1])
def test_decoded_skin_holds_independent_fingers_without_moving_the_cuff(sign):
    clip, score, events, group = _bake(sign)
    audit = inspect(clip, events, score.digits)
    assert audit["passed"] and len(audit["instructions"]) == 4
    assert all(r["max_overlapping_pairs"] == 0 for r in audit["contact"].values())
    assert min(r["tip_travel_m"] for r in audit["instructions"]) > .02
    split = score.digits[0].interval(events)[1]
    t = np.array([0., split, events[1]["end"], events[-2]["end"]])
    (xyz, _), = decoded_skin(clip, 1, t, _matrices(clip, 1, t))
    np.testing.assert_allclose(xyz[-1], xyz[0], atol=1.e-7)
    np.testing.assert_allclose(xyz[:, group == 0]-xyz[0, group == 0], 0., atol=1.e-7)
    for name, hold in [("thumb", 0), ("index", 2)]:
        ids = group == DIGITS.index(name)+1
        np.testing.assert_allclose(xyz[1, ids], xyz[hold, ids], atol=1.e-7)
    # Send index corrections to the thumb clock while keeping the bones.
    # A rotation-only check would miss this skin-space fault.
    _, weights, _ = clip.tracks[1, "weights"]
    weights[:, 8:16] = weights[:, 16:24]
    assert not inspect(clip, events, score.digits)["passed"]


def test_import_checks_each_joint_and_digit_on_the_decoded_timeline():
    clip, _, _, _ = _bake(1)
    times = np.linspace(0., clip.grid[-1], int(clip.grid[-1]*120)+2)
    mesh = clip.doc["meshes"][0]
    w = clip.sample(1, "weights", times, tuple(mesh["weights"]))
    by_channel = w.reshape(len(times), 3, 8) @ np.arange(1, 9)/8
    by_digit = by_channel[:, [2, 0, 0, 0, 1]]
    indices = list(reversed(range(2, 17)))
    rotations = []
    for i in indices:
        q = clip.sample(i, "rotation", times, (0, 0, 0, 1))
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        rotations.append(np.degrees(2*np.arccos(np.abs(q @ q[0]).clip(0, 1))))
    imported = dict(fingerBones=[clip.doc["nodes"][i]["name"] for i in indices],
                    digitNames=list(reversed(DIGITS)), weightedVertices=list(range(15, 0, -1)),
                    samples=len(times), timeline=times, digitOpening=by_digit.ravel(),
                    flexion=np.asarray(rotations).T.ravel())
    report = dict(hand_rig=dict(positive_weights=list(range(1, 16)),
                                independent=dict(instructions=[dict(name="thumb"), dict(name="index")])),
                  hand=dict(levels=np.linspace(0., 1., 9)))
    assert verify_import(clip, report, imported)["passed"]
    with pytest.raises(ValueError, match="differ"):
        verify_import(clip, report, {**imported, "digitOpening": by_digit[:, ::-1].ravel()})
    with pytest.raises(ValueError, match="differ"):
        verify_import(clip, report, {**imported, "flexion": imported["flexion"]+1})
    with pytest.raises(ValueError, match="counts"):
        verify_import(clip, report, {**imported, "weightedVertices": [0]*15})
    with pytest.raises(ValueError, match="cover"):
        verify_import(clip, report, {**imported, "timeline": times[:-1]})
    with pytest.raises(ValueError, match="nonfinite"):
        verify_import(clip, report, {**imported, "flexion": imported["flexion"]*np.nan})
