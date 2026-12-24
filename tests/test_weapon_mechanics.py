"""Score semantics, measured donor inertia and comparison with rigid release."""

import json

import numpy as np
import pytest

from text2model_forge.asset_language.motion_score import resolve_beats, sample_program
from text2model_forge.asset_language.rigid_shapes import make_prop
from text2model_forge.asset_language.syntax import expanded_source, parse
from text2model_forge.asset_language.timing import _unpack_glb
from text2model_forge.asset_language.weapon_mechanics import carry_gain, measure_load
from text2model_forge.asset_language.weapon_trace import describe

SCORE = """asset 1 guard keeper
part body skin - - walker blue
part tool rigid_held body hand_r {shape} metal
phase go walk body 2 1 walk
phase hit swing tool 1.35 1 strike
gait go steps 4 swing 19
motion tool auto
"""


def donor(shape, scale=1.):
    doc, blob = _unpack_glb(make_prop(shape, .72))
    node, = [n for n in doc["nodes"] if "mesh" in n]
    return doc, blob, dict(node, scale=[scale]*3)


@pytest.mark.parametrize("shape", ["axe", "mace", "staff", "sword", "flamberge"])
def test_uniform_scale_cubic_mass_fifth_power_inertia(shape):
    a = measure_load(*donor(shape))
    b = measure_load(*donor(shape, 2.))
    assert a.mass > 0 and a.transverse > 0
    assert b.mass == pytest.approx(8*a.mass)
    assert np.allclose(b.centre, 2*np.array(a.centre))
    assert np.allclose(b.inertia, 32*np.array(a.inertia))
    p = parse(SCORE.format(shape=shape))
    assert parse(expanded_source(p)) == p
    m = describe(p)["mechanics"]
    assert json.loads(json.dumps(m, allow_nan=False)) == m
    assert m["shape"] == shape
    assert m["carry_gain"] == carry_gain(shape)


@pytest.mark.parametrize("shape", ["axe", "mace", "staff", "sword"])
def test_release_agrees_with_independent_held_inertia(shape):
    pytest.importorskip("mujoco")
    from text2model_forge.asset_language.drop_motion import fall

    mesh = donor(shape)
    load = measure_load(*mesh)
    _, _, drop = fall(*mesh, np.array([0.,1.,0.]), np.array([0.,0.,0.,1.]),
                      np.array([1.,0.,0.]), .019, .8, 60)
    assert drop["mass_kg"] == pytest.approx(load.mass)
    assert np.allclose(drop["centre_m"], load.centre)
    assert np.allclose(drop["grip_inertia_diagonal_kg_m2"], load.inertia)


@pytest.mark.parametrize("side", ["l", "r"])
def test_load_affects_drive_and_carry_without_retiming_or_rewriting_overrides(side):
    movements = []
    for shape in ("mace", "axe", "sword"):
        source = SCORE.format(shape=shape).replace("hand_r", "hand_"+side)
        p = parse(source)
        walk = resolve_beats(p)["go"]
        sweep = np.ptp([b.grip[1] for b in walk])
        hit = resolve_beats(p)["hit"]
        motion = (sweep, max(b.lean for b in hit), tuple((b.name,b.t) for b in hit))
        movements.append(motion)
        # One explicitly authored beat is absolute even when it replaces
        # a pose adjusted for inertia. The neighbouring poses are retained.
        q = parse(source+"beat hit cut 0.51 grip .31 1.14 -.16 aim .14 .78 .46 turn 18 sink .09 lean 9\n")
        modified = resolve_beats(q)["hit"]
        assert next(b for b in modified if b.name == "cut") == q.motion.beats[0]
        assert [b for b in modified if b.name != "cut"] == [b for b in hit if b.name != "cut"]
        z = sample_program(q, np.linspace(0, 3.35, 403))
        assert np.allclose(np.linalg.norm(z["aim"], axis=-1), 1.)
    assert movements[0][0] < movements[1][0] < movements[2][0]
    assert movements[0][1] > movements[1][1] > movements[2][1]
    assert movements[0][2] == movements[1][2] == movements[2][2]


def test_exact_retarget_preserves_load_class():
    from text2model_forge.asset_language.retarget import retarget

    def score(shape):
        return parse(SCORE.format(shape=shape))

    assert retarget(score("sword"), score("flamberge")).parts == score("flamberge").parts
    with pytest.raises(ValueError, match="load class"):
        retarget(score("axe"), score("mace"))


@pytest.mark.parametrize("hand", ["l", "r"])
@pytest.mark.parametrize("direction", [(1.,0.,0.), (0.,0.,1.), (.6,0.,-.8)])
def test_one_fixed_roll_matches_mirrored_cuts_and_ignores_root_motion(hand, direction):
    from text2model_forge.articulation.motion import matrix_to_quat
    from text2model_forge.articulation.synthetic import toy_warrior
    from text2model_forge.asset_language.weapon_trace import impact_frame

    p = parse(SCORE.format(shape="axe").replace("hand_r", "hand_"+hand))
    part = p.parts[1]
    rig = toy_warrior()["spec"]
    times = np.linspace(0., 3.35, 403)
    world = np.broadcast_to(np.eye(4), (len(times), len(rig.joints), 4, 4)).copy()
    world[:, :, 0, 3] = 10*times[:, None]
    wrist = [j.joint_id for j in rig.joints].index(part.socket)
    direction = np.array(direction)*[1 if hand == "r" else -1, 1, 1]
    world[:, wrist, :3, 3] += times[:, None]*direction
    node = dict(rotation=[0.,0.,0.,1.], translation=[.03,0.,.04])
    rotation, _ = impact_frame(p, rig, world, times, part, node, .7)
    assert np.linalg.det(rotation) == pytest.approx(1.)
    assert np.allclose(rotation[:, 1], [0., 1., 0.])
    assert abs(rotation[:, 0] @ direction) == pytest.approx(1.)
    node["rotation"] = matrix_to_quat(rotation)
    _, result = impact_frame(p, rig, world, times, part, node, .7)
    assert result["hit"]["edge_error_deg"] < 1.e-5
    assert result["hit"]["transverse_speed_m_s"] == pytest.approx(1.)


def test_extended_fall_reuses_only_accepted_velocity_but_rechecks_contacts():
    pytest.importorskip("mujoco")
    from text2model_forge.asset_language.drop_motion import fall

    mesh = donor("mace")
    args = (np.array([0.,1.,0.]), np.array([0.,0.,0.,1.]), np.array([1.,0.,0.]), .022)
    first = []

    def reject_once(point, rotation):
        first.append(point)
        return len(first) == 1

    _, _, info = fall(*mesh, *args, .8, 60, collision=reject_once)
    assert info["launch_attempts"] == 2
    launch = info["separation_velocity_m_s"]
    seen = []
    x, q, result = fall(*mesh, *args, 1., 60, launch=launch, collision=lambda pos, rot: seen.append(pos))
    assert len(seen) == len(x) == len(q)
    assert result["launch_attempts"] == 1
    assert result["separation_velocity_m_s"] == launch
    with pytest.raises(ValueError, match="no collision-free"):
        fall(*mesh, *args, 1., 60, launch=launch, collision=lambda *_: True)
    with pytest.raises(ValueError, match="does not belong"):
        fall(*mesh, *args, 1., 60, launch=[0., 100., 0.])
