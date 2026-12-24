"""Flight controls steer the existing skin through continuous, grounded motion."""

from pathlib import Path

import numpy as np
import pytest

from text2model_forge.asset_language.flight import preview
from text2model_forge.asset_language.flight_motion import pose, trajectory
from text2model_forge.asset_language.flight_rig import rest
from text2model_forge.asset_language.syntax import parse
from text2model_forge.asset_language.timing import _unpack_glb

EXAMPLES = Path("examples/asset-language/flight")
TURN = (EXAMPLES / "dragon-turn.forge").read_text()
BASE = (EXAMPLES / "dragon.forge").read_text() + "\n"


def phases(program):
    return [(p.action, p.seconds, p.rate) for p in program.phases]


@pytest.mark.parametrize("name", ["body", "wings"])
def test_flight_kit_rejects_unbound_track_targets(name):
    renamed = parse(TURN.replace(name, "other"))
    with pytest.raises(ValueError, match="flight-v1 requires"):
        trajectory(renamed)
    with pytest.raises(ValueError, match="flight requires body and wings"):
        preview(renamed)


def test_constant_controls_match_original_and_speed_and_frequency_integrate():
    program = parse(BASE + "track cruise body flight.bank deg 0 0 1 0")
    path = trajectory(program)
    steps = phases(program)
    assert trajectory(parse(BASE)) is None
    for t in (1.15, 2.63, 3.4, 4.71, 6.4, 7.34, 9.21):
        original, tracked = pose(t, steps), pose(t, steps, trajectory=path)
        for name in rest():
            np.testing.assert_allclose(tracked[name], original[name], atol=1e-6)
    changed = parse(BASE + """track cruise body flight.speed m/s 0 4 1 8
track cruise wings wing.flap Hz 0 .5 1 2
track cruise body flight.altitude m 0 4 1 6
""")
    path = trajectory(changed)
    # A two-key smoothstep has mean (a+b)/2. Distances and turns of the
    # wing clock therefore have known integrals independent of sampling.
    start, end = path.at(1.4), path.at(4.4)
    assert end[1] - start[1] == pytest.approx(18.)
    assert (end[4] - start[4]) / (2*np.pi) == pytest.approx(3.75)
    assert path.at(2.9)[5] == pytest.approx(5. - 3.5)


def test_bank_steers_a_coordinated_turn_and_exit_stance_does_not_slide():
    program = parse(BASE + "track cruise body flight.bank deg 0 25 1 25")
    path = trajectory(program)
    omega = 9.80665 * np.tan(np.radians(25)) / 5.8
    assert path.at(4.4)[2] - path.at(1.4)[2] == pytest.approx(3*omega)
    steps = phases(program)
    frames = [pose(t, steps, trajectory=path) for t in np.linspace(8, 10, 121)]
    for name in ("wrist_l", "wrist_r", "ankle_l", "ankle_r"):
        sole = np.array([f[name] @ (0, -rest()[name][1], 0, 1) for f in frames])
        stance = sole[:, 1] < 1e-9
        assert stance.sum() > len(frames) // 2
        np.testing.assert_allclose(np.diff(sole, axis=0)[stance[:-1] & stance[1:]], 0, atol=1e-10)


def test_flight_curves_match_velocity_at_joins_after_rate_edits():
    program = parse(TURN.replace("1.4 1", "1.4 .55").replace("3 1", "3 1.45").replace("1.6 1", "1.6 .7"))
    path = trajectory(program)
    steps = phases(program)
    ends = np.cumsum([s/r for _, s, r in steps])
    for t in np.r_[0., ends]:
        h = 1e-5
        left, center, right = [pose(t+dt, steps, trajectory=path) for dt in (-h, 0., h)]
        for name in rest():
            np.testing.assert_allclose((center[name] - left[name]) / h,
                                       (right[name] - center[name]) / h, atol=.006)


def test_baked_example_keeps_controls_and_surface_with_frame_limits():
    old, old_report = preview(parse(BASE))
    data, receipt = preview(parse(TURN))
    assert old != data and old_report["surface_sha256"] == receipt["surface_sha256"]
    doc, _ = _unpack_glb(data)
    assert doc["animations"][0]["extras"]["tracks"] == receipt["tracks"]
    assert receipt["samples"] == 601
    assert receipt["lateral_m"] > 10 and 45 < receipt["final_heading_deg"] < 60
    assert receipt["horizontal_path_m"] > old_report["forward_m"]
    assert receipt["root_rise_m"] > 5.5
    with pytest.raises(ValueError, match="60 Hz"):
        parse(TURN.replace(".28 16", ".001 16"))
    with pytest.raises(ValueError, match="duration"):
        preview(parse(TURN.replace("fly body 3", "fly body 21")))
