"""Forty everyday requests (``forge_motion.everyday``, plan D3): the list, the reading check and the pass rule."""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion import direct as D  # noqa: E402
from forge_motion import everyday as E  # noqa: E402

FAMILY = {"warrior": "humanoid", "person": "humanoid", "animal": "quadruped"}


def test_forty_requests_five_on_an_animal_and_every_expected_action_can_be_read():
    assert len(E.REQUESTS) == 40 and Counter(r.who for r in E.REQUESTS)["animal"] == 5
    assert len({r.text for r in E.REQUESTS}) == 40
    for request in E.REQUESTS:
        readable = set(D.actions_for(FAMILY[request.who]))
        for actions, _ in request.expect:
            assert actions & readable, (request.text, sorted(actions))


def test_a_reading_is_right_only_with_the_actions_in_order_and_the_counts_said():
    request = E.R("warrior", "Swing the sword twice, then raise the shield and block.", (E.STRIKE, 2), "block")
    assert E.read_right(request, [D.Step("attack_strike", 2), D.Step("block")])
    assert not E.read_right(request, [D.Step("block"), D.Step("attack_strike", 2)])           # order
    assert not E.read_right(request, [D.Step("attack_strike", 1), D.Step("block")])           # count
    assert not E.read_right(request, [D.Step("attack_strike", 2), D.Step("block"), D.Step("idle")])
    fall = E.R("person", "Get hit and fall.", "hit_react", E.FALL)
    assert E.read_right(fall, [D.Step("hit_react"), D.Step("die")])                         # either word reads it right


def test_a_request_passes_only_when_read_right_made_and_clean():
    request = E.R("person", "Walk forward, then wave.", "walk_forward", "wave")
    steps = [D.Step("walk_forward"), D.Step("wave")]
    good = {"complete": True, "checks": {"no_glitch": True, "smooth": True, "no_penetration": True}}
    assert E.judged(request, steps, good)["passed"]
    assert not E.judged(request, steps, {**good, "complete": False})["passed"]
    assert not E.judged(request, steps, {**good, "checks": {**good["checks"], "smooth": False}})["passed"]
    assert not E.judged(request, steps, {**good, "checks": {}})["passed"]
    assert not E.judged(request, [D.Step("wave")], good)["passed"]
    assert not E.judged(request, None, None)["passed"]
