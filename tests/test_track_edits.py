"""The local model can propose one typed physical curve at a time."""

import json

import pytest

from text2model_forge.asset_language.program import apply
from text2model_forge.asset_language.syntax import ask, exact_edit, parse
from text2model_forge.localdeploy import LocalDeployStructuredClient, StructuredResponseError

SOURCE = """asset 1 traveler "Do not pass this brief to the model"
part torso skin - - traveler reference
part blade rigid_held torso hand_r sword steel
phase approach walk torso 1 1 "Walk forward"
phase strike swing blade 1 1 "Swing"
phase leap jump torso 1.5 1 "Jump"
motion blade auto
"""


def _proposal(program, target, keys, **extra):
    calls = []

    def send(payload):
        request = payload["response_format"]["json_schema"]
        context = json.loads(payload["messages"][1]["content"])
        calls.append((request["schema"], context))
        if request["name"] == "EditIntent":
            reply = {"op": "track", "target": target, "value": ""}
        else:
            assert request["name"] == "TrackEdit"
            reply = {"keys": [{"t": t, "value": v} for t, v in keys], **extra}
        return {"choices": [{"message": {"content": json.dumps(reply)}}]}

    client = LocalDeployStructuredClient(sender=send)
    patch = ask(program, "Make the jump a little higher", client, "local")
    assert len(patch.edits) == 1 and patch.edits[0].op == "track"
    return apply(program, patch), calls


def test_local_model_can_add_first_track_and_adjust_only_that_curve():
    source = parse(SOURCE)
    target = "leap torso jump.height"
    keys = [(0, 0.14), (1, 0.14)]
    edited, ((selection, prompt), (detail, context)) = _proposal(source, target, keys)
    choices = selection["properties"]["target"]["enum"]
    assert target in choices and "strike torso drive.side" in choices
    assert "leap blade jump.height" not in choices and "approach torso drive.side" not in choices
    assert "brief" not in prompt and "parts" not in context
    assert context["unit"] == "height" and context["current"] == []
    assert set(detail["properties"]) == {"keys"}
    assert detail["properties"]["keys"]["maxItems"] == 64
    assert edited.tracks[0].keys == tuple(keys)
    assert edited.motion == source.motion and edited.parts == source.parts
    raised, calls = _proposal(edited, target, [(0, 0.16), (1, 0.16)])
    assert calls[1][1]["current"] == [{"t": t, "value": v} for t, v in keys]
    assert len(raised.tracks) == 1 and raised.tracks[0].keys[0][1] == 0.16


@pytest.mark.parametrize("target,keys,extra", [
    ("leap blade jump.height", [(0, 0.15), (1, 0.15)], {}),
    ("leap torso jump.height", [(0, 0.15), (1, 0.15)], {"channel": "drive.side"}),
    ("leap torso jump.height", [(0, 0.15), (1, 0.15)], {"unit": "m"}),
    ("leap torso jump.height", [(0, 0.24), (1, 0.24)], {}),
    ("strike torso drive.side", [(0, 0), (1, 0.1)], {}),
    ("strike torso drive.side", [(0, 0), (0.001, 0.1), (1, 0)], {}),
    ("strike torso drive.side", [], {}),
    ("strike", [(0, 0), (1, 0)], {}),
])
def test_unknown_location_unscoped_fields_and_invalid_values_rejected(target, keys, extra):
    with pytest.raises((StructuredResponseError, ValueError)):
        _proposal(parse(SOURCE), target, keys, **extra)


def test_direct_track_edits_compose_preserve_units_and_do_not_drop_clauses():
    source = parse(SOURCE)
    line = "track strike torso drive.forward leg 0 0 0.4 0.12 1 0"
    assert ask(source, line, None, "local") == exact_edit(source, line)
    edited = apply(source, exact_edit(source, f"{line} and rate approach 1.25"))
    assert edited.phases[0].rate == 1.25 and edited.tracks[0].keys[1] == (0.4, 0.12)
    assert exact_edit(source, f"{line} and adjust something") is None
    assert not apply(edited, exact_edit(edited, "untrack strike torso drive.forward")).tracks
    with pytest.raises(ValueError):
        exact_edit(source, line + "\nremove blade")

    dragon = parse(
        'asset 1 flyer "Fly"\npart body skin - - dragon blue\n'
        'part wings skin body shoulders membrane gold\nphase cruise fly body 2 1 fly\n'
    )
    flap = exact_edit(dragon, "track cruise wings wing.flap Hz 0 1 1 1.5")
    assert apply(dragon, flap).tracks[0].unit == "Hz"


def test_model_gets_the_measured_constraints_for_one_curve():
    source = parse(SOURCE + "track approach blade aim.pitch deg 0 0 1 7\n"
                   "track strike blade aim.pitch deg 0 7 1 0\n")
    target = "strike blade aim.pitch"
    edited, calls = _proposal(source, target, [(0, 7), (0.5, -5), (1, 0)])
    assert calls[1][1]["required_start"] == 7 and calls[1][1]["required_end"] == 0
    assert edited.tracks[0] == source.tracks[0]
    with pytest.raises(ValueError, match="discontinuous"):
        _proposal(source, target, [(0, 0), (0.5, -5), (1, 0)])

    case = parse(
        'asset 1 case "Open and close"\npart box static - - cube gray\n'
        'part lid rigid_jointed box hinge cover green\n'
        'phase peek open lid 1 1 peek\nphase shut close lid 1 1 shut\n'
        'track peek lid hinge.angle deg 0 0 1 52\n'
    )
    _, calls = _proposal(case, "shut lid hinge.angle", [(0, 52), (1, 0)])
    assert calls[1][1]["required_start"] == 52
