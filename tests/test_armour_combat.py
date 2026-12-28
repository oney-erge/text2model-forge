"""Combat actions keep feet on the ground, weapons in hand and phases joined, on every body."""

from pathlib import Path

import numpy as np
import pytest

from text2model_forge.asset_language.biped import SLOTS, preview
from text2model_forge.asset_language.folk import BUILDS, OGRE, PLATE
from text2model_forge.asset_language.combat import AIMS, BACK, NECK, SCORES, STRIKES as NAMES, _aimed, body_frame, matrix, watching, within
from text2model_forge.asset_language.syntax import parse, read
from text2model_forge.asset_language.timing import _accessor, _unpack_glb

BODY = {
    "knight": ["part body skin - - plate #2F62C9", "part head skin body neck visor #8FA7C4",
               "part weapon rigid_held body hand_right sword #E4EEF7", "part shield rigid_mounted body forearm_left round #2F62C9",
               "part cape cloth body shoulders pleated #2348A8"],
    "warden": ["part body skin - - bulwark #27488C", "part head skin body neck war_mask #5E7FAF",
               "part weapon rigid_held body hand_right mace #D9E4EE", "part shield rigid_mounted body forearm_left tower #2F62C9"],
    "ranger": ["part body skin - - leather #3C8B4A", "part head skin body neck hood #2E7D46",
               "part bow rigid_held body hand_left recurve #A9642F", "part quiver rigid_mounted body back arrows #D8412F"],
    "raider": ["part body skin - - scrap #6A3FA0", "part head skin body neck goblin #E08A35", "part helmet rigid_mounted head crown mohawk #8E35C9",
               "part weapon rigid_held body hand_right dagger #DCE4EC", "part offhand rigid_held body hand_left dagger #DCE4EC"],
    "ogre": ["part body skin - - hide #7C3B2B", "part head skin body neck ogre #C98B5E", "part weapon rigid_held body hand_right club #5B6070"],
    "siege": ["part body skin - - siege #7D2424", "part head skin body neck ogre #8C8FA3", "part helmet rigid_mounted head crown horned #4A4E5E",
              "part weapon rigid_held body hand_right maul #5A2020"],
}


def program(name, *phases, also=()):
    lines = [f'asset 1 {name} "A fighter"', *also, *BODY[name]]
    lines += [f'phase p{i} {a} {t} {s} 1 "{a}"' for i, (a, t, s) in enumerate(phases)]
    return parse("\n".join(lines) + "\n")


class Clip:
    def __init__(self, program):
        data, self.report = preview(program)
        self.doc, buf = _unpack_glb(data)
        self.nodes = self.doc["nodes"]
        self.ids = {n["name"]: i for i, n in enumerate(self.nodes)}
        self.parent = {c: i for i, n in enumerate(self.nodes) for c in n.get("children", [])}
        (clip,) = self.doc["animations"]
        self.tracks = {}
        for c in clip["channels"]:
            sampler = clip["samplers"][c["sampler"]]
            kind = "VEC4" if c["target"]["path"] == "rotation" else "VEC3"
            self.tracks[c["target"]["node"], c["target"]["path"]] = _accessor(self.doc, buf, sampler["output"], kind)
            self.times = _accessor(self.doc, buf, sampler["input"], "SCALAR").ravel()

    def world(self, name, frame):
        m, i = np.eye(4), self.ids[name]
        while i is not None:
            node = self.nodes[i]
            get = lambda prop, rest, i=i, node=node: (  # noqa: E731
                self.tracks[i, prop][frame] if (i, prop) in self.tracks else node.get(prop, rest)
            )
            local = np.eye(4)
            local[:3, :3] = matrix(get("rotation", (0, 0, 0, 1))) @ np.diag(get("scale", (1, 1, 1)))
            local[:3, 3] = get("translation", (0, 0, 0))
            m, i = local @ m, self.parent.get(i)
        return m

    def points(self, name, local=(0, 0, 0)):
        return np.array([(self.world(name, f) @ (*local, 1))[:3] for f in range(len(self.times))])

    def at(self, seconds):
        return int(np.argmin(abs(self.times - seconds)))


STRIKES = [("knight", 0.94), ("warden", 0.78), ("raider", 0.48), ("ogre", 0.7), ("siege", 0.63)]


@pytest.mark.parametrize(("name", "tip"), STRIKES)
def test_strike_peaks_at_contact_with_planted_feet(name, tip):
    clip = Clip(program(name, ("swing", "weapon", 0.8)))
    (phase,) = clip.report["intervals"]
    path = clip.points("weapon", (0, tip, 0))
    speed = np.linalg.norm(np.diff(path, axis=0), axis=1) * 60
    contact = clip.at(phase["contact_s"])
    # The weapon is fastest just before it lands and is in front of the body when it does.
    assert contact - 8 <= np.argmax(speed) <= contact + 5
    assert path[contact, 2] > path[0, 2] + 0.25 and path[contact, 2] > clip.points("body")[contact, 2] + 0.4
    assert speed.max() > 5 * np.median(speed[-6:])
    for side in ("left", "right"):
        ankle = clip.points("foot_" + side)
        assert ankle[:, 1].min() == pytest.approx(ankle[0, 1], abs=2e-3)
    # One foot carries the weight at every instant.
    low = np.minimum(*(clip.points("foot_" + s)[:, 1] for s in ("left", "right")))
    assert low.max() < low[0] + 4e-3


NAMED = [("knight", "slash", 0.94), ("knight", "chop", 0.94), ("knight", "thrust", 0.94), ("knight", "sweep", 0.94), ("warden", "slam", 0.78),
         ("raider", "flurry", 0.48), ("raider", "leap", 0.48), ("ogre", "smash", 0.7), ("ogre", "sweep", 0.7), ("siege", "slam", 0.63)]


@pytest.mark.parametrize(("name", "strike", "tip"), NAMED)
def test_named_strikes_land_at_their_contact(name, strike, tip):
    source = program(name, ("idle", "body", 1), ("swing", "weapon", 1.0), ("idle", "body", 1))
    source.phases[1].strike = strike
    clip = Clip(source)
    phase = clip.report["intervals"][1]
    assert phase["strike"] == strike
    path = clip.points("weapon", (0, tip, 0))
    first, last, contact = clip.at(phase["start_s"]), clip.at(phase["end_s"]), clip.at(phase["contact_s"])
    speed = np.linalg.norm(np.diff(path, axis=0), axis=1) * 60
    assert contact - 12 <= first + np.argmax(speed[first:last]) <= contact + 6
    # The blow lands ahead of where the body started, and the actor returns to that place.
    assert path[contact, 2] > clip.points("body")[first, 2] + 0.45
    np.testing.assert_allclose(path[last], path[first], atol=0.03)
    lowest = min(clip.points("foot_" + side)[:, 1].min() for side in ("left", "right"))
    assert lowest == pytest.approx(clip.points("foot_left")[0, 1], abs=3e-3)


def test_march_keeps_one_foot_down_and_its_stance_foot_still():
    clip = Clip(program("knight", ("march", "body", 5)))
    (phase,) = clip.report["intervals"]
    period = 5 / phase["cycles"]
    steady = slice(clip.at(period), clip.at(5 - period))
    feet = [clip.points("foot_" + s)[steady] for s in ("left", "right")]
    down = [f[:, 1] < clip.points("foot_left")[0, 1] + 2e-3 for f in feet]
    # It never leaves the ground, and both feet are on it for part of every step.
    assert np.all(down[0] | down[1]) and np.any(down[0] & down[1])
    for foot, contact in zip(feet, down, strict=True):
        held = contact[1:] & contact[:-1]
        assert np.abs(np.diff(foot[:, 2])[held]).max() < 0.012
    assert clip.points("body")[-1, 2] == pytest.approx(phase["end_z"], abs=1e-6)


def _steady(clip, seconds):
    """The frames of a walk between its first and its last cycle, where it is up to speed."""
    (phase,) = clip.report["intervals"]
    period = seconds / phase["cycles"]
    return slice(clip.at(period), clip.at(seconds - period))


def _soles(clip, build, steady):
    """The ball and the heel of each foot, which are what stands on the ground."""
    return {side: [clip.points("foot_" + side, (0, -build.ankle, at * build.leg))[steady] for at in (0.36, -0.12)] for side in ("left", "right")}


NATURAL = [("knight", PLATE, "march", 5), ("ogre", OGRE, "march", 5), ("raider", BUILDS["scrap"], "march", 5), ("knight", PLATE, "run", 3), ("raider", BUILDS["scrap"], "run", 3)]


@pytest.mark.parametrize(("name", "build", "action", "seconds"), NATURAL)
def test_a_natural_walk_rolls_its_feet_on_the_ground_and_not_through_it(name, build, action, seconds):
    first, clip = (Clip(program(name, (action, "body", seconds), also=also)) for also in ((), ("carriage natural",)))
    # The kit's first walk tips a foot about its ankle, so its toes go under the floor.
    assert min(point[:, 1].min() for points in _soles(first, build, _steady(first, seconds)).values() for point in points) < -0.02
    soles = _soles(clip, build, _steady(clip, seconds))
    assert min(point[:, 1].min() for points in soles.values() for point in points) > -1e-3
    for ball, _ in soles.values():
        down = ball[:, 1] < 1e-3
        held = down[1:] & down[:-1]
        # The ball that carries the body lies still while the heel behind it comes up.
        assert held.sum() > 5 and np.abs(np.diff(ball[:, 2]))[held].max() < 8e-3
    if action == "march":
        low = np.minimum(*(np.minimum(*points)[:, 1] for points in soles.values()))
        assert low.max() < 2e-3


@pytest.mark.parametrize(("name", "build", "action", "seconds"), NATURAL)
def test_a_natural_walk_goes_over_the_foot_that_stands_and_swings_each_arm_against_its_leg(name, build, action, seconds):
    first, clip = (Clip(program(name, (action, "body", seconds), also=also)) for also in ((), ("carriage natural",)))
    steady = _steady(clip, seconds)
    body = clip.points("body")[steady]
    ankles = {side: clip.points("foot_" + side)[steady] for side in ("left", "right")}
    assert np.all(first.points("body")[:, 0] == 0)
    # With the left foot alone on the ground the body is on the left of the middle, and so on the right.
    alone = ankles["left"][:, 1] + 0.03 < ankles["right"][:, 1]
    assert body[alone, 0].mean() > 0.006 and body[ankles["right"][:, 1] + 0.03 < ankles["left"][:, 1], 0].mean() < -0.006
    for side in ("left", "right"):
        hand = clip.points("hand_" + side)[steady]
        # A hand is behind when its own foot is in front. In the first walk it is a quarter of a cycle away from that.
        assert np.corrcoef(hand[:, 2] - body[:, 2], ankles[side][:, 2] - body[:, 2])[0, 1] < -0.6
        was = _steady(first, seconds)
        assert abs(np.corrcoef(first.points("hand_" + side)[was][:, 2] - first.points("body")[was][:, 2],
                               first.points("foot_" + side)[was][:, 2] - first.points("body")[was][:, 2])[0, 1]) < 0.3


@pytest.mark.parametrize(("name", "action"), [("knight", "march"), ("ogre", "march"), ("raider", "run")])
def test_what_a_hand_holds_stays_in_its_hold_on_a_natural_walk(name, action):
    first, clip = (Clip(program(name, (action, "body", 4), also=also)) for also in ((), ("carriage natural",)))

    def wrists(c):
        turned = [c.tracks[c.ids["hand_" + side], "rotation"] for side in ("left", "right")]
        return max(np.degrees(2 * np.arccos(np.clip(np.abs(q @ q[0]), 0, 1))).max() for q in turned)

    # The first walk takes the hands to a place of its own, and the wrists pay for it.
    assert wrists(first) > 40 and wrists(clip) < 0.5
    # It starts and ends as the body stands.
    for joint in ("arm_right", "forearm_left"):
        q = clip.tracks[clip.ids[joint], "rotation"]
        assert abs(q[0] @ q[-1]) > 0.9999


def test_leap_leaves_the_ground_and_a_bash_leads_with_the_shield():
    source = program("raider", ("swing", "weapon", 1.0))
    source.phases[0].strike = "leap"
    clip = Clip(source)
    ankles = np.stack([clip.points("foot_" + side)[:, 1] for side in ("left", "right")])
    contact = clip.at(clip.report["intervals"][0]["contact_s"])
    assert ankles.min(axis=0).max() > ankles[:, 0].max() + 0.1
    assert np.allclose(ankles[:, contact], ankles[:, 0], atol=0.02)
    source = program("knight", ("swing", "weapon", 1.0))
    source.phases[0].strike = "bash"
    clip = Clip(source)
    contact = clip.at(clip.report["intervals"][0]["contact_s"])
    shield, sword = clip.points("shield")[contact], clip.points("weapon")[contact]
    assert shield[2] > clip.points("shield")[0, 2] + 0.2 and shield[2] > sword[2] + 0.2


def test_stagger_gives_ground_drops_the_guard_and_recovers():
    clip = Clip(program("knight", ("idle", "body", 1), ("stagger", "body", 1.2)))
    phase = clip.report["intervals"][1]
    first, last = clip.at(phase["start_s"]), clip.at(phase["end_s"])
    hips, hand = clip.points("body"), clip.points("hand_right")
    assert hips[first:last, 2].min() < hips[first, 2] - 0.1
    assert hand[first:last, 1].min() < hand[first, 1] - 0.1
    np.testing.assert_allclose(hips[last], hips[first], atol=0.01)
    np.testing.assert_allclose(hand[last], hand[first], atol=0.02)
    with pytest.raises(ValueError, match="not a swing strike"):
        wrong = program("knight", ("swing", "weapon", 1.0))
        wrong.phases[0].strike = "shoot"
        preview(wrong)


def test_a_drawn_power_shot_is_held_longer_than_a_quick_one():
    times = {}
    for strike in ("shoot", "power"):
        source = program("ranger", ("shoot", "bow", 1.0))
        source.phases[0].strike = strike
        clip = Clip(source)
        node = clip.ids["arrow"]
        shown = clip.tracks[node, "scale"][:, 0] > 0.5
        gone = clip.times[np.argmin(shown)]
        assert gone == pytest.approx(clip.report["intervals"][0]["contact_s"], abs=0.03)
        times[strike] = gone
    assert times["power"] > times["shoot"] + 0.05


def test_two_handed_smash_keeps_both_hands_on_the_haft():
    clip = Clip(program("siege", ("swing", "weapon", 1.2)))
    frames = range(clip.at(0.25), clip.at(0.85))
    for f in frames:
        haft = clip.world("weapon", f)
        axis = haft[:3, 1] / np.linalg.norm(haft[:3, 1])
        off = clip.world("hand_left", f)[:3, 3] - haft[:3, 3]
        assert np.linalg.norm(off - np.dot(off, axis) * axis) < 0.09


LANCER = """asset 1 lancer "A fighter"
stance {stance}
part body skin - - plate #2F62C9
part head skin body neck visor #8FA7C4
part weapon rigid_held body hand_right {weapon} #E4EEF7
"""


def gap(clip, frame):
    """Distance of the left hand from the weapon's line, and how far up the weapon it holds."""
    haft = clip.world("weapon", frame)
    axis = haft[:3, 1] / np.linalg.norm(haft[:3, 1])
    off = clip.world("hand_left", frame)[:3, 3] - haft[:3, 3]
    return np.linalg.norm(off - np.dot(off, axis) * axis), np.dot(off, axis)


@pytest.mark.parametrize(("stance", "weapon", "strikes", "low", "high"), [
    ("ready", "axe", ("cleave", "sweep", "slam"), 0.15, 0.25), ("ready", "flamberge", ("cleave", "skewer"), -0.2, -0.1), ("spear", "maul", ("skewer", "impale"), 0.36, 0.46)])
def test_a_two_handed_stance_keeps_both_hands_on_the_weapon(stance, weapon, strikes, low, high):
    lines = LANCER.format(stance=stance, weapon=weapon) + 'phase a idle body 2 1 "a"\nphase b march body 4 1 "b"\nphase c block weapon 0.6 1 "c"\n'
    lines += "".join(f'phase s{i} swing weapon 1 1 "s"\nstrike s{i} {k}\n' for i, k in enumerate(strikes))
    clip = Clip(parse(lines))
    held = np.array([gap(clip, f) for f in range(0, len(clip.times), 3)])
    # Arms blend on the way into and out of an attack, which lets the hand slide a little.
    assert np.median(held[:, 0]) < 0.02 and held[:, 0].max() < 0.12
    assert low <= np.median(held[:, 1]) <= high
    for phase in clip.report["intervals"][3:]:
        assert gap(clip, clip.at(phase["contact_s"]))[0] < 0.03
    np.testing.assert_allclose(clip.points("weapon")[-1] - clip.points("body")[-1], clip.points("weapon")[0] - clip.points("body")[0], atol=0.03)


def test_a_staff_stands_upright_and_magic_is_raised_not_swung():
    lines = LANCER.format(stance="staff", weapon="maul")
    lines += "".join(f'phase {k} swing weapon 1.2 1 "s"\nstrike {k} {k}\n' for k in ("cast", "invoke", "roar"))
    clip = Clip(parse(lines))
    axis = clip.world("weapon", 0)[:3, 1]
    assert axis[1] / np.linalg.norm(axis) > 0.98
    at = {p["phase"]: clip.at(p["contact_s"]) for p in clip.report["intervals"]}
    tip, hands = clip.points("weapon", (0, 0.9, 0)), [clip.points("hand_" + side) for side in ("left", "right")]
    head = clip.points("head")
    assert tip[at["cast"], 2] > tip[0, 2] + 0.6
    assert all(h[at["invoke"], 1] > head[at["invoke"], 1] for h in hands)
    assert hands[0][at["roar"], 0] - hands[1][at["roar"], 0] > 0.9


def test_a_stance_that_cannot_be_held_is_explained():
    with pytest.raises(ValueError, match="unknown stance"):
        preview(parse(LANCER.format(stance="crane", weapon="axe")))
    with pytest.raises(ValueError, match="needs both hands"):
        preview(parse(LANCER.format(stance="ready", weapon="axe") + "part shield rigid_mounted body forearm_left round #2F62C9\n"))


def test_a_program_says_how_its_body_walks_and_keeps_saying_it():
    from text2model_forge.asset_language.syntax import expanded_source

    source = program("knight", ("march", "body", 2), also=("carriage natural",))
    assert source.carriage == "natural" and program("knight", ("march", "body", 2)).carriage is None
    assert "carriage natural" in expanded_source(source).splitlines()
    assert parse(expanded_source(source)).carriage == "natural"
    with pytest.raises(ValueError, match="carriage"):
        program("knight", ("march", "body", 2), also=("carriage upright",))
    # A file that a whole set includes may say it, so a body on four legs is not refused. It walks as it did.
    assert parse('asset 1 hound "Grey hound"\nkit armour\nstands on four legs\ncarriage natural\npart body skin - - plate #6F6A62\n'
                 'sculpt body 1.0 "A grey hound" seed 3\npart head skin body neck visor #6F6A62\n').carriage == "natural"


def test_a_program_can_write_its_own_attack():
    from text2model_forge.asset_language.combat import written
    from text2model_forge.asset_language.syntax import attack_lines, expanded_source

    head = LANCER.format(stance="ready", weapon="axe")
    phase = 'phase a swing weapon 1 1 "s"\nstrike a {}\n'
    copied = "\n".join(attack_lines(written("cleave"))) + "\n"
    source = parse(head + copied + phase.format("my_cleave"))
    assert parse(expanded_source(source)) == source
    first, second = Clip(parse(head + phase.format("cleave"))), Clip(source)
    assert second.report["intervals"][0]["contact_s"] == first.report["intervals"][0]["contact_s"]
    np.testing.assert_allclose(second.points("weapon"), first.points("weapon"), atol=1e-3)
    # The key moves the hand, and the revision and only this action's recipe follow it.
    poke = head + "attack poke 0.5\nkey poke 0.3 right -0.4 -0.4 -0.3 turn -30\nkey poke 0.5 right -0.1 0.1 1.0 aim 0 0 1 left 0.5 0 0 turn 20\nkey poke 0.8 lean 5\n"
    clip = Clip(parse(poke + phase.format("poke")))
    grip = clip.points("hand_right")[:, 2]
    assert grip.argmax() == pytest.approx(clip.at(0.5), abs=6) and grip.max() > grip[0] + 0.15
    assert gap(clip, clip.at(0.5))[0] > 0.2
    for lines, reason in (("key poke 0.9 lean 5 5\n", "one number"), ("key poke 0.7 lean 5\n", "must increase"), ("key jab 0.7 lean 5\n", "preceding attack"),
                          ("key poke 0.9 aim 0 0 0\n", "needs a direction")):
        with pytest.raises(ValueError, match=reason):
            parse(poke + lines + phase.format("poke"))
    with pytest.raises(ValueError, match="is built in"):
        preview(parse(head + copied.replace("my_cleave", "cleave") + phase.format("cleave")))
    with pytest.raises(ValueError, match="before and after its contact"):
        preview(parse(head + "attack poke 0.5\nkey poke 0.3 lean 5\n" + phase.format("poke")))


DESCRIBED = [("knight", "high-right", "low-left", "step", 0.4, 0.94), ("knight", "low-right", "high-left", "lunge", 0.2, 0.94), ("knight", "left", "right", "planted", 0.1, 0.94),
             ("raider", "high-right", "low", "leap", 0.6, 0.48), ("ogre", "high", "ground", "step", 1.0, 0.7), ("ogre", "right", "left", "lunge", 0.8, 0.7),
             ("siege", "high-left", "low-right", "step", 0.7, 0.63), ("warden", "right", "middle", "lunge", 0.5, 0.78)]


@pytest.mark.parametrize(("name", "start", "end", "feet", "weight", "tip"), DESCRIBED)
def test_an_attack_follows_the_path_it_is_described_by(name, start, end, feet, weight, tip):
    """A program could only choose a finished attack or write its poses in numbers."""
    from text2model_forge.asset_language.syntax import expanded_source

    lead = "point" if end == "middle" else "edge"
    lines = [f'asset 1 {name} "A fighter"', *BODY[name], f"attack hew from {start} to {end} {lead} {feet} weight {weight}",
             'phase a idle body 1 1 "a"', 'phase b swing weapon 1.2 1 "b"', "strike b hew", 'phase c idle body 1 1 "c"']
    source = parse("\n".join(lines) + "\n")
    assert parse(expanded_source(source)) == source
    clip = Clip(source)
    phase = clip.report["intervals"][1]
    path = clip.points("weapon", (0, tip, 0))
    first, last, contact = clip.at(phase["start_s"]), clip.at(phase["end_s"]), clip.at(phase["contact_s"])
    speed = np.linalg.norm(np.diff(path, axis=0), axis=1) * 60
    assert contact - 12 <= first + np.argmax(speed[first:last]) <= contact + 9
    assert path[contact, 2] > clip.points("body")[first, 2] + 0.45
    np.testing.assert_allclose(path[last], path[first], atol=0.03)
    before, after = path[first:contact - 4], path[contact + 6:contact + 12].mean(axis=0)
    side, level = {"left": 1, "right": -1}, {"high": 1, "low": -1, "ground": -1}
    for word, sign in side.items():
        if lead == "edge" and end.endswith(word):
            assert sign * (after[0] - path[contact, 0]) > 0.1
        if lead == "edge" and start.endswith(word):
            assert (sign * before[:, 0]).max() > 0.2
    if start.split("-")[0] in level and end.split("-")[0] in level and lead == "edge":
        # What starts high ends lower and the other way round.
        rise = after[1] - (before[:, 1].max() if start.startswith("high") else before[:, 1].min())
        assert rise * (level[end.split("-")[0]]) > 0.3
    lowest = min(clip.points("foot_" + s)[first:last, 1].min() for s in ("left", "right"))
    assert lowest == pytest.approx(clip.points("foot_left")[0, 1], abs=3e-3)


def test_a_described_attack_explains_what_is_missing():
    head = "\n".join(['asset 1 knight "A fighter"', *BODY["knight"]]) + "\n"
    for line, reason in (("attack a from high", "expected attack NAME from"), ("attack a from high to high", "ends somewhere else"), ("attack a from high to low step leap", "expected attack NAME from"),
                         ("attack a from sky to low", "high-right"), ("attack a from high to low\nkey a 0.4 lean 5", "takes no key lines"), ("attack a from ground to high", "not start there")):
        with pytest.raises(ValueError, match=reason):
            parse(head + line + "\n")


def test_temper_changes_how_a_figure_moves_but_not_when_it_hits():
    def made(line):
        source = program("knight", ("idle", "body", 1), ("march", "body", 3), ("swing", "weapon", 1.0))
        from text2model_forge.asset_language.syntax import expanded_source

        return Clip(parse(expanded_source(source) + line))

    plain, heavy, low = made(""), made("temper weight 1 fury 1\n"), made("temper crouch 1\n")
    assert plain.report["intervals"][0].keys() == heavy.report["intervals"][0].keys()
    knee = plain.world("body", 0)[1, 3] - low.world("body", 0)[1, 3]
    assert knee > 0.05
    swing = [clip.report["intervals"][2] for clip in (plain, heavy)]
    assert swing[0]["contact_s"] == pytest.approx(swing[1]["contact_s"])
    turn = [np.ptp([np.arctan2(m[0, 2], m[2, 2]) for f in range(clip.at(s["start_s"]), clip.at(s["end_s"])) for m in [clip.world("body", f)]]) for clip, s in zip((plain, heavy), swing)]
    assert turn[1] > 1.2 * turn[0]
    # A heavy blow is still gathering when a plain one is already on its way.
    early = [clip.at(s["start_s"] + 0.5 * (s["contact_s"] - s["start_s"])) for clip, s in zip((plain, heavy), swing)]
    ahead = [clip.points("hand_right")[f, 1] for clip, f in zip((plain, heavy), early)]
    assert ahead[0] != pytest.approx(ahead[1], abs=1e-3)
    for clip in (heavy, low):
        assert min(clip.points("foot_" + s)[:, 1].min() for s in ("left", "right")) > -0.01


def test_plain_words_become_a_described_attack():
    from text2model_forge.asset_language.program import apply
    from text2model_forge.asset_language.syntax import ask

    class Local:
        def request(self, **options):
            model = options["response_model"]
            if model.__name__ == "EditIntent":
                return model(op=self.op, target="p0" if self.op == "attack" else "", value="")
            if self.op == "attack":
                self.hands = model.model_json_schema()["properties"]["hands"]
                return model(start="high", end="ground", lead="edge", feet="step", weight=0.9, hands="one")
            return model(weight=0.8, fury=0.5, crouch=0.2)

    knight, local = program("knight", ("swing", "weapon", 1.4)), Local()
    local.op = "attack"
    changed = apply(knight, ask(knight, "make it a slow chop from overhead into the ground", local, "fixture"))
    assert changed.phases[0].strike == "p0_blow" and changed.attacks[0].blow.end == "ground"
    assert preview(changed)[1]["intervals"][0]["strike"] == "p0_blow"
    # The knight's left arm carries a shield, so two hands are not offered to the model.
    assert "two" not in str(local.hands)
    local.op = "temper"
    assert apply(changed, ask(changed, "he should move like a drunk giant", local, "fixture")).temper.weight == 0.8


def seen(clip, name="head"):
    """Which way something faces in every frame: degrees down and aside from the way ahead, and degrees it leans forward."""
    turned = [clip.world(name, f)[:3, :3] for f in range(len(clip.times))]
    way, up = (np.array([m[:, i] / np.linalg.norm(m[:, i]) for m in turned]) for i in (2, 1))
    return np.degrees(np.arcsin(-way[:, 1])), np.degrees(np.arctan2(way[:, 0], way[:, 2])), np.degrees(np.arctan2(up[:, 2], up[:, 1]))


WATCHFUL = {
    "knight": [("walk", "body", 2), ("march", "body", 3), ("block", "shield", 0.6), *(("swing", "weapon", 1.0, s) for s in ("slash", "chop", "smash", "cleave", "slam", "leap", "bash", "sweep", "impale", "cast"))],
    "raider": [("idle", "body", 2), ("run", "body", 2), ("swing", "weapon", 0.6, "flurry"), ("swing", "weapon", 0.9, "thrust")],
    "ogre": [("idle", "body", 2), ("walk", "body", 3), ("block", "weapon", 0.7), ("swing", "weapon", 1.0, "smash"), ("swing", "weapon", 1.0, "sweep"), ("swing", "weapon", 1.0, "hew")],
    "ranger": [("run", "body", 2), ("shoot", "bow", 0.9), ("shoot", "bow", 1.3, "power")],
}


@pytest.mark.parametrize("name", WATCHFUL)
def test_whoever_is_in_control_keeps_his_eyes_on_the_foe(name):
    source = parse("\n".join([f'asset 1 {name} "A fighter"', *BODY[name], "temper weight 0.8 fury 0.4 crouch 0.2",
                              *(["attack hew from high-left to ground both step weight 1"] if name == "ogre" else []),
                              *(f'phase p{i} {a} {t} {s} 1 "{a}"' + (f"\nstrike p{i} {strike[0]}" if strike else "") for i, (a, t, s, *strike) in enumerate(WATCHFUL[name]))]) + "\n")
    clip = Clip(source)
    down, aside, _ = seen(clip)
    # A head held level looks a little up. Only a trunk that turns further than a neck does takes the eyes along.
    assert np.abs(down).max() < 8 and np.abs(aside).max() < 15
    turned = np.array([clip.world("head", f)[:3, 2] / np.linalg.norm(clip.world("head", f)[:3, 2]) for f in range(len(clip.times))])
    assert np.degrees(np.arccos(np.clip((turned[1:] * turned[:-1]).sum(axis=1), -1, 1))).max() < 4


def test_whoever_is_struck_loses_sight_of_the_foe_and_finds_it_again():
    clip = Clip(program("ogre", ("idle", "body", 1), ("hit", "body", 0.5), ("stagger", "body", 1.2), ("idle", "body", 1), ("fall", "body", 1.2)))
    down = seen(clip)[0]
    for phase, least in zip(clip.report["intervals"][1:], (20, 45, None, 60)):
        first, last = clip.at(phase["start_s"]), clip.at(phase["end_s"])
        if least:
            assert np.abs(down[first:last]).max() > least, phase["action"]
        if phase["action"] != "fall":
            assert abs(down[last]) < 4, phase["action"]


def test_the_head_turns_as_far_as_a_neck_goes_and_no_further():
    ahead = np.eye(3)
    for turn, lean, roll in ((0.3, 0.2, 0.1), (-0.9, 0.5, 0.0), (0.0, -0.4, 0.2)):
        chest = body_frame(turn, lean, roll)
        np.testing.assert_allclose(chest @ matrix(watching(chest, ahead)), ahead, atol=0.12)
        np.testing.assert_allclose(matrix(watching(chest, ahead, 0.0)), ahead, atol=1e-9)
    bent = matrix(watching(body_frame(0, 1.4, 0), ahead))
    assert 0.9 * NECK[1] < np.arcsin(bent[1, 2]) < NECK[1]
    angles = np.linspace(0, 3, 200)
    held = within(angles, 1.0)
    assert np.all(np.diff(held) > 0) and held.max() < 1 and held[20] == pytest.approx(angles[20], rel=0.01) and within(-0.7, 1.0) == -within(0.7, 1.0)


@pytest.mark.parametrize("name", ["knight", "ogre"])
def test_the_force_of_a_blow_is_in_the_hips_and_knees_and_not_in_a_folded_back(name):
    strikes = [s for s, (action, needs) in NAMES.items() if action == "swing" and needs is None]
    lines = [f'asset 1 {name} "A fighter"', *BODY[name], "temper weight 1 fury 1", *(f'phase p{i} swing weapon 1 1 "s"\nstrike p{i} {s}' for i, s in enumerate(strikes))]
    clip = Clip(parse("\n".join(lines) + "\n"))
    lean, hips = seen(clip, "body")[2], clip.points("body")[:, 1]
    stands = lean[0]
    assert lean.max() < stands + np.degrees(BACK)
    for strike, phase in zip(strikes, clip.report["intervals"]):
        first, last = clip.at(phase["start_s"]), clip.at(phase["end_s"])
        assert lean[last] == pytest.approx(stands, abs=0.1), strike
    # The deepest blow bends the knees the most.
    slam = clip.report["intervals"][strikes.index("slam")]
    assert hips[clip.at(slam["start_s"]) : clip.at(slam["end_s"])].min() < 0.8 * hips[0]


def test_a_program_can_look_away_from_the_foe():
    head = LANCER.format(stance="ready", weapon="axe")
    attack = "attack poke 0.5\nkey poke 0.3 turn -30 lean 20{0}\nkey poke 0.6 turn 20 lean 25{0}\nphase a swing weapon 1 1 \"s\"\nstrike a poke\n"
    calm, down = (Clip(parse(head + attack.format(words))) for words in ("", " nod 20"))
    at = calm.at(0.45)
    assert abs(seen(calm)[0][at]) < 4 and seen(down)[0][at] - seen(calm)[0][at] == pytest.approx(20, abs=1.5)


def test_every_joined_action_starts_where_the_last_one_ended():
    actions = {
        "knight": [("idle", "body", 2), ("walk", "body", 2), ("swing", "weapon", 0.8), ("block", "shield", 0.6), ("hit", "body", 0.5), ("jump", "body", 1), ("fall", "body", 1)],
        "ranger": [("idle", "body", 2), ("run", "body", 2), ("shoot", "bow", 0.9), ("hit", "body", 0.5), ("walk", "body", 2), ("fall", "body", 1)],
        "ogre": [("walk", "body", 3), ("swing", "weapon", 1), ("block", "weapon", 0.7), ("idle", "body", 2), ("fall", "body", 1.2)],
    }
    for name, phases in actions.items():
        clip = Clip(program(name, *phases))
        assert np.all(np.diff(clip.times) > 0)
        ends = [clip.at(i["end_s"]) for i in clip.report["intervals"][:-1]]
        for (node, prop), values in clip.tracks.items():
            assert len(values) == len(clip.times)
            if prop == "scale":
                continue
            for end in ends:
                a, b = values[end], values[end + 1]
                gap = min(np.abs(a - b).max(), np.abs(a + b).max()) if prop == "rotation" else np.abs(a - b).max()
                assert gap < 0.06, (name, clip.nodes[node]["name"], prop, float(clip.times[end]), gap)


def test_idle_loops_without_moving_the_feet():
    clip = Clip(program("ogre", ("idle", "body", 2)))
    for values in clip.tracks.values():
        np.testing.assert_allclose(values[0], values[-1], atol=1e-6)
    for side in ("left", "right"):
        ankle = clip.points("foot_" + side)
        assert np.ptp(ankle, axis=0).max() < 1e-5
    assert np.ptp(clip.points("head")[:, 1]) > 0.01


def test_run_has_flight_and_holds_its_stance_foot():
    clip = Clip(program("raider", ("run", "body", 3)))
    (phase,) = clip.report["intervals"]
    period = 3 / phase["cycles"]
    steady = slice(clip.at(period), clip.at(3 - period))
    feet = [clip.points("foot_" + s)[steady] for s in ("left", "right")]
    down = [f[:, 1] < f[:, 1].min() + 1e-5 for f in feet]
    assert not np.any(down[0] & down[1]) and np.any(~down[0] & ~down[1])
    for foot, contact in zip(feet, down, strict=True):
        together = contact[1:] & contact[:-1]
        slip = np.abs(np.diff(foot[:, 2]))[together]
        # A tenth of a millimetre per frame against a body moving at over a metre per second.
        assert len(slip) > 5 and slip.max() < 1e-4
    assert phase["end_z"] / 3 > 1
    assert clip.points("body")[-1, 2] == pytest.approx(phase["end_z"], abs=1e-6)


def test_bowstring_meets_the_nock_until_the_arrow_leaves():
    clip = Clip(program("ranger", ("shoot", "bow", 1.0)))
    (phase,) = clip.report["intervals"]
    release = clip.at(phase["contact_s"])
    nock = clip.points("arrow")
    for name in ("string_upper", "string_lower"):
        np.testing.assert_allclose(clip.points(name, (0, 1, 0)), nock, atol=1e-6)
    scale = clip.tracks[clip.ids["arrow"], "scale"][:, 0]
    assert np.all(scale[: release - 1] == 1) and np.all(scale[release + 1 :] < 0.01)
    # Full draw puts the string hand at the nock, with the arrow pointing at the target.
    drawn = release - 2
    assert np.linalg.norm(clip.points("hand_right")[drawn] - nock[drawn]) < 0.02
    heading = clip.world("arrow", drawn)[:3, 2]
    assert heading[2] / np.linalg.norm(heading) > 0.95


def test_a_bow_leans_over_so_it_is_seen_from_the_front():
    """Held upright it was a line to whoever stood before or behind the archer, and beside the hip it went through the running legs."""
    clip = Clip(program("ranger", ("idle", "body", 1), ("walk", "body", 1), ("run", "body", 1), ("shoot", "bow", 1.0), ("hit", "body", 0.5)))
    held = [clip.world("bow", f)[:3, :3] for f in range(len(clip.times))]
    leans = np.degrees([np.arctan2(-m[0, 1], m[1, 1]) for m in held])
    assert leans.min() > 18 and leans.max() < 36
    # It leans about the arrow, which flies straight ahead, and the string hand leans with the string.
    shot = clip.report["intervals"][3]
    assert shot["action"] == "shoot"
    for f in range(clip.at(shot["start_s"] + 0.20), clip.at(shot["contact_s"]) - 1):
        way = clip.world("arrow", f)[:3, 2]
        assert way[2] / np.linalg.norm(way) > 0.9998
        fist, string = (clip.world(name, f)[:3, 1] for name in ("hand_right", "bow"))
        assert np.dot(fist, string) / np.linalg.norm(fist) / np.linalg.norm(string) > 0.99
    # The limbs stay clear of both legs and of the trunk.
    limb = np.array([(0, y, z, 1) for y, z in ((0.47, -0.154), (0.3, -0.07), (-0.3, -0.07), (-0.47, -0.154))])
    for f in range(0, len(clip.times), 2):
        m, at = clip.world("bow", f), lambda name, f=f: clip.world(name, f)[:3, 3]
        bones = [(at(a + side), at(b + side)) for side in ("left", "right") for a, b in (("thigh_", "shin_"), ("shin_", "foot_"))] + [(at("body"), at("head"))]
        for point in (limb @ m.T)[:, :3]:
            for a, b in bones:
                along = np.clip((point - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
                assert np.linalg.norm(point - a - along * (b - a)) > 0.15


def test_turns_take_the_short_way_between_keys():
    """Blender blends the four numbers of a rotation. A pike whose sign changed between two keys swept over its bearer's head."""
    for name, *phases in (("knight", ("swing", "weapon", 0.8), ("block", "shield", 0.6), ("fall", "body", 1)), ("ogre", ("walk", "body", 3), ("swing", "weapon", 1))):
        clip = Clip(program(name, *phases))
        for (node, prop), values in clip.tracks.items():
            if prop == "rotation":
                assert ((values[1:] * values[:-1]).sum(axis=1) >= 0).all(), clip.nodes[node]["name"]


def test_an_aim_turns_over_the_sphere_at_an_even_pace():
    """Drawn back and struck forward are half a turn apart. The plain numbers between them passed zero, and the blade flipped in one frame."""
    keys = [(0.0, 0.3, 1.0), (0.0, 0.62, -0.78), (0.02, -0.5, 0.86), (0.0, 0.3, 1.0)]
    way = np.array([_aimed([0.0, 0.4, 0.6, 1.0], keys, u) for u in np.linspace(0, 1, 201)])
    np.testing.assert_allclose(np.linalg.norm(way, axis=1), 1)
    steps = np.degrees(np.arccos(np.clip((way[1:] * way[:-1]).sum(axis=1), -1, 1)))
    assert steps.max() < 9
    for time, key in ((0.4, keys[1]), (0.6, keys[2])):
        np.testing.assert_allclose(way[int(200 * time)], np.array(key) / np.linalg.norm(key), atol=1e-6)


def test_every_blow_says_which_way_round_it_goes():
    """Two aims that are opposite have no shortest way between them. The hammer of a slam went round below and behind."""
    for name, keys in SCORES.items():
        for channel in AIMS:
            aims = [np.array(k[channel]) / np.linalg.norm(k[channel]) for _, k in keys if channel in k]
            assert all(a @ b > -0.9 for a, b in zip(aims, aims[1:])), name


@pytest.mark.parametrize(("name", "action", "part"), [("knight", "swing", "weapon"), ("knight", "block", "shield"), ("ranger", "shoot", "bow"), ("ogre", "swing", "weapon")])
def test_an_arm_does_not_flip_over_between_two_frames(name, action, part):
    """The elbow hung from a fixed direction. When a hand went down and back past it, the arm turned over in one frame."""
    clip = Clip(program(name, (action, part, 1.0)))
    for side in ("left", "right"):
        turns = clip.tracks[clip.ids[f"arm_{side}"], "rotation"]
        angles = 2 * np.degrees(np.arccos(np.clip(abs((turns[1:] * turns[:-1]).sum(axis=1)), 0, 1)))
        assert angles.max() < 60, side


def test_block_turns_the_shield_to_the_front():
    for name in ("knight", "warden"):
        clip = Clip(program(name, ("block", "shield", 0.6)))
        face = clip.world("shield", clip.at(clip.report["intervals"][0]["contact_s"]))[:3, 2]
        assert face[2] / np.linalg.norm(face) > 0.75


def test_fall_ends_on_the_ground_and_ends_the_clip():
    for name in BODY:
        clip = Clip(program(name, ("fall", "body", 1.1)))
        head = clip.points("head")
        assert head[-1, 1] < 0.45 * head[0, 1] and head[-1, 1] > 0
        assert np.linalg.norm(head[-1] - head[-4]) < 0.02
        # Nothing stays in the air: arms spread on the ground, legs stretched out.
        for part in ("hand_right", "hand_left", "foot_right", "foot_left"):
            assert clip.points(part)[-1, 1] < 0.17 * head[0, 1], (name, part)
        assert min(clip.points(f"foot_{side}")[-1, 2] - clip.points("body")[-1, 2] for side in ("right", "left")) > 0.3 * head[0, 1]
    with pytest.raises(ValueError, match="last phase"):
        preview(program("ogre", ("fall", "body", 1), ("wait", "body", 1)))


def test_stock_actions_need_no_new_tracks():
    clip = Clip(program("knight", ("walk", "body", 2)))
    assert (clip.ids["body"], "rotation") not in clip.tracks
    assert not any(prop == "scale" for _, prop in clip.tracks)


def test_equipment_that_cannot_share_a_mount_is_refused():
    bow = "part bow rigid_held body hand_left recurve #A9642F"
    cases = [
        ("knight", [bow], "only one of"),
        ("siege", ["part pauldrons rigid_mounted body shoulders ram #99253A"], "do not fit"),
        ("ranger", ["part helmet rigid_mounted head crown plain #99253A"], "no room"),
        ("ogre", ["part quiver rigid_mounted body back arrows #99253A"], "needs a bow"),
    ]
    for name, extra, message in cases:
        source = "\n".join([f'asset 1 {name} "A fighter"', *BODY[name], *extra]) + "\n"
        with pytest.raises(ValueError, match=message):
            preview(parse(source))
    with pytest.raises(ValueError, match="swing needs weapon"):
        preview(program("ogre", ("swing", "weapon", 9)))


def test_paint_reaches_skin_and_the_furnace_glows():
    clip = Clip(program("siege", ("idle", "body", 1)))
    materials = {m["name"]: m for m in clip.doc["materials"]}
    glow = [n for n, m in materials.items() if "emissiveFactor" in m]
    assert "ember" in glow and "body" not in glow
    assert max(materials["ember"]["emissiveFactor"]) <= 1
    used = {shape for parts in BODY.values() for line in parts for shape in [line.split()[-2]]}
    offered = {s for slot in ("body", "head", "weapon", "shield") for s in SLOTS[slot][3]}
    # Every body added with the combat actions is exercised above.
    assert {"leather", "scrap", "hide", "siege", "hood", "goblin", "ogre", "dagger", "club", "maul", "tower"} <= used & offered


def test_capes_end_where_their_shape_says():
    hem = {}
    for shape in ("half", "pleated", "flared"):
        text = "\n".join(['asset 1 knight "A fighter"', *BODY["knight"]]).replace("pleated", shape)
        doc, buf = _unpack_glb(preview(parse(text + "\n"))[0])
        cape = next(n for n in doc["nodes"] if n["name"] == "cape")
        hem[shape] = min(
            _accessor(doc, buf, p["attributes"]["POSITION"], "VEC3")[:, 1].min()
            for p in doc["meshes"][cape["mesh"]]["primitives"]
        )
    # A half cape leaves the legs in view from behind, which the others cover.
    assert hem["flared"] < hem["pleated"] < 0.35 < 0.6 < hem["half"] < 0.75


def test_example_fighters_build():
    for name in ("ranger", "raider"):
        path = Path(__file__).parents[1] / "examples" / "asset-language" / "armour" / f"{name}.forge"
        clip = Clip(read(path))
        assert [i["phase"] for i in clip.report["intervals"]] == [p.id for p in read(path).phases]


BRUTE = """asset 1 brute "A brute"
part body skin - - hide #7C3B2B
part head skin body neck ogre #C98B5E
"""


@pytest.mark.parametrize("strike", [None, "slash", "chop", "leap", "smash", "slam", "cleave"])
def test_empty_hands_strike_for_themselves(strike):
    clip = Clip(parse(BRUTE + 'phase a swing body 1 1 "s"\n' + (f"strike a {strike}\n" if strike else "")))
    (phase,) = clip.report["intervals"]
    assert phase["strike"] == (strike or "flurry")
    hands = {side: clip.points("hand_" + side) for side in ("left", "right")}
    contact = clip.at(phase["contact_s"])
    speed = np.linalg.norm(np.diff(hands["right"], axis=0), axis=1) * 60
    assert contact - 12 <= np.argmax(speed) <= contact + 6
    assert hands["right"][contact, 2] > clip.points("body")[0, 2] + 0.45
    # The wrist goes along with the arm, and does not turn as if it held something.
    for side in hands:
        turn = clip.tracks[clip.ids["hand_" + side], "rotation"]
        np.testing.assert_allclose(turn, np.tile(turn[0], (len(turn), 1)), atol=1e-6)
    np.testing.assert_allclose(hands["right"][-1], hands["right"][0], atol=0.03)


@pytest.mark.parametrize("strike", ["smash", "slam", "sweep", "cleave", "hew"])
def test_two_empty_hands_work_together_and_never_cross(strike):
    own = "attack hew from high-right to low-left both step weight 0.6\n"
    clip = Clip(parse(BRUTE + own + f'phase a swing body 1 1 "s"\nstrike a {strike}\n'))
    contact = clip.at(clip.report["intervals"][0]["contact_s"])
    left, right = (clip.points("hand_" + side) for side in ("left", "right"))
    assert (left[:, 0] - right[:, 0]).min() > 0.02
    assert np.linalg.norm(left[contact, 1:] - right[contact, 1:]) < 0.08
    assert min(left[contact, 2], right[contact, 2]) > left[0, 2] + 0.2


def test_a_hand_that_holds_something_strikes_with_that():
    with pytest.raises(ValueError, match="swing incompatible with body"):
        program("ogre", ("swing", "body", 1))
    with pytest.raises(ValueError, match="needs a offhand"):
        source = parse(BRUTE + 'part shield rigid_mounted body forearm_left round #2F62C9\nphase a swing body 1 1 "s"\nstrike a flurry\n')
        preview(source)
    # One arm carries the shield, so the other one strikes alone.
    clip = Clip(parse(BRUTE + 'part shield rigid_mounted body forearm_left round #2F62C9\nphase a swing body 1 1 "s"\n'))
    assert clip.report["intervals"][0]["strike"] == "slash"
