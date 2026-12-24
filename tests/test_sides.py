"""One table says which bone carries what, for make, delivery and the motion step."""
from __future__ import annotations

from pathlib import Path

from text2model_forge import make
from text2model_forge.articulation import sides

ROOT = Path(__file__).resolve().parents[1]


def test_the_rig_names_bones_by_picture_side_so_the_right_hand_is_hand_l() -> None:
    assert sides.weapon_hand("right")["bone"] == "hand_l" and sides.weapon_hand("left")["bone"] == "hand_r"
    assert sides.weapon_hand("right")["grip_socket_bone"] == "grip_socket_right"
    assert sides.weapon_hand("left") == {"socket": "hand_left", "bone": "hand_r", "grip_socket_bone": "grip_socket_left",
                                         "semantic_role": "source_anatomical_left_weapon_hand", "source_weapon_bone": "hand_l"}
    assert sides.weapon_hand(None) == sides.weapon_hand("right") == sides.weapon_hand("Right ")
    held = sides.weapon_hand("left")
    held["bone"] = "changed"
    assert sides.weapon_hand("left")["bone"] == "hand_r"              # a copy: the table is not written through


def test_make_delivery_and_motion_read_the_same_table() -> None:
    assert make.PROP_BONES is sides.PROP_BONES
    assert sides.PROP_BONES == {("weapon", "right"): ("hand_l", "hand"), ("weapon", "left"): ("hand_r", "hand"),
                                ("shield", "left"): ("elbow_r", "forearm"), ("shield", "right"): ("elbow_l", "forearm")}
    retarget = (ROOT / "resources/adapters/retarget_humanoid_motion.py").read_text(encoding="utf-8")
    assert '**sides.weapon_hand((weapon or {}).get("side"))' in retarget
    assert 'passed = resolve or sides.strikes_with(scores, EQUIPMENT["bone"])' in retarget


def test_an_attack_is_confirmed_by_the_hand_that_travels_most() -> None:
    """An elf with her bow in the left hand stopped at the motion step in four exam passes. The last cause (19 December):
    the weapon bone stayed the right hand whatever the spec said, and the baked clip's margin, 1.147, was held to the 1.15
    that the clip's chooser had already applied on its own measurement."""
    elf = {"hand_l": 4.771454996836854, "hand_r": 5.470381828337883}
    assert sides.strikes_with(elf, sides.weapon_hand("left")["bone"])
    assert not sides.strikes_with(elf, sides.weapon_hand("right")["bone"])
    assert not sides.strikes_with({}, "hand_l")
