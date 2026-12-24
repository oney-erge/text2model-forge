"""Which bone carries what. The Forge rig names its bones by the side of the picture: the ``_l`` bones are at -x, which is
the character's own right. This is the one table of that fact for carried things, read by ``make`` (props made apart), by
delivery (where each prop is joined) and by the motion step (which hand the attack must strike with). It imports nothing:
the motion step is a Blender script and loads this file by path."""

# A weapon held in the character's own right or left hand. ``bone`` is the rig bone, ``source_weapon_bone`` the same hand
# on a source skeleton that names its bones anatomically, ``grip_socket_bone`` the socket a made weapon is held at.
WEAPON_HAND = {
    "right": {"socket": "hand_right", "bone": "hand_l", "grip_socket_bone": "grip_socket_right",
              "semantic_role": "source_anatomical_right_weapon_hand", "source_weapon_bone": "hand_r"},
    "left": {"socket": "hand_left", "bone": "hand_r", "grip_socket_bone": "grip_socket_left",
             "semantic_role": "source_anatomical_left_weapon_hand", "source_weapon_bone": "hand_l"},
}
# A shield strapped to the forearm of the character's own left or right arm.
SHIELD_BONE = {"left": "elbow_r", "right": "elbow_l"}

# (category, side) of a carried item -> (bone it rides, how it is joined there).
PROP_BONES = {
    **{("weapon", side): (hand["bone"], "hand") for side, hand in WEAPON_HAND.items()},
    **{("shield", side): (bone, "forearm") for side, bone in SHIELD_BONE.items()},
}


def weapon_hand(side):
    """The rig's names for the hand that holds the weapon; an unknown side is the right hand, as the spec's default is."""
    return dict(WEAPON_HAND.get(str(side or "right").strip().lower(), WEAPON_HAND["right"]))


def strikes_with(travel, bone):
    """Whether the hand that travels most in an attack is the weapon's. ``travel`` is each hand bone's path length
    against the chest. The margin a strike must have over the other hand (1.15) belongs to the step that chooses the clip
    (``studio_motion.swings_with``); the step that bakes it only confirms the side, because the same clip measured on
    baked bones came out at 1.147 and stopped an elf whose bow was in her left hand (19 December)."""
    return bool(travel) and max(travel, key=travel.get) == bone
