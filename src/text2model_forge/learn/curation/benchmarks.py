"""Benchmark assets that never enter a dataset (data-curation-plan rule 1.3).

Benchmark rig 2 is Quaternius's Universal Animation Library (volume 1, Standard: 43 clips), kept as the donor reference
for evaluation only. Mesh2Motion's human library carries 42 of those performances under the same or a near name
("Walk_Loop" is "Walk", "Sword_Idle" is "Idle_Sword"), with root-motion twins ("Sword_Attack_RM"). Matched by name on
8 December, conservatively: a near name counts as the same performance. ``verify`` refuses any row made from one of them:
its reference clip, its lead-in idle or the hold layered on its arms.
"""
from __future__ import annotations

UAL1_IN_MESH2MOTION = frozenset({
    "Crouch_Walk", "Crouch_Idle", "Dance_Simple", "Death_D", "Driving", "Fixing_Kneeling", "Hit_Chest", "Hit_Head",
    "Idle_A", "Idle_Talking", "Idle_Torch", "Interact", "Jog", "Jump_Land", "Jump_Start", "Jump_air", "PickUp_Table",
    "Pistol_Aim_Down", "Pistol_Aim_Neutral", "Pistol_Aim_Up", "Pistol_Idle", "Pistol_Reload_2", "Pistol_Shoot",
    "Punch_Cross", "Punch_Jab", "Push", "Roll", "Roll_RM", "Sitting_Enter", "Sitting_Exit", "Sitting_Idle",
    "Sitting_Talking", "Spell_Simple_Enter", "Spell_Simple_Exit", "Spell_Simple_Idle", "Spell_Simple_Shoot", "Sprint",
    "Swim_Fwd", "Swim_Idle", "Sword_Attack", "Sword_Attack_RM", "Idle_Sword", "Walk_Formal", "Walk",
})


def is_benchmark_reference(reference: str | None) -> bool:
    """Whether a clip named in a row's lineage ("mesh2motion/human:Walk", or a recipe's "human:Idle_Sword") is a
    benchmark clip."""
    if not isinstance(reference, str) or ":" not in reference:
        return False
    rig, clip = reference.rsplit(":", 1)
    return rig.split("/")[-1] == "human" and clip in UAL1_IN_MESH2MOTION
