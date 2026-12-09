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


# Quaternius's Universal Animation Library 2 (Standard), which the 9 December intake added, is not a benchmark, but 39 of its
# 43 clips are the same performances as clips in Mesh2Motion's human library, which D7 already uses (checked 9 December:
# equal frame counts and right-hand paths that correlate at 0.9 or more for almost all; idle loops by name and length).
# A pair must share one performance ID, or the same performance can train on one rig and be the held-out test on another.
# UAL2 name -> Mesh2Motion name. UAL2's own performances: Idle_No_Loop, Sword_Heavy_Combo, TreeChopping_Loop (and A_TPose).
UAL2_IN_MESH2MOTION = {
    "Chest_Open": "Chest_Open", "Consume": "Consume", "Farm_Harvest": "Farm_Harvest", "Farm_PlantSeed": "Farm_PlantSeed",
    "Farm_Watering": "Farm_Watering", "Hit_Knockback": "Hit_Knockback", "Idle_FoldArms_Loop": "Idle_FoldArms",
    "Idle_Lantern_Loop": "Idle_Lantern", "Idle_Rail_Call": "Idle_Rail_Call", "Idle_Rail_Loop": "Idle_Rail",
    "Idle_Shield_Break": "Idle_Shield_Break", "Idle_Shield_Loop": "Idle_Shield", "Idle_TalkingPhone_Loop": "Idle_TalkingPhone",
    "LayToIdle": "LayToIdle", "Melee_Hook": "Melee_Hook", "Melee_Hook_Rec": "Melee_Hook_Rec",
    "NinjaJump_Idle_Loop": "NinjaJump_Idle", "NinjaJump_Land": "NinjaJump_Land", "NinjaJump_Start": "NinjaJump_Start",
    "OverhandThrow": "OverhandThrow", "Shield_OneShot": "Shield_OneShot", "Slide_Exit": "Slide_Exit", "Slide_Loop": "Slide",
    "Slide_Start": "Slide_Start", "Sword_Block": "Sword_Block", "Sword_Regular_A": "Sword_Regular_A",
    "Sword_Regular_A_Rec": "Sword_Regular_A_Rec", "Sword_Regular_B": "Sword_Regular_B", "Sword_Regular_B_Rec": "Sword_Regular_B_Rec",
    "Sword_Regular_C": "Sword_Regular_C", "Sword_Regular_Combo": "Sword_Regular_Combo", "Walk_Carry_Loop": "Walk_Carry",
    "Yes": "Yes", "Zombie_Idle_Loop": "Zombie_Idle", "Zombie_Scratch": "Zombie_Scratch", "Zombie_Walk_Fwd_Loop": "Zombie_Walk",
    "Sword_Dash": "Sword_Dash_RM", "Shield_Dash": "Shield_Dash_RM", "ClimbUp_1m": "ClimbUp_1m_RM",
}


def shared_performance(reference: str) -> str:
    """A clip reference with a UAL2 clip that Mesh2Motion also carries rewritten as the Mesh2Motion one (the same performance)."""
    rig, _, clip = reference.rpartition(":")
    if rig.casefold().startswith("quaternius-ual2/") and clip in UAL2_IN_MESH2MOTION:
        return f"mesh2motion/human:{UAL2_IN_MESH2MOTION[clip]}"
    return reference
