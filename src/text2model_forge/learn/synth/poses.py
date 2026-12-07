"""Named poses per family: the key shapes a program blends between (anticipation, action, follow-through).

A pose is a list of ``(joint glob, axis, degrees)``. The same convention holds in poses, layers and
programs (``engine.joint_axis``):

* ``pitch``: positive moves the bone's far end forward (toward -Y). For a bone lying fore-and-aft (a tail,
  a folded wing) it moves the far end down instead. So +pitch swings a leg or arm forward, leans a spine or
  neck forward, droops a tail.
* ``yaw``: about +Z; positive turns to the character's left (counter-clockwise seen from above).
* ``roll``: about the forward axis; positive lifts the character's left side and lowers its right (raises
  a left wing, lowers a right one).

Joints a pose does not name stay at rest. ``root_pitch`` and ``root_roll`` (degrees) tilt the whole body
the same way, and ``root_drop_h`` lowers it (lying, crouching, dying).
"""
from __future__ import annotations

Pose = dict  # {"joints": [(glob, axis, deg), ...], "root_pitch": deg, "root_roll": deg, "root_drop_h": h}

HUMANOID = {
    "neutral": {"joints": []},
    "guard": {"joints": [("upper_arm_?", "pitch", 45), ("lower_arm_?", "pitch", 70), ("spine_02", "pitch", 5),
                         ("thigh_?", "pitch", 15), ("calf_?", "pitch", -25)], "root_drop_h": 0.03},
    "wind_up_overhead": {"joints": [("upper_arm_r", "pitch", 105), ("lower_arm_r", "pitch", 70), ("spine_02", "yaw", -15),
                                    ("spine_02", "pitch", -10), ("upper_arm_l", "pitch", 30)]},
    "strike_down": {"joints": [("upper_arm_r", "pitch", 40), ("lower_arm_r", "pitch", 10), ("spine_02", "pitch", 18),
                               ("spine_02", "yaw", 10), ("thigh_r", "pitch", 25), ("calf_r", "pitch", -30)],
                    "root_drop_h": 0.05},
    "thrust": {"joints": [("upper_arm_r", "pitch", 85), ("lower_arm_r", "pitch", 5), ("spine_02", "yaw", 25),
                          ("thigh_r", "pitch", 35), ("calf_r", "pitch", -35)], "root_drop_h": 0.06},
    "block": {"joints": [("upper_arm_l", "pitch", 80), ("upper_arm_l", "roll", -30), ("lower_arm_l", "pitch", 90),
                         ("spine_02", "pitch", -5)]},
    "punch_ready": {"joints": [("upper_arm_?", "pitch", 30), ("lower_arm_?", "pitch", 110)]},
    "punch_extend": {"joints": [("upper_arm_r", "pitch", 85), ("lower_arm_r", "pitch", 0), ("spine_02", "yaw", 25)]},
    "kick_chamber": {"joints": [("thigh_r", "pitch", 85), ("calf_r", "pitch", -110)]},
    "kick_extend": {"joints": [("thigh_r", "pitch", 85), ("calf_r", "pitch", -5), ("spine_02", "pitch", -10)]},
    "crouch": {"joints": [("thigh_?", "pitch", 70), ("calf_?", "pitch", -120), ("foot_?", "pitch", 45),
                          ("spine_02", "pitch", 20)], "root_drop_h": 0.27},
    "hit_back": {"joints": [("spine_02", "pitch", -25), ("neck", "pitch", -20), ("upper_arm_?", "pitch", -20)]},
    "hit_front": {"joints": [("spine_02", "pitch", 22), ("neck", "pitch", 20), ("upper_arm_?", "pitch", 20)]},
    "fall_back": {"joints": [("spine_02", "pitch", -20), ("upper_arm_?", "roll", 40), ("thigh_?", "pitch", 30)],
                  "root_pitch": -50, "root_drop_h": 0.3},
    "lie_back": {"joints": [("upper_arm_?", "roll", 30)], "root_pitch": -90, "root_drop_h": 0.47},
    "lie_front": {"joints": [("upper_arm_?", "pitch", 30)], "root_pitch": 90, "root_drop_h": 0.47},
    "sit_ground": {"joints": [("thigh_?", "pitch", 90), ("calf_?", "pitch", -100), ("spine_02", "pitch", 10)],
                   "root_drop_h": 0.38},
    "arms_up": {"joints": [("upper_arm_?", "pitch", 105)]},
    "wave_up": {"joints": [("upper_arm_r", "roll", -105), ("lower_arm_r", "pitch", 40)]},
    # Two-handed grip (owner's board, 5 December): the hands meet on the weapon, 0.05-0.09 h apart on the default
    # rig (the one-handed strike_down leaves them 0.7 h apart). guard_2h starts and ends a two-handed clip, so the
    # hands stay together throughout (the code judge's two_handed check, 11A item 10).
    "guard_2h": {"joints": [("upper_arm_?", "pitch", 35), ("lower_arm_?", "pitch", 70), ("upper_arm_r", "yaw", 35),
                            ("upper_arm_l", "yaw", -35), ("spine_02", "pitch", 5), ("thigh_?", "pitch", 15),
                            ("calf_?", "pitch", -25)], "root_drop_h": 0.03},
    "wind_up_overhead_2h": {"joints": [("upper_arm_?", "pitch", 100), ("lower_arm_?", "pitch", 75), ("upper_arm_r", "yaw", 15),
                                       ("upper_arm_l", "yaw", -15), ("spine_02", "pitch", -10)]},
    "strike_down_2h": {"joints": [("upper_arm_?", "pitch", 60), ("lower_arm_?", "pitch", 10), ("upper_arm_r", "yaw", 35),
                                  ("upper_arm_l", "yaw", -35), ("spine_02", "pitch", 18), ("thigh_r", "pitch", 25),
                                  ("calf_r", "pitch", -30)], "root_drop_h": 0.05},
    "thrust_2h": {"joints": [("upper_arm_?", "pitch", 80), ("lower_arm_?", "pitch", 10), ("upper_arm_r", "yaw", 32),
                             ("upper_arm_l", "yaw", -32), ("spine_02", "pitch", 8), ("thigh_r", "pitch", 35),
                             ("calf_r", "pitch", -35)], "root_drop_h": 0.06},
    # Archery: side-on (chest turned right, so the left shoulder leads), the bow arm straight at the target at
    # shoulder height (0.44 h forward), the draw hand at the face; on release the draw hand moves back.
    "bow_draw": {"joints": [("spine_01", "yaw", -20), ("spine_02", "yaw", -20), ("chest", "yaw", -20), ("neck", "yaw", 30),
                            ("head", "yaw", 25), ("upper_arm_l", "pitch", 90), ("upper_arm_l", "yaw", 30),
                            ("upper_arm_r", "pitch", 85), ("upper_arm_r", "yaw", 35), ("lower_arm_r", "pitch", 140)]},
    "bow_release": {"joints": [("spine_01", "yaw", -20), ("spine_02", "yaw", -20), ("chest", "yaw", -20), ("neck", "yaw", 30),
                               ("head", "yaw", 25), ("upper_arm_l", "pitch", 90), ("upper_arm_l", "yaw", 30),
                               ("upper_arm_r", "pitch", 80), ("upper_arm_r", "roll", -20), ("upper_arm_r", "yaw", 35),
                               ("lower_arm_r", "pitch", 150)]},
}
# Legs of quadrupeds, dragons and birds (re-authored 5 December with the corrected hinge ranges, data-curation-plan
# 11A item 10; renders in the D6 pilot's review/leg_fix/). In pitch terms: stifle (back_calf) and bird knee (calf)
# flex with negative pitch; hock (back_foot), front elbow (front_lower_leg) and bird intertarsal (foot) flex with
# positive pitch. Keep thigh + stifle + hock pitches (plus root_pitch) near 0 for a planted paw: the planted hock
# holds its posed world angle. Tilting the body nose-up swings the legs forward, so a sit swings them back.
QUADRUPED = {
    "neutral": {"joints": []},
    "crouch": {"joints": [("front_upper_leg_?", "pitch", -25), ("front_lower_leg_?", "pitch", 45), ("front_foot_?", "pitch", -20),
                          ("back_thigh_?", "pitch", 30), ("back_calf_?", "pitch", -55), ("back_foot_?", "pitch", 25),
                          ("neck_*", "pitch", 15), ("head", "pitch", -10)], "root_drop_h": 0.08, "root_pitch": -4},
    "pounce_ready": {"joints": [("back_thigh_?", "pitch", 40), ("back_calf_?", "pitch", -70), ("back_foot_?", "pitch", 22),
                                ("front_upper_leg_?", "pitch", -30), ("front_lower_leg_?", "pitch", 55),
                                ("front_foot_?", "pitch", -25), ("neck_*", "pitch", 15), ("tail_*", "pitch", -10)],
                     "root_drop_h": 0.08, "root_pitch": 5},
    "rear_up": {"joints": [("front_upper_leg_?", "pitch", 50), ("front_lower_leg_?", "pitch", 80), ("front_foot_?", "pitch", -30),
                           ("back_thigh_?", "pitch", 15), ("back_calf_?", "pitch", -30), ("back_foot_?", "pitch", 20),
                           ("neck_*", "pitch", -15), ("tail_*", "pitch", -8)], "root_pitch": -40},
    "bite": {"joints": [("neck_*", "pitch", 25), ("head", "pitch", 15), ("jaw", "pitch", 35)]},
    "roar": {"joints": [("neck_*", "pitch", -20), ("head", "pitch", -20), ("jaw", "pitch", 45)]},
    "sit": {"joints": [("back_thigh_?", "pitch", 40), ("back_calf_?", "pitch", -100), ("back_foot_?", "pitch", 90),
                       ("front_upper_leg_?", "pitch", -35), ("front_lower_leg_?", "pitch", 5), ("front_foot_?", "pitch", 30),
                       ("neck_*", "pitch", -10), ("tail_*", "pitch", -20)], "root_pitch": -35, "root_drop_h": 0.55},
    "lie": {"joints": [("front_upper_leg_?", "pitch", -55), ("front_lower_leg_?", "pitch", 135), ("front_foot_?", "pitch", 10),
                       ("back_thigh_?", "pitch", 50), ("back_calf_?", "pitch", -100), ("back_foot_?", "pitch", 80),
                       ("neck_*", "pitch", -5)], "root_drop_h": 0.47, "root_pitch": 3},
    "dead_side": {"joints": [("neck_*", "roll", 15), ("tail_*", "yaw", 10)], "root_roll": 90, "root_drop_h": 0.45},
    "hit_flinch": {"joints": [("neck_*", "pitch", -15), ("spine_02", "yaw", 15)], "root_drop_h": 0.05},
    "sniff": {"joints": [("neck_*", "pitch", 28), ("head", "pitch", 20)]},
}
BIRD = {
    "neutral": {"joints": []},
    "wings_spread": {"joints": [("wing_upper_?", "roll", 0), ("wing_upper_l", "yaw", -70), ("wing_upper_r", "yaw", 70),
                                ("wing_fore_?", "pitch", 20)]},
    "wings_up": {"joints": [("wing_upper_l", "roll", 70), ("wing_upper_r", "roll", -70)]},
    "wings_down": {"joints": [("wing_upper_l", "roll", -40), ("wing_upper_r", "roll", 40)]},
    "peck": {"joints": [("neck_*", "pitch", 25), ("head", "pitch", 20)]},
    "crouch": {"joints": [("thigh_?", "pitch", 20), ("calf_?", "pitch", -45), ("foot_?", "pitch", 25)], "root_drop_h": 0.08},
    "dead_side": {"joints": [], "root_roll": 90, "root_drop_h": 0.3},
}
DRAGON = {
    **{k: v for k, v in QUADRUPED.items() if k not in ("sniff",)},
    # The dragon's L1 rig has no toes, so its hind "foot" is the hock joint itself and its height follows the thigh
    # and stifle angles alone (the hock pitch only turns the foot link). The quadruped's deeper stifle bends left the
    # hock 0.06-0.08 h above its standing height (0.138 h and 0.125 h against 0.064 h): a hind foot that hangs off
    # the ground. These two poses bend the stifle less, so the hock stays near the ground (0.077 h and 0.049 h).
    "pounce_ready": {"joints": [("back_thigh_?", "pitch", 40), ("back_calf_?", "pitch", -60), ("back_foot_?", "pitch", 15),
                                ("front_upper_leg_?", "pitch", -30), ("front_lower_leg_?", "pitch", 55),
                                ("front_foot_?", "pitch", -25), ("neck_*", "pitch", 15), ("tail_*", "pitch", -10)],
                     "root_drop_h": 0.08, "root_pitch": 5},
    "lie": {"joints": [("front_upper_leg_?", "pitch", -55), ("front_lower_leg_?", "pitch", 135), ("front_foot_?", "pitch", 10),
                       ("back_thigh_?", "pitch", 50), ("back_calf_?", "pitch", -90), ("back_foot_?", "pitch", 40),
                       ("neck_*", "pitch", -5)], "root_drop_h": 0.47, "root_pitch": 0},
    "wings_spread": {"joints": [("wing_upper_l", "yaw", -60), ("wing_upper_r", "yaw", 60)]},
    "wings_up": {"joints": [("wing_upper_l", "roll", 60), ("wing_upper_r", "roll", -60)]},
    "breath": {"joints": [("neck_*", "pitch", -10), ("head", "pitch", 10), ("jaw", "pitch", 40)]},
}
SERPENT = {
    "neutral": {"joints": []},
    "strike_ready": {"joints": [("neck_*", "pitch", -30), ("head", "pitch", 25), ("spine_01", "yaw", 22),
                                ("spine_02", "yaw", -22)]},
    "strike": {"joints": [("neck_*", "pitch", 5), ("head", "pitch", 0), ("jaw", "pitch", 60)]},
    "coiled": {"joints": [("spine_*", "yaw", 22)]},
    "raised": {"joints": [("neck_*", "pitch", -28), ("head", "pitch", 30)]},
}
MARINE = {
    "neutral": {"joints": []},
    "bend": {"joints": [("tail_*", "yaw", 8)]},
    "jaw_open": {"joints": [("jaw", "pitch", -40)]},          # this jaw hinge opens on negative pitch
}
KAIJU = {
    "neutral": {"joints": []},
    "crouch": {"joints": [("thigh_?", "pitch", 25), ("calf_?", "pitch", -40), ("ankle_?", "pitch", 20)], "root_drop_h": 0.06},
    "roar": {"joints": [("neck_*", "pitch", -15), ("head", "pitch", -15), ("jaw", "pitch", 35)]},
    "tail_up": {"joints": [("tail_*", "pitch", -8)]},
}
FLOATING = {
    "neutral": {"joints": []},
    "arms_out": {"joints": [("upper_arm_l", "roll", 30), ("upper_arm_r", "roll", -30)]},
    "tail_curl": {"joints": [("tail_*", "pitch", -10)]},
}
ARTHROPOD = {
    "neutral": {"joints": []},
    "crouch": {"joints": [("leg_*_femur_?", "roll", 0), ("leg_*_tibia_?", "pitch", 20)], "root_drop_h": 0.15},
    "rear_up": {"joints": [("leg_1_femur_?", "pitch", 50), ("leg_2_femur_?", "pitch", 30)], "root_pitch": -25},
    "dead_back": {"joints": [("leg_*_tibia_?", "pitch", 60)], "root_roll": 180},
}
POSES: dict[str, dict[str, Pose]] = {"humanoid": HUMANOID, "quadruped": QUADRUPED, "bird": BIRD, "dragon": DRAGON,
                                     "serpent": SERPENT, "arthropod": ARTHROPOD,
                                     "marine": MARINE, "kaiju": KAIJU, "floating": FLOATING}
