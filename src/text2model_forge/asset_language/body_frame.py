"""An invertible actor frame for both the trajectory solver and exported replay."""

from dataclasses import dataclass

import numpy as np

from ..articulation.motion import rest_world
from .controls import PERFORMANCE


def sternum(pelvis, shoulders):
    return shoulders - PERFORMANCE["anatomy"]["sternum_drop_fraction"] * (shoulders - pelvis)


@dataclass(frozen=True)
class BodyFrame:
    origin: np.ndarray
    signs: np.ndarray
    arm: float

    @classmethod
    def measure(cls, rig, world, socket):
        ids = [j.joint_id for j in rig.joints]
        bind = rest_world(rig)
        chest = ids.index("chest")
        shoulders = bind[[ids.index(f"upper_arm_{side}") for side in "lr"], :3, 3].mean(axis=0)
        point = sternum(bind[ids.index("pelvis"), :3, 3], shoulders)
        # Keep the landmark fixed in chest space even when the clavicles move.
        offset = bind[chest, :3, :3].T @ (point - bind[chest, :3, 3])
        origin = world[:, chest, :3, 3] + world[:, chest, :3, :3] @ offset
        side = socket[-1]
        length = sum(np.linalg.norm(rig.joint(j).translation)
                     for j in ("lower_arm_" + side, socket))
        if socket not in ("hand_l", "hand_r") or length <= 0:
            raise ValueError("expected a measured hand and arm")
        return cls(origin, np.array([1 if side == "l" else -1, -1., 1.]), float(length))

    def project(self, grip, aim):
        return self.origin + grip*self.signs*self.arm, aim*self.signs

    def recover(self, point, direction):
        return (point-self.origin)*self.signs/self.arm, direction*self.signs
