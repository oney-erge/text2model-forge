from __future__ import annotations

import pytest

from text2model_forge.articulation.contracts import ArticulationSpec
from text2model_forge.articulation.motion import standing_height


def _humanoid(*, trunk: tuple[float, float, float], leg: tuple[float, float, float]) -> ArticulationSpec:
    """Pelvis 1.0 above the floor, hips 0.05 below it; ``trunk`` and ``leg`` are the bone directions in the rest."""
    def joint(joint_id, parent, translation, semantic=None):
        return {"joint_id": joint_id, "parent_id": parent, "kind": "ball" if parent else "fixed",
                "translation": translation, "rotation_xyzw": (0.0, 0.0, 0.0, 1.0), "semantic": semantic,
                "confidence": 1.0}

    tx, ty, tz = trunk
    lx, ly, lz = leg
    joints = [
        joint("pelvis", None, (0.0, 0.0, 1.0), "pelvis"),
        joint("spine", "pelvis", (0.3 * tx, 0.3 * ty, 0.3 * tz), "spine_01"),
        joint("neck", "spine", (0.3 * tx, 0.3 * ty, 0.3 * tz), "neck"),
        joint("head", "neck", (0.1 * tx, 0.1 * ty, 0.1 * tz), "head"),
    ]
    for side, x in (("l", 0.1), ("r", -0.1)):
        joints += [
            joint(f"thigh_{side}", "pelvis", (x, 0.0, -0.05), f"thigh_{side}"),
            joint(f"calf_{side}", f"thigh_{side}", (0.45 * lx, 0.45 * ly, 0.45 * lz), f"calf_{side}"),
            joint(f"foot_{side}", f"calf_{side}", (0.45 * lx, 0.45 * ly, 0.45 * lz), f"foot_{side}"),
            joint(f"toe_{side}", f"foot_{side}", (0.0, -0.05, -0.05), f"toe_{side}"),
        ]
    return ArticulationSpec(source_sha256="0" * 64, family="humanoid", coordinate_system="z-up", joints=joints)


def test_standing_height_ignores_how_the_rest_is_posed() -> None:
    upright = _humanoid(trunk=(0.0, 0.0, 1.0), leg=(0.0, 0.0, -1.0))
    # ACCAD-like: the trunk pitched 90 degrees forward. CMU-like: the legs spread 20 degrees in a V.
    bent_over = _humanoid(trunk=(0.0, -1.0, 0.0), leg=(0.0, 0.0, -1.0))
    spread = _humanoid(trunk=(0.0, 0.0, 1.0), leg=(0.342, 0.0, -0.940))
    # Head joint standing straight: ankle 0.05 + shin 0.45 + thigh 0.45 + pelvis 0.05 + trunk 0.7.
    assert standing_height(upright) == pytest.approx(1.7, abs=1e-9)
    assert standing_height(bent_over) == pytest.approx(1.7, abs=1e-9)
    assert standing_height(spread) == pytest.approx(standing_height(upright), rel=0.02)
