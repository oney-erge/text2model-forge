"""Run controlled single-joint deformation probes on an explicitly bound mesh."""
from __future__ import annotations

import numpy as np

from .contracts import ArticulationSpec
from .deformation import edge_strain
from .skinning import rigid_residual, skin_vertices


def probe_joint(rig: ArticulationSpec, vertices: np.ndarray, edges: np.ndarray, joint_ids: list[str],
                weights: np.ndarray, joint_id: str, values: list[float], *,
                rigid_regions: dict[str, np.ndarray] | None = None) -> list[dict]:
    """Measure each proposed bend without asserting an uncalibrated pass threshold.

    Rigid masks must be evidence-backed and match the given mesh topology.
    The unmodified mesh and binding remain the caller's responsibility.
    """
    vertices = np.asarray(vertices, dtype=float)
    if not values or len(values) > 100:
        raise ValueError("provide between 1 and 100 probe values")
    regions = rigid_regions or {}
    for name, mask in regions.items():
        if not name or np.asarray(mask).dtype != np.bool_ or np.asarray(mask).shape != (len(vertices),):
            raise ValueError("rigid regions require named boolean masks matching the vertex count")
    reports = []
    for value in values:
        posed = skin_vertices(rig, vertices, joint_ids, weights, {joint_id: value})
        reports.append({"joint_id": joint_id, "value": float(value),
                        "edge_strain": edge_strain(vertices, posed, edges),
                        "rigid_regions": {name: rigid_residual(vertices[mask], posed[mask]) for name, mask in regions.items()}})
    return reports
