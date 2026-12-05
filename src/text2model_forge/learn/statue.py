"""Run the fused-statue benchmark on one asset (plan §4, proof set; ``learn.benchmark`` scores).

1. ``prepare``: from a rigged, animated asset export, carry its truth (behaviour per vertex, part
   ids, skin weights) onto the fused statue made by ``articulation_fuse.py``.
2. Providers propose a rig for the statue (``RigGuess``): the incumbent proximity rig, joint
   centring plus voxel weights, a learned rigger, T1, ...
3. ``evaluate`` scores each guess against the truth, including driving it with the asset's own clips.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..articulation.compose import proximity_weights
from ..articulation.contracts import ArticulationSpec
from ..articulation.motion import MotionClip, rest_world
from .autolabel import BEHAVIOUR_CLASSES, label_asset, transfer_labels
from .benchmark import RigGuess, score


@dataclass
class StatueTruth:
    spec: ArticulationSpec
    vertices: np.ndarray            # statue vertices
    faces: np.ndarray
    weights: np.ndarray             # truth weights carried onto the statue (N, J)
    part: np.ndarray
    behaviour: np.ndarray
    clips: list[MotionClip]


def prepare(spec: ArticulationSpec, vertices: np.ndarray, faces: np.ndarray, weights: np.ndarray, clips: list[MotionClip],
            statue_vertices: np.ndarray, statue_faces: np.ndarray, *, vertex_part: np.ndarray | None = None,
            vertex_behaviour: np.ndarray | None = None) -> StatueTruth:
    """Carry an asset's truth onto its statue.

    Known part labels (an asset whose parts are already typed) are used as given; otherwise they
    are read off the asset's components and clips (``autolabel.label_asset``), which needs props to
    be separate components in the source.
    """
    if vertex_part is None or vertex_behaviour is None:
        labels = label_asset(spec, vertices, faces, weights, clips)
        vertex_part, vertex_behaviour = labels.vertex_part, labels.vertex_behaviour
    packed = np.concatenate([np.asarray(vertex_part)[:, None], np.asarray(vertex_behaviour)[:, None]], axis=1)
    carried = transfer_labels(vertices, statue_vertices, packed)
    carried_weights = transfer_labels(vertices, statue_vertices, weights)
    return StatueTruth(spec=spec, vertices=np.asarray(statue_vertices, float), faces=np.asarray(statue_faces, int),
                       weights=carried_weights, part=carried[:, 0], behaviour=carried[:, 1], clips=clips)


def incumbent_guess(truth: StatueTruth, spec: ArticulationSpec | None = None) -> RigGuess:
    """The 2 December baseline: a given skeleton with proximity weights and no part typing."""
    spec = spec or truth.spec
    return RigGuess(spec=spec, weights=proximity_weights(spec, rest_world(spec), truth.vertices),
                    vertex_part=np.zeros(len(truth.vertices), int), vertex_behaviour=np.zeros(len(truth.vertices), int))


def evaluate(truth: StatueTruth, guesses: dict[str, RigGuess]) -> dict:
    return {name: score(guess, truth_spec=truth.spec, truth_weights=truth.weights, truth_part=truth.part,
                        truth_behaviour=truth.behaviour, vertices=truth.vertices, clips=truth.clips, classes=BEHAVIOUR_CLASSES)
            for name, guess in guesses.items()}
