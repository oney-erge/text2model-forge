"""Re-export of :mod:`text2model_forge.learn.motion_features`.

The clip and skeleton features moved to ``src/`` on 5 December 2026, so the data-curation package
(``text2model_forge.learn.curation``), which writes features into every window, does not import from
``resources/training``. Training code keeps importing them from here.
"""
from text2model_forge.learn.motion_features import (
    CHANNELS,
    SKELETON_CHANNELS,
    clip_features,
    depths,
    features_to_clip,
    graph_distances,
    skeleton_features,
    spectral,
)

__all__ = [
    "CHANNELS",
    "SKELETON_CHANNELS",
    "clip_features",
    "depths",
    "features_to_clip",
    "graph_distances",
    "skeleton_features",
    "spectral",
]
