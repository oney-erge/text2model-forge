"""Shared data-curation pipeline for motion datasets (``docs/data-curation-plan.md``).

D1.1 built it first; later datasets (D2.1 and on) reuse it rather than copying run-directory scripts. The
steps, in order:

1. :mod:`.convert`: read source takes and write canonical ``converted/<source>/<take>.npz`` (z-up,
   facing -Y, left on +X, body height from :func:`~text2model_forge.articulation.motion.standing_height`).
2. :mod:`.gate`: the kinematic checks of plan 4.5 on every take (``gate.json``).
3. :mod:`.window`: measure, label, window, deduplicate, split and write ``manifest.jsonl``.
4. :mod:`.verify`: the dataset contract (errors block the dataset, rule 1.13).
5. :mod:`.review`: the mechanical part of the reviewer pass (plan 6A, items 2 and 5–8).
6. :mod:`.coverage`: windows and groups per (family, action) cell against 8A's targets, and the D6 work list.
7. :mod:`.rights`: per-object licences for UniML3D's Objaverse takes (8.0a step 9).

D2.1 adds :mod:`.convert_d21` (the new sources, through ``convert --source``), :mod:`.anatomy` (family from the
skeleton, rule 1.12) and :mod:`.profile_d21` (``window --profile d2.1``).

Also: :mod:`.taxonomy` (the D2.1 actions, tiers, styles and captions) and :mod:`.board` (owner review pages).

Each step module keeps its paths in module globals, set by :func:`configure`. Call it before any step,
or use the command line::

    python -m text2model_forge.learn.curation --run <run_dir> [--sources <run_with_downloads>] <step> [args]

Who changes what (``AGENTS.md``, "Who Does What"): thresholds, label tables, readers and gate
definitions here are reviewer decisions. The data worker runs the steps and never edits them.
"""
from __future__ import annotations

from pathlib import Path

from .paths import RunPaths

STEPS = ("convert", "gate", "window", "verify", "review", "coverage", "rights")


def configure(run_root: Path | str, source_root: Path | str | None = None) -> RunPaths:
    """Point every step module at one run. ``source_root`` defaults to ``run_root``."""
    from . import convert, coverage, gate, profile_d21, review, rights, verify, window

    paths = RunPaths.of(run_root, source_root)
    for module in (convert, gate, window, verify, review, coverage, rights, profile_d21):
        module.configure(paths)
    return paths


__all__ = ["STEPS", "RunPaths", "configure"]
