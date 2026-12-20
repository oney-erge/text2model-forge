"""Inspect the authored curves and solve a phase total without a renderer."""

from __future__ import annotations

import math

import numpy as np

from .controls import CHANNELS, Track, addresses, backend, evaluate
from .program import Patch, SetTrack, apply


def fit_total(program, address, target):
    """Monotone Hermite interpolation is homogeneous under positive scaling."""
    track = next((t for t in program.tracks if t.address == tuple(address)), None)
    if track is None:
        raise ValueError("name an existing phase, part and channel")
    if "total" not in CHANNELS[track.channel]:
        raise ValueError("choose wing.flap for cycles or flight.speed for metres of cruise travel")
    if not math.isfinite(target) or target <= 0:
        raise ValueError("expected a positive finite phase total")
    phase = next(p for p in program.phases if p.id == track.phase)
    before = evaluate(track, 1, "area") * phase.seconds
    scale = target / before
    if math.isclose(scale, 1):
        raise ValueError("already at the requested total")
    keys = [(u, v * scale) for u, v in track.keys]
    fitted = Track.model_validate({**track.model_dump(), "keys": keys})
    patch = Patch(base=program.revision, edits=[SetTrack(op="track", track=fitted)])
    result = apply(program, patch)
    return result, {"unit": CHANNELS[track.channel]["total"], "previous_total": before, "target": target, "scale": scale,
                    "actual_total": evaluate(fitted, 1, "area") * phase.seconds,
                    "patch": patch.model_dump(mode="json")}


def describe_curves(program, samples):
    """Return input functions in their native clocks, separate from simulated observations."""
    if not 2 <= samples <= 257:
        raise ValueError("use 2 to 257 samples")
    fractions = np.linspace(0, 1, samples)
    phases = {p.id: p for p in program.phases}
    curves = []
    for track in program.tracks:
        phase = phases[track.phase]
        authored = backend(track.channel) == "flight"
        seconds = phase.seconds if authored else phase.seconds / phase.rate
        curves.append({
            **track.model_dump(mode="json"), "line": track.line(),
            "clock": "authored" if authored else "playback",
            "phase_seconds": seconds, "playback_seconds": phase.seconds / phase.rate,
            "values": evaluate(track, fractions).tolist(),
            "rate_per_second": (evaluate(track, fractions, "rate") / seconds).tolist(),
            "integral_unit_seconds": (evaluate(track, fractions, "area") * seconds).tolist(),
        })
    available = list(addresses(program))
    report = {"revision": program.revision, "evidence": "authored targets", "fractions": fractions.tolist(),
              "available": available, "channels": {a[2]: CHANNELS[a[2]] for a in available}, "curves": curves}
    if program.motion:
        from .motion_score import sample_program

        phases, duration = program.motion_phases()
        report["poses"] = {}
        for phase in phases:
            times = duration * np.linspace(phase.start_fraction, phase.end_fraction, samples)
            score = sample_program(program, times)
            report["poses"][phase.name] = {k: v.tolist() for k, v in score.items()}
    return report
