"""Fit a named blade elevation by rehearsing one control on the cached rig."""

from __future__ import annotations

import math

from .motion_score import resolve_beats
from .program import Beat, Patch, SetBeat, apply
from .weapon_trace import rehearse


def fit_pitch(program, folder, phase, name, degrees):
    """Minimize measured pitch error in a bounded, replayable one-dimensional search."""
    if not math.isfinite(degrees) or abs(degrees) > 90:
        raise ValueError("pitch must be finite degrees above horizontal in [-90, 90]")
    original = next((b for b in resolve_beats(program).get(phase, []) if b.name == name), None)
    if original is None or original.t in (0, 1):
        raise ValueError("choose an interior beat, phase boundaries are shared")
    x, y, z = original.aim
    if math.hypot(x, y) < 1e-6:
        raise ValueError("a vertical blade needs a horizontal aim component before tuning")
    trials = []
    accepted = []

    def evaluate(value):
        value = round(value, 6)
        patch = None
        candidate = program
        if value != z:
            beat = Beat.model_validate(dict(original.model_dump(), aim=(x, y, value)))
            patch = Patch(base=program.revision, edits=[SetBeat(op="beat", beat=beat)])
            candidate = apply(program, patch)
        report = rehearse(candidate, folder)
        sample = next(b["observed"] for b in report["beats"] if b["phase"] == phase and b["name"] == name)
        out, forward, up = sample["aim"]
        pitch = math.degrees(math.atan2(up, math.hypot(out, forward)))
        trials.append({"aim_up": value, "measured_pitch_deg": pitch, "reasons": report["reasons"]})
        if not report["reasons"]:
            accepted.append((abs(pitch-degrees), abs(value-z), candidate, patch, report))
        return pitch

    current = evaluate(z)
    lo, hi = (-1., z) if current > degrees else (z, 1.)
    for _ in range(9):
        if accepted and min(a[0] for a in accepted) < .25:
            break
        mid = (lo+hi)/2
        if evaluate(mid) < degrees:
            lo = mid
        else:
            hi = mid
    if not accepted or min(a[0] for a in accepted) > 1.:
        raise ValueError("no rehearsal within one degree and path limits, adjust the grip or surrounding beats")
    error, _, candidate, patch, report = min(accepted, key=lambda row: row[:2])
    report["tuning"] = {"phase": phase, "beat": name, "target_deg": degrees, "error_deg": error,
                        "trials": trials, "patch": patch.model_dump(mode="json") if patch else None}
    return candidate, report
