"""Local, path-free actions for the joint inspector in the motion studio."""
from __future__ import annotations

import json
from pathlib import Path

from text2model_forge.asset_language.anatomy_motion import solve
from text2model_forge.asset_language.anatomy_preview import preview_data, preview_glb
from text2model_forge.asset_language.program import apply
from text2model_forge.asset_language.syntax import _rows, exact_edit, expanded_source, parse

EXAMPLES = Path(__file__).resolve().parents[1]/"examples"/"asset-language"/"anatomy"
LABELS = {
    "hand": "Hand · five fingers",
    "sphere": "Claw · touch a sphere",
    "claw": "Claw · three digits",
    "gripper": "Gripper · sliding jaws",
    "wing": "Wings · paired motion",
    "reach": "Arm · reach a target",
    "finger": "Index · recorded grip",
    "calibration": "Hinge · calibrated axis",
}


def examples():
    for name, label in LABELS.items():
        code = (EXAMPLES/f"{name}.forge").read_text(encoding="utf-8-sig")
        yield dict(id=name, label=label, code=code, description=parse(code).brief)


def _edit_source(code, program, edit):
    """Keep chains, shorthand and comments intact when changing individual poses."""
    expanded = expanded_source(program)
    if code.lstrip().startswith("{"):
        return program.model_dump_json(indent=2)
    changed = {e.phase for e in edit.edits}
    replacement = expanded.splitlines()
    poses = {args[0]: replacement[n-1] for n, op, args in _rows(expanded) if op in ("pose", "phase")}
    lines = code.splitlines()
    for n, op, args in _rows(code):
        if op in ("pose", "phase") and args[0] in changed:
            lines[n-1] = poses[args[0]]
    updated = "\n".join(lines)+"\n"
    return updated if parse(updated).revision == program.revision else expanded


def evaluate(request, *, export=False):
    if not isinstance(request, dict):
        raise ValueError("expected an inspector request")
    name, code = request.get("id"), request.get("code")
    if not isinstance(name, str) or name not in LABELS or not isinstance(code, str):
        raise ValueError("unknown example or source")
    obs = request.get("observations")
    if request.get("draftHand") is True:
        from text2model_forge.asset_language.landmark_hand import hand_source

        if not isinstance(obs, dict):
            raise ValueError("choose a hand landmark file first")
        code = hand_source(obs)
    program = parse(code)
    if program.anatomy is None:
        raise ValueError("expected a skeleton in this program")
    command = request.get("command")
    if command:
        if not isinstance(command, str) or len(command) > 400:
            raise ValueError("expected a short pose edit")
        edit = exact_edit(program, command)
        if not edit or not all(e.op in ("drive", "rate") for e in edit.edits):
            raise ValueError("use set CONTROL in POSE to PERCENT or rate POSE VALUE")
        program = apply(program, edit)
        code = _edit_source(code, program, edit)
    if obs is None and any(isinstance(p.rest, str) for p in program.anatomy.points):
        source = EXAMPLES/f"{name}.json"
        if source.is_file():
            obs = json.loads(source.read_bytes())
    rig, clip, report = solve(program, obs)
    if export:
        return preview_glb(rig, clip)
    return dict(preview=preview_data(rig, clip), report=report, source=code)
