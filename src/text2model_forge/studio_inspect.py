"""Per-run model parameters and inspection of the existing reviewer trace."""
from __future__ import annotations

import html
import json
from pathlib import Path
import re
import tomllib
from urllib.parse import quote

from .repair import load_playbook
from .stage_optimizer import EpisodeLog


# Only settings consumed by the stage workers belong in the browser editor.
# Entries are the value type and inclusive range.
STAGE_PARAMETERS = {
    "D2": {"octree_resolution": (int, 64, 512), "steps": (int, 1, 150), "cfg": (float, 1, 30)},
    "D3": {"voxel_fraction": (float, 0.0005, 0.03), "voxel_target_faces": (int, 10_000, 500_000)},
    "D8": {"steps": (int, 1, 150), "denoise": (float, 0.01, 1)},
}


def parse_stage_parameters(raw: str) -> dict[str, dict[str, int | float]]:
    if not raw.strip():
        return {}
    if len(raw) > 4_000:
        raise ValueError("Model parameters must be at most 4,000 characters.")
    data = tomllib.loads(raw)
    if set(data) != {"stages"} or not isinstance(data["stages"], dict):
        raise ValueError("Use TOML tables such as [stages.D2].")
    for stage, parameters in data["stages"].items():
        if stage not in STAGE_PARAMETERS or not isinstance(parameters, dict):
            raise ValueError(f"No editable parameters for {stage}.")
        for name, value in parameters.items():
            if name not in STAGE_PARAMETERS[stage]:
                raise ValueError(f"{stage}.{name} is outside the model parameter editor.")
            kind, minimum, maximum = STAGE_PARAMETERS[stage][name]
            types = (int, float) if kind is float else (int,)
            if type(value) not in types or not minimum <= value <= maximum:
                raise ValueError(f"{stage}.{name} needs a {kind.__name__} between {minimum:g} and {maximum:g}.")
    return data["stages"]


def parameter_template(settings: dict) -> str:
    configured = settings.get("stages", {})
    return "\n\n".join(
        f"[stages.{stage}]\n" + "\n".join(
            f"{name} = {configured[stage][name]}" for name in parameters
            if name in configured.get(stage, {})
        )
        for stage, parameters in STAGE_PARAMETERS.items()
    )


_CALL_FILENAME = re.compile(r"\d{13}-\d+-\d+-[a-f0-9]{6}\.json\Z")


def _read_call(path: Path) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def reviewer_workflow(run, root: Path, selected_call: str) -> str:
    url = f"/run/{quote(run.run_id, safe='')}/reviewer"
    calls = sorted(
        (path for path in (root / "llm").glob("*.json") if _CALL_FILENAME.fullmatch(path.name)),
        reverse=True,
    )[:60]
    selected = next((path for path in calls if path.name == selected_call), None)
    if selected_call and selected is None:
        raise FileNotFoundError("Unknown reviewer call")
    selected = selected or next(iter(calls), None)
    entries = [(path.name, _read_call(path)) for path in calls]
    options = "".join(
        f'<option value="{name}"{" selected" if selected and selected.name == name else ""}>'
        f'{i} · {html.escape(str(call.get("purpose", "Review")))} · '
        f'{html.escape(str(call.get("model", "")))}</option>'
        for i, (name, call) in enumerate(entries, 1)
    )
    call = next((data for name, data in entries if selected and name == selected.name), {})
    prompt_cards = "".join(
        f'<details class=trace-entry><summary>{html.escape(str(message.get("role", "Message")).title())}</summary>'
        f'<pre>{html.escape(_message_text(message.get("content")))}</pre></details>'
        for message in (call.get("messages") or [])
    )
    answer = call.get("attempts") or call.get("answer")
    prompt = (
        f'<form class=trace-picker method=get action="{url}"><label for=call>Latest recorded calls</label>'
        f'<select id=call name=call>{options}</select><button class=secondary type=submit>Show call</button></form>'
        f'{prompt_cards}<details class=trace-entry><summary>Response and validation</summary>'
        f'<pre>{html.escape(json.dumps(answer, indent=2))}</pre></details>'
        if calls else '<p class=muted>No model calls recorded for this project.</p>'
    )
    episodes = EpisodeLog(root / "optimizer" / "episodes.jsonl").read()[-12:]
    repair_cards = "".join(
        '<details class=trace-entry><summary>'
        f'{html.escape(str(row.get("stage_id", "")))} · '
        f'{html.escape(str(row.get("outcome") or row.get("status") or "Repair record"))}</summary>'
        f'<pre>{html.escape(json.dumps(row, indent=2))}</pre></details>'
        for row in reversed(episodes)
    )
    skills = "".join(
        '<details class=trace-entry>'
        f'<summary>{html.escape(str(skill["name"]).replace("_", " ").capitalize())}</summary>'
        f'<p>{html.escape(str(skill.get("evidence", "")))}</p>'
        f'<p><strong>Verify</strong> {html.escape(str(skill.get("verification", "")))}</p></details>'
        for skill in load_playbook().get("skill", [])
    )
    return (
        f'<div class=crumb><a href="/run/{quote(run.run_id, safe="")}">&larr; Project</a></div>'
        '<section class="card hero"><h1>Reviewer workflow</h1>'
        f'<p class=muted>{html.escape(run.model)}</p>'
        '<ol class=reviewer-flow>'
        '<li><strong>Capture</strong><span>Stage metrics, views and project requirements</span></li>'
        '<li><strong>Judge</strong><span>Visual and numerical checks</span></li>'
        '<li><strong>Optimize</strong><span>Allowed actions from the repair playbook</span></li>'
        '<li><strong>Verify</strong><span>Repeat checks after the applied change</span></li></ol></section>'
        '<div class=reviewer-inspector>'
        f'<section class=card><h2>Prompt trace</h2>{prompt}</section>'
        f'<section class=card><h2>Repair skills</h2>{skills}<h2>Optimizer history</h2>'
        f'{repair_cards or "<p class=muted>No repairs recorded yet.</p>"}</section></div>'
    )


def _message_text(content) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    return "\n\n".join(
        str(part.get("text", "")) if part.get("type") == "text"
        else f'Image · {part.get("sha256", "unavailable")}'
        for part in content if isinstance(part, dict)
    )
