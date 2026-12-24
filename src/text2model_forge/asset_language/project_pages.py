"""Studio pages for the persistent Forge program editor."""

import html
import json
from urllib.parse import quote

from ..paths import source_checkout_root
from .projects import ProgramProject
from .syntax import parse, parse_patch, read

EXAMPLES = {"chest": ("blockout", "chest.forge"), "character": ("armour", "armour/start.forge"),
            "dragon": ("flight", "flight/dragon.forge")}


def _hidden(name, value):
    return f'<input type="hidden" name="{name}" value="{html.escape(str(value), quote=True)}">'


def index_page(store, csrf):
    root = store.root / "programs"
    projects = sorted(p.name for p in root.iterdir() if p.is_dir() and (p / "head.json").is_file()) if root.is_dir() else []
    links = "".join(f'<li><a href="/programs/{quote(p)}">{html.escape(p)}</a></li>' for p in projects)
    token = _hidden("csrf", csrf)
    samples = ""
    if source_checkout_root():
        samples = "".join(f'<button type="submit" name="example" value="{name}">{name.title()}</button> '
                          for name in EXAMPLES)
        samples = f'<form method="post" action="/programs">{token}<label>Example project ID<input name="id" required pattern="[a-z0-9][a-z0-9_.-]*"></label>{samples}</form>'
    return (
        '<section class="card hero"><h1>Editable assets</h1>'
        '<p>Create a project from an executable Forge program or describe a supported asset.</p>'
        f'<ul>{links}</ul></section>'
        f'<section class="card"><h2>Try an example</h2>{samples}</section>'
        f'<section class="card"><h2>New editable asset</h2><form method="post" action="/programs">{token}'
        '<label>Project ID<input name="id" required pattern="[a-z0-9][a-z0-9_.-]*"></label>'
        '<label>Constructor<select name="backend"><option value="blockout">Rigid boxes and hinges</option>'
        '<option value="armour">Armoured biped</option><option value="flight">Winged quadruped</option></select></label>'
        '<label>Forge program<textarea name="source" rows="10" placeholder="Paste a .forge program or JSON"></textarea></label>'
        '<label>Or describe the asset (local model)<textarea name="request" rows="3"></textarea></label>'
        '<button class="primary" type="submit">Create preview</button></form></section>'
    )


def create(store, values):
    project_id = values["id"]
    project = ProgramProject(store.workspace, project_id)
    example = values.get("example")
    if example:
        backend, relative = EXAMPLES[example]
        program = read(source_checkout_root() / "examples" / "asset-language" / relative)
    else:
        backend = values.get("backend", "blockout")
        source, request = values.get("source", "").strip(), values.get("request", "").strip()
        if bool(source) == bool(request):
            raise ValueError("provide a program or one natural-language request")
        if source:
            program = parse(source)
        else:
            from .cli import draft_program

            program = draft_program(request, backend)
    project.create(program, backend)
    return project_id


def detail_page(project, project_id, csrf, phase=""):
    current = project.show()
    prefix = f"/programs/{quote(project_id)}"
    artifact = f'{prefix}/glb/{current["selected"]}'
    common = _hidden("csrf", csrf) + _hidden("generation", current["generation"])
    program = html.escape(json.dumps(current["program"], indent=2))
    revision = current["receipt"]["revision"]
    phases = current["program"]["phases"]
    bound_action = current.get("action_preview")
    can_extract = bool(phases and (current["backend"] != "bound" or bound_action))
    can_in_place = current["backend"] in {"armour", "flight"} or bool(bound_action and bound_action["root"])
    animation_attr = ""
    viewer_asset = artifact
    full_sequence = phase == "__full__"
    if full_sequence:
        phase = ""
    elif not phase and bound_action and can_in_place:
        phase = phases[0]["id"]
    if phase:
        if not can_extract or phase not in {p["id"] for p in phases}:
            raise ValueError("unknown animation phase")
        viewer_asset = f'{prefix}/clips/{current["selected"]}'
        if can_in_place:
            viewer_asset += "?in_place=1"
        name = (bound_action["clip"] if bound_action else current["program"]["asset"]) + "." + phase
        animation_attr = f' animation-name="{html.escape(name, quote=True)}"'
    clip_controls = ""
    if can_extract:
        links = [f'<a class="button secondary" href="{prefix}?phase=__full__">Full sequence</a>']
        links += [f'<a class="button secondary" href="{prefix}?phase={quote(p["id"])}">{html.escape(p["id"])}</a>'
                  for p in phases]
        links.append(f'<a class="button secondary" href="{prefix}/actions/{current["selected"]}" download="actions.zip">Download action clips</a>')
        if can_in_place:
            links.append(f'<a class="button secondary" href="{prefix}/actions/{current["selected"]}?in_place=1" download="in-place.zip">Download in-place clips</a>')
        clip_controls = "<p>" + " ".join(links) + "</p>"
    controls = []
    if current["parent"]:
        controls.append(f'<button name="revision" value="{current["parent"]}">Undo</button>')
    for child in current["children"]:
        controls.append(f'<button name="revision" value="{child}">Redo {child[:8]}</button>')
    options = "".join(f'<option value="{item}"{" selected" if item == current["selected"] else ""}>{item[:12]}</option>'
                      for item in current["revisions"])
    binding_note = ""
    if current["backend"] == "bound":
        items = [html.escape(b["phase"] if b["kind"] == "interval" else b["part"]) for b in current["bindings"]]
        items += [html.escape(part + " shape") for part in current.get("replaceable_parts", [])]
        binding_note = '<p>Bound import · Editable: ' + ", ".join(dict.fromkeys(items)) + '</p>'
    body = (
        '<section class="card hero"><a href="/programs">Editable assets</a>'
        f'<h1>{html.escape(project_id)}</h1><p>Revision {current["selected"][:12]} · Preview</p>'
        f'<model-viewer class="glb-preview" src="{viewer_asset}"{animation_attr} camera-controls autoplay '
        f'camera-orbit="40deg 70deg {"180%" if full_sequence and bound_action else "110%" if bound_action else "85%"}" '
        'shadow-intensity="0.7" aria-label="Animated asset preview"></model-viewer>'
        f'<p><a class="button" href="{artifact}" download="{html.escape(project_id, quote=True)}.glb">Download GLB</a></p>'
        f'{clip_controls}{binding_note}'
        f'<form method="post" action="{prefix}/select">{common}{" ".join(controls)}</form>'
        f'<form method="post" action="{prefix}/select">{common}'
        f'<label>Saved revision<select name="revision">{options}</select></label><button>Open revision</button></form>'
        '</section>'
        f'<section class="card"><h2>Edit asset</h2><form method="post" action="{prefix}/edit">{common}'
        f'<label>Forge patch<textarea name="patch" rows="4">from {revision}\n</textarea></label>'
        '<button class="primary">Build revision</button></form>'
        f'<form method="post" action="{prefix}/ask">{common}'
        '<label>Natural-language edit<textarea name="request" rows="3" placeholder="Make the cape red"></textarea></label>'
        '<button>Use local model</button></form></section>'
        f'<section class="card"><details><summary>Current program</summary><textarea readonly rows="18">{program}</textarea></details></section>'
    )
    return body


def mutate(project, operation, values):
    generation = int(values["generation"])
    if operation == "edit":
        return project.edit(parse_patch(values["patch"]), generation)
    if operation == "ask":
        return project.ask(values["request"], generation)
    if operation == "select":
        return project.select(values["revision"], generation)
    raise ValueError("unknown editable asset operation")
