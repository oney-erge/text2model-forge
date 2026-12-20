"""Experimental Forge authoring commands. These commands cannot create or approve Studio runs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def register(subparsers) -> None:
    group = subparsers.add_parser("program", help="author, inspect and preview experimental .forge programs")
    verbs = group.add_subparsers(dest="verb", required=True)
    verbs.add_parser("schema", help="show the program, agent, patch and binding schemas")
    source = verbs.add_parser("from-spec", help="import the body and rigid equipment from a complete D0 spec")
    source.add_argument("spec", type=Path)
    source.add_argument("--out", type=Path, required=True)
    draft = verbs.add_parser("draft", help="request an initial program from the configured local model")
    draft.add_argument("request")
    kit = draft.add_mutually_exclusive_group()
    kit.add_argument("--blockout", action="store_true", help="request executable boxes and optional X hinges")
    kit.add_argument("--armour", action="store_true", help="draft a plate-armoured biped")
    draft.add_argument("--out", type=Path, required=True)
    for verb, description in (
        ("compile", "compile intent and optional bound rig"),
        ("edit", "preview one atomic patch"),
        ("ask", "ask the configured local model for a patch"),
        ("check", "compare a saved D7 director request"),
        ("preview", "build a static or hinged box preview"),
        ("execute", "apply one verified material or rate edit, or search for a walking speed"),
    ):
        command = verbs.add_parser(verb, help=description)
        command.add_argument("program", type=Path)
        if verb == "compile":
            command.add_argument("--rig", type=Path, help="ArticulationSpec JSON with matching joint IDs")
        if verb == "edit":
            command.add_argument("patch", type=Path)
            command.add_argument("--out", type=Path, help="write a new JSON program")
        if verb == "ask":
            command.add_argument("request")
            command.add_argument("--armour", action="store_true", help="limit the model to executable kit operations")
            command.add_argument("--out", type=Path, help="write the proposed patch")
        if verb == "check":
            command.add_argument("motion", type=Path)
            command.add_argument("--request", default="request_1")
        if verb == "execute":
            command.add_argument("source", type=Path)
            command.add_argument("binding", type=Path)
            choose = command.add_mutually_exclusive_group(required=True)
            choose.add_argument("--patch", type=Path)
            choose.add_argument("--speed", type=float, help="target mean +Z joint speed, m/s")
        if verb == "preview":
            kits = command.add_mutually_exclusive_group()
            kits.add_argument("--flight", action="store_true", help="animate the experimental winged quadruped")
            kits.add_argument("--flight-base", type=Path, metavar="REST_GLB", help="reuse a referenced flight rest GLB")
            kits.add_argument("--armour", action="store_true", help="build with the armoured biped kit")
            kits.add_argument("--robed", type=Path, metavar="HEAD_DATA", help="build a robed adult with a pinned head mesh")
        if verb in ("preview", "execute"):
            command.add_argument("--out", type=Path, required=True, help="new GLB preview")


def _write(path: Path, data: bytes):
    with path.open("xb") as stream:
        stream.write(data)


def _model():
    from urllib.parse import urlsplit

    from ..localdeploy import LocalDeployStructuredClient
    from ..settings import resolve_settings

    settings = resolve_settings(profile="simple")
    url = settings.get("studio.localdeploy_url")
    if not url or urlsplit(url).hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("program requires a loopback model endpoint")
    return LocalDeployStructuredClient(base_url=url), settings.get("studio.model")


def _run(args):
    from .program import Draft, Patch, Program, Proposal, apply, compile_program
    from .runtime import BINDING, execute
    from .syntax import ask, parse_patch, read

    if args.verb == "schema":
        return {
            "program": Program.model_json_schema(),
            "proposal": Proposal.model_json_schema(),
            "patch": Patch.model_json_schema(),
            "binding": BINDING.json_schema(),
        }
    if args.verb == "from-spec":
        from ..studio_models import StudioAssetSpec
        from .assembly import from_spec

        doc = from_spec(StudioAssetSpec.model_validate_json(args.spec.read_bytes()))
        _write(args.out, doc.model_dump_json(indent=2).encode())
        return compile_program(doc)
    if args.verb == "draft":
        client, model = _model()
        from .blockout import BoxDesign, preview

        rules = (
            "Describe the requested static box or hinged box in metres. A chest with a lid is hinged_box. "
            "Pick sensible sizes if omitted. Give both colors in sRGB #rrggbb. Give the requested steps in "
            "order with seconds and original words. Use 1 second per action if duration is omitted. "
            "Use no steps for static. Use unsupported for other shapes."
            if args.blockout
            else "Draft a version 1 Forge asset. Use one skin or static root with parent and socket null. "
            "Every other part must have a parent ID and socket name. Use ordered phases with original words. "
            "Use null for unspecified box geometry. Never invent evidence."
        )
        from .armour_design import RULES, ArmourDesign

        if args.armour:
            rules = RULES
        doc = client.request(
            model=model,
            response_model=ArmourDesign if args.armour else BoxDesign if args.blockout else Draft,
            messages=[
                {
                    "role": "system",
                    "content": rules,
                },
                {"role": "user", "content": args.request},
            ],
            temperature=0,
            max_tokens=4096,
        )
        doc = doc.program(args.request) if args.blockout or args.armour else Program.model_validate(doc.model_dump())
        if args.blockout:
            preview(doc)
        _write(args.out, doc.model_dump_json(indent=2).encode())
        return compile_program(doc)
    program = read(args.program)
    if args.verb == "compile":
        result = compile_program(program)
        if args.rig:
            from ..articulation.contracts import ArticulationSpec
            from ..hashing import sha256_file

            rig = ArticulationSpec.model_validate_json(args.rig.read_bytes())
            # Validate the proposed joint references without replacing the rig's actual part observations.
            ArticulationSpec.model_validate({**rig.model_dump(), "parts": result["parts"]})
            if program.phases:
                result["motion_program"] = program.performance(sha256_file(args.rig)).model_dump(mode="json")
        return result
    if args.verb in ("edit", "ask"):
        if args.verb == "ask":
            if args.armour:
                from .armour_design import ask_kit

                patch = ask_kit(program, args.request, *_model())
            else:
                patch = ask(program, args.request, *_model())
        else:
            patch = parse_patch(args.patch.read_text(encoding="utf-8-sig"))
        child = apply(program, patch)
        if args.out:
            _write(args.out, (patch if args.verb == "ask" else child).model_dump_json(indent=2).encode())
        return {**compile_program(child, program), "patch": patch.model_dump(mode="json")}
    if args.verb == "check":
        from .observe import compare

        data = json.loads(args.motion.read_text(encoding="utf-8-sig"))
        matches = [item for item in data["requests"] if item.get("name") == args.request]
        if len(matches) != 1:
            raise ValueError("expected exactly one request with this name")
        return compare(program, matches[0])
    if args.out.suffix.lower() != ".glb":
        raise ValueError("name a new GLB preview")
    if args.verb == "preview":
        if args.robed:
            from .robed import build

            data, report = build(program, args.robed)
            _write(args.out, data)
            return report
        if args.flight_base:
            from .flight import preview

            data, report = preview(program, args.flight_base.read_bytes())
            _write(args.out, data)
            return report
        if args.flight:
            from .flight import preview
        elif args.armour:
            from .biped import preview
        else:
            from .blockout import preview

        data, report = preview(program)
    else:
        binding = BINDING.validate_json(args.binding.read_bytes())
        patch = parse_patch(args.patch.read_text(encoding="utf-8-sig")) if args.patch else None
        data, report = execute(program, binding, args.source.read_bytes(), patch=patch, target_m_s=args.speed)
        if report["status"] == "unchanged":
            return report
    _write(args.out, data)
    return report


def run(args: argparse.Namespace) -> int:
    try:
        report = _run(args)
        print(json.dumps(report, indent=2, allow_nan=False))
        return 1 if report.get("status") in {"mismatch", "unknown"} else 0
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        print(f"program: {exc}", file=sys.stderr)
        return 2
