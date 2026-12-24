"""Subcommands for the end-to-end workflow: make, export, report, confirm-release."""
from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path

from .config import load_local_config
from .export_bundle import NothingToExport, export_bundle, verify_bundle
from .motion_library import DEFAULT_DONOR_MOTION, donor_install_hint
from .make import (DEFAULT_IMAGE_BRIEF, EXIT_OK, EXIT_SETUP, build_overrides, make_asset, make_props_apart, new_run_id,
                   prop_folder)
from .run_report import write_run_report
from .studio_pipeline import StudioCoordinator
from .studio_store import StudioStore

COMMANDS = {
    "make", "export", "report", "confirm-release", "mcp", "judge-agreement", "experiment", "score-preferences",
    "register-model", "profile", "judge-bench", "campaign",
}


def _warn_if_no_donor_motion() -> None:
    """Say it before the GPU minutes are spent, not at the motion stage."""
    config = load_local_config()
    if config and not (Path(config.workspace_root) / DEFAULT_DONOR_MOTION).is_file():
        print("Animation will stop at the motion stage: the donor clip is not installed. "
              f"{donor_install_hint(Path(config.workspace_root))}.", file=sys.stderr)


GEOMETRY_BACKENDS = ("hunyuan3d", "trellis2.4b", "instantmesh.large", "triposg.1.5b")      # stage_optimizer's list


def add_commands(subparsers: argparse._SubParsersAction) -> None:
    make = subparsers.add_parser(
        "make",
        help="describe an asset (or give an image) and get a finished, reviewable bundle",
        description="From a brief to a finished asset bundle, with live progress. Gates your autonomy level reserves "
        "for you are asked at the terminal, or reported so you can decide in Studio.",
    )
    make.add_argument("brief", nargs="?", help="plain-language description (at least 20 characters)")
    make.add_argument("--image", type=Path, help="a reference image to build from instead of generating a concept")
    make.add_argument("--autonomy", type=int, choices=(1, 2, 3), help="1 guided, 2 checkpoints, 3 autopilot (default from the profile)")
    make.add_argument("--profile", default="simple", help="configuration profile (simple, advanced, 8gb, or your own)")
    make.add_argument("--animate", help="comma-separated clips to produce, e.g. idle,walk")
    make.add_argument("--motion", action="append", default=[], metavar="REQUEST",
                      help='an animation in everyday words, e.g. "swing the sword twice, then raise the shield and block" '
                           "(repeat for more; each becomes its own action in the GLB)")
    make.add_argument("--motion-program", type=Path, help="a Forge program with typed actions, targets and phase durations")
    make.add_argument("--geometry", choices=GEOMETRY_BACKENDS, help="image-to-3D backend for this run (default: the machine's)")
    make.add_argument("--prop-geometry", choices=GEOMETRY_BACKENDS, help="worker for separate equipment only")
    make.add_argument("--rig", choices=("proportions", "skintokens"), help="where a character's joints are placed: fixed "
                      "proportions of its bounding box, or measured on the body by SkinTokens (needs it installed in WSL; "
                      "resources/adapters/skintokens_shim/SETUP.md)")
    make.add_argument("--props", choices=("auto", "drawn", "apart"), default="auto",
                      help="apart: each weapon and shield is made on its own and joined to its hand or forearm bone, and the "
                           "character is drawn empty-handed; drawn: as the concept shows; auto: use the configured text policy")
    make.add_argument("--sprites", action="store_true", help="also deliver a character as directional sprite sheets "
                                                             "(slow; without it a character is delivered as its GLB)")
    make.add_argument("--motion-model", type=Path, metavar="RUN", help="a trained motion model's run folder: its samples are "
                      "tried beside the library and captured motion (needs [workers.motion] in config.local.toml)")
    make.add_argument("--use", dest="intended_use", help="intended use, e.g. 'Game-ready asset' (sets output budgets)")
    make.add_argument("--must-have", help="features the result must keep")
    make.add_argument("--no-optimizer", action="store_true", help="re-roll the seed on a miss instead of letting the judge correct it")
    make.add_argument("--max-minutes", type=float, help="stop before the next stage once this many minutes of pipeline work are spent; with --resume, the new limit")
    make.add_argument("--out", type=Path, help="write the bundle here (a folder, or a .glb path)")
    make.add_argument("--workspace", type=Path, help="workspace root (default: from config.local.toml)")
    make.add_argument("--run-id", help="use this run id")
    make.add_argument("--resume", metavar="RUN_ID", help="continue an existing run after deciding its gate")
    make.add_argument("--no-prompt", action="store_true", help="never ask at the terminal; exit when a gate needs you")

    export = subparsers.add_parser("export", help="write a portable bundle (GLB, concept, report, hash manifest) for a run")
    export.add_argument("run_id")
    export.add_argument("--out", type=Path, required=True)
    export.add_argument("--workspace", type=Path)
    export.add_argument("--verify", action="store_true", help="re-hash an existing bundle at --out instead of writing one")

    report = subparsers.add_parser("report", help="write the run report (HTML) for a run")
    report.add_argument("run_id")
    report.add_argument("--out", type=Path, required=True)
    report.add_argument("--workspace", type=Path)

    confirm = subparsers.add_parser(
        "confirm-release", help="take responsibility for an asset whose final approval was made by the AI judge"
    )
    confirm.add_argument("run_id")
    confirm.add_argument("--by", required=True, help="your name, recorded with the confirmation")
    confirm.add_argument("--comment", default="")
    confirm.add_argument("--workspace", type=Path)
    agreement = subparsers.add_parser(
        "judge-agreement", help="how often the AI judge's verdict matched the decisions people made, per stage"
    )
    agreement.add_argument("--workspace", type=Path)
    experiment = subparsers.add_parser(
        "experiment",
        help="run a corpus with the optimizer off and on, same prompts and settings, and compare the arms",
        description="Needs the live local stack. Writes results.json and a blinded preference.html for a person to judge.",
    )
    experiment.add_argument("--corpus", type=Path, help="golden corpus JSON (default: the bundled static-props corpus)")
    experiment.add_argument("--cases", help="comma-separated case ids (default: all)")
    experiment.add_argument("--profile", default="simple")
    experiment.add_argument("--autonomy", type=int, choices=(1, 2, 3), default=3)
    experiment.add_argument("--max-run-minutes", type=float, help="pipeline-time budget per run, in minutes")
    experiment.add_argument("--repeat", type=int, default=1)
    experiment.add_argument("--out", type=Path, required=True)
    experiment.add_argument("--workspace", type=Path)
    scoring = subparsers.add_parser("score-preferences", help="join a filled-in preference vote file with its key")
    scoring.add_argument("--key", type=Path, required=True)
    scoring.add_argument("--votes", type=Path, required=True)
    timing = subparsers.add_parser("profile", help="where a run's time went: per stage, step, model call and render")
    timing.add_argument("run_id", nargs="+", help="one run, or several to compare with --csv")
    timing.add_argument("--workspace", type=Path)
    timing.add_argument("--json", action="store_true", help="print the full report as JSON")
    timing.add_argument("--csv", type=Path, help="write one row per run and step here")
    bench = subparsers.add_parser("judge-bench", help="score judge strategies and models on labelled cases")
    bench.add_argument("--cases", type=Path, action="append", required=True, help="folder with cases.json; repeatable")
    bench.add_argument("--out", type=Path, required=True)
    bench.add_argument("--set", dest="subset", choices=["smoke", "full"], default="smoke")
    bench.add_argument("--strategy", default="checklist", help="comma list of checklist, checklist_think, holistic, holistic_matched, measured")
    bench.add_argument("--model", default="qwen3.5:9b", help="comma list of reviewer models")
    bench.add_argument("--url", default="http://127.0.0.1:11434/v1", help="OpenAI-compatible reviewer endpoint")
    bench.add_argument("--spec", type=Path, help="asset spec JSON for the holistic strategy")
    bench.add_argument("--blender", help="Blender executable (default: the configured worker)")
    bench.add_argument("--resume", action="store_true", help="resume completed cases when inputs and options match")
    campaign = subparsers.add_parser(
        "campaign",
        help="run a plan of cases and arms on the live stack into one results folder (results.csv, summary.md)",
        description="One GPU job at a time. Rerun with the same --out to resume; finished runs are not repeated.",
    )
    campaign.add_argument("--plan", required=True,
                          help="a plan TOML, or a bundled one: stool-speed, static-props, optimizer-ab")
    campaign.add_argument("--out", type=Path, required=True,
                          help="results root; a new <date>-<revision> folder is made unless --resume")
    campaign.add_argument("--resume", action="store_true", help="--out is an existing campaign folder to continue")
    campaign.add_argument("--cases", help="comma-separated case ids (default: all in the plan)")
    campaign.add_argument("--repeat", type=int, help="override the plan's repeat count")
    register = subparsers.add_parser(
        "register-model",
        help="vouch for a model file Studio cannot verify itself, so the surface stage (D8) may use it",
        description="D8 records exactly which weights painted a surface. Studio records catalog models by itself when the "
        "file's SHA-256 matches; register any other checkpoint or ControlNet here, under your name.",
    )
    register.add_argument("--file", type=Path, required=True, help="the model file ComfyUI loads")
    register.add_argument("--by", required=True, help="your name, recorded with the file's hash")
    register.add_argument("--workspace", type=Path)
    _add_mcp(subparsers)


def _add_mcp(subparsers: argparse._SubParsersAction) -> None:
    mcp = subparsers.add_parser(
        "mcp",
        help="serve Text2Model Forge to an AI agent over the Model Context Protocol (stdio)",
        description="Add to an MCP client, e.g. Claude Desktop or Claude Code: command 'text2model-forge', args ['mcp', '--workspace', '<dir>'].",
    )
    mcp.add_argument("--workspace", type=Path, help="workspace root (default: from config.local.toml)")


def _workspace(args: argparse.Namespace) -> Path:
    config = load_local_config()
    workspace = args.workspace or (Path(config.workspace_root) if config else None)
    if workspace is None:
        raise SystemExit("--workspace is required when config.local.toml is missing")
    return Path(workspace)


def run_command(args: argparse.Namespace) -> int:
    if args.command == "mcp":
        from .mcp_server import serve

        return serve(_workspace(args))
    if args.command == "campaign":
        import time

        from .campaign import bundled_plan, load_plan, revision_label, run_campaign

        plan_path = Path(args.plan)
        plan = load_plan(plan_path if plan_path.is_file() else bundled_plan(args.plan))
        if args.repeat:
            plan = plan.model_copy(update={"repeat": args.repeat})
        root = args.out if args.resume else args.out / f"{plan.name}-{time.strftime('%Y%m%d-%H%M%S')}-{revision_label()}"
        rows = run_campaign(
            plan, root, coordinator_factory=StudioCoordinator,
            cases=[item.strip() for item in args.cases.split(",") if item.strip()] if args.cases else None,
            progress=lambda line: print(line, flush=True),
        )
        print((root / "summary.md").read_text(encoding="utf-8"))
        print(f"results: {root}")
        return 0 if rows and all(row["state"] == "completed" for row in rows) else 1
    if args.command == "register-model":
        from .model_registry import register_by_person, registry_path

        entry = register_by_person(_workspace(args), args.file, args.by)
        print(f"{entry['filename']}: sha256 {entry['installed_sha256']} registered by {entry['reviewed_by']} "
              f"in {registry_path(_workspace(args))}")
        return 0
    if args.command == "judge-bench":
        from .judge_bench import blender_command_for, default_blender_command, format_summary, run_bench

        summary = run_bench(
            case_folders=args.cases, out=args.out, subset=args.subset, url=args.url, spec_path=args.spec,
            strategies=[item.strip() for item in args.strategy.split(",") if item.strip()],
            models=[item.strip() for item in args.model.split(",") if item.strip()],
            resume=args.resume,
            blender_command=blender_command_for(args.blender) if args.blender else default_blender_command(),
            progress=lambda text: print(text, flush=True),
        )
        print(format_summary(summary))
        return 0
    store = StudioStore(_workspace(args))
    if args.command == "profile":
        from .run_profile import compare_csv, format_profile, profile_run

        reports = [profile_run(store.run_root(run_id)) for run_id in args.run_id]
        if args.json:
            print(json.dumps(reports, indent=2))
        else:
            print("\n\n".join(format_profile(report) for report in reports))
        if args.csv:
            compare_csv(reports, args.csv)
        return 0
    if args.command == "score-preferences":
        from .experiment import score_preferences

        key = json.loads(args.key.read_text(encoding="utf-8"))
        votes = json.loads(args.votes.read_text(encoding="utf-8"))
        print(json.dumps(score_preferences(key, votes), indent=2))
        return 0
    if args.command == "experiment":
        from .experiment import build_preference_sheet, run_experiment
        from .golden import load_corpus
        from .paths import resource_root

        corpus = load_corpus(args.corpus or (resource_root() / "golden" / "static-props.json"))
        coordinator = StudioCoordinator(store)
        args.out.mkdir(parents=True, exist_ok=True)
        prefix = f"exp-{uuid.uuid4().hex[:10]}"

        def save_record(record: dict) -> None:
            with (args.out / "results.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record) + "\n")
                stream.flush()

        try:
            result = run_experiment(
                corpus=corpus, store=store, coordinator=coordinator,
                case_ids=[item.strip() for item in (args.cases or "").split(",") if item.strip()] or None,
                profile=args.profile, autonomy=args.autonomy, max_run_minutes=args.max_run_minutes, repeat=args.repeat,
                prefix=prefix, on_record=save_record,
                on_progress=lambda text: print(text, file=sys.stderr, flush=True),
            )
        finally:
            coordinator.close()
        (args.out / "results.json").write_text(result.to_json(), encoding="utf-8")
        build_preference_sheet(result.records, store, args.out)
        print(json.dumps(result.comparison, indent=2))
        return 0
    if args.command == "judge-agreement":
        from .agreement import agreement_report

        print(json.dumps(agreement_report(store.list()), indent=2))
        return 0
    if args.command == "export":
        if args.verify:
            problems = verify_bundle(args.out)
            print(json.dumps({"intact": not problems, "problems": problems}, indent=2))
            return 0 if not problems else 1
        try:
            manifest = export_bundle(store, args.run_id, args.out)
        except NothingToExport as exc:
            print(str(exc), file=sys.stderr)
            return 1
        print(json.dumps({"bundle": str(args.out), "model": manifest["model"], "approval": manifest["approval"]}, indent=2))
        return 0
    if args.command == "report":
        path = write_run_report(store.load(args.run_id), args.out)
        print(path)
        return 0
    if args.command == "confirm-release":
        run = store.confirm_release(args.run_id, args.by, args.comment)
        print(f"{run.run_id}: release confirmed by {run.release_confirmed_by}")
        return 0

    # make
    brief = args.brief
    if args.resume and args.motion_program:
        raise ValueError("resume uses the original authored motion program")
    if args.image and not brief and not args.resume:
        brief = DEFAULT_IMAGE_BRIEF
    overrides = None
    if not args.resume:
        authored_program = None
        if args.motion_program:
            from .asset_language.syntax import read

            authored_program = read(args.motion_program)
            authored_program.require_unscored("studio")
            if not authored_program.phases:
                raise ValueError("motion program requires at least one phase")
            if not brief:
                brief = authored_program.brief
        animate = [item.strip() for item in (args.animate or "").split(",") if item.strip()] or None
        if animate:
            _warn_if_no_donor_motion()
        overrides = build_overrides(
            profile=args.profile,
            autonomy=args.autonomy,
            optimizer=False if args.no_optimizer else None,
            animate=animate,
            motions=args.motion,
            geometry=args.geometry,
            rig=args.rig,
            motion_model=str(args.motion_model.resolve()) if args.motion_model else None,
            sprites=bool(args.sprites),
            intended_use=args.intended_use,
            must_have=args.must_have,
            extra={"budgets": {"max_run_minutes": args.max_minutes}} if args.max_minutes else None,
        )
        if authored_program:
            overrides["authored_program"] = authored_program.model_dump(mode="json")
    coordinator = StudioCoordinator(store)
    try:
        from .settings import resolve_settings
        auto_separate = (args.props == "auto" and not args.image and not args.resume
                         and resolve_settings(profile=args.profile).get("stages.D1.separate_equipment") is True)
        if (args.props == "apart" or auto_separate) and not args.resume and brief and len(brief.strip()) >= 20:
            if missing := coordinator.missing_services(overrides):
                raise ValueError("Local services unavailable. " + " ".join(item["remedy"] for item in missing))
            overrides = _with_props_apart(store, coordinator, brief, args, overrides)
        result = make_asset(
            store=store,
            coordinator=coordinator,
            description=brief,
            run_id=args.resume or args.run_id,
            resume=bool(args.resume),
            max_run_minutes=args.max_minutes if args.resume else None,
            overrides=overrides,
            image=args.image,
            out=args.out,
            interactive=False if args.no_prompt else None,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_SETUP
    finally:
        coordinator.close()
    print(result.message, file=sys.stderr if result.exit_code != EXIT_OK else sys.stdout)
    if result.glb is not None:
        print(result.glb)
    return result.exit_code


def _prop_backend(args) -> str | None:
    """A body-specific override must never select the worker for a thin prop."""
    from .settings import resolve_settings

    return args.prop_geometry or resolve_settings(profile=args.profile).get("stages.D2.prop_backend") or None


def _with_props_apart(store: StudioStore, coordinator: StudioCoordinator, brief: str, args, overrides: dict) -> dict:
    """``--props apart``: compile the brief, make each weapon and shield on its own (a static make each), and give the
    character's run the list (D9 ``props``) and an empty-handed concept (D1 ``equipment = apart``)."""
    from .studio_models import new_studio_run

    args.run_id = args.run_id or new_run_id()
    probe = new_studio_run(args.run_id, brief, overrides)
    separate = _prop_backend(args)
    full_spec = coordinator.prepare_assembly(probe, args.image)
    if args.props == "auto":
        from .articulation.sides import PROP_BONES
        carried = [e for e in full_spec.equipment if e.category in {"weapon", "shield"}]
        if (full_spec.behavior != "deformable_animated" or full_spec.anatomy_family not in {"humanoid", "short_biped"}
                or not carried or any(not e.rigid or (e.category, e.side) not in PROP_BONES for e in carried)):
            return overrides

    def make_prop(prop_id: str, prop_brief: str):
        # Props use the machine's default generator, whatever the character uses: TRELLIS.2's post-processing of a thin
        # longsword ran 8 minutes and 24 GB of system memory before it was stopped (19 December).
        prop_overrides = build_overrides(profile=args.profile, autonomy=args.autonomy, optimizer=None, animate=None,
                                         intended_use=args.intended_use, must_have=None, geometry=separate,
                                         extra={"budgets": {"max_run_minutes": 12}, "delivery_mode": "static"})
        target = prop_folder(args.out, store.workspace, prop_id)
        made = make_asset(store=store, coordinator=coordinator, description=prop_brief, run_id=prop_id,
                          overrides=prop_overrides, out=target, interactive=False)
        return made.glb if made.exit_code == EXIT_OK else None

    props = make_props_apart(lambda _: full_spec, make_prop, brief, args.run_id, tell=lambda text: print(text, file=sys.stderr))
    parameters = {stage: dict(values) for stage, values in (overrides.get("stage_parameters") or {}).items()}
    parameters["D1"] = {**parameters.get("D1", {}), "equipment": "apart"}
    parameters["D9"] = {**parameters.get("D9", {}), "props": json.dumps(props)}
    return {**overrides, "stage_parameters": parameters}

