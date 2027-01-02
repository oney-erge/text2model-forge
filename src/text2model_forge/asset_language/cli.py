"""Experimental Forge authoring commands. These commands cannot create or approve Studio runs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


from .packing import KITS


def _reference_options(parser):
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--source", type=Path, help="static GLB, requires --image")
    inputs.add_argument("--studio-run", type=Path, help="read a verified local D1 and D2 pair")
    inputs.add_argument("--reconstruction", type=Path, help="use a program reconstruct directory with its own image and landmarks")
    parser.add_argument("--iteration", type=int, help="D2 iteration in the Studio run")
    parser.add_argument("--image", type=Path, help="isolated front RGBA construction image")
    parser.add_argument("--back-image", type=Path, help="registered rear RGBA reference")
    parser.add_argument("--right-image", type=Path, help="registered +X profile, nose points left")
    parser.add_argument("--left-image", type=Path, help="registered -X profile, nose points right")
    parser.add_argument("--fit-views", choices=("reference", "generated"),
                        help="fit the body to the supplied cutouts, marking their origin")
    parser.add_argument("--face-detail", action="store_true", help="recover measured facial detail from the front")
    parser.add_argument("--blend-seams", action="store_true", help="balance material continuity across UV boundaries")
    parser.add_argument("--refine", choices=("front", "back", "both"),
                        help="try a bounded detail pass on a native Y-up, +Z-front material")
    parser.add_argument("--front-axis", help="default +z for native, +x for TripoSR")
    parser.add_argument("--up-axis", help="default +y for native, +z for TripoSR")
    parser.add_argument("--out", type=Path, required=True)


def _reference_source(args, program=None):
    if args.reconstruction:
        from .local_reconstruction import read_reconstruction

        if args.image or args.landmarks or args.iteration is not None:
            raise ValueError("--reconstruction uses its own image, landmarks and geometry")
        return read_reconstruction(args.reconstruction, program)
    if args.studio_run:
        from .local_construction import cached_studio_source

        if args.image:
            raise ValueError("Studio replay uses its own verified image")
        evidence = cached_studio_source(args.studio_run, iteration=args.iteration)
        return Path(evidence["source_path"]).read_bytes(), Path(evidence["image_path"]), args.landmarks, evidence
    if args.iteration is not None or not args.image:
        raise ValueError("--source needs --image and cannot use --iteration")
    return args.source.read_bytes(), args.image, args.landmarks, None


def register(subparsers) -> None:
    group = subparsers.add_parser("program", help="author, inspect and preview experimental .forge programs")
    verbs = group.add_subparsers(dest="verb", required=True)
    anatomy = verbs.add_parser("anatomy", help="calibrate and compile a bounded joint performance")
    anatomy.add_argument("program", type=Path)
    source = anatomy.add_mutually_exclusive_group()
    source.add_argument("--observations", type=Path, help="named 3D, MediaPipe or OpenPose landmark frames")
    source.add_argument("--skin", type=Path, help="neutral skinned GLB with matching named bones")
    hand = verbs.add_parser("landmark-hand", help="draft an editable hand from 21 metric landmarks")
    hand.add_argument("observations", type=Path)
    hand.add_argument("--out", type=Path, required=True, help="new .forge source")
    anatomy.add_argument("--fps", type=int, default=60)
    anatomy.add_argument("--out", type=Path, required=True, help="new evidence directory")
    audit = verbs.add_parser("audit-dof", help="check a Forge clip against its actual local joint limits")
    audit.add_argument("rig", type=Path)
    audit.add_argument("clip", type=Path)
    figure = verbs.add_parser("audit-figure", help="name every moment in which a figure's weapon, arm, foot or skin is where it cannot be")
    figure.add_argument("figure", type=Path, help="GLB with a skin, clips, and what it holds hanging under its hands")
    figure.add_argument("--both", nargs="*", default=[], metavar="CLIP", help="clips in which two hands hold the first thing")
    figure.add_argument("--from-ground", nargs="*", default=[], metavar="CLIP", help="clips that begin under the ground")
    figure.add_argument("--flies", nargs="*", default=[], metavar="CLIP", help="clips in which no foot has to stand")
    figure.add_argument("--lets-go", nargs="*", default=[], metavar="CLIP", help="clips in which a weapon leaves the hand")
    figure.add_argument("--frames", type=int, default=12, help="moments looked at in each clip")
    handling = verbs.add_parser("handle", help="apply a timed grasp and rigid-body release to a fitted performance")
    handling.add_argument("score", type=Path)
    handling.add_argument("--build", type=Path, required=True)
    handling.add_argument("--out", type=Path, required=True)
    perform = verbs.add_parser("perform", help="compile a continuous performance from directions or a Forge score")
    perform.add_argument("request", type=Path, help="UTF-8 directions or a performance 1 file")
    perform.add_argument("--build", type=Path, help="a reference build with a verified rigid mount")
    perform.add_argument("--actor", type=Path, help="original actor declaration with optional simulated cape")
    perform.add_argument("--prepare", type=Path, help="write a neutral binding program from the actor declaration")
    perform.add_argument("--handling", type=Path, help="finger and release score")
    perform.add_argument("--out", type=Path, help="fresh directory for the new take")
    perform.add_argument("--check", action="store_true", help="expand and validate without loading any assets")
    perform.add_argument("--propose", action="store_true", help="with --check only, draft a score using the configured loopback model")
    perform.add_argument("--cpu-gguf", type=Path, help="with --check --propose, run local GGUF weights on CPU")
    perform.add_argument("--llama-server", type=Path, help="path to llama.cpp llama-server for --cpu-gguf")
    cast = verbs.add_parser("cast", help="compile one score for a cast and check recorded takes")
    cast.add_argument("script", type=Path)
    cast.add_argument("--score", type=Path, required=True)
    cast.add_argument("--out", type=Path, required=True)
    cast.add_argument("--take", action="append", nargs=4, default=[],
                      metavar=("ACTOR", "BUILD", "REVIEW", "UNITY"))
    retarget = verbs.add_parser("retarget", help="transfer a weapon score to a different humanoid program")
    retarget.add_argument("score", type=Path, help="source program with a motion declaration")
    retarget.add_argument("target", type=Path, help="target actor with compatible held weapon")
    retarget.add_argument("--out", type=Path, required=True, help="new editable .forge file")
    transfer = verbs.add_parser("transfer", help="append a calculated winged performance to a verified skinned GLB")
    transfer.add_argument("program", type=Path)
    transfer.add_argument("--source", type=Path, required=True)
    transfer.add_argument("--rig", type=Path, help="optional aligned rig specification; otherwise infer named roles from GLB")
    transfer.add_argument("--out", type=Path, required=True)
    append = verbs.add_parser("append-motion", help="attach a verified-clock motion to an aligned existing skin")
    append.add_argument("program", type=Path)
    append.add_argument("--source", type=Path, required=True)
    append.add_argument("--rig", type=Path, required=True)
    append.add_argument("--motion", type=Path, required=True, help="MotionClip NPZ")
    append.add_argument("--out", type=Path, required=True)
    construct = verbs.add_parser("construct", help="prepare one unarmed body image with local Z-Image Turbo")
    construct.add_argument("program", type=Path)
    construct.add_argument("--seed", type=int, default=42)
    construct.add_argument("--comfy-url", help="numeric loopback ComfyUI endpoint, default from local settings")
    construct.add_argument("--dry-run", action="store_true", help="write the local request without submitting it")
    construct.add_argument("--out", type=Path, required=True)
    carve = verbs.add_parser("sculpt", help="draw and model the sculpted parts of a program with local models")
    carve.add_argument("program", type=Path)
    carve.add_argument("--part", action="append", help="only this part, repeatable")
    carve.add_argument("--stop-after", choices=("drawing", "geometry"), default="geometry")
    carve.add_argument("--tries", type=int, default=0, metavar="N", help="only draw N seeds from the program's up, to pick one")
    carve.add_argument("--review", action="store_true", help="ask the local vision model about every drawing and draw refused ones again")
    carve.add_argument("--comfy-url", help="numeric loopback ComfyUI endpoint, default from local settings")
    carve.add_argument("--dry-run", action="store_true", help="show the prompts and settings without using the GPU")
    carve.add_argument("--out", type=Path, required=True, help="folder that caches one subfolder per part")
    draw = verbs.add_parser("sprites", help="render a program's camera and sheet lines to directional game sprites")
    draw.add_argument("program", type=Path)
    kit = draw.add_mutually_exclusive_group()
    for name in KITS:
        kit.add_argument(f"--{name}", action="store_true", help=f"compile with the {name} kit first, as preview does. The program's kit line if omitted")
    draw.add_argument("--art", type=Path, help="sculpted parts from program sculpt")
    draw.add_argument("--blender", type=Path, help="Blender executable, default from the configured worker")
    draw.add_argument("--only", action="append", default=[], metavar="SHEET", help="render just this sheet for a quick look; repeat for more")
    draw.add_argument("--out", type=Path, required=True, help="folder for the model, frames, sheets and sprites.json")
    light = verbs.add_parser("model", help="make the light models of a program's model line: few triangles, baked pictures, several levels, a clip for each action")
    light.add_argument("program", type=Path)
    light.add_argument("--art", type=Path, help="sculpted and scanned parts from program sculpt")
    light.add_argument("--blender", type=Path, help="Blender executable, default from the configured worker")
    light.add_argument("--out", type=Path, required=True, help="folder for the models, model.json and compare.png")
    seek = verbs.add_parser("find", help="look for free scans of real things for the scan line")
    seek.add_argument("use", choices=("surface", "object", "sky", "land"))
    seek.add_argument("words", nargs="+", help="what it should be, such as: mossy rock. For land the name of a place")
    seek.add_argument("--limit", type=int, default=12)
    match = verbs.add_parser("compare", help="put finished sprite sets side by side at one scale and name the ones that do not match")
    match.add_argument("sprites", type=Path, nargs="+", help="output folders of program sprites")
    match.add_argument("--out", type=Path, required=True, help="folder for compare.png and compare.json")
    from .program import FACING

    compare_files = verbs.add_parser("audit-sprites", help="compare saved sprite models and images with a delivery without rebuilding")
    compare_files.add_argument("source", type=Path)
    compare_files.add_argument("--work", type=Path, required=True)
    compare_files.add_argument("--out", type=Path, required=True)
    compare_files.add_argument("--only", action="append", metavar="NAME")
    compare_files.add_argument("--grips", action="store_true", help="measure held objects on sculpted figures")

    compare_files.add_argument("--production", type=Path, help="compare against the same resolved build profile")
    compare_files.add_argument("--contacts", type=Path, help="new directory for contact previews from saved work")
    compare_files.add_argument("--direction", action="append", choices=tuple(FACING), help="preview direction, repeat in play order")
    compare_files.add_argument("--body-pixels", type=int, default=76, help="nominal body height in contact previews")

    whole = verbs.add_parser("build", help="draw, model, render and finish a program or a pack of programs, and deliver the files a game loads")
    whole.add_argument("source", type=Path, help="a program, or a pack file that lists programs and where their work goes")
    whole.add_argument("--production", type=Path, help="versioned targets, asset overrides and illustrations")
    whole.add_argument("--cache", type=Path, help="optional trusted shared artifact directory")
    revisions = verbs.add_parser("history", help="list saved asset or illustration revisions")
    revisions.add_argument("name")
    revisions.add_argument("--work", type=Path, required=True)
    earlier = verbs.add_parser("restore", help="recover a saved production revision into a new review folder")
    earlier.add_argument("revision")
    earlier.add_argument("--work", required=True, type=Path)
    earlier.add_argument("--out", required=True, type=Path)
    whole.add_argument("--work", type=Path, required=True, help="folder that keeps drawings, models and sheets between builds")
    whole.add_argument("--out", type=Path, required=True, help="folder of the game that the finished files go into")
    whole.add_argument("--only", action="append", default=[], metavar="NAME", help="just this program of the pack; repeat for more")
    whole.add_argument("--blender", type=Path, help="Blender executable, default from the configured worker")
    whole.add_argument("--comfy-url", help="numeric loopback ComfyUI endpoint, default from local settings")
    whole.add_argument("--dry-run", action="store_true", help="say what every program delivers and where, without making it")
    whole.add_argument("--stop-after", choices=("drawings", "models", "files"), default="files",
                       help="drawings: only draw, and show every drawing large with all its words in the folder look; "
                            "models: draw and model, for all programs together; a later build does the rest and delivers it")
    whole.add_argument("--kept", action="store_true",
                       help="take every drawing and model as it lies in the work folder and make only what follows from them; a program that lacks one is refused")
    panes = verbs.add_parser("frames", help="cut the interface frames of a program out of its drawn materials")
    panes.add_argument("program", type=Path)
    panes.add_argument("--art", type=Path, required=True, help="drawings from program sculpt")
    panes.add_argument("--out", type=Path, required=True, help="folder for the pictures and frames.json")
    camera = verbs.add_parser("propose-view", help="generate an extra view with local Qwen Image Edit")
    camera.add_argument("construction", type=Path)
    camera.add_argument("--view", choices=("right", "left", "back"), required=True)
    camera.add_argument("--seed", type=int, default=42)
    camera.add_argument("--steps", type=int, default=25)
    camera.add_argument("--comfy-url", required=True, help="numeric loopback ComfyUI endpoint")
    camera.add_argument("--dry-run", action="store_true")
    camera.add_argument("--out", type=Path, required=True)
    pose = verbs.add_parser("inspect-pose", help="screen a front humanoid cutout on CPU before reconstruction")
    pose.add_argument("construction", type=Path, help="program construct output directory")
    pose.add_argument("--landmarks", type=Path, required=True, help="pose_landmarks.py receipt for construction.png")
    pose.add_argument("--program", type=Path, help="check program revision and protected eyes")
    pose.add_argument("--landmarks-sha256", help="pin the exact landmark file from a previous inspection")
    pose.add_argument("--out", type=Path, help="also write the report to a new JSON file")
    mesh = verbs.add_parser("reconstruct", help="validate a local construction and run the configured TRELLIS.2 worker")
    mesh.add_argument("program", type=Path)
    mesh.add_argument("--construction", type=Path, required=True)
    mesh.add_argument("--landmarks", type=Path, required=True)
    mesh.add_argument("--pipeline-type", choices=("512", "1024", "1024_cascade", "1536_cascade"), required=True)
    mesh.add_argument("--faces", type=int, required=True)
    mesh.add_argument("--texture-size", type=int, required=True)
    mesh.add_argument("--cap-gib", type=float, required=True, help="PyTorch allocator limit, not a system-wide limit")
    mesh.add_argument("--reserve-gib", type=float, required=True, help="VRAM headroom, subject to local safety policy")
    mesh.add_argument("--dry-run", action="store_true")
    mesh.add_argument("--out", type=Path, required=True)
    audit = verbs.add_parser("inspect-reference", help="compare actual GLB views before rigging on CPU")
    _reference_options(audit)
    audit.add_argument("--projected", type=Path, help="compare a painted Y-up static export as well")
    audit.add_argument("--landmarks", type=Path, help="pose_landmarks.py receipt from this image")
    playback = verbs.add_parser("review-build", help="check the exported GLB and render a CPU Blender review board")
    playback.add_argument("build", type=Path, help="completed build-reference output folder")
    playback.add_argument("--blender", type=Path)
    playback.add_argument("--dense", action="store_true", help="remeasure the exported skin in Blender at 240 Hz")
    playback.add_argument("--out", type=Path, required=True)
    projection = verbs.add_parser("project-reference", help="normalize native PBR or project a vertex-color draft")
    projection.add_argument("source", type=Path)
    projection.add_argument("image", type=Path)
    projection.add_argument("--front-axis")
    projection.add_argument("--up-axis")
    projection.add_argument("--height", type=float, default=1.8)
    projection.add_argument("--landmarks", type=Path, help="named pixel coordinates from the reference image")
    projection.add_argument("--atlas", type=int, choices=(512,1024,2048,4096), help="bake one UV atlas with xatlas installed")
    projection.add_argument("--before", type=Path)
    projection.add_argument("--after", type=Path)
    projection.add_argument("--out", type=Path, required=True)
    fit = verbs.add_parser("fit-pose", help="fit an aligned humanoid rig from registered 2D and 3D pose landmarks")
    fit.add_argument("source", type=Path)
    fit.add_argument("image", type=Path)
    fit.add_argument("landmarks", type=Path, help="JSON with pose and pose_world landmark arrays")
    fit.add_argument("--out", type=Path, required=True)
    skin = verbs.add_parser("bind-skin", help="bind an existing static GLB to a fitted aligned rig")
    skin.add_argument("source", type=Path)
    skin.add_argument("rig", type=Path)
    skin.add_argument("--method", choices=("volume", "proximity"), default="volume")
    skin.add_argument("--out", type=Path, required=True)
    attach = verbs.add_parser("attach-prop", help="attach a normalized rigid donor to an authored joint socket")
    attach.add_argument("program", type=Path)
    attach.add_argument("--source", type=Path, required=True)
    attach.add_argument("--donor", type=Path, required=True)
    attach.add_argument("--part", required=True)
    attach.add_argument("--offset", nargs=3, type=float, default=(0., 0., 0.))
    attach.add_argument("--scale", type=float, default=1.)
    attach.add_argument("--upright-phase", help="optimize the prop's shaft direction during a named phase")
    attach.add_argument("--rig", type=Path)
    attach.add_argument("--motion", type=Path)
    attach.add_argument("--out", type=Path, required=True)
    rigid = verbs.add_parser("rigid-prop", help="build a parameterized static rigid prop with a grip origin")
    from .program import SHAPE_PROFILE
    rigid.add_argument("kind", choices=tuple(SHAPE_PROFILE))
    rigid.add_argument("--length", type=float, required=True)
    rigid.add_argument("--out", type=Path, required=True)
    cape = verbs.add_parser("bake-cape", help="simulate and bake a separate cloth cape onto an authored animation")
    cape.add_argument("program", type=Path)
    cape.add_argument("--source", type=Path, required=True)
    cape.add_argument("--rig", type=Path, required=True)
    cape.add_argument("--motion", type=Path, required=True)
    cape.add_argument("--part", required=True)
    cape.add_argument("--surface-collision", action="store_true")
    cape.add_argument("--out", type=Path, required=True)
    strain = verbs.add_parser("correct-strain", help="bake measured pose-specific skin corrections")
    strain.add_argument("program", type=Path)
    strain.add_argument("--source", type=Path, required=True)
    strain.add_argument("--rig", type=Path, required=True)
    strain.add_argument("--motion", type=Path, required=True)
    strain.add_argument("--out", type=Path, required=True)
    curves = verbs.add_parser("curves", help="inspect physical targets or solve for a cruise distance or flap count")
    curves.add_argument("program", type=Path)
    curves.add_argument("--samples", type=int, default=9)
    curves.add_argument("--total", nargs=4, metavar=("PHASE", "PART", "CHANNEL", "TOTAL"))
    curves.add_argument("--emit", type=Path, help="save editable source in a new file")
    score = verbs.add_parser("score-motion", help="expand beats, rehearse edits or measure a GLB against a score")
    score.add_argument("program", type=Path)
    evidence = score.add_mutually_exclusive_group()
    evidence.add_argument("--against", type=Path, help="read the actual hand and weapon from this GLB")
    evidence.add_argument("--rehearse", type=Path, help="reuse a scored build's base pose for rapid beat edits")
    score.add_argument("--emit", type=Path, help="write the complete editable beat lines into a new file")
    fit = score.add_mutually_exclusive_group()
    fit.add_argument("--sweep", nargs="+", metavar="ARG",
                     help="rank PHASE CHANNEL FRACTION[,FRACTION] VALUE [VALUE ...] on the cached arm")
    fit.add_argument("--fit-pitch", nargs=3, metavar=("PHASE", "BEAT", "DEGREES"),
                       help="rehearse a one-number edit to reach an elevation above horizontal")
    rigged = verbs.add_parser("build-rigged", help="apply a performance to a skinned humanoid GLB")
    rigged.add_argument("program", type=Path)
    rigged.add_argument("--source", type=Path, required=True)
    rigged.add_argument("--cast", type=Path, help="check this cast's hand and blade limits before baking")
    rigged.add_argument("--out", type=Path, required=True)
    rigged.add_argument("--stop-after", choices=("fit", "skin", "motion", "full"), default="full")
    reference = verbs.add_parser("build-reference", help="build a measured humanoid from a construction image and its reconstruction")
    reference.add_argument("program", type=Path)
    reference.add_argument("--cast", type=Path, help="check this cast's hand and blade limits before baking")
    _reference_options(reference)
    reference.add_argument("--landmarks", type=Path, help="required unless --reconstruction supplies the observations")
    reference.add_argument("--stop-after", choices=("fit", "skin", "hands", "motion", "full"), default="full")
    reference.add_argument("--reuse-skin", type=Path, help="reuse matching bind weights from a previous build directory")
    reference.add_argument("--height", type=float, default=1.8)
    reference.add_argument("--weights", choices=("volume", "volume-smooth", "volume-taper", "volume-local",
                                                 "volume-layers", "proximity"), default="volume-taper")
    reference.add_argument("--skin-smoothing-iterations", type=int, help="surface weight diffusion iterations, from 1 to 512")
    reference.add_argument("--plant-walk", action=argparse.BooleanOptionalAction, default=True,
                           help="solve observed skinned sole contacts during walks")
    reference.add_argument("--floor-subsamples", type=int, choices=(1, 2, 4), default=2)
    reference.add_argument("--cape-surface-collision", action=argparse.BooleanOptionalAction, default=True)
    strain_mode = reference.add_mutually_exclusive_group()
    strain_mode.add_argument("--correct-strain", action="store_true")
    strain_mode.add_argument("--auto-strain", dest="correct_strain", action="store_const", const="needed",
                             help="measure the original skin first and solve correctives only if it exceeds the limit")
    reference.add_argument("--fit-fingers", action="store_true", help="fit hands for a closed grip or a later program handle score")
    reference.add_argument("--review-blender", type=Path,
                           help="review all actions in this Blender executable after the full build")
    reference.add_argument("--workspace", type=Path)
    reference.add_argument("--id")
    clips = verbs.add_parser("clips", help="append separate callable phases to an authored animation")
    clips.add_argument("program", type=Path)
    clips.add_argument("--source", type=Path, required=True)
    clips.add_argument("--clip", required=True)
    clips.add_argument("--root")
    clips.add_argument("--horizontal-axes", choices=("xz", "xy"), default="xz")
    clips.add_argument("--in-place", action="store_true")
    clips.add_argument("--out", type=Path, required=True)
    project = verbs.add_parser("project", help="store editable previews and revision history in a Studio workspace")
    project.add_argument("--workspace", type=Path, required=True)
    project.add_argument("--id", required=True)
    operations = project.add_subparsers(dest="operation", required=True)
    create = operations.add_parser("create")
    create.add_argument("program", type=Path)
    create.add_argument("--backend", choices=("blockout", "armour", "flight"), default="blockout")
    create.add_argument("--studio-run", help="retain the full D0 specification from a matching Studio run")
    imported = operations.add_parser("import")
    imported.add_argument("program", type=Path)
    imported.add_argument("source", type=Path)
    imported.add_argument("binding", type=Path)
    automatic = operations.add_parser("import-auto", help="discover editable parts and intervals on an existing GLB")
    automatic.add_argument("program", type=Path)
    automatic.add_argument("source", type=Path)
    automatic.add_argument("--studio-run", help="retain D0 and verify the GLB is a D9/D10 artifact of this run")
    operations.add_parser("show")
    edit = operations.add_parser("edit")
    edit.add_argument("patch", type=Path)
    ask_project = operations.add_parser("ask")
    ask_project.add_argument("request")
    select = operations.add_parser("select")
    select.add_argument("revision")
    undo = operations.add_parser("undo")
    redo = operations.add_parser("redo")
    export = operations.add_parser("export")
    export.add_argument("--out", type=Path, required=True)
    speed = operations.add_parser("speed", help="optimize a bound walking interval against a target speed")
    speed.add_argument("target", type=float)
    speed.add_argument("--phase", help="phase ID if more than one interval is bound")
    repair = operations.add_parser("repair-color", help="ask the local vision model to repair an identified material color")
    repair.add_argument("part")
    repair.add_argument("color")
    repair.add_argument("--render", type=Path, required=True)
    repair.add_argument("--endpoint", help="optional loopback structured-model endpoint")
    repair.add_argument("--model")
    replace = operations.add_parser("replace", help="replace a bound rigid prop with a socket-ready donor asset")
    replace.add_argument("patch", type=Path)
    replace.add_argument("--part", required=True)
    replace.add_argument("--donor", type=Path, required=True)
    replace.add_argument("--donor-program", type=Path, required=True)
    for command in (edit, ask_project, select, undo, redo, export, speed, replace, repair):
        command.add_argument("--generation", type=int, required=True)
    copy = verbs.add_parser("attack", help="write a built-in attack as attack and key lines, to copy and change")
    copy.add_argument("name")
    verbs.add_parser("schema", help="show the program, agent, patch and binding schemas")
    source = verbs.add_parser("from-spec", help="import the body and rigid equipment from a complete D0 spec")
    source.add_argument("spec", type=Path)
    source.add_argument("--out", type=Path, required=True)
    draft = verbs.add_parser("draft", help="request an initial program from the configured local model")
    draft.add_argument("request")
    kit = draft.add_mutually_exclusive_group()
    kit.add_argument("--route", type=Path, help="plan a ground sequence on a skin or drake template")
    kit.add_argument("--blockout", action="store_true", help="request executable boxes and optional X hinges")
    kit.add_argument("--armour", action="store_true", help="draft a plate-armoured biped")
    draft.add_argument("--static", action="store_true", help="draft a box without joints or animation (implies --blockout)")
    draft.add_argument("--out", type=Path, required=True)
    for verb, description in (
        ("compile", "compile intent and optional bound rig"),
        ("edit", "preview one atomic patch"),
        ("ask", "ask the configured local model for a patch"),
        ("check", "compare a saved D7 director request"),
        ("preview", "render a joint program, static asset or hinged box"),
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
            kits.add_argument("--body", type=Path, help="ground route on a measured reference build")
            command.add_argument("--carry", action="store_true", help="keep the measured hand and rigid prop from --body")
            kits.add_argument("--flight", action="store_true", help="animate the experimental winged quadruped")
            kits.add_argument("--flight-base", type=Path, metavar="REST_GLB", help="reuse a referenced flight rest GLB")
            kits.add_argument("--armour", action="store_true", help="build with the armoured biped kit")
            command.add_argument("--art", type=Path, help="sculpted parts from program sculpt, in place of the kit's shapes")
            kits.add_argument("--diorama", action="store_true", help="build a still set: ground, road, forest, camp and gatehouse")
            kits.add_argument("--emblem", action="store_true", help="build one object for an icon, pickup or projectile")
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


def draft_program(request: str, backend: str = "generic", *, static: bool = False):
    from .armour_design import RULES, ArmourDesign
    from .blockout import BoxDesign, StaticBoxDesign, preview, static_request
    from .program import Draft, Program

    if static and backend != "blockout":
        raise ValueError("--static requires the blockout constructor")
    client, model = _model()

    if backend == "blockout" and (static or static_request(request)):
        response = StaticBoxDesign
        rules = (
            "Describe a static box in metres. Use box unless an explicit lid was requested. "
            "For a requested fixed lid choose hinged_box. Pick sensible sizes if omitted. "
            "Keep exact sRGB #rrggbb colors. Use unsupported for other shapes."
        )
    elif backend == "blockout":
        response = BoxDesign
        rules = (
            "Describe the requested static box or hinged box in metres. A chest with a lid is hinged_box. "
            "Pick sensible sizes if omitted. Give both colors in sRGB #rrggbb. Give the requested steps in "
            "order with seconds and original words. Use 1 second per action if duration is omitted. "
            "Use no steps for static. Use unsupported for other shapes."
        )
    elif backend == "armour":
        response = ArmourDesign
        rules = RULES
    else:
        from .controls import CHANNELS, backend as track_backend
        response = Draft
        rules = (
            "Draft a version 1 Forge asset. Use one skin or static root with parent and socket null. "
            "Every other part must have a parent ID and socket name. Use ordered phases with original words. "
            "Use null for unspecified box geometry. Never invent evidence. "
            "For a humanoid walking or a grounded dragon use gait on all walking phases. "
            "Set action walk, steps (4 to 32, even for dragon), stride and lift as fractions "
            "of leg length, swing as arm amplitude in degrees, turn in degrees left positive, "
            "lead auto. A pivot has zero stride. Allow at least .25 seconds per step and at most "
            "20 degrees per transfer after the first. Use null gait for flight sequences, "
            "other actions and other bodies. A turn requires a ground-only score without props."
        )
        target = "flight" if backend == "flight" else "reference"
        spec = {name: data for name, data in CHANNELS.items() if track_backend(name) == target}
        rules += (" Use tracks only for requested physical controls. Each has phase ID, part ID, channel, unit "
                  "and keys [[fraction,value],...] from 0 to 1. Use equal values for constant, zero endpoints "
                  "for zero and matching adjacent endpoints (otherwise zero) for match. For weapon controls "
                  "declare motion with the held part and auto profile. Supported channels " + json.dumps(spec))
    if backend == "flight":
        rules += (" The supported dragon constructor requires part body skin - - drake and "
                  "part wings skin body shoulders membrane, both with hex colors. "
                  "A walk alone is supported, or takeoff, fly, land with optional walks."
                  " All actions target body. Do not represent unimplemented actions by changing their words.")
    doc = client.request(
        model=model,
        response_model=response,
        messages=[
            {
                "role": "system",
                "content": rules,
            },
            {"role": "user", "content": request},
        ],
        temperature=0,
        max_tokens=4096,
    )
    doc = doc.program(request) if backend in ("blockout", "armour") else Program.model_validate(doc.model_dump())
    if backend == "blockout":
        preview(doc)
    return doc


def _kit(program, args):
    """Compile with the kit that the command names, or else the program."""
    from .packing import compiled

    return compiled(program, args.art, next((name for name in KITS if getattr(args, name)), None))


def _run(args):
    from .program import Patch, Program, Proposal, apply, compile_program
    from .runtime import BINDING, execute
    from .syntax import ask, parse_patch, read

    if args.verb == "landmark-hand":
        from .landmark_hand import hand_source

        source = hand_source(json.loads(args.observations.read_bytes()))
        with args.out.open("x", encoding="utf-8") as stream:
            stream.write(source)
        return {"source": str(args.out), "axis_source": "estimated from neutral landmarks"}
    if args.verb == "anatomy":
        from .anatomy_motion import build

        observations = json.loads(args.observations.read_bytes()) if args.observations else None
        return build(read(args.program), args.out, observations, args.fps,
                     skin=args.skin.read_bytes() if args.skin else None)
    if args.verb == "audit-dof":
        from ..articulation.contracts import ArticulationSpec
        from ..articulation.dof import audit_dof
        from ..articulation.motion import MotionClip
        report = audit_dof(ArticulationSpec.model_validate_json(args.rig.read_bytes()), MotionClip.load(args.clip))
        return {**report, "status": "unreviewed" if report["passed"] else "blocked"}

    if args.verb == "audit-figure":
        from .figure_audit import review

        return review(args.figure, both=args.both, from_ground=args.from_ground, flies=args.flies, lets_go=args.lets_go, frames=args.frames)

    if args.verb == "perform":
        from .performance import compile_performance, describe_performance
        text = args.request.read_text(encoding="utf-8-sig")
        if args.llama_server and not args.cpu_gguf:
            raise ValueError("--llama-server requires --cpu-gguf")
        if args.cpu_gguf and not args.propose:
            raise ValueError("--cpu-gguf requires --check --propose")
        if args.prepare:
            if args.check or args.actor or args.out or args.build or args.handling or args.propose:
                raise ValueError("use program perform ACTOR --prepare NEW_FILE alone")
            from .performance import binding_program
            from .syntax import expanded_source, parse
            neutral = binding_program(parse(text))
            with args.prepare.open("x", encoding="utf-8") as output:
                output.write(expanded_source(neutral, sparse=True))
            return dict(actor=neutral.asset, revision=neutral.revision, source=str(args.prepare))
        if args.propose:
            if not args.check or args.out or args.build or args.handling or args.actor:
                raise ValueError("use --propose with --check alone, review the draft before building")
            if args.cpu_gguf:
                from .cpu_planner import propose_cpu
                return propose_cpu(text, args.cpu_gguf, args.llama_server)
            from .performance import propose_performance
            return propose_performance(text, _model)
        if args.check:
            if args.build or args.out or args.handling:
                raise ValueError("--check accepts only a request and an optional --actor")
            actor = args.actor.read_text(encoding="utf-8-sig") if args.actor else None
            return describe_performance(text, actor=actor)
        if args.build is None or args.out is None:
            raise ValueError("perform needs --build and --out or --check")
        handling = args.handling.read_text(encoding="utf-8-sig") if args.handling else None
        actor = args.actor.read_text(encoding="utf-8-sig") if args.actor else None
        return compile_performance(text, args.build, args.out, handling=handling, actor=actor)
    if args.verb == "handle":
        from .handling import compile_handling

        return compile_handling(args.score, args.build, args.out)
    if args.verb == "cast":
        from .cast import cast

        return cast(args.script, args.score, args.out, args.take)
    if args.verb == "retarget":
        from .retarget import fingerprint, retarget, roles
        from .syntax import expanded_source, parse

        score, target = read(args.score), read(args.target)
        program = retarget(score, target)
        text = expanded_source(program, sparse=True)
        if parse(text) != program:
            raise ValueError("retargeted source did not round-trip")
        report = {
            "status": "retargeted", "evidence": "actor-relative score",
            "source_revision": score.revision, "target_revision": target.revision,
            "revision": program.revision, "movement_sha256": fingerprint(program),
            "roles": {"source": roles(score), "target": roles(target)}, "out": str(args.out),
        }
        _write(args.out, text.encode("utf-8"))
        return report

    if args.verb == "curves":
        from .curves import describe_curves, fit_total
        from .syntax import expanded_source

        program = read(args.program)
        fit = None
        if args.total:
            program, fit = fit_total(program, args.total[:3], float(args.total[3]))
        result = describe_curves(program, args.samples)
        if fit:
            result["fit"] = fit
        if args.emit:
            _write(args.emit, expanded_source(program).encode("utf-8"))
        return result

    if args.verb == "score-motion":
        from .weapon_trace import describe, read_path, rehearse

        program = read(args.program)
        if args.sweep:
            from .weapon_tuning import sweep

            if not args.rehearse or len(args.sweep) < 4:
                raise ValueError("--sweep requires --rehearse and PHASE CHANNEL FRACTIONS VALUE [VALUE ...]")
            phase, channel, times, *values = args.sweep
            program, result = sweep(program, args.rehearse, phase, channel,
                                    list(map(float, times.split(","))), list(map(float, values)))
        elif args.fit_pitch:
            from .weapon_tuning import fit_pitch

            if not args.rehearse:
                raise ValueError("--fit-pitch requires a scored build via --rehearse")
            phase, beat, pitch = args.fit_pitch
            program, result = fit_pitch(program, args.rehearse, phase, beat, float(pitch))
        elif args.against:
            result = read_path(program, args.against.read_bytes())
        elif args.rehearse:
            result = rehearse(program, args.rehearse)
        else:
            result = describe(program)
        if args.emit:
            from .syntax import expanded_source

            _write(args.emit, expanded_source(program).encode("utf-8"))
        return result

    if args.verb == "clips":
        from .clips import split

        if args.out.suffix.lower() != ".glb":
            raise ValueError("name a new GLB")
        data, receipt = split(read(args.program), args.source.read_bytes(), clip=args.clip, root=args.root,
                              horizontal_axes=args.horizontal_axes, in_place=args.in_place)
        _write(args.out, data)
        return receipt
    if args.verb == "transfer":
        from ..articulation.contracts import ArticulationSpec
        from .transfer import preview

        if args.out.suffix.lower() != ".glb":
            raise ValueError("name a new GLB")
        rig = ArticulationSpec.model_validate_json(args.rig.read_bytes()) if args.rig else None
        data, receipt = preview(read(args.program), args.source.read_bytes(), rig)
        _write(args.out, data)
        return receipt
    if args.verb == "append-motion":
        from ..articulation.contracts import ArticulationSpec
        from ..articulation.motion import MotionClip
        from .transfer import append_motion

        if args.out.suffix.lower() != ".glb":
            raise ValueError("name a new GLB")
        data, receipt = append_motion(read(args.program), args.source.read_bytes(),
                                      ArticulationSpec.model_validate_json(args.rig.read_bytes()), MotionClip.load(args.motion))
        _write(args.out, data)
        return receipt
    if args.verb == "review-build":
        from .build_review import review_build

        return review_build(args.build, args.out, blender=args.blender, dense=args.dense)
    if args.verb == "propose-view":
        from .view_proposal import propose_view

        return propose_view(args.construction, args.out, view=args.view, comfy_url=args.comfy_url,
                            seed=args.seed, steps=args.steps, dry_run=args.dry_run)
    if args.verb == "construct":
        from .local_construction import generate_construction

        return generate_construction(read(args.program), args.out, seed=args.seed,
                                     comfy_url=args.comfy_url, dry_run=args.dry_run)
    if args.verb == "sculpt":
        from .packing import check
        from .sculpting import sculpt

        program = read(args.program)
        check(program)
        made = sculpt(program, args.out, parts=args.part, stop_after=args.stop_after, comfy_url=args.comfy_url,
                      dry_run=args.dry_run, tries=args.tries, review=args.review)
        if not args.dry_run and (args.tries or args.stop_after == "drawing"):
            from .look_pages import drawing_notes, drawings

            # These wait for somebody to choose or to agree, so they are shown as large as that takes.
            tried = [(part, args.out / part / "tries" / seed) for part, about in made["parts"].items() for seed in about.get("tries", ())]
            made["look"] = drawings(tried or [(part, args.out / part) for part in made["parts"]], args.out / "look", checks=drawing_notes(program, args.out))
        return made
    if args.verb == "sprites":
        from .spriting import sprites

        program = read(args.program)
        return sprites(program, *_kit(program, args), args.out, blender=args.blender, only=args.only, art=args.art)
    if args.verb == "model":
        from .models import models
        from .packing import compiled

        program = read(args.program)
        return models(program, *compiled(program, args.art), args.out, blender=args.blender, reuse=True)
    if args.verb == "find":
        from ..settings import resolve_settings
        from .library import find

        return {"use": args.use, "found": find(args.use, " ".join(args.words), resolve_settings(), args.limit)}
    if args.verb == "audit-sprites":
        from .sprite_audit import audit

        return audit(args.source, args.work, args.out, only=args.only, measure=args.grips,
                     contacts=args.contacts, directions=args.direction, body_pixels=args.body_pixels, production=args.production)
    if args.verb == "history":
        from .build_library import history

        return history(args.work, args.name)
    if args.verb == "restore":
        from .build_library import restore

        return restore(args.work, args.revision, args.out)
    if args.verb == "build":
        from .packing import build

        return build(args.source, args.work, args.out, only=args.only, blender=args.blender, comfy_url=args.comfy_url, dry_run=args.dry_run, stop_after=args.stop_after,
                     production=args.production, cache_dir=args.cache, kept=args.kept)
    if args.verb == "frames":
        from .framing import frames

        return frames(read(args.program), args.art, args.out)
    if args.verb == "compare":
        from .toning import compare

        return compare(args.sprites, args.out)
    if args.verb == "reconstruct":
        from .local_reconstruction import reconstruct

        return reconstruct(read(args.program), args.construction, args.landmarks, args.out,
                           pipeline_type=args.pipeline_type, faces=args.faces, texture_size=args.texture_size,
                           cap_gib=args.cap_gib, reserve_gib=args.reserve_gib, dry_run=args.dry_run)
    if args.verb == "inspect-pose":
        from .construction_pose import inspect_construction

        report = inspect_construction(args.construction, args.landmarks,
                                      program=read(args.program) if args.program else None,
                                      landmarks_sha256=args.landmarks_sha256)
        if args.out:
            _write(args.out, json.dumps(report, indent=2, allow_nan=False).encode("utf-8"))
        return report
    if args.verb == "inspect-reference":
        from .reference_review import inspect_reference

        source, image, landmarks, provenance = _reference_source(args)
        points = json.loads(landmarks.read_text(encoding="utf-8-sig")) if landmarks else None
        return inspect_reference(source, image, args.out, front_axis=args.front_axis, up_axis=args.up_axis,
                                 points=points, provenance=provenance, back_image=args.back_image,
                                 right_image=args.right_image, left_image=args.left_image,
                                 fit_views=args.fit_views, face_detail=args.face_detail, blend_seams=args.blend_seams,
                                 refine=args.refine,
                                 projected=args.projected.read_bytes() if args.projected else None)
    if args.verb == "project-reference":
        from PIL import Image

        from .reference_projection import project_front

        if args.out.suffix.lower() != ".glb":
            raise ValueError("name a new GLB")
        landmarks = json.loads(args.landmarks.read_text(encoding="utf-8-sig")) if args.landmarks else None
        with Image.open(args.image) as image:
            data, receipt, before, after = project_front(args.source.read_bytes(), image, front_axis=args.front_axis,
                                                          up_axis=args.up_axis, height_m=args.height, landmarks=landmarks,
                                                          atlas_size=args.atlas)
        _write(args.out, data)
        for path, preview_image in ((args.before, before), (args.after, after)):
            if path:
                with path.open("xb") as stream:
                    preview_image.save(stream, format="PNG")
        return receipt
    if args.verb == "fit-pose":
        from PIL import Image

        from .pose_fit import fit_pose

        points = json.loads(args.landmarks.read_text(encoding="utf-8-sig"))
        with Image.open(args.image) as image:
            rig, report = fit_pose(args.source.read_bytes(), image, points["pose"], points["pose_world"])
        _write(args.out, rig.model_dump_json(indent=2).encode())
        return report
    if args.verb == "bind-skin":
        from ..articulation.contracts import ArticulationSpec
        from .skin_import import bind_skin

        if args.out.suffix.lower() != ".glb":
            raise ValueError("name a new GLB")
        data, receipt = bind_skin(args.source.read_bytes(), ArticulationSpec.model_validate_json(args.rig.read_bytes()), method=args.method)
        _write(args.out, data)
        return receipt
    if args.verb == "attach-prop":
        from .props import attach_prop, upright_grip

        if args.out.suffix.lower() != ".glb":
            raise ValueError("name a new GLB")
        program = read(args.program)
        rotation = optimization = None
        if args.upright_phase:
            from ..articulation.contracts import ArticulationSpec
            from ..articulation.motion import MotionClip

            if not args.rig or not args.motion:
                raise ValueError("upright grip requires matching rig and motion files")
            rotation, optimization = upright_grip(program, ArticulationSpec.model_validate_json(args.rig.read_bytes()),
                                                   MotionClip.load(args.motion), args.part, args.upright_phase)
        data, receipt = attach_prop(program, args.source.read_bytes(), args.donor.read_bytes(), args.part,
                                    offset=args.offset, scale=args.scale, rotation=rotation)
        _write(args.out, data)
        if optimization:
            receipt["orientation_optimization"] = optimization
        return receipt
    if args.verb == "rigid-prop":
        import hashlib

        from .rigid_shapes import make_prop

        data = make_prop(args.kind, args.length)
        _write(args.out, data)
        return {"shape":args.kind,"length_m":args.length,"sha256":hashlib.sha256(data).hexdigest(),"status":"unreviewed rigid prop"}
    if args.verb == "bake-cape":
        from ..articulation.contracts import ArticulationSpec
        from ..articulation.motion import MotionClip
        from .cloth_export import bake_cape

        data, receipt = bake_cape(read(args.program), args.source.read_bytes(),
                                  ArticulationSpec.model_validate_json(args.rig.read_bytes()), MotionClip.load(args.motion), args.part,
                                  surface_collision=args.surface_collision)
        _write(args.out, data)
        return receipt
    if args.verb == "correct-strain":
        from ..articulation.contracts import ArticulationSpec
        from ..articulation.motion import MotionClip
        from .skin_strain import correct_skin_strain

        data, receipt = correct_skin_strain(args.source.read_bytes(), ArticulationSpec.model_validate_json(args.rig.read_bytes()),
                                            MotionClip.load(args.motion), read(args.program))
        _write(args.out, data)
        return receipt
    if args.verb == "build-rigged":
        from .reference_run import build_rigged

        return build_rigged(read(args.program), args.source.read_bytes(), args.out, cast_path=args.cast,
                            stop_after=args.stop_after)
    if args.verb == "build-reference":
        from .reference_run import build_reference

        if bool(args.workspace) != bool(args.id):
            raise ValueError("workspace and project ID must be supplied together")
        program = read(args.program)
        source, image, landmarks, provenance = _reference_source(args, program)
        if not landmarks:
            raise ValueError("build-reference requires --landmarks or --reconstruction")
        if args.review_blender and args.stop_after != "full":
            raise ValueError("playback review requires a full reference build")
        result = build_reference(program, source, image, landmarks, args.out, cast_path=args.cast,
                               height=args.height, front_axis=args.front_axis, up_axis=args.up_axis,
                               provenance=provenance, stop_after=args.stop_after, back_image=args.back_image,
                               right_image=args.right_image, left_image=args.left_image, fit_views=args.fit_views,
                               face_detail=args.face_detail, fit_fingers=args.fit_fingers, blend_seams=args.blend_seams,
                               refine=args.refine, reuse_skin=args.reuse_skin,
                               weight_method=args.weights, smoothing_iterations=args.skin_smoothing_iterations,
                               plant_walk=args.plant_walk, floor_subsamples=args.floor_subsamples,
                               cape_surface_collision=args.cape_surface_collision,
                               correct_strain=args.correct_strain,
                               workspace=args.workspace, project_id=args.id)
        if args.review_blender and result.get("asset_sha256"):
            from .build_review import review_build

            review = review_build(args.out, args.out / "playback", blender=args.review_blender)
            result["playback"] = {k: review[k] for k in ("status", "blockers", "board", "elapsed_seconds")}
            if review["blockers"]:
                result.update(status="blocked", blockers=review["blockers"])
        return result
    if args.verb == "project":
        from .projects import ProgramProject

        project = ProgramProject(args.workspace, args.id)
        if args.operation == "create":
            return project.create(read(args.program), args.backend, args.studio_run)
        if args.operation == "import":
            from pydantic import TypeAdapter

            from .runtime import Binding

            raw = json.loads(args.binding.read_text(encoding="utf-8-sig"))
            binding = TypeAdapter(list[Binding]).validate_python(raw) if isinstance(raw, list) else BINDING.validate_python(raw)
            return project.import_bound(read(args.program), args.source.read_bytes(), binding)
        if args.operation == "import-auto":
            return project.import_auto(read(args.program), args.source.read_bytes(), args.studio_run)
        if args.operation == "show":
            return project.show()
        if args.operation == "edit":
            return project.edit(parse_patch(args.patch.read_text(encoding="utf-8-sig")), args.generation)
        if args.operation == "ask":
            return project.ask(args.request, args.generation)
        if args.operation == "speed":
            return project.optimize_speed(args.target, args.generation, args.phase)
        if args.operation == "repair-color":
            from urllib.parse import urlsplit

            from ..localdeploy import LocalDeployStructuredClient
            from .color_repair import observe, repair

            if args.endpoint:
                if urlsplit(args.endpoint).hostname not in {"127.0.0.1", "localhost", "::1"} or not args.model:
                    raise ValueError("supply a loopback model endpoint and model name")
                client, model = LocalDeployStructuredClient(base_url=args.endpoint), args.model
            else:
                client, model = _model()
            return repair(project,args.part,args.color,args.render,args.generation,lambda im,part,target: observe(client,model,im,part,target))
        if args.operation == "replace":
            return project.replace_prop(parse_patch(args.patch.read_text(encoding="utf-8-sig")), args.donor.read_bytes(),
                                        read(args.donor_program), args.part, args.generation)
        if args.operation in ("undo", "redo"):
            current = project.show()
            destination = current["parent"] if args.operation == "undo" else (
                current["children"][0] if len(current["children"]) == 1 else None
            )
            if destination is None:
                raise ValueError("no unique revision to select; inspect history and use select")
            return project.select(destination, args.generation)
        if args.operation == "select":
            return project.select(args.revision, args.generation)
        return project.export(args.out, args.generation)

    if args.verb == "attack":
        from .combat import written
        from .syntax import attack_lines

        return {"lines": attack_lines(written(args.name))}
    if args.verb == "schema":
        from .controls import CHANNELS
        return {
            "channels": CHANNELS,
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
        backend = "armour" if args.armour else "blockout" if args.blockout or args.static else "generic"
        if args.route:
            from .locomotion import directions

            if args.static:
                raise ValueError("--route cannot be static")
            doc = directions(args.request, read(args.route), _model)
        else:
            doc = draft_program(args.request, backend, static=args.static)
        _write(args.out, doc.model_dump_json(indent=2).encode())
        return compile_program(doc)
    program = read(args.program)
    if args.verb == "compile":
        result = compile_program(program)
        if args.rig:
            if program.tracks or any(p.gait for p in program.phases):
                raise ValueError("compile without --rig for physical tracks, then use build-reference or preview")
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
            if program.anatomy or (any(p.gait for p in program.phases) and not args.armour):
                from .syntax import exact_edit
                patch = exact_edit(program, args.request)
                if patch is None:
                    patch = ask(program, args.request, *_model())
            elif args.armour:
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
        if args.carry and not args.body:
            raise ValueError("--carry requires --body")
        if args.body:
            from .navigation import humanoid

            data, report = humanoid(program, args.body, carry=args.carry)
            _write(args.out, data)
            return report
        kit = next((name for name in KITS if getattr(args, name)), program.kit)
        if program.anatomy and not (args.flight or args.flight_base or args.robed or kit):
            from .anatomy_motion import build
            return build(program, args.out, glb_only=True)
        backend = "flight" if args.flight or args.flight_base else "robed" if args.robed else kit or "blockout"
        program.require_unscored(backend)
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
        if kit:
            data, report = _kit(program, args)
        else:
            if args.flight:
                from .flight import preview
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
        return 1 if report.get("status") in {"mismatch", "unknown", "blocked"} else 0
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        print(f"program: {exc}", file=sys.stderr)
        return 2
