"""Turn the words of a sculpted part into drawings and an unrigged mesh with local models.

A body is drawn from the front and the back in one picture, so the outfit, scale and light agree. The
front goes to the image-to-3D worker and both views are paint for `embody`. Every step is cached under
the words, seed and settings that made it. Nothing here approves a result.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic
from urllib.request import ProxyHandler, build_opener

import numpy as np
from PIL import Image

from ..config import load_local_config, worker_binding
from ..external_worker import SubprocessWorkerAdapter
from ..gpu import GpuMemoryAdmissionError, admit_gpu_memory, wait_for_free_vram
from ..hashing import sha256_file, sha256_json
from ..lineage import evaluate_research
from ..manifests import load_manifests
from ..model_installer import catalog_model
from ..registry import load_registry
from ..schemas import ArtifactLineage, ArtifactRecord, AssetStage, ExternalWorkerRequest, ReleaseEligibility
from ..settings import resolve_settings
from ..studio_comfy import (
    BACKDROPS,
    StudioComfyClient,
    StudioComfyError,
    _components,
    backdrop_for,
    make_chroma_alpha,
    z_image_turbo_workflow,
)
from ..workers import WorkerManager
from .local_construction import _loopback, _NoRedirect
from .program import Piece, Program

STYLE = "Hand-painted game art with large simple shapes and a strong silhouette."


def role(piece: Piece) -> str:
    """What the pictures have to show: a body from two sides, something held, something that stands on the ground, or a picture as asked."""
    if piece.picture:
        return piece.picture.use
    return "body" if piece.kind == "skin" else "set" if piece.kind == "static" else "held"


def prompt(program: Program, piece: Piece) -> tuple[str, str]:
    words = piece.sculpt or piece.picture
    looks, style = words.looks.strip().rstrip("."), (program.style or STYLE).strip().rstrip(".")
    key = backdrop_for(f"{program.brief} {looks}")
    ground = f"flat pure chroma-key {key} ({BACKDROPS[key][0]}) background, no cast shadow, no text."
    kind = role(piece)
    if kind == "body":
        who = program.brief.strip().rstrip(".")
        return (
            f"Character turnaround sheet of the same {who[0].lower() + who[1:]} shown twice at identical scale: on the left the straight "
            f"front view, on the right the straight back view. {style}. {looks}. Standing upright in a symmetrical relaxed A-pose, straight "
            "arms held well away from the body, both hands closed in tight fists holding nothing, legs apart. No weapon, no shield, no cape. "
            f"Full body from head to feet visible in both views, generous margin. Soft even light, {ground}", key)
    if kind == "surface":
        return (
            f"Hand-painted game ground texture seen from directly above. {looks}. {style}. It fills the whole picture edge to edge with an even "
            "spread and the same scale everywhere. Flat even light, no horizon, no perspective, no border, no text.", "none")
    if kind == "icon":
        return (f"Square painted game icon. {looks}. {style}. The subject is large and centered and the painting fills the whole square. No frame, no border, no text.", "none")
    if piece.shape == "recurve":
        # Every drawing of a bow has a string, whatever the words say. Ask for a plain one and take it off afterwards.
        return (
            f"{looks}. One single bow alone, seen exactly from the side, standing perfectly upright, its curved limbs on the left and one thin "
            f"straight string on the right, centered with a margin on every side. {style}. Soft even light, no arrow, no hand, {ground}", key)
    if kind in ("held", "object"):
        return (
            f"{looks}. One single object alone, straight front view, standing perfectly vertical, centered with a margin on every side. "
            f"{style}. Soft even light, no hand, {ground}", key)
    return (
        f"{looks}. One single isolated game set piece, straight front view, symmetrical perspective, complete, centered with a margin on every side. "
        f"{style}. Soft even light, no people, no ground, {ground}", key)


def figures(rgba: Image.Image, count: int) -> list[Image.Image]:
    """The largest separate shapes from left to right, each with its own loose pieces, trimmed to its outline."""
    pixels = np.asarray(rgba.convert("RGBA"))
    labels = _components(pixels[:, :, 3] >= 128)
    ids, sizes = np.unique(labels[labels > 0], return_counts=True)
    if len(ids) < count:
        raise ValueError(f"expected {count} separate figures, found {len(ids)}. Try another seed")
    main = ids[np.argsort(-sizes)][:count]
    if sizes.max() > 4 * sizes[ids == main[-1]][0]:
        raise ValueError(f"fewer than {count} separate figures were drawn. Try another seed")

    def box(mark):
        rows, cols = np.nonzero(labels == mark)
        return cols.min(), rows.min(), cols.max() + 1, rows.max() + 1

    boxes = {i: box(i) for i in main}
    owner = {i: i for i in main}
    for i, size in zip(ids, sizes):
        if i in owner or size < 40:
            continue
        left, _, right, _ = box(i)
        middle = (left + right) / 2
        gap = {m: max(boxes[m][0] - middle, middle - boxes[m][2], 0) for m in main}
        near = min(gap, key=gap.get)
        if gap[near] < 0.02 * pixels.shape[1]:
            owner[i] = near
    result = []
    for i in sorted(main, key=lambda m: boxes[m][0]):
        keep = np.isin(labels, [k for k, v in owner.items() if v == i])
        soft = keep.copy()
        for _ in range(2):
            grown = soft.copy()
            grown[1:] |= soft[:-1]
            grown[:-1] |= soft[1:]
            grown[:, 1:] |= soft[:, :-1]
            grown[:, :-1] |= soft[:, 1:]
            soft = grown
        out = pixels.copy()
        out[~soft, 3] = 0
        out[out[:, :, 3] == 0, :3] = 255
        rows, cols = np.nonzero(keep)
        result.append(Image.fromarray(out[rows.min():rows.max() + 1, cols.min():cols.max() + 1]))
    return result


def close_gaps(view: Image.Image, key: str, limit: float = 0.002) -> Image.Image:
    """Paint over specks of backdrop seen through a fist or a buckle, and cut away a glow painted onto the backdrop.

    A geometry model reads such a speck as an object. One gap inside a closed fist came back as a dagger.
    Larger openings, such as the space between arm and body, are real and stay open.
    """
    from scipy.ndimage import binary_dilation, distance_transform_edt, label

    pixels = np.asarray(view).copy()
    solid = pixels[:, :, 3] >= 128
    height, width = solid.shape
    # Light bleeding through a gap is washed out, so compare its hue with the backdrop and ignore its strength.
    # Dark cloth of a similar hue has little colour strength of its own and stays.
    rgb = pixels[:, :, :3].astype(int)
    peak, spread = rgb.max(axis=2), np.ptp(rgb, axis=2)
    screen = np.array([int(BACKDROPS[key][0][i:i + 2], 16) for i in (1, 3, 5)])
    tint = (rgb - rgb.min(axis=2, keepdims=True)) / np.maximum(spread, 1)[:, :, None]
    tinted = solid & (peak >= 110) & (spread >= 40) & (np.abs(tint - screen / 255).max(axis=2) < 0.45)
    marks, count = label(tinted)
    sizes = np.bincount(marks.ravel(), minlength=count + 1)
    small = (sizes >= 6) & (sizes < limit * height * width)
    small[0] = False
    # Around a flame or a gem the backdrop is drawn lighter or darker, too far from its own colour for the key.
    outside = binary_dilation(np.pad(~solid, 1, constant_values=True), iterations=2)[1:-1, 1:-1]
    halo = np.bincount(marks[outside], minlength=count + 1) > 0
    halo &= ~small
    halo[0] = False
    glow = halo[marks]
    if glow.any() and glow.sum() < 0.35 * solid.sum():
        solid = solid & ~glow
        away = ~binary_dilation(solid, iterations=2)
        pixels[glow | away, 3] = 0
        pixels[glow | away, :3] = 255
    fill = binary_dilation(small[marks], iterations=2) & solid
    if fill.any() and not fill.all():
        nearest = distance_transform_edt(fill | ~solid, return_distances=False, return_indices=True)
        pixels[fill, :3] = pixels[:, :, :3][nearest[0][fill], nearest[1][fill]]
    return Image.fromarray(pixels)


def without_lines(view: Image.Image, thin: float = 0.012) -> Image.Image:
    """The solid part of a drawing without anything thinner than `thin` of its height.

    A bow gets its string and arrow from the kit, which moves them. Drawn ones would become rods that never move.
    """
    from scipy.ndimage import binary_propagation, distance_transform_edt, label

    pixels = np.asarray(view).copy()
    solid = np.pad(pixels[:, :, 3] >= 128, 1)
    radius = max(thin * view.height / 2, 1.5)
    core = distance_transform_edt(solid) > radius
    # An arrow leaves its head and feathers behind, so keep the largest shape only.
    marks, count = label(core)
    if not count:
        raise ValueError("nothing in the drawing is thicker than a string. Try another seed")
    core = marks == np.bincount(marks.ravel())[1:].argmax() + 1
    # Grow back by a little more than was taken, which returns pointed tips but only stubs of a string.
    near = distance_transform_edt(~core) <= 1.7 * radius
    keep = binary_propagation(core, mask=near & solid)[1:-1, 1:-1]
    pixels[~keep, 3] = 0
    pixels[~keep, :3] = 255
    return _trim(Image.fromarray(pixels))


def square(view: Image.Image, margin: float = 0.08) -> Image.Image:
    side = round(max(view.size) * (1 + 2 * margin))
    canvas = Image.new("RGBA", (side, side), (255, 255, 255, 0))
    canvas.paste(view, ((side - view.width) // 2, (side - view.height) // 2))
    return canvas


def _trim(view: Image.Image) -> Image.Image:
    return view.crop(view.getchannel("A").point(lambda a: 255 * (a >= 128)).getbbox())


def cut(source: Path, out: Path, key: str, views: tuple[str, ...], lines: bool = True) -> dict:
    """One trimmed cutout per view, and the square geometry input made from the first. `lines` keeps thin lines such as a bowstring."""
    metrics = make_chroma_alpha(source, out / "cutout.png", key=key)
    with Image.open(out / "cutout.png") as image:
        parts = [_trim(close_gaps(p, key)) for p in figures(image, len(views))]
    if not lines:
        parts = [without_lines(p) for p in parts]
    for name, part in zip(views, parts):
        part.save(out / f"{name}.png")
    square(parts[0]).save(out / "geometry.png")
    return {**metrics, "views": {name: list(part.size) for name, part in zip(views, parts)}}


def _receipt(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def draw(program: Program, piece: Piece, out: Path, settings, *, comfy_url: str | None, dry_run: bool) -> dict:
    kind = role(piece)
    width, height = {
        "body": ("sheet_width", "sheet_height"), "held": ("object_width", "object_height"),
    }.get(kind, ("set_piece_side",) * 2)
    words, key = prompt(program, piece)
    seed = (piece.sculpt or piece.picture).seed
    graph = z_image_turbo_workflow(
        prompt=words, negative_prompt="", seed=seed, prefix=f"Text2ModelForge/{program.asset}_{piece.id}",
        width=settings.get(f"sculpt.{width}"), height=settings.get(f"sculpt.{height}"),
        tiled_vae=settings.get("quality.standard")["vae_tiling"],
    )
    record = {"model": catalog_model("concept-z-image-turbo").model_id, "prompt": words, "seed": seed, "backdrop": key,
              "workflow_sha256": sha256_json({k: v for k, v in graph.items() if v["class_type"] != "SaveImage"})}
    receipt = out / "drawing.json"
    before = _receipt(receipt)
    if before.get("workflow_sha256") == record["workflow_sha256"] and (out / "front.png").is_file():
        return {**before, "reused": True}
    if dry_run:
        return {**record, "status": "dry_run"}
    out.mkdir(parents=True, exist_ok=True)
    url = _loopback(comfy_url or settings.get("studio.comfy_url"))
    client = StudioComfyClient(url, timeout=15, opener=build_opener(ProxyHandler({}), _NoRedirect()))
    started = monotonic()
    paths = client.generate(workflow=graph, destination=out / "raw", timeout_seconds=settings.get("sculpt.image_timeout_seconds"))
    if len(paths) != 1:
        raise ValueError("expected one drawing")
    record["seconds"] = round(monotonic() - started, 1)
    record["raw_sha256"] = sha256_file(paths[0])
    if key == "none":
        with Image.open(paths[0]) as image:
            image.convert("RGB").save(out / "front.png")
    else:
        record.update(cut(paths[0], out, key, ("front", "back") if kind == "body" else ("front",), piece.shape != "recurve"))
        record["geometry_input_sha256"] = sha256_file(out / "geometry.png")
    receipt.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def model(program: Program, piece: Piece, out: Path, settings, *, comfy_url: str | None, dry_run: bool) -> dict:
    """Reconstruct the front drawing with the configured worker. One process and one GPU job at a time."""
    worker = settings.get("sculpt.geometry")
    parameters = {
        "seed": piece.sculpt.seed, "num_inference_steps": settings.get("sculpt.steps"), "guidance_scale": settings.get("sculpt.guidance"),
        "dense_octree_depth": settings.get("sculpt.dense_octree_depth"), "hierarchical_octree_depth": settings.get("sculpt.octree_depth"),
        "decimation_target": settings.get(f"sculpt.{role(piece)}_faces"),
    }
    image = out / "geometry.png"
    if dry_run and not image.is_file():
        return {"worker": worker, "parameters": parameters, "status": "dry_run"}
    digest = sha256_file(image)
    recipe = sha256_json([worker, digest, parameters])
    receipt = out / "geometry.json"
    before = _receipt(receipt)
    if before.get("recipe") == recipe and (out / "mesh.glb").is_file() and sha256_file(out / "mesh.glb") == before["mesh_sha256"]:
        return {**before, "reused": True}
    if dry_run:
        return {"worker": worker, "parameters": parameters, "recipe": recipe, "status": "dry_run"}
    manifest, registry = load_manifests()[worker], load_registry()
    candidate = next((c for c in registry.candidates if c.candidate_id == manifest.capability.candidate_id), None)
    if manifest.lifecycle not in {"available", "research_ready"} or manifest.license_gate == ReleaseEligibility.blocked or candidate is None:
        raise ValueError(f"{worker} is not ready or its licence is blocked")
    binding = worker_binding(load_local_config(), worker)
    if binding is None:
        raise ValueError(f"configure {worker} in config.local.toml, see docs/asset-language.md")
    concept = catalog_model("concept-z-image-turbo")
    source = f"drawing.{digest[:24]}"
    lineage = ArtifactLineage(artifact_id=source, artifact_sha256=digest, stage=AssetStage.concept.value,
                              source_license_ids=[concept.license_name], source_license_status="review_required")
    record = ArtifactRecord(artifact_id=source, sha256=digest, size_bytes=image.stat().st_size, media_type="image/png",
                            stage=AssetStage.concept, blob_path=image.name, created_at=datetime.now(timezone.utc), lineage=lineage)
    request = ExternalWorkerRequest(
        job_id=f"sculpt.{piece.id}.{recipe[:12]}", run_id=f"program.{program.revision[:24]}", stage=AssetStage.geometry,
        operation_id="geometry.generate_from_rgba", inputs=[record], input_paths={source: str(image)},
        output_directory=str(out / "worker"), parameters=parameters, device_policy=settings.get("studio.device_policy"),
        gpu_safety_margin_gb=settings.get("studio.gpu_safety_margin_gb"),
    )
    adapter = SubprocessWorkerAdapter(WorkerManager(out, allowed_roots=[out]), manifest, binding.command_prefix, environment=binding.environment)
    _make_room(_loopback(comfy_url or settings.get("studio.comfy_url")), manifest, settings)
    response = adapter.execute(request, timeout_seconds=settings.get("sculpt.geometry_timeout_seconds"))
    found = [Path(o.path) for o in response.outputs if o.role == "geometry_candidate" and o.media_type == "model/gltf-binary"]
    if len(found) != 1:
        raise ValueError("expected one mesh from the geometry worker")
    if response.diagnostics.get("seed") != piece.sculpt.seed:
        raise ValueError("the worker did not confirm the requested seed")
    (out / "mesh.glb").write_bytes(found[0].read_bytes())
    mesh = sha256_file(out / "mesh.glb")
    made = ArtifactLineage(artifact_id=f"mesh.{mesh[:24]}", artifact_sha256=mesh, stage=AssetStage.geometry.value, parent_artifact_ids=[source],
                           producer_candidate_ids=[candidate.candidate_id], source_license_ids=[candidate.license_id], source_license_status="review_required")
    decision = evaluate_research(made.artifact_id, {source: lineage, made.artifact_id: made}, registry)
    if not decision.allowed:
        raise ValueError(" ".join(decision.reasons))
    report = {
        "worker": worker, "recipe": recipe, "parameters": parameters, "mesh_sha256": mesh, "diagnostics": response.diagnostics,
        "licences": {"drawing": concept.license_name, "geometry": candidate.license_id}, "status": "needs_review",
    }
    receipt.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _make_room(url: str, manifest, settings) -> None:
    """Ask the image server to give its memory back, also when an earlier run made the drawings, and wait until it has."""
    from urllib.request import Request, urlopen

    if not manifest.capability.gpu_memory:
        return
    needed = manifest.capability.gpu_memory.peak_vram_gb
    margin = settings.get("studio.gpu_safety_margin_gb")
    try:
        admit_gpu_memory(needed, safety_margin_gb=margin)
        return
    except GpuMemoryAdmissionError:
        pass
    try:
        body = json.dumps({"unload_models": True, "free_memory": True}).encode()
        urlopen(Request(url + "/free", data=body, headers={"Content-Type": "application/json"}), timeout=15).close()
        wait_for_free_vram(needed, safety_margin_gb=margin, timeout_seconds=settings.get("studio.gpu_unload_timeout_seconds"))
    except (OSError, GpuMemoryAdmissionError):
        pass  # the worker's own admission says what is still holding the card


def sculpt(program: Program, out: Path, *, parts: list[str] | None = None, stop_after: str = "geometry",
           comfy_url: str | None = None, dry_run: bool = False, tries: int = 0) -> dict:
    """Draw and model every sculpted part into `out/<part>`. All drawings come first, so each model loads once.

    `tries` only draws, once per seed counting up from the program's, into `out/<part>/tries/<seed>`. Write the seed
    you like into the program."""
    chosen = [p for p in program.parts if (p.sculpt or p.picture) and (not parts or p.id in parts)]
    if unknown := set(parts or ()) - {p.id for p in chosen}:
        raise ValueError(f"no sculpt or picture line for {', '.join(sorted(unknown))}")
    if not chosen:
        raise ValueError('add a line such as: sculpt body 1.8 "what it looks like"')
    settings = resolve_settings()
    out = out.resolve()
    report = {"schema_version": 1, "revision": program.revision, "asset": program.asset, "review_required": True, "parts": {}}
    if tries:
        for piece in chosen:
            field = "sculpt" if piece.sculpt else "picture"
            words = getattr(piece, field)
            report["parts"][piece.id] = {"tries": {}}
            for seed in range(words.seed, words.seed + tries):
                other = piece.model_copy(update={field: words.model_copy(update={"seed": seed})})
                try:
                    drawn = draw(program, other, out / piece.id / "tries" / str(seed), settings, comfy_url=comfy_url, dry_run=dry_run)
                except (ValueError, StudioComfyError) as reason:
                    # One seed that merges the two views is no reason to lose the others.
                    drawn = {"seed": seed, "error": str(reason)}
                report["parts"][piece.id]["tries"][str(seed)] = drawn
        return report
    for piece in chosen:
        report["parts"][piece.id] = {"drawing": draw(program, piece, out / piece.id, settings, comfy_url=comfy_url, dry_run=dry_run)}
    if stop_after == "drawing":
        return report
    for piece in chosen:
        if piece.picture:
            continue
        report["parts"][piece.id]["geometry"] = model(program, piece, out / piece.id, settings, comfy_url=comfy_url, dry_run=dry_run)
    return report
