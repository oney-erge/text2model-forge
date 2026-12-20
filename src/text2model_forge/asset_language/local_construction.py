"""Make one local construction candidate, or verify a cached Studio pair for replay.

These receipts describe inputs. Neither path approves an image or releases an asset.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from time import monotonic
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, build_opener

import numpy as np

from ..articulation.props import prop_word
from ..concept_quality import assess_concept_image
from ..hashing import sha256_file, sha256_json
from ..requirements import without_carried
from ..settings import resolve_settings
from ..studio_comfy import (
    BACKDROPS,
    StudioComfyClient,
    StudioComfyError,
    _keyed_pixels,
    backdrop_for,
    make_chroma_alpha,
    z_image_turbo_workflow,
)
from ..studio_models import StudioRun
from .program import Program
from .texture_regions import inspect as inspect_surface


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def _loopback(url: str) -> str:
    """Pin localhost to an IP and accept a plain HTTP origin only."""
    parsed = urlsplit(url)
    hosts = {"localhost": "127.0.0.1", "127.0.0.1": "127.0.0.1", "::1": "[::1]"}
    if (
        parsed.scheme != "http" or parsed.hostname not in hosts or parsed.username is not None
        or parsed.path not in ("", "/") or parsed.query or parsed.fragment or parsed.port == 0
    ):
        raise ValueError("use a loopback ComfyUI origin such as http://127.0.0.1:8188")
    return f"http://{hosts[parsed.hostname]}:{parsed.port or 80}"


def _prompt(program: Program) -> tuple[str, str]:
    root = next(p for p in program.parts if p.parent is None)
    if root.kind != "skin" or any(p.action in {"fly", "takeoff", "land"} for p in program.phases):
        raise ValueError("the front A-pose construction path requires a humanoid skin")
    # The brief can still name yesterday's equipment after an edit. Keep the subject
    # phrase for identity and derive the costume and features from current skin parts.
    intro = re.split(
        r"[,.;!]|\b(?:with|holding|wearing|who|wielding|carrying|equipped|armed|holds|in|and)\b",
        program.brief, maxsplit=1, flags=re.I,
    )[0]
    skin = [p for p in program.parts if p.kind == "skin"]
    pieces = [intro, *(p.shape.replace("_", " ") for p in skin)]
    nouns = {"cape", "cloak", "weapon", "shield", "flamberge"}
    nouns.update(p.id for p in program.parts if p.kind != "skin")
    for word in re.findall(r"[a-z]+", " ".join(pieces).lower()):
        # A suffix alone is ambiguous (e.g. spikes on a head). Only expand
        # recognisable equipment compounds and standalone prop nouns.
        if (noun := prop_word(word)) and re.fullmatch(rf"(?:long|great|battle|war|short)?{noun}(?:s|es)?", word):
            nouns.add(noun)
    body = without_carried(intro, sorted(nouns))
    for p, shape in zip(skin, pieces[1:]):
        cleaned = without_carried(shape, sorted(nouns)).rstrip(". ")
        paint = "" if p.paint.lower() == "reference" else f" {p.paint}"
        body += f" {cleaned}{paint}."
    if any(region.endswith("eye") for p in skin for region in p.protect):
        body += " Both eyes sharply detailed and visible."
    # Forge paint directives often contain only hex colours. Include those in
    # the same backdrop check used for named colours before spending a D1 job.
    colours = re.findall(r"#([a-f0-9]{6})\b", body, flags=re.I)
    words = body
    if colours:
        rgb = np.frombuffer(bytes.fromhex("".join(colours)), dtype=np.uint8).reshape(1, -1, 3)
        for name in BACKDROPS:
            if (_keyed_pixels(rgb, name) & rgb.any(axis=-1)).any():
                words += " " + name
    key = backdrop_for(words)
    if re.search(rf"\b(?:{BACKDROPS[key][1]})\w*", words, re.I):
        raise ValueError("all chroma keys conflict with body colours. Supply an isolated RGBA reference")
    prompt = (
        f"{body} One full-length humanoid, realistic proportions and detailed materials. "
        "Straight front view facing the camera, level shoulders, upright relaxed symmetrical A-pose, "
        "empty open hands clearly separated from the waist, arms out from the torso, legs apart. "
        "Entire head, both hands and both feet visible, centered with a margin on every side. "
        f"Soft even light, flat chroma-key {key} ({BACKDROPS[key][0]}) background, no cast shadow or text."
    )
    return prompt, key


def generate_construction(
    program: Program, output: Path, *, seed: int = 42, comfy_url: str | None = None,
    timeout_seconds: float = 180, dry_run: bool = False,
) -> dict:
    """Submit at most one Z-Image Turbo job. A dry run only records the proposed workflow."""
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("seed must be an unsigned 64-bit integer")
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive and finite")
    settings = resolve_settings()
    url = _loopback(settings.get("studio.comfy_url") if comfy_url is None else comfy_url)
    quality = settings.get("quality.standard")
    prompt, key = _prompt(program)
    workflow = z_image_turbo_workflow(
        prompt=prompt, negative_prompt="", seed=seed, prefix="Text2ModelForge/construction",
        width=quality["concept_width"], height=quality["concept_height"], tiled_vae=quality["vae_tiling"],
    )
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    receipt = {
        "schema_version": 1, "backend": "z_image_turbo", "comfy_url": url, "prompt": prompt,
        "seed": seed, "backdrop": key, "program_revision": program.revision,
        "program_reference_sha256": program.reference_sha256, "reference_used": False,
        "deferred_parts": [p.id for p in program.parts if p.kind != "skin"],
        "workflow": workflow, "workflow_sha256": sha256_json(workflow),
        "image_path": None, "image_sha256": None, "source_path": None, "source_sha256": None,
        "status": "dry_run" if dry_run else "requested", "review_required": True,
    }
    manifest = output / "construction.json"

    def save():
        manifest.write_text(json.dumps(receipt, indent=2, allow_nan=False), encoding="utf-8")

    save()
    if dry_run:
        return receipt
    started = monotonic()
    client = StudioComfyClient(
        url, timeout=min(15, timeout_seconds), opener=build_opener(ProxyHandler({}), _NoRedirect())
    )
    try:
        paths = client.generate(workflow=workflow, destination=output / "raw", timeout_seconds=timeout_seconds)
        if len(paths) != 1 or paths[0].suffix.lower() != ".png":
            raise StudioComfyError("expected one PNG from the construction workflow")
        raw = paths[0]
        receipt.update(raw_path=str(raw), raw_sha256=sha256_file(raw))
        candidate = output / "candidate.png"
        receipt["cutout"] = make_chroma_alpha(raw, candidate, key=key)
        assessment = assess_concept_image(
            raw, candidate, minimum_score=quality["concept_min_quality_score"], backdrop=key
        )
        receipt["assessment"] = assessment.model_dump(mode="json")
        if not assessment.hard_requirements_satisfied:
            raise ValueError("revise the construction image before 3D generation. " + " ".join(assessment.reasons))
        image = candidate.rename(output / "construction.png")
        receipt.update(status="needs_review", image_path=str(image), image_sha256=sha256_file(image))
    except (StudioComfyError, OSError, ValueError) as exc:
        receipt.update(status="failed", error=str(exc))
        raise
    finally:
        receipt["elapsed_seconds"] = round(monotonic() - started, 3)
        save()
    return receipt


def cached_studio_source(run: Path, *, iteration: int | None = None) -> dict:
    """Verify the D1 original, its RGBA cutout, the exact D2 input and the native textured GLB."""
    run = run.resolve(strict=True)
    record = StudioRun.model_validate_json((run / "run.json").read_bytes())
    if record.run_mode != "production" or record.source_image is not None:
        raise ValueError("select a generated Studio production run with local D1 evidence")
    url = _loopback(record.comfy_url)
    try:
        d1, d2 = record.stage("D1"), record.stage("D2")
    except KeyError as exc:
        raise ValueError("select a Studio run with D1 and D2 evidence") from exc
    if iteration is None:
        iteration = d2.iteration
    if type(iteration) is not int or iteration < 1:
        raise ValueError("select a positive D2 iteration")

    def verified(stage, relative):
        matches = [e for e in stage.evidence if e.relative_path == relative]
        if len(matches) != 1:
            raise ValueError(f"missing or ambiguous {stage.stage_id} evidence for {relative}")
        path = (run / relative).resolve(strict=True)
        if not path.is_relative_to(run) or sha256_file(path) != matches[0].sha256:
            raise ValueError(f"unverified {stage.stage_id} file at {relative}. Restore its original bytes")
        return path, matches[0]

    folder = f"D2_geometry/iteration-{iteration:02d}"
    image, seed = verified(d2, f"{folder}/geometry_seed_rgba.png")
    raw_matches = [
        e for e in d1.evidence
        if e.sha256 == seed.metrics.get("source_sha256") and e.media_type == "image/png"
        and re.fullmatch(r"D1_concept/iteration-\d+/candidate-\d+/[^/\\]+\.png", e.relative_path)
    ]
    if len(raw_matches) != 1 or seed.metrics.get("meaningful_alpha") is not True:
        raise ValueError("D2 needs a unique D1 source and a verified cutout")
    raw, original = verified(d1, raw_matches[0].relative_path)
    candidate = Path(original.relative_path).parent
    _, cutout = verified(d1, (candidate / "geometry_ready_rgba.png").as_posix())
    if cutout.sha256 != seed.sha256:
        raise ValueError("D2 used a different image. Choose an iteration with the exact D1 cutout")
    profile, profile_record = verified(d1, (candidate.parent / "workflow_profile.json").as_posix())
    if d1.gate_required or d1.human_decisions:
        decision = d1.human_decisions[-1] if d1.human_decisions else None
        if (
            d1.state != "approved" or not decision or decision.decision != "approve"
            or decision.selected_evidence_id not in {None, original.evidence_id}
            or any(decision.evidence_hashes.get(e.evidence_id) != e.sha256 for e in (original, cutout, profile_record))
        ):
            raise ValueError("choose the D1 candidate whose original evidence was approved")
    workflow = json.loads(profile.read_text(encoding="utf-8-sig"))
    if (
        not isinstance(workflow, dict) or workflow.get("concept_backend") != "z_image_turbo"
        or not workflow.get("effective_positive_prompt")
    ):
        raise ValueError("choose a cached local Z-Image Turbo text-to-image run")
    source, geometry = verified(d2, f"{folder}/trellis2.4b/trellis2_candidate.glb")
    try:
        texture, faces = inspect_surface(source.read_bytes(), 0, 0)
    except (KeyError, TypeError, IndexError, ValueError) as exc:
        raise ValueError("choose a native TRELLIS GLB with an embedded base colour texture") from exc
    return {
        "schema_version": 1, "status": "cached_replay", "review_required": True,
        "run_id": record.run_id, "iteration": iteration, "comfy_url": url,
        "backend": workflow["concept_backend"], "prompt": workflow["effective_positive_prompt"],
        "seed": original.metrics.get("seed"), "raw_path": str(raw), "raw_sha256": original.sha256,
        "image_path": str(image), "image_sha256": seed.sha256,
        "geometry_backend": "trellis2.4b", "geometry_metrics": geometry.metrics,
        "base_color_sha256": texture, "triangles": faces,
        "source_path": str(source), "source_sha256": geometry.sha256,
    }
