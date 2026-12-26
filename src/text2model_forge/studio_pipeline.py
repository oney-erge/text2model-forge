"""Asynchronous, resumable execution of Text2Model Studio stages."""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from hashlib import sha256
import io
import re
import shutil
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import threading
import time
from typing import Any, Protocol
import urllib.error
import urllib.parse
import urllib.request
from text2model_forge.paths import resource_root

from PIL import Image, ImageDraw, ImageFilter, ImageOps, ImageStat

from .autonomy import gate_owner
from .config import load_local_config, worker_binding
from .asset_judge import (
    CheckResult,
    build_checklist,
    build_concept_checks,
    evaluate_measured,
    lower_part,
    measured_checks,
    requirement_prompt,
    verdict as judge_verdict,
)
from .concept_quality import assess_concept_image
from .duplicate_detection import patch_already_present_elsewhere
from .articulation.delivered import RIGID_LIMIT, delivery_blockers, measure as measure_delivered
from .external_worker import SubprocessWorkerAdapter
from .gpu import (
    GpuLease,
    GpuMemoryAdmissionError,
    admit_gpu_memory,
    gpu_memory_snapshot,
    wait_for_free_vram,
)
from .hardware import reviewer_vram_requirement
from .hashing import sha256_file
from .manifests import load_manifests
from .mesh_metrics import face_component_sizes, piece_gaps
from . import trace
from .reviewer_provider import cloud_provider, reviewer_models
from .env_snapshot import record_environment
from .gpu_drawing import wsl_gpu_drawing_environment
from .model_installer import models_root
from .model_registry import ensure_registered
from .sprites.overpaint import DEPTH_CONTROLNET
from .schemas import ArtifactLineage, ArtifactRecord, AssetStage, ExternalWorkerRequest
from .spec_conformance import (
    EquipmentConformanceReport,
    check_equipment_conformance,
    presence_check,
)
from .studio_comfy import (
    StudioComfyError,
    StudioComfyClient,
    concept_workflow,
    explicit_cpu_nodes,
    hunyuan3d_workflow,
    inpaint_workflow,
    make_chroma_alpha,
    BACKDROPS,
    backdrop_for,
    make_humanoid_openpose_guide,
    qwen_image_2512_workflow,
    z_image_turbo_workflow,
)
from .motion_library import DEFAULT_DONOR_MOTION, donor_install_hint, load_motion_library, resolve_donor_motion_path
from .settings import resolve_settings
from .studio_models import (
    StudioAssetSpec,
    StudioQwenReview,
    StudioRun,
    StudioStageState,
    awaiting_correction,
    latest_correction,
    utc_now,
    validate_stage_overrides,
)
from .concept_quality import crop_to_subject
from .sprites.overpaint import sampler_settings
from .studio_qwen import ConceptCorrectionPlan, ConceptPlan, StudioQwen, _is_figure
from .studio_store import StudioConflictError, StudioStore
from .workers import WorkerManager
from .geometry_metrics import adjust_cutout, silhouette_agreement
from .source_image import alpha_statistics, extract_subject_cutout
from .rig_evidence import summarize_rig_evidence
from .run_policy import bounded_voxel_faces, budget_report, effective_output_budget
from .studio_autonomy import AutonomyMixin, evidence_iteration
from .studio_character import CharacterCardMixin
from .studio_requirements import RequirementsMixin, composed_concept_plan, concept_retry_emphasis
from .requirement_judge import mesh_facts
from .action_labels import caption, describe
from .requirements import (EMPTY_HANDS, RequirementResult, base_color_for, body_words, carried_nouns, worn,  # noqa: F401
                           current_results, names_carried, without_animation_words,
                           without_negations)



class QwenProvider(Protocol):
    def compile_spec(self, description: str): ...
    def concept_plan(self, spec, stage): ...
    def concept_correction_plan(self, spec, stage, candidate_ids, comparison_board=None): ...
    def review_concepts(self, spec, stage, images, comparison_board=None): ...
    def revision_plan(self, spec, stage): ...


class ComfyProvider(Protocol):
    def checkpoints(self) -> list[str]: ...
    def controlnets(self) -> list[str]: ...
    def models(self, kind: str) -> list[str]: ...
    def upload_image(self, name: str, data: bytes, subfolder: str = "text2model_studio") -> str: ...
    def generate(self, *, workflow, destination: Path, timeout_seconds: float = 900) -> list[Path]: ...


def _motion_catalog_path() -> Path | None:
    """The motion catalog, preferring a project's own over the packaged one --
    the same working-directory-first rule profiles/ uses."""
    for candidate in (
        Path.cwd() / "motion_library" / "catalog.json",
        resource_root() / "motion_library" / "catalog.json",
    ):
        if candidate.is_file():
            return candidate
    return None


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)


def _image_metrics(path: Path) -> dict[str, float | int | bool | str | None]:
    with Image.open(path).convert("RGB") as image:
        stats = ImageStat.Stat(image)
        return {
            "width": image.width,
            "height": image.height,
            "aspect_ratio": round(image.width / image.height, 4),
            "mean_luminance_255": round(
                0.2126 * stats.mean[0] + 0.7152 * stats.mean[1] + 0.0722 * stats.mean[2], 3
            ),
            "nonblank": max(stats.var) > 1.0,
        }


def _concept_comparison_board(
    store: StudioStore,
    run: StudioRun,
    stage,
    candidates: list[tuple[str, Path, dict[str, object]]],
    output: Path,
) -> Path:
    records: list[tuple[str, Path]] = []
    latest_rejection = latest_correction(stage)
    if latest_rejection and latest_rejection.selected_evidence_id:
        prior = next(
            (
                item
                for item in stage.evidence
                if item.evidence_id == latest_rejection.selected_evidence_id
            ),
            None,
        )
        if prior is not None and prior.media_type.startswith("image/"):
            records.append((f"PREVIOUS REJECTED: {prior.evidence_id}", store.artifact_path(run.run_id, prior.relative_path)))
    records.extend((f"CURRENT: {evidence_id}", path) for evidence_id, path, _ in candidates)
    cell_width, cell_height, detail_height, header = 480, 640, 230, 62
    board = Image.new(
        "RGB",
        (cell_width * len(records), cell_height + detail_height + header + 34),
        "#10161a",
    )
    draw = ImageDraw.Draw(board)
    for index, (label, path) in enumerate(records):
        with Image.open(path).convert("RGB") as image:
            fitted = ImageOps.contain(image, (cell_width - 16, cell_height - 16))
            crop = image.crop(
                (0, round(image.height * 0.27), image.width, round(image.height * 0.72))
            )
            detail = ImageOps.contain(crop, (cell_width - 16, detail_height - 25))
        x = index * cell_width + (cell_width - fitted.width) // 2
        y = header + (cell_height - fitted.height) // 2
        board.paste(fitted, (x, y))
        detail_x = index * cell_width + (cell_width - detail.width) // 2
        detail_y = header + cell_height + 27
        board.paste(detail, (detail_x, detail_y))
        draw.text(
            (index * cell_width + 10, header + cell_height + 7),
            "DETAIL",
            fill="#9ed8ed",
        )
        draw.text((index * cell_width + 10, 15), label, fill="white")
        if index == 0 and latest_rejection:
            draw.text(
                (index * cell_width + 10, 36),
                ("HUMAN: " + latest_rejection.comment)[:72],
                fill="#ffb59f",
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    board.save(output)
    return output


def _prepare_inpaint_crop(
    source: Path,
    box: list[float],
    output_directory: Path,
) -> tuple[Path, Path, tuple[int, int, int, int]]:
    """Expand a defect box, scale it for detail work, and mask only the requested defect."""
    with Image.open(source).convert("RGB") as image:
        width, height = image.size
    x0, y0, x1, y1 = box
    defect = (
        max(0, min(width - 1, round(x0 * width))),
        max(0, min(height - 1, round(y0 * height))),
        max(1, min(width, round(x1 * width))),
        max(1, min(height, round(y1 * height))),
    )
    defect = (defect[0], defect[1], max(defect[0] + 1, defect[2]), max(defect[1] + 1, defect[3]))
    margin_x = max(24, round((defect[2] - defect[0]) * 0.16))
    margin_y = max(24, round((defect[3] - defect[1]) * 0.12))
    crop_box = (
        max(0, defect[0] - margin_x),
        max(0, defect[1] - margin_y),
        min(width, defect[2] + margin_x),
        min(height, defect[3] + margin_y),
    )
    output_directory.mkdir(parents=True, exist_ok=True)
    target_size = (768, 1024)
    with Image.open(source).convert("RGB") as image:
        crop = image.crop(crop_box).resize(target_size, Image.Resampling.LANCZOS)
    crop_path = output_directory / "correction_crop.png"
    crop.save(crop_path)
    scale_x = target_size[0] / (crop_box[2] - crop_box[0])
    scale_y = target_size[1] / (crop_box[3] - crop_box[1])
    mask_box = (
        round((defect[0] - crop_box[0]) * scale_x),
        round((defect[1] - crop_box[1]) * scale_y),
        round((defect[2] - crop_box[0]) * scale_x),
        round((defect[3] - crop_box[1]) * scale_y),
    )
    mask = Image.new("L", target_size, 0)
    ImageDraw.Draw(mask).rectangle(mask_box, fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(radius=10))
    mask_path = output_directory / "correction_mask.png"
    mask.save(mask_path)
    return crop_path, mask_path, crop_box


def _composite_inpaint_crop(
    source: Path,
    generated_crop: Path,
    mask: Path,
    crop_box: tuple[int, int, int, int],
    output: Path,
) -> Path:
    crop_size = (crop_box[2] - crop_box[0], crop_box[3] - crop_box[1])
    with Image.open(source).convert("RGB") as base:
        with Image.open(generated_crop).convert("RGB") as generated:
            repaired = generated.resize(crop_size, Image.Resampling.LANCZOS)
        with Image.open(mask).convert("L") as mask_image:
            feather = mask_image.resize(crop_size, Image.Resampling.LANCZOS)
        original_crop = base.crop(crop_box)
        merged = Image.composite(repaired, original_crop, feather)
        base.paste(merged, crop_box[:2])
        output.parent.mkdir(parents=True, exist_ok=True)
        base.save(output)
    return output


def _deferred_shield_equipment(spec):
    """A shield is deferred to a dedicated local-repair pass rather than described in the global
    prompt. A rectangular held prop (shield) fits a box-shaped inpaint mask naturally; a thin
    diagonal prop (sword) does not and degrades into a flat rectangular panel if forced through
    the same mechanism, so the global pass renders it directly instead. Mentioning both props in
    one prompt also measurably increases prop-bleed (mixed/duplicated weapons) in testing, so the
    global pass is told the shield arm is empty rather than asked to render two held props."""
    return next((item for item in spec.equipment if item.category == "shield"), None)


def _limb_repair_box(side: str) -> list[float]:
    """A tight box around the forearm/hand only (not a full body-half); tuned empirically so the
    inpaint has enough room for a shield without also including so much open background that the
    model reinterprets the whole masked region as a flat surface."""
    return [0.50, 0.30, 0.94, 0.72] if side == "left" else [0.06, 0.30, 0.50, 0.72]


def _deferred_shield_repair_prompts(item) -> tuple[str, str]:
    positive = (
        "close-up production concept of the existing character's armored arm and hand, "
        f"(one complete flat round shield, disc-shaped, strapped to the forearm and gripped by the hand, "
        f"{item.description}:1.5), matching the existing armor color and lighting, sharp focus"
    )
    negative = (
        "grainy, blurry, low quality, empty hand, no shield, sword, weapon, extra fingers, deformed hand, "
        "different armor color, different style, two shields, barrel, keg, cask, cylinder, crate, drum, "
        "wine barrel, wooden box"
    )
    return positive, negative


def _whole_asset_prompt_guard(
    spec, positive: str, negative: str, *, defer_shield: bool = True
) -> tuple[str, str]:
    """Keep a correction prompt from accidentally turning into an isolated prop sheet.

    Handedness is stated once in plain language and reinforced by the OpenPose skeleton at
    generation time; there is no region-compositing here, so there is only ever one body. Any
    For the ordinary SDXL route the shield may be deliberately left out (see
    _deferred_shield_equipment) and added by a local-repair pass. Qwen Image Edit receives
    the complete composition guide and must keep both pieces together, so it disables that
    SDXL-only deferral.
    """
    if spec.asset_kind != "character":
        return positive, negative
    materials = ", ".join(spec.materials[:4])
    deferred_shield = _deferred_shield_equipment(spec) if defer_shield else None
    deferred_ids = {deferred_shield.equipment_id} if deferred_shield else set()
    right_equipment = [
        item for item in spec.equipment if item.side == "right" and item.equipment_id not in deferred_ids
    ]
    left_equipment = [
        item for item in spec.equipment if item.side == "left" and item.equipment_id not in deferred_ids
    ]
    right_text = "; ".join(item.description for item in right_equipment)
    left_text = "; ".join(item.description for item in left_equipment)
    left_has_forearm_shield = any(item.category == "shield" for item in left_equipment)
    guarded_positive = (
        "ONE SINGLE COMPLETE LIVING FULL-BODY HUMAN CHARACTER, not an equipment display: a stylized chunky heroic "
        "figure standing centered in a neutral A-pose, with one connected head, face, torso, two shoulders, two "
        "attached arms, two attached hands, two legs, and boots all visible inside frame. Three-quarter-front "
        f"production concept on a plain studio background. The same person wears {materials}. "
        + (
            f"(the character's right hand firmly gripping the hilt of {right_text}, clearly extended away from "
            + ("the body and away from the shield-side arm:1.4). " if left_has_forearm_shield
               else "the body and the other arm:1.4). ")
            if right_text
            else ""
        )
        + (
            f"(the character's left forearm visibly and securely strapped into {left_text}, with the left hand "
            "shown at the shield straps and not holding a second weapon:1.4). "
            if left_has_forearm_shield
            else f"(the character's left hand firmly gripping the hilt of {left_text}, clearly extended away from "
            "the body:1.4). "
            if left_text
            else ""
        )
        + (
            "The character's other arm and hand are relaxed and empty at the side, without any shield or extra "
            "prop. "
            if deferred_shield
            else ""
        )
        + positive
    )
    guarded_negative = (
        "isolated equipment, equipment inventory, weapon display, armor rack, wall-mounted swords, disembodied "
        "armor, empty suit of armor, missing human body, invisible person, prop sheet, multiple characters, "
        "extra limbs, extra arms, duplicated body, floating weapon, floating shield, "
        + ("empty right hand, unarmed, weapon on ground, weapon on back, sheathed weapon, " if right_text else "")
        + ("empty left hand, unarmed, " if left_text else "")
        + ("shield, " if deferred_shield else "")
        + negative
    )
    return guarded_positive, guarded_negative


def _geometry_ready_backdrop_guard(positive: str, negative: str, key: str = "green") -> tuple[str, str]:
    """Request a background that can be removed deterministically before D2.

    D1's hard gate measures the resulting alpha instead of trusting this text,
    but every image backend must receive the same explicit production contract.
    """
    if key != "green":
        # The planner is told to write a green screen; for a green asset that wording must name the other color, and
        # nothing may ask the image model to avoid green.
        positive = re.sub(r"\b(chroma[- ]?key[\s-]+)green\b", rf"\1{key}", positive, flags=re.I)
        positive = re.sub(r"\bgreen(?=[\s-]+(?:chroma[- ]?key|screen|background|backdrop))", key, positive, flags=re.I)
        positive = re.sub(r"#00ff00|RGB near 0,\s*177,\s*64", BACKDROPS[key][0], positive, flags=re.I)
        negative = ", ".join(item.strip() for item in negative.split(",") if "green" not in item.lower())
    return (
        positive
        + f" Isolated against one flat, evenly lit chroma-key {key} ({BACKDROPS[key][0]}) background, "
        "with a clean silhouette and no cast shadow.",
        f"complex background, scenery, floor line, horizon, cast shadow, {key} clothing, "
        f"{key} material, {key} reflections, "
        + negative,
    )


def _image_board(records: list[tuple[str, Path]], output: Path, *, columns: int = 4) -> Path:
    if not records:
        raise ValueError("an evidence board requires at least one image")
    cell_width, cell_height, header = 360, 420, 44
    columns = max(1, min(columns, len(records)))
    rows = (len(records) + columns - 1) // columns
    board = Image.new("RGB", (columns * cell_width, rows * (cell_height + header)), "#10161a")
    draw = ImageDraw.Draw(board)
    for index, (label, path) in enumerate(records):
        column, row = index % columns, index // columns
        with Image.open(path).convert("RGB") as source:
            image = ImageOps.contain(source, (cell_width - 16, cell_height - 16))
        x = column * cell_width + (cell_width - image.width) // 2
        y = row * (cell_height + header) + header + (cell_height - image.height) // 2
        board.paste(image, (x, y))
        draw.text((column * cell_width + 9, row * (cell_height + header) + 13), label, fill="white")
    output.parent.mkdir(parents=True, exist_ok=True)
    board.save(output)
    return output


def _rigid_structure_overlay(source: Path, plan, output: Path) -> Path:
    with Image.open(source).convert("RGB") as image:
        canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    colors = ("#ff9e72", "#64d4ff", "#d4e65d", "#d487ff")
    for index, part in enumerate(plan.parts):
        x0, y0, x1, y1 = part.front_box_normalized
        box = (x0 * canvas.width, y0 * canvas.height, x1 * canvas.width, y1 * canvas.height)
        color = colors[index % len(colors)]
        draw.rectangle(box, outline=color, width=max(2, canvas.width // 300))
        pivot = (part.pivot_normalized[0] * canvas.width, part.pivot_normalized[1] * canvas.height)
        radius = max(5, canvas.width // 80)
        draw.ellipse(
            (pivot[0] - radius, pivot[1] - radius, pivot[0] + radius, pivot[1] + radius),
            outline=color,
            width=max(2, canvas.width // 300),
        )
        draw.text(
            (box[0] + 4, box[1] + 4),
            f"{part.component_id} | {part.rotation_axis} | {part.minimum_degrees:g}..{part.maximum_degrees:g}",
            fill=color,
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)
    return output


_ISOSURFACE_BACKENDS = {"hunyuan3d"}
# Cleanup of a carrier (the generator's textured mesh is what ships, so the cleaned copy only holds the rig): voxel
# remesh from the start. A TRELLIS.2 mesh comes as some 50,000 loose pieces that welding cannot join; three runs stopped
# on it unless a retry happened to choose this repair, which passed at these values (19 December). The same gates apply.
_CARRIER_VOXEL_FRACTION = 0.008
_CARRIER_VOXEL_FACES = 150_000
# A carrier never ships, so its specks may be more of the mesh than a delivered one's before they count as real parts.
_CARRIER_SPECKS_AT_MOST = 0.05


def _voxel_fraction_for(target_faces: int) -> float:
    """A voxel size that remeshes to about four times the face target before collapse.

    The OpenVDB remesh takes a second; collapse-decimating its output is what costs (10 s from 516k faces against
    2 s from 180k), and a prop with a face budget gains nothing from the finer voxels a character's fingers need.
    Measured on a stool: about 4.6 / fraction**2 faces come out of the remesh.
    """
    if not target_faces:
        return 0.0
    return min(0.008, round((4.6 / (4 * target_faces)) ** 0.5, 4))


# The most connected pieces a character's cleaned mesh may have. The count is there to stop fragment soup (a generator once
# gave 33,904 pieces), not to count bones: a skeleton warrior came as 10 pieces one time and 24 the next.
CHARACTER_PIECES = 64
def carries(spec) -> bool:
    """Whether the character carries a weapon or a shield."""
    return any(item.category in {"weapon", "shield"} for item in (getattr(spec, "equipment", None) or []))


def carries_drawn(spec, apart: bool) -> bool:
    """Whether the mesh D4 rigs holds a carried thing: the character carries one, and it was drawn, not made apart."""
    return carries(spec) and not apart


def empty_handed(spec):
    """The character as its body is made when its weapons and shields are made on their own: no carried equipment (worn
    things such as armour and belts stay), and a description that no longer names them and asks for empty hands away from
    the body. A drawn weapon is fused to the hand by image-to-3D, and a hand against the body is fused to it (18
    December); a body described with its sword is drawn and painted with one (19 December)."""
    carried = {"weapon", "shield"}
    kept = [item for item in spec.equipment if item.category not in carried]
    nouns = carried_nouns(spec)
    wears = worn(spec.description, list(spec.materials)) if spec.anatomy_family in {"humanoid", "short_biped"} else ""
    update: dict[str, Any] = {"equipment": kept, "description": body_words(spec.description, nouns, wears=wears)}
    # The spec also lists what must be seen ("longsword", "visible weapon"); the painter reads those lists too. A list
    # the contract wants non-empty keeps its entries when every one of them is about a carried thing.
    for field in ("silhouette", "locked_features", "gameplay_readability"):
        entries = [item for item in getattr(spec, field) if not names_carried(item, [*nouns, "weapon"])]
        if entries:
            update[field] = entries
    return spec.model_copy(update=update)


def painted_spec(full: dict[str, Any], body) -> dict[str, Any]:
    """The spec D8 paints from when the weapons and shields are made on their own: the full spec's record with the
    body's words. The body is what is painted and the carried things are not on it; the painter draws every thing its
    prompt names, and a knight's bare body was painted from words about his longsword and shield (19 December)."""
    fields = ("description", "silhouette", "locked_features", "gameplay_readability")
    return {**full, **{field: getattr(body, field) for field in fields},
            "equipment": [item.model_dump(mode="json") for item in body.equipment]}
FLOATING_SHARE = 0.02     # of a character's mesh, at most, more than 3% of its height away from the body


def floating_parts_failure(metrics: dict[str, Any]) -> str | None:
    """A character whose parts float apart is the generator's failure, and cleanup cannot join it: a robot came as 13
    pieces with its head and feet 5 to 12% of its height away, a skeleton warrior with his legs loose (19 December). Real
    pieces touch (a robe and its shoes, a body and its bow, a knight's 2.4% gap) and pass."""
    share = float(metrics.get("floating_share") or 0.0)
    if share <= FLOATING_SHARE:
        return None
    return (f"parts float apart: {share:.0%} of the mesh is more than 3% of the height away from the body "
            f"(widest gap {float(metrics.get('piece_gap_h') or 0.0):.0%} of the height); generate it again")
WHOLE_BODY_SHARE = 0.985  # of the faces in the largest piece: above it, the rest is specks


def cleanup_component_policy(deformable: bool, isosurface: bool, largest_fraction: float) -> str:
    """What cleanup does with a mesh's loose pieces, when nothing has asked for a policy.

    A character keeps only its largest piece when that is nearly all of it. When it is not, the other pieces are real (a
    robe's shoes, a held bow, a skeleton's own bones: its largest piece was a third of its faces), and only specks are
    dropped: asking for the largest alone first failed the visual budget and cost a try every time (18 December)."""
    if deformable:
        return "keep_largest" if largest_fraction >= WHOLE_BODY_SHARE else "drop_fragments"
    return "drop_fragments" if isosurface else "none"


MOST_OF_BODY_SHARE = 0.5   # keeping only the largest piece must keep at least this share of the faces


def allowed_component_policy(policy: str, largest_fraction: float) -> str:
    """The policy that was asked for, unless it would throw most of the mesh away. The optimizer asked for the largest piece alone
    of a samurai that came as 1,073 shells; the largest held 1% of the faces, and a scrap of cloth went on as the character
    (21 December). Specks are dropped instead."""
    return "drop_fragments" if policy == "keep_largest" and largest_fraction < MOST_OF_BODY_SHARE else policy


@dataclass
class _Measured:
    """A stage's measured checks: failures reject without asking the model."""

    failures: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    results: list = field(default_factory=list)
    values: Any = None

    def review(self, stage: StudioStageState, evidence_id: str) -> StudioQwenReview:
        passed = not self.failures
        return StudioQwenReview(
            review_id=f"{stage.stage_id.lower()}.measured.iteration-{stage.iteration:02d}",
            stage_id=stage.stage_id,
            iteration=stage.iteration,
            summary=(f"Topology gates and all {len(self.results)} measured checks passed." if passed
                     else "Measured checks failed: " + "; ".join(self.failures)[:700]),
            issues=self.failures[:6],
            recommended_changes=[] if passed else ["Change the reconstruction so the measured requirement holds."],
            candidate_ranking=[evidence_id],
            recommended_evidence_id=evidence_id,
            confidence=0.99,
            hard_requirements_satisfied=passed,
            request_human_review=False,
        )


class _VramHandoff:
    """One fail-closed lease around every heavyweight HTTP inference call.

    The Studio already assumes one GPU-heavy stage at a time, and that is
    enough on a 24 GB card. It is not enough on 8 GB, because D1 alternates
    *within* one stage: Qwen plans the prompts, ComfyUI renders, Qwen
    critiques the renders. Measured on an RTX 3080 Laptop (8 GB), an idle
    ComfyUI plus a resident 8B reviewer leaves 250 MiB free, ollama spills to
    CPU, and D1's planning call exceeds even a 600 s timeout. Freeing both
    services returns ~7 GB, so the capacity is there -- it just has to be
    handed over rather than shared.

    The old handoff swallowed unload errors and then launched anyway. That is
    precisely how a nominally GPU run spills to CPU or OOMs. In a GPU-only
    policy, unload, live-memory measurement, and workflow device validation
    are admission conditions. ``prefer_gpu`` retains an explicit degraded
    mode for machines without supported telemetry.
    """

    _COMFY_REQUIRED_GB = {
        "z_image_turbo": 6.5,
        "qwen_image_2512": 6.5,
        "qwen_image_edit_2511": 6.5,
        "sdxl": 5.8,
        "hunyuan3d": 6.0,
    }

    @staticmethod
    @trace.timed("vram", "free_comfy")
    def _free_comfy(comfy_url: str) -> None:
        request = urllib.request.Request(
            comfy_url.rstrip("/") + "/free",
            data=json.dumps({"unload_models": True, "free_memory": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        urllib.request.urlopen(request, timeout=20).close()

    @staticmethod
    @trace.timed("vram", "free_reviewer")
    def _free_llm(localdeploy_url: str, model: str) -> None:
        if cloud_provider(localdeploy_url):
            return
        # Ollama's own endpoint, not the OpenAI-compatible one: keep_alive=0
        # is how a model is asked to unload immediately.
        root = localdeploy_url.rstrip("/")
        if root.endswith("/v1"):
            root = root[: -len("/v1")]
        request = urllib.request.Request(
            root + "/api/generate",
            data=json.dumps({"model": model, "keep_alive": 0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(request, timeout=20).close()
        except urllib.error.HTTPError as exc:
            # LocalDeploy's OpenAI endpoint can proxy Ollama, but its unload
            # API lives on the gateway rather than under Ollama's /api.
            endpoint = urllib.parse.urlparse(root)
            if exc.code != 404 or endpoint.hostname not in {"127.0.0.1", "::1", "localhost"} or endpoint.port == 11434:
                raise
            request = urllib.request.Request(
                root + "/models/stop",
                data=json.dumps({"model": model}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=20) as response:
                stopped = json.load(response)
            if not stopped.get("success"):
                raise RuntimeError("The reviewer gateway could not unload the selected model.")

    @staticmethod
    def _admission_advice(original: str, required_gb: float, margin_gb: float) -> str:
        """Turn a bare admission refusal into something the operator can act on.

        "GPU memory did not recover within 60s; last free VRAM was 0.601 GiB"
        is true and unusable: it names neither how much was needed nor what
        is holding the card. On a laptop GPU the answer is usually the
        desktop itself -- a browser, an editor, and a vendor overlay can
        hold 2-3 GB of an 8 GB card before any model loads, which is enough
        to make every image backend permanently unadmittable.
        """
        needed = required_gb + margin_gb
        detail = [original, f"This step needs {needed:.2f} GB free ({required_gb:.2f} GB + {margin_gb:.2f} GB margin)."]
        snapshot = None
        try:
            snapshot = gpu_memory_snapshot()
        except Exception:
            snapshot = None
        device = (snapshot or {}).get("device") or {}
        if device:
            total = float(device.get("total_gb") or 0)
            free = float(device.get("free_gb") or 0)
            if total:
                held = total - free
                detail.append(
                    f"The card has {total:.2f} GB total and {free:.2f} GB free right now, "
                    f"so {held:.2f} GB is held by other processes."
                )
                if needed > total:
                    detail.append(
                        "That is more than the card's entire capacity, so this backend cannot run "
                        "on this GPU at any desktop load. Choose a smaller concept backend."
                    )
                elif held > 0.5:
                    detail.append(
                        "Close GPU-using applications (a browser, an editor, or a vendor overlay are "
                        "the usual holders) and resume, or choose a smaller concept backend. "
                        "The System page lists what this machine can actually reach."
                    )
        return " ".join(detail)

    @staticmethod
    def _endpoint(run: StudioRun, service: str) -> tuple[str, str, str]:
        """(display name, health URL, remedy) for the service a call will use."""
        if service == "comfy":
            base = run.comfy_url.rstrip("/")
            return (
                "ComfyUI",
                f"{base}/system_stats",
                "Start ComfyUI: python main.py --listen 127.0.0.1 --port 8188 "
                "--reserve-vram 0.75 --preview-method none",
            )
        base = run.localdeploy_url.rstrip("/")
        return ("The reviewer model", f"{base}/models", "Start Ollama: ollama serve")

    @staticmethod
    def _reachable(url: str, timeout: float = 2.0) -> bool:
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                return response.status == 200
        except Exception:
            return False

    @staticmethod
    def _service_is_absent(exc: BaseException) -> bool:
        """True only when the unload call failed because nothing is listening.

        This is not a relaxation of the fail-closed admission contract, and
        the distinction is the whole point. The handoff exists to guarantee
        one postcondition -- the *other* service is not holding VRAM when
        this one loads. A service that refused the TCP connection is not
        running, therefore holds no VRAM, therefore already satisfies that
        postcondition. Failing the stage there reports a memory-safety
        violation that provably cannot exist, which is what turned "ComfyUI
        is not installed yet" into a D0 stage failure carrying a raw
        WinError 10061.

        Two cases are deliberately excluded and still fail closed:

        - an HTTPError means the service answered and *refused* to unload,
          which is a real admission failure;
        - a timeout means the service is listening but not responding, and
          a hung service may well still be resident and holding memory --
          exactly the condition this handoff protects against.

        The live-telemetry admission checks below (wait_for_free_vram and
        admit_gpu_memory) are untouched and still gate on measured free
        memory, so a machine that really is short on VRAM still fails here.
        """
        if isinstance(exc, urllib.error.HTTPError):
            return False
        reason = getattr(exc, "reason", exc)
        return isinstance(reason, ConnectionError)

    class _Proxy:
        def __init__(self, inner: Any, run: StudioRun, lease_root: Path, service: str) -> None:
            self._inner = inner
            self._run = run
            self._lease_root = lease_root
            self._service = service

        def _resident_gb(self) -> float:
            """How much VRAM the service this call targets already holds.

            Only measurable for the reviewer, whose server reports per-model
            residency. ComfyUI exposes no equivalent per-model figure, so its
            side returns 0 and keeps demanding the full envelope -- the
            conservative direction, and harmless because the handoff unloads
            ComfyUI before a reviewer call anyway.
            """
            if self._service != "qwen":
                return 0.0
            root = self._run.localdeploy_url.rstrip("/")
            if root.endswith("/v1"):
                root = root[: -len("/v1")]
            try:
                with urllib.request.urlopen(root + "/api/ps", timeout=4) as response:
                    payload = json.loads(response.read().decode("utf-8"))
            except Exception:
                return 0.0
            resident = 0.0
            for item in (payload or {}).get("models") or []:
                if str(item.get("name")) != self._run.model:
                    continue
                size = item.get("size_vram")
                if isinstance(size, (int, float)):
                    resident += float(size) / (1024**3)
            return resident

        def __getattr__(self, name: str) -> Any:
            attribute = getattr(self._inner, name)
            if not callable(attribute):
                return attribute

            def wrapped(*args: Any, **kwargs: Any) -> Any:
                if self._service == "qwen" and cloud_provider(self._run.localdeploy_url):
                    return attribute(*args, **kwargs)
                heavyweight = self._service == "qwen" or name == "generate"
                if not heavyweight:
                    return attribute(*args, **kwargs)
                workflow = kwargs.get("workflow") if self._service == "comfy" else None
                if (
                    self._run.device_policy in {"gpu_compute_only", "strict_device_only"}
                    and isinstance(workflow, dict)
                ):
                    cpu_nodes = explicit_cpu_nodes(workflow)
                    if cpu_nodes:
                        raise RuntimeError(
                            "GPU-compute-only policy rejected a ComfyUI workflow with explicit CPU "
                            f"inference nodes: {cpu_nodes}"
                        )
                    # The same policy, applied to the server rather than the
                    # graph. A ComfyUI started with --lowvram/--novram/--cpu
                    # offloads weights to system RAM: nothing fails, it just
                    # streams over PCIe, which is the silent CPU fallback
                    # this policy forbids. Checked here so it can never be
                    # reintroduced by however ComfyUI happens to be launched.
                    offload = _VramHandoff._comfy_offload_flags(self._run.comfy_url)
                    if offload:
                        raise RuntimeError(
                            f"GPU-compute-only policy rejected ComfyUI: it is running with "
                            f"{' '.join(offload)}, which streams model weights from system RAM "
                            "instead of keeping them on the GPU. Restart it without those flags "
                            "(--reserve-vram is fine), or set [studio_defaults].device_policy = "
                            '"prefer_gpu" to accept the slowdown deliberately.'
                        )
                required = (
                    reviewer_vram_requirement(self._run.model) or 4.0
                    if self._service == "qwen"
                    else _VramHandoff._comfy_required(self._run, workflow)
                )
                # Confirm the service exists before spending up to a minute
                # waiting for GPU memory on its behalf. An absent ComfyUI
                # used to surface as "GPU memory did not recover within 60s",
                # which names the wrong problem entirely and hides the one
                # thing the operator can act on. A refused loopback
                # connection costs microseconds, so this is free when the
                # service is up.
                name_, health_url, remedy = _VramHandoff._endpoint(self._run, self._service)
                if not _VramHandoff._reachable(health_url):
                    raise RuntimeError(
                        f"{name_} is not reachable at {health_url}, so this stage cannot run. {remedy}"
                    )
                lease = GpuLease(
                    self._lease_root,
                    run_id=self._run.run_id,
                    worker_id=f"studio.{self._service}",
                )
                lease.acquire(timeout_seconds=max(30, self._run.llm_timeout_seconds))
                try:
                    if self._run.vram_handoff:
                        try:
                            if self._service == "qwen":
                                # Evict ComfyUI only when the reviewer will
                                # not otherwise fit. Unconditional eviction
                                # made D1 pathological: ComfyUI re-staged
                                # ~5.9 GB from disk before every subsequent
                                # render, measured at 8m52s of model
                                # initialization for 30s of actual sampling,
                                # on a stage that renders six candidates and
                                # alternates with the reviewer between each.
                                snapshot = gpu_memory_snapshot() or {}
                                free_now = float(
                                    (snapshot.get("device") or {}).get("free_gb") or 0
                                )
                                needed = required + self._run.gpu_safety_margin_gb
                                if free_now < needed:
                                    _VramHandoff._free_comfy(self._run.comfy_url)
                            else:
                                _VramHandoff._free_llm(self._run.localdeploy_url, self._run.model)
                        except Exception as exc:
                            if (
                                self._run.device_policy != "prefer_gpu"
                                and not _VramHandoff._service_is_absent(exc)
                            ):
                                raise
                    # Memory this service ALREADY holds is its own allocation,
                    # not competition for it. Without this the reviewer waits
                    # for room to load a model that is already loaded: with
                    # qwen3-vl:4b resident at 3.94 GB and 0.42 GB free, the
                    # gate demanded 4.35 GB free *for that same model* and
                    # timed out every time. Deducting what is already resident
                    # is not a weakening -- an unloaded model still has to
                    # prove its full envelope fits.
                    outstanding = max(0.0, required - self._resident_gb())
                    # ComfyUI's own --reserve-vram already holds back driver
                    # headroom. Studio's safety margin serves the same
                    # purpose, so demanding both reserved it twice and
                    # refused renders that fit with room to spare.
                    margin = self._run.gpu_safety_margin_gb
                    self_reported: float | None = None
                    if self._service == "comfy":
                        margin = max(
                            0.0, margin - _VramHandoff._comfy_reserved_gb(self._run.comfy_url)
                        )
                        self_reported = _VramHandoff._comfy_free_gb(self._run.comfy_url)
                    if self_reported is not None:
                        # ComfyUI is the process that will allocate, and it
                        # counts its own reusable pools. Take its answer
                        # rather than the driver's, which cannot see them.
                        if self_reported < outstanding + margin:
                            raise GpuMemoryAdmissionError(
                                _VramHandoff._admission_advice(
                                    f"ComfyUI reports only {self_reported:.2f} GiB allocatable",
                                    outstanding,
                                    margin,
                                )
                            )
                        return attribute(*args, **kwargs)
                    if self._run.vram_handoff and self._run.device_policy != "prefer_gpu":
                        if outstanding > 0:
                            try:
                                wait_for_free_vram(
                                    outstanding,
                                    safety_margin_gb=margin,
                                    timeout_seconds=self._run.gpu_unload_timeout_seconds,
                                )
                            except GpuMemoryAdmissionError as exc:
                                raise GpuMemoryAdmissionError(
                                    _VramHandoff._admission_advice(
                                        str(exc), outstanding, margin
                                    )
                                ) from exc
                    # Nothing to admit when the service already holds its
                    # whole envelope: there is no new allocation to prove
                    # fits. Demanding the driver-headroom margin anyway
                    # refused a resident reviewer over 0.02 GB -- the same
                    # model that had just completed D0 on that exact card.
                    # The margin protects a *load*; this call performs none.
                    if outstanding > 0:
                        try:
                            admit_gpu_memory(
                                outstanding,
                                safety_margin_gb=margin,
                                require_measurement=self._run.device_policy != "prefer_gpu",
                            )
                        except GpuMemoryAdmissionError as exc:
                            raise GpuMemoryAdmissionError(
                                _VramHandoff._admission_advice(
                                    str(exc), outstanding, margin
                                )
                            ) from exc
                    return attribute(*args, **kwargs)
                finally:
                    lease.release()

            return wrapped

    # How much of a model ComfyUI actually keeps resident, by the memory
    # mode it was launched with. The envelopes above describe the default
    # mode, where the whole model is loaded to the device. --lowvram and
    # --novram stream weights block by block, so peak residency is a
    # fraction of the file: refusing a job on the full-load figure while
    # ComfyUI is streaming rejects work the GPU can comfortably do.
    # Measured from ComfyUI's own reported argv rather than assumed, so a
    # relaunch in a different mode is picked up without touching config.
    _COMFY_MODE_FRACTION = {"--novram": 0.25, "--lowvram": 0.45, "--highvram": 1.0, "--gpu-only": 1.0}

    @staticmethod
    def _comfy_mode_fraction(comfy_url: str) -> float:
        try:
            with urllib.request.urlopen(
                comfy_url.rstrip("/") + "/system_stats", timeout=4
            ) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except Exception:
            return 1.0
        argv = [str(item) for item in (payload.get("system") or {}).get("argv") or []]
        for flag, fraction in _VramHandoff._COMFY_MODE_FRACTION.items():
            if flag in argv:
                return fraction
        return 1.0

    # ComfyUI launch flags that move weights off the GPU. Under a
    # GPU-only device policy these are exactly the "silent CPU inference"
    # the policy exists to forbid: the run still completes, so nothing
    # fails, it just streams weights across PCIe and takes forever --
    # measured here at 8m52s of model initialization for 30s of sampling,
    # against 45s for the same render with the model resident.
    _COMFY_CPU_OFFLOAD_FLAGS = ("--cpu", "--novram", "--lowvram")

    @staticmethod
    def _comfy_offload_flags(comfy_url: str) -> list[str]:
        try:
            with urllib.request.urlopen(
                comfy_url.rstrip("/") + "/system_stats", timeout=4
            ) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except Exception:
            return []
        argv = [str(item) for item in (payload.get("system") or {}).get("argv") or []]
        return [flag for flag in _VramHandoff._COMFY_CPU_OFFLOAD_FLAGS if flag in argv]

    @staticmethod
    def _comfy_free_gb(comfy_url: str) -> float | None:
        """ComfyUI's own view of the VRAM it can allocate, or None.

        For a ComfyUI render this is the authoritative number and the
        driver's is not: after a render ComfyUI keeps a CUDA context and
        allocator pools that nvidia-smi still counts as used, but which
        ComfyUI reuses for the next render without asking the driver for
        anything. Gating that render on driver-free memory demands the same
        capacity twice and refuses a second render that the first one
        proved fits -- observed here as a failure on concept 2 of 6 with
        the reviewer already unloaded and nothing else on the card.
        """
        try:
            with urllib.request.urlopen(
                comfy_url.rstrip("/") + "/system_stats", timeout=4
            ) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except Exception:
            return None
        for device in payload.get("devices") or []:
            free = device.get("vram_free")
            if isinstance(free, (int, float)):
                return float(free) / (1024**3)
        return None

    @staticmethod
    def _comfy_reserved_gb(comfy_url: str) -> float:
        """ComfyUI's own --reserve-vram, which is driver headroom it already
        holds back. Studio's safety margin exists for the same purpose, so
        counting both makes the requirement 1.5 GB of headroom on an 8 GB
        card and refuses jobs that fit."""
        try:
            with urllib.request.urlopen(
                comfy_url.rstrip("/") + "/system_stats", timeout=4
            ) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except Exception:
            return 0.0
        argv = [str(item) for item in (payload.get("system") or {}).get("argv") or []]
        if "--reserve-vram" in argv:
            index = argv.index("--reserve-vram")
            if index + 1 < len(argv):
                try:
                    return float(argv[index + 1])
                except ValueError:
                    return 0.0
        return 0.0

    @staticmethod
    def _comfy_required(run: StudioRun, workflow: Any) -> float:
        base = _VramHandoff._COMFY_REQUIRED_GB.get(run.concept_backend, 6.0)
        if isinstance(workflow, dict):
            if any(node.get("class_type") == "Hunyuan3Dv2Conditioning" for node in workflow.values()):
                base = _VramHandoff._COMFY_REQUIRED_GB["hunyuan3d"]
            else:
                names = " ".join(
                    str(value)
                    for node in workflow.values()
                    for value in (node.get("inputs") or {}).values()
                    if isinstance(value, str)
                ).lower()
                if "z_image" in names:
                    base = _VramHandoff._COMFY_REQUIRED_GB["z_image_turbo"]
                elif "qwen_image" in names:
                    base = _VramHandoff._COMFY_REQUIRED_GB["qwen_image_2512"]
        return base * _VramHandoff._comfy_mode_fraction(run.comfy_url)

    @classmethod
    def wrap_qwen(cls, inner: Any, run: StudioRun, lease_root: Path) -> Any:
        return cls._Proxy(inner, run, lease_root, "qwen")

    @classmethod
    def wrap_comfy(cls, inner: Any, run: StudioRun, lease_root: Path) -> Any:
        return cls._Proxy(inner, run, lease_root, "comfy")


_UPLOAD_LABELS = {
    "begin": "Preparing your uploaded candidate.",
    "folder": "manual_upload",
    "evidence": "candidate-upload-01",
    "alpha_label": "Deterministic geometry-ready alpha for your uploaded candidate",
    "operation": "human_uploaded_image",
    "strategy": "human_upload_v1",
    "backend": "human_upload",
    "candidate_label": "Your uploaded candidate, iteration {iteration}",
    "board_file": "previous_vs_uploaded_candidate.png",
    "board_id": "manual-upload-comparison-board",
    "board_label": "Uploaded candidate comparison, iteration {iteration}",
    "reviewing": "Qwen critic is reviewing your uploaded candidate against the typed contract.",
    "review_prefix": "manual-upload",
    "review_unavailable": "Your uploaded candidate was processed, but the Qwen critic did not complete.",
    "review_id": "manual-upload-review",
    "review_label": "Qwen review of your uploaded candidate, iteration {iteration}",
    "ready": "Your uploaded candidate and Qwen review are ready for approval or rejection.",
    "event": "manual_image_upload_ready",
}
_SOURCE_LABELS = {
    "begin": "Preparing your reference image.",
    "folder": "source_image",
    "evidence": "candidate-source-01",
    "alpha_label": "Deterministic cutout of your reference image",
    "operation": "source_image",
    "strategy": "source_image_v1",
    "backend": "source_image",
    "candidate_label": "Your reference image, iteration {iteration}",
    "board_file": "previous_vs_reference_image.png",
    "board_id": "source-image-comparison-board",
    "board_label": "Reference image comparison, iteration {iteration}",
    "reviewing": "Qwen is checking your reference image against the typed contract.",
    "review_prefix": "source-image",
    "review_unavailable": "Your reference image was processed, but the Qwen critic did not complete.",
    "review_id": "source-image-review",
    "review_label": "Qwen review of your reference image, iteration {iteration}",
    "ready": "Your reference image and Qwen review are ready for approval or rejection.",
    "event": "source_image_ready",
}



PAINT_TOO_WEAK = "paint_did_not_materially_change_surface"     # bake_surface.py's gate: the painted views match the unpainted
REPAINT_DENOISE = 0.8                                           # stage_optimizer's "surface.repaint"; the bake's default is 0.44


def _stronger_paint(command: list[str]) -> list[str] | None:
    """``command`` (the D8 bake) with the painter allowed to change the colour as far as a repaint does, or ``None`` when it
    already was. The default 0.44 left a mage's red robe grey (live W6b, 16 December): the gate failed, and a hard failure
    reached no review and no retry."""
    out = [str(part) for part in command]
    if "--denoise" in out:
        at = out.index("--denoise") + 1
        if float(out[at]) >= REPAINT_DENOISE:
            return None
        out[at] = str(REPAINT_DENOISE)
    else:
        out += ["--denoise", str(REPAINT_DENOISE)]
    if "--force" not in out:
        out.append("--force")
    return out


_BOARD_FRAMES = 5     # moments of each action on the board; the moving pictures use every frame rendered


def _sampled(files: list[str], count: int = _BOARD_FRAMES) -> list[str]:
    """``count`` evenly spaced frames (all of them when there are no more than that)."""
    if len(files) <= count:
        return files
    return [files[round(k * (len(files) - 1) / (count - 1))] for k in range(count)]


def action_board(frames: Path, index: dict[str, Any], target: Path, labels: dict[str, dict[str, Any]] | None = None,
                 *, views: dict[str, Path] | None = None) -> Path:
    """Show the verified turnarounds above the motion rows so the final judge sees the back too."""
    import textwrap

    from PIL import Image, ImageDraw

    size = int(index.get("size", 384))
    actions = {name: _sampled(files) for name, files in index.get("actions", {}).items() if files}
    if not actions:
        raise RuntimeError("the delivered character has no action to show")
    columns = max(len(views or {}), max(len(files) for files in actions.values()))
    label = 300 if labels else 150
    board = Image.new("RGB", (label + columns * size, (len(actions) + bool(views)) * size), (23, 26, 31))
    draw = ImageDraw.Draw(board)
    if views:
        draw.text((12, 14), "Delivered model", fill=(235, 235, 235))
        for column, (name, path) in enumerate(views.items()):
            x = label + column * size
            with Image.open(path) as image:
                board.paste(image.convert("RGB").resize((size, size)), (x, 0))
            draw.text((x + 5, 5), name, fill=(235, 235, 235))
    for row, (name, files) in enumerate(sorted(actions.items()), start=int(bool(views))):
        entry = (labels or {}).get(name)
        lines = [part for text in caption(entry) for part in textwrap.wrap(text, 40)] if entry else [name]
        for number, text in enumerate(lines[: max(1, size // 16 - 1)]):
            draw.text((12, row * size + 14 + number * 15), text, fill=(235, 235, 235))
        for column, file in enumerate(files):
            board.paste(Image.open(frames / file).convert("RGB").resize((size, size)), (label + column * size, row * size))
    target.parent.mkdir(parents=True, exist_ok=True)
    board.save(target)
    return target


def _moving_pictures(frames: Path, index: dict[str, Any], labels: dict[str, dict[str, Any]], folder: Path) -> dict[str, Path]:
    """One moving picture (WebP) for each action, at the clip's own speed where its length is known."""
    from PIL import Image

    made: dict[str, Path] = {}
    for name, files in sorted(index.get("actions", {}).items()):
        if not files:
            continue
        images = [Image.open(frames / file).convert("RGB") for file in files]
        seconds = (labels.get(name) or {}).get("seconds") or 3.0
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f"{name}.webp"
        images[0].save(target, format="WEBP", save_all=True, append_images=images[1:],
                       duration=max(40, int(seconds * 1000 / len(images))), loop=0, quality=70)
        made[name] = target
    return made


def glb_summary(path: Path) -> dict[str, Any]:
    """Skins, joints, animation names, vertex colours and triangles of a GLB, read from its JSON chunk."""
    import struct

    try:
        with Path(path).open("rb") as stream:
            header = stream.read(20)
            if len(header) < 20 or header[:4] != b"glTF" or header[16:20] != b"JSON":
                return {}
            document = json.loads(stream.read(struct.unpack("<I", header[12:16])[0]))
    except (OSError, ValueError, struct.error):
        return {}
    primitives = [primitive for mesh in document.get("meshes", []) for primitive in mesh.get("primitives", [])]
    accessors = document.get("accessors", [])

    def triangles(primitive: dict) -> int:
        index = primitive.get("indices")
        count = accessors[index]["count"] if index is not None else accessors[primitive["attributes"]["POSITION"]]["count"]
        return int(count) // 3

    return {"skins": len(document.get("skins", [])), "joints": sum(len(skin.get("joints", [])) for skin in document.get("skins", [])),
            "animations": [animation.get("name", "") for animation in document.get("animations", [])],
            "colours": bool(primitives) and all("COLOR_0" in p.get("attributes", {}) for p in primitives),
            "textured": bool(document.get("images")),
            "triangles": sum(triangles(p) for p in primitives)}


def glb_has_texture(path: Path) -> bool:
    """A GLB whose material has a base-colour texture (read from the JSON chunk)."""
    import struct

    try:
        with Path(path).open("rb") as stream:
            header = stream.read(20)
            if len(header) < 20 or header[:4] != b"glTF" or header[16:20] != b"JSON":
                return False
            document = json.loads(stream.read(struct.unpack("<I", header[12:16])[0]))
    except (OSError, ValueError, struct.error):
        return False
    return bool(document.get("images")) and any(
        "baseColorTexture" in (material.get("pbrMetallicRoughness") or {}) for material in document.get("materials", []))


def glb_has_vertex_colours(path: Path) -> bool:
    """A GLB whose every mesh primitive has COLOR_0 (read from the JSON chunk; no mesh is loaded)."""
    import struct

    try:
        with path.open("rb") as stream:
            header = stream.read(20)
            if len(header) < 20 or header[:4] != b"glTF" or header[16:20] != b"JSON":
                return False
            document = json.loads(stream.read(struct.unpack("<I", header[12:16])[0]))
    except (OSError, ValueError, struct.error):
        return False
    primitives = [primitive for mesh in document.get("meshes", []) for primitive in mesh.get("primitives", [])]
    return bool(primitives) and all("COLOR_0" in primitive.get("attributes", {}) for primitive in primitives)


def _retire_chain_of_another_rig(chain_root: Path, target: Path) -> Path | None:
    """The motion chain resumes its own folder from stage to stage (D7, D8, D9) and refuses a rig it did not start with. A
    revision that goes back to D1 and rebuilds the mesh gives a new rig: the old chain is set aside, its evidence kept, and the
    chain starts fresh (live W6b, 16 December: a dwarf finished D10, was sent back for a new concept, and stopped at D7 with
    "resume refused: target or motion-source hash changed")."""
    status = chain_root / "pipeline_status.json"
    if not status.is_file():
        return None
    try:
        prior = json.loads(status.read_text(encoding="utf-8")).get("target_sha256")
    except (OSError, ValueError):
        return None
    if prior == sha256_file(target):
        return None
    number = 1
    while (aside := chain_root.with_name(f"{chain_root.name}.superseded-{number:02d}")).exists():
        number += 1
    chain_root.rename(aside)
    return aside


class StudioCoordinator(AutonomyMixin, RequirementsMixin, CharacterCardMixin):
    """Runs one GPU-heavy Studio stage at a time and stops at every human gate."""

    def __init__(
        self,
        store: StudioStore,
        *,
        qwen_factory=None,
        comfy_factory=None,
        worker_executor=None,
        script_runner=None,
        optimizer_factory=None,
        executor: ThreadPoolExecutor | None = None,
    ) -> None:
        self.store = store
        real_qwen = qwen_factory is None
        real_comfy = comfy_factory is None
        if script_runner is None:
            # Scripts inherit this process's environment: in WSL, have Blender draw on the GPU.
            os.environ.update(wsl_gpu_drawing_environment(os.environ))
        # Whether this coordinator drives real local services or injected
        # fakes. missing_services() needs to know: probing loopback is the
        # right precondition for a real run and meaningless for a test that
        # supplies its own providers.
        self._real_qwen = real_qwen
        self._real_comfy = real_comfy
        self._qwen_factory = qwen_factory or (
            lambda run: StudioQwen(
                base_url=run.localdeploy_url,
                model=run.model,
                spec_strategy=run.spec_strategy,
                timeout_seconds=run.llm_timeout_seconds,
            )
        )
        self._comfy_factory = comfy_factory or (lambda run: StudioComfyClient(run.comfy_url))
        # On a small card the reviewer LLM and the image model cannot both be
        # resident, and D1 alternates between them within a single stage. See
        # _VramHandoff: these wrappers evict the *other* service before each
        # call when run.vram_handoff is on.
        inner_qwen, inner_comfy = self._qwen_factory, self._comfy_factory
        lease_root = self.store.workspace / "scheduler"
        self._qwen_factory = lambda run: (
            _VramHandoff.wrap_qwen(inner_qwen(run), run, lease_root)
            if real_qwen and (run.vram_handoff or run.device_policy != "prefer_gpu")
            else inner_qwen(run)
        )
        self._comfy_factory = lambda run: (
            _VramHandoff.wrap_comfy(inner_comfy(run), run, lease_root)
            if real_comfy and (run.vram_handoff or run.device_policy != "prefer_gpu")
            else inner_comfy(run)
        )
        # D2-D5/D9's typed subprocess worker protocol (blender, trellis2.4b, ...),
        # injectable the same way qwen_factory/comfy_factory are. None (the
        # default) means _execute_worker does what it always has: read
        # config.local.toml and run a real subprocess via WorkerManager. A
        # test supplies a callable(worker_id, request, *, timeout_seconds) ->
        # ExternalWorkerResponse instead, exactly like FakeQwen/FakeComfy.
        self._worker_executor = worker_executor
        # The judge-and-optimizer loop (see stage_optimizer.py). None builds the real one for a coordinator that
        # drives real services and disables it for injected fakes, so a deterministic test never reaches a model.
        self._init_optimizer(optimizer_factory, real_qwen)
        # Measured geometry checks decide D2/D3/D10 before the model is asked. Off for injected fakes, whose
        # placeholder meshes are not the subject the brief describes.
        self.measured_gates = real_qwen
        # The second, separate subprocess boundary: helper scripts under
        # resources/adapters/ invoked directly (D7's motion chain, D8's surface bake and
        # review, D2's GLB diagnostic) rather than through the typed worker
        # protocol. None means the real subprocess.run. A test supplies a
        # callable(command, *, timeout) -> CompletedProcess-like.
        self._script_runner = script_runner
        # Deterministic provider tests must not depend on, or pay subprocess
        # latency for, the host's GPU tools. Production coordinators use the
        # real service factories and sample at most once per polling interval.
        self._telemetry_enabled = real_qwen or real_comfy
        self._last_gpu_snapshot: dict[str, Any] | None = None
        self._last_gpu_snapshot_at = 0.0
        self._executor = executor or ThreadPoolExecutor(max_workers=1, thread_name_prefix="text2model-studio")
        self._owns_executor = executor is None
        self._lock = threading.Lock()
        self._prepared_assemblies: dict[str, tuple[str, str, str, StudioAssetSpec]] = {}
        self._jobs: dict[str, Future[None]] = {}
        # Runs whose drive loop is active, and runs whose loop was asked to look again while it was finishing.
        self._running: set[str] = set()
        self._rerun_requested: set[str] = set()
        self._active_comfy: dict[str, ComfyProvider] = {}
        self._stop_requested: set[str] = set()

    def close(self) -> None:
        if self._owns_executor:
            self._executor.shutdown(wait=False, cancel_futures=True)

    def submit(self, run_id: str) -> bool:
        with self._lock:
            current = self._jobs.get(run_id)
            if run_id in self._running or (current is not None and not current.done()):
                # The drive loop may already have taken its last look at the run and be on its way out. A decision
                # recorded in that window would otherwise leave the run "running" with nothing driving it, so ask
                # the loop to look once more before it exits (see _drive_until_idle).
                self._rerun_requested.add(run_id)
                return False
            self._stop_requested.discard(run_id)
            self._running.add(run_id)
            self._jobs[run_id] = self._executor.submit(self._drive_until_idle, run_id)
            return True

    def _drive_until_idle(self, run_id: str) -> None:
        """Run the drive loop, and once more if a decision arrived while it was finishing."""
        try:
            while True:
                self._drive(run_id)
                with self._lock:
                    requested = run_id in self._rerun_requested
                    self._rerun_requested.discard(run_id)
                    # Only a run a decision has set going again needs another pass; a failed, blocked or
                    # finished run stays where it is, so a resume click during a stage cannot cause a retry.
                    try:
                        runnable = self.store.load(run_id).state == "running"
                    except Exception:
                        runnable = False
                    if not (requested and runnable) or run_id in self._stop_requested:
                        self._running.discard(run_id)
                        return
        except BaseException:
            with self._lock:
                self._running.discard(run_id)
                self._rerun_requested.discard(run_id)
            raise

    def missing_services(self, settings: dict[str, Any]) -> list[dict[str, str]]:
        """Local services a real run needs that are not answering right now.

        Checked *before* a run is created rather than discovered at D0,
        because a run started without its reviewer cannot reach any gate:
        it fails on its first call and leaves behind a permanently failed
        run that never produced evidence. Returning the remedy alongside
        the name keeps the caller from having to know how each service is
        started.

        Returns an empty list when providers were injected -- a test or an
        embedding caller supplies its own, so loopback readiness says
        nothing about whether that run can proceed.
        """
        wanted: list[tuple[str, str, str, str]] = []
        if self._real_qwen:
            reviewer = str(settings.get("localdeploy_url", "")).rstrip("/")
            if cloud_provider(reviewer):
                try:
                    reviewer_models(reviewer)
                except Exception:
                    return [{"name": "Cloud reviewer", "url": reviewer,
                             "remedy": "Check the connection and API key in Setup."}]
            elif reviewer:
                wanted.append(
                    (
                        "Reviewer model",
                        reviewer,
                        f"{reviewer}/models",
                        "Start the configured reviewer in LocalDeploy or Ollama, or choose a cloud reviewer.",
                    )
                )
        if self._real_comfy:
            comfy = str(settings.get("comfy_url", "")).rstrip("/")
            if comfy:
                wanted.append(
                    (
                        "ComfyUI",
                        comfy,
                        f"{comfy}/system_stats",
                        "Start ComfyUI: python main.py --listen 127.0.0.1 --port 8188 "
                        "--reserve-vram 0.75 --preview-method none",
                    )
                )
        if not wanted:
            return []

        def reachable(url: str) -> bool:
            try:
                with urllib.request.urlopen(url, timeout=2) as response:
                    return response.status == 200
            except Exception:
                return False

        with ThreadPoolExecutor(max_workers=len(wanted)) as pool:
            results = list(pool.map(lambda item: reachable(item[2]), wanted))
        return [
            {"name": name, "url": base, "remedy": remedy}
            for (name, base, _probe_url, remedy), ok in zip(wanted, results)
            if not ok
        ]

    def run_to_stop(self, run_id: str) -> None:
        """Advance one run on the calling thread until it reaches its next
        stopping point (a human gate, completion, failure, or block).

        submit() hands the work to this coordinator's background executor
        because its caller -- an HTTP request handler -- must not block. A
        one-shot CLI invocation has no such request thread to free, and
        blocking is exactly what it wants: Ctrl+C should behave like it does
        for any ordinary call, not leave an orphaned background thread that
        keeps the process alive past its own timeout. This runs the same
        _drive() a submitted job runs, just without the executor indirection.
        """
        with self._lock:
            current = self._jobs.get(run_id)
            if current is not None and not current.done():
                raise RuntimeError(f"a Studio job is already running for {run_id}")
            self._stop_requested.discard(run_id)
        self._drive(run_id)

    def submit_manual_qwen_image(
        self,
        run_id: str,
        prompt: str,
        *,
        seed: int | None = None,
    ) -> bool:
        """Render one human-authored D1 candidate through Qwen Image 2512.

        The direct prompt is intentionally an additional *candidate*, not a
        bypass of the Studio contract.  It is preserved as evidence, expanded
        by the LocalDeploy Qwen prompt worker when available, then reviewed by
        the same Qwen gate critic as ordinary candidates.
        """
        prompt = prompt.strip()
        if len(prompt) < 12:
            raise ValueError("the direct Qwen Image prompt must contain at least 12 characters")
        if seed is not None and seed < 0:
            raise ValueError("the optional seed must be zero or a positive integer")
        # Check the gate precondition here, synchronously, so a request that
        # arrives after the gate has already moved on (a stale second browser
        # tab) is refused with an explanation instead of being accepted and
        # then failing inside the worker thread -- where the failure handler
        # would mark the still-waiting D1 gate "failed".
        run = self.store.load(run_id)
        if run.current_stage != "D1" or run.stage("D1").state != "awaiting_review":
            raise ValueError(
                "a direct Qwen Image render is available only while the D1 concept gate awaits review"
            )
        self._wait_for_finishing_job(run_id)
        with self._lock:
            current = self._jobs.get(run_id)
            if current is not None and not current.done():
                return False
            self._stop_requested.discard(run_id)
            self._jobs[run_id] = self._executor.submit(
                self._run_manual_qwen_image,
                run_id,
                prompt,
                seed,
            )
            return True

    def _wait_for_finishing_job(self, run_id: str) -> None:
        """A drive loop publishes the D1 gate just before it exits; a click in that window waits for the exit.

        Callers have already checked the gate is waiting for review, so a job still alive here is on its way out.
        """
        with self._lock:
            current = self._jobs.get(run_id)
        if current is not None and not current.done():
            try:
                current.result(timeout=10)
            except Exception:
                return

    _MAX_UPLOAD_BYTES = 20 * 1024 * 1024

    def submit_manual_image_upload(self, run_id: str, image_bytes: bytes, filename: str) -> bool:
        """Accept one human-supplied D1 candidate image instead of a generated one.

        Treated as an additional *candidate*, exactly like the direct Qwen
        Image path above: it still has to pass the same deterministic
        chroma/quality gate every generated concept passes, because D2
        depends on that gate's isolated alpha -- not because an upload is
        second-class. An image without a clean, mostly edge-connected green
        background will fail that gate, correctly, the same way a bad
        generated render does, with a specific reason instead of a silent
        bypass; see make_chroma_alpha's own docstring for why this never
        falls back to a learned segmentation model.
        """
        if not image_bytes:
            raise ValueError("no image was uploaded")
        if len(image_bytes) > self._MAX_UPLOAD_BYTES:
            raise ValueError(
                f"uploaded image must be {self._MAX_UPLOAD_BYTES // (1024 * 1024)} MB or smaller"
            )
        try:
            with Image.open(io.BytesIO(image_bytes)) as probe:
                probe.verify()
        except Exception as exc:
            raise ValueError(f"not a readable image file: {type(exc).__name__}: {exc}") from exc
        # Same synchronous precondition check as submit_manual_qwen_image(),
        # for the same reason: refuse a stale request with an explanation
        # instead of accepting it and failing inside the worker thread.
        run = self.store.load(run_id)
        if run.current_stage != "D1" or run.stage("D1").state != "awaiting_review":
            raise ValueError(
                "an uploaded candidate is available only while the D1 concept gate awaits review"
            )
        self._wait_for_finishing_job(run_id)
        with self._lock:
            current = self._jobs.get(run_id)
            if current is not None and not current.done():
                return False
            self._stop_requested.discard(run_id)
            self._jobs[run_id] = self._executor.submit(
                self._run_manual_image_upload,
                run_id,
                image_bytes,
                filename,
            )
            return True

    def busy(self, run_id: str) -> bool:
        with self._lock:
            current = self._jobs.get(run_id)
            return run_id in self._running or (current is not None and not current.done())

    def stopping(self, run_id: str) -> bool:
        with self._lock:
            return run_id in self._stop_requested

    def _register_comfy(self, run_id: str, comfy: ComfyProvider) -> None:
        with self._lock:
            self._active_comfy[run_id] = comfy

    def _clear_comfy(self, run_id: str) -> None:
        with self._lock:
            self._active_comfy.pop(run_id, None)

    def _was_stopped(self, run_id: str) -> bool:
        with self._lock:
            return run_id in self._stop_requested

    def _clear_stop(self, run_id: str) -> None:
        """Retire a stop request once the job it interrupted has ended.

        Without this the flag survives until the *next* submit, so
        stopping() keeps reporting "waiting for the worker to reach a safe
        stop point" at an idle run, and the console contradicts the Resume
        button sitting next to it.
        """
        with self._lock:
            self._stop_requested.discard(run_id)

    def _mark_stopped(self, run_id: str) -> None:
        run = self.store.load(run_id)
        stage = run.stage(run.current_stage)
        stage.state = "blocked"
        stage.error = None
        stage.finished_at = utc_now()
        stage.message = "Stopped by you. Evidence is preserved; use Resume when you are ready to continue."
        run.state = "blocked"
        self.store.event(
            run,
            "human_stopped_job",
            {"stage_id": stage.stage_id, "iteration": stage.iteration},
        )

    def _record_stop_requested(self, run_id: str) -> None:
        for attempt in range(8):
            run = self.store.load(run_id)
            try:
                self.store.event(
                    run,
                    "human_stop_requested",
                    {"stage_id": run.current_stage, "iteration": run.stage(run.current_stage).iteration},
                )
                return
            except StudioConflictError:
                if attempt == 7:
                    raise

    def stop(self, run_id: str) -> tuple[bool, str]:
        """Interrupt only the currently tracked Studio workflow, never an arbitrary process."""
        with self._lock:
            current = self._jobs.get(run_id)
            if current is None or current.done():
                return False, "No Studio job is running for this asset."
            self._stop_requested.add(run_id)
            queued_cancelled = current.cancel()
            comfy = self._active_comfy.get(run_id)
        self._record_stop_requested(run_id)
        if queued_cancelled:
            # The job never started, so no worker thread will reach the
            # finally that normally retires the flag -- retire it here.
            self._mark_stopped(run_id)
            self._clear_stop(run_id)
            return True, "The queued Studio job was cancelled before it reached ComfyUI."
        if comfy is None:
            return True, "Stop requested. The current Studio step will stop before it launches ComfyUI."
        interrupt = getattr(comfy, "interrupt", None)
        if not callable(interrupt):
            return True, "Stop requested. The active adapter cannot interrupt ComfyUI, so Studio will stop at its next safe boundary."
        try:
            interrupt()
        except Exception as exc:
            return True, f"Stop requested; ComfyUI did not acknowledge the interrupt ({type(exc).__name__}: {exc})."
        return True, "Stop requested; ComfyUI was told to interrupt the active Studio workflow."

    def release_comfy_memory(self, run_id: str) -> tuple[bool, str]:
        """Unload ComfyUI models only when this Studio run is idle."""
        if self.busy(run_id):
            return False, "Stop or wait for the active Studio job before releasing ComfyUI model memory."
        run = self.store.load(run_id)
        comfy = self._comfy_factory(run)
        release = getattr(comfy, "free_memory", None)
        if not callable(release):
            return False, "This ComfyUI adapter does not expose memory release controls."
        try:
            release(unload_models=True, free_memory=True)
        except Exception as exc:
            return False, f"ComfyUI did not release memory: {type(exc).__name__}: {exc}"
        stage = run.stage(run.current_stage)
        stage.message = (
            "ComfyUI models and its execution cache were released. The next render will reload the required models."
        )
        self.store.event(
            run,
            "comfy_memory_released",
            {"stage_id": stage.stage_id, "unload_models": True, "free_memory": True},
        )
        return True, "ComfyUI models and execution cache were released."

    def _drive(self, run_id: str) -> None:
        run_root = self.store.run_root(run_id)
        with trace.activate(run_root / "trace.jsonl"):
            if self._real_comfy or self._real_qwen:
                # Probing services costs seconds on a machine without them, and describes nothing for a fake run.
                record_environment(self.store, run_id)
            self._drive_stages(run_id)

    def _drive_stages(self, run_id: str) -> None:
        try:
            while True:
                if self._was_stopped(run_id):
                    self._mark_stopped(run_id)
                    return
                run = self.store.load(run_id)
                previous_state = run.state
                stage = self._next_stage(run)
                if stage is None and run.state == "awaiting_review" and self._apply_gate_policy(run_id):
                    continue
                if stage is None:
                    if run.state == "completed" and previous_state != "completed":
                        self.store.event(run, "run_completed", {"stage_id": "D10"})
                    elif run.state == "blocked" and previous_state != "blocked":
                        self.store.event(run, "run_blocked", {"stage_id": "D10", "reason": "final_approval_missing"})
                    return
                exhausted = self._run_budget_exhausted(run)
                if exhausted and stage.stage_id != "D0":
                    stage.state = "blocked"
                    stage.message = (
                        f"Stopped before {stage.stage_id}: {exhausted}. Continue with a higher limit: "
                        f"text2model-forge make --resume {run_id} --max-minutes <minutes>"
                    )
                    run.state = "blocked"
                    run.current_stage = stage.stage_id
                    self.store.event(run, "run_budget_exhausted", {"stage_id": stage.stage_id, "reason": exhausted})
                    return
                started = time.perf_counter()  # monotonic ticks every ~15 ms on Windows
                try:
                    with trace.span("stage", stage.stage_id) as span:
                        try:
                            if not self._run_stage(run, stage):
                                return
                        finally:
                            # _begin counted this attempt on the same object; no extra read of the run here.
                            span["iteration"] = stage.iteration
                except Exception as exc:
                    # A correction that cannot run is rolled back before the generic retry gets a turn: that one would
                    # replace it with a smaller memory plan the correction does not use.
                    if self._recover_failed_correction(run_id, exc):
                        continue
                    if self._schedule_automatic_retry(run_id, exc):
                        continue
                    raise
                finally:
                    self.store.add_active_seconds(run_id, time.perf_counter() - started)
                if self._was_stopped(run_id):
                    self._mark_stopped(run_id)
                    return
                if self.store.load(run_id).state == "blocked":
                    return
        except Exception as exc:
            if self._was_stopped(run_id):
                self._mark_stopped(run_id)
                return
            run = self.store.load(run_id)
            stage = run.stage(run.current_stage)
            stage.state = "failed"
            stage.error = f"{type(exc).__name__}: {exc}"
            stage.message = "Stage failed. Fix the dependency or use Resume to retry without losing history."
            stage.finished_at = utc_now()
            run.state = "failed"
            self.store.event(
                run,
                "stage_failed",
                {"stage_id": stage.stage_id, "error": stage.error},
            )
        finally:
            self._clear_comfy(run_id)
            self._clear_stop(run_id)

    def _run_stage(self, run: StudioRun, stage: StudioStageState) -> bool:
        """Run one stage. False stops the drive loop (no adapter is connected for the stage)."""
        runner = {
            "D0": self._run_d0, "D1": self._run_d1, "D2": self._run_d2, "D3": self._run_d3, "D4": self._run_d4,
            "D5": self._run_d5, "D6": self._run_d6, "D7": self._run_d7, "D8": self._run_d8, "D9": self._run_d9,
            "D10": self._run_d10,
        }.get(stage.stage_id)
        if runner is None:
            stage.state = "blocked"
            stage.message = (
                "The Studio control contract is ready, but this production adapter has not yet been "
                "connected to the generic character/equipment pipeline."
            )
            run.state = "blocked"
            run.current_stage = stage.stage_id
            self.store.event(run, "stage_blocked", {"stage_id": stage.stage_id, "reason": stage.message})
            return False
        runner(run)
        return True

    def _schedule_automatic_retry(self, run_id: str, error: Exception) -> bool:
        """Retry only transient failures or OOMs with a changed memory plan."""

        run = self.store.load(run_id)
        stage = run.stage(run.current_stage)
        if stage.retry_attempt >= run.automatic_retry_limit:
            return False
        detail = f"{type(error).__name__}: {error}"
        lowered = detail.lower()
        out_of_memory = any(
            token in lowered
            for token in (
                "out of memory",
                "cuda oom",
                "cudnn_status_alloc_failed",
                "memory admission denied",
                "gpu admission denied",
            )
        )
        transient = isinstance(error, StudioComfyError) and any(
            token in lowered for token in ("timed out", "urlerror", "connection", "temporarily", "reset")
        )
        if not out_of_memory and not transient:
            return False
        overrides: dict[str, Any] = {}
        if out_of_memory:
            retry_number = stage.retry_attempt + 1
            if stage.stage_id == "D1":
                scale = 0.8**retry_number
                overrides = {
                    "concept_width": max(512, int(run.concept_width * scale) // 64 * 64),
                    "concept_height": max(640, int(run.concept_height * scale) // 64 * 64),
                    "concept_candidates": max(2, run.concept_candidates - retry_number),
                }
            elif stage.stage_id == "D2":
                current = self._stage_settings(run, "D2")
                overrides = {
                    "octree_resolution": max(
                        128,
                        int(current.get("octree_resolution", 256)) // (2**retry_number),
                    ),
                    "steps": max(12, int(current.get("steps", 20)) - 4 * retry_number),
                }
            elif stage.stage_id in {"D3", "D4", "D9"}:
                current = self._stage_settings(run, stage.stage_id)
                overrides = {
                    "render_size": max(
                        128,
                        int(current.get("render_size", 512)) // (2**retry_number),
                    )
                }
            else:
                return False
        stage.retry_attempt += 1
        stage.retry_reason = detail
        stage.pending_overrides = overrides
        stage.state = "failed"
        stage.error = detail
        stage.message = (
            f"Automatic retry {stage.retry_attempt} of {run.automatic_retry_limit} scheduled"
            + (" with a smaller memory plan." if overrides else " after a transient service failure.")
        )
        run.state = "running"
        self.store.event(
            run,
            "automatic_retry_scheduled",
            {
                "stage_id": stage.stage_id,
                "attempt": stage.retry_attempt,
                "reason": detail,
                "changed_parameters": overrides,
            },
        )
        return True

    @staticmethod
    def _next_stage(run: StudioRun):
        for stage in run.stages:
            if stage.state == "skipped":
                continue
            if stage.state in {"pending", "queued", "rejected", "failed", "blocked"}:
                preceding = run.stages[: run.stages.index(stage)]
                if any(item.state not in {"approved", "skipped"} for item in preceding):
                    return None
                return stage
            if stage.state == "awaiting_review":
                return None
        final = run.stage("D10")
        if final.state != "approved":
            final.state = "blocked"
            final.message = "Final approval is missing. Resume to rebuild the final review gate."
            run.state = "blocked"
            run.current_stage = "D10"
            return None
        run.state = "completed"
        run.current_stage = "D10"
        return None

    def _begin(self, run: StudioRun, stage_id: str, message: str) -> dict[str, Any]:
        """Start one attempt of a stage and return the human-supplied parameter
        overrides that apply to *this* attempt.

        A retry/edit decision parks its overrides on the stage; they are
        consumed here (exactly once, then cleared) so a later automatic
        iteration does not silently keep re-applying a one-off correction.
        """
        stage = run.stage(stage_id)
        retrying_pre_output_failure = stage.state == "failed" and not any(
            item.metrics.get("iteration") == stage.iteration for item in stage.evidence
        )
        stage.state = "running"
        stage.progress = 0.01
        stage.progress_phase = "starting"
        stage.progress_current = 0
        stage.progress_total = 0
        stage.progress_unit = ""
        if not retrying_pre_output_failure:
            stage.iteration += 1
        stage.started_at = utc_now()
        stage.finished_at = None
        stage.error = None
        stage.message = message
        run.state = "running"
        run.current_stage = stage_id
        overrides = dict(stage.pending_overrides)
        stage.pending_overrides = {}
        self.store.event(
            run,
            "stage_started",
            {"stage_id": stage_id, "iteration": stage.iteration, "message": message},
        )
        if overrides:
            self.store.event(
                run,
                "stage_overrides_applied",
                {"stage_id": stage_id, "iteration": stage.iteration, "overrides": overrides},
            )
        return overrides

    def _progress(
        self,
        run: StudioRun,
        stage_id: str,
        value: float,
        message: str,
        *,
        phase: str | None = None,
        current: int | None = None,
        total: int | None = None,
        unit: str | None = None,
    ) -> None:
        stage = run.stage(stage_id)
        stage.progress = value
        stage.message = message
        if phase is not None:
            stage.progress_phase = phase
        if current is not None:
            stage.progress_current = current
        if total is not None:
            stage.progress_total = total
        if unit is not None:
            stage.progress_unit = unit
        snapshot = self._last_gpu_snapshot
        if self._telemetry_enabled and time.monotonic() - self._last_gpu_snapshot_at >= 0.75:
            snapshot = gpu_memory_snapshot()
            self._last_gpu_snapshot = snapshot
            self._last_gpu_snapshot_at = time.monotonic()
        device = ((snapshot or {}).get("device") or {})
        if isinstance(device.get("used_gb"), (int, float)):
            stage.gpu_used_gb = float(device["used_gb"])
        if isinstance(device.get("free_gb"), (int, float)):
            stage.gpu_free_gb = float(device["free_gb"])
        if isinstance(device.get("total_gb"), (int, float)):
            stage.gpu_total_gb = float(device["total_gb"])
        self.store.save(run)

    def _run_manual_qwen_image(self, run_id: str, human_prompt: str, seed: int | None) -> None:
        """Run the direct-prompt Qwen Image 2512 path from the D1 human gate."""
        try:
            run = self.store.load(run_id)
            stage = run.stage("D1")
            if run.current_stage != "D1" or stage.state != "awaiting_review":
                # submit_manual_qwen_image() already checked this; losing the
                # race with a decision recorded in between is not a stage
                # failure, so record it and leave the gate exactly as it is.
                self.store.event(
                    run,
                    "manual_qwen_image_refused",
                    {"stage_id": run.current_stage, "reason": "the D1 concept gate is no longer awaiting review"},
                )
                return
            if run.spec is None:
                raise RuntimeError("D1 requires the compiled D0 specification")

            self._begin(run, "D1", "Preparing your direct prompt for Qwen Image 2512.")
            stage = run.stage("D1")
            iteration = stage.iteration
            attempt_root = (
                self.store.run_root(run.run_id)
                / "D1_concept"
                / f"iteration-{iteration:02d}"
                / "manual_qwen_image"
            )
            actual_seed = seed if seed is not None else secrets.randbelow(2_147_483_647)
            direct_positive, direct_negative = _whole_asset_prompt_guard(
                run.spec,
                human_prompt,
                (
                    "pixel art, retro sprites, 8-bit graphics, voxel blocks, hard black outlines, chibi, "
                    "duplicate people, extra limbs, floating equipment, text, logos, watermark"
                ),
                defer_shield=False,
            )
            backdrop = self._backdrop(run)
            direct_positive, direct_negative = _geometry_ready_backdrop_guard(
                direct_positive,
                direct_negative,
                backdrop,
            )
            # ConceptPlan gives the existing Qwen prompt rewriter the same
            # typed contract as a pipeline-authored candidate.  Pad terse but
            # valid human prompts with neutral rendering requirements rather
            # than silently rejecting a useful instruction.
            if len(direct_positive) < 80:
                direct_positive += " Render one complete original asset in a neutral studio presentation."
            plan = ConceptPlan(
                positive_prompt=direct_positive,
                negative_prompt=direct_negative,
                seeds=[actual_seed, actual_seed + 1],
                rationale="A human-authored direct Qwen Image candidate at the D1 review gate.",
            )
            qwen = self._qwen_factory(run)
            instruction = None
            instruction_error = ""
            effective_prompt = plan.positive_prompt
            effective_negative = plan.negative_prompt
            rewriter = getattr(qwen, "image_edit_instruction", None)
            if callable(rewriter):
                try:
                    instruction = rewriter(
                        run.spec,
                        stage,
                        plan,
                        source_handling="new_text_to_image",
                    )
                    effective_prompt = instruction.prompt
                    effective_negative = instruction.negative_prompt
                    effective_prompt, effective_negative = _geometry_ready_backdrop_guard(
                        effective_prompt,
                        effective_negative,
                        backdrop,
                    )
                except Exception as exc:
                    instruction_error = f"{type(exc).__name__}: {exc}"

            request_path = attempt_root / "manual_qwen_image_request.json"
            _write_json(
                request_path,
                {
                    "schema_version": 1,
                    "human_prompt": human_prompt,
                    "seed": actual_seed,
                    "backend": "qwen_image_2512",
                    "source_handling": "new_text_to_image",
                    "qwen_instruction": instruction.model_dump(mode="json") if instruction else None,
                    "qwen_instruction_error": instruction_error or None,
                },
            )
            self.store.evidence(
                run,
                "D1",
                request_path,
                evidence_id=f"d1-i{iteration:02d}-manual-qwen-image-request",
                label=f"Your direct Qwen Image prompt, iteration {iteration}",
                media_type="application/json",
                metrics={
                    "iteration": iteration,
                    "selectable": False,
                    "role": "human_direct_prompt",
                    "workflow_strategy": "qwen_image_2512_manual_prompt_v1",
                    "seed": actual_seed,
                },
            )
            self._progress(run, "D1", 0.16, "Checking that the native Qwen Image 2512 model is available.")
            comfy = self._comfy_factory(run)
            self._register_comfy(run_id, comfy)
            models_provider = getattr(comfy, "models", None)
            installed_diffusion_models = models_provider("diffusion_models") if callable(models_provider) else []
            installed_text_encoders = models_provider("text_encoders") if callable(models_provider) else []
            installed_vaes = models_provider("vae") if callable(models_provider) else []
            required_models = (
                ("qwen_image_2512_fp8_e4m3fn.safetensors", installed_diffusion_models),
                ("qwen_2.5_vl_7b_fp8_scaled.safetensors", installed_text_encoders),
                ("qwen_image_vae.safetensors", installed_vaes),
            )
            if not all(required in installed for required, installed in required_models):
                raise RuntimeError(
                    "Direct Qwen Image requires the Qwen Image 2512 model, text encoder, and VAE in ComfyUI. "
                    "Run resources/adapters/install_qwen_image_edit_models.py --profile image-2512."
                )
            profile_path = attempt_root / "workflow_profile.json"
            _write_json(
                profile_path,
                {
                    "schema_version": 1,
                    "strategy": "qwen_image_2512_manual_prompt_v1",
                    "backend": "qwen_image_2512",
                    "seed": actual_seed,
                    "human_prompt_preserved": True,
                    "qwen_prompt_rewritten": instruction is not None,
                    "qwen_prompt_rewrite_error": instruction_error or None,
                    "effective_positive_prompt": effective_prompt,
                    "effective_negative_prompt": effective_negative,
                },
            )
            self.store.evidence(
                run,
                "D1",
                profile_path,
                evidence_id=f"d1-i{iteration:02d}-manual-qwen-image-profile",
                label=f"Direct Qwen Image workflow profile, iteration {iteration}",
                media_type="application/json",
                metrics={
                    "iteration": iteration,
                    "selectable": False,
                    "role": "workflow_profile",
                    "workflow_strategy": "qwen_image_2512_manual_prompt_v1",
                },
            )
            self._progress(run, "D1", 0.28, f"Qwen Image 2512 is rendering your direct candidate (seed {actual_seed}).")
            outputs = comfy.generate(
                workflow=qwen_image_2512_workflow(
                    prompt=effective_prompt,
                    negative_prompt=effective_negative,
                    seed=actual_seed,
                    prefix=f"Text2ModelStudio/{run.run_id}/manual/i{iteration:02d}",
                    width=run.concept_width,
                    height=run.concept_height,
                    tiled_vae=run.vae_tiling,
                ),
                destination=attempt_root / "candidate-1",
                timeout_seconds=1200,
            )
            if self._was_stopped(run_id):
                self._mark_stopped(run_id)
                return
            if not outputs:
                raise RuntimeError("Qwen Image 2512 returned no output image")
            image = outputs[0]
            evidence_id = f"d1-i{iteration:02d}-candidate-qwen-image-2512-manual-01"
            alpha_preview = attempt_root / "candidate-1" / "geometry_ready_rgba.png"
            alpha_error = ""
            try:
                alpha_metrics = make_chroma_alpha(image, alpha_preview, key=backdrop)
            except Exception as exc:
                alpha_metrics = {"meaningful_alpha": False}
                alpha_error = f"{type(exc).__name__}: {exc}"
                alpha_preview = None
            quality = assess_concept_image(
                image,
                alpha_preview,
                minimum_score=run.concept_min_quality_score,
            )
            equipment = (
                check_equipment_conformance(qwen, image, run.spec)
                if callable(getattr(qwen, "visual_presence", None))
                else EquipmentConformanceReport(conforms=True)
            )
            if alpha_preview is not None:
                self.store.evidence(
                    run,
                    "D1",
                    alpha_preview,
                    evidence_id=f"{evidence_id}-geometry-ready-alpha",
                    label="Deterministic geometry-ready alpha for your candidate",
                    media_type="image/png",
                    metrics={
                        **alpha_metrics,
                        "iteration": iteration,
                        "selectable": False,
                        "role": "geometry_ready_alpha",
                        "source_evidence_id": evidence_id,
                    },
                )
            construction_metrics, construction_checks, construction_results = ({}, [], [])
            if run.source_image and self._equipment_apart(run):
                construction_metrics, construction_checks, construction_results = self._check_concept_requirements(
                    run, qwen, [], image, alpha_preview, attempt_root,
                    evidence_id=evidence_id, iteration=iteration,
                    usable=equipment.conforms and quality.hard_requirements_satisfied,
                )
            construction_ok = self._construction_view_check(run, construction_results)
            metrics = _image_metrics(image)
            metrics.update(
                {
                    **construction_metrics,
                    "seed": actual_seed,
                    "iteration": iteration,
                    "selectable": equipment.conforms and quality.hard_requirements_satisfied and construction_ok,
                    "construction_view_ok": construction_ok,
                    "operation_id": "human_direct_qwen_image_prompt",
                    "workflow_strategy": "qwen_image_2512_manual_prompt_v1",
                    "concept_backend": "qwen_image_2512",
                    "backdrop": backdrop,
                    "human_prompt": True,
                    "qwen_prompt_rewritten": instruction is not None,
                    "equipment_conformance_ok": equipment.conforms,
                    "equipment_conformance_violations": "; ".join(equipment.violations),
                    **quality.metrics,
                    "quality_reasons": "; ".join(quality.reasons),
                    "alpha_error": alpha_error,
                }
            )
            self.store.evidence(
                run,
                "D1",
                image,
                evidence_id=evidence_id,
                label=f"Your direct Qwen Image candidate, iteration {iteration}",
                media_type="image/png",
                metrics=metrics,
            )
            candidates = [(evidence_id, image, metrics)]
            comparison_board = _concept_comparison_board(
                self.store,
                run,
                stage,
                candidates,
                attempt_root / "previous_vs_direct_candidate.png",
            )
            self.store.evidence(
                run,
                "D1",
                comparison_board,
                evidence_id=f"d1-i{iteration:02d}-manual-qwen-image-comparison-board",
                label=f"Direct Qwen Image comparison, iteration {iteration}",
                media_type="image/png",
                metrics={"iteration": iteration, "selectable": False},
            )
            self._progress(run, "D1", 0.82, "Qwen critic is reviewing your direct candidate against the typed contract.")
            try:
                review = qwen.review_concepts(
                    run.spec,
                    stage,
                    candidates,
                    comparison_board=comparison_board,
                )
            except Exception as exc:
                review = StudioQwenReview(
                    review_id=f"d1.manual-qwen.unavailable-{iteration:02d}",
                    stage_id="D1",
                    iteration=iteration,
                    summary="The direct Qwen Image candidate rendered, but the Qwen critic did not complete.",
                    issues=[f"Qwen critic error: {type(exc).__name__}: {exc}"],
                    candidate_ranking=[evidence_id],
                    recommended_evidence_id=None,
                    recommended_changes=["Use your review comment to direct the next candidate."],
                    confidence=0.0,
                    hard_requirements_satisfied=False,
                    request_human_review=True,
                )
            if construction_results:
                self._record_concept_verdicts(run, stage, attempt_root, construction_checks,
                                              construction_results, artifact=evidence_id)
                review = self._apply_requirements(run, review, construction_results)
            if not construction_ok:
                review = review.model_copy(update={"recommended_evidence_id": None,
                                                   "hard_requirements_satisfied": False,
                                                   "request_human_review": True})
            stage.qwen_reviews.append(review)
            review_path = attempt_root / "qwen_review.json"
            _write_json(review_path, review.model_dump(mode="json"))
            self.store.evidence(
                run,
                "D1",
                review_path,
                evidence_id=f"d1-i{iteration:02d}-manual-qwen-image-review",
                label=f"Qwen review of your direct candidate, iteration {iteration}",
                media_type="application/json",
                metrics={"iteration": iteration, "selectable": False, "confidence": review.confidence},
            )
            stage.metrics = {
                "iteration": iteration,
                "candidate_count": 1,
                "qwen_confidence": review.confidence,
                "recommended_evidence_id": review.recommended_evidence_id or "",
                "hard_requirements_satisfied": review.hard_requirements_satisfied,
                "workflow_strategy": "qwen_image_2512_manual_prompt_v1",
                "human_prompt": True,
            }
            stage.progress = 1
            stage.finished_at = utc_now()
            stage.state = "awaiting_review"
            stage.message = "Your direct Qwen Image candidate and Qwen review are ready for approval or rejection."
            run.state = "awaiting_review"
            self.store.event(
                run,
                "manual_qwen_image_ready",
                {
                    "stage_id": "D1",
                    "iteration": iteration,
                    "evidence_id": evidence_id,
                    "recommended_evidence_id": review.recommended_evidence_id,
                },
            )
        except Exception as exc:
            if self._was_stopped(run_id):
                self._mark_stopped(run_id)
                return
            run = self.store.load(run_id)
            stage = run.stage(run.current_stage)
            stage.state = "failed"
            stage.error = f"{type(exc).__name__}: {exc}"
            stage.message = "Direct Qwen Image render failed. Fix the dependency or use Resume without losing history."
            stage.finished_at = utc_now()
            run.state = "failed"
            self.store.event(
                run,
                "manual_qwen_image_failed",
                {"stage_id": stage.stage_id, "error": stage.error},
            )
        finally:
            self._clear_comfy(run_id)
            self._clear_stop(run_id)

    def _run_manual_image_upload(self, run_id: str, image_bytes: bytes, filename: str) -> None:
        """Run the human-uploaded D1 candidate path from the D1 human gate.

        Mirrors _run_manual_qwen_image above with no ComfyUI render: the
        uploaded bytes stand in for what a backend would have generated, and
        everything downstream of that -- chroma alpha, deterministic
        quality, equipment conformance, evidence, comparison board, Qwen
        review -- is the same code every other D1 candidate runs through.
        """
        try:
            run = self.store.load(run_id)
            stage = run.stage("D1")
            if run.current_stage != "D1" or stage.state != "awaiting_review":
                self.store.event(
                    run,
                    "manual_image_upload_refused",
                    {"stage_id": run.current_stage, "reason": "the D1 concept gate is no longer awaiting review"},
                )
                return
            if run.spec is None:
                raise RuntimeError("D1 requires the compiled D0 specification")

            self._ingest_candidate_image(run, image_bytes, filename)
        except Exception as exc:
            if self._was_stopped(run_id):
                self._mark_stopped(run_id)
                return
            run = self.store.load(run_id)
            stage = run.stage(run.current_stage)
            stage.state = "failed"
            stage.error = f"{type(exc).__name__}: {exc}"
            stage.message = "Your uploaded candidate could not be processed. Fix the issue and use Resume without losing history."
            stage.finished_at = utc_now()
            run.state = "failed"
            self.store.event(
                run,
                "manual_image_upload_failed",
                {"stage_id": stage.stage_id, "error": stage.error},
            )
        finally:
            self._clear_stop(run_id)

    def _measure_stage(self, run: StudioRun, stage_id: str, mesh: Path | None, folder: Path, *,
                       ignore_concept_failures: bool = True) -> "_Measured":
        """Run the stage's measured checks on its mesh and keep them as evidence. A count the approved concept already
        got wrong is reported at D1 and not held against reconstruction, which cannot fix it."""
        if not self.measured_gates or mesh is None or not mesh.is_file() or run.spec is None:
            return _Measured()
        concept = self._latest_selected_metrics(run, "D1") if ignore_concept_failures else {}
        failed = {item.strip() for item in str(concept.get("requirement_failed", "")).split(",") if item.strip()}
        ignore = frozenset(({"supports"} if "count_leg" in failed else set()) | (failed & {"seat_shape"}))
        checks = measured_checks(stage_id, run.spec.description, features=run.spec.locked_features,
                                 max_triangles=effective_output_budget(run.budgets, run.intended_use)["max_triangles"] if stage_id == "D10" else None,
                                 ignore=ignore)
        if not checks:
            return _Measured()
        try:
            with trace.span("measure", stage_id):
                from .mesh_measures import measure

                values = measure(mesh)
        except Exception as exc:  # a measurement that cannot run leaves the model review in charge
            return _Measured(metrics={"measurement_error": f"{type(exc).__name__}: {exc}"[:200]})
        results = [evaluate_measured(check, values) for check in checks]
        self._verify(run, stage_id, {item.check.id: item.result for item in results})
        failures = [item for item in results if item.result == "fail" and item.check.severity != "minor"]
        path = folder / "measurements.json"
        _write_json(path, {"measurements": values.to_dict(), "results": [item.model_dump(mode="json") for item in results]})
        self.store.evidence(
            run, stage_id, path, evidence_id=f"{stage_id.lower()}-i{run.stage(stage_id).iteration:02d}-measurements",
            label="Measured checks", media_type="application/json",
            metrics={"selectable": False, "role": "measurements", "failed": len(failures)},
        )
        return _Measured(
            values=values,
            failures=[f"{item.check.description}: {item.detail}" for item in failures],
            metrics={"measured_checks": len(results), "measured_failed": len(failures)},
            results=results,
        )

    def _d2_checklist(
        self, run: StudioRun, stage: StudioStageState, concept: Path, diagnostic: Path, folder: Path, measured: "_Measured",
    ) -> tuple[StudioQwenReview, bool] | None:
        """D2's verdict when every measured check passed: one narrow question, "same parts as the concept?".

        The broad question ("a credible cleanup input?") about a four-view orthographic sheet vetoed 28 of 54 failed
        attempts in the 27 November campaigns although every measured check passed; legs hiding behind each other in a
        side view read as "missing leg". Only a "no" in both view orders rejects; an unsure answer is left for D10.
        Returns None when no reviewer can answer narrow questions, so the broad review stays the fallback."""
        qwen = self._qwen_factory(run)
        if run.spec is None or not callable(getattr(qwen, "visual_checks", None)):
            return None
        check = next((item for item in build_checklist(run.spec.description, features=run.spec.locked_features)
                      if item.id == "concept_parts"), None)
        if check is None:
            return None
        views = {"concept": concept}
        try:
            from PIL import Image

            with Image.open(diagnostic) as sheet:
                # render_glb_diagnostic.py lays out 0°, 45°, 90° and 180° as a 2x2 sheet.
                half_w, half_h = sheet.width // 2, sheet.height // 2
                for name, box in (("front", (0, 0, half_w, half_h)), ("quarter", (half_w, 0, sheet.width, half_h))):
                    path = folder / f"view_{name}.png"
                    sheet.crop(box).save(path)
                    views[name] = path
        except Exception:
            return None
        self._progress(run, "D2", 0.88, "The reviewer is checking that the mesh has the concept's parts.")
        try:
            with trace.span("judge", "d2_checklist"):
                visual = list(qwen.visual_checks([check], views))
        except Exception as exc:  # unanswered is unknown, never a pass or a veto
            visual = [CheckResult(check=check, result="unknown", detail=f"the reviewer did not answer: {exc}"[:300],
                                  confidence=0.0)]
        results = [*measured.results, *visual]
        failed = [item for item in visual if item.result == "fail"]
        unsure = [item for item in visual if item.result == "unknown"]
        _write_json(folder / "checklist.json", {"results": [item.model_dump(mode="json") for item in results]})
        self.store.evidence(
            run, "D2", folder / "checklist.json", evidence_id=f"d2-i{stage.iteration:02d}-checklist",
            label="Measured checks and the parts question", media_type="application/json",
            metrics={"selectable": False, "role": "checklist", "failed": len(failed)},
        )
        evidence_id = f"d2-i{stage.iteration:02d}-diagnostic"
        issues = [f"{item.check.description}: {item.detail[:240]}" for item in failed]
        passed = not failed
        summary = (f"All {len(measured.results)} measured checks passed and the mesh has the concept's parts."
                   if passed and not unsure else
                   f"All {len(measured.results)} measured checks passed; the parts question was not settled "
                   "and is asked again on the delivered asset." if passed else
                   "The mesh is missing or adds a major part of the concept: " + "; ".join(issues)[:600])
        return StudioQwenReview(
            review_id=f"d2.checklist.iteration-{stage.iteration:02d}",
            stage_id="D2",
            iteration=stage.iteration,
            summary=summary,
            issues=issues[:6],
            recommended_changes=[] if passed else ["Reconstruct again; if the concept hides the part, revise the concept."],
            candidate_ranking=[evidence_id],
            recommended_evidence_id=evidence_id,
            confidence=min((item.confidence for item in visual), default=0.0) if visual else 0.0,
            hard_requirements_satisfied=passed,
            request_human_review=False,
        ), passed

    def _latest_selected_metrics(self, run: StudioRun, stage_id: str) -> dict[str, Any]:
        stage = run.stage(stage_id)
        approval = next((d for d in reversed(stage.human_decisions) if d.decision == "approve"), None)
        selected = approval.selected_evidence_id if approval else None
        return next((dict(item.metrics) for item in stage.evidence if item.evidence_id == selected), {})

    @staticmethod
    def _seen_on_this_shape(run: StudioRun, folder: Path) -> dict[str, RequirementResult]:
        """The shape and state D2 passed on a mesh cleanup left almost untouched (under 0.5% of the picture): D3 does
        not ask again. Small parts, counts, sides and attachment are always looked at on the cleaned mesh: losing one
        changes very few pixels."""
        report = folder / "blender" / "comparison_report.json"
        try:
            changed = float(json.loads(report.read_text(encoding="utf-8"))["maximum_material_change_fraction"])
        except (OSError, ValueError, KeyError):
            return {}
        if changed > 0.005:
            return {}
        whole = {item.id for item in run.requirements if item.kind in {"shape", "state"}}
        return {
            item.requirement_id: item.model_copy(update={
                "stage_id": "D3", "method": "check",
                "detail": f"seen at D2 on this shape; cleanup changed {changed:.1%} of the picture"})
            for item in current_results(run.stage("D2")) if item.result == "pass" and item.requirement_id in whole
        }

    def _judge_shape(
        self, run: StudioRun, stage_id: str, mesh: Path | None, folder: Path, measured: "_Measured", *, views: Path,
        known: dict[str, RequirementResult] | None = None,
    ) -> list:
        """D2/D3: every shape requirement judged on single views of the untextured mesh, with its measurements."""
        applicable = [item for item in run.requirements if item.applies_to(stage_id)]
        if not applicable or mesh is None:
            return []
        known = {**(known or {}), **self._known_from_checks(run, stage_id, measured.results)}
        if not self._shape_views(views) and Path(mesh).is_file() and any(item.id not in known for item in applicable):
            script = resource_root() / "adapters" / "render_glb_diagnostic.py"
            self._run_script([sys.executable, str(script), "--input", str(mesh), "--output",
                              str(folder / "requirement_views.png"), "--views-dir", str(views)], timeout=300)
        qwen = self._qwen_factory(run)
        self._progress(run, stage_id, 0.92, "The reviewer is checking each of your requirements on the 3D shape.")
        results = self._judge_requirements(
            run, qwen, stage_id, self._shape_views(views), folder, known=known,
            facts=mesh_facts(measured.values) if measured.values is not None else (), untextured=True,
            values=measured.values,
        )
        self._record_requirements(run, stage_id, results, folder,
                                  artifact=sha256_file(mesh) if Path(mesh).is_file() else "")
        return results

    @staticmethod
    def _backdrop(run: StudioRun) -> str:
        """The concept backdrop for this run: one the asset's own colors do not use."""
        words = [run.description, run.must_have_features or ""]
        if run.spec is not None:
            words += [run.spec.description, run.spec.creative_direction, *run.spec.materials, *run.spec.locked_features]
        return backdrop_for(" ".join(words))

    def _record_concept_verdicts(
        self, run: StudioRun, stage: StudioStageState, folder: Path, checks: list, results: list, *,
        artifact: str = "", others: dict[str, list] | None = None,
    ) -> None:
        """The chosen concept's checks and requirement verdicts, in the files the repair loop reads; the other
        candidates' verdicts stay with them, so choosing one of those later reads its own."""
        self._verify(run, "D1", {item.check.id: item.result for item in checks})
        if checks:
            path = folder / "checklist.json"
            _write_json(path, {"results": [item.model_dump(mode="json") for item in checks]})
            self.store.evidence(
                run, "D1", path, evidence_id=f"d1-i{stage.iteration:02d}-checklist", label="Checks on the chosen concept",
                media_type="application/json", metrics={"selectable": False, "role": "checklist"},
            )
        self._record_requirements(run, "D1", results, folder, artifact=artifact, others=others)
        if artifact:
            self._selected(run, "D1", artifact)

    def _construction_view_check(self, run: StudioRun, results: list) -> bool:
        """Image-first separated equipment requires evidence of its absence on the body."""
        if not run.source_image or not self._equipment_apart(run):
            return True
        required = {r.id for r in run.requirements if r.body_only and r.kind == "absent"}
        if not required:
            return run.stage("D0").metrics.get("equipment") != "apart"
        observed = {r.requirement_id: r.result for r in results}
        return all(observed.get(name) == "pass" for name in required)

    def _check_concept_requirements(
        self, run: StudioRun, qwen: Any, checks: list, image: Path, cutout: Path | None, folder: Path,
        *, evidence_id: str, iteration: int, usable: bool = True,
    ) -> tuple[dict[str, Any], list, list]:
        """``requirements_ok`` True/False (None: not verifiable) and the failures, with the answers kept as evidence;
        also the concept check results and the verdict on each of the user's requirements for this candidate."""
        judged = bool(run.requirements) and callable(getattr(qwen, "judge_requirements", None))
        if not checks and not judged:
            return {}, [], []
        views = {"concept": image}
        results: list = []
        if checks:
            try:
                if cutout is not None:
                    views["concept_lower"] = lower_part(image, cutout, folder / "lower_part.png")
                results = list(qwen.visual_checks(checks, views))
            except Exception as exc:
                return {"requirements_ok": None,
                        "requirement_failures": f"check failed: {type(exc).__name__}: {exc}"[:300]}, [], []
        # A concept that already failed a cheap gate can never be approved: no judge calls for it.
        wanted = self._judge_requirements(
            run, qwen, "D1", {"concept": image}, folder, known=self._known_from_checks(run, "D1", results),
            cutout=cutout,
        ) if usable else []
        path = folder / "requirements_result.json"
        _write_json(path, {"results": [item.model_dump(mode="json") for item in results],
                           "requirements": [item.model_dump(mode="json") for item in wanted]})
        texts = {item.id: item.text for item in run.requirements}
        severity = {item.id: item.severity for item in run.requirements}
        failed = [item for item in results if item.result == "fail" and item.check.severity != "minor"]
        unmet = [item for item in self._failed_requirements(run, wanted) if item.method == "judge"]
        unknown = [item for item in results if item.result == "unknown" and item.check.severity == "critical"]
        unsure = [item for item in wanted if item.result == "unknown" and severity.get(item.requirement_id) == "critical"]
        outcome = False if failed or unmet else None if unknown or unsure or (judged and not usable) else True
        self.store.evidence(
            run, "D1", path, evidence_id=f"{evidence_id}-requirements", label=f"Brief requirements, {evidence_id}",
            media_type="application/json",
            metrics={"iteration": iteration, "selectable": False, "role": "concept_requirements",
                     "requirements_ok": outcome},
        )
        described = [f"{item.check.description} ({item.detail[:120]})" for item in failed or unknown]
        described += [f"{texts[item.requirement_id]} ({item.detail[:120]})" for item in unmet or ([] if failed else unsure)]
        return {
            "requirements_ok": outcome,
            "requirement_failed": ",".join([*(item.check.id for item in failed), *(item.requirement_id for item in unmet)]),
            "requirement_failures": "; ".join(described)[:500],
            "requirements_unmet": len(failed) + len(unmet),
        }, results, wanted

    def _ingest_candidate_image(self, run: StudioRun, image_bytes: bytes, filename: str, *, source: bool = False) -> None:
        """Turn one supplied image into the D1 candidate under review: alpha, quality, conformance, evidence,
        comparison board and Qwen review, ending parked at the D1 gate.

        Shared by the human-uploaded candidate (from the gate) and the image-first project's reference image
        (at the start of D1); everything after the pixels is the same code every other D1 candidate runs."""
        labels = _SOURCE_LABELS if source else _UPLOAD_LABELS
        self._begin(run, "D1", labels["begin"])
        stage = run.stage("D1")
        iteration = stage.iteration
        attempt_root = (
            self.store.run_root(run.run_id)
            / "D1_concept"
            / f"iteration-{iteration:02d}"
            / labels["folder"]
        )
        image = attempt_root / "candidate-1" / "upload.png"
        image.parent.mkdir(parents=True, exist_ok=True)
        original_rgba: Path | None = None
        try:
            with Image.open(io.BytesIO(image_bytes)) as uploaded:
                if source and ("A" in uploaded.getbands() or uploaded.mode == "P"):
                    # Keep the reference's own transparency: it is the best subject outline there is.
                    original_rgba = attempt_root / "candidate-1" / "reference_rgba.png"
                    uploaded.convert("RGBA").save(original_rgba, format="PNG")
                uploaded.convert("RGB").save(image, format="PNG")
        except Exception as exc:
            raise ValueError(f"could not decode the uploaded image: {type(exc).__name__}: {exc}") from exc

        self._progress(run, "D1", 0.35, "Isolating the subject from its background.")
        evidence_id = f"d1-i{iteration:02d}-{labels['evidence']}"
        alpha_preview = attempt_root / "candidate-1" / "geometry_ready_rgba.png"
        alpha_error = ""
        try:
            if source:
                # A reference image keeps its own subject outline. Re-deriving alpha from a green screen
                # would fail on a green-skinned orc, and a learned matting model is off the table (see
                # make_chroma_alpha), so the cutout is computed here and D2 uses it directly.
                alpha_metrics = extract_subject_cutout(image, alpha_preview, rgba_path=original_rgba)
            else:
                alpha_metrics = make_chroma_alpha(image, alpha_preview)
        except Exception as exc:
            alpha_metrics = {"meaningful_alpha": False}
            alpha_error = f"{type(exc).__name__}: {exc}"
            alpha_preview = None
        quality = assess_concept_image(
            image,
            alpha_preview,
            minimum_score=run.concept_min_quality_score,
        )
        qwen = self._qwen_factory(run)
        equipment = (
            check_equipment_conformance(qwen, image, run.spec)
            if callable(getattr(qwen, "visual_presence", None))
            else EquipmentConformanceReport(conforms=True)
        )
        if alpha_preview is not None:
            self.store.evidence(
                run,
                "D1",
                alpha_preview,
                evidence_id=f"{evidence_id}-geometry-ready-alpha",
                label=labels["alpha_label"],
                media_type="image/png",
                metrics={
                    **alpha_metrics,
                    "iteration": iteration,
                    "selectable": False,
                    "role": "geometry_ready_alpha",
                    "source_evidence_id": evidence_id,
                },
            )
        concept_checks = (
            build_concept_checks(run.spec.description, features=run.spec.locked_features)
            if callable(getattr(qwen, "visual_checks", None))
            else []
        )
        # A supplied picture is checked and reported, never regenerated: it is the user's reference.
        requirement_metrics, check_results, requirement_results = self._check_concept_requirements(
            run, qwen, concept_checks, image, alpha_preview, attempt_root, evidence_id=evidence_id, iteration=iteration,
        )
        construction_ok = self._construction_view_check(run, requirement_results)
        metrics = _image_metrics(image)
        metrics.update(
            {
                **requirement_metrics,
                "iteration": iteration,
                "selectable": equipment.conforms and quality.hard_requirements_satisfied and construction_ok,
                "construction_view_ok": construction_ok,
                "operation_id": labels["operation"],
                "workflow_strategy": labels["strategy"],
                "concept_backend": labels["backend"],
                "human_uploaded": True,
                "original_filename": filename[:200],
                    "alpha_origin": "source_cutout" if source else "green_screen",
                "equipment_conformance_ok": equipment.conforms,
                "equipment_conformance_violations": "; ".join(equipment.violations),
                **quality.metrics,
                "quality_reasons": "; ".join(quality.reasons),
                "alpha_error": alpha_error,
            }
        )
        self.store.evidence(
            run,
            "D1",
            image,
            evidence_id=evidence_id,
            label=labels["candidate_label"].format(iteration=iteration),
            media_type="image/png",
            metrics=metrics,
        )
        candidates = [(evidence_id, image, metrics)]
        comparison_board = _concept_comparison_board(
            self.store,
            run,
            stage,
            candidates,
            attempt_root / labels["board_file"],
        )
        self.store.evidence(
            run,
            "D1",
            comparison_board,
            evidence_id=f"d1-i{iteration:02d}-{labels['board_id']}",
            label=labels["board_label"].format(iteration=iteration),
            media_type="image/png",
            metrics={"iteration": iteration, "selectable": False},
        )
        self._progress(run, "D1", 0.82, labels["reviewing"])
        try:
            if requirement_results and self._checklist_decides(run, qwen):
                review = self._verdict_review(run, stage, "D1", requirement_results, evidence_id,
                                              note="Your picture was checked against your requirements.")
            else:
                review = qwen.review_concepts(
                    run.spec,
                    stage,
                    candidates,
                    comparison_board=comparison_board,
                )
        except Exception as exc:
            review = StudioQwenReview(
                review_id=f"d1.{labels['review_prefix']}.unavailable-{iteration:02d}",
                stage_id="D1",
                iteration=iteration,
                summary=labels["review_unavailable"],
                issues=[f"Qwen critic error: {type(exc).__name__}: {exc}"],
                candidate_ranking=[evidence_id],
                recommended_evidence_id=None,
                recommended_changes=["Use your review comment to direct the next candidate."],
                confidence=0.0,
                hard_requirements_satisfied=False,
                request_human_review=True,
            )
        if requirement_results:
            self._record_concept_verdicts(run, stage, attempt_root, check_results, requirement_results,
                                          artifact=evidence_id)
            review = self._apply_requirements(run, review, requirement_results)
        if not construction_ok:
            review = review.model_copy(update={
                "recommended_evidence_id": None,
                "hard_requirements_satisfied": False,
                "request_human_review": True,
                "issues": [*review.issues, "The construction view has not established absence of the separately generated equipment."],
            })
        stage.qwen_reviews.append(review)
        review_path = attempt_root / "qwen_review.json"
        _write_json(review_path, review.model_dump(mode="json"))
        self.store.evidence(
            run,
            "D1",
            review_path,
            evidence_id=f"d1-i{iteration:02d}-{labels['review_id']}",
            label=labels["review_label"].format(iteration=iteration),
            media_type="application/json",
            metrics={"iteration": iteration, "selectable": False, "confidence": review.confidence},
        )
        stage.metrics = {
            "iteration": iteration,
            "candidate_count": 1,
            "qwen_confidence": review.confidence,
            "recommended_evidence_id": review.recommended_evidence_id or "",
            "hard_requirements_satisfied": review.hard_requirements_satisfied,
            "workflow_strategy": labels["strategy"],
            "human_uploaded": True,
        }
        stage.progress = 1
        stage.finished_at = utc_now()
        stage.state = "awaiting_review"
        stage.message = labels["ready"] if construction_ok else (
            "The complete reference is preserved. Upload an empty-handed construction view or retry the concept "
            "with the carried items removed before reconstructing the body."
        )
        run.state = "awaiting_review"
        self.store.event(
            run,
            labels["event"],
            {
                "stage_id": "D1",
                "iteration": iteration,
                "evidence_id": evidence_id,
                "recommended_evidence_id": review.recommended_evidence_id,
            },
        )

    @staticmethod
    def _assembly_brief(qwen, brief: str, image: Path | None) -> str:
        if image and callable(getattr(qwen, "describe_reference", None)):
            # Image-first: let the vision model say what the reference shows, so a one-line brief (or none) is
            # enough and the contract reflects the picture rather than only the words.
            try:
                seen = qwen.describe_reference(image)
            except Exception:
                seen = ""
            if seen.strip():
                brief = f"{brief}\n\nWhat the reference image shows: {seen.strip()}"
        return brief

    def prepare_assembly(self, run: StudioRun, image: Path | None = None) -> StudioAssetSpec:
        """Use the same complete D0 input for the children and their parent. Never accept a spec from a stage override."""
        qwen = self._qwen_factory(run)
        image_hash = sha256_file(image) if image else ""
        source = run.compilation_brief()
        brief = self._assembly_brief(qwen, source, image)
        spec = qwen.compile_spec(brief)
        with self._lock:
            self._prepared_assemblies[run.run_id] = source, image_hash, brief, spec.model_copy(deep=True)
        return spec

    def _run_d0(self, run: StudioRun) -> None:
        self._begin(run, "D0", "Qwen is compiling the description into a production contract.")
        qwen = self._qwen_factory(run)
        image = self.store.run_root(run.run_id) / run.source_image if run.source_image else None
        with self._lock:
            cached = self._prepared_assemblies.pop(run.run_id, None)
        if cached is not None:
            source, image_hash, brief, spec = cached
            if source != run.compilation_brief() or image_hash != (sha256_file(image) if image else ""):
                raise ValueError("The brief or reference changed while the equipment was being built. Rebuild the assembly.")
        else:
            brief = self._assembly_brief(qwen, run.compilation_brief(), image)
            spec = qwen.compile_spec(brief)
        if run.delivery_mode == "static":
            spec = type(spec).model_validate({**spec.model_dump(mode="python"), "behavior": "static", "animations": []})
        run.spec = spec
        run.title = spec.title
        self._extract_requirements(run, qwen)
        self._character_card(run, qwen, brief)
        root = self.store.run_root(run.run_id)
        spec_path = root / "D0_brief" / "asset_spec.json"
        _write_json(spec_path, spec.model_dump(mode="json"))
        self.store.evidence(
            run,
            "D0",
            spec_path,
            evidence_id="d0-asset-spec",
            label="Qwen-compiled asset specification",
            media_type="application/json",
            metrics={
                "equipment_count": len(spec.equipment),
                "animation_count": len(spec.animations),
                "locked_feature_count": len(spec.locked_features),
            },
        )
        stage = run.stage("D0")
        # Recompute applicability from scratch. D0 can run a second time
        # after a rollback to it, against a freshly compiled -- and possibly
        # differently shaped -- spec. StudioStore._invalidate_from
        # deliberately leaves a contract-excluded stage skipped, so unless
        # the previous contract's exclusions are lifted here, a chair that
        # is recompiled as an animated creature could never regain its
        # skeleton, rig, skinning, and motion stages.
        for item in run.stages:
            if item.stage_id == "D0" or item.applicable:
                continue
            item.applicable = True
            item.state = "pending"
            item.progress = 0
            item.error = None
            item.message = "Reopened while the asset contract is recompiled."
        skip_reasons: dict[str, str] = {}
        if spec.asset_kind == "material":
            skip_reasons.update(
                {stage_id: "Material assets do not require geometry or articulation." for stage_id in ("D2", "D3", "D4", "D5", "D6", "D7")}
            )
        elif spec.behavior == "static":
            skip_reasons.update(
                {stage_id: "Static assets do not require skeleton, rig, deformation, or motion." for stage_id in ("D4", "D5", "D6", "D7")}
            )
        elif spec.behavior == "rigid_articulated":
            skip_reasons["D6"] = "Rigid articulated assets do not require deforming skin weights."
            if not spec.animations:
                skip_reasons["D7"] = "No rigid motion clips were requested."
        elif spec.behavior == "simulated":
            skip_reasons.update(
                {stage_id: "Simulated assets use a simulation contract rather than a skeletal rig." for stage_id in ("D4", "D5", "D6")}
            )
        for skipped_id, reason in skip_reasons.items():
            skipped = run.stage(skipped_id)
            skipped.applicable = False
            skipped.state = "skipped"
            skipped.progress = 1
            skipped.message = reason
        stage.metrics = {
            "asset_kind": spec.asset_kind,
            "behavior": spec.behavior,
            "equipment_count": len(spec.equipment),
            "animation_count": len(spec.animations),
            "explicit_right_weapon": any(
                item.category == "weapon" and item.side == "right" for item in spec.equipment
            ),
            "explicit_left_shield": any(
                item.category == "shield" and item.side == "left" for item in spec.equipment
            ),
        }
        # What cannot be delivered is said now, not after minutes of generation (docs/plan.md §4).
        weapons = [item for item in spec.equipment if item.category == "weapon"]
        unsupported = ""
        if spec.behavior == "deformable_animated" and spec.anatomy_family not in {"humanoid", "short_biped"}:
            unsupported = (
                f"Automatic rigging does not yet support {spec.anatomy_family!r} anatomy; "
                "the geometry can be kept as a static asset or rigged externally. "
            )
            stage.metrics["rig_unsupported"] = True
        if spec.behavior == "deformable_animated" and run.stage("D7").applicable and (
                len(weapons) > 1 or any(weapon.side == "left" for weapon in weapons)):
            unsupported += (f"Motion clips support one weapon, in the right hand (this asset has {len(weapons)}): "
                           "the run will stop at motion and keep the mesh and rig.")
            stage.metrics["motion_unsupported"] = True
        stage.progress = 1
        stage.state = "approved"
        stage.finished_at = utc_now()
        stage.message = "Description compiled into a typed asset contract and deterministic constraints passed."
        if unsupported:
            stage.message = f"{unsupported} {stage.message}"
            self.store.event(run, "capability_warning", {"stage_id": "D0", "warning": unsupported})
        if self._equipment_apart(run) and carries(run.spec):
            # Weapons and shields made apart: from here the run makes the body, drawn empty-handed, so every equipment rule
            # of the concept takes its unarmed branch (a drawn weapon is fused to the hand by image-to-3D). The full spec
            # stays in D0's asset_spec.json, which motion reads for the weapon hand, and the checks on carried items were
            # set from it above (made_apart, D10 only). Done once here, never swapped back: a swap during D1 showed the
            # body's spec to anything that read the run while D1 waited at its gate.
            stage.metrics["carried"] = ", ".join(carried_nouns(run.spec))      # what the body's own words must not name
            run.spec = empty_handed(run.spec)
            stage.metrics["equipment"] = "apart"
        self.store.event(run, "automatic_gate_passed", {"stage_id": "D0", "metrics": stage.metrics})

    def _run_d1(self, run: StudioRun) -> None:
        if run.source_image and not any(
            item.metrics.get("operation_id") == "source_image" for item in run.stage("D1").evidence
        ):
            # Image-first: the reference image is the concept candidate. It still goes through the same alpha,
            # quality, conformance, board and review as any generated candidate, and still stops at the D1 gate.
            if run.spec is None:
                raise RuntimeError("D1 requires the compiled D0 specification")
            reference = self.store.run_root(run.run_id) / run.source_image
            if not reference.is_file():
                raise FileNotFoundError(f"the reference image is missing from the run: {run.source_image}")
            self._ingest_candidate_image(run, reference.read_bytes(), reference.name, source=True)
            return
        stage = run.stage("D1")
        structural_iterations = {
            int(item.metrics.get("iteration", 0))
            for item in stage.evidence
            if str(item.metrics.get("workflow_strategy", "")).endswith(("_v2", "_v3"))
        }
        qwen_image_iterations = {
            int(item.metrics.get("iteration", 0))
            for item in stage.evidence
            if str(item.metrics.get("workflow_strategy", "")).startswith("qwen_image_")
        }
        qwen_retry_selected = run.concept_backend.startswith("qwen_image_") or (
            run.concept_backend == "auto" and bool(qwen_image_iterations)
        )
        retry_budget_exhausted = (
            len(qwen_image_iterations) >= 3 if qwen_retry_selected else len(structural_iterations) >= 2
        )
        if stage.iteration >= 6 and stage.state == "rejected" and retry_budget_exhausted:
            stage.state = "blocked"
            stage.message = (
                "The bounded concept-backend retry budget was rejected after the original prompt-only attempts. "
                "The evidence is preserved for a human strategy decision instead of spending more GPU time."
            )
            run.state = "blocked"
            self.store.event(
                run,
                "iteration_budget_exhausted",
                {
                    "stage_id": "D1",
                    "workflow_strategy": "qwen_image_2512" if qwen_retry_selected else "pose_guided_lora_v3",
                },
            )
            return
        stage_overrides = self._begin(run, "D1", "Preparing the next concept candidates.")
        if run.spec is None:
            raise RuntimeError("D1 requires the compiled D0 specification")
        # Which concept model draws decides how the prompt is written, so the backend is chosen first.
        comfy = self._comfy_factory(run)
        self._register_comfy(run.run_id, comfy)
        controlnet_provider = getattr(comfy, "controlnets", None)
        installed_controlnets = controlnet_provider() if callable(controlnet_provider) else []
        models_provider = getattr(comfy, "models", None)
        installed_loras = models_provider("loras") if callable(models_provider) else []
        installed_diffusion_models = models_provider("diffusion_models") if callable(models_provider) else []
        installed_text_encoders = models_provider("text_encoders") if callable(models_provider) else []
        installed_vaes = models_provider("vae") if callable(models_provider) else []
        qwen_image_2512_models_ready = all(
            required in models
            for required, models in (
                ("qwen_image_2512_fp8_e4m3fn.safetensors", installed_diffusion_models),
                ("qwen_2.5_vl_7b_fp8_scaled.safetensors", installed_text_encoders),
                ("qwen_image_vae.safetensors", installed_vaes),
            )
        )
        if run.concept_backend in {"qwen_image_2512", "qwen_image_edit_2511"} and not qwen_image_2512_models_ready:
            raise RuntimeError(
                "Qwen Image 2512 was selected for concept generation but its required ComfyUI model files are missing. "
                "Run resources/adapters/install_qwen_image_edit_models.py --profile image-2512 or select the SDXL backend."
            )
        z_image_turbo_models_ready = all(
            required in models
            for required, models in (
                ("z_image_turbo_int8_convrot.safetensors", installed_diffusion_models),
                ("qwen_3_4b_fp8_mixed.safetensors", installed_text_encoders),
                ("ae.safetensors", installed_vaes),
            )
        )
        if run.concept_backend == "z_image_turbo" and not z_image_turbo_models_ready:
            raise RuntimeError(
                "Z-Image Turbo was selected for concept generation but its required ComfyUI model files are missing. "
                "Run resources/adapters/install_qwen_image_edit_models.py --profile z-image-turbo or select another backend."
            )
        # "auto" prefers Z-Image Turbo over Qwen-Image-2512 when both are
        # installed. Measured on an 8 GB card, one 768x1024 candidate costs
        # ~48 s on Z-Image against ~605 s on Qwen, for output in the same
        # stylistic family with the same equipment fidelity. Qwen is the
        # better single image and stays selectable for that -- but D1 renders
        # `concept_candidates` per iteration and re-renders the whole set on
        # every rejection, so Qwen as the unattended default turns a
        # minutes-long stage into an hours-long one. A default should be the
        # choice a person would make without thinking; this is that choice.
        use_z_image_generation = z_image_turbo_models_ready and run.concept_backend in {
            "auto",
            "z_image_turbo",
        }
        use_qwen_image_generation = (
            qwen_image_2512_models_ready
            and run.concept_backend in {
                "auto",
                "qwen_image_2512",
                # Legacy persisted value: D1 now uses the proper generator model.
                "qwen_image_edit_2511",
            }
            and not use_z_image_generation
        )
        use_generator_model = use_qwen_image_generation or use_z_image_generation
        if not use_generator_model and run.checkpoint not in comfy.checkpoints():
            raise RuntimeError(f"required ComfyUI checkpoint is not installed: {run.checkpoint}")
        qwen = self._qwen_factory(run)
        correction: ConceptCorrectionPlan | None = None
        is_rejected_retry = awaiting_correction(stage)
        # A person's written correction needs the planner to interpret it. Otherwise the generator-model backends
        # get a prompt written by code from the requirements: they run without a negative prompt, so a planner
        # naming what to avoid draws it, and its two calls cost about five seconds each.
        note = latest_correction(stage)
        composed = use_generator_model and bool(run.requirements) and not (
            is_rejected_retry and note is not None and note.actor == "human" and note.comment.strip())
        if composed:
            plan: ConceptPlan | ConceptCorrectionPlan = composed_concept_plan(run, stage)
        elif is_rejected_retry:
            all_selectable = [
                item
                for item in stage.evidence
                if item.media_type.startswith("image/")
                and item.metrics.get("selectable") is not False
                and "candidate" in item.evidence_id
            ]
            latest_evidence_iteration = max(
                (int(item.metrics.get("iteration", 0)) for item in all_selectable),
                default=0,
            )
            visible_candidates = [
                item
                for item in all_selectable
                if int(item.metrics.get("iteration", 0)) == latest_evidence_iteration
            ]
            latest_rejection = latest_correction(stage)
            visible_ids = {item.evidence_id for item in visible_candidates}
            if latest_rejection and latest_rejection.selected_evidence_id:
                visible_ids.add(latest_rejection.selected_evidence_id)
            candidate_ids = sorted(visible_ids)
            comparison_item = next(
                (
                    item
                    for item in reversed(stage.evidence)
                    if item.evidence_id.endswith("comparison-board")
                ),
                None,
            )
            comparison_path = (
                self.store.artifact_path(run.run_id, comparison_item.relative_path)
                if comparison_item is not None
                else None
            )
            if comparison_path is None and visible_candidates:
                comparison_path = _concept_comparison_board(
                    self.store,
                    run,
                    stage,
                    [
                        (
                            item.evidence_id,
                            self.store.artifact_path(run.run_id, item.relative_path),
                            dict(item.metrics),
                        )
                        for item in visible_candidates
                    ],
                    self.store.run_root(run.run_id)
                    / "D1_concept"
                    / f"correction_history_before_i{stage.iteration:02d}.png",
                )
            correction = qwen.concept_correction_plan(
                run.spec,
                stage,
                candidate_ids,
                comparison_board=comparison_path,
            )
            plan = correction
        else:
            plan = qwen.concept_plan(run.spec, stage)
        # A correction routed back from a later stage (docs/plan.md §2.4): what the new drawing must make visible goes
        # first in the prompt, and the observed error into the negative prompt. The brief checks still run on it.
        show = [str(item).strip() for item in stage_overrides.get("concept_show") or [] if str(item).strip()][:3]
        avoid = [str(item).strip() for item in stage_overrides.get("concept_avoid") or [] if str(item).strip()][:3]
        absent = [item.subject for item in run.requirements if item.kind == "absent"]
        if absent:
            plan = plan.model_copy(update={"positive_prompt": without_negations(plan.positive_prompt, absent)})
        if show or avoid:
            plan = plan.model_copy(update={
                "positive_prompt": (" ".join(f"{item.rstrip('.')}." for item in show) + " " + plan.positive_prompt)[:1400],
                "negative_prompt": ", ".join([plan.negative_prompt, *avoid])[:700],
            })
        # A human "retry"/"edit" may pin the first seed for this one attempt, so
        # a candidate they liked can be re-rolled deterministically instead of
        # accepting whatever Qwen proposes next. The second seed stays Qwen's so
        # the attempt still offers a genuine alternative to compare against.
        pinned_seed = stage_overrides.get("seed")
        if pinned_seed is not None:
            # Shape already enforced at decision time by
            # studio_models.validate_stage_overrides, so the human got an
            # immediate error rather than an asynchronously failed stage.
            validate_stage_overrides(stage_overrides)
            other = next((item for item in plan.seeds if item != pinned_seed), pinned_seed + 1)
            plan.seeds = [pinned_seed, other]
        candidate_budget = int(stage_overrides.get("concept_candidates", run.concept_candidates))
        if gate_owner(run.autonomy, "D1") == "ai" and "concept_candidates" not in stage_overrides:
            # Only the reviewer chooses, and it looks at concept_review_limit images: rendering more is wasted.
            candidate_budget = max(2, min(candidate_budget, run.concept_review_limit))
        concept_width = int(stage_overrides.get("concept_width", run.concept_width))
        concept_height = int(stage_overrides.get("concept_height", run.concept_height))
        candidate_seeds = list(plan.seeds)
        while len(candidate_seeds) < candidate_budget:
            # Golden-ratio Weyl sequence: deterministic, non-repeating within
            # this bounded list, and far enough apart to avoid adjacent-seed
            # correlation without asking the small planner for a larger JSON.
            candidate = (candidate_seeds[-1] + 0x9E3779B97F4A7C15) % (2**63 - 1)
            if candidate not in candidate_seeds:
                candidate_seeds.append(candidate)
        attempt_root = self.store.run_root(run.run_id) / "D1_concept" / f"iteration-{stage.iteration:02d}"
        self._progress(run, "D1", 0.12, "The concept prompt is ready.")
        _write_json(
            attempt_root / "qwen_plan.json",
            {
                "plan": plan.model_dump(mode="json"),
                "mode": "composed_from_requirements" if composed
                        else "targeted_correction" if correction else "new_generation",
                "history_iteration": stage.iteration,
            },
        )
        pose_guided = not use_generator_model and run.spec.anatomy_family == "humanoid" and (
            correction is None or correction.operation_id == "regenerate_complete_asset"
        )
        deferred_shield = _deferred_shield_equipment(run.spec) if pose_guided else None
        workflow_strategy = (
            "qwen_image_2512_t2i_v1"
            if use_qwen_image_generation
            else "z_image_turbo_t2i_v1"
            if use_z_image_generation
            else "pose_guided_lora_v3"
            if pose_guided
            else "local_crop_inpaint_v2"
            if correction is not None and correction.operation_id != "regenerate_complete_asset"
            else "global_text_v1"
        )
        control_guides: list[tuple[str, str, float, float, float]] = []
        guide_models: list[str] = []
        effective_positive, effective_negative = _whole_asset_prompt_guard(
            run.spec,
            plan.positive_prompt,
            plan.negative_prompt,
            defer_shield=not use_generator_model,
        )
        backdrop = self._backdrop(run)
        effective_positive, effective_negative = _geometry_ready_backdrop_guard(
            effective_positive,
            effective_negative,
            backdrop,
        )
        applied_loras: list[tuple[str, float]] = [
            (name, strength)
            for name, strength in (
                (run.style_lora, run.style_lora_strength),
                (run.prop_lora, run.prop_lora_strength),
            )
            if not use_generator_model and name and name in installed_loras
        ]
        lora_trigger_words = ", ".join(
            trigger
            for name, trigger in ((run.style_lora, run.style_lora_trigger),)
            if not use_generator_model and trigger and name and name in installed_loras
        )
        if lora_trigger_words:
            effective_positive = f"{lora_trigger_words}, {effective_positive}"
        plain_positive = f"{lora_trigger_words}, {plan.positive_prompt}" if lora_trigger_words else plan.positive_prompt
        plain_positive, plain_negative = _geometry_ready_backdrop_guard(
            plain_positive,
            plan.negative_prompt,
            backdrop,
        )
        # What the brief asks for, checked on every candidate before any 3D work is spent on it. A generated
        # character must also be an original design (a goblin came out as a copy of a franchise character).
        concept_checks = (
            build_concept_checks(run.spec.description, features=run.spec.locked_features,
                                 figure=_is_figure(run.spec))
            if callable(getattr(qwen, "visual_checks", None))
            else []
        )
        counted = requirement_prompt(concept_checks)
        if counted:
            plain_positive = f"{counted} {plain_positive}"
            effective_positive = f"{counted} {effective_positive}"
        if concept_checks:
            _write_json(attempt_root / "requirements.json",
                        {"checks": [item.model_dump(mode="json") for item in concept_checks], "prompt_prefix": counted})
        if pose_guided:
            pose_path = make_humanoid_openpose_guide(attempt_root / "layout_guides")
            pose_model = next(
                (item for item in installed_controlnets if "openpose" in item.lower()),
                None,
            )
            self.store.evidence(
                run,
                "D1",
                pose_path,
                evidence_id=f"d1-i{stage.iteration:02d}-openpose-guide",
                label="Deterministic OpenPose structural guide",
                media_type="image/png",
                metrics={
                    "iteration": stage.iteration,
                    "selectable": False,
                    "role": "structural_guide",
                    "workflow_strategy": workflow_strategy,
                    "controlnet_model": pose_model or "not-installed",
                },
            )
            if pose_model is None:
                raise RuntimeError(
                    "A humanoid concept generation requires an installed OpenPose ControlNet so the "
                    "figure stays one coherent body (e.g. controlnet_openpose_sdxl_xinsir.safetensors "
                    "in ComfyUI's models/controlnet folder). None of the installed ControlNets matched "
                    f"'openpose'. Installed: {installed_controlnets or 'none'}."
                )
            upload_folder = f"text2model_studio/{run.run_id}/i{stage.iteration:02d}"
            uploaded = comfy.upload_image(pose_path.name, pose_path.read_bytes(), upload_folder)
            control_guides.append((pose_model, uploaded, 0.85, 0.0, 0.85))
            guide_models.append(pose_model)
        qwen_edit_instruction = None
        qwen_instruction_error = ""
        qwen_edit_prompt = effective_positive
        qwen_edit_negative = " " if use_qwen_image_generation else effective_negative
        if use_qwen_image_generation and not composed:
            rewriter = getattr(qwen, "image_edit_instruction", None)
            if callable(rewriter):
                try:
                    qwen_edit_instruction = rewriter(
                        run.spec,
                        stage,
                        plan,
                        source_handling="new_text_to_image",
                    )
                    qwen_edit_prompt = (f"{counted} {qwen_edit_instruction.prompt}" if counted
                                        else qwen_edit_instruction.prompt)
                    qwen_edit_negative = qwen_edit_instruction.negative_prompt
                    qwen_edit_prompt, qwen_edit_negative = _geometry_ready_backdrop_guard(
                        qwen_edit_prompt,
                        qwen_edit_negative,
                        backdrop,
                    )
                    instruction_path = attempt_root / "qwen_image_edit_instruction.json"
                    _write_json(instruction_path, qwen_edit_instruction.model_dump(mode="json"))
                    self.store.evidence(
                        run,
                        "D1",
                        instruction_path,
                        evidence_id=f"d1-i{stage.iteration:02d}-qwen-image-edit-instruction",
                        label="Qwen-rewritten native image-edit instruction",
                        media_type="application/json",
                        metrics={
                            "iteration": stage.iteration,
                            "selectable": False,
                            "workflow_strategy": workflow_strategy,
                            "source_handling": qwen_edit_instruction.source_handling,
                        },
                    )
                except Exception as exc:
                    qwen_instruction_error = f"{type(exc).__name__}: {exc}"
        profile_path = attempt_root / "workflow_profile.json"
        _write_json(
            profile_path,
            {
                "schema_version": 1,
                "strategy": workflow_strategy,
                "concept_backend": (
                    "qwen_image_2512" if use_qwen_image_generation
                    else "z_image_turbo" if use_z_image_generation
                    else "sdxl"
                ),
                "checkpoint": run.checkpoint,
                "qwen_image_models_ready": qwen_image_2512_models_ready,
                "qwen_diffusion_model": "qwen_image_2512_fp8_e4m3fn.safetensors" if use_qwen_image_generation else None,
                "qwen_text_encoder": "qwen_2.5_vl_7b_fp8_scaled.safetensors" if use_qwen_image_generation else None,
                "qwen_vae": "qwen_image_vae.safetensors" if use_qwen_image_generation else None,
                "qwen_prompt_rewritten": qwen_edit_instruction is not None,
                "qwen_prompt_rewrite_error": qwen_instruction_error or None,
                "z_image_turbo_models_ready": z_image_turbo_models_ready,
                "z_image_diffusion_model": "z_image_turbo_int8_convrot.safetensors" if use_z_image_generation else None,
                "z_image_text_encoder": "qwen_3_4b_fp8_mixed.safetensors" if use_z_image_generation else None,
                "z_image_vae": "ae.safetensors" if use_z_image_generation else None,
                "installed_controlnets": installed_controlnets,
                "applied_controlnets": guide_models,
                "installed_loras": installed_loras,
                "applied_loras": [name for name, _ in applied_loras],
                "pose_guided": pose_guided,
                "local_high_resolution_crop": workflow_strategy == "local_crop_inpaint_v2",
                "ordinary_checkpoint_inpaint_encoder": "VAEEncodeForInpaint",
                "whole_asset_prompt_guard": run.spec.asset_kind == "character",
                "lora_trigger_words": lora_trigger_words,
                "device_policy": run.device_policy,
                "candidate_budget": candidate_budget,
                "concept_width": concept_width,
                "concept_height": concept_height,
                "tiled_vae": run.vae_tiling,
                "effective_positive_prompt": (
                    qwen_edit_prompt if use_qwen_image_generation
                    else plain_positive if use_z_image_generation
                    else effective_positive if pose_guided
                    else plain_positive
                ),
                "effective_negative_prompt": (
                    qwen_edit_negative if use_qwen_image_generation
                    else plain_negative if use_z_image_generation
                    else effective_negative if pose_guided
                    else plain_negative
                ),
            },
        )
        self.store.evidence(
            run,
            "D1",
            profile_path,
            evidence_id=f"d1-i{stage.iteration:02d}-workflow-profile",
            label=f"ComfyUI workflow profile, iteration {stage.iteration}",
            media_type="application/json",
            metrics={
                "iteration": stage.iteration,
                "selectable": False,
                "role": "workflow_profile",
                "workflow_strategy": workflow_strategy,
            },
        )
        candidates: list[tuple[str, Path, dict[str, object]]] = []
        verdicts: dict[str, tuple[list, list]] = {}
        source_upload = None
        mask_upload = None
        correction_source: Path | None = None
        correction_mask: Path | None = None
        correction_crop_box: tuple[int, int, int, int] | None = None
        if correction and not use_generator_model and correction.operation_id != "regenerate_complete_asset":
            source_item = next(
                (item for item in stage.evidence if item.evidence_id == correction.base_evidence_id),
                None,
            )
            if source_item is None or not source_item.media_type.startswith("image/"):
                raise RuntimeError("Qwen correction selected a base that is not a visual candidate")
            correction_source = self.store.artifact_path(run.run_id, source_item.relative_path)
            crop, correction_mask, correction_crop_box = _prepare_inpaint_crop(
                correction_source,
                correction.edit_box_normalized,
                attempt_root / "local_repair",
            )
            upload_folder = f"text2model_studio/{run.run_id}/i{stage.iteration:02d}"
            source_upload = comfy.upload_image(crop.name, crop.read_bytes(), upload_folder)
            mask_upload = comfy.upload_image(
                correction_mask.name,
                correction_mask.read_bytes(),
                upload_folder,
            )
            for role, path, label in (
                ("repair_crop", crop, "High-resolution local correction crop"),
                ("correction_mask", correction_mask, "Feathered local correction mask"),
            ):
                self.store.evidence(
                    run,
                    "D1",
                    path,
                    evidence_id=f"d1-i{stage.iteration:02d}-{role}",
                    label=f"{label}, iteration {stage.iteration}",
                    media_type="image/png",
                    metrics={
                        "iteration": stage.iteration,
                        "selectable": False,
                        "operation_id": correction.operation_id,
                        "base_evidence_id": correction.base_evidence_id,
                        "workflow_strategy": workflow_strategy,
                    },
                )
        # Both the shield-repair "measure before act" guard and the equipment
        # conformance check below need a vision-capable qwen provider. Real
        # StudioQwen always has visual_presence; a test double that models an
        # older/narrower interface (most of this suite's FakeQwen instances)
        # may not, and must fall back to the pre-existing behaviour exactly
        # -- unconditional repair, no conformance report -- rather than raise
        # AttributeError deep inside a stage that a hundred other tests drive
        # through without caring about this specific mechanism.
        qwen_supports_vision_presence = callable(getattr(qwen, "visual_presence", None))
        ai_chooses = gate_owner(run.autonomy, "D1") == "ai" and "concept_candidates" not in stage_overrides
        planned = len(candidate_seeds)
        checked = bool(concept_checks) or (bool(run.requirements) and callable(getattr(qwen, "judge_requirements", None)))
        if checked:
            limit = max(planned, int(self._stage_settings(run, "D1").get("requirement_max_candidates", 6)))
            while len(candidate_seeds) < limit:
                candidate = (candidate_seeds[-1] + 0x9E3779B97F4A7C15) % (2**63 - 1)
                if candidate not in candidate_seeds:
                    candidate_seeds.append(candidate)
        retry_focus = ""
        for index, seed in enumerate(candidate_seeds, start=1):
            met = any(item[2].get("selectable") is True and item[2].get("requirements_ok") is True for item in candidates)
            # The judge needs one candidate that meets the brief; a person gets the configured number to compare.
            if checked and met and (ai_chooses or index > planned):
                break
            evidence_id = f"d1-i{stage.iteration:02d}-candidate-{index}"
            self._progress(
                run,
                "D1",
                0.15 + (index - 1) * (0.58 / max(1, len(candidate_seeds))),
                f"ComfyUI is rendering concept {index} of {len(candidate_seeds)} (seed {seed}).",
                phase="concept_generation",
                current=index,
                total=len(candidate_seeds),
                unit="candidates",
            )
            if use_qwen_image_generation:
                workflow = qwen_image_2512_workflow(
                    prompt=(retry_focus + " " + qwen_edit_prompt).strip()[:1400],
                    negative_prompt=qwen_edit_negative,
                    seed=seed,
                    prefix=f"Text2ModelStudio/{run.run_id}/concept/i{stage.iteration:02d}_{index}",
                    width=concept_width,
                    height=concept_height,
                    tiled_vae=run.vae_tiling,
                )
            elif use_z_image_generation:
                workflow = z_image_turbo_workflow(
                    prompt=(retry_focus + " " + plain_positive).strip()[:1400],
                    negative_prompt=plain_negative,
                    seed=seed,
                    prefix=f"Text2ModelStudio/{run.run_id}/concept/i{stage.iteration:02d}_{index}",
                    width=concept_width,
                    height=concept_height,
                    tiled_vae=run.vae_tiling,
                )
            elif (
                correction
                and correction.operation_id != "regenerate_complete_asset"
                and source_upload
                and mask_upload
            ):
                workflow = inpaint_workflow(
                    checkpoint=run.checkpoint,
                    positive=(retry_focus + " " + plain_positive).strip()[:1400],
                    negative=plain_negative,
                    seed=seed,
                    prefix=f"Text2ModelStudio/{run.run_id}/concept/i{stage.iteration:02d}_{index}",
                    source_image=source_upload,
                    mask_image=mask_upload,
                    denoise=correction.denoise,
                    loras=applied_loras,
                    tiled_vae=run.vae_tiling,
                )
            else:
                workflow = concept_workflow(
                    checkpoint=run.checkpoint,
                    positive=(retry_focus + " " + (effective_positive if pose_guided else plain_positive)).strip()[:1400],
                    negative=effective_negative if pose_guided else plain_negative,
                    seed=seed,
                    prefix=f"Text2ModelStudio/{run.run_id}/concept/i{stage.iteration:02d}_{index}",
                    loras=applied_loras,
                    control_guides=control_guides,
                    steps=run.concept_steps,
                    cfg=run.concept_cfg,
                    width=concept_width,
                    height=concept_height,
                    tiled_vae=run.vae_tiling,
                )
            outputs = comfy.generate(
                workflow=workflow,
                destination=attempt_root / f"candidate-{index}",
            )
            image = outputs[0]
            if correction_source and correction_mask and correction_crop_box:
                image = _composite_inpaint_crop(
                    correction_source,
                    image,
                    correction_mask,
                    correction_crop_box,
                    attempt_root / f"candidate-{index}" / "composited_full_image.png",
                )
            shield_repaired = False
            shield_repair_skipped_reason = ""
            shield_duplicate_risk_similarity: float | None = None
            if not use_generator_model and deferred_shield is not None and not (
                correction and correction.operation_id != "regenerate_complete_asset"
            ):
                shield_dir = attempt_root / f"candidate-{index}" / "shield_repair"
                shield_box = _limb_repair_box(deferred_shield.side)
                # Measure before acting. This repair used to run
                # unconditionally, regardless of whether the base render had
                # already honored -- or, as observed on a real run, ignored --
                # its own "this side is empty" instruction. Only the target
                # region is checked here (a cheap, narrow question); a stray
                # item that landed somewhere ELSE on the character is not
                # this candidate's target box and is what the deterministic
                # check below and check_equipment_conformance() after the
                # loop exist to catch instead.
                # Short and generic (category noun, not the full spec
                # description) -- see spec_conformance.py's presence-check
                # comment for the live-verified reason: the verbose,
                # spec-worded phrasing measurably degrades the 4B reviewer's
                # accuracy on the exact same crop.
                already_present = qwen_supports_vision_presence and presence_check(
                    qwen,
                    image,
                    shield_box,
                    f"Does this image already clearly show a {deferred_shield.category}?",
                )
                if already_present:
                    shield_repair_skipped_reason = "already_present_in_target_region"
                else:
                    shield_crop, shield_mask, shield_crop_box = _prepare_inpaint_crop(
                        image, shield_box, shield_dir
                    )
                    shield_upload_folder = f"text2model_studio/{run.run_id}/i{stage.iteration:02d}"
                    shield_crop_upload = comfy.upload_image(
                        shield_crop.name, shield_crop.read_bytes(), shield_upload_folder
                    )
                    shield_mask_upload = comfy.upload_image(
                        shield_mask.name, shield_mask.read_bytes(), shield_upload_folder
                    )
                    shield_positive, shield_negative = _deferred_shield_repair_prompts(deferred_shield)
                    shield_workflow = inpaint_workflow(
                        checkpoint=run.checkpoint,
                        positive=shield_positive,
                        negative=shield_negative,
                        seed=seed + 1,
                        prefix=f"Text2ModelStudio/{run.run_id}/concept/i{stage.iteration:02d}_{index}_shield",
                        source_image=shield_crop_upload,
                        mask_image=shield_mask_upload,
                        denoise=0.75,
                        loras=applied_loras,
                        tiled_vae=run.vae_tiling,
                    )
                    shield_generated = comfy.generate(
                        workflow=shield_workflow,
                        destination=shield_dir / "generated",
                    )[0]
                    # Deterministic, model-free second layer, run before the
                    # paste: does the patch about to be pasted already closely
                    # resemble something present elsewhere in the base image?
                    # A near-duplicate here is the pixel-level signature of the
                    # observed bug (a stray shield the base render produced,
                    # plus a second one about to be pasted in). Recorded, not
                    # blocking on its own -- a stylized render can legitimately
                    # false-positive here -- so check_equipment_conformance()
                    # after the loop is the semantic, authoritative check.
                    crop_width = shield_crop_box[2] - shield_crop_box[0]
                    crop_height = shield_crop_box[3] - shield_crop_box[1]
                    _duplicate_found, shield_duplicate_risk_similarity = patch_already_present_elsewhere(
                        image,
                        shield_generated,
                        exclude_box=shield_crop_box,
                        template_resize=(max(1, crop_width), max(1, crop_height)),
                    )
                    image = _composite_inpaint_crop(
                        image, shield_generated, shield_mask, shield_crop_box, shield_dir / "composited.png"
                    )
                    shield_repaired = True
            equipment_conformance = (
                check_equipment_conformance(qwen, image, run.spec)
                if qwen_supports_vision_presence
                else EquipmentConformanceReport(conforms=True)
            )
            if equipment_conformance.violations:
                conformance_path = attempt_root / f"candidate-{index}" / "equipment_conformance.json"
                _write_json(conformance_path, equipment_conformance.model_dump(mode="json"))
                self.store.evidence(
                    run,
                    "D1",
                    conformance_path,
                    evidence_id=f"{evidence_id}-equipment-conformance",
                    label=f"Equipment contract check, candidate {index}",
                    media_type="application/json",
                    metrics={"iteration": stage.iteration, "selectable": False},
                )
            alpha_preview = attempt_root / f"candidate-{index}" / "geometry_ready_rgba.png"
            alpha_error = ""
            try:
                alpha_metrics = make_chroma_alpha(image, alpha_preview, key=backdrop)
            except Exception as exc:
                alpha_metrics = {"meaningful_alpha": False}
                alpha_error = f"{type(exc).__name__}: {exc}"
                alpha_preview = None
            quality = assess_concept_image(
                image,
                alpha_preview,
                minimum_score=run.concept_min_quality_score,
                backdrop=backdrop,
            )
            if alpha_preview is not None:
                self.store.evidence(
                    run,
                    "D1",
                    alpha_preview,
                    evidence_id=f"{evidence_id}-geometry-ready-alpha",
                    label=f"Deterministic geometry-ready alpha, candidate {index}",
                    media_type="image/png",
                    metrics={
                        **alpha_metrics,
                        "iteration": stage.iteration,
                        "selectable": False,
                        "role": "geometry_ready_alpha",
                        "source_evidence_id": evidence_id,
                    },
                )
            quality_path = attempt_root / f"candidate-{index}" / "concept_quality.json"
            _write_json(
                quality_path,
                {
                    **quality.model_dump(mode="json"),
                    "alpha_error": alpha_error or None,
                    "equipment_conforms": equipment_conformance.conforms,
                    "equipment_violations": equipment_conformance.violations,
                },
            )
            self.store.evidence(
                run,
                "D1",
                quality_path,
                evidence_id=f"{evidence_id}-quality",
                label=f"Deterministic concept quality assessment, candidate {index}",
                media_type="application/json",
                metrics={
                    "iteration": stage.iteration,
                    "selectable": False,
                    "role": "concept_quality",
                    "quality_score": quality.score,
                    "quality_gate_passed": quality.hard_requirements_satisfied,
                },
            )
            requirement_metrics, check_results, wanted_results = self._check_concept_requirements(
                run, qwen, concept_checks, image, alpha_preview, attempt_root / f"candidate-{index}",
                evidence_id=evidence_id, iteration=stage.iteration,
                usable=equipment_conformance.conforms and quality.hard_requirements_satisfied,
            )
            verdicts[evidence_id] = (check_results, wanted_results)
            construction_ok = self._construction_view_check(run, wanted_results)
            metrics = _image_metrics(image)
            metrics.update(
                {
                    **requirement_metrics,
                    "retry_focus": retry_focus,
                    "seed": seed,
                    "iteration": stage.iteration,
                    # A candidate with a detected equipment duplicate must
                    # not be approvable at all -- StudioStore.decide() already
                    # hard-enforces this boolean at approval time, so this is
                    # the actual gate, not just a recorded finding. Without
                    # it, D1's own free-form critic (proven unreliable for
                    # counting -- see spec_conformance.py's module docstring)
                    # remains the only thing standing between a duplicated
                    # candidate and approval.
                    "selectable": (
                        equipment_conformance.conforms and quality.hard_requirements_satisfied and construction_ok
                    ),
                    "construction_view_ok": construction_ok,
                    "operation_id": correction.operation_id if correction else "regenerate_complete_asset",
                    "backdrop": backdrop,
                    "base_evidence_id": correction.base_evidence_id if correction else "",
                    "workflow_strategy": workflow_strategy,
                    "concept_backend": (
                        "qwen_image_2512" if use_qwen_image_generation
                        else "z_image_turbo" if use_z_image_generation
                        else "sdxl"
                    ),
                    "controlnet_count": len(control_guides),
                    "lora_count": len(applied_loras),
                    "local_high_resolution_crop": correction_crop_box is not None,
                    "deferred_shield_repaired": shield_repaired,
                    "deferred_shield_repair_skipped_reason": shield_repair_skipped_reason,
                    "shield_repair_duplicate_risk_similarity": shield_duplicate_risk_similarity,
                    "equipment_conformance_ok": equipment_conformance.conforms,
                    "equipment_conformance_violations": "; ".join(equipment_conformance.violations),
                    **quality.metrics,
                    "quality_reasons": "; ".join(quality.reasons),
                    "alpha_error": alpha_error,
                }
            )
            self.store.evidence(
                run,
                "D1",
                image,
                evidence_id=evidence_id,
                label=f"Concept {index}, iteration {stage.iteration}",
                media_type="image/png",
                metrics=metrics,
            )
            candidates.append((evidence_id, image, metrics))
            retry_focus = concept_retry_emphasis(
                run.requirements, wanted_results, figure=run.spec.asset_kind in {"character", "creature"}
            )
        ranked_candidates = sorted(
            candidates,
            key=lambda item: (
                item[2].get("selectable") is True,
                item[2].get("requirements_ok") is True,
                item[2].get("requirements_ok") is not False,
                float(item[2].get("quality_score", 0.0)),
            ),
            reverse=True,
        )
        board_candidates = ranked_candidates[: run.concept_review_limit]
        selectable = [item for item in ranked_candidates if item[2].get("selectable") is True]
        meeting = [item for item in selectable if item[2].get("requirements_ok") is True]
        review_candidates = (meeting or selectable)[: run.concept_review_limit]
        comparison_board = _concept_comparison_board(
            self.store,
            run,
            stage,
            board_candidates,
            attempt_root / "previous_vs_current.png",
        )
        self.store.evidence(
            run,
            "D1",
            comparison_board,
            evidence_id=f"d1-i{stage.iteration:02d}-comparison-board",
            label=f"Previous rejection versus current candidates, iteration {stage.iteration}",
            media_type="image/png",
            metrics={"iteration": stage.iteration, "selectable": False},
        )
        self._progress(
            run,
            "D1",
            0.82,
            "Qwen critic is reading the deterministically pre-ranked evidence board.",
            phase="semantic_review",
            current=len(review_candidates),
            total=len(candidates),
            unit="ranked candidates",
        )
        if not review_candidates:
            review = StudioQwenReview(
                review_id=f"d1.deterministic-reject-{stage.iteration:02d}",
                stage_id="D1",
                iteration=stage.iteration,
                summary=(
                    "No concept reached semantic review because every candidate failed a deterministic "
                    "production gate. The images remain visible as non-approvable evidence."
                ),
                issues=["all candidates failed deterministic production gates"],
                candidate_ranking=[],
                recommended_evidence_id=None,
                recommended_changes=["Correct the recorded alpha, framing, or equipment failures and retry."],
                confidence=1.0,
                hard_requirements_satisfied=False,
                request_human_review=stage.iteration >= 6,
            )
        else:
            try:
                first = (meeting or review_candidates)[0][0]
                judged_first = verdicts.get(first, ([], []))[1]
                if judged_first and self._checklist_decides(run, qwen):
                    review = self._verdict_review(
                        run, stage, "D1", judged_first, first, ranking=[item[0] for item in review_candidates],
                        note=f"{len(meeting)} of {len(candidates)} candidates meet every checked requirement.",
                    )
                else:
                    review = qwen.review_concepts(
                        run.spec,
                        stage,
                        review_candidates,
                        comparison_board=comparison_board,
                    )
            except Exception as exc:
                review = StudioQwenReview(
                    review_id=f"d1.qwen.unavailable-{stage.iteration:02d}",
                    stage_id="D1",
                    iteration=stage.iteration,
                    summary=(
                        "The Qwen critic did not finish inside the bounded review window. The generated images are "
                        "available now; no candidate is automatically recommended."
                    ),
                    issues=[f"Qwen critic error: {type(exc).__name__}: {exc}"],
                    candidate_ranking=[item[0] for item in review_candidates],
                    recommended_evidence_id=None,
                    recommended_changes=["Use the human decision as the next optimizer instruction."],
                    confidence=0.0,
                    hard_requirements_satisfied=False,
                    request_human_review=True,
                )
        if checked and review_candidates and not meeting:
            # The checks decide: a critic that liked a four-legged stool for a three-legged brief is overruled.
            failures = [str(review_candidates[0][2].get("requirement_failures") or "the brief's counts could not be verified")]
            review = review.model_copy(update={
                "hard_requirements_satisfied": False,
                "issues": [*(f"Requirement not met: {item}" for item in failures), *review.issues][:6],
                "recommended_changes": [counted or "Match every requirement in the brief.", *review.recommended_changes][:6],
            })
        elif meeting and review.recommended_evidence_id not in {item[0] for item in meeting}:
            review = review.model_copy(update={"recommended_evidence_id": meeting[0][0]})
        if meeting and not review.hard_requirements_satisfied and not review.issues:
            # A veto that names no defect does not outweigh passing every check from the brief: in a live run the
            # broad critic vetoed six good tripods this way, each costing another generation.
            review = review.model_copy(update={"hard_requirements_satisfied": True})
        chosen = review.recommended_evidence_id or (review_candidates[0][0] if review_candidates else "")
        check_results, wanted_results = verdicts.get(chosen, ([], []))
        if wanted_results or check_results:
            self._record_concept_verdicts(
                run, stage, attempt_root, check_results, wanted_results, artifact=chosen,
                others={key: value[1] for key, value in verdicts.items()},
            )
            review = self._apply_requirements(run, review, wanted_results)
        stage.qwen_reviews.append(review)
        review_path = attempt_root / "qwen_review.json"
        _write_json(review_path, review.model_dump(mode="json"))
        self.store.evidence(
            run,
            "D1",
            review_path,
            evidence_id=f"d1-i{stage.iteration:02d}-qwen-review",
            label=f"Qwen comparison, iteration {stage.iteration}",
            media_type="application/json",
            metrics={"confidence": review.confidence, "selectable": False},
        )
        stage.metrics = {
            "iteration": stage.iteration,
            "candidate_count": len(candidates),
            "selectable_candidate_count": sum(
                item[2].get("selectable") is True for item in candidates
            ),
            "best_deterministic_quality_score": max(
                (float(item[2].get("quality_score", 0.0)) for item in candidates),
                default=0.0,
            ),
            "review_candidate_count": len(review_candidates),
            "qwen_confidence": review.confidence,
            "recommended_evidence_id": review.recommended_evidence_id or "",
            "hard_requirements_satisfied": review.hard_requirements_satisfied,
            "workflow_strategy": workflow_strategy,
            "controlnet_count": len(control_guides),
            "lora_count": len(applied_loras),
        }
        stage.progress = 1
        stage.finished_at = utc_now()
        judged_miss = bool(wanted_results) and any(item[2].get("selectable") is True for item in candidates)
        automatically_retry = not judged_miss and (
            not any(item[2].get("selectable") is True for item in candidates)
            or (
                is_rejected_retry
                and not review.hard_requirements_satisfied
                and review.confidence >= 0.6
            )
        ) and stage.iteration < 6
        if automatically_retry:
            stage.state = "rejected"
            stage.message = (
                "No candidate cleared the deterministic and semantic requirements. "
                "The next bounded candidate search will run automatically."
            )
            run.state = "running"
            self.store.event(
                run,
                "qwen_referee_rejected",
                {
                    "stage_id": "D1",
                    "iteration": stage.iteration,
                    "summary": review.summary,
                },
            )
            return
        stage.state = "awaiting_review"
        stage.message = (
            "Six bounded searches produced no approvable concept. Review the recorded failures, then edit, "
            "retry, or roll back."
            if not review_candidates
            else "Concept candidates and Qwen comparison are ready for your approval or rejection."
        )
        run.state = "awaiting_review"
        self.store.event(
            run,
            "human_gate_ready",
            {
                "stage_id": "D1",
                "iteration": stage.iteration,
                "recommended_evidence_id": review.recommended_evidence_id,
            },
        )

    def _selected_evidence(self, run: StudioRun, stage_id: str):
        stage = run.stage(stage_id)
        approvals = [item for item in stage.human_decisions if item.decision == "approve"]
        if not approvals or not approvals[-1].selected_evidence_id:
            raise RuntimeError(f"{stage_id} has no approved selected evidence")
        evidence = next((item for item in stage.evidence if item.evidence_id == approvals[-1].selected_evidence_id), None)
        if evidence is None:
            raise RuntimeError(f"selected {stage_id} evidence no longer exists")
        return evidence

    def _selected_evidence_path(self, run: StudioRun, stage_id: str) -> Path:
        stage = run.stage(stage_id)
        approvals = [item for item in stage.human_decisions if item.decision == "approve"]
        if not approvals or not approvals[-1].selected_evidence_id:
            raise RuntimeError(f"{stage_id} has no approved selected evidence")
        evidence_id = approvals[-1].selected_evidence_id
        evidence = next((item for item in stage.evidence if item.evidence_id == evidence_id), None)
        if evidence is None:
            raise RuntimeError(f"selected {stage_id} evidence no longer exists")
        return self.store.artifact_path(run.run_id, evidence.relative_path)

    def _latest_evidence_path(
        self,
        run: StudioRun,
        stage_id: str,
        *,
        media_type: str | None = None,
        role: str | None = None,
    ) -> Path:
        # When a decision selected a particular attempt (the judge's or a person's pick of the best one, which
        # need not be the newest), the stage's artifacts come from that attempt. Falling back to the newest
        # matching file keeps stages whose evidence ids carry no attempt number working as before.
        preferred = self._approved_iteration(run, stage_id)
        for wanted_iteration in ([preferred, None] if preferred is not None else [None]):
            for item in reversed(run.stage(stage_id).evidence):
                if wanted_iteration is not None and evidence_iteration(item.evidence_id) != wanted_iteration:
                    continue
                if media_type is not None and item.media_type != media_type:
                    continue
                if role is not None and item.metrics.get("role") != role:
                    continue
                return self.store.artifact_path(run.run_id, item.relative_path)
        raise RuntimeError(f"{stage_id} has no evidence matching media_type={media_type!r}, role={role!r}")

    def _stage_settings(
        self,
        run: StudioRun,
        stage_id: str,
    ) -> dict[str, Any]:
        """Resolved [stages.<id>] configuration for this run's profile.

        Resolved per call rather than cached on the run so a profile edit
        takes effect on the next attempt; the run pins only WHICH profile
        (run.profile), not a frozen copy of its values. Returns {} if the
        profile or section is missing, so a stage always falls back to its
        own documented default rather than failing on configuration."""
        try:
            resolved = resolve_settings(profile=run.profile)
        except FileNotFoundError:
            return dict(run.stage_parameters.get(stage_id, {}))
        section = resolved.values.get("stages", {}).get(stage_id)
        params = run.stage_parameters.get(stage_id, {})
        values = {**(section if isinstance(section, dict) else {}), **params}
        if (stage_id == "D2" and values.get("character_backend") and run.spec is not None
                and run.spec.asset_kind in {"character", "creature"} and run.spec.behavior == "deformable_animated"
                and not ({"backend", "worker_id"} & params.keys())):
            values["backend"] = values["worker_id"] = values["character_backend"]
        return values

    def _measured_landmarks(self, run: StudioRun, source: Path, attempt_root: Path, settings: dict[str, Any]) -> dict | None:
        """The rig's landmarks measured on this body by a learned rigger (D4 setting ``landmarks = "skintokens"``), or ``None``
        for the worker's own fixed proportions. The proportions put the joints outside every generated body they met; with the
        measured ones all 21 are inside on four rebuilt characters (17 December). A rigger that fails, or a skeleton that is
        not a biped, is recorded and the proportions are used: a rig the judge can correct beats no rig."""
        if str(settings.get("landmarks", "proportions")) != "skintokens":
            return None
        digest = sha256_file(source)
        stage_root = attempt_root.parent
        for earlier in sorted(stage_root.glob("iteration-*/skintokens/landmarks.json"), reverse=True):
            try:                                       # a retry of the same mesh does not rig it again
                saved = json.loads(earlier.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if saved.get("mesh_sha256") == digest and isinstance(saved.get("landmarks"), dict):
                return saved["landmarks"]
        out = attempt_root / "skintokens"
        script = resource_root() / "adapters" / "skintokens_landmarks.py"
        command = [sys.executable, str(script), "--mesh", str(source), "--output-directory", str(out)]
        rigged = next((folder / "skintokens_rig.glb" for folder in sorted(stage_root.glob("iteration-*/skintokens"), reverse=True)
                       if (folder / "skintokens_rig.glb").is_file() and (folder / "mesh.sha256").is_file()
                       and (folder / "mesh.sha256").read_text(encoding="utf-8").strip() == digest), None)
        if rigged is not None:                         # this mesh was rigged on an earlier attempt: read that skeleton again
            command += ["--rigged", str(rigged)]
        elif isinstance(settings.get("skintokens_command"), list):
            command += ["--command", json.dumps(settings["skintokens_command"])]
        self._progress(run, "D4", 0.05, "A learned rigger is measuring where this body's joints are.")
        completed = self._run_script(command, timeout=float(settings.get("skintokens_timeout_seconds", 900)))
        if (out / "skintokens_rig.glb").is_file():
            (out / "mesh.sha256").write_text(digest + "\n", encoding="utf-8")
        path = out / "landmarks.json"
        if completed.returncode != 0 or not path.is_file():
            reason = ((getattr(completed, "stderr", "") or "") + (getattr(completed, "stdout", "") or "")).strip()[-500:]
            self.store.event(run, "rig_landmarks_fallback", {"stage_id": "D4", "wanted": "skintokens", "used": "proportions",
                                                             "reason": reason or f"exit {completed.returncode}"})
            return None
        saved = json.loads(path.read_text(encoding="utf-8"))
        saved["mesh_sha256"] = digest
        path.write_text(json.dumps(saved, indent=1) + "\n", encoding="utf-8")
        self.store.evidence(run, "D4", path, evidence_id=f"d4-i{run.stage('D4').iteration:02d}-measured-landmarks",
                            label="Joint positions measured by the learned rigger", media_type="application/json",
                            metrics={"iteration": run.stage("D4").iteration, "selectable": False, "role": "measured_landmarks",
                                     "rigger_joints": saved.get("joints")})
        return saved["landmarks"]

    @staticmethod
    def _motion_command_prefix() -> list[str]:
        """The Python of the motion environment (torch and transformers), or [] when this machine names none."""
        try:
            binding = worker_binding(load_local_config(), "motion")
        except (OSError, ValueError):
            return []
        return [str(part) for part in binding.command_prefix[:1]] if binding is not None else []

    def _held_items(self, run: StudioRun, source: Path, attempt_root: Path, settings: dict[str, Any]) -> tuple[Path | None, bool]:
        """What the character holds, marked on its mesh for the rig (D4 setting ``held_items = "finder"``), and whether the rig should
        still guess at pieces. The guess stays for an item the finder is not sure of, and whenever the finder cannot run; a character
        found holding nothing has no piece to guess at (a knight whose brief says sword and shield came with empty hands).

        The finder also looks where the brief names nothing: pictures are drawn with things nobody asked for (a scepter beside a tower
        shield, 23 December), and those bent. On empty hands that is one question to the vision model. Nothing is guessed there."""
        apart = self._equipment_apart(run)
        if apart:
            return None, False                                               # made on their own: this body holds nothing
        named = carries_drawn(run.spec, apart)
        if str(settings.get("held_items", "guess")) != "finder":
            return None, named
        digest, folder, answer = sha256_file(source), attempt_root / "held_items", None
        for earlier in sorted(attempt_root.parent.glob("iteration-*/held_items/mesh.sha256"), reverse=True):
            if earlier.read_text(encoding="utf-8").strip() == digest:       # a retry of the same mesh does not look again
                folder, answer = earlier.parent, "kept"
                break
        if answer is None:
            weights = str(settings.get("held_items_weights") or "")
            names = [item.equipment_id.replace("_", " ") for item in run.spec.equipment if item.category in {"weapon", "shield"}]
            python = self._motion_command_prefix()
            reason = "held_items_weights names no folder" if not weights or not Path(weights).is_dir() else "" if python else "no motion environment"
            if not reason:
                self._progress(run, "D4", 0.08, "The vision model is marking what the character holds.")
                command = [*python, str(resource_root() / "adapters" / "held_item_finder.py"), "--mesh", str(source), "--weights", weights,
                           "--model", str(settings.get("held_items_model", "qwen3-vl:8b-instruct")), "--output-directory", str(folder), "--items", *names]
                completed = self._run_script(command, timeout=float(settings.get("held_items_timeout_seconds", 900)))
                if completed.returncode != 0 or not (folder / "held_items.json").is_file() or not (folder / "held_items.npz").is_file():
                    output = (getattr(completed, "stderr", "") or "") + (getattr(completed, "stdout", "") or "")
                    reason = output.strip()[-500:] or f"exit {completed.returncode}"
            if reason:
                self.store.event(run, "held_items_fallback", {"stage_id": "D4", "wanted": "finder", "used": "guess" if named else "nothing", "reason": reason})
                return None, named
            (folder / "mesh.sha256").write_text(digest + "\n", encoding="utf-8")
        verdicts = {name: entry["verdict"] for name, entry in json.loads((folder / "held_items.json").read_text(encoding="utf-8"))["items"].items()}
        self.store.evidence(run, "D4", folder / "held_items.json", evidence_id=f"d4-i{run.stage('D4').iteration:02d}-held-items",
                            label="What the character holds", media_type="application/json",
                            metrics={"iteration": run.stage("D4").iteration, "selectable": False, "role": "held_items", **verdicts})
        found = any(answer == "found" for answer in verdicts.values())
        return (folder / "held_items.npz") if found else None, any(answer == "not sure" for answer in verdicts.values())

    def _deliver_sprites(self, run: StudioRun, stage: StudioStageState) -> None:
        """D9 for a character with sprites: directional sheets rendered and packaged from the surface master, and reviewed."""
        self._progress(run, "D9", 0.08, "Rendering and packaging directional motion sprites from one surface master.")
        chain = self._run_motion_chain(run, stop_after="sprite_qwen_review")
        package = chain / "sprites" / "package"
        board = package / "sprite_review.png"
        manifest = package / "candidate_unit_manifest.json"
        mediator_path = package / "qwen_sprite_mediator.json"
        for required in (board, manifest, mediator_path):
            if not required.is_file():
                raise RuntimeError(f"D9 sprite chain did not publish {required}")
        manifest_value = json.loads(manifest.read_text(encoding="utf-8"))
        mediator = json.loads(mediator_path.read_text(encoding="utf-8"))
        passed = bool(manifest_value.get("automatic_gate_passed")) and mediator.get(
            "corrected_overall"
        ) == "ready_for_unity_candidate"
        self.store.evidence(
            run,
            "D9",
            board,
            evidence_id=f"d9-i{stage.iteration:02d}-sprite-board",
            label="Directional motion sprite package",
            media_type="image/png",
            metrics={
                "iteration": stage.iteration,
                "selectable": False,
                "role": "delivery_board",
                "automatic_gate_passed": passed,
            },
        )
        for evidence_id, path, label, role in (
            (f"d9-i{stage.iteration:02d}-manifest", manifest, "Hash-bound sprite manifest", "delivery_manifest"),
            (f"d9-i{stage.iteration:02d}-mediator", mediator_path, "Qwen sprite mediator", "delivery_mediator"),
        ):
            self.store.evidence(
                run,
                "D9",
                path,
                evidence_id=evidence_id,
                label=label,
                media_type="application/json",
                metrics={"iteration": stage.iteration, "selectable": False, "role": role},
            )
        stage.metrics = {
            "automatic_gate_passed": passed,
            "qwen_mediator": mediator.get("corrected_overall", "uncertain"),
            "source_master_sha256": manifest_value.get("source_master_sha256", ""),
        }

    def _character_sprites(self, run: StudioRun) -> bool:
        """Whether a character is also delivered as directional sprite sheets (D9 setting ``sprites``; ``make`` turns it off
        unless ``--sprites``). Sprites are a second product: the slowest step of a make (46 seconds to 6 minutes of 6 to 15,
        18 December) and of no use to someone who asked for a GLB."""
        return str(self._stage_settings(run, "D9").get("sprites", "on")).strip().lower() not in {"off", "false", "no", "0"}

    def _measure_character(self, run, stage, character):
        """Measure the final GLB against all requested equipment before spending time on renders."""
        source = self._find_evidence(stage, f"d9-i{stage.iteration:02d}-character-glb")
        if source is None or sha256_file(character) != source.sha256:
            raise RuntimeError("Missing or changed D9 character. Re-export the GLB.")
        separate = run.stage("D0").metrics.get("equipment") == "apart"
        spec = self._full_assembly_spec(run) if separate else run.spec
        self._progress(run, "D9", 0.3, "Measuring the delivered character in motion.")
        with trace.span("measure", "delivered_character"):
            measured = measure_delivered(character, carried=carries(spec), attachments=self._made_props(run))
        blockers = delivery_blockers(measured, spec.equipment, separate=separate)
        measurement = character.with_name("delivery_measurement.json")
        binding = {"source_glb_sha256": source.sha256, "automatic_gate_passed": not blockers}
        _write_json(measurement, {"schema_version": 2, "rigid_limit": RIGID_LIMIT, **measured,
                                  **binding, "blockers": blockers})
        self.store.evidence(
            run, "D9", measurement, evidence_id=f"d9-i{stage.iteration:02d}-measurement",
            label="The delivered character measured in motion", media_type="application/json",
            metrics={**binding, "iteration": stage.iteration, "selectable": False, "role": "delivery_measurement"})
        if blockers:
            stage.metrics = {**binding, "delivery_blockers": len(blockers), "carried_pieces": len(measured["pieces"])}
            raise RuntimeError("D9 character motion failed. " + " ".join(blockers[:3]))
        return measured

    def _require_character_measurement(self, run, digest):
        stage = run.stage("D9")
        item = self._find_evidence(stage, f"d9-i{stage.iteration:02d}-measurement")
        if (not item or item.metrics.get("source_glb_sha256") != digest
                or item.metrics.get("automatic_gate_passed") is not True
                or sha256_file(self._evidence_path(run, item)) != item.sha256):
            raise RuntimeError("Missing, failed or changed character motion evidence. Rebuild D9.")

    def _deliver_character(self, run: StudioRun, stage: StudioStageState, character: Path | None) -> None:
        """D9 for a character without sprites: the delivered GLB is measured in motion and shown action by action.

        Until 18 December nothing looked at the delivered file moving; a bent weapon was found by the owner's eye. The file
        is posed at 24 times of every action (``articulation.delivered``): the worst share of stretched edges and the worst
        bend of anything an arm carries are recorded with the board the judge sees."""
        if character is None:
            raise RuntimeError("D9 could not export the painted, rigged and animated character; see character_glb_unavailable")
        attempt_root = self.store.run_root(run.run_id) / "D9_delivery" / f"iteration-{stage.iteration:02d}"
        measured = self._measure_character(run, stage, character)
        bending = [piece for action in measured["actions"].values() for piece in action["pieces"] if piece > RIGID_LIMIT]
        self._progress(run, "D9", 0.5, "Rendering every action of the delivered character.")
        frames = attempt_root / "actions"
        rendered = self._run_script(
            [str(self._configured_blender()), "--background", "--factory-startup", "--python-exit-code", "1",
             "--python", str(resource_root() / "adapters" / "render_character_actions.py"), "--",
             "--input", str(character), "--output-directory", str(frames), "--views-directory", str(attempt_root / "views"),
             "--frames", "16"],
            timeout=900)
        index = frames / "index.json"
        if rendered.returncode != 0 or not index.is_file():
            raise RuntimeError(f"D9 could not render the delivered character's actions: {(rendered.stdout + rendered.stderr)[-800:]}")
        board = attempt_root / "action_board.png"
        drawn = json.loads(index.read_text(encoding="utf-8"))
        if {name for name, files in (drawn.get("actions") or {}).items() if files} != set(measured["actions"]):
            raise RuntimeError("Rendered actions differ from the measured GLB actions. Rebuild D9.")
        labels = self._action_labels(run, sorted(drawn["actions"]))
        # The final review judges the delivered file, not the paint stage's pictures of the body: those show no prop
        # joined at delivery, and none of the generator's own texture (19 December).
        source = self._find_evidence(stage, f"d9-i{stage.iteration:02d}-character-glb")
        if source is None or source.sha256 != sha256_file(character):
            raise RuntimeError("D9 character changed while rendering. Rebuild D9.")
        binding = {"iteration": stage.iteration, "selectable": False, "source_glb_sha256": source.sha256}
        views = {}
        for name in ("front", "quarter", "right", "back"):
            path = attempt_root / "views" / f"{name}.png"
            view = (drawn.get("views") or {}).get(name)
            if not view or not path.is_file() or Path(view).resolve() != path.resolve():
                raise RuntimeError(f"Missing or misplaced D9 character {name} view. Rebuild D9.")
            views[name] = path
            self.store.evidence(
                run, "D9", path, evidence_id=f"d9-i{stage.iteration:02d}-view-{name}",
                label=f"Delivery {name} view", media_type="image/png",
                metrics={**binding, "role": f"judge_view_{name}"})
        action_board(frames, drawn, board, labels, views=views)
        moving = _moving_pictures(frames, drawn, labels, attempt_root / "animations")
        manifest = attempt_root / "delivery_manifest.json"
        _write_json(manifest, {
            "schema_version": 1, "delivery": "character_glb", "sprites": False,
            "candidate_glb": str(character), "candidate_glb_sha256": source.sha256,
            "actions": sorted(measured["actions"]), "worst_stretch": measured["worst_stretch"],
            "action_labels": [labels[name] for name in sorted(labels)],
            "animation_files": {name: path.name for name, path in moving.items()},
            "worst_piece": measured["worst_piece"], "carried_pieces": measured["pieces"], "rigid_limit": RIGID_LIMIT,
            "automatic_gate_passed": True,
        })
        self.store.evidence(
            run, "D9", board, evidence_id=f"d9-i{stage.iteration:02d}-action-board",
            label="Every action of the delivered character", media_type="image/png",
            metrics={**binding, "role": "delivery_board", "automatic_gate_passed": True},
        )
        self.store.evidence(run, "D9", manifest, evidence_id=f"d9-i{stage.iteration:02d}-manifest",
                            label="Hash-bound delivery manifest", media_type="application/json",
                            metrics={"iteration": stage.iteration, "selectable": False, "role": "delivery_manifest"})
        stage.metrics = {
            "automatic_gate_passed": True, "delivery": "character_glb",
            "worst_stretch": measured["worst_stretch"], "carried_pieces": len(measured["pieces"]),
            "worst_piece_bend": -1.0 if measured["worst_piece"] is None else measured["worst_piece"],
            "pieces_past_rigid_limit": len(bending),
        }

    def _action_labels(self, run: StudioRun, names: list[str]) -> dict[str, dict[str, Any]]:
        """What each delivered action is (``action_labels``), from the motion step's own record."""
        checked = self.store.run_root(run.run_id) / "D7_D10_chain" / "checked_motion"
        record = checked / "motion.json"
        motion = json.loads(record.read_text(encoding="utf-8")) if record.is_file() else {}
        labels = {}
        for name in names:
            seconds = None
            clip = checked / f"{name}.npz"
            if clip.is_file():
                import numpy as np

                with np.load(clip, allow_pickle=False) as data:
                    seconds = data["world"].shape[0] / float(data["fps"])
            labels[name] = describe(name, motion, seconds)
        return labels

    def _made_props(self, run: StudioRun) -> list[dict[str, str]]:
        """Props made on their own for this character (D9 setting ``props``, a JSON list of {glb, description, bone, mode};
        ``make --props apart`` fills it): the character itself was drawn empty-handed."""
        raw = str(self._stage_settings(run, "D9").get("props", "") or "").strip()
        return json.loads(raw) if raw else []

    def _attach_props(self, run: StudioRun, character: Path) -> tuple[Path, dict[str, Any]]:
        """The character with its made props joined, each wholly on its hand or forearm bone (``attach_props.py``).

        A weapon drawn into the body comes out fused to it, and every later stage guesses it back (18 December: bent
        weapons, webs, a sword read as two fingers). Made on its own and joined on one bone, a prop cannot bend. The
        empty-handed character is kept beside it; a prop that fails to attach leaves the character as it was, recorded."""
        import numpy as np

        from .articulation.delivered import Delivered
        from .articulation.props import placement

        folder = character.parent / "props"
        folder.mkdir(parents=True, exist_ok=True)
        body = character.with_name("character_empty_handed.glb")
        shutil.copyfile(character, body)
        height = float(np.ptp(Delivered(body).rest[:, 1]))
        placed, problems = [], []
        for index, item in enumerate(self._made_props(run)):
            try:
                if item.get("sha256") and sha256_file(Path(item["glb"])) != item["sha256"]:
                    raise ValueError("Equipment file changed after generation")
                record = placement(Path(item["glb"]), str(item["description"]), height, folder / f"prop_{index}.npz")
                placed.append({"npz": record["path"], "bone": str(item["bone"]), "mode": str(item["mode"]),
                               **{k: item[k] for k in ("equipment_id", "sha256") if k in item}})
            except (OSError, ValueError, KeyError) as exc:
                problems.append(f"{item.get('description', '?')}: {type(exc).__name__}: {exc}")
        if problems:
            self.store.event(run, "props_not_attached", {"stage_id": "D9", "problems": problems})
        if not placed:
            return character, glb_summary(character)
        (folder / "props.json").write_text(json.dumps(placed, indent=1), encoding="utf-8")
        attached = self._run_script(
            [str(self._configured_blender()), "--background", "--factory-startup", "--python-exit-code", "1",
             "--python", str(resource_root() / "adapters" / "attach_props.py"), "--",
             "--input", str(body), "--props", str(folder / "props.json"), "--output", str(character)], timeout=900)
        summary = glb_summary(character) if attached.returncode == 0 else {}
        if not summary.get("skins") or not summary.get("animations"):
            shutil.copyfile(body, character)
            self.store.event(run, "props_not_attached", {"stage_id": "D9", "problems": [(attached.stdout + attached.stderr)[-500:]]})
            return character, glb_summary(character)
        self.store.event(run, "props_attached", {"stage_id": "D9", "props": placed})
        return character, {**summary, "equipment_joined": placed}

    def _export_character_glb(self, run: StudioRun, stage: StudioStageState) -> Path | None:
        """The painted master (the rigged, animated file D8 paints) as one GLB with its skin and every action, recorded as
        D9's candidate runtime GLB. A file without a skin or an animation is reported and not recorded."""
        master = self.store.run_root(run.run_id) / "D7_D10_chain" / "surface" / "text2model_surface_master.blend"
        if not master.is_file():
            self.store.event(run, "character_glb_unavailable", {"stage_id": "D9", "reason": "no painted master"})
            return None
        attempt_root = self.store.run_root(run.run_id) / "D9_delivery" / f"iteration-{stage.iteration:02d}"
        output = attempt_root / "character.glb"
        self._progress(run, "D9", 0.04, "Exporting the painted, rigged and animated character.")
        exported = self._run_script(
            [str(self._configured_blender()), "--background", str(master), "--python-exit-code", "1",
             "--python", str(resource_root() / "adapters" / "export_runtime_glb.py"), "--", "--output", str(output),
             "--animated"], timeout=900)
        summary = glb_summary(output) if exported.returncode == 0 and output.is_file() else {}
        if summary.get("skins") and summary.get("animations"):
            summary = self._use_generator_surface(run, output) or summary
        if summary.get("skins") and summary.get("animations") and self._made_props(run):
            surface = {k: summary[k] for k in ("surface", "surface_source_sha256", "surface_source_evidence_id") if k in summary}
            output, summary = self._attach_props(run, output)
            if surface:
                summary.update(surface)
        if not summary.get("skins") or not summary.get("animations"):
            self.store.event(run, "character_glb_unavailable", {
                "stage_id": "D9", "reason": (exported.stdout + exported.stderr)[-500:] if exported.returncode else
                f"exported without a skin or an animation: {summary}"})
            return None
        if run.stage("D0").metrics.get("equipment") == "apart":
            from .asset_language.assembly import inventory

            full = self._full_assembly_spec(run)
            rows = inventory(full, self._made_props(run), summary.get("equipment_joined", []))
            inventory_path = attempt_root / "equipment.json"
            _write_json(inventory_path, {"schema_version": 1, "glb_sha256": sha256_file(output), "equipment": rows})
            self.store.evidence(run, "D9", inventory_path, evidence_id=f"d9-i{stage.iteration:02d}-equipment",
                                label="Requested and joined equipment", media_type="application/json",
                                metrics={"role": "equipment_inventory", "selectable": False, "iteration": stage.iteration,
                                         "source_glb_sha256": sha256_file(output)})
            unresolved = [item["id"] for item in rows if item["status"] != "joined_unmeasured"]
            if unresolved:
                raise RuntimeError(f"D9 could not verify the requested joins for {', '.join(unresolved)}. "
                                   "Regenerate the missing props and check their socket assignments.")
        if len(summary.get("equipment_joined", [])) != len(self._made_props(run)):
            raise RuntimeError("D9 could not attach every prop. Check props_not_attached and rebuild the joins.")
        budget = budget_report(run.budgets, run.intended_use, triangles=summary["triangles"], glb_bytes=output.stat().st_size)
        self.store.evidence(
            run, "D9", output, evidence_id=f"d9-i{stage.iteration:02d}-character-glb",
            label="Painted, rigged and animated character", media_type="model/gltf-binary",
            metrics={"iteration": stage.iteration, "selectable": False, "role": "candidate_runtime_glb", "animated": True,
                     "animations": ",".join(summary["animations"]), "joints": summary["joints"],
                     "painted": summary["colours"] or summary.get("textured", False),
                     "surface": summary.get("surface", "repaint"),
                     **{k: summary[k] for k in ("surface_source_sha256", "surface_source_evidence_id") if k in summary},
                     "triangles": summary["triangles"], "glb_bytes": output.stat().st_size, **budget},
        )
        return output

    def _full_assembly_spec(self, run: StudioRun) -> StudioAssetSpec:
        original = self._find_evidence(run.stage("D0"), "d0-asset-spec")
        if original is None:
            raise RuntimeError("The full character specification is missing. Rebuild D0.")
        try:
            raw = self._evidence_path(run, original).read_bytes()
        except OSError as exc:
            raise RuntimeError("Cannot read the full character specification. Rebuild D0.") from exc
        if sha256(raw).hexdigest() != original.sha256:
            raise RuntimeError("The full character specification changed. Rebuild D0.")
        return StudioAssetSpec.model_validate_json(raw)

    def _generator_surface(self, run: StudioRun) -> Path | None:
        """The generator's own mesh, when it came with a texture and D9 is not told to deliver the repaint instead
        (``stages.D9.surface``: ``auto`` or ``painted``)."""
        if run.spec is None or run.spec.asset_kind not in {"character", "creature"}:
            return None
        if str(self._stage_settings(run, "D9").get("surface", "auto")).strip().lower() == "painted":
            return None
        try:
            path = self._latest_evidence_path(run, "D2", media_type="model/gltf-binary")
        except (RuntimeError, LookupError, ValueError):
            return None
        return path if path.is_file() and glb_has_texture(path) else None

    def _use_generator_surface(self, run: StudioRun, character: Path) -> dict[str, Any] | None:
        """Swap the repainted body for the generator's own textured mesh on the same skeleton and actions
        (``skin_generator_mesh.py``). The repaint drops the generator's texture and draws the character again from words
        (19 December); the rigged, repainted copy stays beside it as ``character_painted.glb``. A mesh that is not the
        same shape as the copy, or a failed export, keeps the repaint and records why. Returns the new summary, or None."""
        source = self._generator_surface(run)
        if source is None:
            return None
        evidence = next((item for item in reversed(run.stage("D2").evidence)
                         if item.media_type == "model/gltf-binary"
                         and self.store.artifact_path(run.run_id, item.relative_path) == source), None)
        if evidence is None or sha256_file(source) != evidence.sha256:
            raise RuntimeError("The selected D2 surface changed. Rebuild D2 before delivery.")
        unpainted = (self.store.run_root(run.run_id) / "D7_D10_chain" / "surface" / "generator_surface.json").is_file()
        painted = character.with_name("character_painted.glb")
        shutil.copyfile(character, painted)
        swapped = character.with_name("character_generator.glb")
        report = character.with_name("generator_surface.json")
        done = self._run_script(
            [str(self._configured_blender()), "--background", "--factory-startup", "--python-exit-code", "1",
             "--python", str(resource_root() / "adapters" / "skin_generator_mesh.py"), "--",
             "--rigged", str(painted), "--generator", str(source), "--output", str(swapped), "--report", str(report)],
            timeout=900)
        summary = glb_summary(swapped) if done.returncode == 0 and swapped.is_file() else {}
        if not (summary.get("skins") and summary.get("animations") and summary.get("textured")):
            self.store.event(run, "generator_surface_not_used", {
                "stage_id": "D9", "source": source.name, "reason": (done.stdout + done.stderr)[-500:]})
            if unpainted:                       # D8 kept no repaint to fall back on: say so instead of delivering grey
                raise RuntimeError("D9 could not put the generator's mesh on the rig and no repaint was made; set "
                                   "stages.D9.surface = painted and run D8 again: " + (done.stdout + done.stderr)[-400:])
            return None
        if sha256_file(source) != evidence.sha256:
            raise RuntimeError("The generator surface changed during skin transfer. Rebuild D2.")
        os.replace(swapped, character)
        self.store.event(run, "generator_surface_used", {"stage_id": "D9", "source": source.name,
                                                          "triangles": summary["triangles"]})
        return {**summary, "surface": "generator", "surface_source_sha256": evidence.sha256,
                "surface_source_evidence_id": evidence.evidence_id}

    def _geometry_with_colours(self, run: StudioRun) -> Path | None:
        """A character's generated geometry, when its vertices carry colour (InstantMesh writes the concept's colours there).
        D8 uses them as the paint's base coat: cleanup drops them, and the concept image itself rarely lines up with such a
        mesh (overlap 0.68 and 0.69 against the 0.80 needed, live W6b), so the paint had words alone to go on."""
        if run.spec is None or run.spec.asset_kind not in {"character", "creature"}:
            return None
        try:
            path = self._latest_evidence_path(run, "D2", media_type="model/gltf-binary")
        except (RuntimeError, LookupError, ValueError):
            return None
        return path if path.is_file() and glb_has_vertex_colours(path) else None

    def _run_script(self, command: list[str], *, timeout: float):
        """Run one resources/adapters/ helper script. Goes through the injected
        script_runner when there is one, so a test can substitute the
        Blender/ComfyUI-dependent scripts without also faking the
        dependency-light ones it can legitimately run for real."""
        runner = self._script_runner or subprocess.run
        name = next((Path(str(part)).name for part in command if str(part).endswith(".py")), Path(str(command[0])).name)
        with trace.span("script", name):
            if self._script_runner is None:
                completed = runner(command, text=True, encoding="utf-8", errors="replace", capture_output=True, timeout=timeout,
                                   env=trace.child_environment())
            else:
                completed = runner(command, text=True, capture_output=True, timeout=timeout)
            trace.record_marked_lines(getattr(completed, "stdout", "") or "")
        return completed

    def _workspace_relative(self, path: Path) -> str:
        """Workspace-relative blob_path for an artifact record.

        Every Studio-run file lives under the store's own workspace by
        construction, so that is the correct base. config.local.toml's
        workspace_root is NOT: `text2model_forge studio --workspace X` explicitly
        allows X to differ from it, and basing on the config value made
        Path.relative_to() raise an opaque
        "'...' is not in the subpath of '...'" mid-stage whenever they
        diverged. Falls back to the resolved absolute path rather than
        raising if a caller ever passes something genuinely outside.
        """
        resolved = path.resolve()
        base = self.store.workspace
        if base == resolved or base in resolved.parents:
            return resolved.relative_to(base).as_posix()
        return resolved.as_posix()

    def _artifact_for_path(self, run: StudioRun, path: Path, *, artifact_id: str) -> ArtifactRecord:
        resolved = path.resolve()
        digest = sha256_file(resolved)
        return ArtifactRecord(
            artifact_id=artifact_id,
            sha256=digest,
            size_bytes=resolved.stat().st_size,
            media_type=(
                "application/x-blender"
                if resolved.suffix.lower() == ".blend"
                else "model/gltf-binary"
            ),
            stage=AssetStage.geometry,
            blob_path=self._workspace_relative(resolved),
            created_at=datetime.now(timezone.utc),
            lineage=ArtifactLineage(
                artifact_id=artifact_id,
                artifact_sha256=digest,
                stage=AssetStage.geometry.value,
                source_license_ids=["user-authored", "project-generated"],
            ),
            metadata={"studio_run_id": run.run_id},
        )

    def _execute_worker(
        self,
        worker_id: str,
        request: ExternalWorkerRequest,
        *,
        timeout_seconds: float,
    ):
        with trace.span("worker", request.operation_id, worker=worker_id, job=request.job_id):
            return self._execute_worker_traced(worker_id, request, timeout_seconds=timeout_seconds)

    def _make_room_for_worker(self, request: ExternalWorkerRequest, manifest) -> None:
        """An exclusive GPU worker gets the card: ComfyUI and the reviewer unload first when they would not leave it room.

        The worker's own admission refuses it otherwise. A knight made with TRELLIS.2 (24 GiB) failed three D2 attempts
        in one second each because ComfyUI (the concept model) and the 9B reviewer still held 21.6 GB from D1 (18 Dec).
        Both reload on their next call, so unloading costs a reload and keeping them costs the stage."""
        capability = manifest.capability
        envelope = capability.gpu_memory
        if not capability.exclusive_gpu or envelope is None or not envelope.peak_vram_gb:
            return
        needed = float(envelope.peak_vram_gb) + float(request.gpu_safety_margin_gb or 0.0)
        free_now = float(((gpu_memory_snapshot() or {}).get("device") or {}).get("free_gb") or 0.0)
        if free_now >= needed:
            return
        run = self.store.load(request.run_id)  # read only: its addresses and timeout
        released, refused = [], {}
        for name, release in (
            ("comfyui", lambda: _VramHandoff._free_comfy(run.comfy_url)),
            ("reviewer", lambda: _VramHandoff._free_llm(run.localdeploy_url, run.model)),
        ):
            try:
                release()
                released.append(name)
            except Exception as exc:
                if not _VramHandoff._service_is_absent(exc):
                    refused[name] = f"{type(exc).__name__}: {exc}"
        try:
            wait_for_free_vram(float(envelope.peak_vram_gb), safety_margin_gb=float(request.gpu_safety_margin_gb or 0.0),
                               timeout_seconds=run.gpu_unload_timeout_seconds)
        except GpuMemoryAdmissionError:
            pass  # the worker's own admission says what is still holding the card
        after = float(((gpu_memory_snapshot() or {}).get("device") or {}).get("free_gb") or 0.0)
        # The trace, not a run event: the stage that called this holds the run, and an event saved through another copy
        # of it made that stage's own save fail on the revision (the knight's D2, 18 December).
        trace.record("vram", "release_for_worker", 0.0, worker_id=capability.worker_id, needed_gb=round(needed, 2),
                     free_before_gb=round(free_now, 2), free_after_gb=round(after, 2), released=released, refused=refused)

    def _execute_worker_traced(self, worker_id: str, request: ExternalWorkerRequest, *, timeout_seconds: float):
        if self._worker_executor is not None:
            return self._worker_executor(worker_id, request, timeout_seconds=timeout_seconds)
        config = load_local_config()
        if config is None:
            raise RuntimeError("Text2Model config.local.toml is required")
        binding = worker_binding(config, worker_id)
        if binding is None:
            raise RuntimeError(f"Text2Model worker has no machine binding: {worker_id}")
        manifest = load_manifests()[worker_id]
        self._make_room_for_worker(request, manifest)
        # Job folders and logs belong to this Studio workspace, not the machine's default one: two workspaces (a
        # campaign and Studio, or two campaigns) reuse run ids, and their job folders collided ("File exists").
        workspace = self.store.workspace
        adapter = SubprocessWorkerAdapter(
            WorkerManager(workspace, allowed_roots=[workspace]),
            manifest,
            binding.command_prefix,
            environment=binding.environment,
        )
        try:
            return adapter.execute(request, timeout_seconds=timeout_seconds)
        finally:
            log = workspace / "worker_logs" / f"{request.job_id}.stdout.log"
            if log.is_file():
                trace.record_marked_lines(log.read_text(encoding="utf-8", errors="replace"))

    def _run_d2(self, run: StudioRun) -> None:
        stage = run.stage("D2")
        if run.spec is None:
            raise RuntimeError("D2 requires the compiled specification")
        selected_concept = self._selected_evidence_path(run, "D1")
        if (run.source_image and self._equipment_apart(run)
                and run.stage("D0").metrics.get("equipment") == "apart"
                and self._selected_evidence(run, "D1").metrics.get("construction_view_ok") is not True):
            raise ValueError("The selected reference has no verified empty-handed construction view. "
                             "Return to D1 and upload or regenerate the body view before adding separate equipment.")
        attempt_overrides = self._begin(run, "D2", "Turning the approved concept image into 3D geometry.")
        attempt_root = self.store.run_root(run.run_id) / "D2_geometry" / f"iteration-{stage.iteration:02d}"
        settings = self._stage_settings(run, "D2")
        settings.update(attempt_overrides)
        comfy = self._comfy_factory(run)
        self._register_comfy(run.run_id, comfy)
        # The image the human approved at D1 IS the image-to-3D input. It is
        # only background-keyed to RGBA first, because every image-to-3D model
        # needs the subject isolated from its background. D2 used to discard
        # the approved image and render a brand new one from a text prompt,
        # which meant "text -> 2D -> 3D" was never actually a chain: the mesh
        # came from an image nobody had reviewed.
        self._progress(run, "D2", 0.08, "Keying the approved concept to RGBA for image-to-3D.")
        rgba_seed = attempt_root / "geometry_seed_rgba.png"
        concept_evidence = self._selected_evidence(run, "D1")
        if concept_evidence.metrics.get("alpha_origin") == "source_cutout":
            # An image-first concept brings its own subject outline (see source_image.py); a green-screen
            # derivation would cut the green out of a green-skinned subject.
            cutout = next(
                item for item in run.stage("D1").evidence
                if item.evidence_id == f"{concept_evidence.evidence_id}-geometry-ready-alpha"
            )
            rgba_seed.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.store.artifact_path(run.run_id, cutout.relative_path), rgba_seed)
            alpha_metrics = alpha_statistics(rgba_seed)
        else:
            alpha_metrics = make_chroma_alpha(
                selected_concept, rgba_seed, key=str(concept_evidence.metrics.get("backdrop") or "green"))
        # Optimizer operation geometry.prepare_input: some backends fail on a cut-out with halo pixels or a
        # subject that touches the frame. Applied here, deterministically, and recorded with the evidence.
        erosion_px = int(settings.get("alpha_erosion_px", 0) or 0)
        padding_fraction = float(settings.get("padding_fraction", 0.0) or 0.0)
        if erosion_px or padding_fraction:
            alpha_metrics.update(adjust_cutout(rgba_seed, erosion_px=erosion_px, padding_fraction=padding_fraction))
        alpha_metrics.update(
            {
                "iteration": stage.iteration,
                "source_evidence": "d1_approved_concept",
                "source_sha256": sha256_file(selected_concept),
            }
        )
        self.store.evidence(
            run,
            "D2",
            rgba_seed,
            evidence_id=f"d2-i{stage.iteration:02d}-rgba-seed",
            label=f"Geometry seed with deterministic alpha, iteration {stage.iteration}",
            media_type="image/png",
            metrics=alpha_metrics,
        )
        # Anchor the selected concept once, after the gate has chosen it. The
        # narrow locator can fail or be unavailable; such parts stay unknown.
        if run.requirements:
            anchor_id = f"{concept_evidence.evidence_id}-anchors"
            existing = next((item for item in run.stage("D1").evidence if item.evidence_id == anchor_id), None)
            if existing is None:
                reviewer = self._qwen_factory(run)
                locator = getattr(reviewer, "locate_part", None)
                if callable(locator):
                    from .anchors import capture_anchors
                    original_cutout = next((item for item in run.stage("D1").evidence
                                            if item.metrics.get("role") == "geometry_ready_alpha"
                                            and item.metrics.get("source_evidence_id") == concept_evidence.evidence_id), None)
                    if original_cutout:
                        anchor_cutout = self.store.artifact_path(run.run_id, original_cutout.relative_path)
                        folder = selected_concept.parent / "anchors"
                        with trace.span("judge", "concept_anchors"):
                            anchors = capture_anchors(selected_concept, anchor_cutout, run.requirements, folder, locator)
                        anchor_file = folder / "d1-anchors.json"
                        anchor_file.write_text(anchors.model_dump_json(indent=2) + "\n", encoding="utf-8")
                        self.store.evidence(run, "D1", anchor_file, evidence_id=anchor_id,
                                            label="Selected concept part anchors", media_type="application/json",
                                            metrics={"role": "concept_anchors", "source_evidence_id": concept_evidence.evidence_id,
                                                     "located": sum(part.status == "located" for part in anchors.parts)})
        backend = str(settings.get("backend", "hunyuan3d"))
        configured_seed = int(settings.get("seed", 7132026))
        geometry_seed = configured_seed + max(0, stage.iteration - 1) * 104729
        if backend == "hunyuan3d":
            # Native ComfyUI Hunyuan3D-2: ~5GB (mini) to 6GB (standard) for
            # shape, versus 16-24GB for TRELLIS.2-4B. This is what makes the
            # image-to-3D step reachable on a consumer laptop GPU at all.
            self._progress(
                run,
                "D2",
                0.2,
                "Hunyuan3D is generating the mesh from the approved concept.",
                phase="geometry_generation",
                current=0,
                total=int(settings.get("steps", 20)),
                unit="scheduled diffusion steps",
            )
            uploaded = comfy.upload_image(
                f"{run.run_id}_d2_i{stage.iteration:02d}_rgba.png",
                rgba_seed.read_bytes(),
            )
            workflow = hunyuan3d_workflow(
                image=uploaded,
                prefix=f"Text2ModelStudio/{run.run_id}/geometry/i{stage.iteration:02d}",
                seed=geometry_seed,
                checkpoint=str(settings.get("checkpoint", "hunyuan3d-dit-v2-mini.safetensors")),
                steps=int(settings.get("steps", 50)),
                cfg=float(settings.get("cfg", 5.0)),
                octree_resolution=int(settings.get("octree_resolution", 256)),
                fast_mesher=bool(getattr(comfy, "has_node", None)) and comfy.has_node("T2MFSurfaceNet"),
            )
            produced = comfy.generate(
                workflow=workflow,
                destination=attempt_root / "hunyuan3d",
                timeout_seconds=float(settings.get("timeout_seconds", 1800)),
            )
            geometry_output = next(
                (item for item in produced if item.suffix.lower() in {".glb", ".gltf"}), None
            )
            if geometry_output is None:
                raise RuntimeError(
                    "Hunyuan3D produced no GLB. Check that ComfyUI has the Hunyuan3D checkpoint "
                    f"installed in models/checkpoints/ (got: {[p.name for p in produced]})"
                )
            worker_diagnostics: dict[str, object] = {
                "backend": "hunyuan3d",
                "octree_resolution": int(settings.get("octree_resolution", 256)),
            }
        else:
            # Typed subprocess worker (TRELLIS.2, TripoSG, the procedural
            # fallback). Kept for machines with the VRAM for it.
            artifact_id = f"{run.spec.asset_id}.d2.seed.i{stage.iteration:02d}"
            digest = sha256_file(rgba_seed)
            artifact = ArtifactRecord(
                artifact_id=artifact_id,
                sha256=digest,
                size_bytes=rgba_seed.stat().st_size,
                media_type="image/png",
                stage=AssetStage.concept,
                blob_path=self._workspace_relative(rgba_seed),
                created_at=datetime.now(timezone.utc),
                lineage=ArtifactLineage(
                    artifact_id=artifact_id,
                    artifact_sha256=digest,
                    stage=AssetStage.concept.value,
                    source_license_ids=["user-authored", "project-generated"],
                ),
                metadata={"meaningful_alpha": True, "studio_run_id": run.run_id},
            )
            self._progress(run, "D2", 0.2, f"{backend} is generating the 3D candidate from the approved RGBA input.")
            request = ExternalWorkerRequest(
                job_id=f"studio.{run.run_id}.d2.i{stage.iteration:02d}",
                run_id=run.run_id,
                operation_id="geometry.generate_from_rgba",
                stage=AssetStage.geometry,
                inputs=[artifact],
                input_paths={artifact_id: str(rgba_seed)},
                parameters={
                    "seed": geometry_seed,
                    "decimation_target": settings.get("decimation_target", 300000),
                    "texture_size": settings.get("texture_size", 2048),
                    "remesh": True,
                },
                output_directory=str(attempt_root / backend),
                device_policy=run.device_policy,
                gpu_safety_margin_gb=run.gpu_safety_margin_gb,
            )
            response = self._execute_worker(
                str(settings.get("worker_id", backend)),
                request,
                timeout_seconds=settings.get("timeout_seconds", 1800),
            )
            geometry_output = next(
                (Path(item.path) for item in response.outputs if item.media_type == "model/gltf-binary"),
                None,
            )
            if geometry_output is None:
                raise RuntimeError(f"{backend} returned no GLB candidate")
            worker_diagnostics = dict(response.diagnostics)
        self._progress(run, "D2", 0.78, "Building deterministic four-view geometry evidence.")
        diagnostic = attempt_root / "geometry_diagnostic.png"
        script = resource_root() / "adapters" / "render_glb_diagnostic.py"
        command = [sys.executable, str(script), "--input", str(geometry_output), "--output", str(diagnostic)]
        if run.requirements:
            command += ["--views-dir", str(attempt_root / "views")]
        completed = self._run_script(command, timeout=300)
        if completed.returncode != 0 or not diagnostic.is_file():
            raise RuntimeError(f"geometry diagnostic failed: {completed.stderr[-2000:]}")
        import trimesh

        loaded = trimesh.load(geometry_output, force="scene")
        meshes = [item for item in loaded.geometry.values() if isinstance(item, trimesh.Trimesh)]
        if not meshes:
            raise RuntimeError("geometry output contains no mesh primitives")
        mesh = trimesh.util.concatenate(meshes)
        import numpy as np

        component_faces = face_component_sizes(mesh)
        largest_component_fraction = max(component_faces, default=0) / max(1, len(mesh.faces))
        degenerate_face_fraction = float(np.count_nonzero(mesh.area_faces <= 1e-12)) / max(
            1, len(mesh.faces)
        )
        finite_vertices = bool(np.isfinite(mesh.vertices).all())
        nonzero_extents = bool(np.all(np.asarray(mesh.extents) > 1e-8))
        # Connectedness and degenerate faces are evidence here, not D2 hard
        # failures. Hunyuan/TRELLIS voxel extraction can be visibly coherent
        # while topologically unwelded; D3 owns welding/remeshing and its own
        # post-repair topology gates. D2 only proves that a substantive,
        # finite 3D candidate exists for that cleanup stage.
        hard_gate_passed = bool(
            len(mesh.vertices) >= 1000
            and len(mesh.faces) >= 1000
            and finite_vertices
            and nonzero_extents
        )
        metrics: dict[str, object] = {
            **worker_diagnostics,
            "vertices": int(len(mesh.vertices)),
            "faces": int(len(mesh.faces)),
            "watertight": bool(mesh.is_watertight),
            "scene_meshes": len(meshes),
            "bounds_x": float(mesh.extents[0]),
            "bounds_y": float(mesh.extents[1]),
            "bounds_z": float(mesh.extents[2]),
            "connected_components": len(component_faces),
            "largest_component_fraction": round(largest_component_fraction, 6),
            "degenerate_face_fraction": round(degenerate_face_fraction, 6),
            "finite_vertices": finite_vertices,
            "nonzero_extents": nonzero_extents,
            "hard_gate_passed": hard_gate_passed,
            "seed": geometry_seed,
        }
        if run.spec.behavior == "deformable_animated":
            gaps = piece_gaps(mesh)
            metrics.update({"piece_gap_h": gaps["worst_gap"], "floating_share": gaps["far_share"]})
        if self._real_qwen:
            # A number for the real reviewer and the optimizer to argue with: how closely the mesh outline
            # matches the concept. It costs a second mesh load and sample, so injected test reviewers skip it.
            try:
                metrics.update(silhouette_agreement(rgba_seed, geometry_output, samples=60_000))
            except Exception as exc:
                metrics["silhouette_note"] = f"unavailable: {type(exc).__name__}"
        self.store.evidence(
            run,
            "D2",
            geometry_output,
            evidence_id=f"d2-i{stage.iteration:02d}-glb",
            label=f"Geometry candidate from the approved concept, iteration {stage.iteration}",
            media_type="model/gltf-binary",
            metrics=metrics,
        )
        diagnostic_evidence = self.store.evidence(
            run,
            "D2",
            diagnostic,
            evidence_id=f"d2-i{stage.iteration:02d}-diagnostic",
            label=f"Four-view geometry diagnostic, iteration {stage.iteration}",
            media_type="image/png",
            metrics={**metrics, "iteration": stage.iteration},
        )
        measured = self._measure_stage(run, "D2", geometry_output, attempt_root)
        metrics.update(measured.metrics)
        floating = floating_parts_failure(metrics)
        if floating:
            measured.failures.append(floating)
        checklist = None
        judged_by_row = self._checklist_decides(run, self._qwen_factory(run)) and str(
            settings.get("review", "checklist")) == "checklist"
        if measured.failures:
            review, qwen_passed = measured.review(stage, "d2-i{:02d}-diagnostic".format(stage.iteration)), False
        elif judged_by_row:
            checklist = self._verdict_review(run, stage, "D2", [], f"d2-i{stage.iteration:02d}-diagnostic",
                                             note="The measured checks passed."), True
            metrics["d2_review"] = "requirements"
        elif measured.results and str(settings.get("review", "checklist")) == "checklist":
            checklist = self._d2_checklist(run, stage, selected_concept, diagnostic, attempt_root, measured)
        if checklist is not None:
            review, qwen_passed = checklist
            metrics.setdefault("d2_review", "checklist")
        elif not measured.failures:
            self._progress(run, "D2", 0.88, "Qwen is comparing the mesh against the approved identity and numeric gates.")
            qwen = self._qwen_factory(run)
            review, qwen_passed = qwen.review_geometry(run.spec, stage, selected_concept, diagnostic, metrics)
        wanted = self._judge_shape(run, "D2", geometry_output, attempt_root, measured, views=attempt_root / "views")
        if wanted:
            review = self._apply_requirements(run, review, wanted)
            qwen_passed = qwen_passed and not self._failed_requirements(run, wanted)
            metrics["requirements_failed"] = len(self._failed_requirements(run, wanted))
        stage.qwen_reviews.append(review)
        _write_json(attempt_root / "qwen_geometry_review.json", review.model_dump(mode="json"))
        hard_passed = bool(metrics["hard_gate_passed"])
        # The D2 critic sees clay geometry. When D8 and D9 will keep the
        # generator's texture, inspect that actual texture before cleanup.
        appearance_choice = None
        if (hard_passed and qwen_passed and run.spec.asset_kind == "character"
                and run.spec.behavior == "deformable_animated" and not self._character_sprites(run)
                and str(self._stage_settings(run, "D9").get("surface", "auto")).strip().lower() != "painted"
                and any(item.visual.kind == "texture" for item in meshes) and glb_has_texture(geometry_output)):
            from .asset_language.reference_review import inspect_reference

            folder = attempt_root / "native_appearance"
            try:
                appearance = inspect_reference(geometry_output.read_bytes(), rgba_seed, folder)
            except (ValueError, KeyError, IndexError, OSError) as exc:
                metrics["appearance_blockers"] = f"native texture could not be checked ({type(exc).__name__})"
                appearance_choice = diagnostic_evidence
            else:
                metrics["appearance_blockers"] = ", ".join(appearance["blockers"])
                metrics["appearance_source_sha256"] = appearance["raw"]["sha256"]
                for key in ("silhouette_iou", "front_rgb_mae", "front_detail_ratio", "back_detail_ratio"):
                    metrics[f"appearance_{key}"] = appearance["raw"][key]
                board = self.store.evidence(
                    run, "D2", folder / "comparison.png", evidence_id=f"d2-i{stage.iteration:02d}-appearance",
                    label="Approved input and actual texture from the front, side and back", media_type="image/png",
                    metrics={"role": "native_appearance", "iteration": stage.iteration,
                             "selectable": False, "blockers": metrics["appearance_blockers"]},
                )
                self.store.evidence(
                    run, "D2", folder / "review.json", evidence_id=f"d2-i{stage.iteration:02d}-appearance-report",
                    label="Native texture comparison", media_type="application/json",
                    metrics={"role": "native_appearance_report", "selectable": False},
                )
                if appearance["blockers"]:
                    appearance_choice = board
        stage.metrics = {**metrics, "qwen_goal_satisfied": qwen_passed}
        stage.progress = 1
        stage.finished_at = utc_now()
        verdict = self._judge_attempt(
            run,
            "D2",
            candidate=diagnostic_evidence,
            passed=hard_passed and qwen_passed,
            attempt_overrides=attempt_overrides,
            max_iterations=3,
            legacy_retry_message="Geometry did not clear the combined gate; Qwen will revise one bounded seed attempt.",
            retry_scheduled_message="Geometry did not clear the combined gate; the optimizer will apply {operation}: {diagnosis}",
        )
        if verdict.kind == "pass":
            if appearance_choice is not None:
                self._open_review_gate(
                    run, stage, appearance_choice, review,
                    f"Review the native surface before cleanup ({metrics['appearance_blockers']}). "
                    "Compare the face, hands and back against the approved drawing.",
                )
            elif self._gate_wanted(run, "D2"):
                self._open_review_gate(
                    run, stage, diagnostic_evidence, review,
                    "Geometry cleared its checks; your autonomy level asks for a look before cleanup.",
                )
            else:
                stage.state = "approved"
                stage.message = "Geometry passed hard gates and Qwen judged it credible for deterministic cleanup."
                self.store.event(run, "automatic_gate_passed", {"stage_id": "D2", "metrics": stage.metrics})
        elif verdict.kind == "retry":
            stage.state = "rejected"
            stage.message = verdict.message
            self.store.event(
                run,
                "automatic_gate_rejected",
                {"stage_id": "D2", "iteration": stage.iteration, "metrics": stage.metrics},
            )
        else:
            best = verdict.incumbent or diagnostic_evidence
            # Without selectable evidence the gate is unactionable: StudioStore.decide() refuses to approve
            # evidence whose metrics do not say selectable, and refuses to fall back to the recommendation for
            # the same reason -- so a human handed this gate could reject, retry or roll back, but could never
            # say "the automatic critic was too strict, this mesh is fine". The gate points at the best attempt
            # so far, which is not necessarily the newest.
            self._open_review_gate(
                run, stage, best, review,
                "Three geometry attempts are preserved. Human direction is required before more GPU work."
                if not verdict.message or verdict.message.endswith("attempts are preserved")
                else f"Geometry attempts are preserved ({verdict.message}). Human direction is required before more GPU work.",
            )

    def _run_d3(self, run: StudioRun) -> None:
        if run.spec is None:
            raise RuntimeError("D3 requires the compiled asset specification")
        source = self._latest_evidence_path(run, "D2", media_type="model/gltf-binary")
        selected_concept = self._selected_evidence_path(run, "D1")
        attempt_overrides = self._begin(
            run, "D3", "Blender is validating and checkpointing deterministic geometry cleanup."
        )
        stage = run.stage("D3")
        attempt_root = self.store.run_root(run.run_id) / "D3_cleanup" / f"iteration-{stage.iteration:02d}"
        artifact_id = f"{run.spec.asset_id}.d3.input.i{stage.iteration:02d}"
        artifact = self._artifact_for_path(run, source, artifact_id=artifact_id)
        deformable = run.spec.behavior == "deformable_animated"
        # A character may come in a few real pieces: a robe and the two shoes under its hem, a body and the bow it holds.
        # Demanding one stopped the mage, the elf and the skeleton of the baseline (18 December): dropping the pieces
        # failed the visual budget and keeping them failed the count. Specks are still dropped (under 1% of the faces).
        maximum_components = CHARACTER_PIECES if deformable else max(1, len(run.spec.components) * 4, 32)
        settings = self._stage_settings(run, "D3")
        settings.update(attempt_overrides)
        # An isosurface generator emits non-manifold surfaces and specks. Starting with the settings that handle them
        # saves the failed attempts it otherwise takes to discover that.
        isosurface = str(run.stage("D2").metrics.get("backend") or "") in _ISOSURFACE_BACKENDS
        component_policy = str(settings.get("component_policy", "auto"))
        largest_fraction = float(run.stage("D2").metrics.get("largest_component_fraction") or 1.0)
        if component_policy == "auto":
            component_policy = cleanup_component_policy(deformable, isosurface, largest_fraction)
        component_policy = allowed_component_policy(component_policy, largest_fraction)
        if component_policy not in {"none", "drop_fragments", "keep_largest"}:
            raise ValueError("D3 component_policy must be auto, none, drop_fragments, or keep_largest")
        manifold_policy = str(settings.get("manifold_policy", "auto"))
        carrier = deformable and not self._character_sprites(run) and self._generator_surface(run) is not None
        if manifold_policy == "auto":
            manifold_policy = "always" if carrier else "if_needed" if isosurface else "weld_only"
        if carrier and "voxel_fraction" not in attempt_overrides:
            voxel_target_faces = self._budgeted_voxel_faces(run, _CARRIER_VOXEL_FACES)
            voxel_fraction = _CARRIER_VOXEL_FRACTION
        else:
            voxel_target_faces = self._budgeted_voxel_faces(run, settings.get("voxel_target_faces", 0))
            voxel_fraction = float(settings.get("voxel_fraction", 0.006))
        if not deformable and "voxel_fraction" not in attempt_overrides and manifold_policy != "weld_only":
            voxel_fraction = max(voxel_fraction, _voxel_fraction_for(voxel_target_faces))
        request = ExternalWorkerRequest(
            job_id=f"studio.{run.run_id}.d3.i{stage.iteration:02d}",
            run_id=run.run_id,
            operation_id="blender.repair",
            stage=AssetStage.geometry,
            inputs=[artifact],
            input_paths={artifact_id: str(source)},
            parameters={
                "component_policy": component_policy,
                "weld_distance": (
                    settings.get("weld_distance", 0.00005) if deformable else 0.0
                ),
                "render_size": settings.get("render_size", 512),
                "maximum_material_change_fraction": settings.get(
                    "maximum_material_change_fraction", 0.03
                ),
                "minimum_connected_components": 1,
                "maximum_connected_components": maximum_components,
                # An isosurface backend (hunyuan3d on a small card) emits a
                # non-manifold surface that welding cannot repair; see
                # voxel_remesh_to_manifold() in resources/adapters/blender_worker.py.
                # "if_needed" leaves an already-clean mesh completely alone.
                "manifold_policy": manifold_policy,
                "voxel_fraction": voxel_fraction,
                "voxel_target_faces": voxel_target_faces,
                **({"specks_at_most": _CARRIER_SPECKS_AT_MOST} if carrier else {}),
                # Every attempt cleans the same input mesh: its renders are made once.
                "source_render_cache": str(self.store.run_root(run.run_id) / "render_cache"),
                "maximum_material_change_fraction_remeshed": settings.get(
                    "maximum_material_change_fraction_remeshed", 0.25
                ),
            },
            output_directory=str(attempt_root / "blender"),
            device_policy=run.device_policy,
            gpu_safety_margin_gb=run.gpu_safety_margin_gb,
        )
        try:
            response = self._execute_worker(
                "blender", request, timeout_seconds=settings.get("timeout_seconds", 900)
            )
        except Exception as exc:
            # Cleanup's own hard gates (component count, topology, visual-change budget) fail the worker. A person
            # fixes that by retuning the remesh; the optimizer can do the same with a typed correction.
            if self._recover_stage_failure(
                run, "D3", exc, attempt_overrides=attempt_overrides, attempt_root=attempt_root,
                max_iterations=3, context_stage="D2",
            ):
                return
            raise
        image_records: list[tuple[str, Path]] = []
        for output in response.outputs:
            path = Path(output.path)
            safe_role = output.role.replace("_", "-")
            evidence_id = f"d3-i{stage.iteration:02d}-{safe_role}"
            metrics = {
                "iteration": stage.iteration,
                "selectable": False,
                "role": output.role,
            }
            self.store.evidence(
                run,
                "D3",
                path,
                evidence_id=evidence_id,
                label=f"Cleanup {output.role.replace('_', ' ')}",
                media_type=output.media_type,
                metrics=metrics,
            )
            if output.media_type.startswith("image/") and output.role.startswith("candidate_"):
                image_records.append((output.role, path))
        if not image_records:
            raise RuntimeError("Blender cleanup returned no candidate diagnostic views")
        diagnostic = _image_board(
            image_records,
            attempt_root / "cleanup_diagnostic.png",
            columns=min(4, len(image_records)),
        )
        diagnostic_evidence = self.store.evidence(
            run,
            "D3",
            diagnostic,
            evidence_id=f"d3-i{stage.iteration:02d}-diagnostic",
            label=f"Cleanup fixed-view diagnostic, iteration {stage.iteration}",
            media_type="image/png",
            metrics={
                **response.diagnostics,
                "iteration": stage.iteration,
                "selectable": False,
                "role": "cleanup_diagnostic",
            },
        )
        cleaned = next((Path(item.path) for item in response.outputs if item.role == "candidate_geometry"), None)
        measured = self._measure_stage(run, "D3", cleaned, attempt_root)
        if measured.results:
            # Cleanup cannot change what D2 approved (its visual-change budget is a hard gate), so the mesh is held to
            # the measured checks; the broad model question here rejected clean meshes for parts hidden behind others.
            review = measured.review(stage, "d3-i{:02d}-diagnostic".format(stage.iteration))
            qwen_passed = not measured.failures
        elif self._checklist_decides(run, self._qwen_factory(run)):
            review = self._verdict_review(run, stage, "D3", [], f"d3-i{stage.iteration:02d}-diagnostic",
                                          note="Cleanup passed its hard gates.")
            qwen_passed = True
        else:
            self._progress(run, "D3", 0.86, "Qwen is checking the cleaned shape against the numeric cleanup gates.")
            qwen = self._qwen_factory(run)
            review, qwen_passed = qwen.review_cleanup(
                run.spec, stage, selected_concept, diagnostic, dict(response.diagnostics),
            )
        wanted = self._judge_shape(run, "D3", cleaned, attempt_root, measured, views=attempt_root / "views",
                                   known=self._seen_on_this_shape(run, attempt_root))
        if wanted:
            review = self._apply_requirements(run, review, wanted)
            qwen_passed = qwen_passed and not self._failed_requirements(run, wanted)
            measured.metrics["requirements_failed"] = len(self._failed_requirements(run, wanted))
        stage.qwen_reviews.append(review)
        _write_json(attempt_root / "qwen_cleanup_review.json", review.model_dump(mode="json"))
        stage.metrics = {
            **response.diagnostics,
            **measured.metrics,
            "qwen_goal_satisfied": qwen_passed,
            "maximum_connected_components": maximum_components,
        }
        stage.progress = 1
        stage.finished_at = utc_now()
        verdict = self._judge_attempt(
            run,
            "D3",
            candidate=diagnostic_evidence,
            passed=bool(qwen_passed),
            attempt_overrides=attempt_overrides,
            max_iterations=3,
            legacy_retry_message="Cleanup evidence failed Qwen identity review; one bounded retry will run.",
            retry_scheduled_message="Cleanup evidence failed Qwen identity review; the optimizer will apply {operation}: {diagnosis}",
        )
        if verdict.kind == "pass":
            if self._gate_wanted(run, "D3"):
                self._open_review_gate(
                    run, stage, diagnostic_evidence, review,
                    "Cleanup cleared its checks; your autonomy level asks for a look before rigging.",
                )
            else:
                stage.state = "approved"
                stage.message = "Cleanup passed Blender export gates and Qwen identity review."
                self.store.event(run, "automatic_gate_passed", {"stage_id": "D3", "metrics": stage.metrics})
        elif verdict.kind == "retry":
            stage.state = "rejected"
            stage.message = verdict.message
            self.store.event(
                run,
                "automatic_gate_rejected",
                {"stage_id": "D3", "iteration": stage.iteration, "evidence": diagnostic_evidence.evidence_id},
            )
        else:
            self._open_review_gate(
                run, stage, verdict.incumbent or diagnostic_evidence, review,
                "Three cleanup attempts are preserved; human direction is required."
                if not verdict.message or verdict.message.endswith("attempts are preserved")
                else f"Cleanup attempts are preserved ({verdict.message}); human direction is required.",
            )

    def _run_d4(self, run: StudioRun) -> None:
        if run.spec is None:
            raise RuntimeError("D4 requires the compiled asset specification")
        if run.spec.behavior == "deformable_animated" and run.spec.anatomy_family not in {"humanoid", "short_biped"}:
            raise RuntimeError(
                f"Automatic deformable rigging does not yet support anatomy family {run.spec.anatomy_family!r}. "
                "The current rig worker is designed for bipeds; the approved geometry is preserved. "
                "Use a supported external rig or deliver the asset as static until a compatible worker is available."
            )
        source = self._latest_evidence_path(
            run,
            "D3",
            media_type="model/gltf-binary",
            role="candidate_geometry",
        )
        selected_concept = self._selected_evidence_path(run, "D1")
        stage_overrides = self._begin(run, "D4", "Building the typed canonical structure and its review evidence.")
        stage = run.stage("D4")
        attempt_root = self.store.run_root(run.run_id) / "D4_structure" / f"iteration-{stage.iteration:02d}"
        d4_settings = self._stage_settings(run, "D4")
        d4_settings.update(stage_overrides)
        qwen = self._qwen_factory(run)
        if run.spec.behavior == "rigid_articulated":
            diagnostic = self._latest_evidence_path(run, "D3", role="candidate_front")
            plan = qwen.rigid_structure_plan(run.spec, stage, selected_concept, diagnostic)
            plan_path = attempt_root / "rigid_structure_plan.json"
            _write_json(plan_path, plan.model_dump(mode="json"))
            overlay = _rigid_structure_overlay(
                diagnostic,
                plan,
                attempt_root / "rigid_structure_overlay.png",
            )
            self.store.evidence(
                run,
                "D4",
                plan_path,
                evidence_id=f"d4-i{stage.iteration:02d}-rigid-plan",
                label="Qwen rigid structure contract",
                media_type="application/json",
                metrics={"iteration": stage.iteration, "selectable": False, "role": "rigid_structure_plan"},
            )
            overlay_item = self.store.evidence(
                run,
                "D4",
                overlay,
                evidence_id=f"d4-i{stage.iteration:02d}-rigid-overlay",
                label="Rigid component boxes, pivots, axes, and limits",
                media_type="image/png",
                metrics={"iteration": stage.iteration, "selectable": True, "role": "rigid_structure_overlay"},
            )
            review = StudioQwenReview(
                review_id=f"d4.rigid-plan.iteration-{stage.iteration:02d}",
                stage_id="D4",
                iteration=stage.iteration,
                summary=(
                    f"Qwen proposed {len(plan.parts)} typed rigid movable parts. Human approval is required for "
                    "component segmentation, pivots, rotation axes, and joint limits before Blender separates geometry."
                ),
                candidate_ranking=[overlay_item.evidence_id],
                recommended_evidence_id=overlay_item.evidence_id,
                confidence=plan.confidence,
                hard_requirements_satisfied=True,
                request_human_review=True,
            )
            stage.qwen_reviews.append(review)
            stage.metrics = {"rigid_parts": len(plan.parts), "confidence": plan.confidence}
        else:
            artifact_id = f"{run.spec.asset_id}.d4.input.i{stage.iteration:02d}"
            artifact = self._artifact_for_path(run, source, artifact_id=artifact_id)
            # landmark_adjustments/weight_adjustments are a real per-attempt
            # correction channel -- resources/adapters/blender_worker.py applies them as
            # bounded landmark offsets and joint-pair weight transfers, and
            # rejects an out-of-shape value itself (see WEIGHT_JOINT_PAIRS).
            # A retry/edit decision is the only source for them: an ordinary
            # attempt must still send {}/[] so an unrelated stale correction
            # from a much earlier iteration can never resurface.
            measured = self._measured_landmarks(run, source, attempt_root, d4_settings)
            held, guess = self._held_items(run, source, attempt_root, d4_settings)
            request = ExternalWorkerRequest(
                job_id=f"studio.{run.run_id}.d4.i{stage.iteration:02d}",
                run_id=run.run_id,
                operation_id="blender.propose_short_biped_rig",
                stage=AssetStage.rig,
                inputs=[artifact],
                input_paths={artifact_id: str(source)},
                parameters={
                    **({"landmarks": measured} if measured is not None else {}),
                    # Only a character that carries something has a piece to find: on an empty-handed farmer the finder
                    # took part of her dress, where her hand touches it, and the dress tore when the arm moved (19 December).
                    # Props made apart are joined at delivery, so their body carries nothing here either.
                    "find_carried": guess,
                    **({"held_items": str(held)} if held is not None else {}),
                    "render_size": stage_overrides.get("render_size", d4_settings.get("render_size", 512)),
                    "maximum_material_change_fraction": stage_overrides.get(
                        "maximum_material_change_fraction",
                        d4_settings.get("maximum_material_change_fraction", 0.03),
                    ),
                    "maximum_bone_influences": stage_overrides.get(
                        "maximum_bone_influences", d4_settings.get("maximum_bone_influences", 4)
                    ),
                    "landmark_adjustments": stage_overrides.get("landmark_adjustments", {}),
                    "weight_adjustments": stage_overrides.get("weight_adjustments", []),
                },
                output_directory=str(attempt_root / "blender"),
                device_policy=run.device_policy,
                gpu_safety_margin_gb=run.gpu_safety_margin_gb,
            )
            response = self._execute_worker(
                "blender", request, timeout_seconds=d4_settings.get("timeout_seconds", 1200)
            )
            stress_records: list[tuple[str, Path]] = []
            landmark_path: Path | None = None
            for output in response.outputs:
                path = Path(output.path)
                if output.role == "landmarks_contract":
                    landmark_path = path
                evidence_id = f"d4-i{stage.iteration:02d}-{output.role.replace('_', '-')}"
                self.store.evidence(
                    run,
                    "D4",
                    path,
                    evidence_id=evidence_id,
                    label=f"Rig {output.role.replace('_', ' ')}",
                    media_type=output.media_type,
                    metrics={
                        "iteration": stage.iteration,
                        "selectable": False,
                        "role": output.role,
                    },
                )
                if output.media_type.startswith("image/") and output.role.startswith("rig_"):
                    stress_records.append((output.role, path))
            rig_metrics = dict(response.diagnostics)
            rig_context = dict(rig_metrics)
            if landmark_path is not None:
                contract = json.loads(landmark_path.read_text(encoding="utf-8"))
                rig_evidence = summarize_rig_evidence(contract, has_equipment=bool(run.spec.equipment))
                evidence_path = attempt_root / "rig_evidence.json"
                _write_json(evidence_path, rig_evidence.model_dump(mode="json"))
                self.store.evidence(
                    run, "D4", evidence_path, evidence_id=f"d4-i{stage.iteration:02d}-rig-evidence",
                    label="Joint proposal evidence and limitations", media_type="application/json",
                    metrics={"iteration": stage.iteration, "selectable": False, "role": "rig_evidence"},
                )
                rig_metrics.update({
                    "joint_detail": "finger landmarks present" if rig_evidence.finger_landmarks_present else "finger landmarks unverified",
                    "joint_evidence": "review required",
                })
                rig_context = {**rig_metrics, "joint_proposal_evidence": rig_evidence.model_dump(mode="json")}
            stress_board = _image_board(
                stress_records,
                attempt_root / "rig_stress_board.png",
                columns=4,
            )
            board_item = self.store.evidence(
                run,
                "D4",
                stress_board,
                evidence_id=f"d4-i{stage.iteration:02d}-rig-stress-board",
                label="Neutral and critical-joint deformation board",
                media_type="image/png",
                metrics={
                    **rig_metrics,
                    "iteration": stage.iteration,
                    "selectable": True,
                    "role": "rig_stress_board",
                },
            )
            review = qwen.review_deformable_rig(
                run.spec,
                stage,
                selected_concept,
                stress_board,
                rig_context,
            )
            review.recommended_evidence_id = board_item.evidence_id
            stage.qwen_reviews.append(review)
            stage.metrics = rig_metrics
        stage.progress = 1
        stage.state = "awaiting_review"
        stage.finished_at = utc_now()
        stage.message = "Canonical structure evidence is ready for your approval or rejection."
        run.state = "awaiting_review"
        self.store.event(run, "human_gate_ready", {"stage_id": "D4", "iteration": stage.iteration})

    def _adopt_d4_output(self, run: StudioRun, stage_id: str, roles: tuple[str, ...]) -> None:
        stage = run.stage(stage_id)
        self._begin(run, stage_id, f"Adopting hash-bound D4 outputs for {stage.label} validation.")
        adopted = 0
        gate_passed = True
        for item in run.stage("D4").evidence:
            role = str(item.metrics.get("role", ""))
            if role not in roles:
                continue
            path = self.store.artifact_path(run.run_id, item.relative_path)
            self.store.evidence(
                run,
                stage_id,
                path,
                evidence_id=f"{stage_id.lower()}-{role.replace('_', '-')}",
                label=f"Adopted {role.replace('_', ' ')}",
                media_type=item.media_type,
                metrics={"selectable": False, "role": role, "source_sha256": item.sha256},
            )
            adopted += 1
            if item.media_type == "application/json":
                value = json.loads(path.read_text(encoding="utf-8"))
                gate_passed = gate_passed and bool(
                    value.get("gate_passed", value.get("automatic_gate_passed", True))
                )
        if not adopted:
            raise RuntimeError(f"D4 did not produce the required {stage_id} evidence roles: {roles}")
        stage.metrics = {"adopted_artifacts": adopted, "source_stage": "D4", "hard_gate_passed": gate_passed}
        stage.progress = 1
        stage.finished_at = utc_now()
        if not gate_passed:
            raise RuntimeError(f"adopted {stage_id} report did not pass its hard gate")
        stage.state = "approved"
        stage.message = "Hash-bound canonical output passed deterministic adoption checks."
        self.store.event(run, "automatic_gate_passed", {"stage_id": stage_id, "metrics": stage.metrics})

    def _run_d5(self, run: StudioRun) -> None:
        if run.spec is None:
            raise RuntimeError("D5 requires the compiled asset specification")
        if run.spec.behavior == "rigid_articulated":
            self._begin(run, "D5", "Blender is separating approved rigid parts and authoring bounded pivots/actions.")
            stage = run.stage("D5")
            source = self._latest_evidence_path(
                run,
                "D3",
                media_type="application/x-blender",
                role="candidate_checkpoint",
            )
            plan_path = self._latest_evidence_path(run, "D4", role="rigid_structure_plan")
            plan = json.loads(plan_path.read_text(encoding="utf-8"))
            attempt_root = self.store.run_root(run.run_id) / "D5_articulation" / f"iteration-{stage.iteration:02d}"
            artifact_id = f"{run.spec.asset_id}.d5.input.i{stage.iteration:02d}"
            artifact = self._artifact_for_path(run, source, artifact_id=artifact_id)
            request = ExternalWorkerRequest(
                job_id=f"studio.{run.run_id}.d5.i{stage.iteration:02d}",
                run_id=run.run_id,
                operation_id="blender.author_rigid_articulation",
                stage=AssetStage.rig,
                inputs=[artifact],
                input_paths={artifact_id: str(source)},
                parameters={
                    "render_size": 512,
                    "structure_plan": plan,
                    "animations": run.spec.animations,
                },
                output_directory=str(attempt_root / "blender"),
                device_policy=run.device_policy,
                gpu_safety_margin_gb=run.gpu_safety_margin_gb,
            )
            response = self._execute_worker("blender", request, timeout_seconds=1200)
            image_records: list[tuple[str, Path]] = []
            for output in response.outputs:
                path = Path(output.path)
                self.store.evidence(
                    run,
                    "D5",
                    path,
                    evidence_id=f"d5-i{stage.iteration:02d}-{output.role.replace('_', '-')}",
                    label=f"Rigid articulation {output.role.replace('_', ' ')}",
                    media_type=output.media_type,
                    metrics={"iteration": stage.iteration, "selectable": False, "role": output.role},
                )
                if output.media_type.startswith("image/"):
                    image_records.append((output.role, path))
            board = _image_board(image_records, attempt_root / "rigid_articulation_board.png", columns=4)
            self.store.evidence(
                run,
                "D5",
                board,
                evidence_id=f"d5-i{stage.iteration:02d}-articulation-board",
                label="Rigid neutral versus open articulation board",
                media_type="image/png",
                metrics={
                    **response.diagnostics,
                    "iteration": stage.iteration,
                    "selectable": False,
                    "role": "rigid_articulation_board",
                },
            )
            stage.metrics = dict(response.diagnostics)
            stage.progress = 1
            stage.state = "approved"
            stage.finished_at = utc_now()
            stage.message = "Rigid parts, pivots, degree limits, and requested actions passed deterministic gates."
            self.store.event(run, "automatic_gate_passed", {"stage_id": "D5", "metrics": stage.metrics})
            return
        self._adopt_d4_output(
            run,
            "D5",
            ("rig_contract", "landmarks_contract", "rigged_candidate_checkpoint", "rigged_candidate"),
        )

    def _run_d6(self, run: StudioRun) -> None:
        self._adopt_d4_output(
            run,
            "D6",
            ("skinning_report", "deformation_report", "neutral_comparison_report", "rigged_export_validation"),
        )

    # The clip D7 retargets when no catalog entry is selected. Kept as the
    # default so existing runs behave exactly as before the motion catalog
    # existed; set [stages.D7].donor_motion_id to choose another.
    def _resolve_donor_motion(self, run: StudioRun, workspace_root: Path) -> Path:
        """The donor animation D7 retargets onto the rig.

        [stages.D7].donor_motion_id names a clip_id in the motion catalog
        (resources/motion_library/catalog.json, next to the installed package or in the
        working directory). Empty falls back to the historical hardcoded
        qualified CC0 clip, so this changed nothing for existing runs.
        """
        clip_id = str(self._stage_settings(run, "D7").get("donor_motion_id", "")).strip()
        if clip_id:
            catalog = _motion_catalog_path()
            if catalog is None:
                raise RuntimeError(
                    f"[stages.D7].donor_motion_id is {clip_id!r} but no resources/motion_library/catalog.json "
                    "was found; copy resources/motion_library/catalog.example.json and fill it in"
                )
            library = load_motion_library(catalog)
            # Raises with a clear message for an unknown id or a clip whose
            # file has not been downloaded yet -- never silently falls back,
            # which would retarget a motion the operator did not ask for.
            motion_source = resolve_donor_motion_path(
                library, clip_id, catalog_dir=catalog.parent
            ).resolve()
        else:
            motion_source = (workspace_root / DEFAULT_DONOR_MOTION).resolve()
            if not motion_source.is_file():
                raise RuntimeError(
                    "animation needs a donor motion clip that is not installed. "
                    f"{donor_install_hint(workspace_root)}. Then continue the run."
                )
        if not motion_source.is_file():
            raise RuntimeError(f"donor motion source is missing: {motion_source}")
        return motion_source

    def _checked_motion_arguments(self, run: StudioRun, config, target: Path | None = None) -> list[str]:
        """The chain's checked-motion arguments from [stages.D7] (base.toml): none for "donor"; for "checked", the Python
        that runs forge_motion.studio_motion (this one, or [workers.motion] when a trained model is sampled) and the
        model run. A model run without the motion environment fails here with the remedy, not deep in the chain."""
        settings = self._stage_settings(run, "D7")
        source = str(settings.get("motion_source", "checked"))
        if source == "donor":
            if run.authored_program is not None:
                raise ValueError("authored phases require the checked motion worker")
            return []
        if source != "checked":
            raise RuntimeError(f'[stages.D7] motion_source must be "checked" or "donor", not {source!r}')
        model_run = str(settings.get("motion_model_run") or "")
        binding = worker_binding(config, "motion")
        if model_run and (binding is None or not binding.command_prefix):
            raise RuntimeError(
                "[stages.D7] motion_model_run is set, and sampling it needs the motion environment (torch). Add "
                '[workers.motion] command_prefix = ["C:/path/to/envs/motion/Scripts/python.exe"] to config.local.toml, '
                "or clear motion_model_run to use the character lookup and the library only."
            )
        python = binding.command_prefix[0] if binding is not None and binding.command_prefix else sys.executable
        arguments = ["--checked-motion-python", str(python),
                     "--checked-motion-device", str(settings.get("motion_device", "cuda"))]
        if model_run:
            arguments += ["--checked-motion-run", model_run]
        if run.motion_requests or run.authored_program:
            requests = self.store.run_root(run.run_id) / "D7_D10_chain" / "motion_requests.json"
            requests.parent.mkdir(parents=True, exist_ok=True)
            entries = [{"name": f"request_{n}", "text": text} for n, text in enumerate(run.motion_requests, 1)]
            if run.authored_program:
                if target is None or not target.is_file():
                    raise ValueError("authored motion requires the D5 rig artifact")
                from hashlib import sha256

                program = run.authored_program
                program.require_unscored("studio")
                motion = program.performance(sha256(target.read_bytes()).hexdigest())
                entries.append({"name": "forge_performance", "text": program.brief,
                                "program": program.model_dump(mode="json"), "motion": motion.model_dump(mode="json")})
            requests.write_text(json.dumps(entries, indent=1), encoding="utf-8")
            arguments += ["--checked-motion-requests", str(requests),
                          "--checked-motion-reader", str(run.localdeploy_url).removesuffix("/v1"), "--checked-motion-reader-model", run.model]
        return arguments

    def _run_motion_chain(self, run: StudioRun, *, stop_after: str, timeout_seconds: int = 3600) -> Path:
        if run.spec is None:
            raise RuntimeError("the motion chain requires an asset specification")
        config = load_local_config()
        if config is None:
            raise RuntimeError("Text2Model config.local.toml is required")
        binding = worker_binding(config, "blender")
        if binding is None or not binding.command_prefix:
            raise RuntimeError("the Blender worker binding is required")
        blender = Path(binding.command_prefix[0]).resolve()
        if not blender.is_file():
            raise RuntimeError(f"configured Blender executable does not exist: {blender}")
        target = self._latest_evidence_path(
            run,
            "D5",
            media_type="application/x-blender",
            role="rigged_candidate_checkpoint",
        )
        motion_source = self._resolve_donor_motion(run, Path(config.workspace_root))
        spec_path = self._latest_evidence_path(run, "D0", media_type="application/json")
        chain_root = self.store.run_root(run.run_id) / "D7_D10_chain"
        _retire_chain_of_another_rig(chain_root, target)
        script = resource_root() / "adapters" / "run_motion_candidate_pipeline.py"
        command = [
            sys.executable,
            str(script),
            "--target",
            str(target),
            "--motion-source",
            str(motion_source),
            "--character-spec",
            str(spec_path),
            "--output-root",
            str(chain_root),
            "--blender",
            str(blender),
            "--repo-root",
            str(resource_root()),
            "--model",
            run.model,
            "--base-url",
            run.localdeploy_url,
            "--comfy-url",
            run.comfy_url,
            "--surface-checkpoint",
            run.checkpoint,
            "--timeout-seconds",
            "1200",
            "--stop-after",
            stop_after,
        ]
        command += self._checked_motion_arguments(run, config, target)
        completed = self._run_script(command, timeout=timeout_seconds)
        if completed.returncode != 0:
            raise RuntimeError(
                f"resumable D7-D10 chain failed at {stop_after}: "
                f"{(completed.stdout + completed.stderr)[-5000:]}"
            )
        return chain_root

    def _run_d7(self, run: StudioRun) -> None:
        if run.spec is None:
            raise RuntimeError("D7 requires the compiled asset specification")
        attempt_overrides = self._begin(
            run, "D7", "Building typed motion evidence and independent Qwen review."
        )
        stage = run.stage("D7")
        selected_concept = self._selected_evidence_path(run, "D1")
        if run.spec.behavior == "rigid_articulated":
            source = self._latest_evidence_path(run, "D5", role="rigid_articulation_board")
            item = self.store.evidence(
                run,
                "D7",
                source,
                evidence_id=f"d7-i{stage.iteration:02d}-rigid-motion-board",
                label="Rigid neutral versus actuated motion review",
                media_type="image/png",
                metrics={**run.stage("D5").metrics, "iteration": stage.iteration, "selectable": True},
            )
            qwen = self._qwen_factory(run)
            review = qwen.review_rigid_motion(
                run.spec,
                stage,
                selected_concept,
                source,
                dict(run.stage("D5").metrics),
            )
            review.recommended_evidence_id = item.evidence_id
            stage.qwen_reviews.append(review)
            stage.metrics = dict(run.stage("D5").metrics)
        else:
            # The retargeter, its grip close-ups and the motion reviewer are built around one weapon. A first live
            # character with two failed deep in Blender with a traceback. Either hand: the hand that strikes is read
            # from the baked attack (an elf with her bow in the left hand stopped here, 18 and 19 December).
            weapons = [item for item in run.spec.equipment if item.category == "weapon"]
            if len(weapons) > 1:
                raise RuntimeError(
                    "motion is only implemented for a character with no weapon or one weapon (this one "
                    f"has {len(weapons)}). The mesh and rig up to D6 are kept."
                )
            self._progress(run, "D7", 0.08, "Retargeting qualified CC0 humanoid motions onto the Text2Model rig.")
            chain = self._run_motion_chain(
                run,
                stop_after="retarget_qwen_review",
                timeout_seconds={
                    **self._stage_settings(run, "D7"),
                    **attempt_overrides,
                }.get("timeout_seconds", 3600),
            )
            evidence_root = chain / "retarget" / "human_review"
            board = evidence_root / "all_motion_front_keyposes.png"
            mediator_path = evidence_root / "qwen_retarget_mediator.json"
            report_path = chain / "retarget" / "retarget_validation.json"
            if not board.is_file() or not mediator_path.is_file() or not report_path.is_file():
                raise RuntimeError("motion chain did not publish the required D7 evidence packet")
            board_item = self.store.evidence(
                run,
                "D7",
                board,
                evidence_id=f"d7-i{stage.iteration:02d}-motion-board",
                label="Idle, walk, attack, and death key-pose board",
                media_type="image/png",
                metrics={"iteration": stage.iteration, "selectable": True, "role": "motion_board"},
            )
            for name in ("attack_front_keyposes.png", "walk_front_keyposes.png", "death_front_keyposes.png"):
                path = evidence_root / name
                if path.is_file():
                    self.store.evidence(
                        run,
                        "D7",
                        path,
                        evidence_id=f"d7-i{stage.iteration:02d}-{path.stem.replace('_', '-')}",
                        label=path.stem.replace("_", " ").title(),
                        media_type="image/png",
                        metrics={"iteration": stage.iteration, "selectable": False},
                    )
            mediator = json.loads(mediator_path.read_text(encoding="utf-8"))
            report = json.loads(report_path.read_text(encoding="utf-8"))
            passed = (mediator.get("corrected_overall") == "ready_for_human_gate"
                      and report.get("retarget_gate_passed") is True)
            review = StudioQwenReview(
                review_id=f"d7.motion-mediator.iteration-{stage.iteration:02d}",
                stage_id="D7",
                iteration=stage.iteration,
                summary=str(mediator.get("reason", "Motion mediator completed.")),
                strengths=[str(item) for item in mediator.get("supported_claims", [])],
                issues=[str(item) for item in mediator.get("unsupported_or_overstated_claims", [])],
                candidate_ranking=[board_item.evidence_id],
                recommended_evidence_id=board_item.evidence_id,
                recommended_changes=[],
                confidence=0.8 if passed else 0.45,
                hard_requirements_satisfied=passed,
                request_human_review=not passed,
            )
            stage.qwen_reviews.append(review)
            strain_shares = [
                clip.get("edge_strain_all_frames", {}).get("edge_length_share_over_twice_rest_length")
                for clip in report.get("clips", {}).values()
                if isinstance(clip.get("edge_strain_all_frames"), dict)
            ]
            stage.metrics = {
                "actions": len(report.get("clips", {})),
                "automatic_gate_passed": bool(report.get("retarget_gate_passed")),
                "qwen_mediator_passed": passed,
                "maximum_stretched_edge_share": max(strain_shares) if strain_shares else None,
            }
            checked = chain / "checked_motion" / "motion.json"
            if checked.is_file():
                # Where each baked clip came from (the character lookup, the model or the library) and that it passed
                # its action's rule (forge_motion.studio_motion).
                motion = json.loads(checked.read_text(encoding="utf-8"))
                stage.metrics["motion_source"] = "checked"
                for name, clip in motion.get("clips", {}).items():
                    stage.metrics[f"{name}_source"] = clip.get("source")
                stage.metrics["clips_checked"] = bool(motion.get("passed"))
                for name in motion.get("clips", {}):
                    sheet = checked.parent / f"{name}.png"
                    if sheet.is_file():
                        self.store.evidence(
                            run,
                            "D7",
                            sheet,
                            evidence_id=f"d7-i{stage.iteration:02d}-checked-{name}",
                            label=f"Checked {name}: {motion['clips'][name].get('source')}",
                            media_type="image/png",
                            metrics={"iteration": stage.iteration, "selectable": False, "role": "checked_motion"},
                        )
        stage.progress = 1
        stage.state = "awaiting_review"
        stage.finished_at = utc_now()
        stage.message = "Motion evidence is ready for your approval or rejection."
        run.state = "awaiting_review"
        self.store.event(run, "human_gate_ready", {"stage_id": "D7", "iteration": stage.iteration})

    def _configured_blender(self) -> Path:
        config = load_local_config()
        if config is None:
            raise RuntimeError("Text2Model config.local.toml is required")
        binding = worker_binding(config, "blender")
        if binding is None or not binding.command_prefix:
            raise RuntimeError("the Blender worker binding is required")
        executable = Path(binding.command_prefix[0]).resolve()
        if not executable.is_file():
            raise RuntimeError(f"configured Blender executable does not exist: {executable}")
        return executable

    def _require_registered_surface_models(self, run: StudioRun, checkpoint: str | None = None) -> None:
        """D8's gate refuses a surface whose model hashes are not recorded; find that out before painting, not after."""
        missing = ensure_registered(
            self.store.workspace,
            [("checkpoints", checkpoint or run.checkpoint), ("controlnet", DEPTH_CONTROLNET)],
            models_root(),
        )
        if missing:
            raise RuntimeError(
                f"D8 cannot record which model files it would paint with: {', '.join(missing)} did not match a catalog "
                f"model under {models_root()}. Register each file yourself, then resume: text2model-forge register-model "
                f"--file <path to the file ComfyUI loads> --by \"Your Name\" --workspace {self.store.workspace}"
            )

    def _capture_part_observations(self, run: StudioRun, stage_id: str, folder: Path, albedo: Path) -> dict | None:
        """Measure model-located parts without treating their boxes as calibrated gates."""
        from .anchors import ConceptAnchors
        from .surface_part_measurements import measure_parts

        if not run.requirements:
            return None
        albedo = albedo.resolve()
        if not albedo.is_file() or not albedo.is_relative_to(folder.resolve()):
            raise ValueError("The unlit render is missing or outside this attempt")
        concept = self._selected_evidence(run, "D1")
        anchor = next((item for item in run.stage("D1").evidence
                       if item.metrics.get("role") == "concept_anchors"
                       and item.metrics.get("source_evidence_id") == concept.evidence_id), None)
        if anchor is None:
            return None
        anchor_path = self.store.artifact_path(run.run_id, anchor.relative_path)
        concept_path = self.store.artifact_path(run.run_id, concept.relative_path)
        if sha256_file(anchor_path) != anchor.sha256 or sha256_file(concept_path) != concept.sha256:
            raise ValueError("Concept anchor evidence no longer matches its recorded hash")
        anchors = ConceptAnchors.model_validate_json(anchor_path.read_text(encoding="utf-8"))
        if anchors.image_sha256 != concept.sha256:
            raise ValueError("Concept anchors refer to a different selected image")
        reviewer = self._qwen_factory(run)
        locate = getattr(reviewer, "locate_part", None)
        if not callable(locate):
            return None
        with trace.span("judge", "surface_part_observations", stage=stage_id):
            observations = measure_parts(anchors, run.requirements, albedo, locate, crop_directory=folder / "part_crops")
        path = folder / "part_color_observations.json"
        result = observations.model_dump(mode="json")
        _write_json(path, result)
        stage = run.stage(stage_id)
        self.store.evidence(run, stage_id, albedo, evidence_id=f"{stage_id.lower()}-i{stage.iteration:02d}-front-albedo",
                            label="Unlit front surface", media_type="image/png",
                            metrics={"iteration": stage.iteration, "role": "surface_albedo", "selectable": False})
        self.store.evidence(run, stage_id, path, evidence_id=f"{stage_id.lower()}-i{stage.iteration:02d}-part-color-observations",
                            label="Part color observations (experimental)", media_type="application/json",
                            metrics={"iteration": stage.iteration, "role": "surface_part_observations",
                                     "selectable": False, "authoritative": False,
                                     "matching_parts": sum(item.result == "pass" for item in observations.parts),
                                     "mismatching_parts": sum(item.result == "fail" for item in observations.parts),
                                     "uncertain_parts": sum(item.result == "unknown" for item in observations.parts)})
        return result

    def _selected_concept_anchors(self, run: StudioRun):
        """The selected concept's part anchors, hash-checked against their evidence and the concept; or None."""
        from .anchors import ConceptAnchors

        concept = self._selected_evidence(run, "D1")
        if concept is None:
            return None
        anchor = next((item for item in run.stage("D1").evidence if item.metrics.get("role") == "concept_anchors"
                       and item.metrics.get("source_evidence_id") == concept.evidence_id), None)
        if anchor is None:
            return None
        path = self.store.artifact_path(run.run_id, anchor.relative_path)
        if sha256_file(path) != anchor.sha256:
            raise ValueError("Concept anchor evidence no longer matches its recorded hash")
        anchors = ConceptAnchors.model_validate_json(path.read_text(encoding="utf-8"))
        if anchors.image_sha256 != concept.sha256:
            raise ValueError("Concept anchors refer to a different selected image")
        return anchors

    def _surface_edits_file(self, run: StudioRun, overrides: dict, attempt_root: Path, *, texture_backend: str,
                            has_reference: bool) -> Path | None:
        """D8's bounded repairs (surface.recolor_part, surface.fill_hidden, surface.exclude_region; plan N.4):
        the overrides resolved against the selected concept's anchors, written for the projection adapter."""
        from .surface_edits import build_surface_edits, requested

        edits = requested(overrides)
        if edits is None:
            return None
        if texture_backend != "views" or not has_reference:
            raise RuntimeError("surface repairs need the projection painter and the selected concept's cutout")
        resolved = build_surface_edits(edits, self._selected_concept_anchors(run))
        path = attempt_root / "surface_edits.json"
        _write_json(path, resolved)
        return path

    @staticmethod
    def _seed_previous_paint(attempt_root: Path, surface: Path) -> Path | None:
        """For a repair-only attempt, copy the latest earlier attempt's paint into this attempt's surface folder.

        Each attempt bakes into its own folder, so without this a projection-time repair would repaint. The bake's
        own cache check (same master, checkpoint, concept and projection settings) still decides whether the copy
        is reused; a mismatch repaints as before. Returns the folder copied from, or None."""
        import shutil

        if surface.exists() or not attempt_root.name.startswith("iteration-"):
            return None
        relative = surface.relative_to(attempt_root)
        earlier = sorted((item for item in attempt_root.parent.glob("iteration-*") if item.name < attempt_root.name),
                         reverse=True)
        for folder in earlier:
            source = folder / relative
            if (source / "surface_provenance.json").is_file() and (source / "work" / "views.json").is_file():
                surface.mkdir(parents=True)
                shutil.copy2(source / "surface_provenance.json", surface / "surface_provenance.json")
                shutil.copytree(source / "work", surface / "work")
                return source
        return None

    def _capture_surface_observations(self, run: StudioRun, surface: Path, report_path: Path) -> None:
        if not report_path.is_file():
            return
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            concept = self._selected_evidence(run, "D1")
            keyed_share = concept.metrics.get("keyed_subject_share")
            backdrop = concept.metrics.get("backdrop")
            if run.source_image is None and backdrop and isinstance(keyed_share, (int, float)):
                requested = " ".join([run.description, run.must_have_features or "",
                                      " ".join(run.spec.materials) if run.spec else ""])
                report["reference_quality"] = {
                    "source": "generated", "backdrop": backdrop, "keyed_subject_share": float(keyed_share),
                    "key_requested": bool(re.search(r"\b(green|greenish|olive|lime|emerald|teal|viridian|moss)\b",
                                                    requested, re.IGNORECASE)),
                }
                _write_json(report_path, report)
            albedo_value = report.get("albedo_front")
            if not isinstance(albedo_value, str) or not albedo_value:
                return
            result = self._capture_part_observations(run, "D8", surface, Path(albedo_value))
            if result is not None:
                report["part_color_observations"] = result
                _write_json(report_path, report)
        except (OSError, ValueError, RuntimeError) as exc:
            self.store.event(run, "surface_observations_unavailable", {"error": str(exc)[:400]})

    def _capture_delivery_observations(self, run: StudioRun, candidate: Path) -> None:
        """Measure the delivered GLB itself, rather than reusing the earlier D8 picture."""
        if not any(item.kind in {"color", "material"} for item in run.requirements):
            return
        try:
            concept = self._selected_evidence(run, "D1")
            if not any(item.metrics.get("role") == "concept_anchors"
                       and item.metrics.get("source_evidence_id") == concept.evidence_id
                       for item in run.stage("D1").evidence):
                return
            master = self._latest_evidence_path(run, "D8", role="surface_master")
            surface = master.parent
            config = surface / "surface_config.json"
            metadata = json.loads((surface / "verification/views.json").read_text(encoding="utf-8"))["views"]
            if not config.is_file() or not metadata:
                return
            front = min(metadata, key=lambda item: abs((float(item["yaw_deg"]) + 180) % 360 - 180))
            index = int(front["index"])
            stage = run.stage("D10")
            folder = self._stage_folder(run, stage, "D10_runtime")
            work = folder / "albedo"
            blender = self._configured_blender()
            script = resource_root() / "adapters/render_delivery_albedo.py"
            result = self._run_script([str(blender), "--background", "--python-exit-code", "1", "--python", str(script),
                                       "--", "--glb", str(candidate), "--config", str(config), "--work", str(work),
                                       "--view-index", str(index)], timeout=300)
            if result.returncode != 0:
                raise RuntimeError(f"Could not render the final model's albedo: {(result.stderr or '')[-500:]}")
            self._capture_part_observations(run, "D10", folder, work / "views" / f"view_{index:02d}.png")
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            self.store.event(run, "delivery_observations_unavailable", {"error": str(exc)[:400]})

    def _surface_from_generator(self, run: StudioRun, source: Path) -> None:
        """D8 for a character whose textured generator mesh is what ships: nothing is repainted. The rigged, unpainted
        copy is kept as the carrier D9 exports; the board and the colour and material checks read the generator's own
        mesh. The repaint was never delivered, cost minutes, and stopped a wizard whose carrier had 8.3% of its points
        unseen by the paint cameras (19 December)."""
        stage = run.stage("D8")
        attempt_root = self.store.run_root(run.run_id) / "D8_surface" / f"iteration-{stage.iteration:02d}"
        surface = self.store.run_root(run.run_id) / "D7_D10_chain" / "surface"
        retargeted = self.store.run_root(run.run_id) / "D7_D10_chain" / "retarget" / "quaternius_retargeted_candidate.blend"
        if not retargeted.is_file():
            raise RuntimeError(f"D8 source master is missing: {retargeted}")
        surface.mkdir(parents=True, exist_ok=True)
        master = surface / "text2model_surface_master.blend"
        shutil.copyfile(retargeted, master)
        views = attempt_root / "generator_views"
        frames = attempt_root / "generator_frames"
        self._progress(run, "D8", 0.3, "Showing the 3D generator's own surface.")
        rendered = self._run_script(
            [str(self._configured_blender()), "--background", "--factory-startup", "--python-exit-code", "1",
             "--python", str(resource_root() / "adapters" / "render_character_actions.py"), "--",
             "--input", str(source), "--output-directory", str(frames), "--views-directory", str(views)], timeout=900)
        names = [name for name in ("front", "quarter", "right", "back") if (views / f"{name}.png").is_file()]
        if rendered.returncode != 0 or not names:
            raise RuntimeError(f"D8 could not show the generator's surface: {(rendered.stdout + rendered.stderr)[-800:]}")
        board = attempt_root / "generator_surface_board.png"
        _image_board([(name, views / f"{name}.png") for name in names], board, columns=4)
        report = attempt_root / "surface_validation.json"
        _write_json(report, {"schema_version": 1, "method": "generator_surface_v1", "automatic_gate_passed": True,
                             "source": source.name, "source_sha256": sha256_file(source),
                             "surface_master_sha256": sha256_file(master)})
        _write_json(surface / "generator_surface.json", {"source": source.name, "repainted": False})
        self.store.evidence(
            run, "D8", board, evidence_id=f"d8-i{stage.iteration:02d}-surface-board", label="The 3D generator's own surface",
            media_type="image/png",
            metrics={"iteration": stage.iteration, "selectable": True, "automatic_gate_passed": True, "method": "generator_surface_v1"})
        for evidence_id, label, path, media_type, role in (
                (f"d8-i{stage.iteration:02d}-master", "Rigged carrier of the generator's surface", master,
                 "application/x-blender", "surface_master"),
                (f"d8-i{stage.iteration:02d}-validation", "Surface provenance", report, "application/json", "surface_validation")):
            self.store.evidence(run, "D8", path, evidence_id=evidence_id, label=label, media_type=media_type,
                                metrics={"iteration": stage.iteration, "selectable": False, "role": role})
        if any(item.applies_to("D8") for item in run.requirements):
            self._progress(run, "D8", 0.8, "The reviewer is checking each color and material you asked for.")
            results = self._judge_requirements(run, self._qwen_factory(run), "D8", {n: views / f"{n}.png" for n in names},
                                               attempt_root)
            self._record_requirements(run, "D8", results, attempt_root, artifact=sha256_file(master)[:80])
        stage.metrics = {"automatic_gate_passed": True, "method": "generator_surface_v1"}
        stage.progress = 1
        stage.finished_at = utc_now()
        if gate_owner(run.autonomy, "D8") == "human":
            stage.state = "awaiting_review"
            stage.message = "The generator's own surface is ready for your approval or rejection."
            run.state = "awaiting_review"
            self.store.event(run, "human_gate_ready", {"stage_id": "D8", "iteration": stage.iteration})
            return
        # Nothing to choose or repaint: the final review judges the delivered file.
        stage.state = "approved"
        stage.message = "The 3D generator's own surface is kept; nothing is repainted."
        self.store.event(run, "automatic_gate_passed", {"stage_id": "D8", "metrics": stage.metrics})

    def _run_d8(self, run: StudioRun) -> None:
        if run.spec is None:
            raise RuntimeError("D8 requires the compiled asset specification")
        overrides = self._begin(
            run, "D8", "Preparing semantic materials, painting canonical views, and baking one stable master.")
        if run.spec.behavior == "deformable_animated" and not self._character_sprites(run):
            source = self._generator_surface(run)        # sprites are drawn from the painted master, so they still repaint
            if source is not None:
                self._surface_from_generator(run, source)
                return
        # A repair chosen by the optimizer: what to show and avoid for the failed requirement, strength and seed.
        paint_show = [str(item).strip() for item in overrides.get("surface_show") or [] if str(item).strip()][:3]
        paint_avoid = [str(item).strip() for item in overrides.get("surface_avoid") or [] if str(item).strip()][:3]
        surface_settings = self._stage_settings(run, "D8")
        texture_backend = str(surface_settings.get("backend", "views"))
        if texture_backend not in {"views", "trellis2"}:
            raise ValueError("D8 backend must be views or trellis2")
        if texture_backend == "trellis2" and not surface_settings.get("trellis2_command"):
            raise RuntimeError("TRELLIS.2 texturing needs stages.D8.trellis2_command in the machine configuration")
        checkpoint = run.checkpoint
        if self._real_comfy and texture_backend == "views":
            # The catalog's standard painting model works when the default
            # concept checkpoint is absent, such as with a Z-Image install.
            installed = self._comfy_factory(run).checkpoints()
            if (checkpoint == StudioRun.model_fields["checkpoint"].default and checkpoint not in installed
                    and "sd_xl_base_1.0.safetensors" in installed):
                checkpoint = "sd_xl_base_1.0.safetensors"
            self._require_registered_surface_models(run, checkpoint)
        stage = run.stage("D8")
        attempt_root = self.store.run_root(run.run_id) / "D8_surface" / f"iteration-{stage.iteration:02d}"
        if run.spec.behavior == "deformable_animated":
            master = self.store.run_root(run.run_id) / "D7_D10_chain" / "retarget" / "quaternius_retargeted_candidate.blend"
            surface = self.store.run_root(run.run_id) / "D7_D10_chain" / "surface"
        elif run.spec.behavior == "rigid_articulated":
            master = self._latest_evidence_path(
                run,
                "D5",
                media_type="application/x-blender",
                role="rigid_articulated_checkpoint",
            )
            surface = attempt_root / "production"
        else:
            master = self._latest_evidence_path(
                run,
                "D3",
                media_type="application/x-blender",
                role="candidate_checkpoint",
            )
            surface = attempt_root / "production"
        if not master.is_file():
            raise RuntimeError(f"D8 source master is missing: {master}")
        original_spec = self._latest_evidence_path(run, "D0", media_type="application/json")
        spec_value = json.loads(original_spec.read_text(encoding="utf-8"))
        if run.stage("D0").metrics.get("equipment") == "apart" and run.spec is not None:
            spec_value = painted_spec(spec_value, run.spec)
        latest_rejection = latest_correction(stage)
        approved_concept = self._selected_evidence(run, "D1")
        cutout = next(
            (item for item in run.stage("D1").evidence
             if item.metrics.get("role") == "geometry_ready_alpha"
             and item.metrics.get("source_evidence_id") == approved_concept.evidence_id),
            None,
        )
        if cutout is not None:
            surface_reference = self.store.artifact_path(run.run_id, cutout.relative_path)
        else:
            # Older runs may only have the D2 input cutout.
            seed_evidence = next(
                (item for item in reversed(run.stage("D2").evidence)
                 if item.evidence_id.endswith("-rgba-seed")),
                None,
            )
            surface_reference = (
                self.store.artifact_path(run.run_id, seed_evidence.relative_path)
                if seed_evidence else None
            )
        if surface_reference is not None:
            reviewer = self._qwen_factory(run)
            if hasattr(reviewer, "describe_surface_palette"):
                try:
                    palette = reviewer.describe_surface_palette(surface_reference, run.spec.materials)
                    colors = ", ".join(f"{item.color} {item.part}" for item in palette.colors)
                    if colors:
                        spec_value["creative_direction"] += ". Approved concept colors: " + colors
                    if run.spec.asset_kind in {"character", "creature"} and palette.main_material:
                        materials = spec_value.get("materials", [])
                        main = next((item for item in materials
                                     if item.casefold() == palette.main_material.casefold()), None)
                        if main is not None:
                            spec_value["materials"] = [main] + [item for item in materials if item != main]
                except (RuntimeError, ValueError, OSError) as exc:
                    self.store.event(run, "surface_palette_unavailable", {"error": str(exc)[:500]})
        base_color = base_color_for(run.requirements, run.description)
        if base_color:
            spec_value["base_color"] = base_color
        if paint_show or paint_avoid:
            spec_value["description"] = " ".join([*paint_show, str(spec_value.get("description", ""))]).strip()
            spec_value["negative_constraints"] = list(spec_value.get("negative_constraints", [])) + paint_avoid
        if latest_rejection is not None and latest_rejection.comment:
            spec_value["creative_direction"] = (
                str(spec_value["creative_direction"])
                + " Requested surface correction: "
                + latest_rejection.comment
            )
        for field in ("description", "creative_direction"):
            if isinstance(spec_value.get(field), str):
                spec_value[field] = without_animation_words(spec_value[field]) or spec_value[field]
        effective_spec = attempt_root / "effective_asset_spec.json"
        _write_json(effective_spec, spec_value)
        blender = self._configured_blender()
        script = resource_root() / "adapters" / "bake_surface.py"
        command = [
            sys.executable,
            str(script),
            "--master",
            str(master),
            "--asset-spec",
            str(effective_spec),
            "--output-directory",
            str(surface),
            "--blender",
            str(blender),
            "--repo-root",
            str(resource_root()),
            "--comfy-url",
            run.comfy_url,
            "--checkpoint",
            checkpoint,
            "--timeout-seconds",
            "1200",
        ]
        source_colours = self._geometry_with_colours(run)
        if source_colours is not None:
            command += ["--source-colors", str(source_colours)]
        if surface_reference is not None:
            command += ["--reference-image", str(surface_reference)]
            for key, default in (("reference_flatten", "palette"), ("reference_edge_px", 3), ("reference_facing", 0.35)):
                command += ["--" + key.replace("_", "-"), str(overrides.get(key, surface_settings.get(key, default)))]
        edits_path = self._surface_edits_file(run, overrides, attempt_root, texture_backend=texture_backend,
                                              has_reference=surface_reference is not None)
        if edits_path is not None:
            command += ["--surface-edits", str(edits_path)]
            if overrides.get("surface_reuse_paint") is True and latest_rejection is None:
                seeded = self._seed_previous_paint(attempt_root, surface)
                if seeded is not None:
                    self.store.event(run, "surface_paint_reused", {"stage_id": "D8", "from": seeded.parent.name})
        if texture_backend == "trellis2":
            if surface_reference is None:
                raise RuntimeError("TRELLIS.2 texturing requires a selected concept with a transparent cutout")
            command += ["--texture-backend", "trellis2", "--texture-command",
                        json.dumps(surface_settings["trellis2_command"]), "--trellis2-resolution",
                        str(surface_settings.get("trellis2_resolution", 512)), "--trellis2-texture-size",
                        str(surface_settings.get("trellis2_texture_size", 1024))]
        if run.spec.behavior != "deformable_animated" or "denoise" in overrides:
            command += ["--denoise", str(overrides.get("denoise", self._stage_settings(run, "D8").get("denoise", 0.8)))]
        if overrides.get("seed") is not None:
            command += ["--seed", str(int(overrides["seed"]))]
        # A cap on sampler steps: it only lowers a checkpoint's own count (28 for SDXL base), never raises a Turbo's 7.
        paint_steps = int(self._stage_settings(run, "D8").get("steps", 0) or 0)
        if 0 < paint_steps < sampler_settings(checkpoint)[0]:
            command += ["--steps", str(paint_steps)]
        # A projection-time repair (surface_reuse_paint, set by recolor/fill/exclude and cleared by every operation
        # that changes the paint) keeps the paint; the bake's cache check still compares every paint input.
        reuse_paint = overrides.get("surface_reuse_paint") is True and latest_rejection is None
        if not reuse_paint and (latest_rejection is not None or overrides):
            command.append("--force")
        completed = self._run_script(command, timeout=3600)
        if completed.returncode != 0 and PAINT_TOO_WEAK in completed.stdout + completed.stderr:
            stronger = _stronger_paint(command)
            if stronger is not None:         # the optimizer's own repaint, without going through a review that never happens
                self.store.event(run, "surface_paint_retry", {"stage_id": "D8", "denoise": REPAINT_DENOISE})
                completed = self._run_script(stronger, timeout=3600)
        if completed.returncode != 0:
            raise RuntimeError(f"D8 surface bake failed: {(completed.stdout + completed.stderr)[-5000:]}")
        self._capture_surface_observations(run, surface, surface / "surface_validation.json")
        review_script = resource_root() / "adapters" / "review_surface_master.py"
        review_command = [
            sys.executable, str(review_script), "--surface-directory", str(surface), "--model", run.model,
            "--base-url", run.localdeploy_url, "--asset-spec", str(effective_spec),
        ]
        if surface_reference is not None:
            review_command += ["--reference-image", str(surface_reference)]
        reviewed = self._run_script(review_command, timeout=300)
        if reviewed.returncode != 0:
            raise RuntimeError(f"D8 surface review failed: {(reviewed.stdout + reviewed.stderr)[-3000:]}")
        board = surface / "surface_review.png"
        master_output = surface / "text2model_surface_master.blend"
        report_path = surface / "surface_validation.json"
        mediator_path = surface / "qwen_surface_mediator.json"
        for required in (board, master_output, report_path, mediator_path):
            if not required.is_file():
                raise RuntimeError(f"D8 did not publish required evidence: {required}")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        mediator = json.loads(mediator_path.read_text(encoding="utf-8"))
        critic_path = surface / "qwen_surface_review.json"
        critic = json.loads(critic_path.read_text(encoding="utf-8")) if critic_path.is_file() else {}
        appearance_path = surface / "surface_appearance_review.json"
        appearance = json.loads(appearance_path.read_text(encoding="utf-8")) if appearance_path.is_file() else {}
        board_item = self.store.evidence(
            run,
            "D8",
            board,
            evidence_id=f"d8-i{stage.iteration:02d}-surface-board",
            label="Before versus persistent painted surface master",
            media_type="image/png",
            metrics={
                # Evidence metrics are scalar; detailed per-view arrays remain in
                # the separately registered surface validation report.
                **{key: value for key, value in report.get("image_metrics", {}).items()
                   if value is None or isinstance(value, (float, int, bool, str))},
                "iteration": stage.iteration,
                "selectable": True,
                "automatic_gate_passed": report.get("automatic_gate_passed", False),
            },
        )
        for evidence_id, label, path, media_type, role in (
            (f"d8-i{stage.iteration:02d}-master", "Persistent painted Blender master", master_output, "application/x-blender", "surface_master"),
            (f"d8-i{stage.iteration:02d}-validation", "Surface numeric and provenance validation", report_path, "application/json", "surface_validation"),
            (f"d8-i{stage.iteration:02d}-mediator", "AI surface review", mediator_path, "application/json", "surface_mediator"),
            (f"d8-i{stage.iteration:02d}-appearance", "Approved concept appearance comparison", appearance_path,
             "application/json", "surface_appearance_review"),
        ):
            if role == "surface_appearance_review" and not path.is_file():
                continue
            self.store.evidence(
                run,
                "D8",
                path,
                evidence_id=evidence_id,
                label=label,
                media_type=media_type,
                metrics={"iteration": stage.iteration, "selectable": False, "role": role},
            )
        for suffix, label, path, media_type, role in (
            ("reference-agreement", "Reference and mesh silhouette agreement", surface / "work/views/reference_agreement.png", "image/png", "reference_agreement"),
            ("registered-reference", "Registered reference pixels", surface / "work/views/reference_registered.png", "image/png", "registered_reference"),
            ("texture-worker", "Existing-mesh texture model provenance", surface / "trellis_texture_worker.json", "application/json", "texture_worker_receipt"),
            ("texture-transfer", "Original-mesh UV transfer verification", surface / "texture_uv_transfer.json", "application/json", "texture_transfer_receipt"),
        ):
            if path.is_file():
                self.store.evidence(run, "D8", path, evidence_id=f"d8-i{stage.iteration:02d}-{suffix}",
                                    label=label, media_type=media_type,
                                    metrics={"iteration": stage.iteration, "selectable": False, "role": role})
        albedo_value = report.get("albedo_front")
        if isinstance(albedo_value, str) and albedo_value:
            albedo_path = Path(albedo_value).resolve()
            if albedo_path.is_file() and albedo_path.is_relative_to(surface.resolve()):
                self.store.evidence(run, "D8", albedo_path, evidence_id=f"d8-i{stage.iteration:02d}-front-albedo",
                                    label="Unlit front surface", media_type="image/png",
                                    metrics={"iteration": stage.iteration, "role": "surface_albedo", "selectable": False})
        passed = bool(report.get("automatic_gate_passed")) and mediator.get("corrected_overall") in {
            "ready_for_final_render",
            "uncertain",
        }
        review = StudioQwenReview(
            review_id=f"d8.surface-mediator.iteration-{stage.iteration:02d}",
            stage_id="D8",
            iteration=stage.iteration,
            summary=str(mediator.get("reason", "Surface evidence is ready for human review.")),
            strengths=[],
            issues=[str(item) for item in critic.get("visible_defects", [])]
            + [str(item) for item in mediator.get("unsupported_or_overstated_claims", [])]
            + ([str(appearance.get("difference"))] if appearance.get("match") == "no"
               and appearance.get("difference") else []),
            candidate_ranking=[board_item.evidence_id],
            recommended_evidence_id=board_item.evidence_id,
            recommended_changes=[],
            confidence=0.8 if passed else 0.4,
            hard_requirements_satisfied=bool(report.get("automatic_gate_passed")),
            # An AI approval carries this onto the result as "needs attention", so a clean surface must not raise it.
            request_human_review=not (passed and mediator.get("corrected_overall") == "ready_for_final_render"),
        )
        wanted = []
        if any(item.applies_to("D8") for item in run.requirements):
            self._progress(run, "D8", 0.92, "The reviewer is checking each color and material you asked for.")
            wanted = self._judge_requirements(
                run, self._qwen_factory(run), "D8", self._surface_views(surface), attempt_root)
            self._record_requirements(run, "D8", wanted, attempt_root,
                                      artifact=str(report.get("surface_master_sha256", ""))[:80])
            review = self._apply_requirements(run, review, wanted)
        stage.qwen_reviews.append(review)
        stage.metrics = {
            "automatic_gate_passed": report.get("automatic_gate_passed", False),
            "surface_master_sha256": report.get("surface_master_sha256", ""),
            "qwen_mediator": mediator.get("corrected_overall", "uncertain"),
            "qwen_goal_satisfied": mediator.get("corrected_overall") == "ready_for_final_render",
        }
        if self._failed_requirements(run, wanted):
            stage.metrics = {**stage.metrics, "requirements_failed": len(self._failed_requirements(run, wanted)),
                             "qwen_goal_satisfied": False}
        stage.progress = 1
        stage.state = "awaiting_review"
        stage.finished_at = utc_now()
        stage.message = "Persistent painted surface evidence is ready for your approval or rejection."
        run.state = "awaiting_review"
        self.store.event(run, "human_gate_ready", {"stage_id": "D8", "iteration": stage.iteration})

    def _run_d9(self, run: StudioRun) -> None:
        if run.spec is None:
            raise RuntimeError("D9 requires the compiled asset specification")
        attempt_overrides = self._begin(
            run, "D9", "Rendering deterministic delivery views and validating the package."
        )
        stage = run.stage("D9")
        if run.spec.behavior == "deformable_animated":
            # First the character itself: one GLB with its paint, skin and every action. Sprites are a second product; a
            # sprite gate that fails must not cost the model (until 17 December the bundle shipped the bare D3 shape).
            character = self._export_character_glb(run, stage)
            if self._character_sprites(run):
                if character is not None:
                    self._measure_character(run, stage, character)
                self._deliver_sprites(run, stage)
            else:
                self._deliver_character(run, stage, character)
        else:
            source = self._latest_evidence_path(
                run,
                "D8",
                media_type="application/x-blender",
                role="surface_master",
            )
            attempt_root = self.store.run_root(run.run_id) / "D9_delivery" / f"iteration-{stage.iteration:02d}"
            d9_settings = self._stage_settings(run, "D9")
            d9_settings.update(attempt_overrides)
            artifact_id = f"{run.spec.asset_id}.d9.input.i{stage.iteration:02d}"
            artifact = self._artifact_for_path(run, source, artifact_id=artifact_id)
            request = ExternalWorkerRequest(
                job_id=f"studio.{run.run_id}.d9.i{stage.iteration:02d}",
                run_id=run.run_id,
                operation_id="blender.render_diagnostics",
                stage=AssetStage.optimization,
                inputs=[artifact],
                input_paths={artifact_id: str(source)},
                # The shadow checklist at D10 also looks from a three-quarter view.
                parameters={"render_size": d9_settings.get("render_size", 768), "render_materials": True,
                            "judge_views": str(self._stage_settings(run, "D10").get("checklist", "decide")) != "off"},
                output_directory=str(attempt_root / "blender"),
                device_policy=run.device_policy,
                gpu_safety_margin_gb=run.gpu_safety_margin_gb,
            )
            response = self._execute_worker(
                "blender", request, timeout_seconds=d9_settings.get("timeout_seconds", 900)
            )
            records = [
                (output.role, Path(output.path))
                for output in response.outputs
                if output.media_type.startswith("image/")
            ]
            board = _image_board([item for item in records
                                  if item[0] not in ("source_quarter", "source_bottom", "source_top")],
                                 attempt_root / "delivery_board.png", columns=4)
            for role, path in records:
                if role in ("source_front", "source_quarter", "source_back", "source_right", "source_top",
                            "source_bottom"):
                    self.store.evidence(
                        run, "D9", path, evidence_id=f"d9-i{stage.iteration:02d}-{role.replace('_', '-')}",
                        label=f"Delivery {role.split('_')[1]} view", media_type="image/png",
                        metrics={"iteration": stage.iteration, "selectable": False, "role": f"judge_view_{role.split('_')[1]}"},
                    )
            board_item = self.store.evidence(
                run,
                "D9",
                board,
                evidence_id=f"d9-i{stage.iteration:02d}-delivery-board",
                label="Painted multi-view delivery board",
                media_type="image/png",
                metrics={
                    **response.diagnostics,
                    "iteration": stage.iteration,
                    "selectable": False,
                    "role": "delivery_board",
                },
            )
            candidate_glb_item = None
            if run.spec.behavior == "static":
                import numpy as np
                import trimesh

                candidate_glb = attempt_root / "candidate.glb"
                export_script = resource_root() / "adapters" / "export_runtime_glb.py"
                exported = self._run_script(
                    [str(self._configured_blender()), "--background", str(source), "--python-exit-code", "1",
                     "--python", str(export_script), "--", "--output", str(candidate_glb)],
                    timeout=900,
                )
                if exported.returncode != 0 or not candidate_glb.is_file():
                    raise RuntimeError(f"D9 GLB export failed: {(exported.stdout + exported.stderr)[-3000:]}")
                scene = trimesh.load(candidate_glb, force="scene")
                meshes = [mesh for mesh in scene.geometry.values() if len(mesh.vertices) and len(mesh.faces)]
                if not meshes or any(not np.isfinite(mesh.vertices).all() for mesh in meshes):
                    raise RuntimeError("D9 GLB reimport has no finite mesh geometry")
                # Output budget: what the brief's intended use can reasonably ship. The crate in the 25 Nov field
                # test came out at 357k triangles and ~60 MB, which is fine for a render and not for a game.
                delivered_triangles = int(sum(len(mesh.faces) for mesh in meshes))
                delivered_bytes = candidate_glb.stat().st_size
                budget = budget_report(
                    run.budgets, run.intended_use, triangles=delivered_triangles, glb_bytes=delivered_bytes
                )
                candidate_glb_item = self.store.evidence(
                    run, "D9", candidate_glb, evidence_id=f"d9-i{stage.iteration:02d}-candidate-glb",
                    label="Unapproved static GLB candidate", media_type="model/gltf-binary",
                    metrics={"iteration": stage.iteration, "selectable": False, "role": "candidate_runtime_glb",
                             "mesh_count": len(meshes), "reimported": True,
                             "triangles": delivered_triangles, "glb_bytes": delivered_bytes, **budget},
                )
                if not budget["within_budget"]:
                    self.store.event(run, "budget_exceeded", {"stage_id": "D9", "problems": budget["budget_problems"]})
            manifest_path = attempt_root / "delivery_manifest.json"
            _write_json(
                manifest_path,
                {
                    "schema_version": 1,
                    "asset_id": run.spec.asset_id,
                    "asset_kind": run.spec.asset_kind,
                    "behavior": run.spec.behavior,
                    "source_master": str(source),
                    "source_master_sha256": sha256_file(source),
                    "candidate_glb": str(candidate_glb) if candidate_glb_item else None,
                    "candidate_glb_sha256": candidate_glb_item.sha256 if candidate_glb_item else None,
                    "delivery_board": str(board),
                    "delivery_board_sha256": board_item.sha256,
                    "automatic_gate_passed": bool(records),
                    "human_approval_required": True,
                    "human_approved": False,
                },
            )
            self.store.evidence(
                run,
                "D9",
                manifest_path,
                evidence_id=f"d9-i{stage.iteration:02d}-manifest",
                label="Hash-bound generic delivery manifest",
                media_type="application/json",
                metrics={"iteration": stage.iteration, "selectable": False, "role": "delivery_manifest"},
            )
            stage.metrics = {**response.diagnostics, "automatic_gate_passed": bool(records)}
        stage.progress = 1
        stage.finished_at = utc_now()
        if stage.metrics.get("automatic_gate_passed") is not True:
            raise RuntimeError("D9 delivery package failed its automatic gate")
        stage.state = "approved"
        stage.message = "Delivery renders, hashes, framing, and package contract passed automatic gates."
        self.store.event(run, "automatic_gate_passed", {"stage_id": "D9", "metrics": stage.metrics})

    @staticmethod
    def _budgeted_voxel_faces(run: StudioRun, configured: int) -> int:
        """The face target after a voxel remesh, kept inside the run's triangle budget.

        D9 only measured the budget, so a game asset arrived at three times it. The remesh yields quads and the
        collapse triangulates them, so a budget of N triangles is a target of N // 2 faces.
        """
        limit = effective_output_budget(run.budgets, run.intended_use)["max_triangles"]
        return bounded_voxel_faces(configured, int(limit or 0) // 2)

    def _judge_delivery(
        self, run: StudioRun, final_item, delivery_board: Path, glb: Path, mode: str,
    ) -> tuple[StudioQwenReview | None, dict[str, Any], "_Measured"]:
        """The delivered asset's verdict. ``decide`` (default): measured checks plus narrow visual questions decide
        (``asset_judge``). ``shadow``: the broad review decides, measured failures overrule it, the questions are only
        recorded. ``off``: broad review with the measured veto. The broad question alone rejected every clean stool on
        qwen3.5:9b and approved three of 17 broken ones; the checklist approved none of them (judge-bench)."""
        stage = run.stage("D10")
        folder = self.store.run_root(run.run_id) / "D10_runtime" / f"iteration-{stage.iteration:02d}"
        folder.mkdir(parents=True, exist_ok=True)
        # The final asset must meet the brief even where the concept did not.
        measured = self._measure_stage(run, "D10", glb, folder, ignore_concept_failures=False)
        visual = self._visual_delivery_checks(run) if mode != "off" else []
        # With every requirement judged on its own, measurements decide even when no keyword question is left to ask.
        by_row = mode == "decide" and self._checklist_decides(run, self._qwen_factory(run))
        if visual or (by_row and measured.results):
            self._verify(run, "D10", {item.check.id: item.result for item in visual})
            report = judge_verdict([*measured.results, *visual])
            _write_json(folder / "judge.json", {
                "mode": mode, "verdict": report.verdict, "results": [item.model_dump(mode="json") for item in report.results],
            })
            self.store.evidence(
                run, "D10", folder / "judge.json", evidence_id=f"d10-i{stage.iteration:02d}-checklist",
                label=f"Checklist judge ({mode})", media_type="application/json",
                metrics={"selectable": False, "role": "checklist", "verdict": report.verdict},
            )
        if mode == "decide" and (visual or by_row) and measured.results:
            failed = [f"{item.check.description}: {item.detail[:200]}" for item in report.results if item.result != "pass"]
            passed = sum(item.result == "pass" for item in report.results)
            return StudioQwenReview(
                review_id=f"d10.checklist.iteration-{stage.iteration:02d}",
                stage_id="D10",
                iteration=stage.iteration,
                summary=f"Checklist {report.verdict}: {passed} of {len(report.results)} checks passed."
                + (" " + "; ".join(failed)[:600] if failed else ""),
                issues=failed[:6],
                candidate_ranking=[final_item.evidence_id],
                recommended_evidence_id=final_item.evidence_id,
                recommended_changes=[],
                confidence=report.confidence,
                hard_requirements_satisfied=report.verdict == "pass",
                request_human_review=report.verdict != "pass",
            ), measured.metrics, measured
        review = self._delivery_review(run, final_item, delivery_board)
        if measured.failures:
            review = review.model_copy(update={
                "hard_requirements_satisfied": False,
                "summary": ("Measured checks failed: " + "; ".join(measured.failures))[:900],
                "issues": [*measured.failures, *review.issues][:6],
            })
        return review, measured.metrics, measured

    def _visual_delivery_checks(self, run: StudioRun) -> list:
        """The narrow visual questions about the delivered asset, or [] when no judge can answer them."""
        qwen = self._qwen_factory(run)
        if not callable(getattr(qwen, "visual_checks", None)):
            return []
        views = {}
        for name, role in (("front", "judge_view_front"), ("quarter", "judge_view_quarter")):
            try:
                views[name] = self._latest_evidence_path(run, "D9", role=role)
            except RuntimeError:
                pass
        try:
            views["concept"] = self._selected_evidence_path(run, "D1")
        except RuntimeError:
            pass
        checks = [item for item in build_checklist(run.spec.description, features=run.spec.locked_features,
                                                   materials=run.spec.materials) if item.kind == "visual"]
        if self._checklist_decides(run, qwen):
            # Each part, color and material the user asked for is judged by itself; these keyword questions duplicate
            # them, and asking "same parts?" again can only disagree with the row that names the part.
            checks = [item for item in checks if item.id not in {"material", "palette", "texture", "concept_parts"}]
        self._progress(run, "D10", 0.8, "The reviewer is answering the brief's visual checks.")
        try:
            with trace.span("judge", "visual_checks"):
                results = list(qwen.visual_checks(checks, views))
        except Exception as exc:  # unanswered is unknown, never a pass
            return [CheckResult(check=item, result="unknown", detail=f"the reviewer did not answer: {exc}"[:300],
                                confidence=0.0) for item in checks]
        return self._second_look(run, qwen, results, views)

    def _second_look(self, run: StudioRun, qwen: Any, results: list, views: dict[str, Path]) -> list:
        """An unsure answer gets one closer look before it counts as unknown (docs/plan.md §2.6): the renders cropped
        to the asset so it fills the picture. Replayed on the 31 unsure answers of the 27 November final verdicts,
        the closer views settled 18 (17 pass, 1 fail); the rest stay unknown and follow the autonomy setting."""
        unsure = [item for item in results if item.result == "unknown" and item.check.kind == "visual"
                  and not item.detail.startswith(("missing views", "the reviewer did not answer"))]
        if not unsure:
            return results
        folder = self.store.run_root(run.run_id) / "D10_runtime" / f"iteration-{run.stage('D10').iteration:02d}" / "second_look"
        closer = {name: (path if name == "concept" else crop_to_subject(path, folder / f"{name}_close.png"))
                  for name, path in views.items()}
        try:
            with trace.span("judge", "second_look"):
                again = {item.check.id: item for item in qwen.visual_checks([item.check for item in unsure], closer)}
        except Exception:
            return results
        settled = []
        for item in results:
            second = again.get(item.check.id) if item in unsure else None
            if second is not None and second.result != "unknown":
                item = second.model_copy(update={"detail": f"second look, closer views: {second.detail}"[:600]})
            settled.append(item)
        return settled

    def _delivery_review(self, run: StudioRun, final_item, delivery_board: Path) -> StudioQwenReview:
        """Ask the reviewer to look at what is about to ship. A review that cannot run is recorded as unavailable, so
        the autonomy policy never mistakes silence for approval."""
        stage = run.stage("D10")
        try:
            concept = self._selected_evidence_path(run, "D1")
        except RuntimeError:
            concept = None
        self._progress(run, "D10", 0.8, "The reviewer is comparing the delivered asset with the approved concept.")
        metrics = {
            key: value for key, value in run.stage("D9").metrics.items()
            if isinstance(value, (bool, int, float, str))
        }
        spec = run.spec
        if run.stage("D0").metrics.get("equipment") == "apart":
            # The run's spec is the body; the user asked for the whole character, which D0's own file still says.
            spec = self._full_assembly_spec(run)
            metrics["concept_shows_body_only"] = True
            metrics["note"] = ("The approved concept shows the body only: the weapons and shields were made on their own "
                               "and joined at delivery. Their presence is wanted, not a change from the concept.")
        try:
            return self._qwen_factory(run).review_delivery(spec, run.stage("D10"), concept, delivery_board, metrics)
        except Exception as exc:
            return StudioQwenReview(
                review_id=f"d10.qwen.unavailable-{stage.iteration:02d}",
                stage_id="D10",
                iteration=stage.iteration,
                summary="The delivery assembled and passed its checks, but the reviewer did not complete.",
                issues=[f"Qwen critic error: {type(exc).__name__}: {exc}"],
                candidate_ranking=[final_item.evidence_id],
                recommended_evidence_id=None,
                recommended_changes=["Look at the delivery board yourself before approving."],
                confidence=0.0,
                hard_requirements_satisfied=False,
                request_human_review=True,
            )

    def _character_review_images(self, run: StudioRun, candidate_hash: str) -> tuple[Path, dict[str, Path]]:
        """Only the board and views rendered from this character can show its final texture and attached props."""
        stage = run.stage("D9")

        def checked(role: str) -> Path:
            item = next((entry for entry in reversed(stage.evidence)
                         if entry.metrics.get("role") == role and entry.metrics.get("iteration") == stage.iteration), None)
            if item is None or item.metrics.get("source_glb_sha256") != candidate_hash:
                raise RuntimeError(f"Missing {role} for this character. Rebuild D9.")
            try:
                path = self._evidence_path(run, item)
                if sha256_file(path) != item.sha256:
                    raise RuntimeError(f"Character {role} changed. Rebuild D9.")
            except OSError as exc:
                raise RuntimeError(f"Cannot read {role} for this character. Rebuild D9.") from exc
            return path

        return checked("delivery_board"), {
            "side" if name == "right" else name: checked(f"judge_view_{name}")
            for name in ("front", "quarter", "right", "back")
        }

    def _run_d10(self, run: StudioRun) -> None:
        if run.spec is None:
            raise RuntimeError("D10 requires the compiled asset specification")
        self._begin(run, "D10", "Collecting runtime-review evidence and final approval records.")
        stage = run.stage("D10")
        character_views = None
        candidate_hash = ""
        glb_character = run.spec.behavior == "deformable_animated" and not self._character_sprites(run)
        if not glb_character:
            delivery_board = self._latest_evidence_path(run, "D9", role="delivery_board")
        runtime_link: Path | None = None
        if run.spec.behavior == "deformable_animated" and not glb_character:
            chain = self._run_motion_chain(run, stop_after="unity_smoke_bundle")
            runtime_link = chain / "unity_smoke_bundle" / "review.html"
            runtime_manifest = chain / "unity_smoke_bundle" / "bundle_manifest.json"
            if not runtime_link.is_file() or not runtime_manifest.is_file():
                raise RuntimeError("D10 standalone Unity/browser bundle is incomplete")
            character = next((item for item in reversed(run.stage("D9").evidence)
                              if item.metrics.get("role") == "candidate_runtime_glb"), None)
            if character is not None:
                path = self.store.artifact_path(run.run_id, character.relative_path)
                if sha256_file(path) != character.sha256:
                    raise RuntimeError("D9 character GLB no longer matches its recorded evidence")
                self._require_character_measurement(run, character.sha256)
                self.store.evidence(
                    run, "D10", path, evidence_id=f"d10-i{stage.iteration:02d}-runtime-glb",
                    label="Painted, rigged and animated character", media_type="model/gltf-binary",
                    metrics={**{k: v for k, v in character.metrics.items() if k not in ("role", "iteration")},
                             "iteration": stage.iteration, "selectable": False, "role": "final_runtime_glb"},
                )
        else:
            output = self.store.run_root(run.run_id) / "D10_runtime"
            output.mkdir(parents=True, exist_ok=True)
            runtime_manifest = output / "runtime_manifest.json"
            delivery_manifest = self._latest_evidence_path(run, "D9", role="delivery_manifest")
            manifest_evidence = next(item for item in reversed(run.stage("D9").evidence)
                                     if item.metrics.get("role") == "delivery_manifest")
            if sha256_file(delivery_manifest) != manifest_evidence.sha256:
                raise RuntimeError("D9 delivery manifest no longer matches its recorded evidence")
            delivery_data = json.loads(delivery_manifest.read_text(encoding="utf-8"))
            if run.spec.behavior in {"static", "deformable_animated"}:
                if not delivery_data.get("candidate_glb_sha256"):
                    raise RuntimeError("D9 has no GLB candidate; roll back to D9 to rebuild delivery evidence")
                candidate = self._latest_evidence_path(run, "D9", role="candidate_runtime_glb")
                candidate_evidence = next(item for item in reversed(run.stage("D9").evidence)
                                          if item.metrics.get("role") == "candidate_runtime_glb")
                candidate_hash = sha256_file(candidate)
                if candidate_hash != candidate_evidence.sha256 or candidate_hash != delivery_data["candidate_glb_sha256"]:
                    raise RuntimeError("D9 GLB candidate no longer matches the delivery manifest hash")
                character = run.spec.behavior == "deformable_animated"
                if character:
                    self._require_character_measurement(run, candidate_hash)
                    delivery_board, character_views = self._character_review_images(run, candidate_hash)
                self.store.evidence(
                    run, "D10", candidate, evidence_id=f"d10-i{stage.iteration:02d}-runtime-glb",
                    label="Painted, rigged and animated character" if character else "Static GLB candidate",
                    media_type="model/gltf-binary",
                    metrics={**({k: v for k, v in candidate_evidence.metrics.items() if k not in ("role", "iteration")} if character else {}),
                             "iteration": stage.iteration, "selectable": False, "role": "final_runtime_glb"},
                )
                if not character:
                    self._capture_delivery_observations(run, candidate)
            _write_json(
                runtime_manifest,
                {
                    "schema_version": 1,
                    "asset_id": run.spec.asset_id,
                    "asset_kind": run.spec.asset_kind,
                    "behavior": run.spec.behavior,
                    "delivery_manifest": str(delivery_manifest),
                    "delivery_manifest_sha256": sha256_file(delivery_manifest),
                    "candidate_glb": delivery_data.get("candidate_glb"),
                    "candidate_glb_sha256": delivery_data.get("candidate_glb_sha256"),
                    "runtime_profile": "standalone_generic_asset_review_v1",
                    "automatic_gate_passed": True,
                    "human_approval_required": True,
                    "human_approved": False,
                },
            )
        final_item = self.store.evidence(
            run,
            "D10",
            delivery_board,
            evidence_id=f"d10-i{stage.iteration:02d}-final-board",
            label="Final runtime-scale asset evidence",
            media_type="image/png",
            metrics={
                "iteration": stage.iteration,
                "selectable": True,
                "role": "final_runtime_board",
            },
        )
        self.store.evidence(
            run,
            "D10",
            runtime_manifest,
            evidence_id=f"d10-i{stage.iteration:02d}-runtime-manifest",
            label="Runtime review manifest",
            media_type="application/json",
            metrics={"iteration": stage.iteration, "selectable": False, "role": "runtime_manifest"},
        )
        if runtime_link is not None:
            self.store.evidence(
                run,
                "D10",
                runtime_link,
                evidence_id=f"d10-i{stage.iteration:02d}-browser-review",
                label="Interactive standalone motion review",
                media_type="text/html",
                metrics={"iteration": stage.iteration, "selectable": False, "role": "browser_review"},
            )
        mode = str(self._stage_settings(run, "D10").get("checklist", "decide"))
        measured_metrics: dict[str, Any] = {}
        measured = _Measured()
        review = None
        if run.spec.behavior == "static" and self.measured_gates:
            review, measured_metrics, measured = self._judge_delivery(run, final_item, delivery_board, candidate, mode)
        if review is None:
            review = self._delivery_review(run, final_item, delivery_board)
        stage = run.stage("D10")
        wanted: list = []
        if any(item.applies_to("D10") for item in run.requirements):
            folder = self._stage_folder(run, stage, "D10_runtime")
            folder.mkdir(parents=True, exist_ok=True)
            self._progress(run, "D10", 0.85, "The reviewer is checking each of your requirements on the final asset.")
            wanted = self._judge_requirements(
                run, self._qwen_factory(run), "D10", character_views or self._delivery_views(run), folder,
                known=self._known_from_checks(run, "D10", measured.results),
                facts=mesh_facts(measured.values) if measured.values is not None else (),
                values=measured.values, surface_views=character_views or self._painted_views(run),
            )
            self._record_requirements(run, "D10", wanted, folder, artifact=candidate_hash)
            review = self._apply_requirements(run, review, wanted, final=True)
        stage.qwen_reviews.append(review)
        stage.metrics = {"automatic_gate_passed": True, "runtime_manifest_sha256": sha256_file(runtime_manifest),
                         **measured_metrics}
        if wanted:
            stage.metrics["requirements_failed"] = len(self._failed_requirements(run, wanted))
        stage.progress = 1
        stage.state = "awaiting_review"
        stage.finished_at = utc_now()
        stage.message = "Final runtime review evidence is ready for explicit human ship approval."
        run.state = "awaiting_review"
        if self._failed_requirements(run, wanted):
            self._propose_final_repair(run, stage)
        self.store.event(run, "human_gate_ready", {"stage_id": "D10", "iteration": stage.iteration})
