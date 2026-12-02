"""A named, license-checked catalog of donor motion clips for D7 retargeting.

resources/adapters/retarget_humanoid_motion.py already retargets one donor animation
file onto a generated rig; this module is the addressable-by-name layer on
top of it that src/text2model_forge/settings.py's [stages.D7].donor_motion_id points at.
It does not run Blender or touch a mesh -- it only resolves an id to the
clip's local file and enforces that every catalog entry carries real
provenance before it can be selected.
"""
from __future__ import annotations

import json
import hashlib
from pathlib import Path

from pydantic import Field

from .schemas import StrictModel

# Used when [stages.D7].donor_motion_id is unset: the CC0 Universal Animation Library, unzipped into the workspace.
# The installer does not fetch it, so every animated character needs this one manual step.
DONOR_DOWNLOAD_URL = "https://quaternius.com/packs/universalanimationlibrary.html"
DONOR_FOLDER = Path("sources") / "quaternius_universal_animation_library_standard"
DEFAULT_DONOR_MOTION = DONOR_FOLDER / "Universal Animation Library[Standard]" / "Unreal-Godot" / "UAL1_Standard.glb"


def donor_install_hint(workspace_root: Path) -> str:
    return (
        f"Download the free CC0 Universal Animation Library (Standard) from {DONOR_DOWNLOAD_URL} and unzip it into "
        f"{workspace_root / DONOR_FOLDER}, so that this file exists: {workspace_root / DEFAULT_DONOR_MOTION}"
    )


class MotionClip(StrictModel):
    clip_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_.-]*$")
    display_name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    compatible_anatomy_family: str = Field(min_length=1)
    source_url: str = Field(min_length=1)
    author: str = Field(min_length=1)
    license: str = Field(min_length=1)
    license_requires_attribution: bool
    # Where the actual animation file lives once downloaded -- relative to
    # the catalog file's own directory, or absolute. Not committed to git if
    # it points inside a gitignored workspace; the catalog only records
    # provenance, never the binary itself.
    local_path: str | None = None
    # Optional for older catalog entries. Missing information is unknown, not compatible.
    sha256: str | None = Field(default=None, pattern=r"^[a-fA-F0-9]{64}$")
    action_tags: list[str] = Field(default_factory=list)
    required_equipment: list[str] = Field(default_factory=list)
    frames_per_second: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    duration_seconds: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    root_motion: str | None = None
    rest_pose: str | None = None
    attribution_text: str | None = None


class MotionLibrary(StrictModel):
    schema_version: int = Field(default=1, ge=1, le=1)
    clips: list[MotionClip] = Field(default_factory=list)


def load_motion_library(path: str | Path) -> MotionLibrary:
    target = Path(path)
    data = json.loads(target.read_text(encoding="utf-8"))
    return MotionLibrary.model_validate(data)


def find_motion_clip(library: MotionLibrary, clip_id: str) -> MotionClip | None:
    return next((clip for clip in library.clips if clip.clip_id == clip_id), None)


def search_motion_clips(
    library: MotionLibrary, *, anatomy_family: str | None = None, action: str | None = None
) -> list[MotionClip]:
    """Search catalogued metadata only; this does not establish retarget compatibility or license clearance."""
    family = anatomy_family.strip().casefold() if anatomy_family else None
    tag = action.strip().casefold() if action else None
    return [clip for clip in library.clips
            if (not family or clip.compatible_anatomy_family.casefold() == family)
            and (not tag or tag in {value.casefold() for value in clip.action_tags})]


def resolve_donor_motion_path(library: MotionLibrary, clip_id: str, *, catalog_dir: Path) -> Path:
    """Resolve a configured donor_motion_id to the clip's local animation
    file, ready to pass as --source to resources/adapters/retarget_humanoid_motion.py.

    Raises ValueError (not silently falling back) if the clip is unknown or
    has no local file recorded yet -- a stage should never guess at a
    donor motion.
    """
    clip = find_motion_clip(library, clip_id)
    if clip is None:
        raise ValueError(f"unknown donor_motion_id: {clip_id}")
    if not clip.local_path:
        raise ValueError(
            f"motion clip '{clip_id}' has no local_path recorded yet; "
            "download it and update the catalog before selecting it at D7"
        )
    local = Path(clip.local_path)
    resolved = local if local.is_absolute() else (catalog_dir / local)
    if clip.sha256 is not None and resolved.is_file():
        digest = hashlib.sha256()
        with resolved.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest().casefold() != clip.sha256.casefold():
            raise ValueError(f"motion clip '{clip_id}' does not match its recorded SHA-256")
    return resolved
