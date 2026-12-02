"""Which exact weights painted a surface: the registry that D8's lineage gate reads.

D8 refuses a surface whose checkpoint or ControlNet hash is not recorded in ``models/model-registry.json`` above
the run, so a delivered asset can always be traced to the files that made it. Studio records a file by itself only
when its SHA-256 equals the pinned value of a catalog model, whose source and licence are known and were accepted at
install. Every other file is registered by a person, under their name (``text2model-forge register-model``).

This never relaxes the gate: an unrecorded file still fails it. It only stops every fresh install from failing it.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .hashing import sha256_file
from .model_installer import CATALOG, CatalogModel, ModelFile

VERIFIED_BY_CATALOG = "sha256 equals the pinned catalog value"


def registry_path(workspace: Path) -> Path:
    return Path(workspace) / "models" / "model-registry.json"


def _load(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"schema_version": 1, "models": []}
    value = json.loads(path.read_text(encoding="utf-8"))
    value.setdefault("models", [])
    return value


def _save(path: Path, registry: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(registry, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _entry(registry: dict[str, Any], filename: str) -> dict[str, Any] | None:
    return next((item for item in registry["models"] if item.get("filename") == filename), None)


def _catalog_file(filename: str) -> tuple[CatalogModel, ModelFile] | None:
    for model in CATALOG:
        for item in model.files:
            if Path(item.destination).name == filename:
                return model, item
    return None


def _fingerprint(path: Path) -> dict[str, int]:
    status = path.stat()
    return {"installed_size": status.st_size, "installed_mtime_ns": status.st_mtime_ns}


def ensure_registered(workspace: Path, files: list[tuple[str, str]], models_root: Path) -> list[str]:
    """Record each ``(folder, filename)`` that can be vouched for; return the filenames still unrecorded.

    A person's own registration is left exactly as it is. A record Studio wrote earlier is checked again when the
    file's size or modification time has changed, and withdrawn if the file no longer matches.
    """
    path = registry_path(workspace)
    registry = _load(path)
    changed = False
    unrecorded: list[str] = []
    for folder, filename in files:
        entry = _entry(registry, filename)
        file = Path(models_root) / folder / filename
        ours = entry is not None and entry.get("verified_by") == VERIFIED_BY_CATALOG
        if entry is not None and entry.get("installed_sha256") and not ours:
            continue
        if ours and entry.get("installed_sha256") and (not file.is_file() or all(
            entry.get(key) == value for key, value in _fingerprint(file).items()
        )):
            continue
        known = _catalog_file(filename)
        digest = sha256_file(file) if known is not None and file.is_file() else None
        if known is None or digest != known[1].sha256:
            if ours:
                entry["installed_sha256"] = None
                changed = True
            unrecorded.append(filename)
            continue
        model, item = known
        record = {
            "id": model.model_id,
            "filename": filename,
            "source_url": item.url,
            "license": model.license_name,
            "license_url": model.license_url,
            "installed_path": str(file.resolve()),
            "installed_sha256": digest,
            "verified_by": VERIFIED_BY_CATALOG,
            "reviewed_utc": datetime.now(timezone.utc).isoformat(),
            **_fingerprint(file),
        }
        if entry is None:
            registry["models"].append(record)
        else:
            entry.update(record)
        changed = True
    if changed:
        _save(path, registry)
    return unrecorded


def register_by_person(workspace: Path, file: Path, reviewer: str) -> dict[str, Any]:
    """Record a model file a person vouches for: they say what it is, Studio records which bytes it was."""
    file = Path(file)
    if not file.is_file():
        raise FileNotFoundError(f"model file not found: {file}")
    if not reviewer.strip():
        raise ValueError("say who is registering the model")
    path = registry_path(workspace)
    registry = _load(path)
    entry = _entry(registry, file.name)
    if entry is None:
        entry = {"id": file.stem, "filename": file.name}
        registry["models"].append(entry)
    entry.pop("verified_by", None)
    entry.update(
        {
            "installed_path": str(file.resolve()),
            "installed_sha256": sha256_file(file),
            "reviewed_by": reviewer.strip(),
            "reviewed_utc": datetime.now(timezone.utc).isoformat(),
            **_fingerprint(file),
        }
    )
    _save(path, registry)
    return entry
