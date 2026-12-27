"""Immutable pack build results in Forge's artifact store.

One private store holds restorable revisions. A second optional store can be shared
by trusted machines. Only finished action directories are visible to readers.
"""

from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path

from ..artifacts import ArtifactIntegrityError, ArtifactStore
from ..hashing import sha256_bytes
from ..schemas import ArtifactLineage, AssetStage
from .program import key


def local(root: Path, relative: str) -> Path:
    """Only ordinary, portable, relative paths below the requested root."""
    path = Path(relative)
    root = root.resolve()
    dest = root / path
    if (not path.parts or path.anchor or ".." in path.parts or "\\" in relative or ":" in relative
            or relative != path.as_posix() or dest.resolve() != dest or not dest.is_relative_to(root)):
        raise ValueError(f"unsafe path {relative}")
    return dest


def _hash(value: str):
    if not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("expected a revision digest")
    return value


def _read(path: Path):
    return json.loads(path.read_bytes()) if path.is_file() else None


class Library:
    """The key describes the action. The revision identifies an exact set of outputs and provenance."""

    def __init__(self, root):
        self.root = root.resolve()

    def _revision(self, identifier):
        return local(self.root, f"revisions/{_hash(identifier)}.json")

    def _action(self, request):
        return local(self.root, f"actions/{_hash(request)}")

    def save(self, files, facts, stage=AssetStage.export, request=None):
        store = ArtifactStore(self.root)
        entries = {}
        for name, data in files.items():
            local(self.root, name)
            digest = sha256_bytes(data)
            artifact = f"{stage.name}-{digest}"
            lineage = ArtifactLineage(artifact_id=artifact, artifact_sha256=digest, stage=stage.value,
                                      source_license_status="review_required")
            store.record_bytes(data, artifact_id=artifact, media_type="application/octet-stream", stage=stage, lineage=lineage)
            entries[name] = {"artifact": artifact, "sha256": digest}
        document = {"version": 1, "files": entries, "facts": facts, "request": request, "status": "needs_review"}
        identifier = key(document)
        dest = self._revision(identifier)
        if not dest.exists():
            store._atomic_write(dest, json.dumps(document, sort_keys=True, allow_nan=False).encode())
        if request:
            target = self._action(request)
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
                    ready = Path(scratch) / "ready"
                    ready.mkdir()
                    (ready / "id").write_text(identifier, encoding="ascii")
                    try:
                        ready.rename(target)
                    except OSError:
                        if not target.is_dir():
                            raise
        return identifier

    def load(self, identifier):
        doc = _read(self._revision(identifier))
        if not doc or key(doc) != identifier:
            raise ValueError(f"missing or damaged revision {identifier}")
        store = ArtifactStore(self.root)
        files = {}
        for name, record in doc["files"].items():
            local(self.root, name)
            artifact = record["artifact"]
            if not re.fullmatch("[a-z]+-[0-9a-f]{64}", artifact):
                raise ValueError("invalid cache artifact")
            try:
                data = store.read_bytes(artifact)
            except (OSError, ArtifactIntegrityError) as exc:
                raise ValueError(f"damaged artifact for {name}") from exc
            if sha256_bytes(data) != record["sha256"]:
                raise ValueError(f"wrong bytes for {name}")
            files[name] = data
        return doc, files

    def hit(self, request):
        cursor = self._action(request) / "id"
        if not cursor.is_file():
            return None
        doc, files = self.load(cursor.read_text(encoding="ascii"))
        if doc["request"] != request:
            raise ValueError("cache entry belongs to a different request")
        return files

    def available(self, request):
        return (self._action(request) / "id").is_file()

    def fetch(self, request, folder, *, complete=False):
        """Hydrate cold work or fill missing files beside byte-identical local inputs."""
        if not complete and folder.exists() and any(folder.iterdir()):
            return False
        files = self.hit(request)
        if not files:
            return False
        from .packing import _replace

        missing = {}
        for name, data in files.items():
            target = local(folder, name)
            if not target.exists():
                missing[target] = data
            elif target.read_bytes() != data:
                return False
        for target, data in missing.items():
            _replace(target, data)
        return bool(missing)

    def publish(self, request, folder, names, stage):
        if not self._action(request).exists():
            files = {name: local(folder, name).read_bytes() for name in sorted(set(filter(None, names)))}
            self.save(files, {"stage": stage.name}, stage, request)


def restore(work, identifier, out):
    """Restore review copies into a new folder without selecting a revision or changing the game."""
    doc, files = Library(work / "history").load(identifier)
    out.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        path = local(out, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return {"id": identifier, "status": "needs_review", "files": sorted(files), "facts": doc["facts"]}


def history(work, name):
    """Read manifests by logical asset name. Restoring never advances the selected output."""
    index = _read(work / "pack.json") or {}
    current = index.get("production", {})
    selected = next((current[k][name]["id"] for k in ("assets", "scenes") if name in current.get(k, {})), None)
    revisions = []
    for path in (work / "history/revisions").glob("*.json"):
        doc = _read(path)
        if not doc or key(doc) != path.stem:
            raise ValueError(f"damaged revision {path.stem}")
        facts = doc["facts"]
        if facts.get("name") == name and facts.get("namespace") == current.get("namespace"):
            revisions.append({"id": path.stem, "files": len(doc["files"]), "status": doc["status"],
                              "program": facts.get("program", {}).get("asset")})
    if not revisions:
        raise ValueError(f"no saved revisions for {name}")
    return {"name": name, "selected": selected, "revisions": sorted(revisions, key=lambda entry: entry["id"])}
