"""Persistent editable previews within a Studio workspace."""

from __future__ import annotations

import copy
import hashlib
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Literal

from pydantic import Field

from ..paths import source_revision
from ..schemas import StrictModel
from ..studio_models import StudioAssetSpec
from ..studio_store import StudioConflictError, StudioStore, _workspace_mutex
from .program import Hash, Patch, Program, Retime, SetPart, apply, compile_program, key
from .runtime import Binding, Interval, Selection, execute
from .timing import _unpack_glb

Backend = Literal["blockout", "armour", "flight", "bound"]


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Revision(StrictModel):
    parent: Hash | None
    program: Program
    patch: Patch | None
    backend: Backend
    source_revision: str | None
    builder_sha256: Hash
    glb_sha256: Hash
    report: dict
    observations: dict
    binding: Binding | None = None

    @property
    def id(self) -> str:
        data = self.model_dump(mode="json")
        if self.binding is None:
            data.pop("binding")
        return key(data)


class Head(StrictModel):
    schema_version: Literal[1] = 1
    generation: int = Field(ge=0)
    selected: Hash
    revisions: list[Hash]
    source_spec: StudioAssetSpec | None = None
    source_run: str | None = None
    source_run_revision: int | None = None


def _build(program: Program, backend: Backend):
    if backend == "armour":
        from .biped import preview
    elif backend == "flight":
        from .flight import preview
    elif backend == "blockout":
        from .blockout import preview
    else:
        raise ValueError("unknown preview backend")
    return preview(program)


def _builder_hash():
    directory = Path(__file__).parent
    files = sorted(directory.glob("*.py"))
    files += [directory.parent / "articulation" / "contracts.py", directory.parent / "schemas.py"]
    return key({p.name: digest(p.read_bytes()) for p in files})


def _observe(data: bytes) -> dict:
    """Fingerprint emitted parts using decoded buffer contents, independent of indices."""
    doc, blob = _unpack_glb(data)

    def view(index):
        item = doc["bufferViews"][index]
        start = item.get("byteOffset", 0)
        return digest(blob[start:start + item["byteLength"]])

    def values(index):
        accessor = doc["accessors"][index]
        return [view(accessor["bufferView"]), {k: v for k, v in accessor.items() if k != "bufferView"}]

    def material(index):
        item = copy.deepcopy(doc["materials"][index])
        # Kit textures are embedded, without external URIs.
        for owner in (item, item.get("pbrMetallicRoughness", {})):
            for name, texture in owner.items():
                if name.endswith("Texture") and isinstance(texture, dict):
                    tex = doc["textures"][texture["index"]]
                    image = doc["images"][tex["source"]]
                    texture["index"] = view(image["bufferView"])
                    texture["sampler"] = doc["samplers"][tex["sampler"]] if "sampler" in tex else None
        return item

    parts = {}
    names = [node["name"] for node in doc["nodes"]]
    parents = {child: names[index] for index, node in enumerate(doc["nodes"])
               for child in node.get("children", [])}
    for index, node in enumerate(doc["nodes"]):
        if "mesh" not in node:
            continue
        for primitive in doc["meshes"][node["mesh"]]["primitives"]:
            owner = primitive["extras"]["part_id"]
            part = parts.setdefault(owner, {"shape": [], "paint": []})
            part["shape"].append({
                "node": names[index], "parent": parents.get(index),
                "indices": values(primitive["indices"]),
                "attributes": {k: values(v) for k, v in primitive["attributes"].items()},
            })
            part["paint"].append(material(primitive["material"]))
    fingerprints = {part: {kind: key(value) for kind, value in fingerprints.items()}
                    for part, fingerprints in parts.items()}
    animations = {}
    for clip in doc.get("animations", []):
        channels = {}
        for channel in clip["channels"]:
            sampler = clip["samplers"][channel["sampler"]]
            target = channel["target"]
            channels[names[target["node"]] + "/" + target["path"]] = [
                values(sampler["input"]), values(sampler["output"]), sampler.get("interpolation", "LINEAR")
            ]
        animations[clip["name"]] = key(channels)
    frames = {names[i]: key([parents.get(i), node.get("translation"), node.get("rotation"),
                              node.get("scale"), node.get("matrix")])
              for i, node in enumerate(doc["nodes"])}
    owners = {names[i]: node.get("extras", {}).get("part_id", names[i])
              for i, node in enumerate(doc["nodes"])}
    skins = [key([values(s["inverseBindMatrices"]), [names[j] for j in s["joints"]]])
             for s in doc.get("skins", [])]
    return {"parts": fingerprints, "clips": animations, "frames": frames,
            "owners": owners, "skins": skins}


def _verify_scope(parent: Revision, child: Revision):
    plan = compile_program(child.program, parent.program)
    before, after = parent.observations, child.observations
    old_parts, new_parts = before["parts"], after["parts"]
    expected_ids = {part.id for part in child.program.parts}
    if set(new_parts) != expected_ids:
        raise ValueError("preview part inventory differs from intent")
    reuse = set(plan["reuse"])
    for part in old_parts.keys() & new_parts.keys():
        for kind in ("shape", "paint"):
            # New geometry may require additional material slots on the changed part.
            if kind == "paint" and f"shape/{part}" not in reuse:
                continue
            if f"{kind}/{part}" in reuse and old_parts[part][kind] != new_parts[part][kind]:
                raise ValueError(f"edit changed reusable {kind} of {part}")
    if "sequence" in reuse and before["clips"] != after["clips"]:
        raise ValueError("edit changed unrelated animation")
    if "sequence" in reuse or not before["clips"] and not after["clips"]:
        for node in before["frames"].keys() | after["frames"].keys():
            owner = before["owners"].get(node, after["owners"].get(node))
            if (f"bind/{owner}" in reuse and f"shape/{owner}" in reuse
                    and before["frames"].get(node) != after["frames"].get(node)):
                raise ValueError(f"edit moved reusable frame {node}")
    if all(name in reuse for name in plan["recipes"] if name.startswith("rig/")):
        if before["skins"] != after["skins"]:
            raise ValueError("edit changed the skin")
    if before == after:
        raise ValueError("edit did not change the delivered asset")
    for operation in child.patch.edits:
        if isinstance(operation, SetPart) and operation.op in ("shape", "paint"):
            if operation.part in old_parts and operation.part in new_parts:
                if old_parts[operation.part][operation.op] == new_parts[operation.part][operation.op]:
                    raise ValueError(f"requested {operation.op} of {operation.part} did not change")
        if isinstance(operation, Retime) and before["clips"] == after["clips"]:
            raise ValueError("requested rate did not change the clip")


class ProgramProject:
    """Immutable revision directories, with a compare-and-swap cursor in the Studio workspace."""

    def __init__(self, workspace: str | Path, project_id: str):
        if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]{0,47}", project_id):
            raise ValueError("invalid project ID")
        self.store = StudioStore(workspace)
        self.root = self.store.root / "programs" / project_id
        self.lock = _workspace_mutex(self.store.root)

    def _read_head(self) -> Head:
        return Head.model_validate_json((self.root / "head.json").read_bytes())

    def _read_manifest(self, revision_id: str) -> Revision:
        if not re.fullmatch(r"[0-9a-f]{64}", revision_id):
            raise ValueError("invalid revision ID")
        folder = self.root / "revisions" / revision_id
        revision = Revision.model_validate_json((folder / "revision.json").read_bytes())
        if revision.id != revision_id:
            raise ValueError("stored revision manifest digest mismatch")
        return revision

    def _read_revision(self, revision_id: str) -> tuple[Revision, bytes]:
        revision = self._read_manifest(revision_id)
        data = (self.root / "revisions" / revision_id / "asset.glb").read_bytes()
        if digest(data) != revision.glb_sha256:
            raise ValueError("stored revision digest mismatch")
        return revision, data

    def _write_head(self, head: Head):
        with tempfile.NamedTemporaryFile(dir=self.root, suffix=".json", delete=False) as f:
            temporary = Path(f.name)
            f.write(head.model_dump_json(indent=2).encode())
            f.flush()
            os.fsync(f.fileno())
        try:
            for attempt in range(8):
                try:
                    temporary.replace(self.root / "head.json")
                    break
                except PermissionError:
                    if attempt == 7:
                        raise
                    time.sleep(.05 * (attempt + 1))
        finally:
            temporary.unlink(missing_ok=True)

    def _write_revision(self, revision: Revision, data: bytes):
        revisions = self.root / "revisions"
        revisions.mkdir(parents=True, exist_ok=True)
        destination = revisions / revision.id
        if destination.exists():
            self._read_revision(revision.id)
            return
        # Only the cursor publishes a revision. An interrupted attempt cannot select partial files.
        folder = Path(tempfile.mkdtemp(prefix=".attempt-", dir=revisions))
        (folder / "asset.glb").write_bytes(data)
        (folder / "revision.json").write_text(revision.model_dump_json(indent=2), encoding="utf-8")
        folder.rename(destination)

    def _compile(self, program, backend, parent=None, patch=None):
        data, report = _build(program, backend)
        if report["revision"] != program.revision:
            raise ValueError("preview returned the wrong program")
        revision = Revision(parent=parent.id if parent else None, program=program, patch=patch,
                            backend=backend, source_revision=source_revision(), builder_sha256=_builder_hash(),
                            glb_sha256=digest(data), report=report, observations=_observe(data))
        if parent:
            _verify_scope(parent, revision)
        elif set(revision.observations["parts"]) != {p.id for p in program.parts}:
            raise ValueError("preview part inventory differs from intent")
        return revision, data

    def create(self, program: Program, backend: Backend, studio_run: str | None = None):
        with self.lock:
            if (self.root / "head.json").exists():
                raise FileExistsError("program project already exists")
        spec = None
        run_revision = None
        if studio_run:
            run = self.store.load(studio_run)
            spec, run_revision = run.spec, run.revision
            if spec is None or program.asset != spec.asset_id:
                raise ValueError("Studio run needs a matching compiled specification")
        revision, data = self._compile(program, backend)
        with self.lock:
            if (self.root / "head.json").exists():
                raise FileExistsError("program project already exists")
            self.root.mkdir(parents=True, exist_ok=True)
            self._write_revision(revision, data)
            self._write_head(Head(generation=0, selected=revision.id, revisions=[revision.id],
                                  source_spec=spec, source_run=studio_run, source_run_revision=run_revision))
            return self.show()

    def import_bound(self, program: Program, source: bytes, binding: Binding):
        from .timing import _read

        if binding.revision != program.revision or binding.source_sha256 != digest(source):
            raise ValueError("binding must identify the supplied program and GLB")
        doc, _ = _unpack_glb(source)
        if isinstance(binding, Interval):
            phase = next((p for p in program.phases if p.id == binding.phase), None)
            if phase is None or abs(binding.end_s - binding.start_s - phase.seconds / phase.rate) > 1e-5:
                raise ValueError("interval differs from the authored phase clock")
            _read(source, binding.clip).segment(binding.start_s, binding.end_s)
        else:
            from .timing import _item

            mesh = _item(doc["meshes"], binding.mesh)
            primitive = _item(mesh["primitives"], binding.primitive)
            owner = primitive.get("extras", {}).get("part_id") or mesh.get("extras", {}).get("part_id")
            if owner != binding.part or not any(p.id == owner for p in program.parts):
                raise ValueError("material binding needs a matching part ID")
        revision = Revision(parent=None, program=program, patch=None, backend="bound",
                            source_revision=source_revision(), builder_sha256=_builder_hash(),
                            glb_sha256=digest(source), report={"revision": program.revision, "status": "unreviewed bound import"},
                            observations={"binding": binding.model_dump(mode="json")}, binding=binding)
        with self.lock:
            if (self.root / "head.json").exists():
                raise FileExistsError("program project already exists")
            self.root.mkdir(parents=True, exist_ok=True)
            self._write_revision(revision, source)
            self._write_head(Head(generation=0, selected=revision.id, revisions=[revision.id]))
            return self.show()

    @staticmethod
    def _expect(head: Head, generation: int):
        if generation != head.generation:
            raise StudioConflictError(f"project generation changed from {generation} to {head.generation}")

    def edit(self, patch: Patch, generation: int):
        with self.lock:
            head = self._read_head()
            self._expect(head, generation)
            parent, parent_data = self._read_revision(head.selected)
        program = apply(parent.program, patch)
        if parent.backend == "bound":
            if parent.binding is None:
                raise ValueError("missing import binding")
            operation = patch.edits[0]
            supported = isinstance(operation, Retime) if isinstance(parent.binding, Interval) else isinstance(operation, SetPart) and operation.op == "paint"
            if len(patch.edits) != 1 or not supported:
                raise ValueError("bound imports support an explicit material or interval edit")
            data, report = execute(parent.program, parent.binding, parent_data, patch=patch)
            binding = type(parent.binding).model_validate(report["binding"])
            revision = Revision(parent=parent.id, program=program, patch=patch, backend="bound",
                                source_revision=source_revision(), builder_sha256=_builder_hash(),
                                glb_sha256=digest(data), report=report,
                                observations={"binding": binding.model_dump(mode="json")}, binding=binding)
        else:
            revision, data = self._compile(program, parent.backend, parent, patch)
        return self._publish(revision, data, generation)

    def _publish(self, revision, data, generation):
        with self.lock:
            head = self._read_head()
            self._expect(head, generation)
            self._write_revision(revision, data)
            revisions = list(dict.fromkeys([*head.revisions, revision.id]))
            self._write_head(head.model_copy(update={"generation": generation + 1,
                                                     "selected": revision.id, "revisions": revisions}))
            return self.show()

    def optimize_speed(self, target_m_s: float, generation: int):
        with self.lock:
            head = self._read_head()
            self._expect(head, generation)
            parent, source = self._read_revision(head.selected)
        if not isinstance(parent.binding, Interval):
            raise ValueError("speed optimization requires a bound interval and named joint")
        data, report = execute(parent.program, parent.binding, source, target_m_s=target_m_s)
        if report["status"] == "unchanged":
            with self.lock:
                self._expect(self._read_head(), generation)
                return {**self.show(), "optimization": report["receipt"]}
        program = Program.model_validate(report["program"])
        binding = Interval.model_validate(report["binding"])
        phase = next(p for p in program.phases if p.id == binding.phase)
        patch = Patch(base=parent.program.revision, edits=[Retime(op="rate", phase=phase.id, value=phase.rate)])
        revision = Revision(parent=parent.id, program=program, patch=patch, backend="bound",
                            source_revision=source_revision(), builder_sha256=_builder_hash(),
                            glb_sha256=digest(data), report=report,
                            observations={"binding": binding.model_dump(mode="json")}, binding=binding)
        return self._publish(revision, data, generation)

    def replace_prop(self, patch, donor, donor_program, part_id, generation):
        from .props import replace_prop

        with self.lock:
            head = self._read_head()
            self._expect(head, generation)
            parent, source = self._read_revision(head.selected)
        if parent.backend != "bound" or not isinstance(parent.binding, Interval):
            raise ValueError("replacement requires a bound imported body with an interval binding")
        program = apply(parent.program, patch)
        data, report = replace_prop(parent.program, patch, source, donor, donor_program, part_id)
        binding = parent.binding.model_copy(update={"revision": program.revision, "source_sha256": digest(data)})
        revision = Revision(parent=parent.id, program=program, patch=patch, backend="bound",
                            source_revision=source_revision(), builder_sha256=_builder_hash(),
                            glb_sha256=digest(data), report=report, observations={"binding": binding.model_dump(mode="json")},
                            binding=binding)
        return self._publish(revision, data, generation)

    def ask(self, request: str, generation: int):
        from .cli import _model
        from .syntax import ask

        with self.lock:
            head = self._read_head()
            self._expect(head, generation)
            current, _ = self._read_revision(head.selected)
        if current.backend == "armour":
            from .armour_design import ask_kit

            patch = ask_kit(current.program, request, *_model())
        else:
            patch = ask(current.program, request, *_model())
        return self.edit(patch, generation)

    def select(self, revision_id: str, generation: int):
        with self.lock:
            head = self._read_head()
            self._expect(head, generation)
            if revision_id not in head.revisions:
                raise ValueError("unknown project revision")
            self._read_revision(revision_id)
            self._write_head(head.model_copy(update={"generation": generation + 1, "selected": revision_id}))
            return self.show()

    def show(self):
        with self.lock:
            head = self._read_head()
            revision, _ = self._read_revision(head.selected)
            children = [r for r in head.revisions if self._read_manifest(r).parent == head.selected]
            return {**head.model_dump(mode="json"), "program": revision.program.model_dump(mode="json"),
                    "backend": revision.backend,
                    "binding": revision.binding.model_dump(mode="json") if revision.binding else None,
                    "parent": revision.parent, "children": children, "receipt": revision.report,
                    "observations": revision.observations, "glb_sha256": revision.glb_sha256,
                    "status": "unreviewed_preview"}

    def export(self, destination: Path, generation: int):
        if destination.suffix.lower() != ".glb":
            raise ValueError("choose a new GLB file")
        with self.lock:
            head = self._read_head()
            self._expect(head, generation)
            revision, data = self._read_revision(head.selected)
        with destination.open("xb") as stream:
            stream.write(data)
        return {"selected": revision.id, "glb_sha256": revision.glb_sha256}

    def artifact(self, revision_id: str):
        with self.lock:
            head = self._read_head()
            if revision_id not in head.revisions:
                raise ValueError("unknown project revision")
            return self._read_revision(revision_id)[1]

    def actions(self, revision_id: str, *, in_place: bool = False):
        from .clips import split

        with self.lock:
            head = self._read_head()
            if revision_id not in head.revisions:
                raise ValueError("unknown project revision")
            revision, data = self._read_revision(revision_id)
        root = "body" if revision.backend in ("armour", "flight") else None
        if revision.backend == "bound":
            raise ValueError("imported clips need authored phase metadata before extraction")
        return split(revision.program, data, clip=revision.program.asset, root=root, in_place=in_place)
