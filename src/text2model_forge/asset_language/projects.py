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
from .runtime import Binding, Interval, Region, Selection, execute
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
    bindings: list[Binding] | None = None

    @property
    def id(self) -> str:
        data = self.model_dump(mode="json")
        if self.binding is None:
            data.pop("binding")
        if self.bindings is None:
            data.pop("bindings")
        return key(data)

    def active_bindings(self):
        return self.bindings if self.bindings is not None else ([self.binding] if self.binding else [])


class Head(StrictModel):
    schema_version: Literal[1] = 1
    generation: int = Field(ge=0)
    selected: Hash
    revisions: list[Hash]
    source_spec: StudioAssetSpec | None = None
    source_run: str | None = None
    source_run_revision: int | None = None


def _build(program: Program, backend: Backend):
    program.require_unscored(backend)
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
    files = sorted(p for p in directory.iterdir() if p.suffix in {".py", ".toml", ".forge"})
    files += [directory.parent / "articulation" / "contracts.py", directory.parent / "schemas.py"]
    from .controls import PERFORMANCE
    return key({"performance": PERFORMANCE, **{p.name: digest(p.read_bytes()) for p in files}})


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

    @staticmethod
    def _validate_binding(program: Program, source: bytes, binding: Binding):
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
            instances = [n for n in doc["nodes"] if n.get("mesh") == binding.mesh]
            owner = (primitive.get("extras", {}).get("part_id") or mesh.get("extras", {}).get("part_id")
                     or (instances[0].get("extras", {}).get("part_id") if len(instances) == 1 else None))
            if isinstance(binding, Region):
                from .texture_regions import inspect

                image_hash, count = inspect(source, binding.mesh, binding.primitive)
                if image_hash != binding.image_sha256 or not any(p.id == binding.part for p in program.parts):
                    raise ValueError("texture region needs a matching part and image")
                piece = next(p for p in program.parts if p.id == binding.part)
                if set(piece.protect) - set(binding.protected):
                    raise ValueError("texture region lacks protected surface references")
                if binding.triangles is None and owner != binding.part:
                    raise ValueError("whole texture binding needs a matching part ID")
                if any(i >= count for i in [*(binding.triangles or []), *(f for faces in binding.protected.values() for f in faces)]):
                    raise ValueError("texture triangle lies outside the primitive")
            elif owner != binding.part or not any(p.id == owner for p in program.parts):
                raise ValueError("material binding needs a matching part ID")

    def import_bound(self, program: Program, source: bytes, binding: Binding | list[Binding], *, studio_run=None, discovery=None):
        from .bindings import verify_weapon_motion

        bindings = binding if isinstance(binding, list) else [binding]
        verify_weapon_motion(program, _unpack_glb(source)[0])
        if program.motion is not None or program.tracks:
            phases, duration = program.motion_phases()
            by_name = {b.phase: b for b in bindings if isinstance(b, Interval)}
            for phase in phases:
                b = by_name.get(phase.name)
                if (b is None or b.clip != program.asset
                        or abs(b.start_s - phase.start_fraction * duration) > 1e-5
                        or abs(b.end_s - phase.end_fraction * duration) > 1e-5):
                    label = "weapon motion" if program.motion else "physical track metadata"
                    raise ValueError(f"{label} requires the complete authored phase bindings")
        if not bindings:
            raise ValueError("no editable bindings were discovered")
        for item in bindings:
            self._validate_binding(program, source, item)
        intervals = [item for item in bindings if isinstance(item, Interval)]
        if len({item.phase for item in intervals}) != len(intervals):
            raise ValueError("duplicate phase binding")
        for item in intervals:
            if any(other is not item and other.clip == item.clip and min(item.end_s, other.end_s) - max(item.start_s, other.start_s) > 1e-6
                   for other in intervals):
                raise ValueError("overlapping motion bindings")
        material_keys = [(item.mesh, item.primitive) for item in bindings if isinstance(item, Selection)]
        if len(set(material_keys)) != len(material_keys):
            raise ValueError("duplicate material binding")
        spec = run_revision = None
        if studio_run:
            run = self.store.load(studio_run)
            spec, run_revision = run.spec, run.revision
            if spec is None or program.asset != spec.asset_id:
                raise ValueError("Studio run needs a matching compiled specification")
            if not any(e.sha256 == digest(source) for stage in run.stages if stage.stage_id in {"D9", "D10"} for e in stage.evidence):
                raise ValueError("GLB must be an exact delivery artifact from the Studio run")
        legacy = not isinstance(binding, list) and program.motion is None and not program.tracks
        serialized = [item.model_dump(mode="json") for item in bindings]
        revision = Revision(parent=None, program=program, patch=None, backend="bound",
                            source_revision=source_revision(), builder_sha256=_builder_hash(),
                            glb_sha256=digest(source), report={"revision": program.revision, "status": "unreviewed bound import"}
                            | ({"discovery": discovery} if discovery is not None else {}),
                            observations={"binding": serialized[0]} if legacy else {"bindings": serialized},
                            binding=bindings[0] if legacy else None, bindings=None if legacy else bindings)
        with self.lock:
            if (self.root / "head.json").exists():
                raise FileExistsError("program project already exists")
            self.root.mkdir(parents=True, exist_ok=True)
            self._write_revision(revision, source)
            self._write_head(Head(generation=0, selected=revision.id, revisions=[revision.id], source_run=studio_run,
                                  source_run_revision=run_revision, source_spec=spec))
            return self.show()

    def import_auto(self, program, source, studio_run=None):
        from .bindings import discover

        bindings, report = discover(program, source)
        return self.import_bound(program, source, bindings, studio_run=studio_run, discovery=report)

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
            patch.require_reusable_motion(parent.program)
            if parent.bindings is not None:
                revision, data = self._edit_bound(parent, parent_data, patch, program)
                return self._publish(revision, data, generation)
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

    def _edit_bound(self, parent, data, patch, expected):
        from .bindings import annotate_program, discover, refresh, verify_weapon_motion
        from .runtime import _execute_binding

        program = parent.program
        bindings = parent.active_bindings()
        receipts = []
        for operation in patch.edits:
            step = Patch(base=program.revision, edits=[operation])
            child = apply(program, step)
            if isinstance(operation, SetPart) and operation.op == "shape":
                from .props import construct_socket_donor, replace_prop

                donor = construct_socket_donor(child, data, operation.part)
                data, report = replace_prop(program, step, data, donor, child, operation.part)
                bindings = refresh([b for b in bindings if not isinstance(b, (Selection, Region)) or b.part != operation.part],
                                   child.revision, data)
                discovered, _ = discover(child, data)
                bindings.extend(b for b in discovered if isinstance(b, (Selection, Region)) and b.part == operation.part)
                receipts.append(report)
                program = child
                continue
            if isinstance(operation, Retime):
                selected = [b for b in bindings if isinstance(b, Interval) and b.phase == operation.phase]
            elif isinstance(operation, SetPart) and operation.op == "paint":
                selected = [b for b in bindings if isinstance(b, (Selection, Region)) and b.part == operation.part]
            else:
                raise ValueError("bound edit requires a material, interval or supported rigid prop binding")
            if not selected:
                raise ValueError("requested edit has no resolved binding")
            changed_interval = None
            for binding in selected:
                if isinstance(binding, Region):
                    from .texture_regions import inspect

                    binding = binding.model_copy(update={"image_sha256": inspect(data, binding.mesh, binding.primitive)[0]})
                data, report = _execute_binding(program, binding.model_copy(update={"source_sha256": digest(data)}), data, patch=step)
                receipts.append(report["receipt"])
                if isinstance(binding, Interval):
                    changed_interval = binding, Interval.model_validate(report["binding"])
            bindings = refresh(bindings, child.revision, data, changed_interval=changed_interval)
            program = child
        if program.revision != expected.revision:
            raise ValueError("sequential edit differs from the requested atomic revision")
        data = annotate_program(data, program, bindings)
        if program.motion is not None or program.tracks:
            verify_weapon_motion(program, _unpack_glb(data)[0])
        bindings = refresh(bindings, program.revision, data)
        for binding in bindings:
            self._validate_binding(program, data, binding)
        serialized = [b.model_dump(mode="json") for b in bindings]
        report = {**compile_program(program, parent.program), "status": "unreviewed_preview", "receipts": receipts}
        revision = Revision(parent=parent.id, program=program, patch=patch, backend="bound",
                            source_revision=source_revision(), builder_sha256=_builder_hash(), glb_sha256=digest(data),
                            report=report, observations={"bindings": serialized}, bindings=bindings)
        return revision, data

    def _publish(self, revision, data, generation):
        with self.lock:
            head = self._read_head()
            self._expect(head, generation)
            self._write_revision(revision, data)
            revisions = list(dict.fromkeys([*head.revisions, revision.id]))
            self._write_head(head.model_copy(update={"generation": generation + 1,
                                                     "selected": revision.id, "revisions": revisions}))
            return self.show()

    def optimize_speed(self, target_m_s: float, generation: int, phase_id: str | None = None):
        with self.lock:
            head = self._read_head()
            self._expect(head, generation)
            parent, source = self._read_revision(head.selected)
        if parent.program.tracks:
            raise ValueError("speed changes with physical tracks require a new bake")
        choices = [b for b in parent.active_bindings() if isinstance(b, Interval) and b.joint
                   and (phase_id is None or b.phase == phase_id)]
        if len(choices) != 1:
            raise ValueError("speed optimization requires a bound interval and named joint")
        previous_binding = choices[0]
        data, report = execute(parent.program, previous_binding, source, target_m_s=target_m_s)
        if report["status"] == "unchanged":
            with self.lock:
                self._expect(self._read_head(), generation)
                return {**self.show(), "optimization": report["receipt"]}
        program = Program.model_validate(report["program"])
        binding = Interval.model_validate(report["binding"])
        phase = next(p for p in program.phases if p.id == binding.phase)
        patch = Patch(base=parent.program.revision, edits=[Retime(op="rate", phase=phase.id, value=phase.rate)])
        if parent.bindings is not None:
            from .bindings import annotate_program, refresh

            bindings = refresh(parent.bindings, program.revision, data, changed_interval=(previous_binding,binding))
            data = annotate_program(data, program, bindings)
            bindings = refresh(bindings, program.revision, data)
            for resolved in bindings:
                self._validate_binding(program, data, resolved)
            revision = Revision(parent=parent.id, program=program, patch=patch, backend="bound",
                                source_revision=source_revision(), builder_sha256=_builder_hash(), glb_sha256=digest(data),
                                report=report, observations={"bindings":[b.model_dump(mode="json") for b in bindings]}, bindings=bindings)
            return self._publish(revision, data, generation)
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
        if parent.backend != "bound" or not parent.active_bindings():
            raise ValueError("replacement requires a bound imported body")
        program = apply(parent.program, patch)
        data, report = replace_prop(parent.program, patch, source, donor, donor_program, part_id)
        if parent.bindings is not None:
            from .bindings import annotate_program, discover, refresh

            bindings = refresh([b for b in parent.bindings if not isinstance(b,(Selection,Region)) or b.part != part_id], program.revision, data)
            discovered,_ = discover(program, data)
            bindings.extend(b for b in discovered if isinstance(b,(Selection,Region)) and b.part == part_id)
            data = annotate_program(data, program, bindings)
            bindings = refresh(bindings, program.revision, data)
            revision = Revision(parent=parent.id, program=program, patch=patch, backend="bound",
                                source_revision=source_revision(), builder_sha256=_builder_hash(), glb_sha256=digest(data),
                                report=report, observations={"bindings":[b.model_dump(mode="json") for b in bindings]}, bindings=bindings)
            return self._publish(revision, data, generation)
        if not isinstance(parent.binding, Interval):
            raise ValueError("legacy prop replacement requires an interval binding")
        binding = parent.binding.model_copy(update={"revision": program.revision, "source_sha256": digest(data)})
        revision = Revision(parent=parent.id, program=program, patch=patch, backend="bound",
                            source_revision=source_revision(), builder_sha256=_builder_hash(),
                            glb_sha256=digest(data), report=report, observations={"binding": binding.model_dump(mode="json")},
                            binding=binding)
        return self._publish(revision, data, generation)

    def ask(self, request: str, generation: int):
        from .cli import _model
        from .syntax import ask, exact_edit

        with self.lock:
            head = self._read_head()
            self._expect(head, generation)
            current, _ = self._read_revision(head.selected)
        exact = exact_edit(current.program, request)
        if exact is not None:
            return self.edit(exact, generation)
        clauses = re.split(r"\s*;\s*|\s+and\s+(?=(?:make|paint|rate|set|change|replace|slow|speed|track|untrack)\b)", request, flags=re.I)
        if len(clauses) > 1:
            edits = []
            program = current.program
            for clause in clauses:
                proposal = exact_edit(program, clause) or ask(program, clause, *_model())
                edits.extend(proposal.edits)
                program = apply(program, proposal)
            return self.edit(Patch(base=current.program.revision, edits=edits), generation)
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
            revision, data = self._read_revision(head.selected)
            children = [r for r in head.revisions if self._read_manifest(r).parent == head.selected]
            action_preview = None
            replaceable_parts = []
            if revision.backend == "bound":
                from .props import rigid_node

                doc, _ = _unpack_glb(data)
                if revision.bindings is not None and doc.get("skins") and not revision.program.tracks:
                    for part in revision.program.parts:
                        if part.kind == "rigid_held":
                            if revision.program.motion and part.id == revision.program.motion.part:
                                continue
                            try:
                                rigid_node(doc, part.id, part.socket)
                            except ValueError:
                                continue
                            replaceable_parts.append(part.id)
                intervals = [b for b in revision.active_bindings() if isinstance(b, Interval)]
                if (revision.program.phases and {b.phase for b in intervals} == {p.id for p in revision.program.phases}
                        and len({b.clip for b in intervals}) == 1 and len({b.joint for b in intervals}) == 1):
                    phases, _ = revision.program.motion_phases()
                    animation = next((a for a in doc.get("animations", []) if a.get("name") == intervals[0].clip), {})
                    if animation.get("extras", {}).get("motion_phases") == [p.model_dump(mode="json") for p in phases]:
                        action_preview = {"clip": intervals[0].clip, "root": intervals[0].joint}
            return {**head.model_dump(mode="json"), "program": revision.program.model_dump(mode="json"),
                    "backend": revision.backend,
                    "binding": revision.binding.model_dump(mode="json") if revision.binding else None,
                    "bindings": [b.model_dump(mode="json") for b in revision.active_bindings()],
                    "parent": revision.parent, "children": children, "receipt": revision.report,
                    "observations": revision.observations, "glb_sha256": revision.glb_sha256,
                    "action_preview": action_preview,
                    "replaceable_parts": replaceable_parts,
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
        clip = revision.program.asset
        horizontal_axes = "xz"
        if revision.backend == "bound":
            import numpy as np

            from .rig_import import _world_matrices

            intervals = [b for b in revision.active_bindings() if isinstance(b, Interval)]
            if (not intervals or {b.phase for b in intervals} != {p.id for p in revision.program.phases}
                    or len({b.clip for b in intervals}) != 1 or len({b.joint for b in intervals}) != 1):
                raise ValueError("imported clips need complete authored phase bindings before extraction")
            clip, root = intervals[0].clip, intervals[0].joint
            if root:
                doc, _ = _unpack_glb(data)
                parents, world = _world_matrices(doc["nodes"])
                matches = [i for i, n in enumerate(doc["nodes"]) if n.get("name") == root]
                if len(matches) != 1:
                    raise ValueError("root needs a unique node")
                node = matches[0]
                if node in parents:
                    # Translation keys use the parent's local axes. Only normalize
                    # travel when its vertical axis is unambiguous in glTF space.
                    vertical = world[parents[node]][1, :3]
                    vertical /= np.linalg.norm(vertical)
                    if np.allclose(abs(vertical), [0, 0, 1], atol=1e-5):
                        horizontal_axes = "xy"
                    elif not np.allclose(abs(vertical), [0, 1, 0], atol=1e-5):
                        raise ValueError("unsupported root translation basis")
        return split(revision.program, data, clip=clip, root=root, horizontal_axes=horizontal_axes, in_place=in_place)
