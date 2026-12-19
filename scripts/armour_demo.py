"""Replay the example's five edits, verify their scope and walk back through the saved parents."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from text2model_forge.asset_language.biped import preview
from text2model_forge.asset_language.program import apply, compile_program
from text2model_forge.asset_language.syntax import parse_patch, read
from text2model_forge.asset_language.timing import _unpack_glb

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/asset-language/armour"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fingerprints(data):
    """Hash decoded geometry, materials, rest transforms and clip channels independently of offsets."""
    doc, binary = _unpack_glb(data)

    def values(index):
        acc = doc["accessors"][index]
        view = doc["bufferViews"][acc["bufferView"]]
        start = view["byteOffset"]
        return digest(binary[start : start + view["byteLength"]])

    def canonical(item):
        return digest(json.dumps(item, sort_keys=True, allow_nan=False).encode())

    result = {}
    for node in doc["nodes"]:
        name = node["name"]
        # Compare actual parents by name, never by changing numeric glTF indices.
        result["frame/" + name] = canonical(
            [
                node.get("translation"),
                node.get("rotation"),
                [doc["nodes"][c]["name"] for c in node.get("children", [])],
            ]
        )
        if "mesh" not in node:
            continue
        shape = []
        for p in doc["meshes"][node["mesh"]]["primitives"]:
            mat = doc["materials"][p["material"]]
            shape.append(
                (
                    mat["name"],
                    values(p["indices"]),
                    {k: values(v) for k, v in p["attributes"].items()},
                )
            )
            result["paint/" + mat["name"]] = canonical(mat)
        result["mesh/" + name] = canonical(shape)
    for skin in doc.get("skins", []):
        result["skin/" + skin["name"]] = canonical(
            [
                values(skin["inverseBindMatrices"]),
                [doc["nodes"][j]["name"] for j in skin["joints"]],
            ]
        )
    for anim in doc.get("animations", []):
        channels = {}
        for channel in anim["channels"]:
            target = channel["target"]
            track = anim["samplers"][channel["sampler"]]
            channels[doc["nodes"][target["node"]]["name"] + "/" + target["path"]] = [
                values(track["input"]),
                values(track["output"]),
                track["interpolation"],
            ]
        result["clip/" + anim["name"]] = canonical(channels)
    return result


def save(path, data):
    with path.open("xb") as f:
        f.write(
            data
            if isinstance(data, bytes)
            else json.dumps(data, indent=2, allow_nan=False).encode()
        )


def run(folder, live=False):
    folder.mkdir(parents=True, exist_ok=False)
    source = read(EXAMPLE / "start.forge")
    requests = json.loads((EXAMPLE / "requests.json").read_text(encoding="utf-8"))
    if live:
        from text2model_forge.asset_language.armour_design import (
            RULES,
            ArmourDesign,
            ask_kit,
        )
        from text2model_forge.asset_language.cli import _model

        client, model = _model()
        draft = client.request(
            model=model,
            response_model=ArmourDesign,
            temperature=0,
            max_tokens=4096,
            messages=[
                {"role": "system", "content": RULES},
                {"role": "user", "content": source.brief},
            ],
        )
        current = draft.program(source.brief)
        save(folder / "suggested.json", draft.model_dump(mode="json"))
    else:
        current = source
    journal = []
    parent = None
    before = {}
    # Only the spikes use the additional steel edge finish.
    expected = [
        [],
        ["paint/cloth"],
        ["mesh/weapon"],
        ["clip/vanguard"],
        ["clip/vanguard"],
        ["mesh/helmet", "paint/edge"],
    ]
    for i, request in enumerate([source.brief, *requests]):
        if i:
            reference = parse_patch((EXAMPLE / f"{i}.edit").read_text(encoding="utf-8"))
            patch = ask_kit(current, request, client, model) if live else reference
            save(folder / f"{i}.patch.json", patch.model_dump(mode="json"))
            source = apply(source, reference)
            parent, current = current, apply(current, patch)
        # This is a regression test. Never repair model mistakes using the expected program.
        if current != source:
            save(folder / f"{i}.rejected.json", current.model_dump(mode="json"))
            raise ValueError(
                f"revision {i} missed the fixture. Inspect the proposal in {folder}"
            )
        data, report = preview(current)
        after = fingerprints(data)
        diff = (
            sorted(
                k for k in before.keys() | after.keys() if before.get(k) != after.get(k)
            )
            if i
            else []
        )
        if diff != expected[i]:
            raise ValueError(f"unexpected change at {i}: {diff}")
        save(folder / f"{i}.glb", data)
        save(folder / f"{i}.json", current.model_dump(mode="json"))
        save(folder / f"{i}.report.json", report)
        save(folder / f"{i}.intent.json", compile_program(current, parent))
        journal.append(
            {
                "request": request,
                "revision": current.revision,
                "parent": parent.revision if parent else None,
                "file": f"{i}.glb",
                "sha256": digest(data),
                "changed": diff,
                "fingerprints": after,
            }
        )
        before = after
    # Undo selects a saved parent. Rebuild each parent to check deterministic restoration.
    cursor = journal[-1]["revision"]
    for i in reversed(range(len(journal))):
        record = journal[i]
        old = read(folder / f"{i}.json")
        if cursor != old.revision or digest(preview(old)[0]) != record["sha256"]:
            raise ValueError("history cannot be reproduced")
        if digest((folder / record["file"]).read_bytes()) != record["sha256"]:
            raise ValueError("revision modified")
        cursor = record["parent"]
    if cursor is not None:
        raise ValueError("missing root")
    save(
        folder / "history.json",
        {
            "source": model if live else "recorded program",
            "revisions": journal,
            "reversible": True,
            "status": "unreviewed preview",
        },
    )
    return journal


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--live",
        action="store_true",
        help="repeat local model calls against the fixed expectations",
    )
    args = parser.parse_args()
    for j in run(args.out, args.live):
        print(j["file"], j["sha256"], j["changed"])
