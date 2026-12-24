"""Step ``rights``: per-object licences for UniML3D's Objaverse takes (``docs/data-curation-plan.md`` 8.0a step 9).

For every converted UniML3D take (``converted/uniml3d-objaverse/*.npz``, or ``--converted`` pointing at another
run's, since 8.0a reuses v2's), the object id is the take's ``performer_id``. :mod:`..objaverse_rights` resolves
32-hex ids from Objaverse 1.0's metadata shards; 24-hex ids stay ``unresolved``. A take is ``excluded`` when its
object metadata, its caption or its bone names mention Mixamo (rule 1.1).

Rule 1.11 first: the step picks 3 resolved objects for the data worker to check by hand against their Sketchfab
pages and writes them to ``rights_handcheck.json`` with ``"checked": false``. Until the data worker records
``"checked": true`` and ``"matches": true``, :func:`bucket_for` keeps every UniML3D take ``research``.

Writes ``rights.json`` (object id -> record) and prints the counts by bucket.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from ...articulation.skeletons import mixamo_skeleton
from .. import objaverse_rights
from .paths import RunPaths

RUN_ROOT: Path = None  # type: ignore[assignment]
RIGHTS_PATH: Path = None  # type: ignore[assignment]
HANDCHECK_PATH: Path = None  # type: ignore[assignment]
SOURCE_ID = "uniml3d-objaverse"


def configure(paths: RunPaths) -> None:
    global RUN_ROOT, RIGHTS_PATH, HANDCHECK_PATH
    RUN_ROOT = paths.run_root
    RIGHTS_PATH = RUN_ROOT / "rights.json"
    HANDCHECK_PATH = RUN_ROOT / "rights_handcheck.json"


def _take_facts(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as data:
        return {"take_id": str(data["take_id"]), "object_id": str(data["performer_id"]),
                "caption": str(data["caption_original"]), "joints": [str(j) for j in data["joint_ids"]]}


def collect(converted: Path, *, fetch: objaverse_rights.Fetch | None = None, cache: Path) -> dict[str, Any]:
    takes = [_take_facts(path) for path in sorted(converted.glob("*.npz"))]
    ids = sorted({take["object_id"] for take in takes})
    resolved = objaverse_rights.resolve(ids, cache, **({"fetch": fetch} if fetch else {}))
    records: dict[str, Any] = {}
    for object_id in ids:
        own = [take for take in takes if take["object_id"] == object_id]
        record = dict(resolved.get(object_id, {"bucket": "unresolved", "reason": "not resolved"}))
        mixamo = [take["take_id"] for take in own if "mixamo" in take["caption"].lower()
                  or mixamo_skeleton(take["joints"])]
        if mixamo:
            record.update(bucket="excluded", reason=f"mentions Mixamo in a caption or bone name (rule 1.1): {mixamo[:3]}")
        record["takes"] = [take["take_id"] for take in own]
        records[object_id] = record
    return records


def bucket_for(object_id: str, rights: dict[str, Any], handcheck: dict[str, Any] | None) -> tuple[str, str]:
    """The bucket a UniML3D row gets: its object's, once the hand check passed; ``research`` before that."""
    record = rights.get(object_id, {"bucket": "unresolved"})
    if record["bucket"] in ("excluded",):
        return "excluded", record.get("reason", "")
    if not (handcheck and handcheck.get("checked") and handcheck.get("matches")):
        return "research", "rights not hand-checked yet (rule 1.11)"
    if record["bucket"] == "commercial":
        return "commercial", record.get("attribution", "")
    return "research", record.get("reason", record["bucket"])


def main(argv: list[str] | None = None) -> int:
    RunPaths.require(RUN_ROOT)
    parser = argparse.ArgumentParser(description="Per-object licences for UniML3D Objaverse takes (8.0a step 9).")
    parser.add_argument("--converted", help=f"folder of converted takes (default: <run>/converted/{SOURCE_ID})")
    parser.add_argument("--cache", help="metadata cache (default: <run>/sources/objaverse-metadata)")
    args = parser.parse_args(argv)
    converted = Path(args.converted) if args.converted else RUN_ROOT / "converted" / SOURCE_ID
    cache = Path(args.cache) if args.cache else RUN_ROOT / "sources" / "objaverse-metadata"
    records = collect(converted, cache=cache)
    RIGHTS_PATH.write_text(json.dumps(records, indent=1, sort_keys=True), encoding="utf-8")
    counts = Counter(record["bucket"] for record in records.values())
    if not HANDCHECK_PATH.exists():
        candidates = sorted(i for i, r in records.items() if r.get("url"))
        picks = random.Random(1729).sample(candidates, min(3, len(candidates)))
        HANDCHECK_PATH.write_text(json.dumps({
            "checked": False, "matches": None,
            "instructions": "Open each url; confirm the licence and the author shown there match this record. Then set "
                            "checked to true and matches to true or false (rule 1.11).",
            "objects": [{"object_id": i, "url": records[i]["url"], "licence": records[i].get("licence"),
                         "author": records[i].get("author"), "seen_licence": None, "seen_author": None} for i in picks],
        }, indent=1), encoding="utf-8")
    print(f"{len(records)} objects: {dict(counts)}; hand check: {HANDCHECK_PATH.name}")
    return 0
