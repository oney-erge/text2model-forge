"""Per-object licences for Objaverse 1.0 items (``docs/data-curation-plan.md`` 8.0a step 9; survey: per item).

Objaverse 1.0 objects are Sketchfab models with 32-hex ids. Their licences live in the dataset's metadata
shards on Hugging Face (``allenai/objaverse``): ``object-paths.json.gz`` maps an id to its shard, and
``metadata/<shard>.json.gz`` holds each object's ``license``, ``name``, ``user`` and ``viewerUrl``. Only
the shards a query needs are downloaded, once, into a cache folder.

Buckets: ``cc0`` and ``by`` are ``commercial`` (with an attribution line); ``by-sa`` is ``research`` until the
owner decides whether share-alike reaches trained weights; non-commercial, no-derivatives, editorial and
anything unknown are ``research``. An object whose name, tags or description mention Mixamo is ``excluded``
(rule 1.1). Ids that are not 32-hex (UniML3D's 24-hex ids) are ``unresolved``: never guess them.
"""
from __future__ import annotations

import gzip
import json
import re
import urllib.request
from pathlib import Path
from typing import Callable

BASE = "https://huggingface.co/datasets/allenai/objaverse/resolve/main"
COMMERCIAL = {"cc0", "by"}
LICENCE_NAMES = {"by": "CC BY 4.0", "by-sa": "CC BY-SA 4.0", "by-nd": "CC BY-ND 4.0", "by-nc": "CC BY-NC 4.0",
                 "by-nc-sa": "CC BY-NC-SA 4.0", "by-nc-nd": "CC BY-NC-ND 4.0", "cc0": "CC0 1.0"}
_HEX32 = re.compile(r"^[0-9a-f]{32}$")

Fetch = Callable[[str], bytes]


def _fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "dataset-survey-script/1.0"})
    with urllib.request.urlopen(request, timeout=300) as response:
        return response.read()


def _cached(cache: Path, name: str, fetch: Fetch) -> dict:
    path = cache / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(fetch(f"{BASE}/{name}"))
    return json.loads(gzip.decompress(path.read_bytes()))


def bucket(meta: dict) -> tuple[str, str]:
    """(bucket, reason) for one object's metadata."""
    text = " ".join([str(meta.get("name", "")), str(meta.get("description", "")),
                     " ".join(str(t.get("name", t) if isinstance(t, dict) else t) for t in meta.get("tags", []) or [])]).lower()
    if "mixamo" in text:
        return "excluded", "mentions Mixamo (rule 1.1)"
    licence = str(meta.get("license") or "").lower()
    if licence in COMMERCIAL:
        return "commercial", LICENCE_NAMES[licence]
    if licence == "by-sa":
        return "research", "CC BY-SA 4.0: share-alike, owner decision pending"
    return "research", LICENCE_NAMES.get(licence, licence or "no licence recorded")


def resolve(ids: list[str], cache: Path | str, *, fetch: Fetch = _fetch) -> dict[str, dict]:
    """Licence records for Objaverse ids: bucket, licence, attribution, url; ``unresolved`` when not found."""
    cache = Path(cache)
    out: dict[str, dict] = {}
    wanted = [i for i in ids if _HEX32.match(i)]
    for other in set(ids) - set(wanted):
        out[other] = {"bucket": "unresolved", "reason": "not a 32-hex Objaverse 1.0 id; the join is not documented"}
    if not wanted:
        return out
    paths = _cached(cache, "object-paths.json.gz", fetch)
    by_shard: dict[str, list[str]] = {}
    for uid in wanted:
        location = paths.get(uid)
        if not location:
            out[uid] = {"bucket": "unresolved", "reason": "id not in Objaverse 1.0"}
            continue
        by_shard.setdefault(location.split("/")[1], []).append(uid)
    for shard, uids in sorted(by_shard.items()):
        metadata = _cached(cache, f"metadata/{shard}.json.gz", fetch)
        for uid in uids:
            meta = metadata.get(uid)
            if meta is None:
                out[uid] = {"bucket": "unresolved", "reason": f"id missing from metadata shard {shard}"}
                continue
            kind, reason = bucket(meta)
            user = (meta.get("user") or {}).get("username") or (meta.get("user") or {}).get("displayName") or "unknown"
            url = meta.get("viewerUrl") or f"https://sketchfab.com/3d-models/{uid}"
            out[uid] = {"bucket": kind, "reason": reason, "licence": str(meta.get("license") or ""),
                        "name": meta.get("name", ""), "author": user, "url": url,
                        "attribution": f'"{meta.get("name", uid)}" by {user} ({url}), {reason}' if kind == "commercial" else ""}
    return out
