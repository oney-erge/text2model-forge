"""Check this dataset against its own index: every file present and unchanged, and the counts in summary.json.

    python verify.py [folder]

Needs only Python. Exit code 0 when everything matches."""
import hashlib
import json
import sys
from pathlib import Path


def problems(folder: Path) -> list[str]:
    entries = [json.loads(line) for line in (folder / "index.jsonl").read_text(encoding="utf-8").splitlines() if line]
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    found = []
    for entry in entries:
        for kind in ("npz", "bvh", "glb"):
            path = folder / entry[kind]
            if not path.is_file():
                found.append(f"{entry[kind]}: missing")
            elif hashlib.sha256(path.read_bytes()).hexdigest() != entry[f"{kind}_sha256"]:
                found.append(f"{entry[kind]}: changed")
    counted = {"clips": len(entries), "source_movements": len({e["source_movement"] for e in entries}),
               "skeletons": len({e["rig_id"] for e in entries})}
    found.extend(f"{key}: index has {value}, summary says {summary[key]}" for key, value in counted.items() if summary[key] != value)
    return found


if __name__ == "__main__":
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else __file__).resolve()
    folder = folder if folder.is_dir() else folder.parent
    issues = problems(folder)
    print("\n".join(issues[:50]) if issues else "all files and counts match")
    sys.exit(1 if issues else 0)
