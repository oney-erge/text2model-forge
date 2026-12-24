"""The combined coverage report over several datasets (learn/curation/coverage.combined)."""
from __future__ import annotations

import json
from pathlib import Path

from text2model_forge.learn.curation import coverage as C


def _dataset(root: Path, name: str, rows: list[dict], status: str | None) -> Path:
    folder = root / name
    folder.mkdir()
    (folder / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    if status:
        (folder / "status.json").write_text(json.dumps({"status": status}), encoding="utf-8")
    return folder


def test_one_report_over_several_datasets_counts_synthetic_rows_props_personas_and_reference_clips(tmp_path: Path) -> None:
    real = [{"family": "humanoid", "action": "walk_forward", "group_id": f"g{k}", "source_id": "cmu",
             "text": {"persona_captions": ["An ogre lumbers forward."]}} for k in range(3)]
    synthetic = [{"family": "bird", "action": "turn", "group_id": f"r{k}", "source_id": "d6-v3",
                  "flags": {"synthetic": True}, "props": [], "lineage": {"reference": f"bird:{'Walk' if k else 'Idle'}"}}
                 for k in range(2)]
    held = [{"family": "humanoid", "action": "idle", "group_id": "h", "source_id": "d6-v3", "flags": {"synthetic": True},
             "props": [{"category": "sword", "hand": "r"}], "lineage": {"reference": "human:Idle_Sword"}}]
    out = tmp_path / "report"
    result = C.combined([_dataset(tmp_path, "a", real, "ready_for_owner_review"),
                         _dataset(tmp_path, "b", synthetic + held, None)], out)
    assert [d["rows"] for d in result["datasets"]] == [3, 3]
    assert [d["status"] for d in result["datasets"]] == ["ready_for_owner_review", "no status"]
    cells = {(c["family"], c["action"]): c for c in result["cells"]}
    turn = cells[("bird", "turn")]
    assert (turn["windows"], turn["synthetic"], turn["real"], turn["reference_clips"]) == (2, 2, 0, 2)
    assert cells[("humanoid", "walk_forward")]["synthetic"] == 0
    assert result["props"] == {"sword": 1} and result["personas"] == {"ogre": 3}
    page = (out / "index.html").read_text(encoding="utf-8")
    assert "bird" in page and "sword" in page and (out / "coverage.png").exists()
