"""Camera and sheet lines, frame timing and packing. Blender is replaced, since these rules do not depend on it."""

import json
import math
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image, ImageDraw

from text2model_forge.asset_language import biped, emblem, spriting
from text2model_forge.asset_language.syntax import expanded_source, parse

BASE = """asset 1 squire "A squire"
part body skin - - plate #2255AA
part head skin body neck visor #8899AA
part weapon rigid_held body hand_right sword #CCDDEE
phase idle idle body 2 1 "wait"
phase go march body 3 1 "advance"
phase cut swing weapon 0.8 1 "one blow"
phase end fall body 1 1 "collapse"
"""
VIEWS = """camera 30 40 6 6 up 0.8 directions 8 outline 1
sheet idle idle 4 6 loop
sheet walk go 8 12 loop
sheet attack cut 10 20 contact 4
sheet death end 5 14
"""


def test_lines_survive_expansion_and_leave_old_revisions_alone():
    program = parse(BASE + VIEWS)
    assert program.camera.directions == 8 and program.camera.up == 0.8 and program.sheets[2].contact == 4
    assert parse(expanded_source(program)).revision == program.revision
    assert "camera" not in parse(BASE).model_dump() and "sheets" not in parse(BASE).model_dump()


@pytest.mark.parametrize(("line", "reason"), [
    ("sheet idle idle 4 6 loop", "sheets need a camera"),
    ("camera 30 40 6 6 directions 5", "directions"),
    ("camera 30 40 6 6 tilt 5", "unknown option tilt"),
    ("camera 30 40 6 6\nsheet dance dance 4 6", "existing phase"),
    ("camera 30 40 6 6\nsheet attack cut 5 6 contact 4", "a frame after it"),
    ("camera 30 40 6 6\nsheet attack cut 5 6 contact", "expected sheet"),
])
def test_wrong_lines_say_why(line, reason):
    with pytest.raises(ValueError, match=reason):
        parse(BASE + line + "\n")


def test_frames_follow_the_measured_clock():
    program = parse(BASE + VIEWS)
    _, report = biped.preview(program)
    phases = {p["phase"]: p for p in report["intervals"]}
    idle, walk, attack, death = spriting.plan(program, report)
    assert attack["times"][4] == phases["cut"]["contact_s"]
    assert all(b > a for a, b in zip(attack["times"], attack["times"][1:]))
    # One whole cycle without its repeated last frame, so the loop closes.
    march = phases["go"]
    cycle = (march["end_s"] - march["start_s"]) / march["cycles"]
    step = walk["times"][1] - walk["times"][0]
    assert walk["travel"] and math.isclose(step * 8, cycle) and walk["times"][-1] + step <= march["end_s"]
    assert not idle["travel"] and idle["times"][0] == phases["idle"]["start_s"]
    assert death["times"][-1] == phases["end"]["end_s"]
    still = parse(BASE + "camera 30 40 6 6\nsheet idle idle 4 6 contact 2\n")
    with pytest.raises(ValueError, match="strikes nothing"):
        spriting.plan(still, report)


def _dot(x, y, size=(100, 80)):
    image = Image.new("RGBA", size)
    ImageDraw.Draw(image).rectangle((x, y, x + 9, y + 19), fill=(200, 30, 30, 255))
    return image


def test_packing_crops_and_keeps_the_ground_point():
    sheet, facts = spriting.pack([_dot(30, 40), _dot(50, 30), _dot(40, 45)], (45, 64), (64, 256))
    width, height = facts["cell"]
    assert width % 4 == height % 4 == 0 and sheet.size == (width * facts["columns"], height * math.ceil(3 / facts["columns"]))
    left, top = 45 - facts["pivot"][0], 64 - facts["pivot"][1]
    second = sheet.crop((width * (1 % facts["columns"]), height * (1 // facts["columns"]), sheet.width, sheet.height))
    assert second.getpixel((round(50 - left), round(30 - top))) == (200, 30, 30, 255)
    assert facts["above_ground"] == 34
    with pytest.raises(ValueError, match="cut off"):
        spriting.pack([_dot(0, 40)], (45, 64), (256,))
    with pytest.raises(ValueError, match="do not fit"):
        spriting.pack([_dot(30, 40)] * 9, (45, 64), (32,))


FAKE = """
import json, sys
from pathlib import Path
from PIL import Image, ImageDraw
folder = Path(sys.argv[-1]); job = json.loads((folder / "job.json").read_text())
for sheet in job["sheets"]:
    for turn in job["turns"]:
        for i in range(len(sheet["times"])):
            image = Image.new("RGBA", job["size"]); w, h = job["size"]
            ImageDraw.Draw(image).rectangle((w // 2 - 20, h // 2 - 40, w // 2 + 20, h // 2 + 40), fill=(90, 90, 200, 255))
            path = folder / "frames" / sheet["name"] / turn / f"{i:03}.png"
            path.parent.mkdir(parents=True, exist_ok=True); image.save(path)
            if "swing" in sheet and i == sheet["contact"]:
                image = Image.new("RGBA", job["size"]); ImageDraw.Draw(image).rectangle((w // 2 + 40, h // 2, w // 2 + 60, h // 2 + 8), fill=(255, 220, 120, 128))
                image.save(path.with_name(path.stem + "_trail.png"))
(folder / "rendered.json").write_text(json.dumps({"blender": "test", "launch_m": {}, "tip_m": {"attack": {t: [0.1, 1.2] for t in job["turns"]}}}))
"""


@pytest.fixture
def blender(monkeypatch):
    run = subprocess.run
    monkeypatch.setattr(spriting.subprocess, "run", lambda command, **options: run([sys.executable, "-c", FAKE, command[-1]], **options))


def test_eight_directions_with_contact_and_launch_point(tmp_path, blender):
    program = parse(BASE + VIEWS)
    data, report = biped.preview(program)
    out = tmp_path / "sprites"
    assert spriting.sprites(program, data, report, out, blender="blender")["sheets"] == 32
    made = json.loads((out / "sprites.json").read_text())
    attack = [s for s in made["sheets"] if s["sheet"] == "attack"]
    assert [s["direction"] for s in attack] == list(spriting.YAW) and {s["contact"] for s in attack} == {4}
    assert attack[0]["tip_m"] == [0.1, 1.2] and "tip_m" not in made["sheets"][0] and "launch_m" not in attack[0]
    assert all((out / s["file"]).is_file() for s in made["sheets"])
    assert json.loads((out / "job.json").read_text())["turns"]["northwest"] == -135
    # A second run replaces its own output, and nobody else's.
    spriting.sprites(program, data, report, out, blender="blender")
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "keep.txt").write_text("mine")
    with pytest.raises(ValueError, match="holds other files"):
        spriting.sprites(program, data, report, tmp_path / "notes", blender="blender")


def test_a_blade_leaves_a_streak_without_an_outline(tmp_path, blender):
    program = parse(BASE + "trail #FFDC78 seconds 0.12\n" + VIEWS)
    assert parse(expanded_source(program)) == program and "trail" not in parse(BASE).model_dump()
    data, report = biped.preview(program)
    spriting.sprites(program, data, report, tmp_path / "s", blender="blender")
    job = json.loads((tmp_path / "s" / "job.json").read_text())
    assert job["trail"]["parts"] == ["weapon"] and job["trail"]["seconds"] == 0.12
    # Only the action that swings leaves one.
    assert [s["name"] for s in job["sheets"] if "swing" in s] == ["attack"]
    attack = next(s for s in json.loads((tmp_path / "s" / "sprites.json").read_text())["sheets"] if s["sheet"] == "attack")
    width, height = attack["cell"]
    with Image.open(tmp_path / "s" / attack["file"]) as sheet:
        pixels = np.asarray(sheet.convert("RGBA")).astype(int)
    yellow = (np.abs(pixels - (255, 220, 120, 128)).max(axis=2) < 6)
    shown = {row // height * attack["columns"] + column // width for row, column in zip(*np.nonzero(yellow))}
    assert shown == {4} and yellow.sum() > 10


def test_a_still_program_gives_one_picture(tmp_path, blender):
    program = parse('asset 1 bolt "A bolt"\npart emblem static - - bolt #FFCC33\ncamera 0 100 1.2 1.2 outline 2\n')
    data, report = emblem.preview(program)
    assert spriting.sprites(program, data, report, tmp_path / "s", blender="blender")["sheets"] == 1
    with Image.open(tmp_path / "s" / "sheets" / "still_south.png") as image:
        assert image.size == (120, 120)
