"""Camera and sheet lines, frame timing and packing. Blender is replaced, since these rules do not depend on it."""

import ast
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter

from text2model_forge.asset_language import biped, emblem, finishing, sheet_facts, sheet_making, spriting
from text2model_forge.asset_language.program import FACING
from text2model_forge.asset_language.syntax import expanded_source, parse, read
from text2model_forge.settings import resolve_settings

RENDER = Path(__file__).resolve().parents[1] / "resources/blender/render_program_sprites.py"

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


def test_a_camera_can_name_the_sides_a_game_shows():
    def camera(named):
        return parse(f"{BASE}camera 30 40 directions {named} outline 1")

    program = camera("southwest,south,north")
    assert program.camera.sides == ("south", "north", "southwest")
    assert parse(expanded_source(program)).revision == program.revision == camera("north,southwest,south").revision
    assert [camera(n).camera.sides for n in (1, 4)] == [("south",), ("south", "east", "north", "west")] and camera(8).camera.sides == tuple(FACING)
    assert list(spriting._seen(program.camera, 1, 4096)["turns"].values()) == [0, 180, -45]


@pytest.mark.parametrize(("line", "reason"), [
    ("sheet idle idle 4 6 loop", "sheets need a camera"),
    ("camera 30 40 6 6 directions 5", "directions"),
    ("camera 30 40 6 6 directions south,up", "directions"),
    ("camera 30 40 6 6 directions south,south", "each direction once"),
    ("camera 30 40 6 6 tilt 5", "unknown option tilt"),
    ("camera 30 40 6", "expected camera"),
    ("camera 30 40 up 0.8", "only then a height of its middle"),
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
    # A cycle keeps its even pace. What plays once may move its frames between the ends of each stretch, and the blow is such an end.
    assert (idle["spans"], walk["spans"], attack["spans"], death["spans"]) == ([], [], [[0, 4], [4, 9]], [[0, 4]])
    still = parse(BASE + "camera 30 40 6 6\nsheet idle idle 4 6 contact 2\n")
    with pytest.raises(ValueError, match="strikes nothing"):
        spriting.plan(still, report)


def _function(path, name):
    """One function from a Blender script, without importing bpy."""
    node = next(item for item in ast.parse(path.read_text(encoding="utf-8")).body if isinstance(item, ast.FunctionDef) and item.name == name)
    namespace = {"math": math}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


def _dot(x, y, size=(100, 80)):
    image = Image.new("RGBA", size)
    ImageDraw.Draw(image).rectangle((x, y, x + 9, y + 19), fill=(200, 30, 30, 255))
    return image


def test_frames_go_where_the_figure_moves():
    """A figure that stands, drops within a tenth of the time and lies still had one picture of the drop and nine of the rest."""
    spread = _function(RENDER, "spread")
    clock = [i / 200 for i in range(201)]
    far = [min(1.0, max(0.0, (t - 0.4) / 0.1)) for t in clock]
    even = [i / 9 for i in range(10)]
    falling = lambda moments: sum(0.4 < t < 0.5 for t in moments)  # noqa: E731
    moments, lasts = spread(even, [[0, 9]], clock, far)
    assert falling(even) == 1 and falling(moments) == 8 and (moments[0], moments[-1]) == (even[0], even[-1])
    gone = [min(1.0, max(0.0, (t - 0.4) / 0.1)) for t in moments]
    assert all(b > a for a, b in zip(moments, moments[1:])) and np.allclose(np.diff(gone), 1 / 9, atol=1e-6)
    # It stands for the first picture and lies for the last, and each of the others is over in a moment.
    assert math.isclose(sum(lasts), 1.0) and lasts[0] > 0.4 and lasts[-1] > 0.5 and max(lasts[1:-1]) < 0.012
    # The frame on which a blow lands stays where it is, and the frames before and after it are spread by themselves.
    moments, _ = spread(even, [[0, 4], [4, 9]], clock, far)
    assert moments[4] == even[4] and falling(moments[:4]) == 3 and falling(moments[5:]) == 4
    # What moves evenly keeps its pace, with half a step for the pictures at both ends. What stands still keeps it as well.
    moments, lasts = spread(even, [[0, 9]], clock, clock)
    assert np.allclose(moments, even) and np.allclose(lasts, [1 / 18, *[1 / 9] * 8, 1 / 18])
    moments, lasts = spread(even, [[0, 9]], clock, [0.0] * 201)
    assert moments == even and np.allclose(lasts, [1 / 18, *[1 / 9] * 8, 1 / 18])


def test_every_frame_says_how_long_it_is_shown():
    assert sheet_making.seconds(8, 16.0) == [0.0625] * 8
    # The frames before the blow share the time up to it, those from the blow on share the rest.
    lasts = [0.3, 0.1, 0.05, 0.05, 0.4, 0.1, 0.1, 0.1, 0.1, 0.2]
    shown = sheet_making.seconds(10, 20.0, 4, lasts)
    assert math.isclose(sum(shown), 10 / 20, abs_tol=1e-9) and math.isclose(sum(shown[:4]), 4 / 20, abs_tol=1e-9)
    assert shown[:4] == [0.12, 0.04, 0.02, 0.02] and shown[4] == pytest.approx(0.12) and shown[9] == pytest.approx(0.06)
    # Without a blow all frames share the whole length, and none is left without time.
    shown = sheet_making.seconds(4, 10.0, None, [0.0, 0.2, 0.0, 0.6])
    assert math.isclose(sum(shown), 0.4, abs_tol=1e-9) and min(shown) > 0 and shown[3] == pytest.approx(0.3, abs=1e-3)


def test_no_frame_is_shown_too_briefly_to_be_seen():
    lasts = [0.3, 0.1, 0.05, 0.05, 0.4, 0.01, 0.1, 0.1, 0.1, 0.2]
    shown = sheet_making.seconds(10, 20.0, 4, lasts, 0.034)
    assert min(shown) >= 0.0339 and math.isclose(sum(shown[:4]), 4 / 20, abs_tol=1e-9) and math.isclose(sum(shown), 10 / 20, abs_tol=1e-9)
    # The long ones give the time, and still last longest.
    assert shown[0] == max(shown[:4]) == pytest.approx(0.2 - 3 * 0.034, abs=1e-3) and shown[4] == max(shown[4:])
    # A sheet that is too fast for that gives every frame the same.
    assert sheet_making.seconds(4, 40.0, None, [0.1, 0.4, 0.1, 0.4], 0.034) == [0.025] * 4


def test_a_sheet_says_how_far_its_frames_are_apart():
    still, near, far = _dot(20, 30), _dot(22, 30), _dot(60, 30)
    # Two of ten columns change places twice. A dot that left its place altogether counts twice, for where it was and where it is.
    assert sheet_facts.steps([still, near, far], loop=False) == [0.4, 2.0] and sheet_facts.steps([still, near], loop=True) == [0.4, 0.4]
    found = sheet_facts.measured([still, near, _dot(24, 30), _dot(26, 30), far], False, 0.25)
    assert (found["largest_step"], found["largest_step_at"], found["equal_frames"]) == (5.0, 4, 1)
    # Frames that are held count as equal, also round the end of a loop. A sheet in which nothing moves is one picture.
    held = sheet_facts.measured([still, still, still, near, far, _dot(62, 30)], False, 0.25)
    assert held["steps"][:2] == [0.0, 0.0] and held["equal_frames"] == 3
    assert sheet_facts.measured([still, far, _dot(80, 30), still, still], True, 0.25)["equal_frames"] == 3
    assert sheet_facts.measured([still] * 4, True, 0.25) == {"steps": [0.0] * 4, "largest_step": 0.0, "largest_step_at": 1, "equal_frames": 4}
    assert sheet_facts.measured([still], False, 0.25) == {"steps": [], "largest_step": 0.0, "largest_step_at": 0, "equal_frames": 1}


def test_a_sheet_says_what_is_loose_and_what_is_elsewhere_for_one_frame():
    def figure(x=20, apart=0):
        """A body of 10 by 40 with a weapon of 4 by 10, which hangs `apart` pixels beside it."""
        image = Image.new("RGBA", (120, 60))
        draw = ImageDraw.Draw(image)
        draw.rectangle((x, 10, x + 9, 49), fill=(90, 90, 200, 255))
        draw.rectangle((x + 10 + apart, 20, x + 13 + apart, 29), fill=(200, 200, 200, 255))
        return image

    assert sheet_facts.loose([figure(), figure(apart=5), Image.new("RGBA", (120, 60))]) == [0.0, round(40 / 440, 4), 0.0]
    # A soft rim between the two does not join them.
    rim = figure(apart=5)
    ImageDraw.Draw(rim).rectangle((30, 20, 34, 29), fill=(0, 0, 0, 60))
    assert sheet_facts.loose([rim]) == [round(40 / 440, 4)]
    # Steady motion is no fault, however fast. One picture that does not fit between its neighbors is.
    assert max(sheet_facts.alone([figure(20), figure(30), figure(40), figure(50)], False)) < 0.02
    jerk = [figure(20), figure(20), figure(60), figure(20), figure(20)]
    assert sheet_facts.alone(jerk, False) == [0.0, 0.0, 1.0, 0.0, 0.0]
    # The ends of an action have one neighbor. A loop has no ends.
    assert sheet_facts.alone(jerk[2:], False) == [0.0] * 3 and sheet_facts.alone(jerk[2:], True) == [1.0, 0.0, 0.0]


def test_a_mask_of_paint_is_told_from_one_of_marks(tmp_path):
    """One Blender showed every figure in its own paint where its marks belong, and nothing said so."""
    solid, half = Image.new("RGBA", (40, 40), (90, 90, 200, 255)), Image.new("RGB", (40, 40), (255, 0, 0))
    solid.save(tmp_path / "sheet.png")
    ImageDraw.Draw(half).rectangle((20, 0, 39, 39), fill=(0, 0, 255))
    ImageDraw.Draw(half).line((20, 0, 20, 39), fill=(120, 0, 135))  # where two parts meet
    half.resize((20, 20)).save(tmp_path / "marks.png")
    solid.convert("RGB").point(lambda value: value // 2).resize((20, 20)).save(tmp_path / "paint.png")
    facts = {"file": "sheet.png"}
    assert sheet_facts.painted(tmp_path, {**facts, "mask": "marks.png"}) == 0.0
    assert sheet_facts.painted(tmp_path, {**facts, "mask": "paint.png"}) == 1.0


def test_what_fails_is_said_in_sentences():
    settings = resolve_settings()
    assert sheet_facts.shares([40, 20, 3, 0], 48) == {"most": 0.833, "share": [1.0, 0.5, 0.075, 0.0]}
    assert sheet_facts.shares([0, 0], 48) == {"most": 0.0, "share": [0.0, 0.0]}

    def sheet(name, turn, share, **more):
        return {"sheet": name, "direction": turn, "frames": len(share), "seen": [{"part": "weapon", "most": 0.8, "share": share}],
                "seconds": [0.05, 0.05, 0.05, 0.25, 0.05, 0.05], "steps": [0.3] * (len(share) - 1), "largest_step": 1.0, "largest_step_at": 1, "equal_frames": 1} | more

    clear = [1.0, 0.9, 0.8, 0.7, 0.9, 1.0]
    sheets = [
        sheet("attack", "south", clear), sheet("attack", "north", [1.0, 0.6, 0.05, 0.0, 0.09, 1.0]), sheet("attack", "northeast", [1.0, 0.6, 0.0, 0.0, 0.0, 1.0]),
        sheet("heavy", "south", clear, largest_step=4.5, largest_step_at=3), sheet("heavy", "north", [0.0] * 6, largest_step=3.25, largest_step_at=3),
        sheet("death", "south", clear, steps=[0.3, 0.3, 0.01, 0.0, 0.02], equal_frames=4), sheet("death", "north", clear, steps=[0.3, 0.3, 0.01, 0.0, 0.02], equal_frames=4),
    ]
    assert sheet_facts.faults(sheets, settings) == [
        "attack, north and northeast: the weapon is hidden in frames 2 to 4, for 0.35 of 0.50 seconds",
        "heavy, all directions: the figure jumps into frame 3, up to 4.5 times its usual step",
        "heavy, north: the weapon is never seen",
        "death, all directions: frames 2 to 5 are equal",
    ]
    assert sheet_facts.faults([sheet("attack", "south", clear), sheet("attack", "north", clear)], settings) == []
    torn = [sheet("walk", "south", clear, loose=[0.0, 0.05, 0.2, 0, 0, 0]), sheet("walk", "east", clear, loose=[0.0, 0, 0, 0.03, 0, 0]), sheet("walk", "west", clear, alone=[0, 0, 0, 0, 0.3, 0])]
    assert sheet_facts.faults(torn, settings) == [
        "walk, south and east: a part of the figure touches the rest of it nowhere in frames 1 to 3, up to 20 of 100 pixels",
        "walk, west: the figure is elsewhere in frame 4 only, up to 30 of 100 pixels",
    ]
    assert sheet_facts._rows([1]) == "frame 1" and sheet_facts._rows([1, 2, 5, 6, 7, 9]) == "frames 1 and 2, 5 to 7 and 9"


def test_packing_cuts_every_frame_and_keeps_the_ground_point():
    wide = _dot(30, 40)
    ImageDraw.Draw(wide).rectangle((5, 50, 90, 52), fill=(30, 200, 30, 255))
    frames = [wide, _dot(50, 30), Image.new("RGBA", (100, 80)), _dot(40, 45)]
    sheet, facts = sheet_making.pack(frames, (45, 64), (64, 256))
    assert list(sheet.size) == facts["size"] and sheet.width % 4 == sheet.height % 4 == 0 and facts["above_ground"] == 34
    taken = np.zeros((sheet.height, sheet.width), int)
    for frame, (x, y, width, height, *feet) in zip(frames, facts["cells"], strict=True):  # as pack gives them, before they are named
        taken[y:y + height, x:x + width] += 1
        left, top = round(45 - feet[0]), round(64 - feet[1])
        assert np.array_equal(sheet.crop((x, y, x + width, y + height)), frame.crop((left, top, left + width, top + height)))
        assert frame.getbbox() is None or sheet.crop((x, y, x + width, y + height)).getbbox() == (2, 2, width - 2, height - 2)
    # No cell lies on another one, and a wide frame takes no room from the narrow ones.
    assert taken.max() == 1 and taken.sum() == 90 * 24 + 2 * 14 * 24 + 16
    with pytest.raises(ValueError, match="cut off"):
        sheet_making.pack([_dot(0, 40)], (45, 64), (256,))
    with pytest.raises(ValueError, match="do not fit"):
        sheet_making.pack([_dot(30, 40)] * 9, (45, 64), (32,))


FAKE = """
import json, math, sys
from pathlib import Path
from PIL import Image, ImageDraw
folder = Path(sys.argv[-1]); job = json.loads((folder / "job.json").read_text())
(across, down), turns, frames, masks = (4, 2), list(job["turns"]), {}, {}
def view(i):
    # The size of one direction and its feet. Without a size of its own every moment here has another one.
    if job["size"]:
        (w, h), up = job["size"], job["up"] * math.cos(math.radians(job["elevation"])) * job["pixels"]
        return w, h, w / 2, h / 2 + up
    return 120 + 20 * i, 180 + 10 * i, 60 + 10 * i, 130 + 10 * i
(folder / "frames").mkdir()
def shoot(name, box, paint, w, h, *feet):
    # The last direction does not fit beside the others and has a picture of its own.
    found, together, alone = {}, Image.new("RGBA", (across * w, down * h)), Image.new("RGBA", (w, h))
    for i, turn in enumerate(turns):
        own = i == len(turns) - 1
        x, y = (0, 0) if own else (i % across * w, i // across * h)
        ImageDraw.Draw(alone if own else together).rectangle([v + (x, y)[k % 2] for k, v in enumerate(box)], fill=(*paint, 255 if "mask" in name else 128) if paint else (90, 90, 200 + i, 255))
        found[turn] = [name + "_1.tif" if own else name + "_0.tif", x, y, w, h, *feet]
    together.save(folder / "frames" / (name + "_0.tif")); alone.save(folder / "frames" / (name + "_1.tif"))
    return found
whole = job
for sheet in whole["sheets"]:
    frames[sheet["name"]] = []
    job = {**whole, **sheet.get("view", {})}
    turns = list(job["turns"])
    for i in range(len(sheet["times"])):
        name = f"{sheet['name']}_{i:03}"
        w, h, x, y = view(i)
        foot = round(y)
        pictures = [shoot(name, (w // 2 - 20, foot - 80, w // 2 + 20, foot), None, w, h, x, y)]
        if "masks" in job:
            # The upper half of the figure is marked.
            masks.setdefault(sheet["name"], []).append(shoot(name + "_mask", (w // 2 - 20, foot - 80, w // 2 + 20, foot - 40), (255, 0, 0), w, h, x, y))
        if "swing" in sheet and i == sheet["contact"]:
            pictures.append(shoot(name + "_trail", (w // 2 + 40, foot - 40, w // 2 + 60, foot - 32), (255, 220, 120), w, h, x, y))
        frames[sheet["name"]].append(pictures)
# What is measured: the figure moves faster and faster, and from behind its body covers what it holds in the second frame.
lasts = {s["name"]: [1.0 / (i + 1) for i in range(len(s["times"]))] for s in whole["sheets"] if s["spans"] and whole["moments_between"]}
seen = {s["name"]: {part: {t: [0 if t == "north" and i == 1 else 40 for i in range(len(s["times"]))] for t in {**whole, **s.get("view", {})}["turns"]} for part in whole.get("held", [])} for s in whole["sheets"]}
# And in the third frame of the walk, a part of what it holds is in its body.
sunk = {s["name"]: {part: [20 if s["name"] == "walk" and i == 2 else 1 for i in range(len(s["times"]))] for part in whole.get("held", [])} for s in whole["sheets"]} if whole.get("inside") else {}
(folder / "rendered.json").write_text(json.dumps({"blender": "test", "frames": frames, "masks": masks, "launch_m": {}, "tip_m": {"attack": {t: [0.1, 1.2] for t in whole["turns"]}}, "lasts": lasts, "seen": seen, "sunk": sunk, "seen_points": whole.get("seen_points", 0)}))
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
    assert [s["direction"] for s in attack] == list(FACING) and {s["contact"] for s in attack} == {4}
    assert attack[0]["tip_m"] == [0.1, 1.2] and "tip_m" not in made["sheets"][0] and "launch_m" not in attack[0]
    assert all((out / s["file"]).is_file() for s in made["sheets"])
    assert json.loads((out / "job.json").read_text())["turns"]["northwest"] == -135
    # Every direction comes from its own place in the large picture.
    for i, entry in enumerate(attack):
        with Image.open(out / entry["file"]) as sheet:
            left, top, x = (entry["cells"][0][name] for name in ("x", "y", "foot_x"))
            assert sheet.convert("RGBA").getpixel((left + round(x), top + 20)) == (90, 90, 200 + i, 255)
    # A second run replaces its own output, also that of a run that failed before the manifest, and nobody else's.
    (out / "sprites.json").unlink()
    spriting.sprites(program, data, report, out, blender="blender")
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "keep.txt").write_text("mine")
    with pytest.raises(ValueError, match="holds other files"):
        spriting.sprites(program, data, report, tmp_path / "notes", blender="blender")


def test_the_manifest_says_what_was_measured(tmp_path, blender):
    program = parse(BASE + VIEWS)
    data, report = biped.preview(program)
    summary = spriting.sprites(program, data, report, tmp_path / "s", blender="blender")
    job = json.loads((tmp_path / "s" / "job.json").read_text())
    assert job["held"] == ["weapon"] and job["seen_points"] > 0 and job["moments_between"] > 0 and 0 < job["inside"] < 0.1
    made = json.loads((tmp_path / "s" / "sprites.json").read_text())
    assert made["schema_version"] == spriting.SCHEMA == 4 and made["status"] == "needs_review" and summary["faults"] == made["faults"]
    for entry in made["sheets"]:
        # Whatever the pace, a sheet is as long as it was and its blow lands when it did.
        assert len(entry["seconds"]) == entry["frames"] and math.isclose(sum(entry["seconds"]), entry["frames"] / entry["fps"], abs_tol=1e-4)
        assert math.isclose(sum(entry["seconds"][:entry.get("contact", 0)]), entry.get("contact", 0) / entry["fps"], abs_tol=1e-4)
        assert len(entry["steps"]) == entry["frames"] - (not entry["loop"]) and entry["equal_frames"] >= 1
        assert entry["seen"] == [{"part": "weapon", "most": 0.833, "share": [float(entry["direction"] != "north" or i != 1) for i in range(entry["frames"])],
                                  "inside": [0.417 if entry["sheet"] == "walk" and i == 2 else 0.021 for i in range(entry["frames"])]}]
    walk, attack = (next(s for s in made["sheets"] if s["sheet"] == name) for name in ("walk", "attack"))
    # A cycle keeps its even pace. In the blow each frame is shorter than the one before, up to the contact and again after it.
    assert walk["seconds"] == sheet_making.seconds(8, 12.0) and len(set(walk["seconds"])) <= 2
    assert attack["seconds"][:4] == sorted(attack["seconds"][:4], reverse=True) and attack["seconds"][4:] == sorted(attack["seconds"][4:], reverse=True) and attack["seconds"][4] > attack["seconds"][3]
    assert "idle, north: the weapon is hidden in frame 1, for 0.17 of 0.67 seconds" in made["faults"] and any(fault.startswith("attack, north: the weapon is hidden in frame 1, for ") for fault in made["faults"])
    # A point or two of a thing lie where it is held. What is in the body from one side is in it from every side.
    assert [fault for fault in made["faults"] if "in the body" in fault] == ["walk, all directions: the weapon is in the body in frame 2, up to 42 of 100 of its points"]
    # A build is not stopped by what it finds, and a setting can turn the questions off.
    quiet = resolve_settings()
    quiet.values["sprites"] |= {"seen_points": 0, "moments_between": 0}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(spriting, "resolve_settings", lambda: quiet)
        spriting.sprites(program, data, report, tmp_path / "even", blender="blender")
    even = json.loads((tmp_path / "even" / "sprites.json").read_text())
    assert "held" not in json.loads((tmp_path / "even" / "job.json").read_text()) and all("seen" not in entry for entry in even["sheets"])
    assert all(entry["seconds"] == sheet_making.seconds(entry["frames"], entry["fps"]) for entry in even["sheets"])


def test_a_program_can_keep_every_sheet_at_an_even_pace(tmp_path, blender):
    """Frames that follow the motion give a wind-up two long pictures and a swing many short ones. A set that wants every picture
    of a blow to count says so."""
    from text2model_forge.asset_language.syntax import expanded_source

    program = parse(BASE + VIEWS + "pace even\n")
    assert program.pace == "even" and parse(expanded_source(program)) == program and parse(BASE + VIEWS).pace is None
    assert program.revision != parse(BASE + VIEWS).revision
    with pytest.raises(ValueError):
        parse(BASE + VIEWS + "pace quick\n")
    data, report = biped.preview(program)
    spriting.sprites(program, data, report, tmp_path / "s", blender="blender")
    assert json.loads((tmp_path / "s" / "job.json").read_text())["moments_between"] == 0
    made = json.loads((tmp_path / "s" / "sprites.json").read_text())
    assert all(entry["seconds"] == sheet_making.seconds(entry["frames"], entry["fps"]) for entry in made["sheets"])


def test_a_new_measure_is_asked_of_finished_sheets(tmp_path, blender, monkeypatch):
    program = parse(BASE + VIEWS)
    data, report = biped.preview(program)
    spriting.sprites(program, data, report, tmp_path / "s", blender="blender")
    manifest = tmp_path / "s" / "sprites.json"
    first = json.loads(manifest.read_text())
    # A figure that was finished before there were these measures. Its sheets are read again and nothing is rendered.
    older = {k: v for k, v in first.items() if k != "measured_from"} | {"faults": [], "sheets": [{k: v for k, v in s.items() if k not in ("loose", "alone", "steps")} for s in first["sheets"]]}
    manifest.write_text(json.dumps(older))
    monkeypatch.setattr(spriting.subprocess, "run", lambda *_, **__: pytest.fail("rendered again"))
    assert spriting.sprites(program, data, report, tmp_path / "s", blender="blender", reuse=True)["faults"] == first["faults"] != []
    assert json.loads(manifest.read_text()) == first
    # The same goes for another limit.
    strict = resolve_settings()
    strict.values["sprites"] |= {"hidden": 0.0}
    monkeypatch.setattr(spriting, "resolve_settings", lambda: strict)
    assert not any("hidden" in fault for fault in spriting.sprites(program, data, report, tmp_path / "s", blender="blender", reuse=True)["faults"])


def test_a_hand_that_closes_on_nothing_is_said():
    assert spriting._unheld({"equipment": [{"slot": "weapon", "held": "nothing"}, {"slot": "shield"}]}) == [
        "all sheets: the hand closes on nothing, no part of the weapon is where it is held; give its sculpt line another grip"]


def test_one_action_can_be_looked_at_on_its_own(tmp_path, blender):
    program = parse(BASE + VIEWS)
    data, report = biped.preview(program)
    made = spriting.sprites(program, data, report, tmp_path / "s", blender="blender", only=["attack"])
    manifest = json.loads((tmp_path / "s" / "sprites.json").read_text())
    assert {s["sheet"] for s in manifest["sheets"]} == {"attack"} and manifest["missing"] == ["idle", "walk", "death"]
    # One row for each direction and one column for each moment, with the body in all of them.
    with Image.open(made["look"]) as look:
        rows = [np.asarray(row) for row in np.array_split(np.asarray(look), 8)]
        assert look.width % 10 == 0 and all((row != spriting.BACKDROP).any(axis=2).any(axis=0).sum() >= 10 * 20 for row in rows)
    with pytest.raises(ValueError, match="no sheet jump; it has idle, walk, attack, death"):
        spriting.sprites(program, data, report, tmp_path / "s", blender="blender", only=["jump"])


def test_a_card_without_vulkan_gets_opengl(tmp_path, blender, monkeypatch):
    program = parse('asset 1 bolt "A bolt"\npart emblem static - - bolt #FFCC33\ncamera 0 100 1.2 1.2 outline 2\n')
    data, report = emblem.preview(program)
    render, asked = spriting.subprocess.run, []

    def run(command, **options):
        asked.append(command[command.index("--gpu-backend") + 1])
        return render(command, **options) if asked[-1] == "opengl" else subprocess.CompletedProcess(command, 1, "", "no Vulkan here")

    monkeypatch.setattr(spriting.sys, "platform", "linux")
    monkeypatch.setattr(spriting.subprocess, "run", run)
    assert spriting.sprites(program, data, report, tmp_path / "s", blender="blender")["sheets"] == 1 and asked == ["vulkan", "opengl"]
    monkeypatch.setattr(spriting.subprocess, "run", lambda command, **options: subprocess.CompletedProcess(command, 1, "", "out of memory"))
    with pytest.raises(ValueError, match="out of memory"):
        spriting.sprites(program, data, report, tmp_path / "s", blender="blender")


def test_a_camera_without_a_size_fits_every_action(tmp_path, blender):
    fitted = VIEWS.replace("camera 30 40 6 6 up 0.8", "camera 30 40")
    program = parse(BASE + fitted)
    assert parse(expanded_source(program)) == program and "width" not in program.model_dump()["camera"]
    # A set can share its camera. What a program says itself wins, as for every shared line.
    (tmp_path / "set.forge").write_text("camera 30 40 directions 8 outline 1\n", encoding="utf-8")
    for own, pixels in (("", 40), ("camera 30 50\n", 50)):
        (tmp_path / "a.forge").write_text(BASE.replace("\n", '\ninclude "set.forge"\n', 1) + own + "sheet idle idle 4 6 loop\n", encoding="utf-8")
        assert read(tmp_path / "a.forge").camera.pixels == pixels
    data, report = biped.preview(program)
    spriting.sprites(program, data, report, tmp_path / "s", blender="blender")
    job = json.loads((tmp_path / "s" / "job.json").read_text())
    assert job["size"] is None and job["room"] > job["grow"] / 2
    # Every moment has a view of its own size here, and the feet still stand in one place.
    for entry in json.loads((tmp_path / "s" / "sprites.json").read_text())["sheets"]:
        with Image.open(tmp_path / "s" / entry["file"]) as sheet:
            for left, top, width, height, x, y in (cell.values() for cell in entry["cells"]):
                shown = np.asarray(sheet.convert("RGBA").crop((left, top, left + width, top + height)))[..., 3] == 255
                rows, columns = np.nonzero(shown)
                assert abs((columns.min() + columns.max() + 1) / 2 - x) <= 0.5 and abs(rows.max() - y) <= 2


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
    with Image.open(tmp_path / "s" / attack["file"]) as sheet:
        pixels = np.asarray(sheet.convert("RGBA")).astype(int)
    yellow = (np.abs(pixels - (255, 220, 120, 128)).max(axis=2) < 6)
    shown = {i for i, (x, y, width, height, *_) in enumerate(cell.values() for cell in attack["cells"]) if yellow[y:y + height, x:x + width].any()}
    assert shown == {4} and yellow.sum() > 10
    # It ends with the blow: the way back to where the hand was leaves none.
    blow, swing = next(i for i in report["intervals"] if i.get("strike")), next(s["swing"] for s in job["sheets"] if "swing" in s)
    assert swing[0] == blow["start_s"] and blow["contact_s"] < swing[1] < blow["end_s"]


def test_a_streak_that_no_frame_shows_is_told(tmp_path, blender, monkeypatch):
    """Every blade of a whole game was meant to leave a streak, and none did for days, because nothing said so."""
    program = parse(BASE + "trail #FFDC78 seconds 0.12\n" + VIEWS)
    data, report = biped.preview(program)
    told = "attack, all directions: no frame shows the streak of the blade"
    spriting.sprites(program, data, report, tmp_path / "s", blender="blender")
    made = json.loads((tmp_path / "s" / "sprites.json").read_text())
    assert {s["sheet"]: s.get("streak") for s in made["sheets"]} == {"idle": None, "walk": None, "attack": 1, "death": None} and told not in made["faults"]
    monkeypatch.setitem(globals(), "FAKE", FAKE.replace('if "swing" in sheet and', "if False and"))
    spriting.sprites(program, data, report, tmp_path / "t", blender="blender")
    assert told in json.loads((tmp_path / "t" / "sprites.json").read_text())["faults"]


def test_one_sheet_can_have_a_camera_of_its_own(tmp_path, blender):
    """A page where a player dresses one soldier shows him from the front and five times as large as the battlefield does."""
    program = parse(BASE + VIEWS + "sheet page idle 3 6 loop\nview page 8 200 directions 1\n")
    assert parse(expanded_source(program)) == program and "view" not in parse(BASE + VIEWS).model_dump()["sheets"][0]
    for wrong in ("view page 8 200\n", "sheet page idle 3 6\nview page 8 200\nview page 8 300\n"):
        with pytest.raises(ValueError, match="preceding sheet"):
            parse(BASE + VIEWS + wrong)
    data, report = biped.preview(program)
    spriting.sprites(program, data, report, tmp_path / "s", blender="blender")
    job = json.loads((tmp_path / "s" / "job.json").read_text())
    assert job["pixels"] == 80 and [s["name"] for s in job["sheets"] if "view" in s] == ["page"]
    assert (job["sheets"][-1]["view"]["pixels"], job["sheets"][-1]["view"]["turns"]) == (400, {"south": 0})
    made = json.loads((tmp_path / "s" / "sprites.json").read_text())
    pages = [s for s in made["sheets"] if s["sheet"] == "page"]
    assert [s["direction"] for s in pages] == ["south"] and (pages[0]["pixels_per_metre"], pages[0]["elevation"]) == (200, 8.0)
    assert len(made["sheets"]) == 33 and made["pixels_per_metre"] == 40 and "elevation" not in made["sheets"][0]


def test_masks_lie_where_their_frames_do(tmp_path, blender):
    """A game that colors a sword by what it is worth needs to know which pixels are the sword."""
    program = parse(BASE + "mask red weapon\nmask green head\n" + VIEWS)
    assert parse(expanded_source(program)) == program and "masks" not in parse(BASE).model_dump()
    # A piece of skin is part of the skin it hangs from. What is held is not, so it stays black unless it is named.
    marked = spriting._masks(parse(BASE + "mask blue body\n" + VIEWS))["masks"]
    assert marked == {"body": [0.0, 0.0, 1.0], "head": [0.0, 0.0, 1.0], "weapon": [0.0, 0.0, 0.0]}
    # Several lines can add to one color, for example one in a shared file and one in the program.
    assert parse(BASE + "mask blue body\nmask blue weapon\n") == parse(BASE + "mask blue body weapon\n")
    for wrong, reason in (("mask red cape", "unknown part"), ("mask red", "expected mask"), ("mask red head\nmask blue head", "one color"), ("mask pink head", "red")):
        with pytest.raises(ValueError, match=reason):
            parse(BASE + wrong + "\n")
    data, report = biped.preview(program)
    spriting.sprites(program, data, report, tmp_path / "s", blender="blender")
    made = json.loads((tmp_path / "s" / "sprites.json").read_text())
    assert made["masks"] == {"red": ["weapon"], "green": ["head"]}
    for entry in made["sheets"]:
        with Image.open(tmp_path / "s" / entry["mask"]) as mask, Image.open(tmp_path / "s" / entry["file"]) as sheet:
            assert mask.width < 0.6 * sheet.width and not any(side % 4 for side in mask.size)
            red, solid = np.asarray(mask.convert("RGB").resize(sheet.size, Image.Resampling.NEAREST))[..., 0], np.asarray(sheet.convert("RGBA"))[..., 3]
        for x, y, width, height, *_ in (cell.values() for cell in entry["cells"]):
            mine, cell = red[y:y + height, x:x + width] > 128, solid[y:y + height, x:x + width] == 255
            assert mine.sum() == pytest.approx(cell.sum() / 2, rel=0.2) and (mine & ~cell).sum() < 0.12 * cell.sum()


@pytest.mark.parametrize(("size", "directions", "grid"), [
    ((960, 960), 8, (4, 2)), ((960, 960), 4, (2, 2)), ((960, 960), 1, (1, 1)), ((1344, 1344), 8, (2, 2)), ((4096, 3000), 8, (1, 1)),
    ((400, 5000), 8, (4, 1)),
])
def test_one_picture_holds_as_many_directions_as_fit(size, directions, grid):
    assert _function(RENDER, "grid")(size, directions, 8192, 8_000_000) == grid


@pytest.mark.parametrize("mood", ["day", "overcast", "dusk", "night"])
def test_no_copy_stands_in_the_shadow_of_another(mood):
    apart = _function(RENDER, "apart")
    light, tilt = resolve_settings().get(f"sprites.light.{mood}"), math.radians(30)
    axes = np.array([(1, 0, 0), (0, math.sin(tilt), math.cos(tilt)), (0, -math.cos(tilt), math.sin(tilt))])
    rays = [axes @ np.array(light[name]["towards"]) / np.linalg.norm(light[name]["towards"]) for name in ("key", "fill", "rim")]
    places = [(5.0 * column, -5.0 * row) for row in range(2) for column in range(4)]
    for reach in (3.0, 5.0):
        behind = apart(places, rays, reach)
        assert min(behind) == 0 and max(behind) <= 10 * reach
        spots = [np.array((*place, -depth)) for place, depth in zip(places, behind)]
        gaps = [np.linalg.norm(np.cross(a - b, ray)) for i, a in enumerate(spots) for b in spots[:i] for ray in rays]
        assert min(gaps) >= reach - 1e-6
    # A lamp behind the camera throws every shadow straight back, where no other copy stands.
    assert apart(places, [(0.0, 0.0, 1.0)], 7.0) == [0.0] * 8 and apart([(0.0, 0.0)], rays, 9.0) == [0.0]


def test_a_frame_is_finished_only_where_it_shows_something():
    rng = np.random.default_rng(1)
    pixels = np.zeros((400, 600, 4), np.uint8)
    pixels[60:330, 250:340] = rng.integers(0, 256, (270, 90, 4))
    figure, streak = Image.fromarray(pixels), Image.new("RGBA", (600, 400))
    ImageDraw.Draw(streak).polygon([(100, 90), (300, 20), (320, 60)], fill=(255, 220, 120, 90))
    size = (300, 200)
    whole = figure.resize(size, Image.Resampling.LANCZOS)
    rim = Image.new("RGBA", size, (*finishing.OUTLINE, 255))
    rim.putalpha(whole.getchannel("A").filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(0.5)))
    whole = Image.alpha_composite(Image.alpha_composite(rim, whole), streak.resize(size, Image.Resampling.LANCZOS))
    made = sheet_making.framed([figure, streak], size, 2)
    a, b = (np.asarray(image).astype(int) for image in (whole, made))
    assert made.size == size and np.array_equal(a[..., 3], b[..., 3]) and np.array_equal(a[a[..., 3] > 0], b[a[..., 3] > 0])
    assert sheet_making.framed([Image.new("RGBA", (600, 400))], size, 2).getbbox() is None


def test_a_still_program_gives_one_picture(tmp_path, blender):
    program = parse('asset 1 bolt "A bolt"\npart emblem static - - bolt #FFCC33\ncamera 0 100 1.2 1.2 outline 2\n')
    data, report = emblem.preview(program)
    assert spriting.sprites(program, data, report, tmp_path / "s", blender="blender")["sheets"] == 1
    with Image.open(tmp_path / "s" / "sheets" / "still_south.png") as image:
        assert image.size == (120, 120)
