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

from text2model_forge.asset_language import biped, emblem, finishing, spriting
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


@pytest.mark.parametrize(("line", "reason"), [
    ("sheet idle idle 4 6 loop", "sheets need a camera"),
    ("camera 30 40 6 6 directions 5", "directions"),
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


def test_packing_cuts_every_frame_and_keeps_the_ground_point():
    wide = _dot(30, 40)
    ImageDraw.Draw(wide).rectangle((5, 50, 90, 52), fill=(30, 200, 30, 255))
    frames = [wide, _dot(50, 30), Image.new("RGBA", (100, 80)), _dot(40, 45)]
    sheet, facts = spriting.pack(frames, (45, 64), (64, 256))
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
        spriting.pack([_dot(0, 40)], (45, 64), (256,))
    with pytest.raises(ValueError, match="do not fit"):
        spriting.pack([_dot(30, 40)] * 9, (45, 64), (32,))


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
(folder / "rendered.json").write_text(json.dumps({"blender": "test", "frames": frames, "masks": masks, "launch_m": {}, "tip_m": {"attack": {t: [0.1, 1.2] for t in whole["turns"]}}}))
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
    made = spriting._finish([figure, streak], size, 2)
    a, b = (np.asarray(image).astype(int) for image in (whole, made))
    assert made.size == size and np.array_equal(a[..., 3], b[..., 3]) and np.array_equal(a[a[..., 3] > 0], b[a[..., 3] > 0])
    assert spriting._finish([Image.new("RGBA", (600, 400))], size, 2).getbbox() is None


def test_a_still_program_gives_one_picture(tmp_path, blender):
    program = parse('asset 1 bolt "A bolt"\npart emblem static - - bolt #FFCC33\ncamera 0 100 1.2 1.2 outline 2\n')
    data, report = emblem.preview(program)
    assert spriting.sprites(program, data, report, tmp_path / "s", blender="blender")["sheets"] == 1
    with Image.open(tmp_path / "s" / "sheets" / "still_south.png") as image:
        assert image.size == (120, 120)
