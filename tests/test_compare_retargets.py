import hashlib
import json
from pathlib import Path

from PIL import Image
import pytest

from text2model_forge.asset_language.retarget import fingerprint
from text2model_forge.asset_language.syntax import parse


def captured(tmp_path: Path, actor: str, hand: str, height=0.12):
    build, frames = tmp_path / actor, tmp_path / f"{actor}-images"
    build.mkdir()
    frames.mkdir()
    program = parse(f"""asset 1 {actor} "Two independent actors"
part torso skin - - human reference
part tool rigid_held torso hand_{hand} sword steel
phase advance walk torso 1 1 walk
phase turn.cut swing tool 0.65 1 attack
phase lift jump torso 1.35 1 jump
track lift torso jump.height height 0 {height} 1 {height}
motion tool auto
""")
    (build / "program.json").write_text(program.model_dump_json())
    (build / "asset.glb").write_bytes(actor.encode())
    digest = hashlib.sha256(actor.encode()).hexdigest()
    (build / "build.json").write_text(json.dumps(dict(
        asset_sha256=digest, revision=program.revision, movement_sha256=fingerprint(program), seconds=3,
    )))
    report = dict(source_sha256=digest, clip=actor, socket=f"hand_{hand}", prop="tool",
                  duration_s=3, render_fps=10, view="oblique", movie_range=[0, 3],
                  lock_camera=True, ortho_scale=3.0, blockers=[], tip_pixels=[[48, 30]] * 30)
    (frames / "playback.json").write_text(json.dumps(report))
    for i in range(30):
        Image.new("RGB", (128, 96), "#687888").save(frames / f"pose-{i:03}.png")
    return build, frames


def test_compare_clocks_keep_both_sides_in_step_and_replay_only_the_strike(tmp_path):
    from scripts.compare_retargets import load, sequence

    a = load(*captured(tmp_path, "oak", "r"), "First")
    b = load(*captured(tmp_path, "ash", "l"), "Second")
    assert (a.hand, b.hand) == ("Right hand", "Left hand")
    assert sequence(a, b) == (range(30), range(10, 17))
    with pytest.raises(ValueError, match="score"):
        sequence(a, load(*captured(tmp_path, "elm", "l", 0.18), "Third"))


def test_side_by_side_keeps_one_scale_and_repeats_the_same_source_poses(tmp_path):
    from scripts.compare_retargets import compose, framing, load, sequence

    a = load(*captured(tmp_path, "oak", "r"), "Oak")
    b = load(*captured(tmp_path, "ash", "l"), "Ash")
    for actor, color in ((a, "red"), (b, "green")):
        Image.new("RGB", actor.size, color).save(actor.frame(10))
    crops, (width, height), header, _ = framing(a, b)
    assert width % 2 == height % 2 == 0
    assert all(left <= 48 < right and top <= 30 < bottom for left, top, right, bottom in crops)
    frames = list(compose(a, b, sequence(a, b)))
    assert len(frames) == 44
    for i in (10, 30, 31):
        assert frames[i].getpixel((width // 4, header + 20)) == (255, 0, 0)
        assert frames[i].getpixel((3 * width // 4, header + 20)) == (0, 128, 0)
    assert frames[30].tobytes() == frames[31].tobytes() != frames[32].tobytes()


@pytest.mark.parametrize("key,value", [
    ("source_sha256", "wrong"), ("socket", "hand_l"), ("movie_range", [1, 2]),
    ("render_fps", 11), ("clip", "unrelated"), ("blockers", ["collision"]),
])
def test_retarget_comparison_rejects_misidentified_or_partial_captures(tmp_path, key, value):
    from scripts.compare_retargets import load

    build, frames = captured(tmp_path, "oak", "r")
    meta = frames / "playback.json"
    meta.write_text(json.dumps({**json.loads(meta.read_text()), key: value}))
    with pytest.raises(ValueError):
        load(build, frames, "First")


def test_compare_does_not_trust_a_stale_digest_or_missing_frame(tmp_path):
    from scripts.compare_retargets import load

    build, frames = captured(tmp_path, "oak", "r")
    receipt = build / "build.json"
    original = receipt.read_text()
    receipt.write_text(json.dumps({**json.loads(original), "movement_sha256": "stale"}))
    with pytest.raises(ValueError, match="score"):
        load(build, frames, "First")
    receipt.write_text(original)
    (frames / "pose-017.png").unlink()
    with pytest.raises(ValueError, match="frames"):
        load(build, frames, "First")
