from dataclasses import replace
import json
from pathlib import Path

import pytest

from scripts.compare_weapon_paths import Movie, load_movie, overlay, read_beats, window


def capture():
    clips = [
        dict(clip="a.approach", action="walk", start=0, end=.4),
        dict(clip="a.cut", action="swing", start=.4, end=.69),
        dict(clip="a.stop", action="wait", start=.69, end=1),
    ]
    return Movie(Path("."), 25, 1, (672, 540), "side", clips,
                 [[10 * i, 50] for i in range(25)], scale=3)


def test_phase_window_uses_real_clip_times_and_source_clock():
    a = capture()
    frames = window(a, a, "cut")
    assert frames == window(a, a, "swing") == range(10, 18)
    assert window(a, a, "a.cut", .12, .08) == range(7, 20)
    labels = overlay(a, a, frames, "side", 2)
    assert "00.40 s" in labels and "00.68 s" in labels
    assert "00.72 s" not in labels and "0.5×" in labels
    assert "TIP TRAIL" in labels
    # Each side uses its own screen offset. Neither has a trail if one
    # capture predates the recording of projected weapon tips.
    assert "m 90 110 l 100 110" in labels and "m 762 110 l 772 110" in labels
    assert "TIP TRAIL" not in overlay(a, replace(a, tips=[]), frames, "side", 2)


def test_mismatched_timing_or_camera_is_not_a_comparable_take():
    a = capture()
    for b in [replace(a, fps=24), replace(a, view="back"), replace(a, scale=4),
              replace(a, clips=[dict(a.clips[0], end=.21), *a.clips[1:]])]:
        with pytest.raises(ValueError):
            window(a, b)
    with pytest.raises(ValueError, match="unique"):
        window(a, a, "missing")


def test_beat_intervals_follow_the_compiled_schedule(tmp_path):
    a = capture()
    path = tmp_path / "weapon-path.json"
    beats = [
        dict(phase="cut", t=t, time_s=.4 + .29 * t, name=name)
        for t, name in [(0, "start"), (.5, "strike"), (1, "end")]
    ]
    path.write_text(json.dumps(dict(beats=beats)), encoding="utf-8")
    b = replace(a, beats=read_beats(tmp_path, "test", a.clips))
    labels = overlay(a, b, window(a, b, "cut"), "side", 1)
    assert "Start   →   Strike" in labels and "Strike   →   End" in labels
    assert "t = 0.00" in labels
    beats[1]["time_s"] += .1
    path.write_text(json.dumps(dict(beats=beats)), encoding="utf-8")
    with pytest.raises(ValueError, match="timeline"):
        read_beats(tmp_path, "test", a.clips)


def test_movie_rejects_unrelated_source_before_encoding(tmp_path):
    (tmp_path / "asset.glb").write_bytes(b"changed")
    for name in ("actions", "playback"):
        (tmp_path / f"{name}.json").write_text(json.dumps(dict(source_sha256="old")), encoding="utf-8")
    with pytest.raises(ValueError, match="mixed asset"):
        load_movie(tmp_path, tmp_path)
