"""The browser must not confuse two different body scores with a matching grip."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts import handling_studio as studio

EXAMPLES = Path(__file__).resolve().parents[1]/"examples"/"asset-language"
CODE = (EXAMPLES/"handling"/"digits.forge").read_text(encoding="utf8")
TEXT = ("Grip, walk forward 6 steps in 2.4 seconds, turn left 90 degrees in 8 steps over 3.2 seconds, "
        "strike, jump, wait 0.65 seconds, then release.")
NEW = TEXT.replace("turn left", "turn right")


def _actor():
    body = studio.describe(TEXT)
    return dict(id="acorn", label="Acorn", score=CODE, performance=body, part="weapon",
                hand="hand_l", buildSeconds=body["seconds"], revision="v1", actions=body["phases"])


def _report(body):
    evidence = dict(body, source_revision="v1", passed=True, constraints=[
        dict(r, passed=True, value=0.) for r in body["constraints"]
    ])
    return dict(performance=evidence, performance_seconds=body["seconds"])


def test_check_uses_body_clock_and_hand_speed_and_never_drops_unknown_instructions():
    actor = _actor()
    altered = "walk 4 steps in 2 seconds, then wait"
    code = CODE.replace("perform 1", "perform 0.5")
    score, body, events = studio.read_request(dict(code=code, performance=altered), actor)
    assert body["seconds"] != actor["buildSeconds"]
    assert events[3]["end"]-events[3]["start"] == pytest.approx(2*body["seconds"])
    assert score.intervals(body["seconds"]) == events
    assert studio.same_motion(body, studio.describe(body["score"]))
    with pytest.raises(ValueError, match="ballistic"):
        studio.read_request(dict(code=code, performance=TEXT), actor)
    for bad in ("", None, "walk then spit fire", "x"*4097):
        with pytest.raises(ValueError):
            studio.read_request(dict(code=code, performance=bad), actor)
    with pytest.raises(ValueError, match="held part"):
        studio.read_request(dict(code=code.replace("weapon", "other")), actor)


def test_original_grip_editor_can_play_legacy_actor_without_a_performance():
    actor = dict(_actor(), performance=None)
    score, body, events = studio.read_request(dict(code=CODE), actor)
    assert body is None and events == score.intervals(actor["buildSeconds"])
    assert studio.read_performance(None, dict(revision="v1"), "v1") is None


def test_saved_score_reopens_with_all_priorities_tracks_and_beats():
    source = """# A short glance before moving the weapon.
performance 1
prefer measured 0.7
prefer authored 0.3
require sole.slip 2 mm
grip
walk walk1 2 steps 4
track walk1 body head.yaw deg 0 0 0.5 5 1 0
strike cut 1.35
beat cut draw 0.14 grip 0.87 0.21 -0.58 aim 0.45 0.76 0.45 turn -10 sink 0.025 lean 3
release
"""

    def check(text):
        return studio.read_request(dict(code=CODE, performance=text), _actor())[1]

    body = check(source)
    assert body["source"] == source
    assert body["preferences"] == {"measured": .7, "authored": .3}
    assert {"metric": "sole.slip", "limit": 2., "unit": "mm"} in body["constraints"]
    assert studio.same_motion(body, check(body["score"]))
    for change in (("0.5 5", "0.5 8"), ("aim 0.45", "aim 0.46"), ("2 mm", "1 mm"), ("0.7\n", "0.6\n")):
        altered = check(source.replace(*change))
        assert altered["phases"] == body["phases"]
        assert not studio.same_motion(body, altered)


@pytest.mark.parametrize("failure", ["source_revision", "score", "request", "phases", "timing", "limits"])
def test_reject_nonmatching_timeline_or_evidence(tmp_path, failure):
    body = studio.describe(TEXT)
    (tmp_path/"request.txt").write_text(TEXT, encoding="utf8")
    (tmp_path/"performance.forge").write_bytes(body["score"].encode())
    report = _report(body)
    assert studio.read_performance(tmp_path, report, "v1")["score"] == body["score"]
    if failure == "source_revision":
        report["performance"]["source_revision"] = "v2"
    elif failure == "score":
        (tmp_path/"performance.forge").write_text(studio.describe(NEW)["score"], encoding="utf8")
    elif failure == "request":
        (tmp_path/"request.txt").write_text(NEW, encoding="utf8")
    elif failure == "phases":
        report["performance"]["phases"][1]["turn"] *= -1
    elif failure == "timing":
        report["performance_seconds"] += .1
    elif failure == "limits":
        report["performance"]["constraints"][0]["passed"] = False
    with pytest.raises(ValueError):
        studio.read_performance(tmp_path, report, "v1")


def test_retiming_a_simulated_surface_always_resolves_the_cloth_clock(tmp_path, monkeypatch):
    actor = dict(_actor(), cape=True)
    store = studio.Takes({"/acorn.glb":tmp_path/"original.glb"}, {"acorn":actor},
                         {"acorn":tmp_path}, "editor", tmp_path)
    def rebuild(*args):
        raise ValueError("resolving physics")
    monkeypatch.setattr(studio, "compile_edit", rebuild)
    request = dict(code=CODE.replace("open weapon 0.45", "open weapon 0.60"), performance=TEXT)
    with pytest.raises(ValueError, match="resolving physics"):
        store.submit(actor, request, False, tmp_path/"take")
    actor["cape"] = False
    assert "events" in store.submit(actor, request, False, tmp_path/"take")


def test_save_build_and_play_preserve_success_after_a_failed_import(tmp_path, monkeypatch):
    actor = _actor()
    model = tmp_path/"original.glb"
    model.write_bytes(b"original")
    assets = {"/acorn.glb":model}
    store = studio.Takes(assets, {"acorn":actor}, {"acorn":tmp_path}, "editor", tmp_path)
    attempts = []

    def build(folder, selected, code, score, body, output):
        assert folder == tmp_path and selected == actor
        attempts.append(body["source"])
        output.mkdir()
        (output/"performance.forge").write_bytes(body["score"].encode())
        (output/"request.txt").write_text(body["source"], encoding="utf8")
        (output/"asset.glb").write_bytes((body["source"]+code).encode())
        events = score.intervals(body["seconds"])
        report = dict(_report(body), events=events, seconds=events[-1]["end"], hand_rig={}, carried_error_m=0)
        (output/"handling.json").write_text(json.dumps(report), encoding="utf8")
        return report

    def editor(binary, workspace, glb, selected, report):
        if report["performance"]["source"] == "jump":
            raise ValueError("editor failed")
        return dict(samples=42, maxFingerTravel=.1, bundleSha256=hashlib.sha256(glb.read_bytes()).hexdigest()), glb

    monkeypatch.setattr(studio, "compile_edit", build)
    monkeypatch.setattr(studio, "import_edit", editor)

    def send(source, bundle="models/acorn.bundle", *, export=False, code=CODE):
        request = dict(code=code, performance=source, bundle=bundle)
        result = store.submit(actor, request, export, tmp_path/f"attempt-{len(attempts)}")
        return result.read_bytes() if export else result

    assert send(TEXT, export=True) == b"original"
    review = send(NEW)
    assert review["actions"][1]["turn"] == -90
    assert assets[review["report"]].exists()
    assert send(NEW, export=True) == (NEW+CODE).encode()
    assert send(studio.describe(NEW)["score"], export=True) == (NEW+CODE).encode()
    assert send(TEXT, export=True) == b"original"
    preview = send(NEW, review["bundle"], code=CODE.replace("grip weapon 0.85", "grip weapon 1.05"))
    assert "bundle" not in preview
    assert attempts == [NEW]
    assert send(TEXT, review["bundle"])["bundle"] == "models/acorn.bundle"
    with pytest.raises(ValueError, match="editor failed"):
        send("jump", review["bundle"])
    with pytest.raises(ValueError, match="Preview expired"):
        send(NEW, "models/unlisted.bundle")
    assert assets["/unity/"+review["bundle"]].read_bytes() == (NEW+CODE).encode()
    assert send(NEW, export=True) == (NEW+CODE).encode()
    assert attempts == [NEW, "jump"]


def test_apply_then_immediate_export_during_previous_cleanup(tmp_path, monkeypatch):
    """An edit is usable when the HTTP success response arrives."""
    import threading
    import urllib.request

    actor = _actor()
    glb = tmp_path/"original.glb"
    glb.write_bytes(b"original")
    monkeypatch.setattr(studio, "session", lambda path: ({"/acorn.glb":glb}, {"acorn":actor}, {}))
    cleaning, release = threading.Event(), threading.Event()

    class SlowCleanup(studio.tempfile.TemporaryDirectory):
        def __exit__(self, *args):
            if not cleaning.is_set():
                cleaning.set()
                release.wait(5)
            super().__exit__(*args)

    class Local(studio.ThreadingHTTPServer):
        def serve_forever(self):
            thread = threading.Thread(target=super().serve_forever, args=(.02,), daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{self.server_port}"
            request = json.dumps(dict(id="acorn", code=CODE, performance=TEXT)).encode()

            def post(path):
                call = urllib.request.Request(
                    base+path, data=request, headers={"Origin":base, "Content-Type":"application/json"}
                )
                with urllib.request.urlopen(call, timeout=4) as response:
                    return response.read()

            try:
                assert json.loads(post("/performance/check"))["performance"]["score"] == actor["performance"]["score"]
                assert json.loads(post("/apply"))["events"][-1]["phase"] == "drop"
                assert cleaning.wait(2)
                assert post("/compile") == b"original"
            finally:
                release.set()
                self.shutdown()
                thread.join(5)

    monkeypatch.setattr(studio.tempfile, "TemporaryDirectory", SlowCleanup)
    monkeypatch.setattr(studio, "ThreadingHTTPServer", Local)
    studio.serve(tmp_path/"studio.json", 0)
