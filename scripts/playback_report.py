"""Package a checked reference build, rendered frames and engine results for offline inspection."""

import argparse
import base64
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def embedded(path, kind="image/png"):
    return "data:" + kind + ";base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def evidence(build, review, frames, engines):
    receipt = read(build / "build.json")
    checked = read(review / "review.json")
    playback = checked["playback"]
    rendered = read(frames / "playback.json")
    native = read(engines / "imports.json")
    source = digest(build / "asset.glb")
    if any(value != source for value in (
        receipt["asset_sha256"], checked["asset_sha256"], playback["source_sha256"],
        rendered["source_sha256"], native["source_sha256"],
    )):
        raise ValueError("mixed asset revisions")
    if checked["blockers"] or playback["blockers"] or playback["sample_fps"] < 240:
        raise ValueError("resolve playback blockers and run the dense review")
    if abs(playback["duration_s"] - rendered["duration_s"]) > 1e-5:
        raise ValueError("rendered duration differs from playback")
    expected = {digest(build / f"{label}.glb") for label in ("actions", "in-place")}
    imports = native["imports"]
    if len(imports) != 2 or {r["packageSha256"] for r in imports} != expected:
        raise ValueError("expected both imported action packages")
    for report in imports:
        if not report["passed"] or report["sourceSha256"] != source:
            raise ValueError("incomplete Unity evidence")
        if len(playback["phases"]) > 1 and not (report.get("sequence") or {}).get("passed"):
            raise ValueError("missing Unity sequence playback")
    construction = read(build / "review" / "review.json")
    if (construction["comparison_sha256"] != digest(build / "review" / "comparison.png")
            or construction["image_sha256"] != receipt["image_sha256"]
            or construction["raw"]["sha256"] != receipt["source_sha256"]):
        raise ValueError("construction comparison changed")
    return source, playback, rendered, imports[0], construction["back_evidence"]


def encode(frames, render, ffmpeg):
    fps = render["sample_fps"]
    count = round(render["duration_s"] * fps)
    if count <= 0 or len(list(frames.glob("pose-*.png"))) != count or any(
        not (frames / f"pose-{i:03d}.png").is_file() for i in range(count)
    ):
        raise ValueError("expected one continuous frame sequence at the reported sample rate")
    with TemporaryDirectory() as folder:
        path = Path(folder) / "motion.mp4"
        subprocess.run([
            str(ffmpeg), "-v", "error", "-threads", "2", "-framerate", str(fps),
            "-i", str(frames.resolve() / "pose-%03d.png"), "-c:v", "libx264", "-threads", "2",
            "-preset", "fast", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
        ], check=True)
        return embedded(path, "video/mp4")


def create(build, review, frames, engines, output, ffmpeg="ffmpeg"):
    if output.exists():
        raise FileExistsError(output)
    source, playback, render, native, rear = evidence(build, review, frames, engines)
    manifest = read(build / "actions.json")
    labels = [(clip["action"], clip["start"]) for clip in manifest["clips"]]
    if [action for action, _ in labels] != [item["action"] for item in playback["phases"]]:
        raise ValueError("phase order differs from measured playback")
    buttons = "".join(f'<button data-time="{float(start)}">{escape(action.title())}</button>'
                      for action, start in labels)
    images = []
    for item in playback["frames"]:
        path = Path(item["file"])
        if path.name != item["file"] or path.suffix != ".png":
            raise ValueError("unexpected review image path")
        images.append(f'<button class="still" data-pose="{float(item["seconds"])}">'
                      f'<img src="{embedded(review / path)}" alt="{escape(item["view"])}">'
                      f'<span>{escape(item["event"])} · {escape(item["view"])} · {item["seconds"]:.2f}s</span></button>')
    measures = [
        ("Actions in Unity", str(len(native["clips"]))),
        ("Floor penetration", f'{1000 * playback["max_body_floor_penetration_m"]:.2f} mm'),
        ("Peak edge strain · p99", f'{playback["worst_body_edge_stretch_p99"]:.1%}'),
    ]
    if "walk_contacts" in playback:
        measures.append(("Planted foot drift", f'{1000 * playback["walk_contacts"]["max_slip_m"]:.3f} mm'))
    if playback["max_grip_drift_m"] is not None:
        measures.append(("Socket drift", f'{1000 * playback["max_grip_drift_m"]:.4f} mm'))
    cells = "".join(f"<div><dt>{key}</dt><dd>{value}</dd></div>" for key, value in measures)
    title = escape(manifest["clips"][0]["clip"].split(".")[0].replace("_", " ").title())
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} · Motion review</title><style>
*{{box-sizing:border-box}}body{{background:#10161d;color:#eff5fa;margin:0 auto;padding:2rem;max-width:1240px;font:16px/1.5 system-ui}}
h1,h2,p{{margin:0 0 .8rem}}h1{{font-size:clamp(2rem,4vw,3.4rem);line-height:1.2}}h2{{font-size:1.3rem}}
small,dt,p,footer{{color:#afc2d4}}small{{font-size:.85rem;letter-spacing:.08em}}footer{{overflow-wrap:anywhere;margin-top:1rem}}
button{{background:#223142;color:inherit;border:1px solid #3b5167;font:inherit;padding:.45rem .9rem;cursor:pointer;border-radius:.55rem}}
button:hover,button:focus-visible,button.active{{background:#354352;border-color:#ffd27d;color:#ffd27d}}
nav,dl{{display:flex;gap:.6rem;flex-wrap:wrap;margin:1rem 0}}#speed{{margin-left:auto}}
dl{{justify-content:space-between;background:#1a242f;padding:1.2rem;border-radius:.8rem}}
dt{{font-size:.82rem}}dd{{margin:0;font-size:1.4rem;font-weight:650;font-variant-numeric:tabular-nums}}
main{{display:grid;grid-template-columns:1.4fr 1fr;gap:1.1rem;align-items:start}}
video, img{{width:100%;display:block;border-radius:.55rem}}video{{background:#263342}}
aside{{display:grid;grid-template-columns:repeat(2,1fr);gap:.6rem;max-height:600px;overflow:auto}}
.still{{padding:.25rem;font-size:.8rem;text-align:left}}span{{display:block;padding:.4rem}}
dialog{{background:#10161d;color:inherit;border:1px solid #485a69;border-radius:.6rem;max-width:min(96vw,600px)}}
dialog img{{max-height:75vh;object-fit:contain}}dialog::backdrop{{background:#080d13d9}}
@media(max-width:780px){{body{{padding:1rem}}main{{display:block}}aside{{max-height:390px}}#speed{{margin-left:0}}}}
</style><body>
<small>FORGE &nbsp; / &nbsp; DEVELOPMENT REVIEW</small><h1>{title}</h1>
<p>{playback["duration_s"]:.2f} seconds · Blender CPU playback · {playback["samples"]:,} measured poses · Unity {escape(native["unity"])}</p>
<main><section><video controls playsinline loop muted preload="auto" src="{encode(frames, render, ffmpeg)}"></video>
<nav>{buttons}<button id="speed">Half speed</button></nav></section>
<section><h2>Inspect a pose</h2><aside>{''.join(images)}</aside></section></main>
<dl>{cells}</dl>
<h2>Construction and surface comparison</h2>
<p>Rear view {escape(rear)}. The comparison precedes armor fitting. The motion above uses the exported mesh.</p>
<img alt="Construction image compared with front, side and back renders" src="{embedded(build / 'review' / 'comparison.png')}">
<footer>Visual approval pending · Asset SHA-256 {source}</footer>
<dialog><img alt="Measured pose"><span></span><button>Close</button></dialog>
<script>
const player = document.querySelector('video'), speed = document.querySelector('#speed'), dialog = document.querySelector('dialog');
const actions = [...document.querySelectorAll('[data-time]')];
actions.forEach(btn => btn.onclick = () => {{player.currentTime = +btn.dataset.time; player.play()}});
player.ontimeupdate = () => actions.forEach((b,i) => b.classList.toggle('active',
  +b.dataset.time <= player.currentTime && (!actions[i+1] || +actions[i+1].dataset.time > player.currentTime)));
speed.onclick = () => {{player.playbackRate = player.playbackRate === 1 ? .5 : 1; speed.textContent = player.playbackRate === 1 ? 'Half speed' : 'Normal speed'}};
document.querySelectorAll('.still').forEach(btn => btn.onclick = () => {{
  player.pause(); player.currentTime = +btn.dataset.pose;
  dialog.querySelector('img').src = btn.querySelector('img').src;
  dialog.querySelector('span').textContent = btn.textContent; dialog.showModal();
}});
dialog.querySelector('button').onclick = () => dialog.close();
</script></body></html>"""
    with output.open("x", encoding="utf-8") as out:
        out.write(html)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("build", "review", "frames", "engines", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    create(**vars(parser.parse_args()))
