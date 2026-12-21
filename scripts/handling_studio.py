"""Local Unity performance and grip editor. Serve only declared session assets."""
import argparse
from contextlib import ExitStack
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
from urllib.parse import urlsplit

from text2model_forge.asset_language.handling_score import parse_handling


def describe(text, *, actor=None):
    """Read the same typed score as the compiler. Never ask a model or accept a path."""
    from text2model_forge.asset_language.performance import describe_performance

    if not isinstance(text, str) or not text.strip() or len(text) > 4096:
        raise ValueError("Enter a performance of up to 4,096 characters.")
    return describe_performance(text, actor=actor)


def read_performance(folder, report, revision):
    """The original binding and new score have different revisions."""
    performance = report.get("performance")
    if performance is None:
        if report["revision"] != revision:
            raise ValueError("the saved take belongs to another body score")
        return None
    if performance["source_revision"] != revision:
        raise ValueError("performance was compiled from another body")
    for filename, field, checksum in (("performance.forge", "score", "score_sha256"),
                                       ("request.txt", "source", "source_text_sha256")):
        text = (folder/filename).read_bytes().decode("utf-8")
        if text != performance[field] or hashlib.sha256(text.encode()).hexdigest() != performance[checksum]:
            raise ValueError(f"{filename} changed after baking")
    parsed = describe(performance["source"])
    if (parsed["score"] != performance["score"] or parsed["phases"] != performance["phases"]
            or abs(parsed["seconds"]-report["performance_seconds"]) > 1.e-5):
        raise ValueError("the score and baked performance have different actions or timing")
    controls = [{k: row[k] for k in ("metric", "unit", "limit")} for row in performance["constraints"]]
    if controls != parsed["constraints"] or performance["preferences"] != parsed["preferences"]:
        raise ValueError("the saved motion rules changed")
    if (not performance["passed"] or any(not row["passed"] or not 0 <= row["value"] <= row["limit"]
                                         for row in performance["constraints"])):
        raise ValueError("performance exceeds a required limit")
    return {key: performance[key] for key in ("source", "score", "phases", "preferences", "constraints")}


def read_request(request, actor):
    """Bind both scores to one clock, including custom performance lengths."""
    code = request.get("code")
    if not isinstance(code, str) or len(code) > 4096:
        raise ValueError("Enter a grip score of up to 4,096 characters.")
    score = parse_handling(code)
    if score.part != actor["part"]:
        raise ValueError(f"Use the held part {actor['part']}")
    original = actor.get("performance")
    text = request.get("performance", original["source"] if original else None)
    body = None if text is None and original is None else describe(text, actor=actor.get("design"))
    if body and score.rate != 1 and any(row["action"] == "jump" for row in body["phases"]):
        raise ValueError("Keep perform 1 for ballistic jumps and edit the phase durations instead.")
    seconds = body["seconds"] if body else actor["buildSeconds"]
    return score, body, score.intervals(seconds)


def same_motion(left, right):
    """Normalized performance identity, independent of prose or whitespace."""
    return left["score"] == right["score"] if left and right else left is right


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def retiming_only(score, original, *, first_clear=False):
    """A release that overlaps gravity needs fresh contact times and a new drop."""
    return (score.part == original.part and score.grasp == original.grasp and score.digits == original.digits
            and score.falling == original.falling
            and (not first_clear or score.releasing == original.releasing))


def checked_digits(glb, report, info):
    if report.get("hand_rig", {}).get("independent"):
        from text2model_forge.asset_language.digit_motion import verify_import
        from text2model_forge.asset_language.timing import _read

        clip = _read(glb.read_bytes(), report["asset"])
        return verify_import(clip, report, info)


def session(path):
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    web = (path.parent / config["web"]).resolve()
    assets = {"/": Path(__file__).with_name("handling_web")/"index.html"}
    for f in ("app.js", "studio.css"):
        assets["/"+f] = assets["/"].with_name(f)
    for f in ("index.html", "Build/Web.loader.js", "Build/Web.framework.js",
              "Build/Web.data", "Build/Web.wasm"):
        assets["/unity/"+f] = web / f
    people, builds = {}, {}
    for item in config["actors"]:
        name = item["id"]
        if name in people or not re.fullmatch("[a-z][a-z0-9_]{0,47}", name):
            raise ValueError("invalid or duplicate actor")
        take = path.parent / item["take"]
        build = path.parent / item["build"]
        report = json.loads((take/"handling.json").read_bytes())
        rig = json.loads((build/"build.json").read_bytes())
        if (report["asset"] != name or report["status"] != "unreviewed"
                or not report["contact"]["passed"] or report["source_sha256"] != rig["asset_sha256"]
                or rig["asset_sha256"] != digest(build/"asset.glb")):
            raise ValueError(f"{name} delivery is blocked or belongs to another build")
        model = item.get("bundle", name)
        if not re.fullmatch("[a-z][a-z0-9_]{0,47}", model):
            raise ValueError("invalid bundle name")
        info = json.loads((web/"models"/(model+".json")).read_text(encoding="utf-8-sig"))
        bundle = web/"models"/(model+".bundle")
        if (not info["passed"] or info["sourceSha256"] != report["asset_sha256"]
                or info["sourceSha256"] != digest(take/"asset.glb")
                or info["bundleSha256"] != digest(bundle)):
            raise ValueError(f"{name} Unity bundle or source changed")
        assets[f"/unity/models/{name}.bundle"] = bundle
        assets[f"/{name}.glb"] = take/"asset.glb"
        assets[f"/{name}.json"] = take/"handling.json"
        for view in ("front", "profile", "back"):
            assets[f"/{name}/{view}.png"] = path.parent/item[view]
        source = (take/"handling.forge").read_text(encoding="utf-8")
        if report.get("score_sha256") != hashlib.sha256(source.encode()).hexdigest():
            raise ValueError(f"{name} handling score changed after baking")
        if digest(path.parent/item["front"]) != rig["image_sha256"]:
            raise ValueError(f"{name} construction image changed")
        score = parse_handling(source)
        if score.intervals(report["performance_seconds"]) != report["events"]:
            raise ValueError(f"{name} timeline does not match the score")
        if score.digits and not report["hand_rig"].get("independent", {}).get("passed"):
            raise ValueError(f"{name} has no verified digit motion")
        checked_digits(take/"asset.glb", report, info)
        checked_garment(report, info)
        from text2model_forge.asset_language.program import Program
        bound = Program.model_validate_json((build/"program.json").read_bytes())
        if bound.revision != rig["revision"]:
            raise ValueError(f"{name} body score changed after baking")
        performance = read_performance(take, report, bound.revision)
        design = None
        if performance:
            compiled = Program.model_validate_json((take/"program.json").read_bytes())
            if compiled.revision != report["revision"] or compiled.asset != name:
                raise ValueError(f"{name} generated score changed since import")
            if "actor_sha256" in report["performance"]:
                from text2model_forge.asset_language.performance import _bind, _parse
                from text2model_forge.asset_language.syntax import parse
                raw = (take/"actor.forge").read_bytes()
                design = raw.decode("utf-8")
                if (hashlib.sha256(raw).hexdigest() != report["performance"]["actor_sha256"]
                        or _bind(bound, _parse(performance["source"])[0], design=parse(design)) != compiled):
                    raise ValueError(f"{name} actor declaration changed since binding")
            cloth = [p for p in compiled.parts if p.kind=="cloth"]
            if cloth and (not design or not report.get("cape", {}).get("passed")):
                raise ValueError(f"{name} needs a verified cloth solve")
            actions = performance["phases"]
        else:
            phases, seconds = bound.motion_phases()
            if abs(seconds-report["performance_seconds"]) > 1e-5:
                raise ValueError(f"{name} body clock differs from the saved handling take")
            actions = [dict(id=p.name, action=p.intent.action, start=p.start_fraction,
                            end=p.end_fraction) for p in phases]
        program = bound.model_dump()
        part = next(p for p in bound.parts if p.id == report["part"])
        people[name] = dict(id=name, label=item["label"], score=source, part=report["part"], shape=part.shape,
                            design=design, cape=report.get("cape") is not None, measures=measured_motion(report),
                            actions=actions, performance=performance, revision=bound.revision,
                            sourceDigest=rig["asset_sha256"],
                            hand=report["socket"], handRig=report.get("hand_rig", {}),
                            releaseOverlap=report.get("drop", {}).get("overlap_s"),
                            buildSeconds=report["performance_seconds"],
                            events=report["events"], clipSeconds=report["seconds"],
                            brief=program["brief"], prompt=program["parts"][0]["shape"],
                            travel=info["maxFingerTravel"], grip=report["carried_error_m"],
                            samples=info["samples"], engine=info["unity"])
        builds[name] = build
    if not people or not all(f.is_file() for f in assets.values()):
        raise ValueError("missing actor or player resources")
    return assets, people, builds


def measured_motion(report):
    """Expose measured quantities even when the score sets no extra limit."""
    route = report.get("performance", {}).get("route", {})
    quantities = []
    def metric(label, value, unit):
        if value is not None:
            quantities.append(dict(label=label, value=value, unit=unit))
    metric("Free wrist peak", route.get("actions", {}).get("free_wrist", {}).get("peak_deg"), "°")
    metric("Impact edge error", route.get("carry", {}).get("max_edge_error_deg"), "°")
    if report.get("cape"):
        metric("Cape stretch", 100*report["cape"]["contact"]["max_stretch_fraction"], "%")
    return quantities


def checked_garment(report, info):
    """Compare the Unity import to the surface and solver that produced this specific GLB."""
    cloth = info.get("cloth", [])
    cape = report.get("cape")
    if cape is None and not cloth:
        return
    if (not cape or not cape.get("passed") or cape.get("sha256") != report["asset_sha256"]
            or len(cloth) != 1 or cloth[0]["name"] != cape["part"]
            or cloth[0]["vertices"] != cape["vertices"] or cloth[0]["shapes"] != cape["morph_targets"]
            or cloth[0]["fixedVertices"] != cape["collar"]["pins"] or not cloth[0]["peakTravel"] > 0):
        raise ValueError("Unity garment does not match the verified moving surface")


def import_edit(editor, workspace, glb, actor, report):
    """Run the local headless importer on compiler output only."""
    script = (Path(__file__).resolve().parents[1] / "examples/asset-language/unity/Build-ForgeViewer.ps1")
    name = actor["id"]
    args = ["pwsh", "-NoProfile", "-NonInteractive", "-File", str(script), "-Editor", str(editor),
            "-Destination", str(workspace), "-Name", name, "-Model", str(glb), "-Socket", actor["hand"],
            "-Weapon", actor["part"]]
    if report["hand_rig"]["joints"]:
        args.append("-Articulated")
    if report.get("cape"):
        args.append("-Cloth")
    def run_editor():
        return subprocess.run(args, capture_output=True,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    log = workspace/(name+".log")
    before = log.stat().st_mtime_ns if log.exists() else None
    run = run_editor()
    if run.returncode and log.is_file() and log.stat().st_mtime_ns != before:
        diagnostics = log.read_text(errors="replace")
        if ("IPCStream (Upm-" in diagnostics and "IPC stream failed" in diagnostics
                and "Cancelled resolving packages" in diagnostics):
            shutil.copyfile(log, workspace/(name+"-package-disconnect.log"))
            run = run_editor()
    if run.returncode:
        print(run.stderr.decode(errors="replace")[-1500:], flush=True)
        raise ValueError("Unity rejected the edit. The previous take is still loaded.")
    root = workspace/"Web"/"models"
    info = json.loads((root/(name+".json")).read_text(encoding="utf-8-sig"))
    bundle = root/(name+".bundle")
    if not (info["passed"] and info["sourceSha256"] == report["asset_sha256"] == digest(glb)
            and info["bundleSha256"] == digest(bundle)):
        raise ValueError("Unity did not import the selected edit")
    checked_digits(glb, report, info)
    checked_garment(report, info)
    return info, bundle


def compile_route(request, builds):
    """The browser supplies directions and an actor ID, never a path or executable code."""
    from text2model_forge.asset_language.flight import preview
    from text2model_forge.asset_language.locomotion import directions
    from text2model_forge.asset_language.navigation import humanoid
    from text2model_forge.asset_language.syntax import parse, read

    key, code = request["id"], request["code"]
    if not isinstance(code, str) or not 0 < len(code) <= 1000 or key != "@drake" and key not in builds:
        raise ValueError("Choose a listed character and enter one ground route.")
    folder = Path(__file__).resolve().parents[1]/"examples/asset-language/locomotion"
    template = folder/("dragon.forge" if key == "@drake" else "person.forge")
    rows = [row.strip() for row in code.strip().splitlines() if row.strip()]
    if rows and all(row.split()[0] in {"walk","turn"} for row in rows) and " body " in rows[0]:
        prefix = template.read_text(encoding="utf-8").split("\nwalk ", 1)[0]
        program = parse(prefix+"\n"+"\n".join(rows))
    else:
        program = directions(code, read(template))
    if program.motion_phases()[1] > 20:
        raise ValueError("Keep browser previews under 20 seconds.")
    carry = request.get("carry", False)
    if type(carry) is not bool or carry and key == "@drake":
        raise ValueError("A fitted hand and a saved rigid mount are required to carry a prop.")
    data, result = preview(program) if key=="@drake" else humanoid(program, builds[key], carry=carry)
    route = result["route"]
    stats = {k: route[k] for k in ("path_bounds_m","final_heading_deg","travel_m","min_support")}
    return data, dict(stats, seconds=program.motion_phases()[1], carry=route.get("carry"))


def compile_edit(build, actor, code, score, body, output):
    """Compile from the actor's frozen binding, never the preceding edited GLB."""
    if digest(build/"asset.glb") != actor["sourceDigest"]:
        raise ValueError("The binding changed. Restart the motion studio with the matching build.")
    if body:
        from text2model_forge.asset_language.performance import compile_performance

        result = compile_performance(body["source"], build, output, handling=code, actor=actor.get("design"))
    else:
        from text2model_forge.asset_language.handling import compile_handling

        script = output.parent/"handling.forge"
        script.write_text(code, encoding="utf-8")
        result = compile_handling(script, build, output)
    if result["status"] == "blocked":
        failed = [r["metric"] for r in result.get("performance", {}).get("constraints", [])
                  if not r["passed"]]
        raise ValueError("Required limits exceeded for "+", ".join(failed) if failed
                         else "The edited motion failed the contact, joint or finger checks.")
    if (result["status"] != "unreviewed" or result["asset"] != actor["id"]
            or result["socket"] != actor["hand"] or result["part"] != actor["part"]
            or result["source_sha256"] != actor["sourceDigest"] or not result["contact"]["passed"]
            or result["asset_sha256"] != digest(output/"asset.glb")
            or parse_handling((output/"handling.forge").read_text(encoding="utf-8-sig")) != score
            or result["events"] != score.intervals(result["performance_seconds"])):
        raise ValueError("The edited take does not match the selected character and grip.")
    if not same_motion(read_performance(output, result, actor["revision"]), body):
        raise ValueError("The compiler returned a different performance.")
    if score.digits:
        from scripts.check_handle_contact import check

        if not check(output)["passed"]:
            raise ValueError("The edited grip failed the carry or wrist seam check.")
    return result


class Takes:
    """Only publish a new take after its complete import. Keep one previous take for recovery."""

    def __init__(self, assets, people, builds, editor, workspace):
        self.assets = assets
        self.builds = builds
        self.editor = editor
        self.workspace = workspace
        self.history = {name: [] for name in people}

    def submit(self, actor, request, exporting, output):
        name = actor["id"]
        score, body, events = read_request(request, actor)
        history = self.history[name]
        original = dict(bundle=f"models/{name}.bundle", score=parse_handling(actor["score"]),
                        performance=actor["performance"], glb=self.assets[f"/{name}.glb"])
        selected = request.get("bundle", original["bundle"])
        options = [original, *history]
        loaded = next((row for row in options if row["bundle"] == selected), None)
        if not exporting:
            if not loaded:
                raise ValueError("Preview expired. Reset the character to reload the original clip.")
            # Changing the handling clock changes the boundary conditions of
            # a dynamic surface, even if the wrist path itself is unchanged.
            can_retime = not actor.get("cape") and retiming_only(
                score, loaded["score"], first_clear=body is not None)
            if same_motion(loaded["performance"], body) and (loaded["score"] == score or can_retime):
                return dict(events=events)
        # A grip alone cannot identify a take. Two actions may share the same hand timing.
        cached = next((row for row in options if row["score"] == score
                       and same_motion(row["performance"], body)), None)
        if cached:
            if exporting:
                return cached["glb"]
            return cached.get("review") or dict(actor, bundle=original["bundle"])
        if not exporting and self.editor is None:
            return dict(error="Save GLB to compile the edited take.", bake=True)
        result = compile_edit(self.builds[name], actor, request["code"], score, body, output)
        glb = output/"asset.glb"
        if exporting:
            return glb
        info, bundle = import_edit(self.editor, self.workspace, glb, actor, result)
        performance = read_performance(output, result, actor["revision"])
        token = "edit_"+name+"_"+info["bundleSha256"][:16]
        path = "models/"+token+".bundle"
        local = self.workspace/(token+".bundle")
        saved = self.workspace/(token+".glb")
        report = self.workspace/(token+".json")
        shutil.copyfile(bundle, local)
        shutil.copyfile(glb, saved)
        shutil.copyfile(output/"handling.json", report)
        self.assets["/unity/"+path] = local
        self.assets["/"+report.name] = report
        review = dict(events=result["events"], bundle=path, handRig=result["hand_rig"], measures=measured_motion(result),
                      releaseOverlap=result.get("drop", {}).get("overlap_s"),
                      clipSeconds=result["seconds"], samples=info["samples"],
                      travel=info["maxFingerTravel"], grip=result["carried_error_m"],
                      report="/"+report.name, performance=performance,
                      buildSeconds=result["performance_seconds"],
                      actions=performance["phases"] if performance else actor["actions"])
        entry = dict(bundle=path, score=score, glb=saved, performance=performance, review=review)
        if loaded in history:
            history.remove(loaded)
            history.insert(0, loaded)
        self.history[name] = [entry, *[row for row in history if row["bundle"] != path][:1]]
        for old in history:
            if old["bundle"] == path or old in self.history[name]:
                continue
            for f in (self.assets.pop("/unity/"+old["bundle"]), old["glb"],
                      self.assets.pop(old["review"]["report"])):
                try:
                    f.unlink(missing_ok=True)
                except PermissionError:
                    pass  # An active download still holds this file.
        return review


def serve(manifest, port, editor=None, workspace=None):
    from scripts.anatomy_studio import evaluate, examples

    assets, people, builds = session(manifest) if manifest is not None else ({}, {}, {})
    root = Path(__file__).with_name("anatomy_web")
    for f in ("index.html", "studio.css", "app.js"):
        assets["/anatomy/"+f] = root/f
    assets["/anatomy/"] = assets["/anatomy"] = root/"index.html"
    assets["/routes/"] = root.with_name("handling_web")/"routes.html"
    assets["/routes/viewer.js"] = root.parents[1]/"resources/static/model-viewer-4.4.0.min.js"
    if not people:
        assets["/"] = root/"index.html"
        if editor is not None:
            raise ValueError("--editor requires a saved actor manifest")
    lock = threading.Lock()
    if editor is not None:
        if not editor.is_file() or not shutil.which("pwsh"):
            raise ValueError("local Unity Editor and PowerShell 7 required")
        workspace = (workspace or manifest.parent/"edit-cache").resolve()
        if workspace == (assets["/unity/index.html"].parent.parent).resolve():
            raise ValueError("use a separate project for edited takes")
    for actor in people.values():
        actor["rebuild"] = editor is not None
    takes = Takes(assets, people, builds, editor, workspace)

    class Studio(BaseHTTPRequestHandler):
        def respond(self, mime, size, status=200, route=None):
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(size))
            if route is not None:
                self.send_header("X-Route", json.dumps(route, allow_nan=False))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.end_headers()

        def data(self, payload, status=200):
            raw = json.dumps(payload, allow_nan=False).encode()
            self.respond("application/json", len(raw), status)
            self.wfile.write(raw)

        def allowed(self):
            return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

        def file(self, path):
            mime = {".js":"text/javascript", ".wasm":"application/wasm", ".css":"text/css",
                    ".html":"text/html; charset=utf-8", ".png":"image/png", ".glb":"model/gltf-binary",
                    ".json":"application/json"}.get(path.suffix, "application/octet-stream")
            with path.open("rb") as stream:
                self.respond(mime, path.stat().st_size)
                shutil.copyfileobj(stream, self.wfile)

        def do_GET(self):
            if not self.allowed():
                return self.send_error(403)
            route = urlsplit(self.path).path
            if route == "/actors":
                return self.data(people)
            if route == "/anatomy/examples":
                return self.data(list(examples()))
            target = assets.get(route)
            if target is None:
                return self.send_error(404)
            try:
                self.file(target)
            except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
                pass

        def do_POST(self):
            if (not self.allowed() or self.headers.get("Origin") != "http://"+self.headers["Host"]
                    or self.headers.get("Content-Type") != "application/json"
                    or self.path not in ("/apply", "/compile", "/performance/check", "/anatomy/preview",
                                         "/anatomy/export", "/routes/preview")):
                return self.send_error(403)
            try:
                length = int(self.headers["Content-Length"] or 0)
                anatomy = self.path.startswith("/anatomy/")
                if not 0 < length <= (2_000_000 if anatomy else 32_768):
                    raise ValueError("invalid request size")
                request = json.loads(self.rfile.read(length))
                if not isinstance(request, dict):
                    raise ValueError("Expected a request object.")
                if self.path == "/routes/preview":
                    if not lock.acquire(blocking=False):
                        return self.data({"error":"Another build is running."}, 409)
                    try:
                        data, stats = compile_route(request, builds)
                    finally:
                        lock.release()
                    self.respond("model/gltf-binary", len(data), route=stats)
                    self.wfile.write(data)
                    return
                if anatomy:
                    if not lock.acquire(blocking=False):
                        return self.data({"error":"Another build is running."}, 409)
                    try:
                        output = evaluate(request, export=self.path.endswith("/export"))
                        if isinstance(output, bytes):
                            self.respond("model/gltf-binary", len(output))
                            self.wfile.write(output)
                            return
                        return self.data(output)
                    finally:
                        lock.release()
                name, code = request["id"], request["code"]
                if name not in people or not isinstance(code, str):
                    raise ValueError("unknown actor or invalid score")
                actor = people[name]
                if self.path == "/performance/check":
                    _, body, events = read_request(request, actor)
                    return self.data(dict(performance=body, events=events))
                # An immediate Save after Apply must see a committed take, never
                # a busy lock held by the previous response or temporary cleanup.
                with ExitStack() as files:
                    if not lock.acquire(blocking=False):
                        return self.data({"error":"Another build is running."}, 409)
                    try:
                        tmp = files.enter_context(tempfile.TemporaryDirectory())
                        result = takes.submit(actor, request, self.path == "/compile", Path(tmp)/"edited")
                        if isinstance(result, Path):
                            stream = files.enter_context(result.open("rb"))
                            length = result.stat().st_size
                    finally:
                        lock.release()
                    if isinstance(result, Path):
                        self.respond("model/gltf-binary", length)
                        return shutil.copyfileobj(stream, self.wfile)
                    return self.data(result, 409 if result.get("bake") else 200)
            except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
                self.data({"error": str(error)}, 400)

    with ThreadingHTTPServer(("127.0.0.1", port), Studio) as server:
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path, nargs="?", help="optional saved Unity actors alongside the joint inspector")
    parser.add_argument("--port", type=int, default=8764)
    parser.add_argument("--editor", type=Path, help="enable local Unity imports for performance and grip edits")
    parser.add_argument("--workspace", type=Path, help="isolated Unity import cache for edits")
    args = parser.parse_args()
    serve(args.manifest, args.port, args.editor, args.workspace)
