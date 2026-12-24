"""Compile one score on multiple actors, then evaluate a common physical contract."""

import hashlib
import json
import math
from pathlib import Path
import re

from .retarget import fingerprint, retarget, roles
from .syntax import _rows, expanded_source, parse, read

UNITS = {"grip.rms": "arm", "blade.rms": "deg", "mount.drift": "mm",
         "sole.slip": "mm", "cloth.strain": "percent"}


def declarations(text):
    rows = iter(_rows(text))
    if next(rows, (0, "", []))[1:] != ("cast", ["1"]):
        raise ValueError("start with cast 1")
    actors, limits = [], {}
    for line, op, args in rows:
        if op == "perform" and len(args) == 1:
            actor, = args
            if actor == "all" or actor in actors or not re.fullmatch("[a-z][a-z0-9_]{0,47}", actor):
                raise ValueError(f"line {line}: invalid or duplicate actor")
            actors.append(actor)
        elif op == "limit" and len(args) == 4:
            name, metric, value, unit = args
            value = float(value)
            if (UNITS.get(metric) != unit or (name != "all" and name not in actors)
                    or not math.isfinite(value) or value < 0 or (name, metric) in limits):
                raise ValueError(f"line {line}: invalid or duplicate limit, expected {UNITS}")
            limits[name, metric] = value
        else:
            raise ValueError(f"line {line}: expected perform or limit")
    if not actors or not limits:
        raise ValueError("a cast needs actors and physical limits")
    return actors, limits


def _digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _engines(program, build, folder, digest, socket, cloth):
    evidence = _load(folder / "imports.json")
    if evidence["source_sha256"] != digest:
        raise ValueError("Unity results refer to another GLB")
    expected = {_digest(build / f"{mode}.glb") for mode in ("actions", "in-place")}
    runs = evidence["imports"]
    if len(runs) != 2 or {r["packageSha256"] for r in runs} != expected:
        raise ValueError("expected both matching Unity deliveries")
    slips = []
    for run in runs:
        if (run["sourceSha256"] != digest or run["passed"] is not True
                or run["sequence"]["passed"] is not True or len(run["clips"]) != len(program.phases)):
            raise ValueError("Unity sequence failed or incomplete")
        for phase, clip in zip(program.phases, run["clips"]):
            if (clip["clip"] != f"{program.asset}.{phase.id}" or clip["action"] != phase.action
                    or clip["attachmentSocket"] != socket or clip["clothPart"] != cloth
                    or (phase.action == "swing" and not clip["armedSwingChecked"])
                    or (phase.action == "jump" and not clip["jumpChecked"])):
                raise ValueError("Unity action or equipment mismatch")
            slip = clip["maxSoleSlipM"]
            if not math.isfinite(slip) or slip < 0:
                raise ValueError("invalid Unity foot slip")
            slips.append(slip)
    return max(slips)


def _path_metrics(path):
    metrics = {"grip.rms": path["rms_grip_error_m"] / path["arm_m"],
               "blade.rms": path["rms_aim_error_deg"]}
    if not all(math.isfinite(v) and v >= 0 for v in metrics.values()):
        raise ValueError("invalid path result")
    return metrics


def screen_path(script, actor, path):
    """Check only observable path limits before the expensive cloth and skin solves."""
    actors, limits = declarations(script.read_text(encoding="utf-8-sig"))
    if actor not in actors:
        raise ValueError(f"cast has no actor {actor}")
    metrics = _path_metrics(path)
    return evaluate(actor, metrics, {k: v for k, v in limits.items() if k[1] in metrics})


def _measure(program, build, review, unity):
    from .weapon_trace import read_path

    if read(build / "program.json") != program:
        raise ValueError("build does not match the compiled actor and score")
    data = (build / "asset.glb").read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    receipt = _load(build / "build.json")
    inspected = _load(review / "review.json")
    playback = inspected["playback"]
    role = roles(program)
    socket = next(p.socket for p in program.parts if p.id == role["weapon"])
    cloth = role.get("cloth")
    if (playback != _load(review / "playback.json")
            or playback["clip"] != program.asset or playback["prop"] != role["weapon"]
            or receipt["asset_sha256"] != digest or receipt["revision"] != program.revision
            or receipt["movement_sha256"] != fingerprint(program)
            or inspected["asset_sha256"] != digest or inspected["blockers"]
            or playback["source_sha256"] != digest or playback["blockers"]
            or playback["socket"] != socket or playback["cloth"] != cloth
            or playback["sample_fps"] < 240 or not inspected["grip"]["passed"]):
        raise ValueError("missing clean dense playback for this build")
    path = read_path(program, data, dense=True)
    if path["reasons"]:
        raise ValueError(", ".join(path["reasons"]))
    slip = _engines(program, build, unity, digest, socket, cloth or "")
    contacts = playback.get("walk_contacts") or {}
    if "max_slip_m" not in contacts or not math.isfinite(contacts["max_slip_m"]):
        raise ValueError("cast measurements require verified support windows")
    metrics = {
        **_path_metrics(path),
        "mount.drift": 1000 * playback["max_grip_drift_m"],
        "sole.slip": 1000 * max(slip, contacts["max_slip_m"]),
    }
    if cloth:
        post = inspected["post_export_cloth_collision"]
        if (not post or not post["accepted_for_preview"] or post["frames_with_triangle_overlap"]
                or post.get("frames_with_self_contact") != 0
                or post != receipt["cloth"][0]["surface_collision"]["post_export"]
                or receipt["cloth"][0]["sha256"] != digest):
            raise ValueError("missing clean cape playback")
        metrics["cloth.strain"] = 100 * post["max_edge_stretch_fraction"]
    if not all(math.isfinite(v) and v >= 0 for v in metrics.values()):
        raise ValueError("invalid physical result")
    return dict(asset_sha256=digest, socket=socket, cloth=cloth, metrics=metrics,
                worst=path["worst"], samples=playback["samples"])


def evaluate(actor, metrics, limits):
    checks = []
    for (name, metric), limit in limits.items():
        if name in ("all", actor):
            if metric not in metrics:
                raise ValueError(f"{actor} has no measurement for {metric}")
            value = metrics[metric]
            checks.append(dict(metric=metric, unit=UNITS[metric], limit=limit,
                               measured=value, excess=max(0., value-limit), passed=value <= limit))
    return checks


def cast(path: Path, score: Path, output: Path, takes):
    actors, limits = declarations(path.read_text(encoding="utf-8-sig"))
    inputs = {name: tuple(map(Path, places)) for name, *places in takes}
    if takes and (len(takes) != len(inputs) or set(inputs) != set(actors)):
        raise ValueError("supply one --take ACTOR BUILD REVIEW UNITY per actor")
    source = read(score)
    reports, blockers, files = {}, [], {}
    for actor in actors:
        template = path.with_name(actor + ".forge")
        if template.resolve().parent != path.resolve().parent:
            raise ValueError("actor must be beside the cast")
        target = read(template)
        if target.asset != actor or target.phases:
            raise ValueError(f"expected an actor-only template named {actor}")
        program = retarget(source, target)
        text = expanded_source(program, sparse=True)
        if parse(text) != program:
            raise ValueError("compiled performance failed round-trip")
        files[actor] = text
        reports[actor] = dict(revision=program.revision, roles=roles(program))
        if inputs:
            measured = _measure(program, *inputs[actor])
            checks = evaluate(actor, measured["metrics"], limits)
            reports[actor].update(measured, checks=checks)
            blockers.extend(f"{actor} exceeds {c['metric']}" for c in checks if not c["passed"])
    result = dict(status="blocked" if blockers else ("measured" if inputs else "compiled"),
                  movement_sha256=fingerprint(source), visual_approval=False, actors=reports,
                  blockers=blockers)
    output.mkdir(parents=True, exist_ok=False)
    for actor, text in files.items():
        (output / f"{actor}.forge").write_text(text, encoding="utf-8")
    (output / "cast.json").write_text(json.dumps(result, allow_nan=False, indent=2), encoding="utf-8")
    return result
