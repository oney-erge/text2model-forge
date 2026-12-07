"""The D6 loop: generate, synthesize, judge (code, then eyes, twice), repair; keep the best (11A).

``run_brief`` makes one clip for one brief within a round budget. ``run_briefs`` runs a list of briefs into
an output folder and resumes where it stopped:

    <out>/attempts/<brief>.json            every round: program, problems, code numbers, visual verdicts
    <out>/accepted/<family>/<action>/<brief>.npz  + .json (program, lineage) + .gif
    <out>/rejected/<family>/<action>/<brief>.npz  + .json (best attempt, last issues) + .gif
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

import numpy as np

from ...articulation.contracts import ArticulationSpec
from ...articulation.motion import MotionClip
from .briefs import STYLE_LOOK, Brief, choices, examples_for, style_choices
from .engine import BaseResolver, synthesize
from .judge import Verdict, feature_vector, judge
from .llm import call, extract_json, generator_messages, issue_lines, judge_messages, parse_verdict
from .program import parse, validate
from .render import contact_sheet, gif
from .rigs import make_rig, subject_key


class Chat(Protocol):
    model: str

    def chat(self, messages: list[dict], **kwargs) -> str: ...


@dataclass
class Attempt:
    round: int
    program: str
    problems: list[str] = field(default_factory=list)
    code: dict | None = None
    visual: list[dict] = field(default_factory=list)
    report: dict | None = None
    seconds: float = 0.0

    @property
    def score(self) -> float:
        if self.problems or self.code is None:
            return -1.0
        visual = max((v.get("score", 1) for v in self.visual), default=0)
        return (10.0 if self.code.get("passed") else 0.0) + visual


def save_clip(path: Path, spec: ArticulationSpec, clip: MotionClip, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, spec_json=np.array(spec.model_dump_json()), joint_ids=np.array(clip.joint_ids),
                        rotations=clip.rotations.astype(np.float32), root_translation=clip.root_translation.astype(np.float32),
                        fps=np.array(clip.fps, dtype=np.float32))
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


def load_clip(path: Path) -> tuple[ArticulationSpec, MotionClip]:
    with np.load(path, allow_pickle=False) as data:
        spec = ArticulationSpec.model_validate_json(str(data["spec_json"]))
        clip = MotionClip(fps=float(data["fps"]), joint_ids=[str(x) for x in data["joint_ids"]],
                          rotations=data["rotations"].astype(np.float64),
                          root_translation=data["root_translation"].astype(np.float64), name=path.stem)
    return spec, clip


def run_brief(brief: Brief, generator: Chat, judges: list[Chat], *, work: Path, rounds: int = 4,
              accepted: list[np.ndarray] | None = None, resolve: BaseResolver | None = None,
              log: Callable[[str], None] = print) -> dict:
    """One brief through the loop. Accepted means: code judge passes, and every judge in ``judges`` passes
    (two looks; a single judge looks twice, at layouts a and b)."""
    spec = make_rig(brief.family, seed=brief.rig_seed, subject=brief.subject or None)
    shape = subject_key(brief.subject) if brief.subject else None
    rig_id = f"template:{brief.family}:{brief.rig_seed}" + (f":{shape}" if shape else "")
    looks = [(judges[0], "a"), (judges[1] if len(judges) > 1 else judges[0], "b")]
    feedback: list[dict] = []
    attempts: list[Attempt] = []
    best: tuple[Attempt, MotionClip] | None = None
    for n in range(1, rounds + 1):
        started = time.monotonic()
        reply = call(generator, generator_messages(brief.text, spec, rig_id, examples_for(brief), feedback,
                                                variation=brief.variation),
                     others=judges)
        text = extract_json(reply)
        program, problems = parse(text)
        if program is not None:
            problems += validate(program, spec)
        attempt = Attempt(round=n, program=text, problems=problems)
        attempts.append(attempt)
        if problems:
            feedback.append({"program": text, "issues": problems})
            log(f"  {brief.id} round {n}: program problems: {problems[:2]}")
            attempt.seconds = time.monotonic() - started
            continue
        try:
            clip, report = synthesize(program, spec, resolve=resolve)
        except Exception as error:  # an engine failure on a valid program is a finding, not a crash
            attempt.problems = [f"the program could not be built: {error}"]
            feedback.append({"program": text, "issues": attempt.problems})
            continue
        verdict: Verdict = judge(spec, clip, action=brief.action, in_place=brief.in_place, report=report, accepted=accepted,
                                 style=brief.style, grip=brief.grip)
        attempt.code = {"passed": verdict.passed, "checks": verdict.checks, "numbers": verdict.numbers, "issues": verdict.issues}
        attempt.report = report.as_dict()
        issues = list(verdict.issues)
        if verdict.passed:
            for model, layout in looks:
                sheet = contact_sheet(spec, clip, work / brief.id / f"r{n}_{layout}.png", title=brief.text, layout=layout)
                options, answer = choices(brief, salt=f"{n}{layout}")
                style_options, style_answer = style_choices(brief, salt=f"{n}{layout}")
                seen = parse_verdict(call(model, judge_messages(brief.family, verdict.summary(), [sheet], options, style_options),
                                          others=[generator, *judges], temperature=0.0), answer=answer,
                                     style_answer=style_answer)
                seen["model"], seen["layout"], seen["options"], seen["answer"] = model.model, layout, options, answer
                if style_answer:
                    seen["style_options"], seen["style_answer"] = style_options, style_answer
                attempt.visual.append(seen)
                if seen["verdict"] != "pass":
                    if not seen["matches_brief"]:
                        picked = "ABCDEFG".find(seen["choice"])
                        named = options[picked] if 0 <= picked < len(options) else "nothing it could name"
                        issues.append(f"the judge saw '{seen['action_seen']}' and named it '{named}', not the brief's action")
                    elif seen.get("style_matches") is False:
                        picked = "ABCDEFG".find(seen["style_choice"])
                        named = style_options[picked] if 0 <= picked < len(style_options) else "nothing it could name"
                        issues.append(f"the judge read the style as '{named}', not '{STYLE_LOOK[brief.style]}': "
                                      "follow the style line of the variation more clearly")
                    issues += issue_lines(seen)
                    break
        attempt.seconds = time.monotonic() - started
        if best is None or attempt.score > best[0].score:
            best = (attempt, clip)
        accepted_now = verdict.passed and len(attempt.visual) == 2 and all(v["verdict"] == "pass" for v in attempt.visual)
        log(f"  {brief.id} round {n}: code {'pass' if verdict.passed else 'fail'}"
            + "".join(f", judge {v['layout']} {v['verdict']} ({v['score']})" for v in attempt.visual)
            + (f": {issues[0][:160]}" if issues and not accepted_now else ""))
        if accepted_now:
            return {"accepted": True, "attempts": attempts, "best": best, "spec": spec}
        feedback.append({"program": text, "issues": issues or ["the judges did not pass it; make the action clearer"]})
    return {"accepted": False, "attempts": attempts, "best": best, "spec": spec}


def _lineage(brief: Brief, result: dict, generator: Chat, judges: list[Chat]) -> dict:
    attempt = result["best"][0] if result["best"] else result["attempts"][-1]
    return {"brief": brief.as_dict(), "program": attempt.program,
            "synthetic": {"kind": "llm-edit" if '"base"' in attempt.program and '"base": null' not in attempt.program
                          else "llm-program",
                          "program_sha256": hashlib.sha256(attempt.program.encode()).hexdigest(),
                          "generator": generator.model, "judges": sorted({j.model for j in judges}),
                          "rounds": len(result["attempts"]), "code": attempt.code, "visual": attempt.visual,
                          "synth_report": attempt.report},
            "licence": "first-party synthetic (generator and judge outputs: Apache-2.0 models)"}


def run_briefs(briefs: list[Brief], out: Path, generator: Chat, judges: list[Chat], *, rounds: int = 4,
               resolve: BaseResolver | None = None, log: Callable[[str], None] | None = None) -> dict:
    log = log or (lambda message: print(message, flush=True))
    out = Path(out)
    (out / "attempts").mkdir(parents=True, exist_ok=True)
    accepted_features: dict[tuple[str, str], list[np.ndarray]] = {}
    for path in (out / "accepted").glob("*/*/*.npz"):
        spec, clip = load_clip(path)
        accepted_features.setdefault((path.parent.parent.name, path.parent.name), []).append(feature_vector(spec, clip))
    totals = {"accepted": 0, "rejected": 0, "skipped": 0}
    for number, brief in enumerate(briefs, 1):
        record = out / "attempts" / f"{brief.id}.json"
        if record.exists():
            totals["skipped"] += 1
            continue
        log(f"[{number}/{len(briefs)}] {brief.text}  ({brief.family}/{brief.action})")
        cell = (brief.family, brief.action)
        try:
            result = run_brief(brief, generator, judges, work=out / "work", rounds=rounds,
                               accepted=accepted_features.get(cell), resolve=resolve, log=log)
        except RuntimeError as error:  # a model server failed: stop here; the next run resumes at this brief
            log(f"stopped at {brief.id}: {error}")
            totals["stopped"] = brief.id
            break
        lineage = _lineage(brief, result, generator, judges)
        if result["best"] is not None:
            attempt, clip = result["best"]
            folder = "accepted" if result["accepted"] else "rejected"
            target = out / folder / brief.family / brief.action / f"{brief.id}.npz"
            if not result["accepted"]:
                lineage["last_issues"] = (attempt.code or {}).get("issues", []) + [
                    line for v in attempt.visual for line in issue_lines(v)]
            save_clip(target, result["spec"], clip, lineage)
            gif(result["spec"], clip, target.with_suffix(".gif"), title=brief.text)
            if result["accepted"]:
                accepted_features.setdefault(cell, []).append(feature_vector(result["spec"], clip))
        totals["accepted" if result["accepted"] else "rejected"] += 1
        record.write_text(json.dumps({"brief": brief.as_dict(), "accepted": result["accepted"],
                                      "attempts": [a.__dict__ for a in result["attempts"]]}, indent=1, default=str),
                          encoding="utf-8")
    log(f"done: {totals}")
    return totals
