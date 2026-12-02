"""One self-contained HTML page per run: every stage, what the judge saw and said, who decided, what the optimizer
changed, and whether the result fits its budget. It is the debugging view, a shareable artifact, and the unit a
gallery is built from.

``build_run_report`` returns a string; ``asset_url`` maps a run-relative evidence path to whatever URL the caller can
serve it at (Studio's ``/artifact/`` route, or a path inside an exported bundle).
"""
from __future__ import annotations

import html
import json
from datetime import datetime
from pathlib import Path
from typing import Callable

from .autonomy import release_status
from .requirements import summarize
from .run_policy import budget_report
from .studio_models import StudioRun, StudioStageState

_STATE_CLASS = {
    "approved": "ok",
    "completed": "ok",
    "skipped": "muted",
    "awaiting_review": "warn",
    "running": "info",
    "rejected": "warn",
    "failed": "bad",
    "blocked": "bad",
    "pending": "muted",
}

_CSS = """
:root{--bg:#f4f7f7;--surface:#fff;--ink:#14212a;--muted:#56676e;--line:#d3dee1;--accent:#b9481b;--ok:#2b7a47;--warn:#8c6200;--bad:#b2342a;--info:#2c6a87;
--okb:#dcf1e3;--warnb:#f7ebcd;--badb:#f8dfdc;--infob:#dcecf3;--mutedb:#e7eef0}
@media (prefers-color-scheme:dark){:root{--bg:#0a0e11;--surface:#11181c;--ink:#f1ece4;--muted:#95a4a9;--line:#2c3c44;--accent:#ec6f3d;--ok:#74c98b;--warn:#e2b551;--bad:#f07a70;--info:#6eb0cd;
--okb:#15301f;--warnb:#362a12;--badb:#3c1d1b;--infob:#16303b;--mutedb:#1d292f}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:62rem;margin:0 auto;padding:24px 16px 64px;display:flex;flex-direction:column;gap:22px}
h1{font-size:1.8rem;line-height:1.15;margin:0}h2{font-size:1.15rem;margin:0 0 8px}h3{font-size:1rem;margin:0}
.sub{color:var(--muted);margin:4px 0 0}.pill{display:inline-block;font:600 11.5px/1 ui-monospace,Consolas,monospace;padding:4px 8px;border-radius:999px;margin-right:6px}
.ok{background:var(--okb);color:var(--ok)}.warn{background:var(--warnb);color:var(--warn)}.bad{background:var(--badb);color:var(--bad)}.info{background:var(--infob);color:var(--info)}.muted{background:var(--mutedb);color:var(--muted)}
.card{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.stage{display:flex;flex-direction:column;gap:8px}.row{display:flex;flex-wrap:wrap;gap:8px;align-items:center;justify-content:space-between}
table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line);vertical-align:top}th{font-size:12px;color:var(--muted)}
.scroll{overflow-x:auto}.thumbs{display:flex;flex-wrap:wrap;gap:8px}.thumbs a{display:block}.thumbs img{height:120px;max-width:100%;border:1px solid var(--line);border-radius:6px;background:#888}
.mono{font:12.5px/1.4 ui-monospace,Consolas,monospace}.quote{border-left:3px solid var(--line);padding-left:10px;color:var(--muted)}
ul{margin:4px 0;padding-left:1.2rem}
"""


def _e(value: object) -> str:
    return html.escape("" if value is None else str(value))


def _pill(label: str, kind: str | None = None) -> str:
    return f'<span class="pill {kind or _STATE_CLASS.get(label, "muted")}">{_e(label)}</span>'


def _duration(stage: StudioStageState) -> str:
    if stage.started_at and stage.finished_at:
        seconds = (stage.finished_at - stage.started_at).total_seconds()
        return f"{seconds / 60:.1f} min" if seconds >= 90 else f"{seconds:.0f} s"
    return ""


def _decision_rows(stage: StudioStageState) -> str:
    if not stage.human_decisions:
        return ""
    rows = []
    for item in stage.human_decisions:
        who = {"ai_judge": "AI judge", "agent": "AI agent"}.get(item.actor, "Person")
        extra = []
        if item.actor == "ai_judge":
            extra.append(f"{_e(item.judge_model)} · confidence {item.judge_confidence:.2f}" if item.judge_confidence is not None else _e(item.judge_model))
            if item.needs_attention:
                extra.append("needs attention")
        overrides = f'<div class="mono">{_e(json.dumps(item.overrides, sort_keys=True))}</div>' if item.overrides else ""
        rows.append(
            f"<tr><td>{_pill(who, 'ok' if item.actor == 'human' else 'info')}</td><td>{_e(item.decision)}</td>"
            f"<td>{_e(item.comment)}{overrides}<div class='sub'>{' · '.join(extra)}</div></td></tr>"
        )
    return f'<div class="scroll"><table><tr><th>By</th><th>Decision</th><th>Comment</th></tr>{"".join(rows)}</table></div>'


def _review_block(stage: StudioStageState) -> str:
    if not stage.qwen_reviews:
        return ""
    review = stage.qwen_reviews[-1]
    issues = "".join(f"<li>{_e(item)}</li>" for item in review.issues[:6])
    changes = "".join(f"<li>{_e(item)}</li>" for item in review.recommended_changes[:6])
    return (
        f'<div class="quote"><strong>Judge (attempt {review.iteration}, confidence {review.confidence:.2f}'
        f'{"" if review.hard_requirements_satisfied else ", hard requirements NOT met"}):</strong> {_e(review.summary)}'
        f'{f"<div>Issues:<ul>{issues}</ul></div>" if issues else ""}{f"<div>Suggested changes:<ul>{changes}</ul></div>" if changes else ""}</div>'
    )


def _proposals_block(stage: StudioStageState) -> str:
    if not stage.optimizer_proposals:
        return ""
    rows = "".join(
        f"<tr><td>{item.get('iteration', '')}</td><td class='mono'>{_e(item.get('operation_id'))}</td>"
        f"<td>{_e(item.get('root_cause'))}</td><td class='mono'>{_e(json.dumps(item.get('overrides', {}), sort_keys=True))}</td>"
        f"<td>{'applied' if item.get('applied') else 'advice only'}</td><td>{_e(item.get('diagnosis', ''))}</td></tr>"
        for item in stage.optimizer_proposals
    )
    return (
        "<h3>Optimizer proposals</h3><div class='scroll'><table><tr><th>After attempt</th><th>Operation</th><th>Cause</th>"
        f"<th>Settings</th><th></th><th>Diagnosis</th></tr>{rows}</table></div>"
    )


def _thumbs(run: StudioRun, stage: StudioStageState, asset_url: Callable[[str], str]) -> str:
    images = [item for item in stage.evidence if item.media_type.startswith("image/")][-8:]
    if not images:
        return ""
    cells = "".join(
        f'<a href="{_e(asset_url(item.relative_path))}"><img loading="lazy" alt="{_e(item.label)}" src="{_e(asset_url(item.relative_path))}"></a>'
        for item in images
    )
    return f'<div class="thumbs">{cells}</div>'


def _stage_card(run: StudioRun, stage: StudioStageState, asset_url: Callable[[str], str]) -> str:
    if stage.state == "skipped" and not stage.evidence:
        return f'<div class="card stage"><div class="row"><h3>{_e(stage.stage_id)} · {_e(stage.label)}</h3>{_pill("skipped")}</div><div class="sub">{_e(stage.message)}</div></div>'
    meta = [f"{stage.iteration} attempt{'s' if stage.iteration != 1 else ''}"]
    if _duration(stage):
        meta.append(_duration(stage) + " (last attempt)")
    if stage.gpu_total_gb:
        meta.append(f"GPU {stage.gpu_used_gb or 0:.1f}/{stage.gpu_total_gb:.0f} GB at last sample")
    metrics = {k: v for k, v in stage.metrics.items() if isinstance(v, (int, float, bool)) or (isinstance(v, str) and len(v) < 60)}
    metric_text = " · ".join(f"{_e(k)}={_e(v)}" for k, v in list(metrics.items())[:14])
    return (
        f'<div class="card stage"><div class="row"><h3>{_e(stage.stage_id)} · {_e(stage.label)}</h3>{_pill(stage.state)}</div>'
        f'<div class="sub">{_e(" · ".join(meta))}</div><div>{_e(stage.message)}</div>'
        f'{f"<div class=mono>{metric_text}</div>" if metric_text else ""}'
        f"{_thumbs(run, stage, asset_url)}{_review_block(stage)}{_decision_rows(stage)}{_proposals_block(stage)}"
        f'{f"<div class=sub>Error: {_e(stage.error)}</div>" if stage.error else ""}</div>'
    )


_VERDICT_WORDS = {"pass": "yes", "fail": "NO", "unknown": "unsure", "not_judged": "not judged"}


def requirements_block(run: StudioRun) -> str:
    """Each thing the user asked for and what the judge saw at every stage that can show it."""
    rows = summarize(run.requirements, run.stages)
    if not rows:
        return ""
    stages = [stage.stage_id for stage in run.stages if any(stage.stage_id in row["stages"] for row in rows)]
    head = "".join(f"<th>{_e(stage_id)}</th>" for stage_id in stages)
    body = []
    for row in rows:
        cells = "".join(
            f"<td>{_VERDICT_WORDS.get(row['stages'][s], '') if s in row['stages'] else '–'}</td>" for s in stages)
        note = f"<br><small>{_e(row['detail'][:200])}</small>" if row["latest"] != "pass" and row["detail"] else ""
        body.append(f"<tr><td>{_e(row['requirement'])}{note}</td><td><strong>{_VERDICT_WORDS[row['latest']]}</strong></td>"
                    f"{cells}</tr>")
    return (
        "<h2>Your requirements</h2><div class='scroll'><table><tr><th>You asked for</th><th>Latest</th>"
        f"{head}</tr>{''.join(body)}</table></div>"
    )


_REPAIR_WORDS = {"fixed": "fixed it", "not_fixed": "did not fix it", "inconclusive": "could not tell",
                 "pending": "not checked yet"}


def continuity_block(run: StudioRun) -> str:
    from .dossier import build_dossier
    findings = build_dossier(run).findings
    if not findings:
        return ""
    names = {item.id: item.text for item in run.requirements}
    rows = "".join(f"<tr><td>{_e(names.get(item.requirement_id, item.requirement_id))}</td>"
                   f"<td>{_e(item.kind)}</td><td>{_e(item.owner)}</td>"
                   f"<td>{_e(item.detail)}</td></tr>" for item in findings)
    return ("<h2>Where requirements changed</h2><div class='scroll'><table><tr>"
            f"<th>Requirement</th><th>Finding</th><th>First failing stage</th><th>Evidence</th></tr>{rows}</table></div>")


def repairs_block(run: StudioRun) -> str:
    """Every change made because a check failed, and what the next look found."""
    if not run.repairs:
        return ""
    wanted = {item.id: item.text for item in run.requirements}
    rows = "".join(
        f"<tr><td>{_e(wanted.get(item.target, item.target))}</td><td>{_e(item.stage_id)}</td>"
        f"<td>{_e(item.operation)}{f' (at {_e(item.owner)})' if item.owner else ''}</td>"
        f"<td>{_REPAIR_WORDS[item.outcome]}</td></tr>"
        for item in run.repairs)
    return ("<h2>What was changed and why</h2><div class='scroll'><table><tr><th>Failed check</th><th>Seen at</th>"
            f"<th>Change</th><th>Result</th></tr>{rows}</table></div>")


def _delivery_facts(run: StudioRun) -> dict[str, object]:
    delivery = next((item for item in reversed(run.stage("D9").evidence) if item.metrics.get("role") == "candidate_runtime_glb"), None)
    if delivery is None:
        return {"triangles": None, "bytes": None}
    triangles, size = delivery.metrics.get("triangles"), delivery.metrics.get("glb_bytes")
    return {"triangles": triangles if isinstance(triangles, int) else None, "bytes": size if isinstance(size, int) else None}


def build_run_report(run: StudioRun, asset_url: Callable[[str], str] | None = None) -> str:
    asset_url = asset_url or (lambda relative: relative)
    status = release_status(run)
    facts = _delivery_facts(run)
    budget = budget_report(run.budgets, run.intended_use, triangles=facts["triangles"], glb_bytes=facts["bytes"])  # type: ignore[arg-type]
    badges = [
        _pill(run.state),
        _pill(f"autonomy {run.autonomy.level} · {run.autonomy.level_name}", "info"),
        _pill("optimizer on" if run.optimizer.enabled else "optimizer off", "info" if run.optimizer.enabled else "muted"),
    ]
    if status["final_approved"]:
        badges.append(_pill("releasable" if status["release_eligible"] else "awaiting human confirmation", "ok" if status["release_eligible"] else "warn"))
    if status["needs_attention_stages"]:
        badges.append(_pill("needs attention: " + ", ".join(status["needs_attention_stages"]), "warn"))
    if budget["within_budget"] is False:
        badges.append(_pill("over budget", "bad"))
    release = ""
    if status["final_approved"]:
        who = {"ai_judge": "the AI judge", "agent": "an AI agent"}.get(str(status["final_approved_by"]))
        if who is None:
            text = "final approval by a person"
        elif not status["release_eligible"]:
            text = str(status["reason"])
        elif run.release_confirmed_by:
            text = f"final approval by {who}, confirmed for release by {run.release_confirmed_by}"
        else:
            text = f"final approval by {who}; this run's policy does not require a person to confirm it"
        release = f'<div class="card"><strong>Release:</strong> {_e(text)}</div>'
    spec = run.spec
    summary = f"{_e(spec.asset_kind)} · {_e(spec.behavior)}" if spec else ""
    budget_html = (
        f'<div class="card"><strong>Output budget:</strong> '
        f'{"within budget" if budget["within_budget"] else "not measured: no delivered model" if budget["within_budget"] is None else _e(budget["budget_problems"])}'
        f' <span class="sub">({_e(budget["budget_max_triangles"] or "no")} triangles, {_e(budget["budget_max_glb_megabytes"] or "no")} MB limit)</span></div>'
    )
    stages = "".join(_stage_card(run, stage, asset_url) for stage in run.stages)
    continuity = continuity_block(run)
    generated = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")
    return (
        "<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
        f"<title>{_e(run.title)} · run report</title><style>{_CSS}</style></head><body><main>"
        f"<header><h1>{_e(run.title)}</h1><p class=sub>{_e(run.description)}</p>"
        f"<p class=sub>{summary} · run {_e(run.run_id)} · model {_e(run.model)} · source {_e((run.source_revision or 'unknown')[:10])}</p><div>{''.join(badges)}</div></header>"
        f"{release}{budget_html}"
        f"{f'<div class=card>{requirements_block(run)}</div>' if run.requirements else ''}"
        f"{f'<div class=card>{continuity}</div>' if continuity else ''}"
        f"{f'<div class=card>{repairs_block(run)}</div>' if run.repairs else ''}{stages}"
        f"<footer class=sub>Generated {generated}. Evidence is hash-bound in the run record; decisions are append-only.</footer>"
        "</main></body></html>"
    )


def write_run_report(run: StudioRun, destination: Path, asset_url: Callable[[str], str] | None = None) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(build_run_report(run, asset_url), encoding="utf-8")
    return destination
