"""A Model Context Protocol server over stdio, so an agent can drive Text2Model Forge.

    text2model-forge mcp --workspace C:/Text2ModelForgeRuns

It exposes the same operations as Studio and the CLI, through the same store and coordinator, so a run an agent
starts shows up in Studio and every decision keeps its hash-bound, append-only record. Tools take typed arguments
only: an agent can ask for an asset, look at evidence and decide a gate, but it cannot run code, read arbitrary
files (evidence is served by id from inside the run) or relax a quality gate.

The protocol layer is deliberately small (JSON-RPC 2.0, newline-delimited) and has no third-party dependency.
``McpServer.handle`` is a pure function from one message to its reply, which is what the tests drive.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, TextIO

from .autonomy import release_status
from .export_bundle import NothingToExport, export_bundle
from .make import build_overrides, new_run_id
from .manifests import load_manifests, preflight
from .studio_application import StudioApplication
from .studio_models import StudioRun
from .studio_pipeline import StudioCoordinator
from .requirements import summarize
from .studio_store import StudioStore

SERVER_NAME = "text2model-forge"
LATEST_PROTOCOL = "2025-06-18"
SUPPORTED_PROTOCOLS = ("2025-06-18", "2025-03-26", "2024-11-05")
_MAX_IMAGE_BYTES = 25 * 1024 * 1024
_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


class ToolError(Exception):
    """A failure the agent should read and react to, reported as a tool result rather than a protocol error."""


def _schema(properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": required or [], "additionalProperties": False}


_RUN_ID = {"type": "string", "description": "A run id from create_asset or list_projects."}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "create_asset",
        "description": (
            "Start building a 3D asset from a plain-language brief (and optionally a reference image). Returns a run id "
            "immediately; the run continues in the background. Poll get_status, and decide any gate that list_gates shows "
            "waiting for a person."
        ),
        "inputSchema": _schema(
            {
                "description": {
                    "type": "string",
                    "minLength": 20,
                    "description": "What to make, in plain language. May be left out when image_path is given.",
                },
                "image_path": {"type": "string", "description": "Optional local reference image (png, jpg, webp; max 25 MB)."},
                "autonomy": {"type": "integer", "enum": [1, 2, 3], "description": "1 guided, 2 checkpoints (default), 3 autopilot."},
                "profile": {"type": "string", "description": "Configuration profile: simple (default), advanced, 8gb."},
                "intended_use": {
                    "type": "string",
                    "enum": ["Game-ready asset", "Animation or cinematic", "Visualization or prototype", "Research or evaluation"],
                },
                "must_have_features": {"type": "string", "maxLength": 1000},
                "animations": {"type": "array", "items": {"type": "string"}, "description": "Clip names, e.g. idle, walk."},
                "motions": {"type": "array", "maxItems": 8, "items": {"type": "string", "minLength": 3, "maxLength": 300},
                            "description": "Animations in everyday words, e.g. 'swing the sword twice, then raise the shield and "
                                           "block'; each becomes its own action in the GLB."},
                "optimizer": {"type": "boolean", "description": "Let the judge correct failed stages (default on)."},
            },
            [],
        ),
    },
    {
        "name": "get_status",
        "description": "State of one run: current stage, per-stage state and progress, waiting gates, and release status.",
        "inputSchema": _schema({"run_id": _RUN_ID}, ["run_id"]),
    },
    {
        "name": "explain_run",
        "description": "Read the selected-lineage requirement history, continuity findings, evidence hashes and repairs for a run.",
        "inputSchema": _schema({"run_id": _RUN_ID}, ["run_id"]),
    },
    {
        "name": "list_projects",
        "description": "Recent runs, newest first.",
        "inputSchema": _schema({"limit": {"type": "integer", "minimum": 1, "maximum": 100}}),
    },
    {
        "name": "list_gates",
        "description": (
            "Gates waiting for a decision, with the AI judge's review, the selectable candidates and the optimizer's "
            "proposed correction. Omit run_id for every run."
        ),
        "inputSchema": _schema({"run_id": _RUN_ID}),
    },
    {
        "name": "get_evidence",
        "description": "Read one piece of evidence. Images come back as images; JSON and text come back as text; other files as metadata.",
        "inputSchema": _schema({"run_id": _RUN_ID, "evidence_id": {"type": "string"}}, ["run_id", "evidence_id"]),
    },
    {
        "name": "decide_gate",
        "description": (
            "Record a decision at a waiting gate. approve needs selected_evidence_id when several candidates exist; reject "
            "needs a comment saying what should change; edit takes overrides (e.g. {\"seed\": 7}). The decision is recorded "
            "as made by an AI agent (you), not by a person, hash-bound to the evidence it saw. An asset whose final "
            "approval you record is not releasable until a person confirms it in Studio or with confirm-release."
        ),
        "inputSchema": _schema(
            {
                "run_id": _RUN_ID,
                "stage_id": {"type": "string", "pattern": "^D(10|[0-9])$"},
                "decision": {"type": "string", "enum": ["approve", "reject", "retry", "edit", "skip", "rollback"]},
                "comment": {"type": "string"},
                "selected_evidence_id": {"type": "string"},
                "overrides": {"type": "object"},
                "target_stage_id": {"type": "string", "description": "For rollback: the earlier stage to reopen."},
            },
            ["run_id", "stage_id", "decision"],
        ),
    },
    {
        "name": "export_asset",
        "description": "Write the portable bundle (asset.glb, concept, report.html, hash manifest) for a run into a folder.",
        "inputSchema": _schema({"run_id": _RUN_ID, "out_dir": {"type": "string"}}, ["run_id", "out_dir"]),
    },
    {
        "name": "list_backends",
        "description": "Which workers and local services are ready right now (reviewer model, ComfyUI, Blender, 3D generators).",
        "inputSchema": _schema({}),
    },
]


@dataclass
class Context:
    application: StudioApplication
    store: StudioStore
    coordinator: StudioCoordinator


def _stage_summary(run: StudioRun) -> list[dict[str, Any]]:
    return [
        {
            "stage_id": stage.stage_id,
            "label": stage.label,
            "state": stage.state,
            "attempts": stage.iteration,
            "progress": round(stage.progress, 2),
            "message": stage.message[:200],
        }
        for stage in run.stages
    ]


def _gate_summary(run: StudioRun, stage: Any) -> dict[str, Any]:
    review = stage.qwen_reviews[-1] if stage.qwen_reviews else None
    return {
        "run_id": run.run_id,
        "title": run.title,
        "stage_id": stage.stage_id,
        "label": stage.label,
        "autonomy_level": run.autonomy.level,
        "judge": (
            {
                "summary": review.summary,
                "confidence": review.confidence,
                "hard_requirements_satisfied": review.hard_requirements_satisfied,
                "issues": review.issues[:5],
                "recommended_changes": review.recommended_changes[:5],
                "recommended_evidence_id": review.recommended_evidence_id,
            }
            if review
            else None
        ),
        "selectable_evidence": [
            {"evidence_id": item.evidence_id, "label": item.label, "media_type": item.media_type}
            for item in stage.evidence
            if item.metrics.get("selectable") is True
        ],
        "optimizer_proposals": stage.optimizer_proposals[-2:],
    }


def _text(payload: Any) -> list[dict[str, Any]]:
    return [{"type": "text", "text": json.dumps(payload, indent=2, default=str)}]


def _load(ctx: Context, run_id: str) -> StudioRun:
    try:
        return ctx.store.load(run_id)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        raise ToolError(f"no run named {run_id!r}") from exc


def tool_create_asset(ctx: Context, args: dict[str, Any]) -> list[dict[str, Any]]:
    from .make import DEFAULT_IMAGE_BRIEF

    description = str(args.get("description", "")).strip()
    if not description and args.get("image_path"):
        description = DEFAULT_IMAGE_BRIEF
    if len(description) < 20:
        raise ToolError("describe the asset in at least 20 characters, or give image_path")
    profile = str(args.get("profile") or "simple")
    try:
        overrides = build_overrides(
            profile=profile,
            autonomy=args.get("autonomy"),
            optimizer=args.get("optimizer"),
            animate=[str(item) for item in args.get("animations", [])] or None,
            motions=[str(item) for item in args.get("motions", [])] or None,
            intended_use=args.get("intended_use"),
            must_have=args.get("must_have_features"),
        )
    except FileNotFoundError as exc:
        raise ToolError(f"unknown profile {profile!r}") from exc
    missing = ctx.coordinator.missing_services(overrides)
    if missing:
        raise ToolError("Local AI services are not ready: " + "; ".join(f"{item['name']}: {item['remedy']}" for item in missing))
    run_id = new_run_id()
    image = args.get("image_path")
    if image:
        source = Path(str(image))
        if source.suffix.lower() not in _IMAGE_SUFFIXES or not source.is_file():
            raise ToolError("image_path must be an existing png, jpg or webp file")
        if source.stat().st_size > _MAX_IMAGE_BYTES:
            raise ToolError("the reference image must be 25 MB or smaller")
        from .make import reference_image_name, store_reference_image

        overrides["source_image"] = reference_image_name(source)
        run = ctx.application.create_project(run_id, description, overrides, start=False)
        store_reference_image(ctx.store, run_id, source)
        ctx.application.resume(run_id)
    else:
        run = ctx.application.create_project(run_id, description, overrides)
    return _text({"run_id": run.run_id, "state": run.state, "autonomy_level": run.autonomy.level, "next": "poll get_status; decide gates from list_gates"})


def tool_get_status(ctx: Context, args: dict[str, Any]) -> list[dict[str, Any]]:
    run = _load(ctx, str(args.get("run_id", "")))
    status = release_status(run)
    return _text(
        {
            "run_id": run.run_id,
            "title": run.title,
            "state": run.state,
            "requirements": summarize(run.requirements, run.stages),
            "repairs": [item.model_dump(mode="json") for item in run.repairs],
            "current_stage": run.current_stage,
            "autonomy_level": run.autonomy.level,
            "optimizer_enabled": run.optimizer.enabled,
            "working": ctx.coordinator.busy(run.run_id),
            "stages": _stage_summary(run),
            "waiting_for_decision": [_gate_summary(run, stage) for stage in run.stages if stage.state == "awaiting_review"],
            "release": status,
        }
    )


def tool_list_projects(ctx: Context, args: dict[str, Any]) -> list[dict[str, Any]]:
    limit = int(args.get("limit", 20))
    return _text(
        [
            {"run_id": run.run_id, "title": run.title, "state": run.state, "current_stage": run.current_stage, "updated_at": run.updated_at.isoformat()}
            for run in ctx.application.list_projects()[:limit]
        ]
    )


def tool_explain_run(ctx: Context, args: dict[str, Any]) -> list[dict[str, Any]]:
    from .dossier import build_dossier
    return _text(build_dossier(_load(ctx, str(args.get("run_id", "")))).model_dump(mode="json"))


def tool_list_gates(ctx: Context, args: dict[str, Any]) -> list[dict[str, Any]]:
    runs = [_load(ctx, str(args["run_id"]))] if args.get("run_id") else ctx.application.list_projects()
    gates = [
        _gate_summary(run, stage)
        for run in runs
        for stage in run.stages
        if stage.state == "awaiting_review"
    ]
    return _text(gates)


def tool_get_evidence(ctx: Context, args: dict[str, Any]) -> list[dict[str, Any]]:
    run = _load(ctx, str(args.get("run_id", "")))
    wanted = str(args.get("evidence_id", ""))
    item = next((entry for stage in run.stages for entry in stage.evidence if entry.evidence_id == wanted), None)
    if item is None:
        raise ToolError(f"no evidence {wanted!r} in {run.run_id}")
    path = ctx.store.artifact_path(run.run_id, item.relative_path)
    header = {"evidence_id": item.evidence_id, "label": item.label, "media_type": item.media_type, "sha256": item.sha256, "metrics": item.metrics}
    if item.media_type.startswith("image/"):
        from .studio_qwen import _image_content

        part = _image_content(path, max_edge=1024)["image_url"]["url"]
        mime, data = part.removeprefix("data:").split(";base64,", 1)
        return [*_text(header), {"type": "image", "data": data, "mimeType": mime}]
    if item.media_type in {"application/json", "text/plain", "text/html", "text/markdown"} and path.stat().st_size <= 200_000:
        return [*_text(header), {"type": "text", "text": path.read_text(encoding="utf-8", errors="replace")}]
    return _text({**header, "bytes": path.stat().st_size, "note": "binary evidence is not inlined; use export_asset for deliverables"})


def tool_decide_gate(ctx: Context, args: dict[str, Any]) -> list[dict[str, Any]]:
    run_id, stage_id, decision = str(args["run_id"]), str(args["stage_id"]), str(args["decision"])
    try:
        run = ctx.application.decide(
            run_id,
            stage_id,
            decision,
            str(args.get("comment", "")),
            args.get("selected_evidence_id"),
            overrides=args.get("overrides") or None,
            target_stage_id=args.get("target_stage_id"),
            actor="agent",
        )
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    return _text({"recorded": decision, "stage_id": stage_id, "run_state": run.state, "working": ctx.coordinator.busy(run_id)})


def tool_export_asset(ctx: Context, args: dict[str, Any]) -> list[dict[str, Any]]:
    try:
        manifest = export_bundle(ctx.store, str(args["run_id"]), Path(str(args["out_dir"])))
    except (NothingToExport, FileExistsError) as exc:
        raise ToolError(str(exc)) from exc
    return _text({"bundle": str(args["out_dir"]), "model": manifest["model"], "approval": manifest["approval"], "budget": manifest["budget"]})


def tool_list_backends(ctx: Context, args: dict[str, Any]) -> list[dict[str, Any]]:
    workers = []
    for worker_id, manifest in sorted(load_manifests().items()):
        try:
            report = preflight(manifest)
        except Exception as exc:  # a broken probe is itself a finding
            report = {"error": f"{type(exc).__name__}: {exc}"}
        workers.append({"worker_id": worker_id, "lifecycle": manifest.lifecycle.value if hasattr(manifest.lifecycle, "value") else str(manifest.lifecycle), "preflight": report})
    return _text({"workers": workers, "services_missing": ctx.coordinator.missing_services(build_overrides(
        profile="simple", autonomy=None, optimizer=None, animate=None, intended_use=None, must_have=None))})


HANDLERS: dict[str, Callable[[Context, dict[str, Any]], list[dict[str, Any]]]] = {
    "create_asset": tool_create_asset,
    "get_status": tool_get_status,
    "explain_run": tool_explain_run,
    "list_projects": tool_list_projects,
    "list_gates": tool_list_gates,
    "get_evidence": tool_get_evidence,
    "decide_gate": tool_decide_gate,
    "export_asset": tool_export_asset,
    "list_backends": tool_list_backends,
}


def _validate(name: str, args: Any) -> dict[str, Any]:
    """Check arguments against the tool's own input schema: required keys, no unknown keys, enums and lengths."""
    schema = next(tool["inputSchema"] for tool in TOOLS if tool["name"] == name)
    if not isinstance(args, dict):
        raise ToolError("arguments must be an object")
    unknown = set(args) - set(schema["properties"])
    if unknown:
        raise ToolError(f"unknown argument(s): {', '.join(sorted(unknown))}")
    for key in schema["required"]:
        if key not in args or args[key] in (None, ""):
            raise ToolError(f"missing required argument: {key}")
    for key, value in args.items():
        spec = schema["properties"][key]
        expected = {"string": str, "integer": int, "boolean": bool, "array": list, "object": dict}.get(spec.get("type"))
        if expected and (not isinstance(value, expected) or (expected is int and isinstance(value, bool))):
            raise ToolError(f"{key} must be a {spec['type']}")
        if "enum" in spec and value not in spec["enum"]:
            raise ToolError(f"{key} must be one of {spec['enum']}")
        if spec.get("type") == "string" and "minLength" in spec and len(value) < spec["minLength"]:
            raise ToolError(f"{key} must be at least {spec['minLength']} characters")
        if spec.get("type") == "integer":
            if "minimum" in spec and value < spec["minimum"] or "maximum" in spec and value > spec["maximum"]:
                raise ToolError(f"{key} is out of range")
    return args


class McpServer:
    def __init__(self, context: Context) -> None:
        self.context = context
        self.initialized = False

    def handle(self, message: dict[str, Any]) -> dict[str, Any] | None:
        """One JSON-RPC message in, its reply out (None for notifications)."""
        method = message.get("method")
        request_id = message.get("id")
        is_request = "id" in message

        def reply(result: Any) -> dict[str, Any] | None:
            return {"jsonrpc": "2.0", "id": request_id, "result": result} if is_request else None

        def error(code: int, text: str) -> dict[str, Any] | None:
            return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": text}} if is_request else None

        if not isinstance(method, str):
            return error(-32600, "invalid request")
        if method == "initialize":
            requested = (message.get("params") or {}).get("protocolVersion")
            self.initialized = True
            return reply(
                {
                    "protocolVersion": requested if requested in SUPPORTED_PROTOCOLS else LATEST_PROTOCOL,
                    "capabilities": {"tools": {"listChanged": False}, "resources": {"listChanged": False, "subscribe": False}},
                    "serverInfo": {"name": SERVER_NAME, "version": _version()},
                    "instructions": (
                        "Create an asset with create_asset, poll get_status, and use list_gates / get_evidence / decide_gate "
                        "for any gate the run's autonomy level leaves to a person."
                    ),
                }
            )
        if method.startswith("notifications/"):
            return None
        if method == "ping":
            return reply({})
        if method == "tools/list":
            return reply({"tools": TOOLS})
        if method == "tools/call":
            params = message.get("params") or {}
            name = params.get("name")
            if name not in HANDLERS:
                return error(-32602, f"unknown tool: {name}")
            try:
                content = HANDLERS[name](self.context, _validate(name, params.get("arguments") or {}))
                return reply({"content": content, "isError": False})
            except ToolError as exc:
                return reply({"content": [{"type": "text", "text": str(exc)}], "isError": True})
            except Exception as exc:  # never let one bad call end the session
                return reply({"content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}], "isError": True})
        if method == "resources/list":
            return reply({"resources": self._resources()})
        if method == "resources/read":
            return self._read_resource(message, reply, error)
        return error(-32601, f"method not found: {method}")

    # -- resources: each run's report, addressable by URI -------------------------------------------------

    def _resources(self) -> list[dict[str, Any]]:
        return [
            {
                "uri": f"text2model://run/{run.run_id}/report",
                "name": f"{run.title} - run report",
                "mimeType": "text/html",
                "description": f"{run.state} at {run.current_stage}",
            }
            for run in self.context.application.list_projects()[:50]
        ]

    def _read_resource(self, message: dict[str, Any], reply, error):
        uri = str((message.get("params") or {}).get("uri", ""))
        prefix, suffix = "text2model://run/", "/report"
        if not (uri.startswith(prefix) and uri.endswith(suffix)):
            return error(-32602, f"unknown resource: {uri}")
        run_id = uri[len(prefix) : -len(suffix)]
        try:
            run = self.context.store.load(run_id)
        except (FileNotFoundError, ValueError, KeyError):
            return error(-32602, f"no run named {run_id!r}")
        from .run_report import build_run_report

        return reply({"contents": [{"uri": uri, "mimeType": "text/html", "text": build_run_report(run, lambda relative: "")}]})


def _version() -> str:
    try:
        from importlib.metadata import version

        return version("text2model-forge")
    except Exception:
        return "0"


def serve(workspace: Path, *, stdin: TextIO | None = None, stdout: TextIO | None = None, context: Context | None = None) -> int:
    """Run the stdio loop until the client closes the pipe. Logs go to stderr; stdout carries protocol only."""
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    if context is None:
        store = StudioStore(workspace)
        coordinator = StudioCoordinator(store)
        context = Context(StudioApplication(store, coordinator), store, coordinator)
    server = McpServer(context)
    print(f"text2model-forge MCP server ready (workspace {workspace})", file=sys.stderr, flush=True)
    try:
        for line in stdin:
            line = line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                response: dict[str, Any] | None = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}
            else:
                if isinstance(message, list):  # batches were removed from the protocol
                    response = {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "batches are not supported"}}
                else:
                    response = server.handle(message)
            if response is not None:
                stdout.write(json.dumps(response, separators=(",", ":")) + "\n")
                stdout.flush()
    finally:
        context.coordinator.close()
    return 0
