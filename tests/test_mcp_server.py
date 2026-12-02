"""The MCP server: protocol behavior, typed tool arguments, and a whole run driven the way an agent would."""
from __future__ import annotations

import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from test_autonomy_pipeline import blender_machine_config, build, wait_for_completion, wait_for_gate  # noqa: F401
from test_studio import CHAIR_DESCRIPTION
from text2model_forge.autonomy import release_status
from text2model_forge.make import DEFAULT_IMAGE_BRIEF
from text2model_forge.mcp_server import TOOLS, Context, McpServer, serve
from text2model_forge.studio_application import StudioApplication


def make_server(tmp_path: Path, executor) -> tuple[McpServer, Context]:
    store, coordinator, _ = build(tmp_path, executor)
    context = Context(StudioApplication(store, coordinator), store, coordinator)
    return McpServer(context), context


def call(server: McpServer, name: str, arguments: dict | None = None, request_id: int = 1) -> dict:
    reply = server.handle({"jsonrpc": "2.0", "id": request_id, "method": "tools/call", "params": {"name": name, "arguments": arguments or {}}})
    assert reply is not None and reply["id"] == request_id
    return reply["result"]


def payload(result: dict):
    assert result["isError"] is False, result["content"]
    return json.loads(result["content"][0]["text"])


def test_initialize_negotiates_the_protocol_and_advertises_tools_and_resources() -> None:
    server = McpServer(None)  # type: ignore[arg-type]
    reply = server.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}})
    result = reply["result"]
    assert result["protocolVersion"] == "2025-03-26"
    assert set(result["capabilities"]) == {"tools", "resources"} and result["serverInfo"]["name"] == "text2model-forge"
    older = server.handle({"jsonrpc": "2.0", "id": 2, "method": "initialize", "params": {"protocolVersion": "1999-01-01"}})
    assert older["result"]["protocolVersion"] == "2025-06-18"
    assert server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert server.handle({"jsonrpc": "2.0", "id": 3, "method": "ping"})["result"] == {}
    assert server.handle({"jsonrpc": "2.0", "id": 4, "method": "nope"})["error"]["code"] == -32601


def test_every_tool_has_a_closed_input_schema() -> None:
    server = McpServer(None)  # type: ignore[arg-type]
    listed = server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]
    assert [tool["name"] for tool in listed] == [tool["name"] for tool in TOOLS]
    for tool in listed:
        schema = tool["inputSchema"]
        assert schema["type"] == "object" and schema["additionalProperties"] is False, tool["name"]
        assert set(schema["required"]) <= set(schema["properties"]), tool["name"]
        assert tool["description"], tool["name"]
    names = {tool["name"] for tool in listed}
    assert {"create_asset", "get_status", "list_gates", "get_evidence", "decide_gate", "export_asset"} <= names


def test_arguments_are_validated_before_anything_runs(tmp_path: Path) -> None:
    with ThreadPoolExecutor(max_workers=1) as executor:
        server, context = make_server(tmp_path, executor)
        too_short = call(server, "create_asset", {"description": "a chair"})
        assert too_short["isError"] and "at least 20" in too_short["content"][0]["text"]
        unknown = call(server, "create_asset", {"description": CHAIR_DESCRIPTION, "shell": "rm -rf /"})
        assert unknown["isError"] and "unknown argument" in unknown["content"][0]["text"]
        bad_enum = call(server, "create_asset", {"description": CHAIR_DESCRIPTION, "autonomy": 9})
        assert bad_enum["isError"] and "one of" in bad_enum["content"][0]["text"]
        assert call(server, "get_status", {})["isError"]
        assert call(server, "get_status", {"run_id": "nope"})["content"][0]["text"] == "no run named 'nope'"
        assert call(server, "list_projects", {"limit": "ten"})["isError"]
        reply = server.handle({"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "format_disk", "arguments": {}}})
        assert reply["error"]["code"] == -32602
        assert context.store.list() == []  # none of the refusals created a run


def test_an_agent_can_run_autopilot_to_a_verified_bundle(tmp_path: Path) -> None:
    with ThreadPoolExecutor(max_workers=1) as executor:
        server, context = make_server(tmp_path, executor)
        created = payload(call(server, "create_asset", {"description": CHAIR_DESCRIPTION, "autonomy": 3, "intended_use": "Game-ready asset"}))
        run_id = created["run_id"]
        assert created["autonomy_level"] == 3
        wait_for_completion(context.store, run_id)
        status = payload(call(server, "get_status", {"run_id": run_id}))
        assert status["state"] == "completed" and status["waiting_for_decision"] == []
        assert status["release"]["final_approved_by"] == "ai_judge" and status["release"]["release_eligible"] is False
        assert [stage["stage_id"] for stage in status["stages"]] == [f"D{i}" for i in range(11)]
        assert any(project["run_id"] == run_id for project in payload(call(server, "list_projects", {"limit": 5})))

        out = tmp_path / "bundle"
        exported = payload(call(server, "export_asset", {"run_id": run_id, "out_dir": str(out)}))
        assert exported["model"]["quality"] == "delivered" and (out / "asset.glb").is_file()
        # Only a person releases an AI-approved asset, so the agent has no tool that could confirm it for them.
        assert "confirm_release" not in {tool["name"] for tool in TOOLS}
        context.store.confirm_release(run_id, "Ada")
        assert payload(call(server, "get_status", {"run_id": run_id}))["release"]["release_eligible"] is True

        resources = server.handle({"jsonrpc": "2.0", "id": 5, "method": "resources/list"})["result"]["resources"]
        assert resources[0]["uri"] == f"text2model://run/{run_id}/report"
        body = server.handle({"jsonrpc": "2.0", "id": 6, "method": "resources/read", "params": {"uri": resources[0]["uri"]}})
        assert "<h1>" in body["result"]["contents"][0]["text"]
        outside = server.handle({"jsonrpc": "2.0", "id": 7, "method": "resources/read", "params": {"uri": "file:///etc/passwd"}})
        assert outside["error"]["code"] == -32602


def test_an_agent_decides_the_gates_a_person_would_and_reads_the_evidence(tmp_path: Path) -> None:
    with ThreadPoolExecutor(max_workers=1) as executor:
        server, context = make_server(tmp_path, executor)
        run_id = payload(call(server, "create_asset", {"description": CHAIR_DESCRIPTION, "autonomy": 2}))["run_id"]
        wait_for_gate(context.store, run_id, "D1")
        gates = payload(call(server, "list_gates", {"run_id": run_id}))
        assert len(gates) == 1 and gates[0]["stage_id"] == "D1"
        evidence_id = gates[0]["judge"]["recommended_evidence_id"]
        assert evidence_id in {item["evidence_id"] for item in gates[0]["selectable_evidence"]}

        image = call(server, "get_evidence", {"run_id": run_id, "evidence_id": evidence_id})
        assert image["isError"] is False
        assert [part["type"] for part in image["content"]] == ["text", "image"]
        assert image["content"][1]["mimeType"].startswith("image/")
        assert call(server, "get_evidence", {"run_id": run_id, "evidence_id": "../../etc/passwd"})["isError"]

        refused = call(server, "decide_gate", {"run_id": run_id, "stage_id": "D1", "decision": "reject"})
        assert refused["isError"] and "comment is required" in refused["content"][0]["text"]
        decided = payload(call(server, "decide_gate", {"run_id": run_id, "stage_id": "D1", "decision": "approve", "comment": "That one.", "selected_evidence_id": evidence_id}))
        assert decided["recorded"] == "approve"
        wait_for_gate(context.store, run_id, "D10")
        payload(call(server, "decide_gate", {"run_id": run_id, "stage_id": "D10", "decision": "approve", "comment": "Ship it."}))
        run = wait_for_completion(context.store, run_id)
    assert run.state == "completed"
    # The agent decided, so the record says so, and its approval of the final gate does not release the asset.
    assert [(item.decision, item.actor) for item in run.stage("D1").human_decisions] == [("approve", "agent")]
    status = release_status(run)
    assert status["final_approved_by"] == "agent" and status["release_eligible"] is False
    assert "person must confirm" in status["reason"]


def test_the_stdio_loop_replies_one_line_per_request_and_survives_garbage(tmp_path: Path) -> None:
    with ThreadPoolExecutor(max_workers=1) as executor:
        _, context = make_server(tmp_path, executor)
        lines = [
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
            "{not json",
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
            json.dumps([{"jsonrpc": "2.0", "id": 2, "method": "ping"}]),
            json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}),
            "",
        ]
        stdout = io.StringIO()
        assert serve(tmp_path, stdin=io.StringIO("\n".join(lines)), stdout=stdout, context=context) == 0
    replies = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert [reply.get("id") for reply in replies] == [1, None, None, 3]
    assert replies[1]["error"]["code"] == -32700 and replies[2]["error"]["code"] == -32600
    assert len(replies[3]["result"]["tools"]) == len(TOOLS)


def test_a_picture_alone_is_enough_for_an_agent(tmp_path: Path) -> None:
    with ThreadPoolExecutor(max_workers=1) as executor:
        server, context = make_server(tmp_path, executor)
        refused = call(server, "create_asset", {})
        assert refused["isError"] and "image_path" in refused["content"][0]["text"]
        picture = tmp_path / "chair.png"
        Image.new("RGB", (160, 220), (110, 70, 35)).save(picture)
        run_id = payload(call(server, "create_asset", {"image_path": str(picture)}))["run_id"]
        run = context.store.load(run_id)
        assert run.description == DEFAULT_IMAGE_BRIEF and run.source_image == "source/reference.png"
