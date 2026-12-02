# Use Text2Model Forge from an AI agent (MCP)

`text2model-forge mcp` is a [Model Context Protocol](https://modelcontextprotocol.io) server over stdio. It exposes the
same operations as Studio and the CLI through the same store and coordinator: a run an agent starts appears in Studio,
and every decision keeps its append-only, hash-bound record.

## Add it to a client

Claude Desktop (`claude_desktop_config.json`) or any MCP client that launches stdio servers:

```json
{
  "mcpServers": {
    "text2model-forge": {
      "command": "C:/path/to/text2model-forge/.venv/Scripts/python.exe",
      "args": ["-m", "text2model_forge", "mcp", "--workspace", "C:/Users/you/Text2ModelForgeRuns"]
    }
  }
}
```

Claude Code: `claude mcp add text2model-forge -- /path/to/.venv/bin/python -m text2model_forge mcp --workspace ~/Text2ModelForgeRuns`.

The server prints one line to stderr when it is ready and speaks only protocol on stdout. The local reviewer (Ollama)
and ComfyUI must be running for `create_asset` to start a live run; if they are not, the tool says which service and
how to start it.

## Tools

| Tool | What it does |
|---|---|
| `create_asset` | Start a run from a `description` (20+ characters), an `image_path`, or both, and optionally `autonomy` 1 to 3, `profile`, `intended_use`, `must_have_features`, `animations`, `optimizer`. Returns a run id at once; the run continues in the background. |
| `get_status` | Stage-by-stage state and progress, any gate waiting for a decision, release status. |
| `list_projects` | Recent runs. |
| `list_gates` | Gates waiting for a decision, with the judge's review, selectable candidates, and the optimizer's proposal. |
| `get_evidence` | One piece of evidence by id. Images come back as images, JSON and text as text. |
| `decide_gate` | Approve, reject (comment required), retry, edit (overrides), skip, or roll back. |
| `export_asset` | Write the portable bundle (`asset.glb`, concept, `report.html`, hash manifest) to a folder. |
| `list_backends` | Which workers and local services are ready. |

Resources: each run's report is readable at `text2model://run/<id>/report`.

## What an agent cannot do

- Arguments are checked against each tool's closed schema before anything runs; an unknown argument is an error.
- Evidence is served by id from inside the run. There is no tool that reads an arbitrary path.
- The optimizer's operations, and the quality gates they cannot touch, are the same as in Studio.
- A decision made through `decide_gate` is recorded as made by an AI agent, never as a person's. An asset whose final
  approval an agent recorded is not releasable until a person confirms it, in Studio or with
  `text2model-forge confirm-release`. There is deliberately no tool for that step.

## A typical loop

1. `list_backends`: check the reviewer and ComfyUI are up.
2. `create_asset` with `autonomy: 2`.
3. Poll `get_status` until `waiting_for_decision` is non-empty.
4. `list_gates`, then `get_evidence` for the recommended candidate, look at it, `decide_gate`.
5. When `state` is `completed`: `export_asset`.
