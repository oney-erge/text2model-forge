# Text2Model Forge

**Describe an asset, or hand it a picture. Get a rigged-ready 3D model back, built and checked step by step by a vision model running on your own computer.**

Text2Model Forge turns a brief into a 3D asset through eleven reviewed stages. At every stage a local vision
model (Qwen 3.5 9B through Ollama) looks at the result, scores it against your brief, and when it misses, proposes
**one typed correction** instead of re-rolling a seed. You decide how often you want to be asked: every step, only
the two decisions that matter, or never.

```bash
git clone https://github.com/oney-erge/text2model-forge && cd text2model-forge
./run.sh              # Windows: .\run.bat
```

Studio opens in your browser. Open **Set up** to download the models with a progress bar, then:

```bash
text2model-forge make "an armored paladin with a horned helmet, longsword and kite shield" --autonomy 3 --out paladin.glb
text2model-forge make --image orc.png --autonomy 2        # start from a picture instead
```

> **Status: developer preview.** The pipeline, gates, autonomy levels, optimizer loop, installer, CLI and MCP
> server are covered by 600+ deterministic tests. A complete, human-approved, live text-to-final-asset result on
> declared hardware has not yet been reproduced, and the optimizer's benefit has not yet been measured on a
> published corpus. [Read the status table](#what-works-today) before you start a long download.

## How it judges

Measurements answer what geometry can answer (leg count, floating pieces, holes, thin webs, seat shape, triangle
budget). The vision model is asked one narrow question at a time with the picture that can answer it (*how many leg
ends stand on the floor?* about the lower part of the concept), answers in a strict schema, and code computes the
verdict. A concept that misses the brief's counts is regenerated before any 3D work is spent on it.

## What makes it different

### 1. An AI optimizer at every stage, not just a pass/fail critic

When a stage misses its goal, the vision model sees the evidence and the numbers, diagnoses the cause, and chooses
exactly **one** allowed operation for that stage, for example *"remesh at voxel 0.003 and decimate to 100k faces"*
for a fragmented mesh. The stage retries with it, and a **blinded A/B referee** (asked twice, with the options
swapped) decides whether the new attempt beat the best one so far. A stage never hands on something worse than it
already had.

- Every correction is an allowlisted operation with pydantic-bounded parameters. The model's output is
  constrained to that stage's operations by the JSON schema itself; it cannot emit code, paths, or an operation
  that does not exist.
- No operation can relax a quality gate. The judge cannot move its own goalposts.
- Every proposal, applied value and outcome is logged to `optimizer/episodes.jsonl` in the run.
- Turn it off with `[optimizer] enabled = false` (or `--no-optimizer`) to get a plain seed re-roll instead.

Measured, on one real example: given a cleanup that left 148 fragments, Qwen3-VL 8B proposed a 0.003 voxel
remesh with a 100k face budget in 6.8 seconds, which is the correction a person had tuned by hand. That is a
demonstration of the interface, not a benchmark. To measure the loop on a corpus:

```bash
text2model-forge experiment --out results/ --cases cargo-crate,oak-barrel --max-run-minutes 45
```

It runs every prompt with the optimizer off and on, compares them case by case, and writes a blinded
`preference.html` so a person can judge without knowing which arm made which asset. No result is published here
until someone has run it.

### 2. You choose how often you are asked

| Level | Who decides | For |
|---|---|---|
| **1 Guided** | You approve concept, geometry, cleanup, rig, motion, surface and final | Learning the tool, important assets |
| **2 Checkpoints** (default) | You pick the concept and approve the final asset. The AI judge decides rig, motion and surface when its checks pass and it is confident; otherwise it asks you | Everyday use |
| **3 Autopilot** | The AI judge decides everything. If it cannot clear a stage it ships the best attempt flagged **needs attention** (or stops, your choice) | Batches, overnight runs |

AI decisions go through the same append-only, hash-bound record as yours, tagged `ai_judge` with the review and model
that justified them. **An asset whose final approval was made by the AI is not marked releasable until a person
confirms it** (`confirm-release`). `human_stages = ["D1"]` keeps a person at a stage even at level 3.

### 3. Fully local, private, and auditable

Nothing leaves your machine. Every artifact is content-hashed, every decision is permanent, model licences are
tracked, and a model that is territory-restricted or unresolved cannot reach a release export.

For no questions at all and no release hold, `--profile hands-off` (autopilot with
`release_requires_human = false`); the run still records that an AI approved it.

## Start from text or from a picture

Give it a brief, a reference image, or both. A reference image goes through a **deterministic cutout** (its own
alpha channel, or a plain background grown inward from the border), never a learned background-removal model,
because those ship licences this project's lineage rules refuse. A subject the same colour as its background, or a
busy photo, is refused with the reason and the ways forward instead of guessed at. A green-skinned orc on a
white background works.

## Install

The launcher installs only what is needed to open Studio (about 15 seconds on a stock machine), then **Set up**
in Studio downloads the models:

| Step | What happens |
|---|---|
| `./run.sh` | Python environment, hash-locked dependencies, offline walkthrough, Studio. Rerun any time; it is idempotent. |
| **Set up** page | Lists each model with its size, licence and what it is for. One button downloads the ticked ones with one progress bar per file, speed and time left. Resumable; every file is checked against a pinned SHA-256 before it is used. |
| `./run.sh install --ai-stack qwen` | Everything in one command, including Ollama, ComfyUI and a pinned portable Blender 4.5 LTS. Add `--accept-sdxl-license --accept-hunyuan-license --non-interactive` to run unattended. |

Measured on clean container images on an ~11 MB/s connection (a normal user with sudo, only git, curl and the distribution's own Python):

| Machine | Source checkout to Studio running | Second start |
|---|---|---|
| Ubuntu 24.04 | 14 s | 2 s |
| Fedora 41 | 14 s | 3 s |
| Debian 12 (Python 3.11: the installer fetches 3.12 itself) | 61 s | 3 s |
| Ubuntu 22.04 (Python 3.10: same) | 60 s | 3 s |

`scripts/fresh-machine-check.sh` reproduces those numbers, and CI runs it on four distributions on every launcher
change. Windows 11 and macOS are covered by the launcher parsing tests and the test matrix, not by a clean-machine
install; see [SUPPORT.md](SUPPORT.md).

### Hardware

| GPU memory | Reviewer | Concepts | Notes |
|---|---|---|---|
| 8 GB | Qwen3-VL 4B (`8gb` profile), chunked spec compile | Z-Image Turbo or SDXL, sequential candidates | The `8gb` profile serializes GPU work and unloads the idle model |
| 12 to 16 GB | Qwen 3.5 9B (default) | Z-Image Turbo | Reviewer and image model fit together |
| 24 to 32 GB | Qwen 3.5 9B (default) | Z-Image Turbo, optionally Qwen Image 2512 | TRELLIS.2 and InstantMesh are available as optional geometry workers |

The recommendation is computed from your detected GPU by `text2model-forge doctor`; the table is its output, not a
promise of speed. Typical minutes per asset have not been measured across cards yet.

## Use it from an AI agent

```bash
text2model-forge mcp --workspace ~/Text2ModelForgeRuns
```

A Model Context Protocol server (stdio) with typed tools: `create_asset`, `get_status`, `list_gates`,
`get_evidence` (images come back as images), `decide_gate`, `export_asset`, `list_backends`. An agent can ask for an
asset and review its evidence, but it cannot run code, read arbitrary files, relax a gate, or release an asset: its
decisions are recorded as an AI's, and a person confirms the release.
See [docs/mcp.md](docs/mcp.md) for a Claude Desktop configuration.

## The pipeline

| Stage | Purpose | Asked at level 1 / 2 / 3 |
|---|---|---|
| D0 | Compile the brief (and reference image) into a typed asset contract | no |
| D1 | Generate and compare 2D concepts, or use your reference image | you / you / AI |
| D2 | Initial 3D geometry from the approved concept | you / no / no |
| D3 | Repair and retopologize | you / no / no |
| D4 | Canonical landmarks and skeleton | you / AI / AI |
| D5 | Articulation and rig | no |
| D6 | Skinning and deformation checks | no |
| D7 | Generate or retarget motion | you / AI / AI |
| D8 | Surface materials and textures | you / AI / AI |
| D9 | Delivery render, LOD, output budget | no |
| D10 | Validate in an isolated runtime project | you / you / AI |

The brief marks inapplicable stages as skipped, so a static prop does not go through rigging or motion. Reject,
retry, edit and rollback invalidate affected downstream evidence; prior decisions are never deleted. Every run has
a **run report** (`/run/<id>/report`, or `text2model-forge report`) and exports a **portable bundle** with relative
paths and hashes only (`text2model-forge export`).

Output budgets default from the brief's intended use (a game asset gets 100k triangles and 25 MB) and are checked
at D9. A time limit (`--max-minutes`, `[budgets].max_run_minutes`) counts pipeline work only, not the time a run
waits for you; `make --resume ID --max-minutes N` raises it.

## What works today

| Area | State |
|---|---|
| Typed pipeline, gates, invalidation, lineage, packaging | stable, 600+ tests |
| AI judge at the final gate | **do not rely on it.** On four test renders the 8B reviewer approved two of three broken assets; the 27B approved none but also rejected clean ones, and neither counts legs from the four straight-on views. An AI-approved asset is not releasable until you have looked and confirmed |
| Autonomy levels, AI-judge decisions, release confirmation | beta; deterministic tests, live Qwen proposals checked |
| Optimizer loop at D1 (gates), D2, D3 | beta; typed, bounded, tested with fakes and exercised in live runs, including a cleanup it got through by removing fragments and then remeshing. Its benefit is unmeasured. D8 has no operations yet |
| Image-first projects | beta; cutout and pipeline tested, one live description and cutout checked |
| Installer, Set up page, pinned Blender | beta; clean-machine core install measured; the full-stack run is documented in [docs/setup.md](docs/setup.md#fresh-machine-checks) |
| `make`, `export`, `report`, MCP server | beta; `make` run end to end on a clean machine; MCP driven with fakes |
| Live text-to-final-asset quality | **not yet qualified.** A clean-machine autopilot run now delivers a stool end to end within budget ([live runs](docs/autopilot-live-runs-2026-11-25.md)), but it has torn geometry between the legs and four legs where three were asked. The 25 November crate was rejected (misshapen, pale surfaces, 357k triangles, 60 MB). See the [field test](docs/field-test-2026-11-25.md) |
| Rigging | heuristic short-biped path only; learned rigging is research |
| Motion | retargeting of a CC0 clip; text-to-motion is not qualified |
| TRELLIS.2 | works in WSL2 with manual setup; no container worker yet |

## Documentation

- [Setup and operation](docs/setup.md)
- [The pipeline stage by stage](docs/pipeline.md) · [Run and campaign data](docs/run-data.md)
- [Autonomy and the optimizer](docs/autonomy-and-optimizer.md) · [What the live autopilot runs showed](docs/autopilot-live-runs-2026-11-25.md)
- [Use it from an AI agent (MCP)](docs/mcp.md)
- [Experimental 8 GB local stack](docs/8gb-local-stack.md)
- [Worker guide](docs/worker-guide.md) · [Sprite renderer](docs/sprite-renderer.md) · [Review rubric](docs/review-rubric.md)
- [Packaging and releases](docs/packaging.md) · [Public-readiness assessment](docs/public-readiness.md)
- [Plan and roadmap](docs/plan.md), [support matrix](SUPPORT.md), and [security policy](SECURITY.md)

Studio has no accounts and must not be exposed to a network. It binds to loopback by default.

## Contributing and license

Contributions must preserve typed contracts, append-only decisions, artifact hashing, lineage enforcement, and honest
capability labels. See [CONTRIBUTING.md](CONTRIBUTING.md).

The repository is licensed under Apache-2.0. Models, weights, source assets, and generated outputs may have separate
terms; review [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) before use or redistribution.
