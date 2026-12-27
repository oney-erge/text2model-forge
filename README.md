# Text2Model Forge

Build a local 3D asset from a text brief or a reference image. Studio shows the concept, mesh and painted result, the checks each one passed, and the evidence behind each approval. A local Qwen3.5 9B reviewer can guide retries during concept selection, reconstruction and cleanup. You choose where a person signs off.

**Developer preview.** The static-prop pipeline can deliver a GLB. Visual quality still needs human inspection. Rigging and donor-clip animation are experimental. [Current capabilities](#what-works-today)

The [Forge language examples](docs/asset-language.md) let you change equipment on a character or adjust a dragon's flight. Open **Editable assets** in Studio to build, save and reopen revisions, preview separate animations and export them for a game. The [project plan](docs/plan.md#work-queue) covers adapting the same instructions to new bodies.

The language can also [make a fighter or a whole set from words](docs/asset-language.md#sculpt-a-fighter-or-a-set-from-words) on an 8 GB card, give it armed attacks, and [render it as sprites](docs/asset-language.md#draw-a-program-as-game-sprites) in eight directions. The [list of gaps](docs/gaps.md) says what is still missing.

## Forge models for your own character

[![A ranger, a knight, a woman and a mannequin move as described](docs/assets/models/forge-text-to-motion.webp)](https://huggingface.co/oneyerge/forge-text-to-motion)

These three parts of the project work by themselves, without Studio. [A short video](https://youtu.be/aS49RtcflrE) shows them.

| Tool | What you get | Where |
|---|---|---|
| **Forge Text to Motion** | You describe a motion, and your rigged character does it. It is a neural network with 55 million parameters that I trained on about 118 hours of human motion | [Hugging Face](https://huggingface.co/oneyerge/forge-text-to-motion) |
| **Forge Held Item Finder** | It finds the sword or the shield on a generated character, so that a rig keeps it rigid | [Hugging Face](https://huggingface.co/oneyerge/forge-held-item-finder) |
| **Forge Motion Check** | It measures an animation, and it says what is wrong and when | [Commands](docs/models.md#forge-motion-check) |

```bash
pip install "text2model-forge[motion] @ git+https://github.com/oney-erge/text2model-forge.git"
hf download oneyerge/forge-text-to-motion --local-dir forge-motion-model
forge-motion sample --model forge-motion-model --rig character.glb --prompt "He walks forward, then kicks with the left leg." --out animated.glb
forge-motion check --clip animated.glb
```

The motion model is still small, and it works for characters with the body of a person. I will keep improving it. The commands, tests and limits are in [The Forge models](docs/models.md).

## Try Studio

From a checkout containing this preview, run `./run.sh` on Linux or macOS, or `.\run.bat` on Windows. In Studio, choose **Try sample project** to explore a completed synthetic build and rotate its GLB without downloading any models.

## Try a real asset

After [full stack setup](docs/setup.md#first-run-setup-models-and-blender), leave the services running. Open a second terminal in the checkout and describe a prop. This example saves `stool.glb` and a `stool.bundle/` folder containing the concept, report and approval record.

**Linux or macOS**

```bash
.venv/bin/python -m text2model_forge make "A three-legged wooden stool with a round worn seat" --autonomy 3 --use "Game-ready asset" --out stool.glb
```

**Windows PowerShell**

```powershell
.\.venv\Scripts\python.exe -m text2model_forge make "A three-legged wooden stool with a round worn seat" --autonomy 3 --use "Game-ready asset" --out stool.glb
```

Open `stool.bundle/report.html` and inspect the result against the brief. For an image, use `make --image reference.png --autonomy 2` to pick the concept and review the final asset. To run the full recorded stool brief with timing and stage evidence, use the [single-repetition campaign](docs/run-data.md#a-campaign).

**Recorded on an RTX 5090 with local Qwen3.5 9B, 27 November.** Five stool runs produced packaged GLBs and passed the campaign’s measured checks. Median pipeline time was **91.5 seconds**. The timing excludes installation and model downloads, and independent visual acceptance is still open. [Campaign results and limitations](docs/design/static-pipeline.md#15-already-fixed-history)

## How it judges

Geometry checks measure features such as ground contacts, disconnected pieces and triangle count. At D1 the reviewer answers narrow questions about visible requirements, such as the number of leg ends in the lower part of a concept. At final review the default checklist combines measurements and visual answers when both are available. A required unknown makes the checklist verdict uncertain. Autonomy settings determine what happens to that candidate. [Stage behavior](docs/pipeline.md)

## What makes it different

### 1. Typed corrections at D1–D3

When a measured mesh check fails, the local reviewer receives the brief, labelled views, the failing observation, prior attempts and a shortlist of controls. It chooses one change and names the check it expects to improve. Forge executes usable changes in auto mode and measures the result. Hard gates, measured failure counts and, when needed, a blinded visual comparison determine which candidate advances.

- Every correction is an allowlisted operation with pydantic-bounded parameters. The model's output is
  constrained to that stage's operations by the JSON schema itself; it cannot emit code, paths, or an operation
  that does not exist.
- No operation can relax a quality gate. The judge cannot move its own goalposts.
- Every proposal, applied value and outcome is logged to `optimizer/episodes.jsonl` in the run.
- Turn it off with `[optimizer] enabled = false` (or `--no-optimizer`) to get a plain seed re-roll instead.

In a live stool, crate and chair comparison, **8 of 9 assets passed the campaign checks in each arm**. Two of four applied corrections fixed their targeted measurement. On one crate a cleanup remesh cleared five detected sheet-like regions. Human visual preference and a general acceptance gain remain unverified. [Optimizer evidence](docs/design/static-pipeline.md#27-how-we-know-it-works)

To compare both settings on your own machine:

```bash
text2model-forge experiment --out results/ --cases cargo-crate,oak-barrel --max-run-minutes 45
```

It runs every prompt with the optimizer off and on, compares them case by case, and writes a blinded
`preference.html` so a person can judge without knowing which arm made which asset.

### 2. You choose how often you are asked

| Level | Who decides | For |
|---|---|---|
| **1 Guided** | You approve concept, geometry, cleanup, rig, motion, surface and final | Learning the tool, important assets |
| **2 Checkpoints** (default) | You pick the concept and approve the final asset. The AI judge decides rig, motion and surface when its checks pass and it is confident; otherwise it asks you | Everyday use |
| **3 Autopilot** | The AI judge decides everything. If it cannot clear a stage it ships the best attempt flagged **needs attention** (or stops, your choice) | Batches, overnight runs |

AI decisions go through the same append-only, hash-bound record as yours, tagged `ai_judge` with the review and model
that justified them. **With the default release policy, an asset whose final approval was made by the AI is held until a person
confirms it** (`confirm-release`). `human_stages = ["D1"]` keeps a person at a stage even at level 3.

### 3. Fully local, private, and auditable

With local worker endpoints, inference and run evidence stay on your machine. Installation downloads tools and model weights. Every artifact is content-hashed, every decision is permanent, model licences are
tracked, and a model that is territory-restricted or unresolved cannot reach a release export.

For no questions at all and no release hold, `--profile hands-off` (autopilot with
`release_requires_human = false`); the run still records that an AI approved it.

## Start from text or from a picture

Give it a brief, a reference image, or both. A reference image goes through a **deterministic cutout** (its own
alpha channel, or a plain background grown inward from the border), never a learned background-removal model,
because those ship licences this project's lineage rules refuse. A subject the same colour as its background, or a
busy photo, is refused with the reason and the ways forward instead of guessed at. For a first image, use a transparent PNG or one subject on a contrasting plain background.

## Install

The launcher installs only what is needed to open Studio (14 seconds in the measured Ubuntu 24.04 container), then **Set up**
in Studio downloads the models:

| Step | What happens |
|---|---|
| `./run.sh` | Python environment, hash-locked dependencies, offline walkthrough, Studio. Rerun any time; it is idempotent. |
| **Set up** page | Search models by task or name. Select downloads and follow file progress. Direct catalog downloads resume and are verified against their pinned SHA-256. Ollama manages its reviewer downloads. |
| `./run.sh install --ai-stack qwen` | Installs the live worker stack, including Ollama, ComfyUI and Blender. Start its services afterward as shown in the setup guide. Add `--accept-sdxl-license --accept-hunyuan-license --non-interactive` to run unattended. |

Choose the reviewer in **New project → Options**. LocalDeploy provides a UI for managing local models and serves a vision model through `http://127.0.0.1:8000/v1`. Studio also accepts Ollama directly. [LocalDeploy setup](https://github.com/oney-erge/LocalDeploy)

To use OpenAI or Claude, connect an API key in **Set up** and choose a model with image and tool-call support. Studio sends the brief and evidence images used by the reviewer to that provider. The key entered in Studio lasts for the current process. For unattended or container runs, provide `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` in the Studio process environment. Render and mesh workers still run through the configured local stack.

**Intended use** supplies default triangle and GLB file-size targets. Review cadence is a separate setting. **Options → Model parameters (TOML)** lets you override reconstruction, mesh cleanup, and painting values for one project. During review, approve the result or request a revision. At final review, choose the earlier stage that needs to change. **Reviewer workflow** under the project’s technical controls shows recorded prompts, repair skills and optimizer outcomes.

D8 uses the approved concept as a color reference and checks whether a safe, visible projection is possible. An
experimental TRELLIS.2 option can texture an existing static mesh from that concept while preserving the original
mesh; it requires a separately configured worker and model access. See the [worker guide](docs/worker-guide.md).
Fine details, hidden surfaces and reference matching still require inspection.
When part anchors are available, D8 and the delivered static GLB at D10 also receive unlit renders and experimental
per-part color observations; the model-located boxes are advisory until calibrated and do not override review gates.
For the experimental painter, exported bundles include the selected attempt's model and encoder provenance. License
eligibility is not automatically evaluated by this receipt or by Studio's approval status.

Measured on clean container images on an ~11 MB/s connection (a normal user with sudo, only git, curl and the distribution's own Python):

| Machine | Source checkout to Studio running | Second start |
|---|---|---|
| Ubuntu 24.04 | 14 s | 2 s |
| Fedora 41 | 14 s | 3 s |
| Debian 12 (Python 3.11: the installer fetches 3.12 itself) | 61 s | 3 s |
| Ubuntu 22.04 (Python 3.10: same) | 60 s | 3 s |

`bash scripts/fresh-machine-check.sh` repeats the timing procedure, and CI runs it on four distributions on every launcher
change. Windows 11 and macOS are covered by the launcher parsing tests and the test matrix, not by a clean-machine
install; see [SUPPORT.md](SUPPORT.md).

### Hardware

| GPU memory | Reviewer | Concepts | Notes |
|---|---|---|---|
| 8 GB | Qwen3-VL 4B (`8gb` profile), chunked spec compile | Z-Image Turbo or SDXL, sequential candidates | The `8gb` profile serializes GPU work and unloads the idle model |
| 12 to 16 GB | Qwen 3.5 9B (default) | Z-Image Turbo | Check live memory with `doctor --deep` before selecting workers |
| 24 to 32 GB | Qwen 3.5 9B (default) | Z-Image Turbo, optionally Qwen Image 2512 | TRELLIS.2 and InstantMesh are available as optional geometry workers |

These are starting configurations. `text2model-forge doctor --deep` reports local hardware and worker readiness. Typical minutes per asset have not been measured across cards yet.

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
| D10 | Review packaged evidence and record final approval | you / you / AI |

These IDs describe Studio. Worker requests and saved compiler artifacts use a separate stage vocabulary. [Stage identifier mapping](docs/pipeline.md#stage-identifiers)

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
| Typed pipeline, gates, invalidation, lineage, packaging | covered by deterministic tests |
| AI judge at the final gate | On 22 labelled stools the 9B checklist approved 0/17 defective examples. Of five clean examples it passed one, rejected one and returned uncertain on three. Independent qualification remains open. [Judge evidence](docs/design/static-pipeline.md#51-what-the-labels-must-prove) |
| Autonomy levels, AI-judge decisions, release confirmation | beta; deterministic tests, live Qwen proposals checked |
| Optimizer loop at D1, D2, D3, D8 and D10 | beta; typed, bounded corrections and routing. A first on/off comparison (9 pairs) showed no measurable benefit. Part-specific surface repair is not yet implemented. |
| Image-first projects | beta; cutout and pipeline tested, one live description and cutout checked |
| Installer, Set up page, pinned Blender | beta; clean-machine core install measured; native Windows full install measured once (43 min, about 40 GB); see [docs/setup.md](docs/setup.md#fresh-machine-checks) |
| `make`, `export`, `report`, MCP server | beta; `make` delivered GLBs on native Windows and in WSL; MCP driven with fakes |
| Live text-to-final-asset quality | Static props work on one RTX 5090. Five of five stools passed the mechanical checks (median 117 s native), and a barrel, chair, crate and sword came out usable. The AI final judge is often uncertain, and no person has reviewed these assets. [Evidence](docs/plan-record-2026-12.md#the-product) |
| Rigging | The [warrior and mage](docs/design/character-integration.md#warrior-and-mage) illustrate how a fused weapon can bend with the hand. The separate equipment experiment still uses manually identified landmarks. |
| Motion | Studio can select captured motion and library clips. The [flight example](docs/asset-language.md#dragon-flight) calculates its movement and exports separate clips. The [45-joint transfer experiment](docs/design/editable-assets.md#implementation-results) has remaining contact errors. |
| Editable previews | Studio stores revisions of supported procedural assets and explicitly bound imports. The textured warrior's prop swap and the dragon's separate clips have independent Unity measurements. [Current results](docs/design/editable-assets.md#implementation-results) |
| Trained motion model | T2 generates candidate motion from text and a rig. Check [scores and limits](docs/plan.md#training-and-hugging-face) separately from playback of scripted examples. |
| TRELLIS.2 | works in WSL2 with manual setup; no container worker yet |

## Experimental articulation research

The optional articulation kernel can run a deterministic kinematic control or optimize joint positions on an
explicitly supplied mechanical graph. It records all candidates and sampled contact errors. It is not yet a
Studio rigging backend and does not generate or qualify an animated GLB.

```powershell
python -m text2model_forge.articulation.cli benchmark --out ./hinge-control.json
python -m text2model_forge.articulation.cli optimize --rig ./graph.json --request ./request.json --out ./search.json
python -m text2model_forge.articulation.cli probe --rig ./graph.json --mesh ./mesh.npz --edges ./edges.npz --joint shoulder --value 0 --value 0.5 --out ./probe.json
```

For `probe`, the mesh NPZ contains `rest` coordinates, vertex-by-joint `weights` and joint `names`; the edge NPZ
contains an `edges` index array. Mesh and graph must use the same coordinates. Optional `--regions` supplies
named boolean masks for rigid-region measurements; these masks need independent evidence.

To ask a locally configured OpenAI-compatible reviewer for one bounded restart, add
`--review-model qwen3.5:9b --review-url http://127.0.0.1:11434/v1`. For an authenticated provider, supply
`--api-key-env NAME` using an environment variable. The output retains both attempts; a review failure is reported
with exit code 3. The reviewer cannot change contact tolerances, joint limits or targets. The graph extractor
`resources/adapters/export_articulation_graph.py` records Blender rest bones; axes and limits require explicit
evidence-backed overrides. See the [implementation status and remaining work](docs/design/characters-and-motion.md#adaptive-mechanical-synthesis-implementation-status-and-remaining-work).

## Documentation

- [Setup and operation](docs/setup.md)
- [The pipeline stage by stage](docs/pipeline.md) · [Run and campaign data](docs/run-data.md)
- [Autonomy and the optimizer](docs/autonomy-and-optimizer.md) · [What the live autopilot runs showed](docs/autopilot-live-runs-2026-11-25.md)
- [Use it from an AI agent (MCP)](docs/mcp.md)
- [Experimental 8 GB local stack](docs/8gb-local-stack.md)
- [Worker guide](docs/worker-guide.md) · [Sprite renderer](docs/sprite-renderer.md) · [Review rubric](docs/review-rubric.md)
- [Packaging and releases](docs/packaging.md)
- [Plan, state and release gates](docs/plan.md) · [Training log](docs/training-log.md) · Design notes: [static pipeline](docs/design/static-pipeline.md), [characters and motion](docs/design/characters-and-motion.md)
- [Support matrix](SUPPORT.md) and [security policy](SECURITY.md)

Studio has no accounts and must not be exposed to a network. It binds to loopback by default.

## Contributing and license

Contributions must preserve typed contracts, append-only decisions, artifact hashing, lineage enforcement, and honest
capability labels. See [CONTRIBUTING.md](CONTRIBUTING.md).

The repository is licensed under Apache-2.0. Models, weights, source assets, and generated outputs may have separate
terms; review [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) before use or redistribution.
