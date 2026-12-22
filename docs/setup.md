# Setup and operation

Everything beyond the quick start in the [README](../README.md): launcher options, AI stacks, Docker, manual installation, Studio and headless control, configuration, the repository layout and verification.

## Launcher details

The core install opens Studio. Choose **Try sample project** to view a completed example without downloading models.

## AI setup in Studio

Use **Set up** to choose a reviewer and find model weights by name or task. LocalDeploy manages local models and exposes a model endpoint. Ollama also works directly. For a cloud reviewer, connect an OpenAI or Claude API key and choose a vision-capable model ID that supports tools in **New project → Options**. The provider receives the brief and images used for review. [LocalDeploy setup](https://github.com/oney-erge/LocalDeploy)

Keys entered into a loopback Studio session are held by that process. Set `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` in the Studio process environment for container and unattended runs.

Choose a concept model, a reconstruction model, and the required painting weights from the catalog. The page shows sizes, terms, and download progress. To use an existing ComfyUI installation, start ComfyUI and point Studio’s catalog at its models directory with `TEXT2MODEL_FORGE_COMFY_MODELS`. The native launcher installs the worker stack and sets up the Blender binding.

## Launcher commands

The root launchers expose the same operational vocabulary everywhere:
`run` (the default), `doctor`, `repair`, `docker`, `logs`, and `stop`. On
Windows use `run.bat` or `run.ps1`; on macOS use `run.command`; on Linux use
`run.sh`. The Docker launcher waits for Studio to answer before opening it.
The walkthrough creates a completed sample project with deterministic local PNG and GLB
artifacts, explicit synthetic-evidence labels, recorded gates, and provenance.
Use it to learn the interface before downloading a model stack. It is not a
generation result or qualification evidence.

For every install option -- the full local AI stack, repair, a deep doctor
report -- use the native launcher directly. `start` is idempotent: it installs
or repairs missing components and then starts Studio. Both launchers use
bounded retries, prefer non-admin installation, request elevation only when
needed, preserve an existing ignored `config.local.toml`, run a deterministic
smoke test, and show step progress.

Setup also checks free disk space before large model downloads, prevents two
installs from changing the managed environment at once, and records failures in
`.setup/install.log`.

Windows PowerShell:

```powershell
.\text2model-forge.ps1

# Explicit examples
.\text2model-forge.ps1 -Action install -AiStack core -IncludeDev
.\text2model-forge.ps1 -Action repair -AiStack existing -MaxAttempts 5
.\text2model-forge.ps1 -Action doctor -NoElevation -NoBrowser
```

Linux or macOS:

```bash
bash ./text2model-forge.sh

# Explicit examples
bash ./text2model-forge.sh install --ai-stack core --include-dev
bash ./text2model-forge.sh repair --ai-stack existing --max-attempts 5
bash ./text2model-forge.sh doctor --no-elevation --no-browser
```

Available AI stacks:

| Choice | Installs or uses |
|---|---|
| `auto` | Interactive selection, or safe automatic detection |
| `qwen` | Ollama reviewer, ComfyUI, Z-Image Turbo by default, SDXL surface support, optional image-to-3D |
| `sdxl` | Ollama reviewer, ComfyUI, SDXL concept/surface support, optional image-to-3D |
| `existing` | Existing local ComfyUI, reviewer, Blender, and model installations |
| `core` | Control plane only; no large generation models |

Model downloads require their explicit license flags in non-interactive mode.
ComfyUI weights and managed tools go under ignored `runtime/`. Ollama uses its own model store. Runs default to
`~/Text2ModelForgeRuns` (or the Windows user-profile equivalent).

For the measured low-VRAM path and its limitations, see the
[experimental 8 GB local stack](8gb-local-stack.md).

The 8 GB profile does not pretend a small card is a 24 GB card. It serializes
GPU work, unloads the inactive model family, checks live free VRAM before each
heavy call, reserves driver/display headroom, uses tiled VAE decode, and spends
extra time on independent concept candidates. Deterministic pixel gates discard
unsafe candidates before the reviewer compares only the best few. This keeps
peak residency bounded; it improves the chance of a good input but cannot make
a small model mathematically equivalent to a 27B model or qualify untested 3D
quality.

## Docker

The container runs Studio as an unprivileged UID, persists work in a named
volume, and publishes Studio only on host loopback. Ollama is included;
GPU-heavy ComfyUI normally remains host-native.

```bash
docker compose config --quiet
docker compose up --build
```

Open <http://127.0.0.1:8766>. For an NVIDIA runtime, layer the GPU override:

```bash
docker compose -f compose.yaml -f compose.nvidia.yaml up --build
```

Compose starts Studio and Ollama. Use the optional `models` profile to pull the `qwen3.5:9b` reviewer into the container's Ollama volume. Verify the installed tag after the pull completes:

```bash
docker compose --profile models up -d --build
docker compose logs -f reviewer-model
docker compose exec ollama ollama list
```

For real generation, the configured ComfyUI endpoint must also be reachable from Studio. The [fresh-machine check](#fresh-machine-checks) exercises a separate path by running the native installer inside a disposable OS container.

Do not publish Studio directly to a LAN or the internet. It has no user account
or authorization boundary.

## Manual core installation

Python 3.12 is the supported runtime.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install --require-hashes -r requirements-dev.lock
.venv\Scripts\python -m pip install --no-deps --no-build-isolation -e .
.venv\Scripts\python -m text2model_forge doctor
.venv\Scripts\python -m text2model_forge demo --workspace C:/Text2ModelForgeRuns/demo
.venv\Scripts\python -m text2model_forge studio --workspace C:/Text2ModelForgeRuns --open-browser
```

On Linux or macOS replace `.venv\Scripts\python` with `.venv/bin/python`.
The lock files are hash-pinned exports from `pyproject.toml`; see
[Packaging](packaging.md) before changing dependencies.

## Studio and headless control

Studio binds to `127.0.0.1` by default. Its primary UI is organized around
projects, six user-facing production phases, large evidence previews, and one
focused human-decision panel. The exact D0 to D10 stage record, generation
settings, worker controls, metrics, and append-only event history remain under
progressively disclosed technical views. The responsive layout reflows to a
single column at phone widths without hiding gate decisions or evidence.

A new project begins with a plain-language brief plus optional intended-use and
must-have fields. Model, profile, checkpoint, candidate-budget, and device
controls remain available under generation options. The 8 GB profile is
selected automatically when the detected primary GPU is in that class; all
profiles remain manually selectable.

```powershell
python -m text2model_forge studio --workspace C:/Text2ModelForgeRuns --open-browser
python -m text2model_forge studio list --workspace C:/Text2ModelForgeRuns
python -m text2model_forge studio show --workspace C:/Text2ModelForgeRuns --run-id <run-id>
python -m text2model_forge studio decide --workspace C:/Text2ModelForgeRuns `
  --run-id <run-id> --stage-id D1 --decision approve `
  --selected-evidence-id <evidence-id>
```

At a gate, a person may approve, reject, retry, edit with parameter overrides,
skip an inapplicable stage, or roll back. At a human-owned gate, use the AI recommendation button to confirm its selection. At AI-owned gates the autonomy policy can record the decision automatically. Headless clients can
record the same provenance with `--assisted-by-review-id <review-id>`.

Read-only versioned endpoints are available at `/api/v1/projects`,
`/api/v1/projects/<run-id>`, `/api/v1/projects/<run-id>/events`, and
`/api/v1/system/setup-options`. Browser and CLI processes serialize workspace
mutations through the same advisory lock, and stale revisions are rejected
instead of silently replacing newer run state.

## Configuration and workers

Configuration resolves in this order:

1. `src/text2model_forge/profiles/base.toml`
2. a named profile such as `simple`, `advanced`, or `8gb`
3. machine-local `config.local.toml`
4. per-run Studio overrides

Copy `machine.example.toml` to `config.local.toml` and edit only real local
paths. The file is ignored deliberately.

```powershell
python -m text2model_forge config show --profile simple
python -m text2model_forge config show --profile advanced
python -m text2model_forge workers
python -m text2model_forge doctor --deep
```

Worker manifests live in `resources/workers/`; measured model and hardware
evidence lives in `resources/qualifications/`. Lifecycle labels in those files,
not README prose, are authoritative. See the [worker guide](worker-guide.md).

The optional directional-sprite subsystem is exposed as
`text2model-sprites`; see [Sprite renderer](sprite-renderer.md).

### TripoSG on an 8 GB Windows card

`program sculpt` models its drawings with TripoSG 1.5B. This environment was measured on an 8 GB RTX 3080 Laptop GPU on 21 December 2026 and takes about 14 GB of disk. Pick a folder outside the checkout.

```powershell
$triposg = "D:/LocalModels/triposg"
git clone https://github.com/VAST-AI-Research/TripoSG "$triposg/source"
git -C "$triposg/source" checkout fc5c40990181e2a756c4e0b1c2f4d6b5202faf8c
py -3.12 -m venv "$triposg/venv"
$python = "$triposg/venv/Scripts/python.exe"
& $python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
& $python -m pip install -r resources/environments/triposg-windows-cu128.requirements.txt
& $python -c "from huggingface_hub import snapshot_download; snapshot_download('VAST-AI/TripoSG', revision='2c1c516d22d58db486a058d98d31bb6177344e06', local_dir=r'$triposg/weights')"
```

Then copy the `triposg.1.5b` block from `machine.example.toml` into `config.local.toml` and fill in the three paths. `TEXT2MODEL_FORGE_TRIPOSG_COMPAT` is `resources/compat/diso` in this checkout. It stands in for a compiled extractor that the worker never uses.

The weights are MIT. One source file every run uses, `triposg/models/transformers/triposg_transformer.py`, carries the Tencent Hunyuan Community License. Its territory excludes the European Union and its section 5(c) covers outputs, so read it before you release anything made this way.

## Repository layout

```text
src/text2model_forge/       Installable compiler, Studio, contracts, and sprites
resources/adapters/         Typed subprocess entry points for external workers
resources/workers/          Portable worker manifests
resources/qualifications/   Hash-bound worker/model qualification evidence
resources/blender/          Blender-side scripts
resources/unity_smoke_template/
                            Isolated optional runtime-validation project
resources/{assets,characters,creatures,genesis,presets}/
                            Portable examples and reusable contracts
docs/                       Maintained operator and architecture guides
tests/                      Deterministic unit, contract, CLI, and HTTP tests
docker/                     Container-only machine configuration
```

`src/` contains importable code. `resources/` contains files invoked or loaded
at runtime from either a source checkout or an installed wheel. Model weights,
generated runs, caches, secrets, and machine-specific configuration do not
belong in Git.

## Verification

The always-runnable checks require no GPU, Blender, ComfyUI, Ollama, or Unity:

```powershell
python -m pytest tests -q
python -m text2model_forge demo --workspace <temporary-directory>
python -m build
```

Tests use randomized order. A fake-worker pass proves coordinator behavior and
contracts; it does not qualify live model quality. Any worker change must state
which real hardware path, if any, was exercised.

## First-run setup, models and Blender

`./run.sh` installs the control plane only. Models come from Studio's **Set up** page (`/setup`): each model shows
its size, licence and purpose, a model that has terms (SDXL, Hunyuan3D-2) needs an explicit tick, and one button
downloads the ticked set with one progress bar per file, speed and time left. Downloads resume, and a catalog weight downloaded directly by Studio is moved
into place only after its SHA-256 matches the pinned value in `src/text2model_forge/model_installer.py`. Ollama manages its own model pulls. A running
download also shows in the header on every page. `python scripts/verify_model_catalog.py` re-checks every pinned size
and digest against upstream.

Stage D8 records exactly which weights painted each surface, in `<workspace>/models/model-registry.json`. Studio
records a file by itself only when its SHA-256 matches the pinned catalog value. If you paint with any other
checkpoint, or your ComfyUI keeps its models elsewhere (point `TEXT2MODEL_FORGE_COMFY_MODELS` at it), register
the file under your name once:

```bash
text2model-forge register-model --file ComfyUI/models/checkpoints/my_checkpoint.safetensors --by "Your Name" --workspace ~/Text2ModelForgeRuns
```

For live generation, install the worker programs as well as their models. If core Studio is running, stop its foreground terminal with Ctrl+C before starting another Studio on the same port. The commands below assume you have reviewed and accepted the SDXL and Hunyuan terms. For interactive choices, omit the acceptance and non-interactive flags. Allow space for tens of gigabytes of weights and dependencies.

**Linux or macOS shell**

```bash
./run.sh install --ai-stack qwen --accept-sdxl-license --accept-hunyuan-license --non-interactive
./run.sh --ai-stack existing
```

**Windows PowerShell**

```powershell
.\text2model-forge.ps1 -Action install -AiStack qwen -AcceptSdxlLicense -AcceptHunyuanLicense -NonInteractive
.\text2model-forge.ps1 -Action start -AiStack existing
```

Keep the service terminal open. In a second terminal at the checkout, activate the environment for the `text2model-forge` commands below (`source .venv/bin/activate` or `.\.venv\Scripts\Activate.ps1`). Alternatively use `.venv/bin/python -m text2model_forge` or `.\.venv\Scripts\python.exe -m text2model_forge` directly. Run `text2model-forge doctor --deep` and resolve any reported worker or model problems before starting a live project. On an 8 GB card see the [measured profile and reviewer setup](8gb-local-stack.md).

| Option | Meaning |
|---|---|
| `--concept-model z-image` (default) | Install Z-Image Turbo (about 12 GB, about a minute per image) as the concept model |
| `--concept-model qwen-image` | Install Qwen Image 2512 (about 30 GB, about ten minutes per image) instead |
| `--concept-model both` | Install both |

The native launchers look for an available Blender executable. On Linux and Windows the managed portable installer pins Blender 4.5.17 LTS and checks its digest. On macOS the launcher can use Homebrew. Check the resolved Blender version when comparing runs.

## Making an asset from the command line

```bash
text2model-forge make "a sturdy oak barrel with iron hoops" --autonomy 3 --use "Game-ready asset" --out barrel.glb
text2model-forge make --image reference.png --autonomy 2
text2model-forge make --resume RUN_ID            # after deciding a gate in Studio
text2model-forge export RUN_ID --out barrel.bundle
text2model-forge export RUN_ID --out barrel.bundle --verify   # re-hash an existing bundle
text2model-forge report RUN_ID --out report.html
```

`make` shows live progress, asks at the terminal for any gate your autonomy level reserves for you (or exits with
code 3 and the exact commands to continue when there is no terminal), and exits 0 on a delivered asset, 1 on a
failure, 2 on a setup problem. `--out x.glb` writes the file and a `x.bundle/` folder beside it; the bundle holds
`asset.glb`, the approved concept, `report.html`, and `manifest.json` with a SHA-256 for every file and only relative
paths. See [Autonomy and the optimizer](autonomy-and-optimizer.md) and [MCP](mcp.md).

### Animated characters

A deformable character is rigged and given idle, walk, attack, hit and death clips, retargeted from a donor
animation. The installer does not fetch that donor. Download the free CC0 Universal Animation Library (Standard)
from <https://quaternius.com/packs/universalanimationlibrary.html> and unzip it into
`<workspace>/sources/quaternius_universal_animation_library_standard/`, where `<workspace>` is `workspace_root` in
`config.local.toml`. `text2model-forge doctor` reports whether the file is found. Without it a character run stops
at the motion stage and can be continued once the file is in place. Rigging and animation are experimental.

## Native Windows, measured

On 27 November 2026 a first full install (`-Action install -AiStack qwen`) on Windows 11 with an RTX 5090 took 43
minutes and about 40 GB: ComfyUI with its models 30 GB, `qwen3.5:9b` 6.6 GB, Blender and downloaded archives 3 GB.
It needed no administrator prompt. A second run took 7 seconds. Downloads resume, so an interrupted install can be run
again. The archives in `runtime/downloads/` can be deleted afterwards.

## Fresh-machine checks

`scripts/fresh-machine-check.sh` starts a throwaway container from a stock distribution image, adds only what a
developer machine already has, copies the working tree in as a normal user with sudo, follows the README, and times
every step. CI runs it on Ubuntu 24.04, Ubuntu 22.04, Debian 12 and Fedora 41 whenever a launcher changes.

Run from Bash with Docker available. The first command checks core only. The GPU example requires WSL2 GPU passthrough. Save the console outside the checkout so the harness does not copy its own log into the container.

```bash
bash scripts/fresh-machine-check.sh --image debian:12
set -o pipefail
logdir=$(mktemp -d)
bash scripts/fresh-machine-check.sh --image ubuntu:24.04 --stack qwen --gpu wsl --keep --output "$logdir" 2>&1 | tee "$logdir/console.log"
```

After installation, the GPU check starts Ollama, ComfyUI and Studio and runs `make --autonomy 3` on a crate brief by default. The console records elapsed times and the container name. `--keep` preserves the logs if setup exits before `--output` copies them. Substitute the printed name for `CONTAINER` in `docker cp CONTAINER:/home/newuser/install.log "$logdir/install.log"`. Later steps write `/home/newuser/services.log` and `/home/newuser/make.log`.

On 26 November 2026 the saved Ubuntu 24.04 GPU attempt opened Studio in 14 s and restarted in 2 s. The full install stopped after 3,720 s when curl reported an interrupted HTTP/2 transfer (exit 92). That attempt never reached generation. The current download helpers retain partial files and retry interrupted transfers. A new cold run is still needed to verify the entire path. Separate runs on a provisioned stack produced GLBs. [Evidence and cold-install qualification criteria](plan.md#where-it-stands)

Bugs this found and fixed: a stock Ubuntu `python3` has no `venv`/`ensurepip`, so the first run died with "No module
named pip" and `repair` could not recover (the `uv` fallback created an environment without pip, and an
environment that could not install packages was treated as healthy); and the official Ollama installer needs `zstd`,
which a stock Ubuntu does not ship, while the launcher blamed "administrator access".
