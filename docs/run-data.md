# Run data: what every run and campaign leaves behind

This is for a person or an AI agent looking for where to optimize. Everything here is written by normal runs; nothing
needs to be rerun to answer the three questions at the end.

## A run folder

`<workspace>/studio/runs/<run id>/`:

| File | Contents |
|---|---|
| `run.json` | The typed run: brief, compiled `spec`, settings, and per stage its `state`, `iteration`, `metrics`, `evidence` (every file with its role, hash and metrics), `qwen_reviews`, `human_decisions` (also AI decisions, with `actor`) and optimizer proposals |
| `events.jsonl` | Append-only history: `event_type`, `occurred_at`, `stage_id`, `payload`, `sequence` |
| `trace.jsonl` | Timed spans (below). `parent` gives nesting; a span's own time is its `seconds` minus its children's |
| `llm/NNNN.json` | One reviewer or planner call: `purpose` (the response schema), `model`, `messages` (images as hash and size), and `attempts` with token counts, `finish_reason`, `reasoning_chars`, the raw `answer` and any schema `error` |
| `env.json` | Written once by real runs: platform, container/WSL, `gpu_drawing`, GPU and driver, memory, ComfyUI version and flags, reviewer model and digest, git commit and dirty flag, key settings |
| `active_time.json` | Pipeline seconds spent (waiting at a gate does not count) |
| `optimizer/episodes.jsonl` | One line per attempt, proposal and outcome: applied overrides, candidate and incumbent evidence, metrics |
| `D<n>_*/iteration-NN/` | The stage's files. D1: candidates, cutouts, `requirements.json`, `candidate-N/requirements_result.json`, `lower_part.png`, `qwen_review.json`. D2/D3: meshes, diagnostics, `measurements.json`, reviews. D8: paint views, verification views, `surface_review.png`. D9: delivered GLB |

### Trace span kinds

| `kind` | One span is | Extra fields |
|---|---|---|
| `stage` | one attempt of a stage | `name` = D0…D10, `iteration` |
| `llm` | one model request, including schema retries | `name` = response schema, `model`, `images`, `image_bytes`, tokens, `attempts`, `call` = file in `llm/` |
| `comfy` | one ComfyUI job | `nodes`, `settings`, `execution_seconds`, `cached_nodes` |
| `blender` | one operation or render inside Blender | `name` (e.g. `render`, `voxel_remesh`), `engine`, `samples`, `faces`, `prefix`, `view` |
| `worker`, `script`, `bake`, `surface` | a subprocess or paint step | `worker`, `job` |
| `measure` | one stage's measured checks | `name` = stage |
| `vram` | a memory handoff (small cards) | |

`status` is `ok` or the error. `text2model-forge profile <run id>` summarises a trace (`--json`, `--csv` for several
runs).

## A campaign

`text2model-forge campaign --plan <plan> --out <root>` writes `<root>/<plan>-<date>-<revision>/`:

| File | Contents |
|---|---|
| `manifest.json` | the plan, revision, hash of uncommitted changes, environment, start time |
| `workspace/studio/runs/<case>-<arm>-<n>/` | the runs, as above |
| `results.csv` | one row per run: state, accepted, failed checks, GLB size, total and per-stage seconds, attempts, model calls and seconds, renders, triangles, needs-attention stages, optimizer corrections, error |
| `summary.md` | per case and arm: accepted, completed, median seconds (per stage too), the optimizer on/off pairing, every run not accepted and why |
| `share/` | `results.csv` and `summary.md` without error text |

Bundled plans: `stool-speed` (five warm stool runs), `static-props` (stool, crate, barrel, chair, sword) and
`optimizer-ab` (optimizer on and off). Rerun with `--resume --out <campaign folder>` to continue.

"Accepted" is mechanical: delivered, every measured check on the delivered mesh passed, and the concept met the
brief's counts. It is not a judgement of how good the asset looks.

## The judge bench

`text2model-forge judge-bench --cases <folder> --out <folder>` writes `results.jsonl` (verdict and each check per case),
`summary.md/.json/.csv`, cached renders, and its own `trace.jsonl` and `llm/`. See `--help` for strategies and models.

## Answering the three questions

1. **Where did the time go?** `profile <run id>`, or `results.csv`'s per-stage columns. A large gap between a stage's
   seconds and the sum of its children is untimed work worth tracing.
2. **Which check failed, and on what evidence?** `D*/iteration-NN/measurements.json`,
   `candidate-N/requirements_result.json`, `qwen_*_review.json`; the exact model answers are in `llm/`.
3. **Did the optimizer help?** The `optimizer-ab` campaign: `summary.md`'s pairing, then `optimizer/episodes.jsonl`
   for what each correction changed.
