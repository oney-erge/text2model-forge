# Run data: what every run and campaign leaves behind

This is for a person or an AI agent looking for where to optimize. The files a run produces depend on its revision, enabled checks and furthest completed stage. Start with `run.json` and inspect the evidence for the selected candidate. A 29 November audit found examples where the selected candidate, requirement interpretation and recorded review evidence diverged; do not assume that a stage-level pass proves the selected asset met the original brief. Compare the selected artifact, its IDs and hashes, the original requirement and the underlying observations. See the [audit and evidence contract](plan.md#28-carry-context-through-the-whole-run).

## A run folder

`<workspace>/studio/runs/<run id>/`:

| File | Contents |
|---|---|
| `run.json` | The typed run: brief, compiled `spec`, settings, and per stage its `state`, `iteration`, `metrics`, `evidence` (every file with its role, hash and metrics), `qwen_reviews`, `human_decisions` (also AI decisions, with `actor`) and optimizer proposals |
| `events.jsonl` | Append-only history: `event_type`, `occurred_at`, `stage_id`, `payload`, `sequence` |
| `trace.jsonl` | Timed spans (below). `parent` gives nesting; a span's own time is its `seconds` minus its children's |
| `llm/<time>-<pid>-<n>-<id>.json` | One reviewer or planner call (older runs: `NNNN.json`): `purpose` (the response schema), `model`, `messages` (images as hash and size), and `attempts` with token counts, `finish_reason`, `reasoning_chars`, the raw `answer` and any schema `error` |
| `env.json` | Written once by real runs: platform, container/WSL, `gpu_drawing`, GPU and driver, memory, ComfyUI version and flags, reviewer model and digest, git commit and dirty flag, key settings |
| `active_time.json` | Pipeline seconds spent (waiting at a gate does not count) |
| `optimizer/episodes.jsonl` | One line per attempt, proposal and outcome: applied overrides, candidate and incumbent evidence, metrics |
| `D<n>_*/iteration-NN/` | The stage's files. D1: candidates, cutouts, `requirements.json` (the picture checks), `candidate-N/requirements_result.json`, `lower_part.png`, `qwen_review.json`. D2/D3: meshes, diagnostics, `measurements.json`, `views/` (single shape views), reviews. D8: paint views, verification views, `surface_review.png`. D9: packaged GLB for static delivery. D10: `measurements.json` and `judge.json` when those checks ran. `requirements_D<n>.json` wherever your requirements were judged: result, detail, confidence and method (`judge`, `measured`, `check`, `none`) per requirement |
| `D0_brief/requirements.json` | Your requirements as typed entries, what was dropped, corrected from your words, or cannot be verified |

`run.json` also holds `repairs`: each change made because a check failed (`target`, `stage_id` where it was seen,
`operation`, `owner` when it acts on an earlier stage) and its `outcome` (`fixed`, `not_fixed`, `inconclusive`,
`pending`). `requirement_results` on a stage keep every attempt's verdicts with the `iteration` and `artifact` they
describe. Events `intent_compiled`, `candidate_selected`, `repair_verified` and `capability_warning` mark those points.

### Trace one proposed repair

Find the proposal's `card`, `target_check` and operation in `optimizer/episodes.jsonl`. Then find the corresponding **executed attempt**, its overrides, `checks`, optional `observations` and `verification`. A proposal in advise mode or a worker failure does not establish an applied, verified change. Use the worker request to check effective bounds such as the face budget.

For an applied correction, use `parent_iteration` and `parent_evidence_id` to locate the retained candidate. A later discarded attempt may sit between it and the new result. Compare the same check on both candidates in their stage `measurements.json` files. Verification records `inconclusive` when the original failure or a required follow-up observation cannot be established. The curator reports these cases separately from fixed and still-failed outcomes. Confirm the input and selected candidate using `run.json` evidence IDs and artifact hashes, especially after a rollback. Older episodes can lack targets or observations. Keep missing outcomes unknown. A targeted fix, a campaign acceptance, and a person's visual preference answer three different questions. [Evaluation plan](plan.md#27-how-we-know-it-works)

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
| `manifest.json` | the plan, revision, hash of the tracked diff from HEAD, environment, start time |
| `workspace/studio/runs/<case>-<arm>-<n>/` | the runs, as above |
| `results.csv` | one row per run: state, accepted, failed checks, GLB size, total and per-stage seconds, attempts, model calls and seconds, renders, triangles, needs-attention stages, optimizer corrections, error |
| `summary.md` | per case and arm: accepted, completed, median seconds (per stage too), the optimizer on/off pairing, every run not accepted and why |
| `results.json` | full rows after the campaign loop finishes |
| `share/` | copy of the CSV with its error field cleared, and a summary which can still contain failure or error text. Inspect both before sharing |

Run from an activated checkout with working live services. Start with a single repetition. The runner prints the generated campaign folder. Supply the **same plan and filters** and that exact folder on resume:

```bash
text2model-forge campaign --plan stool-speed --repeat 1 --out results
# Substitute the folder printed by the first command.
text2model-forge campaign --plan stool-speed --repeat 1 --resume --out results/stool-speed-YYYYMMDD-HHMMSS-REV
```

`stool-speed` has five repetitions by default. `static-props` runs five cases once. `optimizer-ab` runs three cases with both arms over three repetitions, alternating arm order. Repetitions pair by case and index. A warm cache or a common generation seed is not guaranteed. The time budget is checked at stage boundaries. With the prior runner stopped, resume recovers runs interrupted mid-stage and continues them from the saved state. It skips existing completed runs and terminal failures or blocks outside that recovery. Use a fresh output folder for a changed experiment.

**Interpreting `accepted`.** The campaign requires a completed run, a D9 candidate GLB, successful measurement, no explicitly failed selected-concept requirement and no failed non-minor measured check. An unknown or absent concept result can still qualify. So can an uncertain measurement, a flagged final gate or a human release hold. For visual quality and release decisions inspect the D10 review, selected evidence and the bundle's `approval` record. Command exit 0 means all returned runs completed, regardless of their individual acceptance.

## The judge bench

The bench scores frozen meshes. To generate a synthetic fixture set from a checkout, run Blender in the project root (or use its full executable path). Then run the checklist against the local Ollama endpoint with the reviewer installed. Activate the project's Python environment first. Pass `--blender` with the executable path if there is no configured Blender worker.

```bash
blender --background --factory-startup --python-exit-code 1 --python scripts/judge_bench_assets.py -- results/judge-fixtures
text2model-forge judge-bench --cases results/judge-fixtures --out results/judge-baseline --set full --strategy checklist --model qwen3.5:9b
```

The synthetic fixtures reproduce the method. The reported 22-case study also includes saved real meshes and separate concept references. Add another labelled `cases.json` directory using another `--cases`. Both `holistic` strategies need `--spec` pointing to a compiled asset spec JSON. `holistic_matched` uses a board built from front and three-quarter views. The checklist also uses measurements and can choose evidence per question.

A new result directory holds `results.jsonl` (written case by case), `summary.md`, `summary.json`, `summary.csv`, and the render cache and model-call traces when applicable. `models.json` records the digest when Ollama exposes it. Repeat an interrupted command with `--resume` and the same options and inputs. Report cold rendering time separately from cached judging time.

## Answering the three questions

1. **Where did the time go?** `profile <run id>`, or `results.csv`'s per-stage columns. A large gap between a stage's
   seconds and the sum of its children is untimed work worth tracing.
2. **Which check failed, and on what evidence?** `D*/iteration-NN/measurements.json`,
   `candidate-N/requirements_result.json`, `qwen_*_review.json`; the exact model answers are in `llm/`.
3. **Did the optimizer help?** The `optimizer-ab` campaign: `summary.md`'s pairing, then `optimizer/episodes.jsonl`
   for what each correction changed.
