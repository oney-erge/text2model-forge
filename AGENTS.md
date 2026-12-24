# AGENTS.md

## Project

Text2Model Forge is a text-to-3D asset compiler: a description goes in, and a
human-gated animated (or static) asset comes out through eleven named stages,
D0 through D10. `src/text2model_forge/` is the compiler -- orchestration, contracts,
worker protocol, human gates, config resolution, and the browser control
plane. `src/text2model_forge/sprites/` is the older directional-sprite renderer text2model_forge's D8/D9
stages reuse for its ComfyUI multiview client and Blender view baker.

Nothing here may depend on a specific consuming project or character/creature
identity: this is a general-purpose tool. If you find a consumer-specific
reference, that is a regression; fix it at the root rather than adding a
special case.

Use these durable sources of truth:

- `docs/plan.md` for what we want, where we are, and what comes next. It is the only plan, and it stays short enough to
  read whole (under 300 lines): update it instead of writing a new one, and move finished work out of it.
- `docs/training-log.md` for every training run, its numbers and its decision. Add each new run there, newest first.
- `docs/design/static-pipeline.md` and `docs/design/characters-and-motion.md` for designs and their evidence. Code
  comments that cite "plan §…" mean these files. They are long: **load them by section header, never whole.**
- `docs/data-curation-plan.md`, the companion to `docs/plan.md`, for preparing training data: sources, licences,
  conversion, visual review by the data-preparation AI, owner review boards and the data contracts training reads.
  `docs/plan.md` points to it and covers training.
- `docs/dataset-survey.md` with `resources/registry/datasets.json` for which training datasets exist and which
  we may train on (licence verdicts, legal background). Refresh it with
  `python -m text2model_forge.learn.dataset_survey all`; change verdicts in the registry, never in the tables.
- `README.md` for the pipeline overview, configuration, and human-control
  actions.
- `docs/pipeline.md` for Studio stages and their relationship to worker protocol IDs. Preserve serialized `AssetStage` values for existing requests and artifacts.
- `docs/run-data.md` for interpreting campaign acceptance, stage evidence and release decisions.
- `docs/worker-guide.md` for detailed worker-by-worker commands and
  qualification history.
- `docs/sprite-renderer.md` for the directional renderer's own commands.
- `src/text2model_forge/profiles/base.toml` for every configuration default and its
  meaning -- this file's comments are the parameter reference.
- `src/text2model_forge/schemas.py` and `src/text2model_forge/studio_models.py` for the data
  contracts every stage and gate decision must satisfy.

## Commands

```powershell
python -m venv .venv
.venv\Scripts\pip install -e ".[dev]"
python -m pytest tests -q
python scripts/run_tests.py             # the same tests in several processes
python scripts/run_tests.py --changed   # only those a change can reach, while you work
python -m text2model_forge demo --workspace C:/Text2ModelForgeRuns/demo
python -m text2model_forge config show --profile advanced
python -m text2model_forge studio --workspace C:/Text2ModelForgeRuns --open-browser
python -m text2model_forge studio list --workspace C:/Text2ModelForgeRuns
python -m text2model_forge doctor --deep
python -m text2model_forge workers
```

`demo` and the test suite need no GPU, Blender, ComfyUI, or Unity -- they are
the fast, always-runnable checks. `studio` and `workers` reflect live worker
availability from `config.local.toml`, which is machine-specific and
gitignored; copy `machine.example.toml` to get one.

## Architecture Boundaries

- `src/text2model_forge/schemas.py`, `src/text2model_forge/studio_models.py`: the typed contracts.
  Adding a field means updating the contract, not reading an untyped dict at
  the call site.
- `src/text2model_forge/compiler.py`, `src/text2model_forge/workers.py`, `src/text2model_forge/external_worker.py`:
  the generic job lifecycle (validate -> plan -> execute -> collect artifacts
  -> hard gates -> human approval -> promote). Stage-specific logic belongs in
  `src/text2model_forge/studio_pipeline.py`'s `_run_dN` methods, not here.
- `src/text2model_forge/lineage.py`, `src/text2model_forge/export_policy.py`: license/lineage
  enforcement. This is the most mature, most safety-critical part of the
  system -- it is what stops a gated or territory-restricted model from
  silently reaching a release export. Never weaken a check here to unblock a
  single asset; fix the asset's lineage instead.
- `src/text2model_forge/hardware.py`, `src/text2model_forge/preflight.py`: what this machine is,
  what stack that implies, and whether every cross-stage assumption holds.
  Every constant in `recommend_stack()` was discovered by a failed pipeline
  run; adding a new backend means adding its assumption here, not just its
  code, or the next person rediscovers it the same expensive way. A check
  that reports a problem must carry a `remedy` -- a diagnosis without a fix
  just moves the guessing.
- `src/text2model_forge/settings.py`: the layered configuration resolver. It only merges
  plain data and knows nothing about StudioRun; `studio_overrides()` is the
  one place that translates resolved config into StudioRun constructor
  fields. Adding a new tunable parameter means adding it to
  `src/text2model_forge/profiles/base.toml` with a comment explaining it, not inventing a
  new ad hoc default somewhere else.
- `resources/adapters/*.py`: one worker's subprocess entry point each, speaking the
  `ExternalWorkerRequest`/response file contract. An adapter must not import
  from `src/text2model_forge/studio_pipeline.py`; the dependency runs the other way.
- Repo-relative resource resolution (`Path(__file__).resolve().parents[N]`)
  is real and load-bearing throughout `resources/adapters/`, `src/text2model_forge/`, and
  `src/text2model_forge/sprites/` -- these packages assume they are running from within a full
  checkout (editable install), not as pure importable libraries. If you
  change a file's directory depth, grep for `parents[` and fix every
  offset; the test suite mostly (not entirely) catches this by exercising
  the affected code paths, so also check by hand.

## Human Gate Invariants

- A gate decision (`StudioStore.decide()`) always hash-binds the evidence it
  saw and appends to an append-only `human_decisions` list. Never make a
  decision mutate or delete history -- that traceability is the whole point
  of the human-review contract.
- `reject`, `retry`, and `edit` invalidate everything downstream of the
  stage they're recorded against; `skip` does not; `rollback` invalidates
  from its target stage forward, inclusive. Get this wrong and a run can
  promote work built on since-invalidated evidence.
- `_invalidate_from()` resets a stage to `pending` only when
  `stage.applicable` is True. A stage D0's compiled contract ruled out
  (`applicable=False` -- a static prop's rig, a material's geometry) stays
  `skipped` with its reason intact, because invalidating later work says
  nothing about whether the asset needs it. `_run_d0` is therefore the only
  place that may lift an exclusion, and it must reset applicability for
  every stage before recomputing it -- otherwise a re-compiled spec can
  never regain a stage the previous spec excluded.
- Rejection (and edit, when it carries no explicit comment) requires a
  comment -- so the record explains what should change, not just that
  something was wrong.
- Do not add a new decision type without updating `_DECISIONS`,
  `_invalidate_from`'s callers, the CLI/web layer, and a test that exercises
  its state-machine effect end to end.
- Never filter human decisions on a literal `decision == "reject"`. Use
  `CORRECTION_DECISIONS` / `latest_correction()` / `awaiting_correction()`
  from `src/text2model_forge/studio_models.py`, so `edit` keeps behaving like `reject`
  everywhere. Getting this wrong does not fail loudly -- it silently drops
  the human's correction and re-runs the stage as an unrelated fresh
  generation. There are eight such lookups across `studio_pipeline.py` and
  `studio_qwen.py`; all eight must agree.
- A parameter override parked on a stage by a retry/edit is consumed once by
  `_begin()`, which returns it and clears it. A stage runner that wants
  overrides must use `_begin()`'s return value; anything that stores an
  override without a reader is dead code.

## Autonomy and Optimizer Invariants

- A decision an agent makes over MCP is recorded with `actor="agent"`, and counts as an AI's for release. No MCP
  tool may confirm a release.
- An AI judge decision is recorded only through `StudioStore.decide(..., actor="ai_judge", judge=...)`. Never append to
  `human_decisions` directly, and never present an AI decision as a person's: `actor`, `judge_model`, `judge_review_id`
  and `needs_attention` exist so the record stays honest. `autonomy.release_status()` is the one place that decides
  whether an AI-approved asset is releasable; do not duplicate that rule.
- Gate ownership lives in `autonomy.gate_owner()`. A stage that needs a gate it does not have by default opens it with
  `StudioCoordinator._open_review_gate()` (which also marks the candidate selectable), not by hand.
- An optimizer operation (`stage_optimizer.CATALOGS`) must map to override keys its stage genuinely reads, have
  pydantic bounds, and **never relax a hard gate** (visual-change budgets, topology limits, lineage). Add the operation,
  its stage wiring and a test together; a catalog entry nothing reads is dead code. The proposal schema is a
  discriminated union of the stage's operations so the model cannot invent one; keep it that way.
- `submit()` called while a drive loop is finishing records a re-look request that `_drive_until_idle` honours only when
  the run is `running`. Do not add work to the tail of `_drive` without re-checking that window; it once lost a decision.
- Tests drive human gates by hand, so `tests/conftest.py` makes a person decide every default gate unless a test passes
  its own `autonomy` override. Autonomy tests must say what they exercise.
- Image-first projects never use a learned matting model (see `make_chroma_alpha`); the cutout is deterministic and
  fails closed with a reason.
- Pinned model sizes and digests in `model_installer.py` are verified by `scripts/verify_model_catalog.py`. Change one
  only after running it.

## Change Style

- Inspect the relevant schema, config default, and existing test before
  editing.
- Make the smallest coherent change; reuse `src/text2model_forge/settings.py`,
  `src/text2model_forge/schemas.py`, and the existing worker protocol rather than adding
  a parallel mechanism.
- A new stage parameter belongs in `src/text2model_forge/profiles/base.toml`, documented,
  with a WIRED or DOCUMENTED marker in its section comment depending on
  whether `studio_pipeline.py` actually reads it yet.
- Keep `src/text2model_forge/` and `src/text2model_forge/sprites/` decoupled from any specific consuming
  project. Treat any consumer-specific identifier as a regression.
- Prefer extending an existing adapter's typed request/response contract
  over adding a new ad hoc script.

## Verification

- Any change to `src/text2model_forge/` or `src/text2model_forge/sprites/`: run `pytest tests -q` or
  `python scripts/run_tests.py`, and `python -m text2model_forge demo --workspace <tmp>`. They are deterministic
  and require no external tools -- there is no excuse to skip them. `--changed` follows imports and is not
  enough on its own.
- A test that waits for a thread or a process takes its time limit from `tests/patience.py`, so a busy machine
  does not fail it.
- Test order is randomized (`pytest-randomly`). A failure prints its seed;
  reproduce with `--randomly-seed=N`. Do not "fix" an order-dependent
  failure by pinning the order -- it is a real shared-state bug. The one
  found so far was two `StudioStore` instances over one directory holding
  independent locks.
- A stage-level test drives the real coordinator with `worker_executor=`
  and/or `script_runner=` injected (see `tests/test_studio.py`). Fakes must
  emit the exact output roles the stage consumes and real parseable
  artifacts where the stage parses them -- a stub file that merely exists
  passes for the wrong reason and hides defects.
- A regression test must be proven to fail without its fix: revert, confirm
  the exact original error, restore. State that you did this.
- A change to the gate/decision state machine (`studio_store.py`,
  `studio_models.py`): add or update a test in `tests/test_studio.py` that
  exercises the state transition directly, following the existing
  `_awaiting_stage_with_one_candidate`-style pattern rather than driving the
  full coordinator when you only need to test `decide()`'s mechanics.
- A change to `src/text2model_forge/settings.py` or `profiles/*.toml`: add a case to
  `tests/test_settings.py` and confirm `text2model_forge config show` still resolves
  correctly for `simple` and `advanced`.
- A change to `src/text2model_forge/config.py` (worker bindings): re-verify
  `machine.example.toml` still round-trips through `load_local_config`.
- A change to an adapter, a Blender/ComfyUI script, or anything requiring a
  real worker: state plainly that it was not exercised end to end unless you
  actually ran it against real Blender/ComfyUI/GPU/Unity, and say so in the
  handoff. Do not claim a live-worker check ran without observed evidence.

## Work Budget

- The owner's direction (30 November 2026): spend effort on holistic implementation, not on testing. Build the whole
  of a planned step in `docs/plan.md`, then verify it once. Verification means the unit tests for its new contracts,
  the suite and demo above, one replay on frozen inputs and one live end-to-end run.
- Do not start campaigns, batches of live briefs, scorecard reruns or multi-arm trials unless the owner asks, or a
  decision in `docs/plan.md` cannot be made without one. In that case, name the decision first.
- AI-pipeline structure: one coordinator writes. The local model works in narrow roles (observer, planner,
  supervisor). Each role gets its context from one shared run record, built by code to a token budget. Behaviour
  that must always happen is a hook in code, not an instruction in a prompt. Repairs are typed skills that code
  validates, applies and re-measures (`docs/design/static-pipeline.md`, "Next: paint").

## Progress Reports (owner's format)

When the owner asks for progress, and at every milestone of a GPU or data programme, report in this order. Use plain
words, exact numbers and one table each.

0. **"Where are we?" means the overview, not the runs** (owner, 12 December). Give one row per model or release: *status*,
   *score against its bar*, *can do*, *cannot do*, *next step*, *what it needs* (GPU hours, agent work, the owner). Run
   names, phases and timelines come after it, or not at all.
1. **Verdict first.** One or two sentences: where things stand and whether the current line was met.
2. **Timeline table.** What happened at what time, then what runs next and when it ends. Columns: *time*, *step*,
   *result* (numbers), *verdict*.
3. **Results table.** For model runs, compare every run against the same reference on the same exam. For example,
   frozen cases out of 52, unseen rigs and performances as pass · fail, and character scores. Mark the best result.
4. **Next steps table.** Columns: *step*, *GPU time*, *ends at*, *what we gain*, *plan item*. The plan item is the
   `docs/plan.md` work order it serves (W1–W8). A step outside the plan says so, with its reason.
5. **GPU budget.** Hours used, hours left in the plan's budget, and the estimated time to complete.
6. **Corrections and open items.** Name wrong earlier claims plainly ("my diagnosis was wrong"). List what waits on
   the owner, with a link.

Quote a model's typical score, never the best of several runs: the same recipe moves by 3–4 cases of 52 by chance.
Say which sentences, rigs and performers were new to the model, because a score on training wording says little.

Keep the GPU busy back to back, or stop at the time the owner names. Never leave it idle without saying why and for
how long. Compare a pilot only with the same recipe run to the same length. Run one GPU job at a time, and never
force-stop a running GPU job; stop at a safe point.

## Who Does What (development agents)

Three kinds of agent work on this repository. Work goes to the cheapest one that can do it safely. The test: a step
that **changes a number other steps depend on** is reviewer work. That covers a definition, threshold, reader,
label rule, family, split rule or licence call. Code written to a written spec is builder work. Running a written
runbook many times is volume work. Find which kind you are, and stop at your limit.

| Role | Who | Does | Never |
| --- | --- | --- | --- |
| **Reviewer and planner** | a strong model (Claude Opus) | plans and gates in `docs/plan.md` and `docs/data-curation-plan.md`; the reviewer pass (`data-curation-plan.md` 6A) on every dataset; new readers and coordinate maths; measurement definitions; licence calls; label and family design; training design and diagnosis; result reports; final review of shared code before a commit | skip the pictures: every verdict on motion or meshes comes with rendered evidence |
| **Builder** | a mid model (Claude Sonnet) | features to a written spec, with tests; boards, renderers and results pages; refactors; running training recipes and collecting exams; CI, lint and docs consistency | change a definition, threshold, label rule or reader on its own judgement; it proposes, the reviewer decides |
| **Data worker** | the local data-preparation model (Qwen with vision, through Kilo) | the runbooks of `data-curation-plan.md`: downloads, provenance, conversion, gates, windows, verify, captions and paraphrases, visual review of every card, boards, reports from files, applying the owner's decisions, tidying; running the D6 generate-and-judge loop (11A), which calls local models as generator and judge by the owner's decision of 5 December | change readers, `src/`, `resources/training/`, thresholds, label tables, families or split rules, or the D6 schema, rubric and budgets; move a dataset past `ready_for_review`; work around a failed or impossible check. It stops and reports (rules 1.9–1.15) |

The product's own local judge (`qwen3.5:9b` in Studio) is not one of these agents. Datasets move: the data worker
takes a dataset to `ready_for_review`, the reviewer to `ready_for_owner_review`, and the owner's decisions to
`ready_for_training` (`data-curation-plan.md` section 6).

## Git and Safety

- Preserve unrelated changes and keep commits focused.
- Use the configured repository-owner identity.
- The repository owner is the only author and contributor. Never add an
  assistant, AI tool or bot as author, committer or co-author, and never add
  co-author trailers, session links, "Generated with" lines or other tool
  attribution to commits, branches, tags, pull requests (titles, descriptions,
  comments), release notes, code comments or docs. Naming a tool the product
  integrates with is fine; crediting a tool for the work is not.
- Never commit `config.local.toml` (real machine paths) -- it is gitignored;
  keep it that way.
- `resources/qualifications/*.json` records real hardware and licensing findings about
  third-party models (some gated, some territory-restricted). Read one before
  assuming it is safe to change or remove; the lineage/export-policy system
  depends on these records staying accurate.
- Finish with what changed, what was verified, what was skipped, and
  remaining risks -- especially anything that needed a live worker this
  environment did not have.


## Install and run contract

- Keep `run.bat`, `run.ps1`, `run.command`, and `run.sh` as the stable
  user entry points. They must keep the same `run`, `doctor`, `repair`,
  `docker`, `logs`, and `stop` actions where the application supports them.
- Use the `native-app-delivery` Codex skill when changing first-run setup,
  repair, Docker, or launcher behavior. That is an internal workflow name and
  must not appear in product copy or the public README.
- Keep shared install mechanics in `scripts/install-utils.ps1` and
  `scripts/install-utils.sh`. Preserve idempotent reruns, bounded transient
  retries, install locking, disk checks, user state, and `.setup/install.log`.
- Verify launcher changes with PowerShell parsing, `bash -n`, the focused
  delivery audit, and `docker compose config`. Do not run the full application
  test suite unless the change affects application behavior.
