# Autonomy and the optimizer

Two independent settings decide how a run behaves. **Autonomy** decides who signs off at each gate. The
**optimizer** decides whether a stage that misses its goal is corrected or simply re-rolled. Both live in
`profiles/base.toml`, are copied onto each run when it is created, and can be set per run in Studio, with
`make --autonomy N`, or through MCP.

## Autonomy levels

The table gives the default owners of applicable gates. Some stages can use measured evidence alone. Stage overrides and escalation can change who is asked.

| Level | Person decides | AI judge decides |
|---|---|---|
| 1 Guided | D1, D2, D3, D4, D7, D8, D10 | nothing |
| 2 Checkpoints (default) | D1, D10 | D4, D7, D8, when the review's hard requirements are met, its recommended candidate is selectable, and confidence is at least `min_judge_confidence` |
| 3 Autopilot | nothing | everything, including D10 |

D2 and D3 normally approve themselves when their numeric gates and the review pass. At level 1 they also stop for a
person.

The judge's own "please look at this" flag does not veto an approval (the reviewer's schema defaults it to true, so
honouring it would make level 2 ask almost every time). It marks the decision **needs attention** instead, which
shows in Studio, the run report, the bundle manifest and `make`'s summary.

### When the judge is stuck

At a gate it owns, a failed review becomes a rejection with the reviewer's issues and suggested changes as the
comment, up to `max_ai_rejections` times (default 2). After that:

- level 3 with `on_stuck = "deliver_best"` (default) approves the best selectable attempt and flags it needs
  attention; `"fail"` stops and says why. Level 3 never asks, so `"ask"` behaves as `"deliver_best"`.
- levels 1 and 2 hand the gate to a person.

For static delivery, D10 checks the delivered GLB. Its configured mode determines which visual and measured evidence contributes to the review. [D10 modes](pipeline.md#how-a-stage-is-judged)

D10 is never rejected in a loop: rejecting it only regenerates the same package,
so a judge that cannot approve D10 is stuck immediately (level 3 then ships it flagged for attention).

A run with a triangle budget (from its intended use, or `[budgets].max_triangles`) has D3's cleanup decimate to fit
it; D9 still measures the delivered file and reports anything over.

### Overrides

```toml
[autonomy]
level = 2
min_judge_confidence = 0.65
on_stuck = "deliver_best"      # ask | deliver_best | fail
max_ai_rejections = 2
human_stages = []              # force a person here at any level, e.g. ["D1"]
ai_stages = []                 # let the judge decide here at any level
release_requires_human = true
```

`human_stages` wins over `ai_stages`. Setting `human_stages = ["D1", "D4", "D7", "D8", "D10"]` at level 2 reproduces
the behaviour before autonomy existed.

### What the record shows

An AI decision is an ordinary entry in the stage's append-only `human_decisions`, with `actor = "ai_judge"`, the model,
the review id, the judge's confidence, the autonomy level, and `needs_attention`. It is hash-bound to the evidence it
saw exactly as a person's is, and it goes through the same `StudioStore.decide()` validation and invalidation.

### Release confirmation

When the final approval (D10) was made by an AI, either the judge or an agent over MCP, the run is **not
releasable** until a person confirms it:

```bash
text2model-forge confirm-release RUN_ID --by "Your Name"
```

(or the button on the run page; there is deliberately no MCP tool for it). The confirmation is a separate event; the
AI decision is never rewritten. `make --profile hands-off` selects level 3 and `release_requires_human = false`. The actor remains visible and model lineage rules still apply.

## The optimizer

When a stage's attempt fails a recorded check, the vision model gets a **failure card** instead of the stage's raw
metrics ([repair.py](../src/text2model_forge/repair.py)):

- where the stage sits: what it produces, its input, and what later stages repair;
- each failed check with the brief's wording and the measured value, and the critical checks that passed;
- the numbers that are normal at this stage and must not be diagnosed (raw-mesh components, watertightness and
  triangle counts at D2, which cleanup handles);
- what the concept itself got right or wrong, for a failure found in the mesh;
- one line per earlier attempt: what changed and what each check did ("octree_resolution 256->384: fixed sheets");
- a short list of changes that address the failed check, from
  [repair_playbook.toml](../src/text2model_forge/repair_playbook.toml), each with its likely cause and its record in
  past campaigns. A change already tried in this run without fixing its check moves to the end.

It answers with a proposal in a schema built for that stage and that card:

```
target_check · diagnosis · root_cause · expected_effect · preserve · confidence · give_up · action
```

`action` is a discriminated union of the card's changes only, so the constrained decoding in Ollama cannot produce an
operation that does not exist or does not address the failure; `target_check` must name one of the failed checks.
Code draws seeds; the model never chooses one. After the next attempt the episode records whether the targeted check
now passes (`fixed`, `not_fixed`, `regressed`). A stage whose checks are not recorded (D1 at a gate, or a mesh that
could not be measured) still gets the older prompt over its metrics and the reviewer's findings.

| Stage | Operations |
|---|---|
| D1 concept (at an AI-decided gate) | `concept.reseed`, `concept.more_candidates`, `concept.set_canvas` |
| D2 geometry | `geometry.reseed`, `geometry.set_quality`, `geometry.switch_backend` (only when a second backend is configured), `geometry.prepare_input`, `route.concept` |
| D3 cleanup | `cleanup.set_manifold_policy`, `cleanup.set_voxel_remesh`, `cleanup.set_component_policy`, `cleanup.set_weld_distance`, `route.concept` |

**Routing a defect to the stage that caused it.** `route.concept` is for a defect the concept caused, such as a leg
hidden behind another that the 3D model rebuilt as an extra leg; no mesh or cleanup setting can remove it. The model
writes what the new drawing must show and what to avoid. The stage then opens its gate with that recommendation. When
the AI judge owns both that gate and D1 (autopilot), it records a `rollback` to D1 carrying the correction, which D1
puts first in its prompt (and the error into the negative prompt); the concept's brief checks run again on the new
drawing. When a person owns either gate, the recommendation is shown in the gate's message and nothing is rolled
back. One route per run; attempts a rollback discarded are not compared with or counted toward a plateau. If the card
has no change this stage can make, the stage escalates and says which stage owns the fix rather than trying an
unrelated one.

D4 to D9 have no operations yet. For static assets `[stages.D8].denoise` sets paint strength. There is no typed D8 optimizer operation for it.

Rules the code enforces:

1. **No operation relaxes a gate.** Visual-change budgets, topology limits, licence and lineage checks are not
   parameters of any operation, and a test asserts it.
2. **No repeats.** A proposal whose settings equal one already tried, or that changes nothing, is rejected and
   asked again once.
3. **Hard numbers outrank the referee.** An attempt that clears the hard gates the incumbent failed is an improvement
   without a vote. One that fails a gate the incumbent cleared is a regression. When both attempts have the same gate status and both record a measured-failure count, the lower count wins before a visual comparison.
4. **Blinded and position-independent.** Otherwise a new attempt is compared with the incumbent by the referee,
   asked twice with the options swapped. If the two answers disagree the result is `uncertain` and the incumbent
   stays.
5. **Keep the best.** When a stage escalates, the gate points at the best attempt, and the next stage consumes the
   attempt a decision selected, not just the newest.
6. **Stop on a plateau.** After `plateau_limit` corrections in a row without a material improvement, the stage
   escalates.
7. **Only runnable options are offered.** `geometry.switch_backend` appears only when a second backend can actually run
   here (a worker with a machine binding, or Hunyuan3D with its checkpoint present in ComfyUI). The schema's own enumeration is narrowed to those, so the model cannot name one that is not installed.
8. **A correction that crashes is rolled back.** The failure is saved as evidence, the correction is recorded as
   `failed_to_run` so it is never proposed again, and the stage retries without it.
9. **An outage is not a verdict.** If the reviewer itself fails (timeout, error), that is not spent as a rejection of the
   asset: at autopilot the best candidate by deterministic score ships flagged needs attention, otherwise a person is
   asked.
10. **A crash does not cost the best attempt.** If the attempt after the stage's limit (the one the judge asked for at
    the escalated gate) crashes, the gate opens on the best attempt so far, carrying a review of the crash, so the
    judge or a person can still decide.
11. **Failure is not fatal.** If the model server is unreachable or its answer is unusable, the stage falls back to
   the previous behaviour (re-roll the seed).
12. **A software failure is not a defect of the asset.** An error such as `FileExistsError` or a parsing failure never
    reaches the optimizer, and neither does a reviewer that failed to answer.

A worker that fails its own hard gate (cleanup's component count, topology or visual-change budget) is treated the
same way: the failure becomes evidence, the judge proposes a correction, and the stage retries. Timeouts,
cancellations and out-of-memory failures are not parameter problems and keep using the existing retry path.

```toml
[optimizer]
enabled = true
mode = "auto"              # auto applies the proposal; advise records it and changes nothing
stages = ["D1", "D2", "D3"]
max_attempts = 3
plateau_limit = 1
blinded_comparison = true
min_confidence = 0.35
```

### The episode log

When a supported stage records an episode, `optimizer/episodes.jsonl` contains each proposal (with the failure card
it was shown under `card`), the settings an attempt actually ran with, its outcome (`baseline`,
`material_improvement`, `regression`, `no_meaningful_difference`, `uncertain`, `failed_hard_gate`), which attempt was
the best afterwards, the attempt's check results (`checks`), the change that produced it (`operation`,
`target_check`) and whether that change fixed its target (`verification`).

`scripts/repair_bench.py` replays saved failures through the older prompt and the failure card with the live model
and counts usable proposals, changes that fit the failed check, diagnoses that blame non-defects, and seconds per
call (test tier T1r in the [plan](plan.md#7-tests-and-the-data-they-leave)). The loop changes generation settings during the run. Its episodes can support later evaluation or training. The shipped optimizer does not update the 9B model weights.

### Measuring it

```bash
text2model-forge experiment --out results/ --cases cargo-crate,oak-barrel --max-run-minutes 45
text2model-forge score-preferences --key results/preference_key.json --votes votes.json
```

Each prompt runs with the optimizer off and on from the same settings. `results.json` has per-run facts, per-arm
totals, a paired comparison and an exact sign test. `preference.html` shows each pair with the order randomised and
nothing naming the arm; open it, choose, copy the votes JSON out, and `score-preferences` joins it to the key.
"Passed" is mechanical (delivered, nothing flagged, inside its budget) and is not a quality judgement.

### Does the judge deserve the autonomy?

```bash
text2model-forge judge-agreement
```

Every gate a person decides is a labelled example of what the judge's own review implied. The report gives, per
stage, how often they agreed, how often the judge would have approved something a person rejected (and the other
way round), and, once there are enough examples, a suggested `min_judge_confidence`. It never changes a setting by
itself. It is also on the dashboard and at `/api/v1/judge-agreement`.
