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

## Your requirements

At D0 the local model lists what you asked for: parts, counts, materials, colors, which side, hand or place ("on the
front", "around the middle"), shapes, states such as a closed lid, things that must be absent, and the style. Each entry
must quote your own words or it is dropped, and the words win over the model where they disagree. Code adds counts,
sided equipment, stated positions and absences, keeps every must-have, and adds two rows of its own: only the requested
object, and no part floating apart. A part named with its material ("a cork stopper") is also checked for that material.
A vague shade with no hue ("dark"), or the "back" of an object that has no defined back, is reported but cannot be
verified, so it is never repaired. Painted features (a stripe, a logo) are judged only where there is paint: on the
concept, after painting and on the final asset. The list, with what was corrected or cannot be verified, is evidence (`D0_brief/requirements.json`).

Every stage that can show a requirement judges it: D1 on the concept, D2 and D3 on single views of the bare 3D shape
(front, three-quarter, side, back, top), D8 on the painted views, D10 on the final renders. The model is told the kind
of object, one requirement, the measured numbers for that output and pictures chosen for it, and for a part your words
for that part, not the whole brief, which it would read back as an observation. Code decides from the answer: it counts the parts the model locates, reads which
side from where the item and head are, matches color and material words (a small part on a crop of it), and asks which
way a part faces for front and back. A failure is asked a second time with other pictures; disagreement is "unsure",
never a pass. Measurements answer what they can instead of the model: leg counts, seat shape, floating or separate
pieces, round or square bases, whether a stripe has any of its color, and whether a stopper is cork-colored. Each verdict is kept with the candidate it describes, so choosing an earlier
candidate reads that candidate's verdicts.

With requirements judged this way, code writes each stage's review from the verdicts and the broad "is this good?"
reviews are not asked.

A failed critical or major requirement rejects the attempt and goes to the optimizer with that requirement's words.
Every change that is applied is recorded and checked when the same stage looks again; after two changes that did not fix
a check, none further is tried and a person is asked. The report and Studio list each change and its result.
An unsure critical one is flagged for a look, and at D10 it is not a pass. Studio, the run report, `make` and campaigns
show the verdict per requirement and stage. The 9B judge's accuracy on your own labels has not been measured yet
([plan §8](design/static-pipeline.md#8-order-of-work)).

## The optimizer

At D2 and D3 the coordinator builds a **failure card** when it has recorded checks. The request carries the user's brief, must-have features and compact asset specification alongside the card. [Card construction](../src/text2model_forge/repair.py)

- The card describes the stage's responsibility, failed requirements and observations, critical passes to preserve, and upstream concept findings when available.
- The request labels the attached concept reference and candidate diagnostic by role. Region crops and joint overlays are planned evidence collectors.
- The history gives the change and the measured detail for its target when available. A count can go from one sheet-like region to four while both verdicts read `fail`. Unknown checks remain visible.
- The playbook lists likely causes and available controls for each failed check. A previous unsuccessful change for the same check moves down the list. Observed counts from past campaigns are hypotheses about what may work on this asset. [Packaged playbook](../src/text2model_forge/repair_playbook.toml)

The card also carries the whole requirement checklist with its verdicts, the changes already tried in the run and
their results, and the matching skill (evidence, tools, how a fix is verified, cost). `[optimizer].chooser` picks who
chooses among the offered changes: `model` (default), `preset` (the first change listed, with fixed parameters and no
model call) or `retry` (no change), the three arms of the repair trial.

It answers with a proposal in a schema built for that stage and that card:

```
target_check · diagnosis · root_cause · expected_effect · preserve · confidence · give_up · action
```

The generated schema restricts `action` to available operations and `target_check` to offered failures. Code also checks the specific operation/target pair and asks once for a corrected proposal on a mismatch. A card with no runnable pair yields no proposal. Code draws generation seeds. D1 can use the review-and-metrics prompt when its gate has no recorded stage checklist.

| Stage | Operations |
|---|---|
| D1 concept (at an AI-decided gate) | `concept.emphasize` (failed requirement first in the prompt, the error in the negative prompt), `concept.reseed`, `concept.more_candidates`, `concept.set_canvas` |
| D2 geometry | `geometry.reseed`, `geometry.set_quality`, `geometry.switch_backend` (only when a second backend is configured), `geometry.prepare_input`, `route.concept` |
| D3 cleanup | `cleanup.set_manifold_policy`, `cleanup.set_voxel_remesh`, `cleanup.set_component_policy`, `cleanup.set_weld_distance`, `route.concept` |
| D8 paint (at an AI-decided gate) | `surface.repaint` (failed requirement in the paint prompt, strength 0.5–0.95, new seed), `route.concept` |
| D10 final | `route.concept`, `route.geometry`, `route.surface`: only the places that can change the failed requirement, from what each earlier stage saw |

**Routing a defect to the stage that caused it.** `route.concept` is for a defect the concept caused, such as a leg
hidden behind another that the 3D model rebuilt as an extra leg; no mesh or cleanup setting can remove it. The model
chooses the route and says why; the playbook words what the new drawing must show and avoid for the failed check
(asked to write it, `qwen3.5:9b` put identifiers, two viewing angles and its own instructions into the image
prompt). It is not offered for a supplied picture, which D1 would only take in again. The stage then opens its gate
with that recommendation. When
the AI judge owns both that gate and D1 (autopilot), it records a `rollback` to D1 carrying the correction, which D1
puts first in its prompt (and the error into the negative prompt); the concept's brief checks run again on the new
drawing. When a person owns either gate, the recommendation is shown in the gate's message and nothing is rolled
back. A requirement the final asset misses is routed the same way, from D10 to the concept, the 3D step or paint.
One route per run, and one more for a different requirement; attempts a rollback discarded are not compared with or
counted toward a plateau. If the card
has no change this stage can make, the stage escalates and says which stage owns the fix rather than trying an
unrelated one.

D4 to D7 and D9 have no operations yet. For static assets `[stages.D8].denoise` sets paint strength; before painting,
the base coat takes the color asked for the whole object. The concept is drawn on a green, magenta or blue backdrop,
whichever the asset's colors do not use, so a green asset is not cut away with its background.

Rules the code enforces:

1. **No operation relaxes a gate.** Visual-change budgets, topology limits, licence and lineage checks are not
   parameters of any operation, and a test asserts it.
2. **No repeats.** A proposal whose settings equal one already tried, or that changes nothing, is rejected and
   asked again once. For a voxel remesh on a recorded Blender incumbent, the check uses the run’s face cap and whether the worker actually remeshed. A 300,000-face request under a 50,000-face cap can repeat the existing mesh exactly.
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
chooser = "model"          # model | preset | retry
stages = ["D1", "D2", "D3", "D8", "D10"]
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
`target_check`) and the observed verification result (`verification`). New attempt rows also carry `observations`, a mapping from measured check IDs to short values in words. When a correction runs, `parent_iteration` and `parent_evidence_id` identify the candidate whose settings it inherited. A `fixed` result requires a previously failed target to pass while all previously passing checks still pass. Lost evidence produces `inconclusive` when it prevents verifying a fix. Earlier rows may contain only verdicts. Use the stage’s `measurements.json` for full values and the evidence ID of the accepted candidate for comparisons across a rollback.

`scripts/repair_bench.py` replays saved failures through the older prompt and the failure card with the live model
using the reference approved at the time of the attempt and recoverable worker/ComfyUI settings. It counts usable proposals, changes that fit the failed check, diagnoses mentioning raw mesh metrics, and seconds per
call (test tier T1r in the [plan](design/static-pipeline.md#7-tests-and-the-data-they-leave)). The replay also scores `first_choice`, the first offered operation and target without a model call. That baseline has no numeric parameters or generated asset. The loop changes generation settings during the run. Its episodes can support later evaluation or training. The shipped optimizer does not update the 9B model weights.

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
