# Text2Model Forge plan

Updated 27 November 2026, evening · the single plan for this repository. It replaces the first-run and adoption plan,
the judge and speed addendum (both in [docs/archive/](archive/) with their evidence), the work items that were in
[ROADMAP.md](../ROADMAP.md) and the earlier plan pages. Change this file instead of starting another plan, and date
every number you add.

## What done means

1. **Text or a picture in, a usable game asset out.** A typed brief, a concept image (or the user's picture, cut out),
   a 3D mesh, cleanup, texture, and an optional rig and animation. The result is a GLB that reimports and matches the
   brief. A user can stop at a textured model or at a rig and add motion later without regenerating anything.
2. **Fast on the machine it runs on.** On an RTX 5090, a stool goes from brief to judged, textured GLB in **under 60 s
   warm**, then 30 s. A textured, rigged humanoid with one clip takes under 3 minutes. Cold start and model downloads
   are reported separately and never hidden.
3. **A local 9B that repairs, not only judges.** `qwen3.5:9b` is the default everywhere a stage needs visual judgment
   or a correction (27B is an optional setting, never a requirement). When a check fails, the model is told where in
   the pipeline it is, which check failed with its numbers, what was already tried and what happened, and which inputs
   can change. It answers with the next input change, and code verifies that the change fixed the failed check.
4. **The person chooses how often to be asked.** Autonomy 1 (guided), 2 (checkpoints), 3 (autopilot), plus a
   hands-off setting that asks nothing at all. Every AI decision is recorded as the AI's.
5. **Every model is a setting.** Concept, image-to-3D, texture, rig, motion and judge are config keys. Defaults are
   chosen by measurement on the target hardware, with the licence checks that already exist.
6. **A first run without friction.** One command installs everything, including the 9B, with real progress. A sample
   project opens before any download, and the README shows a real result.
7. **Every run leaves data an AI can analyse.** Time, model calls, renders, measurements, decisions, repairs and
   environment in one documented layout, so an agent can find where to optimize without rerunning anything.

## Where it stands

Evidence reviewed 27 November 2026. "Accepted" is the campaign's mechanical rule (completed, a GLB, no failed measured
check); judge verdicts are reported separately and no person has judged these assets. Run IDs refer to local records
in the sibling `forge-bench/` directory; the procedure is reproducible with [Setup](setup.md#fresh-machine-checks) and
[Run data](run-data.md).

| Area | Observed evidence | Open |
|---|---|---|
| Static props | Native `stool-speed` at `699933f` (`native-stool-speed-699933f`): **5/5 accepted, median 91.5 s** (117 s at `d44d590`), best 79 s, one mesh attempt in every run. Barrel, chair, crate and sword came out usable after the 27 November fixes. | A person's verdicts. |
| Characters | Not working end to end. The heuristic rig does not fit generated characters; motion supports exactly one right-hand weapon; a green subject was keyed away with the green backdrop; a goblin resembled a franchise character (now checked at D1, §4). | §4 |
| Speed | At `699933f`, stage medians D0 3, D1 16, D2 22, D3 5, D8 28, D9 3, D10 6 s; run median 91.5 s. Before: D2 46 s (three of five stools paid for a second mesh attempt the reviewer did not need, §1) and D8 37 s. | §3 |
| Optimizer | Native on/off comparison: 8/9 vs 7/9 accepted, paired better 2, worse 1, same 6 (p = 1.0). No measurable benefit. Why: §1. The repair loop (§2) is implemented; on 37 saved failures its choice fits the failed check 36 times against 23 for the old prompt. Live at `699933f` (9 pairs): accepted 8/9 in both arms (better 1, worse 1, same 7, p = 1.0); 4 corrections, each naming its target: 2 fixed it, 2 did not; no unusable proposals (14 of 29 before). | §2.7 |
| Final judge (D10) | 28 final verdicts: 4 pass, 5 reject, 19 uncertain. Uncertainty comes from the two view orders disagreeing and from the "stray strands" measurement answering "unknown" on chairs and crates. An unsure visual answer now gets a second look with renders cropped to the asset (it settled 18 of 31 saved unsure answers). | strands measurement |
| First run | Native Windows full install: 43 min, about 40 GB, no administrator prompt; re-run 7 s. Fresh Ubuntu GPU install not repeated since the resume fix. | §6 |
| Tests | Windows 748 passed, 6 skipped; Linux 737 passed, 13 skipped (4 more pass once a git repo and browser libraries exist). | |

## 1. Diagnosis: the AI vetoes, it does not repair

**Question:** is the weakest link the measurements, a model, the workflow, or an AI that lacks context?
**Answer, from 43 saved runs with optimizer logs (11 campaigns, 25–27 November):** the workflow around the AI. The
9B is asked broad questions with the wrong evidence, its verdict is used as a reject switch, and when it is asked for a
correction it gets unlabelled raw numbers, no account of where it is in the pipeline, and levers that do not reach the
cause. The measurements are mostly right, and the 9B chose well on the few occasions it was given the right lever.

| What happens | Evidence (27 Nov) | Consequence |
|---|---|---|
| **The D2 reviewer vetoes sound meshes.** It is asked "is this a credible cleanup input?" about a four-view orthographic render, where legs hide behind each other. | 54 of 71 D2 attempts failed; **28 of the 54 passed every measured check** and were vetoed only by the reviewer. Example: `native-stool-speed-d44d590/stool-default-3`, a clean three-legged stool, called "catastrophic geometry: missing leg", plus "excessive polygon count", which cleanup reduces anyway. | A second mesh attempt costs ~23 s; the retry is judged the same way. 24 of 29 retries made "no meaningful difference". |
| **The optimizer gets raw numbers without labels.** It receives every stage metric (1,542 connected components, not watertight, 285k triangles) without being told which are failures, which are normal for a raw reconstruction, or which the next stage repairs. | **19 of 34 diagnoses** cite raw-mesh numbers that cleanup handles ("fragmented geometry", "687,962 faces"). | It "fixes" non-problems: reseeds and quality changes for meshes whose real verdict came from the reviewer. |
| **The model is asked to invent numbers it cannot reason about.** A reseed asks the LLM for a seed. | It chose 42 eight times, 12345678 and 7236755 three times each. 14 of 29 D2 proposals were refused as "changes nothing" and fell back to a blind retry. | Half the optimizer calls produced nothing. |
| **The levers do not reach the cause.** D1 offers reseed, more candidates and canvas size; D2 seed and quality; D3 cleanup settings. Nothing can change the concept's wording or viewpoint from D2 or D3. | A hidden fourth leg comes from a concept drawn with a leg toward the camera. 11 D3 failures were "4 supports"; the same defect survived every D2 retry, and D3 proposed "drop fragments", which cannot remove an attached leg. D1 proposals were reseeds (8 of 9) even when the diagnosis named the missing part ("the crate lacks its top lid"). | Defects found downstream are retried in the stage that cannot fix them. |
| **History says what was tried, not what changed.** | `tried_corrections` lists the operation and an outcome label; the before/after values of the failed check are not given. | The model cannot learn, within a run, which change moved which check. |
| **Software errors reach the optimizer as quality problems.** | A `FileExistsError` led to a manifold-policy change; a reviewer parsing error led to a concept reseed. | Wasted attempts and misleading records. |
| **Unknown is final.** | 19 of 28 final verdicts were "uncertain"; no follow-up view, crop or measurement is fetched. | Autopilot delivers flagged results that a second look could settle. |

**When the lever matched the cause, it worked.** The barrel's thin-sheet failure got octree resolution 256 → 384 and
the measured sheets went 1 → 0 (`static-props-d0c4f3f`); a crate went 2 → 0 the same way (`native-optimizer-ab`).
Narrow questions with the right view work too: the leg-count question passes 60 of 63 clear tripods and fails 7 of 7
four-leggers.

**Ranking of causes.**
1. **Workflow and context (largest, affects every asset).** Broad veto at D2, raw unlabelled context, LLM-chosen seeds,
   no upstream routing, no check that a fix fixed anything, no follow-up evidence. Fixable in code; §2.
2. **Single-view reconstruction (model limit, props).** Hunyuan3D-2 invents geometry it cannot see. Handled by drawing
   the concept so every counted part is visible, and by routing a count drift back to D1; a multi-view input
   (Hunyuan3D-2mv) is a candidate to measure.
3. **The heuristic rig (model limit, characters).** It does not fit generated characters. Needs a learned rigger; §4.
4. **Measurement gaps (small).** Measures caught every hidden fourth leg. Gaps: "stray strands" answers "unknown" on
   slatted props; an attached broken part (a kinked leg) is not measured.
5. **The 9B's capacity (not the limit today).** Every failure above happened before capacity mattered.

## 2. The repair loop

What published work says, and what we take from it:
- Self-correction without outside feedback makes answers worse as often as better; with real feedback (tool results,
  verifiers) it helps ([Huang et al., ICLR 2024](https://arxiv.org/abs/2310.01798)). **Measurements are our feedback;
  the model never repairs on its own opinion alone.**
- Small models are weak open-ended optimizers ([Revisiting OPRO](https://arxiv.org/abs/2405.10276)). **Give the 9B a
  short list of fitting changes and let it choose and word them; code generates numbers and seeds.**
- Prompt optimization works when each requirement is a yes/no question and the optimizer sees past prompts with their
  per-question scores ([OPT2I](https://arxiv.org/abs/2403.17804), [Idea2Img](https://arxiv.org/abs/2310.08541)).
  **Requirement IDs from D0 travel with every check, and the history carries per-check results.**
- Critic → targeted suggestion → verifier that the fix was applied ([LL3M](https://arxiv.org/abs/2508.08228),
  [SceneCraft](https://arxiv.org/abs/2403.01248)). **Every correction names the check it targets and is kept only if
  that check now passes.**
- A playbook that grows by small, counted updates instead of rewritten summaries
  ([ACE](https://arxiv.org/abs/2510.04618)). **A versioned repair playbook, updated from campaign results by code.**
- A per-view judge misses multi-view problems, and small models do not read numbered marks reliably
  ([Eval3D](https://arxiv.org/abs/2504.18509), [Set-of-Mark follow-up](https://arxiv.org/abs/2404.16375)). **Measure
  multi-view facts; show the model crops and same-angle comparisons, not annotated overlays.**

### 2.1 The loop, per failed attempt

1. **Detect.** Measured checks first, then narrow visual checks. Code computes the verdict.
2. **Classify.** A software or infrastructure error (file, network, out of memory, parse) is retried or stopped with a
   remedy, and never sent to the optimizer.
3. **Build a failure card** (§2.2).
4. **Shortlist.** The playbook (§2.3) maps each failed check to its likely causes and the levers that address them,
   minus levers already tried with no effect.
5. **Choose.** The 9B gets the card, the shortlist and one or two images chosen for the failed check. It returns
   the check it targets, the cause, one lever from the shortlist, and any wording the lever needs. One call, structured
   output, temperature 0, reasoning off.
6. **Apply.** Code fills numbers and seeds, applies the lever in its owning stage (which may be an earlier one, §2.4)
   and reruns.
7. **Verify.** The correction is kept if the targeted check now passes and no other measured check got worse;
   otherwise the best attempt so far stays. The record says *fixed*, *not fixed* or *regressed* per targeted check.
8. **Curate.** After a campaign, code adds the per-lever counts to the playbook (§2.3). The model never rewrites it.

### 2.2 The failure card

Small, structured, and only what the decision needs:

- **Where you are:** stage, what it produces, what came in, and what later stages repair (for D2: "cleanup removes
  specks, holes and excess triangles; do not treat them as defects").
- **Failed checks:** requirement ID, the brief's wording, measured value against the expected value, severity.
- **Passed critical checks**, one line each, so a fix does not trade one for another.
- **Upstream facts** that bear on the failure (the concept's own leg count and which way it was drawn).
- **History digest:** for each earlier attempt, what changed and what each check did ("octree 256→384: sheets 2→0
  fixed, supports 3 unchanged").
- **Evidence:** the images the playbook names for that check (concept beside a render from the same angle, an
  underside view, a crop of a flagged region).

### 2.3 The repair playbook (skills) and evidence recipes (hooks)

A versioned data file in the package. Each entry: stage, check ID, asset family, likely causes, ordered levers with
their owning stage, the evidence to show, and counts of fixed/not fixed from campaigns. Seed entries come from the
saved runs:

| Failed check | Likely cause | Levers, in order |
|---|---|---|
| D2/D3 `supports` above the brief, concept passed its count | a counted part hidden in the concept | **back to D1:** revise the prompt so every counted part is separated and visible; D2 reseed |
| D2 `sheets` | gaps between thin parts closed at low resolution | D2 quality: octree 384, 30 steps (fixed 2 of 2); reseed |
| D3 `floating` | specks left by reconstruction | drop fragments; voxel remesh |
| D3 `strands` | thin spikes | voxel remesh at a finer size; drop fragments |
| D1 brief requirement | the prompt underweights the part | revise the prompt: put the missing part first, add a negative for the observed error; more candidates |
| D8 material or colour | paint wording or strength | surface operations (new): material wording, denoise |
| D4–D7 rig checks | heuristic rig cannot fit | learned rigger (§4) |

Evidence recipes say which images and measurements each check needs, so a stage gathers them when the check fails
(and, for an unknown, fetches one better view before giving up).

### 2.4 Levers, including upstream

- **Code draws seeds.** Reseed operations have no seed field.
- **Prompt revision at D1** is a typed edit grounded in the brief: parts to put first, failures to forbid, and the
  view (three-quarter, with every counted part separated). Whatever changes, the D1 brief checks still run.
- **Upstream routing:** when the playbook names an earlier owning stage, the AI records a `rollback` to that stage with
  its typed correction, through the same decision store a person uses. At levels 1–2 the person sees the
  recommendation at the gate instead. One upstream route per requirement per run; the best attempt is kept.
- **D8 operations** (new): denoise, material wording, an extra underside view.

### 2.5 The 9B's jobs and code's jobs

| The 9B | Code |
|---|---|
| Answer one narrow visual question at a time | Measure, compute verdicts, apply thresholds |
| Pick the cause and lever from a short list | Build the shortlist, refuse repeats |
| Write prompt wording and correction comments | Draw seeds, fill numbers within bounds |
| Name what is visibly wrong in a crop | Decide which stage owns the fix and verify it |

### 2.6 D2 and D10 become checklist decisions

- **D2** passes when every measured check passes and the "same parts as the concept" question is not answered "no"
  in both view orders. The broad review no longer vetoes; it runs only when measurement is unavailable.
- **D10** keeps its checklist. An unsure visual answer gets one second look with the renders cropped to the asset
  (done 27 November; replayed on the 31 unsure answers of that day's final verdicts it settled 18: 17 pass, 1 fail,
  not yet hand-checked). An unknown measurement ("stray strands" on slats) still needs better evidence.

### 2.7 How we know it works

- **Repair bench (offline, minutes):** every saved failed attempt from the 27 November campaigns, replayed through the
  old and new prompts with the live 9B. Scores: usable proposals, lever fits the failed check (hand-labelled by
  check type), diagnoses that cite non-defects, seconds per call.
- **Live A/B (GPU):** `optimizer-ab` on the same briefs, repair loop against plain retry, reporting accepted assets per
  start, time per accepted asset, and targeted checks fixed per correction. Ties and losses are reported.

**First bench result (27 November, `forge-bench/repair-bench-20261127/`).** 37 saved D2/D3 failures with measured
causes, `qwen3.5:9b`, one call per prompt. Both prompts were offered the new `route.concept` change and no seed field,
so this compares the context, not the operations:

| | Old prompt (raw metrics) | Failure card |
|---|---:|---:|
| Usable proposals | 37 | 36 |
| Change fits the failed check | 23 | **36** |
| Diagnoses mentioning raw-mesh numbers | 17 | 4 (3 of them describe the failed floating check in those words) |
| Median seconds per call | 1.5 | 2.2 |

The old prompt sent five of nine thin-sheet failures back to the concept; the card chose the resolution change that
fixed them in past runs (8 of 9). Both prompts routed extra legs to the concept (old 17 of 21, card 21 of 21) once
that change existed, which suggests the missing lever mattered as much as the context. The fitting labels are the
author's; the one card miss repeated settings already in place.

**First live A/B (27 November, `native-optimizer-ab-699933f`, stool, crate, chair × 3).** Accepted 8/9 with the
repair loop and 8/9 without (better 1, worse 1, same 7, p = 1.0), so its acceptance benefit is still unmeasured: the
D2 change removed most failures in both arms, leaving little to repair. What changed is how it repairs: 4 corrections,
every one naming its target, 2 fixed it (crate thin sheets: once by D2 resolution, once by cleanup's remesh) and 2
did not (a resolution change that cost 85 s on a crate, and a remesh against "strands" that were plank-gap slivers).
No proposal was unusable. No stool drew a hidden leg, so `route.concept` was not exercised live. Both rejected
assets were crates failing the strands or sheets measurement on slats, which points at the measurement (§8.1).
Median seconds: stool 83.6 with, 100.6 without; chair 94.7 and 103.0; crate 217.5 and 160.7 (the 85 s correction).

**Done when** the bench shows the new loop picks a fitting lever for at least 80% of labelled failures with no
non-defect diagnoses, and the live A/B shows more accepted assets per start or less time per accepted asset at an
equal acceptance rate.

## 3. Speed

| Stage | Now (native, one mesh attempt) | What the time is | Lever | Target |
|---|---:|---|---|---:|
| D0 | 3 s | three short 9B calls | keep | 3 s |
| D1 | 16 s | Z-Image jobs and plan/review calls | one plan call, two candidates | 10 s |
| D2 | 22 s (46 s median before `85fc30f`) | Hunyuan3D 17 s, render, parts question | **done:** the measured verdict (§2.6) removed the false second attempt in 5 of 5 runs | 20 s |
| D3 | 5 s | cleanup and renders | keep | 5 s |
| D8 | 28 s (37 s before `699933f`) | two SDXL base jobs, now at 10 steps, Blender views, bake, projection (about 14 s), two review calls (4–5 s) | **10 steps (done, `stages.D8.steps`):** replayed on a stool, crate and chair, the bake took 19.5 s against 28 s with no visible difference; next, fewer Blender launches and one review call | 12 s |
| D9 + D10 | 8 s | renders and checklist | reuse renders by hash | 6 s |
| **Total** | **91.5 s** run median (stage medians sum to 83 s; the rest is between stages) | | | **≈ 56 s** |

Each lever is replayed on saved inputs first ([replay_hunyuan.py](../scripts/replay_hunyuan.py) and a D8 replay),
then measured end to end. Earlier measurements: 10 and 5 Hunyuan steps lost legs; Hunyuan3D-2mv Turbo built four
legs on a three-leg cutout. TRELLIS.2 (textured mesh, which would remove D8 for props) needs 24 GB and remains a
candidate. **Done when** five matched warm stool runs have a median under 60 s, every speed change reports the
accepted rate beside the time, and cold start is reported separately.

## 4. Characters

1. **A learned rigger.** [UniRig](https://github.com/VAST-AI-Research/UniRig) is MIT for code and weights (checked
   27 November on GitHub and Hugging Face); [MagicArticulate](https://github.com/Seed3D/MagicArticulate) and
   [Puppeteer](https://github.com/Seed3D/Puppeteer) code are Apache-2.0 (weights to confirm). Qualify UniRig against
   the heuristic on 20 generated meshes: landmarks, normalized weights, deformation in two poses. Record its training
   data licence in lineage.
2. **Rig-only delivery before motion.** A skinned, textured GLB with no clips gets its own delivery role; "add motion"
   works on the saved rig.
3. **Motion beyond one right-hand weapon:** unarmed and two-handed donor clips; HY-Motion 1.0 Lite as an option (its
   licence has territory terms the lineage checks carry).
4. **Green subjects:** pick a backdrop colour far from the subject's colours (magenta for green), and key that colour.
5. **Franchise likeness (done 27 November):** generated characters and creatures get a D1 check that asks the 9B to
   name the character the design copies, or none; code fails it only on a name. Asked yes/no instead, it also
   flagged a generic goblin. On seven saved concepts it wrote none for that goblin and named Yoda or Grogu for all six
   lookalikes, twice each. A larger labelled set with more original characters is still needed.
6. **Cross-stage checks for articulated briefs:** a proxy rig and two stress poses before texture, routed to the
   owning stage when they fail (the repair loop's upstream routing).

**Done when** an armoured humanoid from text, and one from a plain-background picture, each reimport as textured and
skinned with zero clips, then gain one clip later, in under 3 minutes warm.

### Directional character sprites

Render every requested direction and clip from the same rigged, textured master, with the same equipment sockets,
camera scale, pivot and animation time. Sheet QA compares visible pixels at every matched frame across directions and
reports copied footage; east/west clips get an advisory facing check. The 27 November spot check of 24 existing sheets
flagged idle and walk on both characters and up to 10 px of alpha-bound drift in 256 px cells
([renderer and QA](sprite-renderer.md#directional-consistency)). Next proof: one asymmetric biped with a one-sided
feature in all four cardinal directions, with camera, frame time, master hash and projected sockets saved beside the
sheets, qualified on a clean control, a swapped label, a copied view, a wrong-side attachment and a one-frame
equipment slip.

## 5. The 9B judge contract

1. **Measure first** ([mesh_measures.py](../src/text2model_forge/mesh_measures.py)); an ambiguous measurement is
   `unknown`, never `pass`.
2. **Requirements come from the brief, once,** as a typed list with IDs that every stage checks and every repair
   names. The written brief outranks a generated concept.
3. **One narrow question per call,** "yes" means pass, observation before answer, `cant_tell` allowed, temperature 0,
   reasoning off, strict schema.
4. **Evidence that can answer it:** an underside and a three-quarter view for counts, a crop for a flagged region,
   a native-resolution crop for material, a render from the concept's angle for parts.
5. **Ask critical visual checks twice** in a different view order; disagreement is `unknown`.
6. **Code decides;** an unknown gets one better look (§2.6), then follows the autonomy setting.
7. **A failure feeds the repair loop** (§2).

**Qualification** for release: on the smoke set, 0 critical defects approved and hidden evidence gives `uncertain`;
on a held-out set split by source mesh, at most 5% critical false approvals, at most 10% clean rejections, at least
90% of clean assets passing, and under 3 s per warm call. Freeze cases, labels and the model digest before scoring.
Gaps: independent references and labels, material crops, and crate, barrel, chair and sword families.

## 6. Models as settings, first run, and gates

| Step | Setting | Now | Candidates | Licence note |
|---|---|---|---|---|
| Concept | `studio.concept_backend` | Z-Image Turbo | Z-Image Turbo at 768 and 1024 px | checked by lineage |
| Image to 3D | `stages.D2.backend` | Hunyuan3D 2.0, 20 steps | TRELLIS.2; Hunyuan3D-2mv with generated side views | Hunyuan3D excludes EU, UK, South Korea; TRELLIS.2 MIT, 24 GB |
| Texture | `stages.D8.*` | SDXL base + depth ControlNet, 28 steps | fewer steps; distilled SDXL; native TRELLIS.2 texture | checked by lineage |
| Rig | D4 settings | heuristic | UniRig (MIT) | §4 |
| Motion | `stages.D7.donor_motion_id` | CC0 donor clip | HY-Motion 1.0 Lite | territory terms |
| Judge and optimizer | `studio.model` | `qwen3.5:9b` | 27B as an option | Apache 2.0 |

Defaults are chosen from comparable campaigns by accepted assets per start first and median time second.

**First run, still open:** a fresh Ubuntu GPU install through an interrupted download; Windows on a machine without
cached models; Studio showing phase, attempt, the latest preview, the check that triggered a retry and the repair
chosen; a finish page with the weakest check and one valid next action; five first-time users.

**Gates:** levels 1–3, `human_stages`/`ai_stages` overrides and hands-off stay. Tests: level 3 and hands-off never
block in Studio, CLI or MCP; levels 1–2 stop at exactly their gates; settings survive resume. An upstream route at
levels 1–2 is a recommendation shown at the gate, never an automatic rollback past a person's approval.

**Stage names:** Studio D3 is cleanup and D4 canonical structure, while the worker `AssetStage` enum persists
`D3_anatomy` and `D4_topology`. Label the namespace in reports and MCP outputs before changing any wire value
([stage identifiers](pipeline.md#stage-identifiers)).

## 7. Tests and the data they leave

| Tier | What | Budget | When |
|---|---|---|---|
| T0 | Unit tests: verdict tables, repair-loop decisions, contracts | ~4 min | every change |
| T1 | Judge smoke on cached renders | ~1 min | prompt, schema or camera change |
| T1r | Repair bench on saved failures (§2.7) | ~5 min | optimizer, playbook or card change |
| T2 | Full judge and held-out set | ~5 min | before merging a judge change |
| T3 | Stage replays (D2, D3, D8) on saved inputs | 10–60 s each | performance change |
| T4 | Campaign: five props × repair loop on/off × 3 | ~45 min | nightly or on demand |
| T5 | Clean container: cold install, then the default crate | download-bound | release candidates |
| T6 | Browser walkthrough at desktop and phone widths | ~5 min | interface change |

Every run writes its repairs to `optimizer/episodes.jsonl`: the failure card, shortlist, choice, and the targeted
check before and after. [Run data](run-data.md) documents the fields.

## 8. Order of work

Done on 27 November: the D2 checklist decision, the repair loop core, upstream routing (unit- and pipeline-tested,
not yet triggered live), the repair bench, native `stool-speed` and `optimizer-ab` runs, paint at 10 steps, the D10
second look, and the likeness check. Next:

1. **Slatted props:** the strands and sheets measurements read plank gaps as defects; both rejected crates in the A/B
   failed only those. Give the measurement the asset family's expected gaps, or confirm a flagged region with a crop.
2. **Exercise the route live:** a fixture concept with a leg toward the camera, through D2 to the rollback and back.
3. **Curate the playbook from runs:** `scripts/curate_playbook.py` to count fixed/not fixed per change from
   episode logs (done by hand this time) and to note each change's time cost.
4. **Repair benefit with more pairs:** a campaign seeded with known failures (front-leg stools, slatted crates), so
   the loop has something to repair; report accepted per start and time per accepted asset.
5. **D8:** fewer Blender launches and one review call (the bake's remaining ~14 s is Blender work).
6. **Characters (§4):** UniRig qualification, a second key colour measured on real renders, rig-only delivery.
7. **First use (§6)** on a fresh Ubuntu GPU machine, then first-time users.

**Release exit criteria:** clean installs pass on Windows, Ubuntu and macOS core mode; the static-prop corpus yields
valid textured GLBs for 8 of 10 prompts per supported GPU configuration; every published sample carries timings,
peak VRAM, hashes, backend revisions, review decisions and licence lineage; no globally blocked model reaches a
globally cleared release; archives and containers ship checksums, an SBOM and provenance.

**Non-goals:** training a foundation model; claiming generated output is automatically production-ready; hosting
Studio as an unauthenticated public service; hiding model or territory restrictions behind the installer.

**Risks:** faster settings can lower quality, so every speed change reports the accepted rate beside the time; the
labels are not independently reviewed; a playbook fed by weak checks would learn the wrong lesson, so only measured
outcomes update its counts; Hunyuan3D's territory licence and TRELLIS.2's memory floor may force different defaults
per region and card.

## Sources

- Self-correction needs outside feedback: [Huang et al., 2024](https://arxiv.org/abs/2310.01798).
- LLMs as optimizers and their small-model limits: [OPRO](https://arxiv.org/abs/2309.03409),
  [Revisiting OPRO](https://arxiv.org/abs/2405.10276).
- Prompt revision from per-requirement questions and history: [OPT2I](https://arxiv.org/abs/2403.17804),
  [Idea2Img](https://arxiv.org/abs/2310.08541).
- Critic and verifier loops for 3D: [LL3M](https://arxiv.org/abs/2508.08228),
  [SceneCraft](https://arxiv.org/abs/2403.01248), [BlenderAlchemy](https://arxiv.org/abs/2404.17672).
- Evolving playbooks: [ACE](https://arxiv.org/abs/2510.04618).
- 3D evaluation and visual prompting: [Eval3D](https://arxiv.org/abs/2504.18509),
  [Set-of-Mark](https://arxiv.org/abs/2310.11441), [its small-model follow-up](https://arxiv.org/abs/2404.16375).
- Models: [Qwen3.5 tags](https://ollama.com/library/qwen3.5/tags),
  [TRELLIS.2](https://huggingface.co/microsoft/TRELLIS.2-4B/blob/main/README.md),
  [Hunyuan3D-2mv](https://huggingface.co/tencent/Hunyuan3D-2mv), [UniRig](https://github.com/VAST-AI-Research/UniRig),
  [HY-Motion 1.0](https://github.com/Tencent-Hunyuan/HY-Motion-1.0).
- Local evidence: `forge-bench/campaigns/` (the runs named above), `forge-bench/judge/results/`,
  `forge-bench/stage-replay-20261126/`, and the archived plans.
