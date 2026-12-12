# Text2Model Forge plan

Updated 11 December 2026 · **the only plan for this repository.** It absorbs the earlier plans, the roadmap and the
public-readiness execution order (their full text is in Git history). Change this file instead of starting another
plan, and date every number you add.

The first-run and adoption work is in §6 and M6. The judge and speed addendum is covered by §§2–3, §5 and §7.
The roadmap’s priorities are in §8, and the public-readiness gates are in §9. The
[release checklist](../.github/RELEASE_CHECKLIST.md) tracks the checks for a particular release commit.

The next corpus review for multi-family motion training is in
[data plan 11E](data-curation-plan.md#11e-release-corpus-and-contact-data-9-december), with changes to the
motion inputs and D7 in the [timed contact proposal](#props-and-timed-contacts-9-december-parked-until-after-m4).

**The priority is to preserve the user's intent and the evidence for each selected candidate from brief to export.** The per-requirement 9B judge and repair actions are wired into the static pipeline. The 29 November audit found that a quoted requirement can be interpreted incorrectly, a selected candidate can inherit another attempt's verdict, and parallel calls can overwrite their own logs. Fix those hand-offs first, then qualify accuracy and the optimizer on labelled assets, then remove measured work from the critical path. Run rig-only qualification alongside this work on frozen inputs.

A second audit the same evening profiled 13 runs end to end, built ten new briefs and labelled 29 finished assets blind (§1.4 rows 5–9, §3.4, §5.2). Its main finding is holistic: **the loop spends most of its extra time chasing requirements it cannot verify, and nothing remembers that.** Ten new briefs used 41 extra stage attempts. The six repairs that were verified all failed, and concept, paint and final-stage repairs were never verified. The order stays: hand-offs and one run checklist first, then accuracy, then speed.

**1 December: start with [detail levels and reference fidelity](#n0-detail-levels-and-reference-fidelity-1-december).**
The realistic character run exposed a shared D2–D10 failure. Reconstruction passed without proving that the
important regions could be aligned, the painter skipped the reference projection, and the reviewer could only
reroll the paint. N.0 defines what geometry, paint, and the optimizer must hand to one another and what users can
control in Studio. The rest of [the surface and supervisor work](#next-paint-that-matches-the-concept-and-one-supervisor-that-sees-the-whole-run-30-november)
supplies the underlying contracts.

**2 December: rigging and motion follow [Any asset, any motion](#any-asset-any-motion-2-december) in §4.** None
of the four methods compared on 1–2 December can work alone. All four animate a fused statue that has no part types
and no motion knowledge. The new plan assembles the asset as games do: a body, props on sockets, simulated cloth.
It then moves the skeleton with learned or video-derived motion and measures every frame. It trains models of its
own on the RTX 5090: an anatomy model first, then a motion model and a critic, and later heads on a generator. It
scores every provider against exact ground truth.

## Next: trained models on Hugging Face (11 December)

**Goal (owner, 11 December).** Train the models well on curated data and publish them on Hugging Face with proper
examples. What we publish, and where each stands:

| Release | What it is | 11 December | Publish when |
| --- | --- | --- | --- |
| **T2 motion model** | text and any named skeleton (humanoid or a creature family) → motion | run 9: 39 of 52; walks crab (corrected only at delivery); characters 12.5–31% | it meets the release bar below |
| **T3 motion critic** | a clip → plausibility per joint and frame | data ready (D3, 71,357 damaged copies); recipe not built | R6's line |
| **Motion benchmark** | the exam: frozen rigs, prompts, rules, scorer, baseline rows | built and used for runs 1–9; internal | documented, with baseline rows |
| **Curated motion dataset** | the redistributable rows of the release selection, with previews | 25,302 rows selected, rights per row | data plan 14 R1 passes |
| **Synthetic creature motion** | D6 and D7 clips (ours) | 3,189 rows plus fills | its card |
| T1 anatomy model (second release) | a mesh → parts, skeleton, skin | v2 failed its gate (warrior body called rigid) | after T2, its own gate |

**What runs 1–9 taught, and what this plan is built on.**

1. **Labels first.** Reading labels from the motion took run 2's 27 to run 7's 32; the next fixes reached 39 (run 9).
2. **Thin cells.** After relabelling, run 9's cache trained on 3 falls, 6 waves, 6 crawls, 8 crouches, 22 trots, 25
   dodges, 26 bow shots and 31 gallops. Balanced sampling repeats them; it cannot make variety.
3. **Representation.** The root's path is stored in world coordinates beside its rotation (`motion_features`), and
   nothing ties travel to facing: run 9 walked straight but 4–22 degrees off its facing. Delivery corrects it; the
   model should not make it.
4. **Characters.** Words alone do not carry style (run 8: 12.5% of pairs). The lookup that picks a real 100STYLE
   style for each character reaches 50–67% on unseen words. The model needs style as an input it learns from labelled
   rows.
5. **Size.** 29.9M parameters on about 20,000 clips. The 120M step was rightly never tried: data was the limit.
6. **GPU is not the constraint.** A 50,000-step run at 30M with its exam takes about an hour on the 5090.

**The T2 release bar** (reviewer proposal, set before any run; the owner confirms in R0). The raw model, with no
delivery corrections:

- Frozen exam ≥ 46 of 52. On all four humanoid bodies, idle, walk forward, walk in place, run, jump, turn, strike,
  wave and fall each pass on 2 of 3 seeds. Every creature family passes each of its actions on 2 of 3 seeds.
- Unseen rigs ≥ 85% pass; open prompts ≥ 60% judged right.
- Owner's blind pairs against the UniMate baseline: T2 preferred or tied in ≥ 50% of 40 pairs.
- Characters: unseen words ≥ 70%. The pair rule is blunt for two styled walks (§4, "Characters by style lookup"), so
  it gives way to 20 blind owner pairs, ≥ 70% judged "different, and the right way".
- Every training row ✅ by construction (`docs/dataset-survey.md`); attribution generated from the rows.

**Phases.** Each phase stops at its line. A missed line means stopping to look at pictures, never a blind rerun. Each
GPU phase waits for the owner's go.

| Phase | Work | GPU | Line |
| --- | --- | --- | --- |
| **R0** decisions | weights licence, Hugging Face namespace and names, the BONES-SEED question, budgets, the bar above | 0 | — |
| **R1** release data | [data plan 14](data-curation-plan.md#14-release-data-11-december): rights audit and attribution, thin cells filled, style tags, redistributable subset, benchmark package | 0 | every row ✅; every core cell ≥ 100 train clips from ≥ 3 performers or sources |
| **R2** model fixes on the CPU | heading-relative root; style input; inference package; safetensors export | 0 | unit tests; frozen replay |
| **R3** short proofs | 10,000-step runs at 30M, each against run 9 on the same exam subset | ≤ 2 h | raw walk heading error ≤ 2°; unseen character words ≥ 50% raw; no exam case lost |
| **R4** full T2 at 30M | R1 data with R2 changes | ~1 h | ≥ 44 of 52 raw |
| **R5** T2 at 120M | only if R4 passes and the data grew 1.5 times or more | ≤ 4 h | the release bar |
| **R6** T3 critic | the D3 recipe (plan, "T3 v2 heads") | ≤ 2 h | AUROC ≥ 0.95 on held-out damage above the floors; ≤ 5% false alarms on clean real mocap; agrees with the exam rules on ≥ 85% of T2 samples |
| **R7** post-training (M5) | DPO on pairs ranked by the rules, T3 and owner votes | ≤ 4 h | blind win rate up ≥ 10 points; no exam case lost |
| **R8** final retrain (M6) | from scratch on the frozen release data, three seeds | ≤ 4 h | matches R5 or R7 on the exam |
| **R9** package and publish | cards, examples, Space, datasets, benchmark | 0 | the owner reviews each page before upload |
| T1 track | second release, after R9 | ≤ 8 h | T1's gate, plus joints inside the mesh (the D4 template's arm fault, §4) |

The whole release spends at most about 25 GPU hours, in stops of 1–4 hours.

**Data levers, in order of value** (details in data plan 14):

1. **RoboMoCap (200+ h, 11,383 converted takes): its CC BY 4.0 was confirmed at the source on 7 December** (the
   registry's verdict; the first draft of this plan said otherwise). It joins as its own dataset
   (data plan 14, R1.2). BONES-SEED (71,000 motions, custom terms) is still a question for its owners.
2. Mesh2Motion CC0 recipes times persona variation through the generator, as D7 did, for thin human cells. Each clip
   passes its rule and a board, with synthetic clips at most half of any cell.
3. The D6 loop for thin creature cells (trot, gallop, claw, breathe fire, slither, tail swing).
4. Own capture (a suit or an optical session), only if 1 is refused and 2 fails its board. The cost is the owner's call.

**Model fixes (R2).** Each one is proven on frozen inputs first.

- **Root in the heading frame.** Per frame: the root's ground velocity in its own facing frame, its yaw rate and its
  height; the world path is integrated at decode. Proof: run 9's crab walks re-encode and decode unchanged; then R3's
  raw walk heading error.
- **Style input.** A learned style token (the 100 styles of 100STYLE plus "plain", and the persona set's archetypes),
  taken from the row's style tag and dropped 30% of the time. At inference the character lookup maps a word to its
  style; captions keep their character words.
- **Inference package.** The sampler, features, rig reading and exam rules move from `resources/training/forge_motion`
  into `src/text2model_forge/motion/`, so that `pip install text2model-forge[motion]` runs them. Weights are saved
  as safetensors with a config JSON. A CPU sampling path serves the Space.

**What goes on Hugging Face.**

- **Model repositories:**
  - T2: weights, config, model card, `examples/` (a GIF per action per family, three GLBs on textured bodies, the exam
    report), a quick start (load, pick a rig, sample, export a GLB) and the attribution file.
  - T3: weights, card, and examples of caught damage.
- **Datasets:** curated motion (redistributable rows, each with its licence and source; BVH and npz files with a parquet
  index; preview sheets); synthetic creatures (ours); the benchmark (frozen rigs, prompts, rules, scorer, and baseline
  rows for UniMate, run 9 and the release).
- **A Space:** type a sentence and pick a body to get a GIF and a GLB. It shows the raw sample and whether it passed
  its rule.
- **Cards:** intended use; out-of-scope uses; training data with licences and attribution; compute (GPU hours on one
  RTX 5090); the exam tables; limitations shown with failing GIFs; citation. Card introductions are public writing
  under the owner's name, so they are written with his style skill.
- **Before upload:** the release audit (data plan 14 R1), a secret and private-path scan of every file, and the
  owner's review of each card. The owner uploads, or gives the go for an upload with his token.

**R0, the owner's decisions:**

1. Weights licence. Recommended: Apache-2.0 (as the code), with a NOTICE that lists the data attributions.
2. The Hugging Face namespace (personal or an organisation) and neutral model names (§9, "Identity").
3. Send the BONES-SEED licence question (optional; RoboMoCap needs none).
4. GPU budget per phase; R3 (≤ 2 h) first.
5. The release bar above, including the character pairs judged by the owner.

**Order and who.** R0 now. R1 (data worker on the runbook, reviewer gate) and R2 (builder to this spec, reviewer
review) run in parallel without the GPU. Then R3 to R9 in order. T1 follows the first release.

**Log (owner, 11 December evening: "go full ahead to R6, R7 completed, don't stop").** The reviewer decides each line
and records the call here; the owner's R0 items that only R9 needs stay open.

- **R2 built** (714076e): heading-frame features (`go --heading-root`; per-mode statistics; sampling hands world
  features back) and the style input (`go --style-tokens`, `forge_motion/styles.py`).
- **R1.2, RoboMoCap**: its own dataset (`train/t2-robomocap-v1`); the reviewer read its 288 task texts
  (`scripts/reading.py`): actions where the whole take does one thing, `measured` for walks that stop and turn,
  phrases and held items for carrying walks, `other` for stairs, carts, partners and object handling (3,299 of
  11,383 takes). The window step reads one take at a time (b600896): reading them all first took 42 GB, Windows fell
  to 1.4 GiB free and the GPU guard stopped a run, as it should.
- **R1.2, synthetic fills** (`train/r1-fills`, `v3.run` on new rigs): trot, gallop, breathe fire, slither, serpent
  strike, tail swing, and for people thrust, cast, gun shot, lie, get up, wave and claw, 80 each. Crawl and fall have
  no recipe and no source: still thin.
- **R3a, heading frame: line missed, rejected.** Run 9's recipe and data with heading-frame features, 10,000 steps:
  24 of 52 frozen cases (run 9 at 10,000: 30), raw crab angle 20.9 degrees (run 9: 11.8). Every training rig has an
  unrotated root, so the facing is read right; the picture shows why: integrating travel from noisy facing-frame
  velocities makes the path loop and the legs flail. World features stay; delivery's `align_travel` keeps fixing the
  crab walk (3 of 3 seeds on all four bodies with run 9's clips). The option stays in the code, off.
- **R3b, style input: line missed, not carried.** Run 9's recipe and data with the style token, 10,000 steps: 23 of
  52 frozen cases (1 seed and 3 seeds alike); unseen character words 23% at best (line 50%), character pairs 0%. A
  control settles the comparison: run 9's own step-10,000 checkpoint, scored by today's exam code, passes 29 (30
  when it ran), so the exam is stable and both R3 changes are worse at this length. R4 is run 9's recipe on the R1
  data, so it measures the data alone; characters stay with the style lookup.
- **R1 selection and cache** (release `f499a3e5a54d`): 44,765 rows, 31,011 cached 4 s clips, 18,626 of them train
  (run 9: 15,302), 1.22 times; half of the new rows are 8 s windows the 4 s cache does not use. So R5's conditions
  (1.5 times the data; 30,000 train windows for 120M) are not met: R5 is skipped unless R4 changes the picture.
- **R6, first critic** (`train/r6-t3-d3-v1`, 256 wide, 4 deep, best at 14,000 steps): validation AUROC 0.958; test
  0.932 (line 0.95), false alarms on clean real mocap 10.6% (line 5%) at a threshold from every clean validation
  item. Strong on crushed motion, skate, jitter and text mismatch (AUROC 0.99 and up), pops 0.95, limit violations
  0.93; weak on frozen limbs (0.72) and time reversal (0.86), both partly ambiguous (a still limb is often natural; a
  cyclic motion reversed looks alike). On run 9's exam samples it calls 80% bad whether their rule passes or not:
  the scorer is right on real motion (5% flagged on clean real mocap), so it sees generated motion as unlike real
  motion while the rules see whether the action happened. The 85% agreement line asked two different questions to
  agree; it is withdrawn. The critic ranks R7's pairs after the rule. Next: a larger critic (R6b) with the threshold
  set on clean real mocap, which is what the false-alarm line measures.
- **R4, run 9's recipe on the R1 data: line missed (37 of 52; line 44).** Three seeds at its best: frozen 37 (run 9:
  39), unseen rigs 45 pass and 9 fail (run 9: 42 and 11), unseen performances 7 and 2 (run 9: 9 and 1), unseen
  character words 46% (run 9: 31%), pairs 25% (25%). It trailed run 9 early (21 against 30 at 10,000 steps, 26
  against 32 at 20,000) and caught up by 30,000 (34 both): more data, slower to converge. The added data helps the
  model generalise (unseen rigs, unseen words) but does not lift the frozen exam. Raw walks forward and in place fail
  on all four bodies at 50,000; RoboMoCap's "walks in place, marching" windows likely pull the plain in-place prompt
  toward marching (to check). The cell weights and splits were compared with run 9's: identical shares, and 15,298
  of run 9's 15,302 train rows still train. R5 (120M) is skipped: R4 missed its line, and the cache grew 1.22 times
  (18,626 train clips), not 1.5, and under the 30,000-window rule. R7 starts from the better frozen result, run 9.

## What done means

| Goal | Target | Measured today (27–29 November) |
|---|---|---|
| Text or a picture in, a usable game asset out | A GLB that reimports and matches the brief; optional rig and clip, added later without regenerating | Static props: 28 of 32 runs passed measured checks. Characters: 0 delivered. |
| **Fast** | RTX 5090, warm stool brief → judged textured GLB: **under 60 s**, then 30 s. Textured rigged humanoid with one clip: under 3 min. Cold start and downloads reported separately | 77.7 s warm and 109 s cold (instrumented, 29 November); median 89.9 s over 12 earlier single-attempt stools |
| **Accurate** | On a held-out labelled set: **0 critical defects approved**, at most 5% critical false approvals and 10% clean rejections, at least 90% of clean assets passing, "uncertain" under 20% on clean assets | 29 finished assets labelled blind by an AI reviewer (§5.2): met requirements passed 134/141 (4 wrongly failed); of 11 defects 4 caught, 3 passed, 4 unsure; 3 of 7 critical defects passed |
| A local 9B that repairs | `qwen3.5:9b` picks the next change from labelled facts; code verifies it. 27B stays optional | The loop works end to end; whether the 9B beats a fixed rule is unmeasured |
| The person chooses how often to be asked | Autonomy 1–3 plus hands-off; every AI decision recorded as the AI's | Implemented |
| Every model a setting | Defaults chosen by measured accuracy first, time second, with licence checks | Implemented for most stages |
| A first run without friction | One command installs everything; a sample opens before any download | Windows 43 min / 40 GB; fresh Ubuntu GPU not repeated |
| Data an AI can analyse | Time, calls, renders, measurements, decisions, repairs in one layout | Implemented; no cross-run profiler or scorecard |

## Where it stands

"Accepted" is the campaign's mechanical rule: completed, a GLB, no failed measured check. It is not a quality
judgement. Run IDs are local records in the sibling `forge-bench/` folder.

| Area | State |
|---|---|
| Static props (native, 27–28 November) | Stool 14/14, chair 6/6, crate 8/12 accepted. All 4 crate rejections are thin-sheet or strand flags. |
| Final judge | 21 of 32 verdicts uncertain; 23 of 32 assets delivered flagged "needs attention". |
| Repair loop | Failure card, playbook, code-drawn seeds, verification against the retained parent, rollback to the concept. One live route worked. On-versus-off acceptance showed no difference (8/9 each). |
| Characters | Studio D4–D7 unchanged: the heuristic rig does not fit generated meshes, and motion needs exactly one right-hand weapon. Outside Studio (3 December), the any-motion kernel keeps the frozen warrior's sword rigid and cape cloth-like in every frame and exports verified GLBs; UniMate runs on our rigs; see [implementation status](#implementation-status-3-december). |
| Rig side names (5 December) | The short-biped rigger names sides by screen position: `resources/adapters/blender_worker.py` calls its -X limbs `*_l` while the rig faces -Y. The product handles it (the retargeter matches limbs by rest-space side; the shield socket notes `hand_r` is the anatomical left), but the articulation and learning code read sides from semantics, so the D5 warrior's exam would have run turned around. Fixed at the import boundary: `articulation.blend_import.anatomical_sides` gives semantics the body's sides (joint names unchanged) and reports `sides_swapped`; on the warrior's export it swaps, and the sword hand reads `hand_r`. Renaming the rig's bones themselves is a product convention choice, not needed for correctness. |
| Leg hinge directions (5 December) | The quadruped, dragon and bird templates (`articulation/skeletons.py`) reverse their zigzag leg hinges: stifle, hock and front elbow (bird knee and intertarsal joint) allow 10° of natural flexion and up to 140° the other way. The product's two-bone IK and joint-limit metric read these ranges, so an IK-solved leg that needs more flexion bends the wrong way. Ruled ranges and the builder's work (poses, exam rebuild, product check) are in `data-curation-plan.md` 11A item 10; evidence in `train/d6-pilot-v1/review/hock/reviewer_*`. Fixed 5 December (11A item 11): ranges, two IK defects in `articulation/ik.py` (bent-rest bend solve; hinged effector held off its axis), poses re-authored. |
| First run | Windows full install measured once. Fresh Ubuntu GPU install not repeated since the download-resume fix. |
| Your requirements | Judged per requirement at D1, D2, D3, D8 and D10 since 29 November. Calibration on 29 finished assets in §5.2 (judge before the run-checklist change): reliable for parts, materials, states and absences; weak for counts of repeated parts (14/18), shades and colours on lit renders (10/13) and attachment. Intent lost something in 10 of 17 brief families, mostly positions. |
| Run checklist (29 November, later) | Built: positions and corrections from the user's words, system rows, the observer no longer sees the brief, located counts, part crops, mesh checks for floating, separate pieces and base shape, verdicts per candidate, reviews written from the verdicts, a repair ledger with verification and a stop after two ineffective changes, composed concept prompts for generator backends, skills on the failure card, a `chooser` setting. 30 November: scorecard in §5.2; ten briefs rebuilt in 1699 s (2292 s before) with 73 rows against 41. **Biggest gap:** D8 paints vertical lines for a horizontal stripe and cannot give one part its own colour (a cork stopper stays purple) although the concept shows both. |
| Thin-sheet detector | Flags all 28 meshes of the detector set, including the 12 that two labellers call clean; misses the four crates with junk inside (§5.2). |
| Tests | Windows working tree, 6 December: 1,262 passed, 9 skipped, including the reader, body-height, curation-package, fused-props, baseline, D2.1-tools, D2.1-pipeline, D6 synthetic-loop (with the style question, grips, archery and human bodies), creature exam-rule and T2 v2 data work; the 21 T2 v2 model tests need torch, so they skip in the repo venv and pass in the motion env; offline demo completes D10. Earlier Linux snapshot: 737 passed. |
| Repository | Work is on `work/unirig-trials-and-plan-docs` (pushed; no PR to main yet). The 5 December reader, height and recipe fixes are uncommitted. Keep checkpoints focused and preserve machine-local configuration (§10). |

## Next: paint that matches the concept, and one supervisor that sees the whole run (30 November)

### Implementation checkpoint: selected concept and surface fidelity

This work is **in progress**, not an exit-pass claim. The projection now uses the rendered depth map and rejects
hidden surfaces. It records the registered camera and overlap, protects silhouette/depth edges, and can compare a
registered concept with an unlit albedo render. A derived dossier records current-lineage findings and the optimizer
can request a bounded reprojection. Concept part anchors are hash-bound to the selected D1 image. These components
were exercised on four existing controls and a live run, with the limitations recorded below; this is not a
calibrated accuracy or speed qualification.

The saved mage exposed a material limitation: the old baker's first orbit camera sees the character's back. Its
front is the yaw-zero camera. On the saved mage, front silhouette overlap is about **0.735** and a global alignment
puts the reference face and shield only approximately on the mesh. The current guard declines concept projection
below 0.80, so this mage falls back to the existing generated-view painter; overlap alone does not establish semantic
correspondence. Do not claim that the mage's surface is fixed by the projection. Complete part-aware registration,
calibrate it on the four controls, and retain an explicit unknown/escalation when no mapping is reliable.

The dossier and narrow supervisor are initial integrations: the full typed hook set, all role-specific contexts,
calibration of D8/D10 part measurements, `surface.recolor_part`, hidden-side and exclusion repairs remain open.
**6 December:** skills now load in two steps (`skills_registry.py`, N.4 item 5). The supervisor's first call sees
each offered operation's skill by name and description. The optimizer loads the chosen skill's body (it was
hard-coded to `surface.reproject`). Every `skill.toml` is checked against its stage's catalog, so a skill for an
operation no stage offers is refused (`tests/test_skills_registry.py`).
**6 December, later (builder): the rest of N-b and N-c, as code and unit tests.**
- **Projection-time surface repairs.** Three new D8 operations and skills: `surface.recolor_part`,
  `surface.fill_hidden` and `surface.exclude_region`.
  - They run at the vertex projection with the same paint (`resources/adapters/surface_edit_ops.py`, wired through
    `bake_surface.py --surface-edits`).
  - Each requirement's box and colour come from the hash-checked D1 anchors (`surface_edits.py`), never from the
    model. The registration now records its crop box, so a concept box maps into the registered image.
  - D8 offers recolor and exclude only for a failed colour or material requirement with a located anchor, and fill
    only when some surface went unseen.
  - The coverage gate still counts unseen vertices before any fill.
- **Hooks** (`hooks.py`). Every recorded event maps to one of the eight typed hooks.
  - `continuity` records new and resolved findings after a selected candidate, a completed stage, a failed check,
    a verified repair and a finished run.
  - `budget_guard` records once that the repairs are used up.
  - Handlers only append events, and a failing one is recorded, never raised.
  - `run_resumed` has no emitter yet: the resume path is the drive loop's, which AGENTS.md says to leave alone.
- **Context builders** for the observer (never the brief) and the planner (brief, requirements, anchors), with
  budgets. The 38 call sites have not moved: each move changes a live prompt and needs a replay.
- **Still open:**
  - continuity's drift tolerance, which needs the calibrated part measurements;
  - the call-site migration;
  - the first live D8 replay of the three repairs on the four controls, which needs the GPU.
  None of the new repairs has run on a real model yet.
**Pre-commit review (reviewer, 6 December).** Reviewed the product-path changes:
- `articulation/ik.py` (the exact hinge solve, re-derived by hand, and the side rule);
- `skeletons.py`, `blend_import.py`, `motion.standing_height`;
- `studio_store.event` with `hooks.py`;
- the D8 repair wiring in `studio_pipeline.py`, `studio_autonomy.py`, `stage_optimizer.py` and `studio_models.py`;
- the projection adapter and `surface_edit_ops.py`.

One defect was found and fixed:
- **The projection-time repairs would have repainted.** Any override adds the bake's `--force`, and every attempt
  bakes into its own folder.
- Repair operations now set `surface_reuse_paint`, and every paint-changing operation clears it, so accumulated
  corrections cannot carry it into a repaint.
- A repair attempt seeds its folder with the latest earlier paint. The bake's cache check (master, checkpoint,
  concept, projection settings) still decides whether to reuse it. Tested.

Other notes:
- The D8 repair order is now a reviewer ruling: recolor_part, reproject, repaint, fill_hidden, exclude_region,
  retexture, route.concept.
- The hooks save the run object they were given, which the event itself already did.
- No defect found in the learn/ and training changes beyond those fixed in their own reviews.

**Ready to commit, as focused commits:**
1. leg hinges and IK;
2. D6 variety and judge;
3. D8 repairs, hooks and skills;
4. M1 deliverables and exam rules;
5. curation and D2.1 tooling;
6. docs.

Committing is the owner's call. No live check of the D8 repairs exists yet (needs the GPU). The existing
grid painter and broad review remain in place until measured alternatives and repair verification work. The planned
under-15-second D8 target is not yet measured or achieved.

Microsoft's [TRELLIS.2 existing-mesh texturing example](https://github.com/microsoft/TRELLIS.2/blob/main/example_texturing.py)
is a relevant alternative for the specific request to paint an **existing** mesh using the reference image. The local
TRELLIS.2 environment and most weights already exist; its additional shape encoder was downloaded for a single mage
probe. Its output normalizes and unwraps the mesh, so any integration must restore coordinates, preserve the original
rig/topology or transfer colors back safely, and pass the same lineage and visual checks. Its upstream model and code
are MIT licensed, while dependencies retain their own terms; do not infer export eligibility from the model license.

The first mage probe produced a noticeably closer shield and palette in a Blender render. It took 86.1 s cold,
including 32.7 s loading the model, at 512 resolution; this is one observation, not a benchmark. A vectorized exact
triangle/corner UV transfer matched all 360,000 triangles back to the unchanged original mesh in about one second;
the naive Blender nearest-surface transfer was stopped after more than 100 s. The guarded adapter rejects unmatched
or ambiguous triangles. An experimental, explicitly configured D8 backend is wired; do not treat it as qualified
for animated masters, fast by default, or a replacement for the four controls. Record the gated DINOv3 encoder and
its terms separately from the MIT TRELLIS.2 weights.

The integrated mage surface run now passes its geometry and silhouette checks, and exports a textured GLB without
modifying the saved project. The worker spent 27.8 s loading and 34.2 s on inference and its remaining work; total D8
wall time includes Blender and review. The initial exporter silently split 180,002 vertices into 1,079,446 because of
flat normals; the fixed temporary export keeps 180,002 while leaving the master untouched. A fresh text-to-model run
also exposed two cross-stage failures: a scale-free "small" requirement caused a useless D3 retry, and the optimizer
offered the view painter's reprojection operation to the TRELLIS.2 backend. Those cases now have targeted fixes and
regression tests. The in-flight run started before those fixes, so its retries do not verify them.

That fresh run reached D10 and produced a GLB in about 7 min 40 s, but it is **not a clean acceptance**: D3 and D8
were marked needs-attention, 10 of 11 requirements were confirmed, and final approval was AI-made. The first
TRELLIS.2 stool paint added gray rings to a brown wooden seat; the broad appearance reviewer correctly noticed it.
The run made two more D8 attempts using the pre-fix optimizer, including an unsupported reprojection proposal. This
confirms the remaining part-specific correction and measured-verification work is essential, not merely polish.

**1 December control review.** The frozen potion, mug and lantern each completed one TRELLIS.2 D8 replay with
unchanged silhouettes. The potion has a distinct cork and the mug has two horizontal bands in the saved review
boards. The lantern's selected concept is a solid glass globe, so it does **not** exercise the specified open-window
occlusion case; its light globe is also noticeably paler than the concept. The worker's measured model-load/work
times were 30.6/40.0 s (potion), 31.4/69.8 s (mug), and 28.6/26.1 s (lantern), with other work and renders extra.
These are individual cold runs while other work was active, not warm averages. Calibrated numerical per-part
acceptance remains open.

Unlit front renders now support both vertex-color and PBR materials. Hash-bound, model-located part-color observations
are recorded for D8 and shown to the reviewer and optimizer as **advisory** until localization is calibrated. On the
saved mage, a gray rim initially dominated the shield crop and caused a false color failure. Comparing the concept's
blue against its share of the crop instead reported 38.7% matching pixels and ΔE 6.55 for that located area; this is
one diagnostic, not proof that the full shield or hidden side matches. The same advisory check now renders and
measures the actual exported D9 GLB at D10; Blender and the local 9B were exercised on a copy of the latest run.
Color similarity no longer presents itself as a material verdict: a brown pixel is not evidence that a surface is
wood. Reprojection is offered only when the current attempt's hash-checked registration succeeded; changing its
paint settings cannot fix a silhouette registration that failed.
The selected surface model and encoder receipt is included in portable bundles, with its source hash and explicit
`not_evaluated` license status. Studio approval is not a substitute for a model-license export-policy evaluation.
Planted-regression repair and independent open-window coverage are still required.

**Release-policy gap:** the Studio D9 bridge constructs its worker input lineage as `user-authored` and
`project-generated` without carrying the actual concept, reconstruction, texture and image-encoder dependencies
through the lineage policy. Before claiming a globally or commercially cleared export, propagate the selected
hash-bound dependency lineage into D9/D10 and the bundle, evaluate each model and its territory terms with the existing
export-policy machinery, and fail closed on missing or unevaluated terms. Preserve the separate person-versus-AI
approval record; it answers a different question from license eligibility.

The 1 December live run took 6 min 49 s, including three D8 attempts, and produced a GLB with D8 flagged and 9 of
11 brief requirements confirmed. D3 passed without the former scale-free-size retry. A replay of the surface reviewer
also exposed green-screen subject loss in the selected concept; affected comparisons now stay uncertain and request
attention rather than becoming a confident rejection. This run predates that reviewer fix and the D10 albedo wiring.

**This comes before the rest of §8.** The 30 November prop rebuilds exposed paint errors on usable meshes. The
potion's concept shows a brown cork and the delivered GLB has a purple one. The mug's concept shows two clean red
bands; the GLB has dripping vertical red streaks. Compare `D1_concept/.../geometry_ready_rgba.png` with
`D9_delivery/.../source_front.png` in `forge-bench/implement-live-20261130/ws/studio/runs/potion3` and `mug4`. The
optimizer saw these failures and could not fix them. Realistic characters also expose reconstruction and alignment
errors, so the order below checks both.

### N.0 Detail levels and reference fidelity (1 December)

**1 December, sorceress follow-up.** The saved request `asset-20261201-174759-61a03` asked for a staff and
sword. Its D1 check reported both present, while the owner observed that the sword was absent. Five concept
iterations were produced and the run later failed at D7 because the existing retargeter accepts exactly one
right-hand weapon. Keep the D6 rig and existing decisions intact. The Brief stage now displays the original
request, the new-project form offers a static model, and a failed requirement can be emphasized in the next
candidate within the same D1 attempt. The texture-size selector now configures the existing reference-matched
worker. An accurate independent equipment check remains necessary when the
reviewer incorrectly claims a missing object is present.

**Editing and animation follow-up.** Add an edit path which starts from the selected concept, records the
requested change and selected source hash, supports a localized mask, and compares the edit with the original
for both requested change and preservation. Evaluate the existing local Qwen Image Edit worker alongside
masked inpainting. Qwen's published edit model supports image-conditioned edits, and ComfyUI documents a
targeted inpainting workflow. [Qwen Image 2.1](https://github.com/QwenLM/Qwen-Image-2.1),
[ComfyUI inpainting](https://docs.comfy.org/tutorials/basic/inpaint).

For multiple weapons, add explicit left and right attachment contracts, skin-weight and grip verification,
clip compatibility, and movement/clearance tests. Preserve both requested items and keep the existing gate until
the new worker passes. For static-to-animation conversion, create a linked project revision from the selected
geometry and surface, validate its rig suitability, generate a rig and clips without mutating the original,
and recheck equipment, paint and export. A static mesh is not necessarily rig-ready, so report reconstruction
or topology changes when required. Expose the conversion and retained-source comparison in Studio.

#### What the saved realistic character shows

Read-only inspection of `asset-20261201-155431-4faf6` on 1 December. Its selected concept shows a near-black
robe with light runes, a separate brown belt, warm skin and hair, and an open book. The cleaned mesh keeps the book
and broad robe folds, while the saved diagnostic view gives a different apparent head and book angle. Compare
the geometry from the fitted reference camera before deciding how much of that discrepancy comes from shape.

| Evidence | Finding | Consequence |
|---|---|---|
| D1 requirements and selected image | The brief asked for a realistic mage, a book and an intimidating pose. The extracted list has the book, a pose/style row and two system checks. It has no robe color, rune or belt contrast row. | D1's selected image needs its own appearance commitments, with provenance and a way to override them. The original brief alone cannot detect this regression. |
| D2 and D3 | Hunyuan3D 2.0 at octree resolution 256 passed. D2 recorded silhouette IoU **0.6965** for its mirrored-front comparison. D3 voxel remeshed and passed, and its saved front view shows the book and robe. | The existing checks say the mesh can proceed mechanically. They do not say that the face, shoulder and book line up well enough to transfer their appearance. D2's comparison and D8's overlap below use different methods. |
| D8 attempts 1–3 | All used SDXL Base and recorded **0.7353** overlap, below the current **0.80** global projection guard. All three took the generated-view path and passed the mechanical gate. The saved unlit third attempt shows a mottled brown robe and loses the clear rune pattern. | The brown drift is present in base color before delivery lighting. The guard should stay conservative. The next decision needs to distinguish local alignment from actual shape error. |
| D8 repair and D10 | The appearance review reported a mismatch on all three attempts. The first two replies changed the seed and raised denoise from **0.80 → 0.85 → 0.90**. Both recorded empty `surface_show` and `surface_avoid`. A person selected D8's third attempt and D10 was awaiting review when inspected. | The 9B found the defect twice before approval. The correction changed how much of the whole surface was regenerated, with no region to fix or measurement to improve. |

Treat the earlier stylized character's brown shoulder as a separate frozen acceptance case, including the trim next to
the shoulder. The current advisory part check can pass a crop when only **25%** of its pixels lie near the expected
color and then compute its median using the matching subset. This can show that a color is present but cannot
certify that the intended panel is painted correctly. Keep that statistic as diagnostic evidence only.

#### Studio controls and quality policy

Put two controls on the creation screen beside the reference. **Look** is Auto, Stylized or Realistic. **Detail**
is Fast, Balanced or High. Auto can recommend both from the reference and request, with a short reason and an
editable choice. Look governs how material and lighting are interpreted. Detail governs the cost and granularity
allowed at each stage. A detailed stylized figure can use High and a simple realistic prop can use Fast. Intended
use continues to set delivery limits. Review cadence and optimizer permission stay separate.

These are starting policies proposed on 1 December. Backend resolution values use different units and scales.
Preflight resolves each tier against the installed capabilities, observed GPU memory,
explicit user choices and export limits. Never present the maximum as an already qualified default.

| Detail | Shape at D2 and D3 | Surface at D8 and D10 |
|---|---|---|
| **Fast** | Start with the supported low-memory geometry path, such as Hunyuan3D 2.0 at octree 256. Check outline, equipment, holes and material boundaries that matter to the reference. | Preserve trusted visible colors and broad boundaries. Use corner colors for broad fields or a 1K atlas when markings need it. Complete uncovered areas with a constrained palette and reuse the same surface across views. |
| **Balanced** | Use the same early checks and raise geometry resolution for a measured missing detail. Prefer a camera-aware backend when setup and budgets allow and alignment is the bottleneck. | Start with a 2K atlas, separate material regions and use reference-guided completion for unknown areas. Preserve trusted markings and check the same regions after export. |
| **High** | Prefer the pixel-aligned route, with a proposed Pixal3D 1024 starting point and 1536 available after GPU admission. Prefer a second real reference when a critical shape is hidden or ambiguous. Preserve attachment, silhouette and gaps through cleanup before adding local detail. | Start with a 2K atlas where sufficient and allow 4K for a measured shortage of texels on a priority region. Separate base color, normals and roughness/metallic as supported. Refine visible markings locally at source resolution. Run a neutral relighting comparison for apparent material defects. |

Stylized jobs preserve deliberate color blocks, gradients, outlines and important emblems. Palette simplification
is optional and region-specific. Realistic jobs preserve small albedo details and estimate lighting and material
channels separately. If a shadow and dark pigment are indistinguishable, keep that region uncertain and prefer a
second image or supplied material map. A larger atlas cannot restore detail the source image never resolved.

For D2–D8, the new-project form currently exposes a D8 backend choice and its TOML allowlist covers D2 octree/steps/CFG,
D3 voxel size/face target and D8 steps/denoise. Today it cannot express D2 worker selection or the texture worker's
resolution/atlas settings. Extend the existing form, project settings and review flow as follows.

| Where | Controls and behavior |
|---|---|
| **Options → Geometry** | Backend with availability and setup action, backend-specific reconstruction resolution, steps/guidance and seed where supported, optional front/side/back references and alignment status, D3 cleanup policy and mesh budget. Use a **Restart from geometry** action when the geometry settings or input views change. |
| **Options → Surface** | Painter, atlas size, reference mode, part mask source, visible detail pass, generated-area method and requested PBR maps. Reveal inference resolution, steps, guidance, denoise and seed only for workers that consume them. Denoise and blend strength affect eligible generated areas. Trusted texels stay locked. Surface settings offer **Repaint this mesh**. A targeted retry offers **Repair this part** with a reference/mesh overlay or editable mask. |
| **Options → Attempts** | Show the current cap and allowed changes. A user can pin the geometry, painter or a setting, set the overall time/attempt budget, and enable or disable automatic switching among installed eligible backends. In review, show the proposed change, before/after measurements and which stages are rerun. |
| **Advanced TOML** | Generate the form, editor, server validation and optimizer bounds from one typed capability description. Each parameter states what consumes it, its units, allowed values, defaults and whether AI may change it. Serialize typed values with a stable round trip across UI, CLI and MCP. Keep worker commands, paths and credentials in machine setup. |

Apply the hardware profile first, then the look/detail policy, explicit project settings and permitted attempt
overrides. Explicit pins and machine/resource limits constrain the last step. Record resolved values,
their source, backend and model digests for every attempt. A profile edit or resumed run must not silently change
the chosen candidate's evidence. Show one effective summary such as “High detail · Pixel-aligned mesh · 2K PBR,”
the selected reference and current preview. Show unavailable choices with a reason and a setup action. Do not
silently select a lower tier or switch a pinned backend. Core/sample mode must remain usable without extra models.
Show estimated time and memory only when the exact configuration has measurements. A setup card names model
downloads and dependencies for an unavailable worker. If an installed worker cannot use a control, show why
beside the effective value.

#### Use published work where it fits

| Candidate | Role and decision |
|---|---|
| **Pixal3D, improved TRELLIS.2 branch** | First D2 comparison for detailed references. It back-projects image features and publishes a separate multi-view route that requires camera metadata and its own weights. It should improve the chances that the book, hands and shoulders land in the right places. It cannot guarantee exact pixel placement on the final D3 mesh. Pin the actual code/weights and evaluate dependencies separately. [Official implementation](https://github.com/TencentARC/Pixal3D) |
| **SUPRA-Tex, existing-mesh mode** | First research candidate for High D8. It separates reference material estimation, visible surface alignment and completion. It accepts supplied material maps and has depth filtering and optional visible-detail refinement. Its exporter can change topology and UVs. Compare its paint on the same approved master using verified surface transfer or adapt its output into Forge's own atlas. The published Qwen material adapter is for noncommercial research and the model card warns of deployment issues. Check availability and terms for the exact path before making it a selectable production backend. [Paper](https://arxiv.org/abs/2610.22352), [existing-mesh guide](https://github.com/Supra-3D/SUPRA-Tex/blob/main/docs/texturing.md), [upstream terms](https://github.com/Supra-3D/SUPRA-Tex#license), [model card](https://huggingface.co/supra3d/supra-tex) |
| **TRELLIS.2 texturing and Hunyuan3D-Paint 2.1** | Keep the existing-mesh TRELLIS.2 adapter as the comparison and an eligible fill backend. Add Hunyuan as the multiview PBR comparison only where its terms and hardware fit. Its official guide lists **21 GB** for paint. Evaluate both as proposals for incomplete areas of the same mesh. Neither qualifies a local repair without measured preservation. [TRELLIS.2 example](https://github.com/microsoft/TRELLIS.2/blob/main/example_texturing.py), [Hunyuan guide](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1) |
| **Text2Tex, SAM 3, GLOSS and SuperFine3D** | Text2Tex's texel status and masked fill give a baseline for coverage. SAM 3 supplies candidate part masks, which need independent boundary checks. GLOSS informs geometry-aware local texture fill and its repository lists training code and checkpoints as pending. SuperFine3D informs localized D2 refinement after the coarse shape passes and stays a research comparison. Neither paper result supplies a Forge quality guarantee. [Text2Tex](https://arxiv.org/abs/2303.11396), [SAM 3](https://arxiv.org/abs/2511.16719), [GLOSS](https://github.com/ChenyueCai/GLOSS), [SuperFine3D](https://arxiv.org/abs/2611.29630) |

Qualify on the exact runtime, assets and dependency revisions before changing defaults. The literature supplies
aligners, mask proposals and painters. Forge needs a repair contract that preserves approved regions through
cleanup and export, can switch workers when evidence calls for it, and proves a local change without a global
reroll. Implement that contract with the following small algorithm before considering training a new model.

#### Forge algorithm for local alignment, painting and repair

1. **Preserve reference commitments at D1.** Keep the approved image, its full-resolution foreground, crop
   transform, and optional views. Use the 9B to propose a short list of named visible parts and markings, then
   acquire masks by a user stroke, known mesh component or segmenter proposal with positive and negative clicks.
   Save separately sourced rows for brief requirements and visible appearance commitments. Each commitment
   includes the anchor image, mask and hashes, side, reference palette distribution, material hypothesis or
   provided map, required edge/marking and confidence. Review the masks or mark them uncertain if they disagree.
   For the realistic case, separate robe fabric, rune strokes, belt, skin, hair and book. A brown belt is expected
   and must survive a robe repair. Generated extra views stay labelled as inference.
2. **Make geometry answer “can this part be painted?” at D2/D3.** Start with the backend's camera if available,
   then fit yaw, pitch, roll, field of view, framing and scale against alpha and trustworthy shape landmarks.
   Report per-part overlap, landmark residual, thin-gap and accessory checks, and the change from D2 to D3 using
   the same frame. Use independent stage evidence for reference landmarks. Restoring a pose, separated pages, open
   gaps or raised trim is geometry work. Printed runes and cloth weave are surface work. Reroute an absent or
   distorted part to D2, or to D3 if cleanup lost it. Try a finer setting only when sampling was demonstrably
   too coarse. A second real view or a different eligible camera-aware backend is the next step when the pose is
   ambiguous. Carry a high-resolution master to export and keep its rig and export derivatives linked separately.
3. **Map observed pixels to a part-owned UV atlas.** Fit the global camera once per mesh/reference pair and permit only small, bounded
   per-part correspondence corrections with stable landmarks. Rasterize nearest triangle ID, barycentric
   coordinates, float depth and normal into each reference view. Lift accepted pixels into UV space only where
   foreground, part masks, view angle and visibility agree. Reject mismatched depth/part boundaries, ambiguous
   overlapping UVs and filtering footprints that cross an excluded edge. Compare image depth near occlusions only
   where independently reliable. Keep direct observations, corroborated observations, generated fill and unknown
   texels separate with hashes and confidence. A real view weighs more than generated views. Keep inconsistent
   observations pending if they disagree about the same texel. A weak global fit can admit a well-supported local patch only after
   this local check is calibrated. Never lower the 0.80 global guard as a substitute.
4. **Paint coarse to fine.** Lock trusted visible texels. Start with a distinct per-part base coat, then add
   supported shape-consistent albedo detail and PBR channels. Use the chosen generation backend only for holes,
   unreliable areas and unseen sides. Validate colour continuity at seams and blend within the edited island.
   Give protective padding at atlas gutters without writing into another part. First prefer corroborated user
   views for hidden sides, then symmetry only where the geometry and material are symmetric, then generated fill.
   Adapt atlas resolution and source crops to the smallest visible priority marking. Route a lighting or color-space
   issue to material interpretation or export.
5. **Repair on the retained master and prove locality.** Implement `surface.recolor_part` first for a verified
   mask on an existing base-color atlas. The bounded operation matches the anchored color distribution within
   the wrong region while preserving luminance detail where appropriate, existing markings and separate material
   channels. For the first version, match robust Lab palette centers and contrast between source and target
   inside the mask. Exclude rune and trim masks from the fit and taper the correction inside its boundary.
   Add a localized `surface.transfer_detail` for trusted reference edges/markings and
   `surface.fill_hidden` for uncovered masks after the first repair passes. Freeze all other atlas texels,
   geometry, UV coordinates and rig, with a verified ownership mask and hash-bound input/output. In case of
   shared UVs or a mask that changes across views, preserve the parent and surface the ambiguity. Verify that
   rendered changes outside the edit and its declared filtering margin stay within the measured tolerance.
   A Stage D10 comparison reimports the actual exported GLB and checks the same appearance commitments against
   D1 and D8. A regression introduced by compression, UV transfer or color-space conversion belongs to export.

#### The 9B chooses the next useful attempt

Use the existing dossier, failure card, bounded skill schema and repair ledger. Feed the 9B a reference crop,
matched albedo and a labeled overlay for the specific part, plus the current and earlier measurements, worker
settings, protected regions and remaining budget. The observer names what differs. The supervisor picks one
applicable typed action. The coordinator validates the action and runs the worker. Code compares against the
retained best candidate, records the actual settings and promotes only an improvement that preserves protected
requirements and existing hard gates.

| Failure signature | First allowed change | Stop or escalate |
|---|---|---|
| The geometry exists and a different camera fits the region | Fit camera/registration again. Reuse D3 geometry. | If the same landmarks still disagree, stop repainting and route to D2/D3 or request a better view. |
| Required silhouette feature or gap is missing | D2 higher supported resolution, vetted alternative backend or new real view. D3 preservation repair if it was present at D2. | Run D8 only after the affected geometry check improves. |
| Brown on one shoulder or robe panel, with trusted correspondence | Recolor that verified atlas region. Preserve trim, skin, runes and other passing parts. | Keep the parent if the target does not improve or surrounding parts change. A seed retry cannot substitute for a targeted mask. |
| Color correct but symbols are blurred or absent | Transfer the aligned visible detail. Change texel density only if the effective density is too low. | Mark unresolvable if the source is too small or the marking lies behind another surface. |
| Back or side disagrees with the visible material | Fill the uncovered region using an additional reference, verified symmetry or a masked backend. | Keep front reference texels fixed. Distinguish generated backside detail from observed detail. |
| D8 matches but delivered GLB changes | Compare the same unlit camera, reimported material channels and UV bindings. Repair export, then remeasure at D10. | Keep the earlier evidence and report the failed export. |

Start with one candidate and the lowest-cost action that can move the failed metric. Reserve a full painter change
for global drift or uncovered-area quality where a local edit cannot address the finding. Permit an exploratory
seed only for an identified stochastic failure, with a measurable target and remaining budget. After two
ineffective changes for the same finding, keep the best candidate and report the decision or missing evidence
under the existing autonomy policy. A hands-off result can be delivered with a fidelity exception and its
location. Mechanical validity and clean visual acceptance are separate. When the optimizer is off, keep the same
measurements and give the person the same manual repair choices. Reuse evidence during a retry only when its
inputs are unchanged. Record the failing region, backend and applied settings in the ledger to prevent loops
of identical actions.

#### Implementation order and later acceptance

1. Add reference-derived commitments and freeze the saved realistic and stylized cases. Record plain-language
   reasons and original stage hashes. Wire the typed detail and capability contract into Studio and the D2/D3/D8
   workers before adding many controls. Keep existing project configuration valid.
2. Carry camera and per-part paintability evidence across D2 and D3. Implement local UV observation and the first
   color-only repair on a retained mesh. Connect the 9B action to verification and show the repaired crop and the
   difference overlay. Use existing workers for this first slice.
3. Compare a pinned Pixal3D D2 path with the existing geometry path on the same references, and a pinned
   SUPRA-Tex D8 research path with the existing painter on the same mesh where viable. Introduce additional
   backends, an optional extra view and detail passes only when they address a measured failure and pass preflight.
4. Measure the same locked and generated regions at D10. Expand to hidden-side fill, directional consistency
   and rig-aware surfaces after the static repair path is proved. Cache the camera, masks, render buffers and
   UV footprints against their input hashes. Profile time to an accepted asset and avoid repeated model loads
   when residency fits the memory policy. Keep the warm fast-prop target distinct from High-detail timings.

Use the existing N.7 evaluation budget when implementation begins. Keep the four frozen D8 replay controls and
use the realistic black robe, runes and brown belt as the saved baseline for the one live end-to-end case.
Freeze and label the source masks and expected geometry ownership before judging. The realistic case needs registered face/book
alignment and visible robe/rune fidelity. The stylized case needs clean panel boundaries and an unchanged trim.
On an aligned part, score color over the **whole** verified observation mask using median and tail ΔE and the
fraction that drifts into another region's palette. Measure mark/edge overlap and visibility coverage separately.
Report under-covered parts as unknown. Check material channels, seams, normal/roughness response and multiview
consistency separately from color. Use independently labeled clean cases to calibrate thresholds before making a
measurement authoritative. Initial proposed exit criteria are zero protected texel changes before export, zero
reference-paint leakage in the window control, and a planted brown-region defect improved by one local repair
with the bright runes/trim, legitimate brown belt, silhouette and rig/UV contract preserved. Recheck the same
regions on the final GLB. Record time, VRAM, backend selection, accepted improvements and cases where the 9B
correctly stopped. This planning revision uses saved evidence only.

### N.1 Why the paint did not match in the 30 November baseline

1. **When registration fails, the concept's pixels never reach the surface.** D8 renders the mesh. SDXL img2img (10 steps, denoise 0.8, depth
   ControlNet) then repaints every view in one grid. It works from a *text* prompt over a semantic base coat
   (`sprites/bake.py`, `resources/adapters/bake_surface.py`), so colours, stripes and part colours are re-imagined
   from words. The 30 November change puts the concept cutout in the grid's first cell and its colour
   names in the prompt. That cell is not aligned with the mesh and is repainted too, so it only nudges the palette.
2. **The one projection tried had no camera registration and no occlusion test.** It coloured the mage correctly
   but painted the lantern's open window wrongly, and was removed.
3. **The old review relied on lit views and a broad question.** Colour on lit renders was one of its weakest
   categories (10/13, §5.2), and a purple cork passed as cork. The new advisory albedo measurement still needs
   verified part masks.
4. **The repair levers cannot act on one part.** Repainting increases denoise, reprojection needs adequate
   alignment, and retexturing changes the seed. The retained mesh needs a local operation for the cork.

### N.2 The new painter: the concept is the colour source

For each surface point, the first source that covers it wins:

| Source | Where it applies | How |
|---|---|---|
| 1. Registered reference views | Surface an approved reference camera sees reliably | Register each real view, check per-part correspondence and depth, then lock the accepted texels |
| 2. The reconstruction's own colour | Uncovered regions after verifying the D2 material candidate | Carry it through D3 with a bounded surface transfer that records rejected correspondences and preserves existing observations |
| 3. Symmetry | The hidden side of a symmetric shape with a symmetric design | Mirror or rotate accepted surface samples only where the geometry and material pattern support the same transform |
| 4. Generated | Hidden surface not covered above | SDXL + depth ControlNet *inpainting* only the uncovered pixels of each view. Prompt it with the concept's measured palette; start from colour grown outward from the seen surface |
| 5. Semantic base coat | Last resort | Today's base coat |

1. **Register the concept camera** (code, about 0.5 s). Extend `geometry_metrics.silhouette_agreement` from its four
   axis-aligned guesses to a small search: facing axis, yaw ±20°, elevation 0–35° (the mug concept looks down at
   about 20°), orthographic or a 30–50° field of view. Then fit scale and offset by silhouette IoU against the
   concept's alpha. Save the camera, the IoU and a per-pixel agreement mask as D8 evidence. Below an IoU of 0.80
   keep global projection disabled. The N.0 algorithm can admit independently verified local patches after calibration.
2. **Prepare the reference** (code). For the simple painter, optionally simplify painted highlights with a small
   Lab palette while preserving intentional outlines and markings. For detailed or realistic references, use
   full-resolution material estimates or original pixels where the appearance mode and confidence support it.
   The existing `stages.D8.reference_flatten` remains compatible.
3. **Project with occlusion.** Extend `project_painted_vertex_surface.py`, which is already vectorized. A surface
   point takes the concept's colour only when all of these hold:
   - it is the first hit from the registered camera (depth test);
   - it faces the camera (cos ≥ 0.35);
   - it lies at least 3 px from a depth or silhouette edge, which removes window rims and outline bleed;
   - the concept's alpha there is solid.

   Weight by cos⁴, as ComfyUI's `BakeTextureFromViews` does, and record a confidence for each point.
4. **Fill the rest** with sources 2–5. SDXL repaints only pixels below the confidence threshold, never projected ones.
5. **Deliver vertex colours as today.** Add an atlas path later with ComfyUI's native `UnwrapMesh` and
   `BakeTextureFromViews` (both in the installed 0.46.0) when detail needs it.
6. **Judge colour on unlit renders.** Render the albedo (emission only) from the registered camera and from front,
   side and back. Lit renders remain for the person.

Expected D8 time is about 8–12 s warm against 31 s today: registration 0.5 s, projection about 1 s, symmetry or growth
0.5 s, optional inpainting about 5 s, renders 3 s. That alone moves the stool most of the way to 60 s.

### N.3 Measured colour fidelity: code decides, and the 9B looks only where code cannot

- **Front fidelity.** Compute CIEDE2000 between the flattened concept and the unlit render from the registered
  camera, over the agreed mask eroded by a few pixels. Report the median ΔE and the share of pixels above 15.
- **Per part.** Apply the N.0 whole-mask, coverage and detail metrics to reference commitments and brief
  requirements. Box-based observations and the earlier ΔE 12/20 thresholds remain advisory starting points.
  Material identity uses separate material-channel and relighting evidence.
- **Hidden side.** Measure the share of back and side pixels whose nearest concept-palette colour is within ΔE 15.
  Below 0.8, ask the 9B one narrow question with the front albedo beside the back albedo: does the back carry the
  front's colours and pattern?
- **Seams and leakage.** Measure the colour gradient along projection boundaries. Projected colour on surface the
  concept camera cannot see is a hard failure; the lantern control tests this.
- **Replace broad review after qualification.** Use measured checks for calibrated rows and give the 9B narrow
  visual tasks for ambiguous regions. The 9B never overrules a measured hard gate (§5 rule 7).

### N.4 The run-wide supervisor: one record, hooks, skills, roles

**Decision: one coordinator that writes, one shared run record, and the 9B in narrow roles with role-specific
context. Not a team of free agents.** The evidence for this:

- Agents acting on partial context make conflicting implicit decisions. Writes should stay single-threaded, and
  context should be shared as a compressed record (Cognition 2025, 2026 follow-up).
- Most multi-agent failures come from design, misalignment between agents and missing verification, not from model
  weakness (MAST, NeurIPS 2025).
- Start from fixed workflows and an evaluator–optimizer loop. Keep the context window small and high-signal, with
  notes outside it and retrieval when needed (Anthropic, 2024–2025).
- Skills should be loaded by name and description first, and in full only once chosen (Agent Skills standard,
  December 2025).
- Our own §5.2 result agrees: the observer judges better without the brief, while the optimizer needs all of it.
- With an 8k context the 9B cannot read raw run JSON. It reads a compact table that code builds.

What exists today: the failure card already carries a requirement × stage verdict table
(`studio_autonomy._failure_card`). It has three gaps:
- It is built only when the *current* stage fails a check.
- It does not record *what* each earlier pass saw.
- Its levers cannot act on what it finds.

The pieces:

1. **Run dossier** (`dossier.py`). It is derived from `StudioRun`, saved as `dossier.json` at every hook for replay,
   and read by Studio, the report and MCP.
   - Rows are the requirements plus system rows. Columns are the stages on the selected lineage.
   - Each cell holds the result, the method, the evidence IDs and the measurement against the anchor (ΔE, count, side).
   - Per stage it records the selected artifact and hash, the effective settings and backend, what changed since the
     previous attempt, and the time taken. It also holds the repair ledger and the remaining budget.
   - It is a view over records that already exist, not a second source of truth. Only the anchors are new.
2. **Anchors** (new D1 evidence `d1-anchors.json`, hash-bound to the approved concept or uploaded picture). For each
   requirement, an anchor holds what the concept established: the part's box and crop, its dominant Lab colour,
   material class and count. Anchors reuse the boxes the D1 judge already draws. A locate call runs only where no box
   exists (in parallel, about 1 s). Every later stage is compared against the anchors, not only against the brief's
   words.
3. **Hooks** (`hooks.py`). The coordinator emits typed events: `intent_compiled`, `candidate_selected`,
   `stage_completed`, `check_failed`, `repair_applied`, `repair_verified`, `run_resumed`, `run_finished`. Built-in
   handlers: `capture_anchors` on D1 selection, `measure_surface` on each D8 attempt, `continuity` on every
   `stage_completed`, `write_dossier`, and `budget_guard`. Hooks are code: they collect evidence and append events.
   They never approve gates or run arbitrary commands (the §2.8 rule stands). Anything that must always happen is a
   hook, not a sentence in a prompt.
4. **Continuity findings** (`continuity.py`, pure code).
   - A *regression* is a requirement that passed at an earlier stage of the selected lineage and later fails or drifts
     past its tolerance. Its first failing stage owns it. For example, "concept: shield blue (ΔE 0); D8: shield brown
     (ΔE 31)" becomes finding F1, owned by D8, verifiable, with both crops attached.
   - A *gap* is a requirement no stage passed. The earliest stage that can show it owns it.
   - Unverifiable rows are reported and never repaired (§2.8).
5. **Skills** (`src/text2model_forge/skills/<name>/SKILL.md` in the open Agent Skills format, plus a `skill.toml` for
   the typed parts).
   - Each skill states when to use it, its evidence recipe, its operations and their bounds, the measured effect it
     expects, how it is verified, what it invalidates, its cost and its fallback.
   - Skills replace the three `[[skill]]` entries. The playbook's per-check levers stay.
   - First set:
     - `surface.reproject`: flatten mode, edge erosion, facing threshold.
     - `surface.recolor_part`: sets one requirement's anchored region to the anchor colour, then blends it.
     - `surface.fill_hidden`: symmetry, growth or generation.
     - `surface.exclude_region`.
     - The existing `geometry.*`, `concept.*` and `route.*` operations.
   - Each skill maps to override keys its stage reads (the AGENTS.md optimizer invariant). The text-only
     `surface.repaint` is retired.
6. **Supervisor role** (`supervisor.py`): the existing optimizer generalised from one stage to the whole run. The
   `continuity` hook calls it when findings exist, and it runs once at D10. It makes two short calls, which fit in 8k:
   1. Input: the digest table, the findings, the names and one-line descriptions of the skills code shortlisted, and
      the anchor crop beside the current crop. Output: `{finding, skill | route | accept_flagged | escalate, reason}`.
   2. Input: only the chosen skill's body and its operation schema. Output: bounded arguments.

   Code validates the decision and applies it in the owning stage. It re-measures the same cell and records fixed,
   not fixed or regressed. After two ineffective repairs, a finding escalates (already the rule).
7. **One context builder** (`context.py`). Every model call gets its context from one place, by role and within a
   token budget:
   - observer: the object type, one requirement and the evidence chosen for it, with no brief;
   - planner: the brief, the requirements and the anchors;
   - supervisor: the dossier digest, findings, repair ledger and budget.

   The 38 call sites move to it, starting with the optimizer and D8/D10 judging.

What the supervisor reads (text under 1k tokens, plus two images):

```
RUN potion · static prop · 64 s used of 90 · repairs left 3
ROW                      D1            D2    D3    D8                 D10
cork stopper (color)     pass brown    -     -     FAIL ΔE 34 purple  -
purple glass (colour)    pass purple   -     -     pass ΔE 7          -
F1 regression at D8: cork stopper. Concept brown Lab(48,14,33), paint purple Lab(58,30,-31).
   Part box 40-60% x, 12-26% y. The concept camera sees it (IoU 0.91).
SKILLS for F1: surface.recolor_part · surface.reproject   (route.concept not offered: D1 passed)
TRIED: nothing
```

### N.5 Faster as well as more accurate

- Projection replaces the full SDXL repaint for everything the concept shows.
- Reuse D1 location proposals to seed part masks, then reuse verified masks and projections across eligible retries.
- The supervisor is called only when there are findings.
- Measured rows replace two broad critics and the appearance review.

Expected effect: D8 drops from 31 s to about 10 s. Fewer D10 routes are needed, because D8 regressions are fixed
where they happen.

### N.6 Backends that paint while they build (second step)

The 30 November inspection found native TRELLIS.2 and Pixal3D nodes in ComfyUI 0.46.0
(`comfy_extras/nodes_trellis2.py`) and mesh paint, unwrap and bake nodes in `nodes_mesh_postprocess.py`.
ComfyUI model readiness is separate from the TRELLIS.2 weights already used by the WSL texture adapter.

- **TRELLIS.2** generates colour together with the shape, from the image. It is MIT-licensed and needs at least 24 GB.
  Official figures on an H100: about 3 s at 512³ and 17 s at 1024³.
- **Pixal3D** is the D2 alignment candidate in N.0. Its improved branch uses TRELLIS.2 and a separate multi-view
  checkpoint. The source code is MIT. Verify the exact weights and component terms separately, and remeasure
  alignment after cleanup. [Official implementation](https://github.com/TencentARC/Pixal3D)

Expose qualified workers as `stages.D2.backend` options and carry their colour through D3 with the N.0
correspondence contract. Select defaults by fidelity and cost on the target GPU and asset class. Retain the
Hunyuan3D 2.0 route for the 8 GB profile, with projection when measured alignment permits it.

If hidden sides are still poor after N.2, fall back to image-conditioned multiview texturing:
- MV-Adapter ig2mv: Apache-2.0, about 14 GB.
- Hunyuan3D-2.1 Paint: 21 GB, territory-limited.

### N.7 Order, exit and the testing budget

N.0 defines implementation order across these milestones. Ship the smallest vertical slice that can preserve and
repair one named region, then expand coverage and qualify optional backends.

1. **N-a Painter** (N.2, N.3), with D8's new typed operations and existing `--reference-image` plumbing.
   Keep the old review and painter fallback until the replacement's checks are calibrated.
2. **N-b Dossier, anchors, hooks, continuity** (N.0, N.4 items 1–4), shown in the report, Studio and MCP (`explain run`).
3. **N-c Skills, supervisor and context builder** (N.4 items 5–7). Link D10 findings to the owning surface or
   export skill and verify the resulting GLB.
4. **N-d Native-colour backends and detail tiers** (N.0, N.6).

**Testing budget (the owner's direction, 30 November): implementation first.** For each step:
- unit tests for its new contracts:
  - registration recovers a known camera on a synthetic mesh;
  - the depth test leaves a hidden face uncoloured;
  - continuity finds a planted regression;
  - the supervisor schema refuses an unlisted skill;
- the existing suite and the demo;
- **one** D8 replay on four frozen concepts:
  - potion (cork);
  - mug (two bands);
  - lantern (open window);
  - the equipped stylized figure with the reported brown shoulder, with its trim and distinct shield color locked;
- one live end-to-end run, using the saved realistic mage as the baseline for the cross-stage detail slice.

No campaigns, scorecard reruns or multi-arm trials until N-a to N-c are in.

*Exit:*
- On the four controls, check reference-derived parts and details at D8 and D10. Use calibrated color, marking
  and geometry evidence. Judge material identity separately and report unsupported or unseen regions as unknown.
- No projected colour lands on surface the concept cannot see.
- A planted D8 regression (shield painted brown) is found as a D8 finding and fixed by a surface skill without a
  concept redraw.
- Fast simple-prop D8 targets under 15 s warm. Report separate Balanced and High latency and peak VRAM alongside
  reference coverage and repair success.

## 1. Why it is slow and why it is not accurate enough

Profiled on 29 November from every saved run's trace (85 runs), two instrumented stools with GPU sampling, direct
model-server timings and per-node ComfyUI timings. Scripts and raw data: `forge-bench/profile-20261129/`.

### 1.1 Where a stool's time goes

Median of 12 single-attempt native stools (27–28 November, 89.9 s):

| Stage | Seconds | Inside it |
|---|---:|---|
| D0 brief | 3.1 | six 9B text calls |
| D1 concept | 16.4 | 9B 11.0 (two plans, two rankings, brief checks), Z-Image 4.6 |
| D2 mesh | 23.8 | Hunyuan3D job 17.5, diagnostic render in a new process 1.8, 9B 2.4, measuring 1.1 |
| D3 cleanup | 5.2 | Blender |
| D8 paint | 30.8 | two SDXL passes 11.1, 9B review 4.6, Blender renders, projection, baking and process start-up about 15 |
| D9 package | 2.6 | Blender renders |
| D10 review | 6.0 | 9B 5.1 |

In this older cohort, image and mesh generation took about 31 s and the 9B about 27 s in 21 calls. Blender
took about 10 s. Process start-up, baking, measuring and hand-offs account for other work. For the current
requirement-aware path use §1.4 and §3.1.

### 1.2 Speed bottlenecks, in order

1. **Turning the volume into triangles is a Python loop on the CPU.** Of a warm 13.3 s Hunyuan3D job, ComfyUI's
   `VoxelToMesh` takes **5.7 s**, volume decoding 4.7 s and the diffusion model only **2.4 s**. The mesher loops over
   every surface cell in Python and builds one tensor per triangle; the GPU sits at 29–40% during D2. Every retry
   pays it again.
2. **The 9B is asked many long questions, one at a time.** A three-image judge call costs about 1.05 s: 0.32 s
   reading new images and 0.64 s writing about 100 tokens, mostly a free-text description. A one-word answer takes
   0.58 s. Calls are sequential, D1 asks two plans and two rankings, D10 asks each visual question in two view orders.
   With four server slots, four calls at once finished in 3.1 s against 5.2 s in turn; the install sets no slots and
   the pipeline sends nothing concurrently.
3. **Painting is mostly CPU.** SDXL sampling is about 5 s of D8's 25–31 s. Blender launches, view rendering, texture
   projection and vertex projection run serially on the CPU.
4. **Orchestration waste.** Helper scripts start new Python processes and reload the same meshes; the ComfyUI client
   polls every 0.75 s (about 2 s per asset); no CPU work overlaps GPU work.
5. **Retries caused by false flags.** Crates pay a median 23 s (mean 43 s) of extra attempts, mostly for thin-sheet
   flags on planks.
6. **Cold start.** The first run of a session took 109 s against 78 s warm.

**Ruled out by measurement:** GPU memory pressure (at least 9.8 GB free during every model call; the 9B stayed 100%
on the GPU), and the volume-decode chunk size (8,000, 64,000 and 200,000 gave the same 13.5 s).

### 1.3 Where accuracy is lost, in order

1. **Per-requirement judging wired on 29 November** (§5). Before, keyword rules built the
   checklist, "shield in the left hand" or "closed lid" was never asked, and swapping a knight's shield and lantern
   gave an identical verdict.
2. **Failure-driven repairs wired on 29 November.** D1 redraws with the failed requirement first, D2 and D3
   reseed or route, D8 repaints, and D10 routes a missed requirement back to the concept, 3D or paint. D4–D7 still
   have no operations.
3. **The judge's error rate is now measured on finished assets (§5.2).** It passes 95% of met requirements but
   catches only 4 of 11 defects and passed 3 of 7 critical ones; development probes (99/101) overstated it. Wording tuned on its own examples overfits: a thin-wall
   question scored 20/20 clean and 6/8 broken on its development set, then called a crate with a long spike clean on a
   live run.
4. **A measurement reads thinness, not defects.** The thin-sheet detector flags a crate's planks and a barrel's wall.
   11 of 13 rejected mesh or cleanup attempts in the current-code runs failed on sheets or strands (the corner false
   positives among the strand flags were fixed on 28 November). It reports no location, so nothing can be cropped or
   checked.
5. **The visual questions ask what the pictures cannot answer.** Every "uncertain" visual answer was the two view
   orders disagreeing. "Material: oak" asks the 9B to identify a wood species (it answered "looks like pine").
   "Same major parts?" mixes real drift (a chair concept with two back slats became a mesh with three) with noise.
   Measured "unknown" strands, the largest single cause in these runs, were mostly corners and are now fixed.
6. **Image-to-3D guesses what one view hides.** With one leg drawn toward the camera, only 1 of 6 reconstructions
   was a clean three-legged stool; the others typically hid a fourth leg. The concept wording and the route back to the concept handle legs; other parts have no
   equivalent.
7. **Format errors waste attempts.** 6 of 117 saved concept reviews failed only because the 9B returned candidate IDs
   in the wrong form, and were retried as if the concept were bad.
8. **Characters fail on model limits:** the heuristic rig does not fit generated characters, and unsupported motion
   requests are discovered late.

### 1.4 Root causes across stages

| Priority | Evidence from the 29 November audit | Consequence |
|---|---|---|
| **1. The requirement, evidence and selected asset can drift apart.** | A schema-valid extraction with the exact quote “a shield in the left hand” and a structured value of `right` was accepted without a warning. A coordinator probe selected D2 attempt 1 while the stage carried attempt 2's `pass`. The D10 router consumed that `pass`. D3 can also reuse D2's passes when the whole render changes by under 2%. | The optimizer can believe a requirement was satisfied on a mesh nobody selected or miss a small item's disappearance after cleanup. The quote establishes where the words came from. Its structured meaning, selected candidate and inherited evidence each need validation. [Intent and evidence contract](#28-carry-context-through-the-whole-run) |
| **2. A verdict can answer a weaker question than the brief asks.** | The saved knight statue was rated 7/7 for requirements. Its final side renders show a clear gap between right hand and lantern. Its separate D10 checklist rejected it for one floating piece. Remeasuring the GLB confirmed two pieces, one floating. The placement check uses item and head positions in an image. | “On the character's right” and “held by the right hand” require different evidence. Preserve D10's measured defects beside the semantic result, and verify attachment on the rig or exported mesh. The 7/7 counts requirement answers on one static statue. [Judge qualification](#5-the-judge-and-the-measurements-accuracy-contract) |
| **3. Replay can lose the inputs that made the decision.** | In the saved knight run, 195 model-call spans referred to 184 unique JSON files, including two malformed files. The recorder allocates a sequential name by counting files before writing. Requirement questions run concurrently. | A post-run reader can associate a verdict with the wrong prompt or miss one entirely. Give calls write-once IDs and publish complete records atomically. Validate the joins before using that run to tune the playbook. [Run evidence](#7-tests-and-the-data-they-leave) |
| **4. Work scales with candidates × requirements × views × attempts.** | The same knight run spent 154.65 s at D1 out of 312.45 staged seconds. D1 made 136 model calls, including 40 placement calls. The saved chest spent 157.32 of 274.48 staged seconds at D2 over three attempts. | Cheap candidate screening and targeted evidence can prevent expensive full reviews or rebuilds. The warm single-attempt stool has a different bottleneck: D8 took 31.70 of 94.07 staged seconds on `stool-7-fast`. [Critical-path measurements](#3-speed) |

The audit used the current working tree, saved traces and the final renders and GLBs for `knight-2`, `chest-2`, and `stool-7-fast` in `forge-bench/requirements-live-20261129/`. These are individual runs. Keep the 12-run historical median and the instrumented mesher timings as separate baselines.

Second audit, 29 November evening (ten new briefs in `forge-bench/calibration-20261129/`, scripts in `forge-bench/rca-20261129/`):

| Priority | Evidence | Consequence |
|---|---|---|
| **5. The loop chases requirements it cannot verify.** | All six anvil repairs (concept twice, paint twice, two routes from D10) targeted the unsupported “dark” check (§3.3). The lantern's “black” was repainted twice, passed on D8's views, failed on D9's differently lit renders, and was routed to the concept with an unrelated strand flag: 15 extra attempts, 451 s, 2/5 confirmed. Ten briefs: 41 extra attempts. Every verified change (6) was `not_fixed`. D1, D8 and D10 repairs write no attempt row, so they are never verified. | Most extra time buys nothing. A requirement no stage can verify must be reported, not repaired. A target repaired twice without effect must escalate. The same requirement must be judged on comparable evidence at every stage. |
| **6. The intent schema cannot say where.** | `side` holds only left or right. Lost: “lock on the front”, “handle on the back”, “one front wheel”, “ring handle on top”, “stripe around the middle”, “horn on one end”. “Dark” became a colour twice, “simple crossguard” a style (so the crossguard was never required), “empty inside” and “only a sword” had no form. Ten of 17 brief families lost something. | Correct-looking checks answer a weaker brief. Relations, shades, contents and “single object” need typed fields that code can verify on the mesh frame. |
| **7. Three generations of judging run side by side.** | A single-attempt stool makes 28 model calls: two prompt-writer calls, two broad concept critics, a surface critic, three keyword checks, “same parts?” twice at D2 and twice at D10, and the per-requirement questions. 38 structured-call sites in 12 modules each build their own context; 37 places set a stage's pass/fail. `optimizer.py` is an older optimizer that only the biped rig adapter imports. | Verdicts disagree (knight-2: requirements 7/7, checklist reject) and every layer costs calls. One run checklist with one combining rule should replace them. |
| **8. Full context primes the observer.** | 43 of 101 answers repeat a three-word phrase of the brief (“three iron bands” on a two-band chest). Without the brief, defects caught rose from 4 to 7 of 10, but met requirements failed or unsure rose from 6 to 17 of 105. Telling it only the object type: 6 caught, 3 passed. Requiring two prompts to agree still passed a critical defect at twice the calls. | Context belongs to the planner and the optimizer; the observer needs the object type, one requirement and evidence chosen for it. Wording alone trades errors: counts and attachment need different evidence (§5.2). |
| **9. Two records of intent.** | D0 compiles a `StudioAssetSpec` in six calls and requirements in one more. Concept planning and painting read the spec; the judge reads requirements. Spec fields vary between identical briefs (`wood`/`wooden`, locked features as `stone_knight`), and the chest's colour existed only in the requirements until the base coat was patched to read them. | Requirements should be the one intent; spec fields are derived from them or checked against them. |

### 1.5 Already fixed (history)

On 25–27 November the 9B was used as a veto: 28 of 54 failed mesh attempts passed every measured check and were
rejected only by a broad reviewer; the optimizer received unlabelled raw numbers, chose seeds itself and had no lever
that reached an upstream cause. Since then the mesh stage decides by checks plus one narrow question (D2 median fell
from 46 s to 22 s), stools went from 117 s to 91.5 s median, and the repair loop below replaced blind retries.

## 2. The repair loop

The 9B diagnoses and chooses; code measures, draws numbers, applies, and verifies. Research basis: self-correction
without outside feedback can make answers worse ([Huang et al.](https://arxiv.org/abs/2310.01798)); small models are
weak open-ended optimizers ([Revisiting OPRO](https://arxiv.org/abs/2405.10276)); prompt optimization works from
per-requirement questions and history ([OPT2I](https://arxiv.org/abs/2403.17804)); a verifier must confirm each fix
([LL3M](https://arxiv.org/abs/2508.08228)); playbooks should grow by counted updates ([ACE](https://arxiv.org/abs/2510.04618)).

### 2.1 The loop, per failed attempt

1. **Detect.** Measured checks first, then narrow visual checks. Code computes the verdict.
2. **Classify.** Software or infrastructure errors (file, network, memory, parse, reviewer outage) are retried or
   stopped with a remedy and never sent to the optimizer.
3. **Build a failure card** (§2.2).
4. **Shortlist.** The playbook (§2.3) maps each failed check to causes and changes; changes already tried without
   effect rank last.
5. **Choose.** One structured call: the check targeted, the cause, one change from the shortlist.
6. **Apply.** Code validates values, draws seeds, applies the change in its owning stage (possibly earlier, §2.4).
7. **Verify** against the retained parent of the change: a fix requires the target to go from fail to pass while the
   parent's passing checks still pass; missing evidence is *inconclusive*. Otherwise keep the best attempt.
8. **Curate.** `scripts/curate_playbook.py` counts only applied changes, per stage, check and change, into
   `repair_outcomes.json`. The model never writes it.

### 2.2 The failure card

Where the stage sits and what later stages repair · failed checks with the brief's wording, expected and observed
values · passed critical checks · upstream facts (what the concept got right) · what each earlier attempt changed and
what that did · current effective settings and whether the worker actually acted · images chosen for the failed check,
labelled as reference or candidate.

### 2.3 The repair playbook (skills) and evidence recipes (hooks)

`repair_playbook.toml` holds the hand-written part (causes, changes in order, notes, and the drawing instructions used
for a redraw); `repair_outcomes.json` holds measured outcomes with plain retry as the baseline. Still to build:
evidence recipes that actually collect the images each check needs (a crop of the flagged region, a same-angle concept
render, an underside view), family-specific entries, and a time cost per change. Three `[[skill]]` entries (missing or
miscounted part, wrong side or loose, surface colour or material) name their evidence, tools, verification and cost on
the failure card; part crops and located counts are the first collected evidence.

### 2.4 Levers, including upstream

- Reseeds have no seed field; code draws them.
- **Route to the concept** for defects the drawing caused. The model chooses it; the playbook words what must be
  visible and what to avoid (asked to write it, the 9B put identifiers, two viewing angles and its own instructions
  into the image prompt). Never offered for a picture the user supplied. Autopilot rolls back through the decision
  store when it owns both gates. Otherwise the person sees a recommendation. The rollback budget allows a second AI route
  for a different named requirement.
- Cleanup: remesh, component and manifold changes; a remesh the worker already ran at the same settings is refused.
- D8 can apply a bounded repaint with requirement-specific wording. D10 can route to concept, geometry or paint.
- Planned: a bounded paired trial (one finer and one coarser setting on the same frozen input) when a numeric
  change has no clear direction.
- Later: rig, weight and motion repairs (D4–D7) once each stage can measure its outcome.

### 2.5 The 9B's jobs and code's jobs

| The 9B | Code |
|---|---|
| Answer one narrow visual question the evidence can answer | Measure, compute verdicts, apply thresholds |
| Pick the cause and the change from a short list | Build the shortlist, refuse repeats, draw numbers |
| Name what is visibly wrong in a crop | Word image prompts, decide the owning stage, verify |

### 2.6 D2 and D10 become checklist decisions

D2 passes when every measured check passes and "same parts as the concept?" is not "no" in both view orders. D10
keeps its checklist; an unsure visual answer gets one second look with renders cropped to the asset (18 of 31 saved
unsure answers settled, not hand-checked). The broad review runs only when measurement is unavailable.

### 2.7 How we know it works

- **Repair bench** (`scripts/repair_bench.py`, minutes): saved failures replayed through the old prompt and the card,
  each case's asset family held out of the playbook counts. On 43 cases: card 39 fitting of 40 usable, old prompt 23.
- **But** a fixed rule (take the first offered change) fits 43/43 of the same cases against the 9B's 39, so "fitting"
  cannot show the model adds value. Only executed trials can.
- **Live runs:** on/off comparison 8/9 each (two of four changes fixed their target); one live route fixed a four-leg
  stool (the redraw also used the standard wording, so its own words are unproven); one history-informed cleanup
  change cleared five flagged regions after the first proposal had made them worse.
- **Qualification (M3).** three arms on identical frozen failures with equal budgets: plain retry, the
  playbook's first runnable change, and the 9B choosing. Measure targets fixed per applied change, regressions,
  assets a person accepts per start, and seconds per accepted asset. Where the rule ties the 9B, use the rule there
  and keep the model for ambiguous cases.

### 2.8 Carry context through the whole run

Treat each correction as a small experiment on an identified asset. The 9B reads the prior causes, observations and
outcomes and proposes one supported intervention. The coordinator controls execution, budgets, approval and
verification. A fixed playbook action is the default for a clear, proven case. Use the 9B for ambiguous causes,
routing, prompt edits, and parameter selection informed by the run's measurements.

| Handoff | What must travel with it | What the coordinator validates |
|---|---|---|
| **D0 intent → generation** | Original text or reference hash, exact source spans, normalized requirements with stable IDs, severity, subject, value and relations. Include delivery type, changing constraints and the asset's coordinate frame. | Reconcile the model's interpretation with explicit counts, sides, negation and must-haves. Record omissions, conflicts and incomplete extraction. Treat shape seen in an uploaded reference as a visual observation with visible and hidden regions. Preserve the original and version changes on resume. |
| **Stage output → selected candidate** | Input and candidate IDs and hashes, parents, effective parameters and seed, model/worker versions, output role, coordinate frame, evidence and check results. Record the selected candidate separately from the latest attempt. | A check belongs to its exact artifact or to a named inherited source. Inheritance requires the same requirement, a verified dependency, and unchanged evidence for the subject. A small whole-image change alone cannot prove handedness, a small part, or an attachment. Keep prior artifacts addressable through a rollback. |
| **Observation → the 9B** | Failed or unknown requirement, brief excerpt, last confirmed pass on the selected lineage, first fail or unknown, the current and retained or prior passing snapshots, measurements with units and region, protected requirements, and a short history of changes and effects. | Select evidence by requirement and stage. Prefer the full view plus a matched crop, mesh overlay or socket/pose view. Include camera, pose and asset-local left/right explicitly. Fetch one missing view only when it can answer the question. Keep absent evidence distinct from a defect. |
| **Proposal → worker → verifier** | Target requirement and check, cause and confidence, typed operation and bounded inputs, expected direction of change, protected checks, time and attempt cost, proposal ID, and effective worker inputs. | Resolve backend capabilities and the actual dependency chain. Reject no-ops on effective settings and preserve the retained candidate. Verify the target and protected checks on comparable evidence. Store failed, improved, fixed, regressed, inconclusive and unapplied outcomes distinctly. |

**Implement skills and hooks inside the existing coordinator.** Keep versioned skills in the playbook. Each lists the
requirements it handles, prerequisites, evidence recipe, supported tools and bounded arguments, expected effect,
verification and invalidation scope, cost and fallback. Start with part missing, wrong-side or loose equipment, and a
surface/material defect. A skill cannot promise a local edit until an adapter can make and verify it. Use lifecycle
hooks at intent compilation, worker completion, candidate selection, failure/unknown, correction verification and
resume. Hooks collect evidence and append events. They do not own approvals or invoke arbitrary commands.

**Close the loop for a missing shield.** If the approved concept lacks it, revise the composition to expose the shield
and preserve the figure, lantern and handedness. If the selected concept shows it and D2 loses it, try a qualified
alternative view or input preparation and rerun reconstruction. The current D10 geometry route just changes the seed.
If the shield survives the mesh but drifts during skinning or motion, route to binding, socket placement or weights
and test the affected poses. If the shield survives through paint and disappears in the packaged GLB, check export
selection, visibility and attachments before regenerating anything. Use a typed equipment insertion or reattachment
only when an adapter supports it and the new GLB passes contact, collision and protected-part checks. For an uploaded
reference, keep the original and treat any supplementary image as a derived view with provenance.

**Make retries proportional to new information.** Separate format and transport recovery from asset attempts. An
unavailable reviewer triggers recovery or an unresolved result, a measurement of uncertain visibility can request
one new view, and a confirmed defect needs a change in input, owner or controllable setting. Track queue/worker ID,
cancel state and remaining cost. Check for an in-flight job before resubmitting after a timeout or restart. D1
candidate expansion, same-stage repair and upstream rollback all spend the same run budget. Suppress a duplicate
route for the same requirement and input signature. On resume or rollback, reuse exact independent artifacts only
when hashes, versions and settings match, and recheck affected consumers before release.

**Make logs reconstruct the selected run.** Use stable span, call, requirement, candidate, decision and job IDs.
Write a complete call file under a unique ID via a temporary file and atomic replacement, even with parallel
judging and resumed runs. A check records evidence IDs and hashes plus any inherited check. Add a read-only
`explain run` view or section of the existing report, reused by Studio and MCP, that shows why the stage ran, what
changed, what it cost and why the result was kept. Keep full local evidence addressable. Send the 9B a bounded
snapshot assembled from those records whenever it diagnoses a defect. Store what was actually sent, including
prompt and image references, schema and model digest. Incomplete and older records may still be inspected and
should be marked unverified for replay.

**One run checklist, role-specific context (second audit).** Keep one checklist per run. Its rows are the user's requirements plus system requirements code adds (single object, nothing unrequested, parts attached, no floating piece, budget). Each row holds its owning stage, its verifier (measurement, evidence recipe, or none), and per selected artifact the verdict, method and evidence IDs. Hooks fill it; Studio, the report, MCP and every prompt read it. One rule combines it. Broad critics become advisory, then go; keyword checks become system requirements; `optimizer.py` goes once the rig adapter no longer needs it. Context is given by role. The planner and optimizer get the whole checklist with history and budget. The observer gets the object type, one requirement and evidence chosen for it, and describes before it sees the requirement where the schema allows. A requirement without a verifier is reported unverifiable and is never a repair target. A repair is verified at every stage, D1, D8 and D10 routes included. A requirement repaired twice without effect escalates. Colour and material are judged on the same lighting preset at D8 and D10.

**First proof.** From one frozen equipped asset, create a correct reference, a missing shield, a swapped hand, a
detached accessory and a D9 variant that loses the attachment. Replay the same signed-off concept with one earlier
and one later mesh candidate. The route must use the selected candidate's verdict, keep the approved brief, preserve
the lantern and existing gates, and rerun only affected work. Interrupt during parallel checks and resume. With
recorded model responses, verify the same lineage and routing decisions after resume. For live repetitions, record
variability and require one valid trace document per call. Track route accuracy and verified repairs on the export.

## 3. Speed

Each lever is replayed on saved inputs, must keep the same measured and labelled outcomes, and is then timed end to
end. Savings are estimates to be confirmed, on a 78 s warm stool.

| # | Change | Where | Estimated saving | Proof |
|---|---|---|---:|---|
| S1 | **Done 29 Nov.** Vectorized surface-net node (`resources/comfy_nodes/`, installed by the launchers, used when ComfyUI has it) | D2, every retry | measured 7.5–8 s | Same triangles on test volumes and identical live meshes; node under 0.05 s; Hunyuan job 15.1 → 7.2 s; stool D2 24 → 16 s |
| S2 | Decode the volume coarse-to-fine, refining only near the surface (same node) | D2 | ~3 s | Same as S1 |
| S3 | Server slots (`OLLAMA_NUM_PARALLEL=4`, 8k context) and send independent questions together | D0, D1, D10 | ~5 s | Scorecard unchanged; resident size checked (6.8 GB measured) |
| S4 | Short answers: cap the description, or ask for it only when the answer is not "yes" | all judging | ~6 s | Scorecard: describing first may carry accuracy, so test before adopting |
| S5 | Fewer calls: one concept plan and one ranking; second view order only when the first is not a confident yes | D1, D10 | ~4 s | Scorecard false accepts unchanged |
| S6 | One long-lived Blender process for painting renders and projection; vectorize the bake | D8, D3, D9 | ~5 s | Same atlases within tolerance |
| S7 | Render diagnostics and measure in the coordinator on a mesh loaded once; completion events instead of polling | D2, all jobs | ~3 s | Identical evidence hashes |
| S8 | Remove false thin-sheet retries (milestone 2) | crates | ~23 s per retried crate | Scorecard |
| S9 | Load models at run start; report cold time separately | first run | cold only | |

Use the current requirement-aware runs as the comparison. Earlier estimates in the table overlap, and the 78 s
instrumented run predates the full requirement workload. Re-estimate after each accepted change. A backend that
returns textures can be compared later on the same brief and export, with its setup and VRAM recorded. The earlier
Hunyuan3D experiments at 10 or 5 steps and 2mv Turbo lost or invented legs. Changing decode chunk size had no
measured effect.

### 3.1 Remove work before porting it

| Work on the critical path | First experiment | When a native or GPU implementation earns its place |
|---|---|---|
| **Concept search and reconstruction retries** | On the knight, screen for obvious missing or swapped equipment with a compact observation, then run targeted confirmation on finalists. Compare separate questions with one structured inventory/localization call on shared views. On the chest and slatted crates, add evidence before the first extra D2 or D3 job and count prevented retries. Reuse exact candidate evidence by hash, camera, prompt/schema and model version. | The root cost is the number of costly jobs and confirmations. Measure wrongly discarded candidates, extra GPU jobs and time to an accepted asset. Keep multiview verification for requirements the cheap screen cannot confirm. |
| **D8 painting, baking and projection** | The ten completed calibration GLBs all have `COLOR_0` and no texture images. D8 still bakes a UV atlas, then overwrites the master with vertex colors projected from the painted views onto the baseline. Give vertex-color delivery its own path that skips atlas generation and validates the resulting colors, coverage, silhouette, materials and lineage. Keep shared renders and reuse a warm Blender worker where measured. | Use bulk Blender data access and chunked NumPy projection before testing GPU tensors. Try OptiX or CUDA on modes that need atlas baking. Include device startup, data transfer, readback and CPU fallback. Compare the reimported GLBs and any sprite outputs to the original path. [Blender GPU rendering](https://docs.blender.org/UATEST/manual/en/4.5/render/cycles/gpu_rendering.html) |
| **D2 extraction and volume decoding** | Record whether the vectorized surface-net node ran on GPU, fell back to CPU, or used the stock node. On a fixed voxel grid compare topology, thin features, transfers and peak VRAM. Measure decode and postprocessing separately. | The existing tensorized node already replaced the profitable Python loop. Consider a native CPU kernel only if the fallback remains a real bottleneck on a supported profile. Prototype coarse-to-fine decoding with small details, fingers and thin parts in the accuracy set. [PyTorch profiler](https://docs.pytorch.org/docs/stable/profiler.html) |
| **Worker launch, image preprocessing and queue waits** | Trace startup/import, CPU preprocessing, model queue, transfers and actual execution. Encode each unchanged judge view once per requested encoding. Use completion events keyed by job ID with a history check after reconnect, and retain polling fallback. Overlap independent CPU work with GPU jobs where the hardware can sustain it. | Keep the coordinator in Python. If profiling still shows a hot numeric loop, compare NumPy or Torch with a small C++ or Rust extension across representative mesh sizes on Windows and Linux. Include packaging and fallback in the decision. A wrapper around already-native Blender or Trimesh work needs a measured win from reduced conversion, copying or startup. [ComfyUI completion example](https://github.com/Comfy-Org/ComfyUI/blob/master/script_examples/websockets_api_example.py) |

Time each arm on matching inputs and model digests. Publish elapsed wall time to a verified asset, active stage
seconds, queue/load/transfer time, rejected starts and retries, and peak VRAM. Group results by cold/warm and hardware
profile. Use elapsed intervals or the critical path for parallel work because summing child spans overcounts wall
time. Use a clean stool, a retry-prone crate and an equipped character. The first speed exit is a median under 60 s
for five matched warm stools with equal or stronger acceptance. Keep 30 s as a later target.

### 3.2 Calibration average and speed forecast

Read-only profile of all ten completed runs from `forge-bench/calibration-20261129/` on 29 November.
The earlier nine-run snapshot averaged 207.1 s before anvil finished. “Wall clock” is time from first to last
run event. The CLI log includes setup and output around those events. Completion includes assets flagged for
attention. These averages describe time to a recorded result.

| Scenario | Ten-run wall-clock average | Three one-pass runs | Basis |
|---|---:|---:|---|
| Recorded baseline | **228.3 s (3:48)** | **96.7 s (1:37)** | Ten-run median 221.6 s, average staged time 225.5 s. One-pass runs were mug, potion and teapot. |
| Skip the intermediate atlas on vertex-color exports | **≈223 s (3:43)** | **≈93 s (1:33)** | Atlas operations averaged 5.1 s per run including repeated attempts. All ten delivered GLBs used vertex colors with no texture images. Assumes equivalent final checks. |
| Atlas skip, candidate screening and bulk vertex projection | **≈212–217 s (3:32–3:37)** | **≈87–89 s (1:27–1:29)** | Assumes 20–35% less elapsed first-attempt D1 model time and 25–45% less first-attempt vertex projection time. |
| Also prevent 25–50% of repeat D1/D2/D3/D8 time | **≈168–195 s (2:48–3:15)** | **≈87–89 s (1:27–1:29)** | Repeat work in those stages averaged 90.2 s per run. Subtract the atlas time already credited before applying the assumed repeat reduction. |

The percentages in the forecasts are planning assumptions. They do not represent measured savings. The
estimate separately charges first-attempt work, atlas jobs and remaining repeat work so these are not counted
twice. It gives no savings credit for a native-code port, GPU baking, event-driven waits, or renderer reuse.
An earlier surface-net speedup is already in this baseline. Recalculate from the same briefs and track
accepted assets per start and elapsed seconds per accepted asset before promoting any change.

### 3.3 Plan for materially faster runs

The full cohort averaged 101.1 s inside model-call spans and 51.2 s waiting for or executing ComfyUI jobs.
Intervals within each kind are counted once and the two kinds did not overlap in these runs. The three
one-pass runs averaged 37.4 s and 22.9 s respectively. Halving both on the one-pass path would still leave
about 67 s of wall time with the remaining work unchanged. Under 60 s requires less orchestration and a
shorter paint path as well. Second and later attempts across all stages took 95.1 s per start on average.

**A retry that no model could fix.** The completed anvil took 418.7 s. D1 took 196.2 s across five attempts
and D8 took 132.4 s across four. D0 split “dark grey” into a shade requirement of `dark` and another of
`grey`. The color schema can answer `gray` or `black`, while the unsupported `dark` check only accepts
the literal `dark`. Saved D8 answers described the finish as dark gray and still failed. D10 used that
failure to roll back to D1. The check stayed failed on the final export. The run illustrates how a schema
mismatch can spend minutes on regeneration. The trace does not isolate how much of the 276.6 s of repeat
stage work that defect caused. [Color check](../src/text2model_forge/requirement_judge.py)

**First priority for difficult briefs.** Validate each compiled requirement against its checker before
generating candidates. Keep “dark grey” as hue plus lightness and qualify the shade against controlled
material or rendered evidence. Label an unsupported or unobservable check and prevent it from triggering
generation. A positive color or material defect with intact shape should first get a bounded surface
change. An upstream route needs evidence that its change can affect the failing property. Record the
unchanged observation and stop spending on it when the next attempt would add no information.

| Stage | Mean on the three one-pass runs | Stretch budget | Changes needed to approach it |
|---|---:|---:|---|
| D0 brief | 8.9 s | 4–5 s | Consolidate brief compilation and requirement extraction. Keep code checks for counts, sides and unsupported requirements. Track cold requests separately. |
| D1 concept | 17.0 s | 9–11 s | One plan, low-cost screening, structured shared-view evidence and focused checks on finalists. |
| D2 reconstruction | 18.0 s | 12–14 s | Reuse one mesh load for diagnostics and measurements. Use a cheap view or region check before a full request to the 9B. |
| D3 cleanup | 8.9 s | 6–8 s | Reuse checks of unchanged inputs. Give already-valid geometry a short path through the topology and budget gates. |
| D8 surface | 31.5 s | 17–21 s | Drop the redundant atlas for vertex-color delivery, vectorize projection, reuse scene and render data. Qualify a single paint job for simple props against the current dependent anchor and multiview jobs. |
| D9–D10 delivery and review | 12.3 s | 9–11 s | Reuse artifact-bound evidence and check any changes from packaging on the exported file. |
| Combined stage budget | 96.5 s | **57–70 s** | Targets for a matched one-pass comparison, separate from the mixed-campaign forecast above. |

The combined budget requires shared evidence and fewer GPU jobs in addition to CPU acceleration. Reach
the lower end only if the atlas-free path, single paint job and review changes retain the same acceptance
criteria on frozen inputs. Update the forecast from measured paired runs.

### 3.4 Duplicate judging, hot spots and native code (second audit)

Not covered by §3.2–3.3, measured on `stool-7-fast` and the ten calibration runs:

| Lever | Measured | Change |
|---|---|---|
| Remove duplicate judging | One-pass stool: 28 model calls, 32 s of 9B wall time, 3.45k output tokens. The prompt writer plus its critic produced 865 tokens (~5 s), two broad concept critics and the surface critic 667 (~6 s), the keyword “same parts?” asked twice at D2 and twice at D10 508 (~5 s). Ten calibration runs: 783 calls, 45% of wall time. | One run checklist (§2.8); code composes the image prompt from requirements, since the concept generator ignores negative prompts at cfg 1 |
| Stop repairs that add no information | 41 extra stage attempts on ten briefs; every verified change `not_fixed`; D1, D8 and D10 repairs never verified (§1.4 row 5) | §2.8 rules, before any retry tuning |
| D2 renderer | 4.2 s: 0.6 s process start and nine CPU views, four of which repeat the named views | Compose the sheet from the named views and render in the coordinator; GPU raster only if still hot |
| Measuring | 0.9 s per raw mesh, three meshes per run | Cache by mesh hash with the renders (§3.3 D2) |
| Vertex projection | 4.35 s of a Python loop over every vertex and every view | NumPy with bulk `foreach_get` (§3.3 D8) |

Native code: nothing measured justifies C or Rust now. The keyer (0.25 s), quality gate (0.26 s) and mesh measures
(0.9 s) already run in NumPy, and the mesher runs as GPU tensors. Vectorize projection first and re-profile.

## 4. Characters

1. **Check support at intake:** which clips and equipment the pipeline can handle, said before generating anything.
2. **Rig-only delivery first:** a textured, skinned GLB with zero clips, reimported and posed in two stress poses
   (shoulder raise, elbow bend) with joint, weight and equipment-clearance evidence. Then attach one clip to that
   same rig, later and without regenerating.
3. **A learned rigger, compared on frozen meshes:** [SkinTokens](https://github.com/VAST-AI-Research/SkinTokens)
   (MIT code and weights, commit `273b691`, torch 2.7 + CUDA 12.8, 14 GB, no compiled extensions) against the
   heuristic; [UniRig](https://github.com/VAST-AI-Research/UniRig) (MIT) and
   [Puppeteer](https://github.com/Seed3D/Puppeteer) (Apache-2.0 code) as alternatives. SkinTokens setup script:
   `forge-bench/skintokens/setup.sh` — written, not run (needs the owner's go-ahead for a root container that
   downloads third-party code and about 1.6 GB of weights).
4. **Clips beyond one right-hand weapon:** unarmed and two-handed donor clips; HY-Motion 1.0 Lite as an option
   (territory terms carried by lineage).
5. **Green subjects:** choose a key colour far from the subject's colours, measured on real renders.
6. **Franchise likeness** (done 27 November: the 9B names the copied character or writes none). Needs a larger
   labelled set with original characters.
7. Cross-stage checks: proxy rig and stress poses before texturing, routed to the owning stage when they fail.

The warm-time figure above is an aspirational target, not a measured guarantee. Character qualification and the
broader joint and motion work now follow the plan below; do not treat two bipeds as proof for every asset family.

### Any asset, any motion (2 December)

**The goal, in the owner's words.** Give Forge any 3D asset (a humanoid, a dragon, a rat, a box) and a request
("walk", "fly", "attack", "open three fingers of the hand holding the hammer") and it moves the way a game asset
moves. A sword stays a sword and a shield stays a shield. A cape behaves like cloth and a whip like a whip. The body
bends only where it has joints. This section is the plan of record for that goal. The 1 December material below
stays as evidence, and its kernel is reused.

**What the four methods showed.** Renders and numbers are in `t2mf-native/amms-three-methods/`
(`comparison-four-methods.png`, `comparison-attack-front.png`, `four_method_scorecard.json`).

| Method | What the renders show | Why |
| --- | --- | --- |
| Baseline donor retarget | The motion is recognisable. The sword folds into a V in the walk's side view, and in the attack and death the back panel (the cape) tears into sheets. Max edge ratio is 142× in the walk; 5.1% of edge length is beyond 2× at attack frame 15. | Proximity weights gave blade and cape vertices influence from arm and leg bones. |
| A. UniRig | Low strain (0.036% beyond 2×), but the mean vertex motion is 0.043 against the baseline's 0.121. It barely moves, and no attack exists. | The learned rig is reasonable on the body. Nothing knew what to do with its 34 unnamed bones. |
| C. Adaptive search | Lowest strain (0.031%), reached by reproducing smaller oscillations of the incumbent walk. The attack is a weak arm swing. | It searches amplitudes it is given. It has no knowledge of what an attack or a flight looks like. |
| B. PartCrafter | The head is fused into the torso, the legs float and the sword is missing. | Provider quality. Blocked. |
| D. Video | Not run. | — |

Choosing among A–D cannot work, because three things are missing from all four:

1. **Asset anatomy.** Every method animates one fused, watertight statue. TRELLIS.2 welds the sword to the hand and
   the cape to the back, and the concept itself had holes in the legs from the cutout. Nothing records that the
   sword is rigid steel held in the right hand, or that the cape is cloth pinned at the shoulders.
   `articulation.contracts.Part.kind` knows only `deformable`, `rigid` and `fixed`, and nothing fills it automatically.
2. **Motion knowledge for an arbitrary skeleton.** Donor clips exist for one humanoid set, and oscillators know no
   actions. Nothing in Forge knows how a dragon takes off or how a rat lunges.
3. **Measurement over time.** Edge strain was the only check, and low strain was achieved by not moving. The 9B
   approved visibly broken poses.

**The methodology: assemble, type, then move.** Games do not animate statues. An artist delivers:

- a body in a neutral pose;
- props that attach to sockets;
- garments that the engine simulates;
- a skeleton whose joints have names and limits.

Animation drives only the skeleton, and physics drives the cloth. Forge will build that same structure automatically.
Each step has competing providers, so they can be compared and the best kept:

```
brief / image / mesh
 1. Anatomy   E: generate it apart | F: take a fused mesh apart | T0: a generator that also outputs the rig (AniGen)
 2. Typing    Part Behaviour Sheet: T1 (trained anatomy model) proposes; geometry confirms; the 9B maps the user's words
 3. Joints    T1 named skeleton + weights | G: detected joints down to fingers | learned riggers (UniRig, SkinTokens, TailorRig)
 4. Motion    donor library | H: learned any-skeleton motion (UniMate now, our T2 later) | I: video prior fitted to the rig
 5. Physics   J: cloth, ropes, chains and jiggle, driven by the skeleton
 6. Measure   temporal metric suite + T3 learned critic + 9B verdict on the worst frames
 7. Direct    K: the 9B picks one typed edit; code applies it, re-measures and keeps the best
```

Trained models (T0–T3) are first-class providers, not a later research option. See
[Training our own models](#t-training-our-own-models-which-transformer-at-which-level). Every provider is scored on
the [fused-statue benchmark](#proof-set-and-order-of-work). That benchmark has exact ground truth.

#### Shared foundation (F1–F4), used by every method

**F1. The Part Behaviour Sheet.** These are the property values each part declares, as game engines declare them.
Extend `articulation.contracts.Part`; do not fork it. Add a `behaviour` discriminated union whose properties follow
established engine components: sockets, physics-asset capsules, cloth pin and stiffness settings, and spring bones.
Every number has pydantic bounds. The 9B selects a behaviour and a material preset, and it may scale a property only
within its bounds.

| Behaviour | Moved by | Key properties | Examples |
| --- | --- | --- | --- |
| `skin` | weighted bones | allowed influence joints, detail level, volume preservation | body, face |
| `rigid_held` | one socket on a hand | socket joint, grip point and axis, contact fingers, mass | sword, hammer, staff |
| `rigid_mounted` | one socket on a body joint | socket, offset, clearance | shield on the forearm, helmet, pauldron |
| `rigid_jointed` | its own hinge or slider | axis, limits, damping | visor, chest lid, jaw |
| `cloth` | simulation | pinned region and pin joints, stretch and bend stiffness, damping, density, collision set | cape, robe, banner, skirt |
| `rod` | simulation | anchor end, segment count, bend and twist stiffness, density | whip, rope, chain |
| `spring_chain` | simulated bone chain | stiffness, gravity, drag, collision radius | hair, tassels, ears, antennae |
| `jiggle` | damped spring on a parent joint | stiffness, damping, maximum offset | belly, pouches |
| `static` | nothing | — | base, scenery |

```yaml
# The warrior, as the sheet would record it
body:       {behaviour: skin, skeleton: humanoid, detail: L2}
sword:      {behaviour: rigid_held, socket: hand_r, grip: handle_center, material: steel, mass_kg: 1.4,
             contact_fingers: [thumb_r, index_r, middle_r, ring_r, pinky_r]}
cape:       {behaviour: cloth, pin: shoulder_band, pin_joints: [clavicle_l, clavicle_r, spine_03], material: wool,
             stretch: 0.01, bend: 0.15, damping: 0.05, collide: body_capsules}
belt_pouch: {behaviour: jiggle, parent: pelvis, stiffness: 0.6, damping: 0.4}
```

Geometry confirms the 9B's typing:

- a `cloth` part must be thin relative to its extent;
- a `rod` must be elongated;
- a rigid prop must be one component after separation;
- a pinned region must touch its pin joints.

When geometry disagrees, the row is **unknown**, never a pass. Material presets come from one table (steel, wood,
leather, wool, silk, chain, rope, hair) with densities, so masses and centres of mass follow. Candidate second
opinions for materials and object articulation are
[VoMP](https://arxiv.org/abs/2510.22975) (per-voxel Young's modulus, Poisson's ratio and density),
[PhysX-Anything](https://openaccess.thecvf.com/content/CVPR2026/html/Cao_PhysX-Anything_Simulation-Ready_Physical_3D_Assets_from_Single_Image_CVPR_2026_paper.html)
and [PhysX-Omni](https://arxiv.org/abs/2605.21572). The sheet is hash-bound and travels from D0 to D10. It ships
beside the GLB for engines that simulate at runtime.

**F2. Named skeletons at a requested level of detail.** Every joint carries a semantic name and a short description,
such as "left wing, second digit, tip". The 9B can then map a request to joints, and learned motion models can embed
the names. There are three levels:

- **L1:** coarse limbs.
- **L2:** game standard, with fingers.
- **L3:** fine detail: finger phalanges, toes, jaw, and tail and wing chains at a chosen resolution.

D0 sets the level from the request; "open three fingers" needs L2 hands. A geometry check refuses a level the mesh
cannot support: a fused mitten hand is reported, with a hand repair offered through E or F. Family templates cover
humanoid, quadruped, bird and dragon, serpent, arthropod and mechanical. In a dragon, each wing is an arm with long
digits and a membrane. Unknown families get a discovered graph.

**F3. Temporal metric suite: the mathematical representation.** Compute these on the exported, reimported clip, at
every frame and for each part. Summarise them as the worst frames per signal. Each signal applies only to behaviours
where it means something. Calibrate the thresholds per behaviour and family, on good controls and on deliberately
broken ones.

| Signal | Definition (frame t, part p) | Catches |
| --- | --- | --- |
| Rigidity residual | `min over R,T of RMS(R·X_p(0) + T − X_p(t)) / diag_p` (Kabsch) | a bending sword or warping shield |
| Socket drift | change of `T_socket(t)^-1 · T_prop(t)` from its bind value, in mm and degrees | the sword sliding in the hand |
| Behaviour stretch | per edge `ℓ_e(t)/ℓ_e(0)`: P99, and the length-weighted share outside that behaviour's band (skin wide near joints, cloth about 3%, rod about 1%) | cape sheets |
| Volume and area | local signed volume and triangle-area ratio around each joint | candy-wrapper wrists, collapsing shoulders |
| Penetration | depth and count of cloth and prop vertices inside the body's capsules or SDF | the cape through the legs, the blade through the thigh |
| Pin drift | distance of pinned cloth or rod vertices from their anchors | the cape sliding off |
| Contacts | foot skate (horizontal speed while in contact), ground penetration, contact timing against the program | ice-skating, sinking |
| Balance and flight | centre of mass against the support polygon in stance; root acceleration against gravity when airborne; lift against wing stroke | walks that would fall, floating jumps, a dragon rising without flapping |
| Joint limits | frames outside each joint's swing and twist bounds (family priors learned from data, H) | backwards knees |
| Smoothness | jerk energy `Σ‖d³q/dt³‖²`, spectral energy above a family cut-off, per-frame pops | jitter, popping |
| Self-intersection | intersecting triangle pairs between non-adjacent parts (BVH) | an arm through the torso |
| Motion amount | RMS excursion per joint group against the request's minimum and maximum | "it barely moved" (the UniRig and C rows) |
| Action predicates | written by the 9B from the request and computed by code. Walk: alternating contacts, stride against leg length, loop closure. Fly: stroke frequency in a band, symmetric wings, root lift. Attack: anticipation, strike, recovery, and a peak in weapon-tip speed | an "attack" that never strikes |
| Rest identity | maximum vertex and texture change at the bind pose | rigging that alters the asset |
| Learned critic | plausibility score from the critic in H | what the formulas miss |

Extend `articulation.deformation`, `rigidity` and `probes` and the edge-strain audit; do not build a parallel
package. Vectorise each signal per clip. The reference cost is the 1 December audit: 189 frames in 2.81 s.

**F4. The 9B in five narrow roles.** The rest of Forge's rules apply here too: measure first, use strict schemas,
compute verdicts in code. The 9B never overrules a number. The 9B's spatial grounding is its weakest skill. On
2 December it claimed the warrior concept had no head and no sword. So once T1 exists, T1 does the spatial work:
finding parts, typing them and naming joints. The 9B then maps the user's words onto T1's parts and judges
semantics. Typer and Labeller remain as fallbacks for families T1 does not cover, and geometry must still confirm
them.

- **Typer:** sees a part crop with a numbered overlay and the user's words for that part. It returns a behaviour and a
  material preset.
- **Labeller:** sees the numbered branches of a discovered skeleton and names each joint (Set-of-Mark style).
- **Motion compiler:** turns the request into a `MotionProgram`: phases with durations, effector goals, contacts,
  style words, and the action predicates F3 computes.
- **Judge:** sees the metric card, the worst frames and the matching rest frame. It answers semantic questions only,
  for example "is this a take-off?" or "which end is the handle, 1 or 2?".
- **Director:** picks one typed edit from K's catalogue. It cites the evidence and states the measurable change it
  expects.

#### The methods

**E. Generate it apart: animation-ready generation and assembly.** This is the main bet for generated assets: do not
rig the posed statue. Instead, start from the approved concept and use a local image-edit model in ComfyUI (Qwen-Image-Edit
or FLUX Kontext class) to produce:

- the same character in A-pose, with empty hands and no loose garments;
- each prop alone, in an orthographic view;
- each garment flat, or on an invisible form.

Hunyuan3D Studio uses the same A-pose standardisation step ([paper](https://arxiv.org/abs/2509.12815)). Each piece
then goes through TRELLIS.2.

Simple garments (cape, banner, loincloth, skirt panel) are rebuilt as procedural cloth panels. They take their width,
length and attachment line from measurements, and their texture is projected from the concept. Ropes and whips become
tubes along a fitted centreline. Fitted garments such as a mage's robe get auxiliary bone chains, as in
[TailorRig](https://arxiv.org/abs/2611.02902) (garment-aware skeleton chains; code and its Human-Mix dataset are
listed).

To place a prop, the 9B names the handle end. Code puts the grip centre on the hand socket, aligns the grip axis and
closes the fingers by IK until they touch. Identity between the original concept and the A-pose body is checked with
part crops judged per requirement, plus feature similarity on face and armour crops. If identity drifts, fall back to
F.

Each piece is painted by the D8 projection painter (N.2) from its own crop of the approved concept, so colours match
across pieces.

- *Fixes:* the bending sword, the tearing cape and the cutout holes, by construction. It also gives the riggers the
  pose they were trained on.
- *Risks:*
  - identity drift in the edit;
  - time: E adds an image edit and a 3D job per piece, against the target of under 3 minutes for a rigged humanoid
    with one clip. Measure it on the first proof, and skip pieces the request does not move.
- *Alternative to compare:* T0 (AniGen) generates shape, skeleton and skin in one pass from the same image. It is
  faster if it works. It does not separate props or type them.
- *First proof:* the frozen warrior as an A-pose body, a sword and a cape, then walk and attack. Render them in the
  layout of `comparison-attack-front.png`.

**F. Take it apart: decompose a fused mesh into typed parts.** This serves user-supplied meshes, and generated assets
when E drifts.

1. Render calibrated views.
2. Collect text-prompted 2D masks ("sword", "cape", "shield", "hair") from SAM 3 class models, and 3D part proposals
   from [P3-SAM](https://arxiv.org/abs/2509.06784) and [PartField](https://arxiv.org/abs/2504.11451).
3. Vote the masks onto faces, with visibility. Refine each boundary with a graph cut on geodesic and normal terms.
4. The Typer labels each part.
5. For each part, either:
   - **cut and complete:** fill the hidden surface behind a removed part (the palm under the grip, the back under the
     cape) with [X-Part](https://arxiv.org/abs/2509.08643) or a HoloPart-style completion; or
   - **lock in place:** use region-constrained binding. This is already prototyped: on 1 December, region binding kept
     the hand-marked blade's maximum edge ratio below 1.00005.

F automates the marks that the 1 December probe drew by hand. Steps 2–4 are what T1 replaces with one feed-forward
pass once it is trained. Keep them as the fallback, and as a second opinion when T1's confidence is low.

Two extra points:

- A completed surface (the palm, the back) has never been painted. It goes through the N.2 projection painter, with
  inpainting where no view saw it.
- Where a dense generated surface has thin bridges that tear under any skinning, deform a clean proxy instead. Use
  a quad remesh that preserves part boundaries, and transfer the deformation back to the master. Then verify that
  the transfer reproduces the rest pose.

- *First proof:* the same frozen warrior mesh, without regeneration, compared with E.

**G. Detect the anatomy: deterministic joints, down to fingers.** This is the detection route the owner described.
Render calibrated multi-view images and run per-family detectors:

- **Humans:** whole-body keypoints (133-point DWPose or RTMPose class).
- **Hands:** 3D hand models (HaMeR or WiLoR class, 21 joints per hand) for the finger chains.
- **Quadrupeds:** animal keypoint models (SuperAnimal or ViTPose++ class).
- **Anything else:** a curve skeleton of the mesh (mean-curvature-flow skeletonisation), whose branches the Labeller
  names.

Then build the skeleton:

1. Triangulate across views with confidence-weighted DLT and RANSAC.
2. Pull each joint inside the volume, towards the medial axis.
3. Fit the family template, with bone-length priors and only a weak symmetry prior.

Every joint gets a confidence and evidence IDs. Run the learned riggers (UniRig, SkinTokens, TailorRig) on the same
body, and choose per joint by agreement with the detections. Skin weights come from the best learned rigger,
restricted by F1 ownership.

Finger commands become joint targets. Take "open three fingers of the hand holding the hammer":

1. The compiler names three finger chains, and code extends them.
2. The `rigid_held` contact check decides whether the thumb and remaining finger still hold the hammer.
3. If they do not, Forge says so and offers two choices: keep a two-finger grip, or let the hammer drop under J.

- *First proof:* the hammer variant of the warrior, opening three fingers, with contact evidence.

**H. Learned motion for any skeleton.** The motion model works on the skeleton only, never on vertices. It receives
the named skeleton and the Behaviour Sheet from step 2 and moves bones. Props follow their sockets and cloth follows
J. That separation is what guarantees the sword cannot bend, whatever the model does.

- **H1. Use pretrained any-topology models now.** Feed them F2's named skeleton. Our solver then enforces F3's
  contacts, limits and sockets, and J adds secondary motion. Non-commercial checkpoints are for preview and
  research only, and lineage marks them that way. A commercial release needs our own T2. Candidates:
  - [UniMate](https://arxiv.org/abs/2609.05415) (SIGGRAPH Asia 2026) generates motion for arbitrary skeletons from
    a rigged asset and text. It is a flow-matching transformer, 8 blocks × 512 wide. It was trained on UniML3D:
    13,006 sequences across bipeds, quadrupeds, birds, marine animals, insects, serpents and rigid objects. Code is
    MIT; checkpoints are reported as CC BY-NC 4.0 (verify).
  - [AnyTop](https://arxiv.org/abs/2502.17327), trained on Truebones Zoo.
  - [SAMoR](https://arxiv.org/abs/2607.02148), with functional joint groups shared across species (check the code).
  - HY-Motion 1.0, for humanoids.
- **H2. Our own motion model (T2), trained as described below.** It is conditioned on the Behaviour Sheet as well
  as the skeleton and the text, and it is fine-tuned on rewards.
- **Why skeleton-level, not vertex-level.** Per-vertex animators such as
  [AnimateAnyMesh++](https://arxiv.org/abs/2604.26917) and [AnimaSpark](https://arxiv.org/abs/2606.10988) move
  every vertex. Unless they were told what is rigid, they would learn the bent sword all over again. Keep them as a
  comparison, not the main path.
- **First proof:** H1 UniMate on the E/F warrior (walk, attack), a dragon (take-off, bite) and a rat (run, attack).

**I. Borrow motion from video models: a video prior fitted to the typed rig.** This is for creatures and actions with
little motion data. Its main role is offline: it is a teacher that makes training data for T2. Generating a video
takes minutes and a single view leaves depth ambiguous, so in a live run I is a fallback, used when H has no
confident answer. Offline it can run unattended:

- generate many dragon take-offs, crab scuttles or tail swipes;
- fit each one to rigs from the training set;
- keep only the fits that pass F3 and T3;
- add them to T2's data, with the video model's licence in their lineage.

The fitting procedure is the same in both roles:

1. Render the assembled, textured asset.
2. Animate it with a local image-to-video model, for example "the dragon beats its wings and takes off, side view,
   fixed camera".
3. Track points on joints we can already project (CoTracker-class tracker).
4. Fit **only the rig's joint angles and root**. Minimise reprojection error plus F3 regularisers through
   differentiable skinning, with props kept rigid and cloth left to J.

Several views, or a second generated view, reduce depth ambiguity. A single view gives a lower-confidence hypothesis.
Precedents:

- [AnimaX](https://arxiv.org/abs/2506.19851);
- [Puppeteer](https://arxiv.org/abs/2508.10898);
- [MoCapAnything](https://arxiv.org/abs/2512.10881) (monocular video to arbitrary skeletons, CVPR 2026);
- NVIDIA's [JCA](https://arxiv.org/abs/2610.28632), which co-generates video and rig motion. No verified code yet.

I replaces Method D.

- *First proof:* the dragon's take-off, compared with H1. Then ten offline teacher clips, to measure how many
  survive F3 and T3.

**J. Physics for secondary motion: cloth, ropes, chains, jiggle.** This is not a motion source. It is a mandatory
layer after H, I or library motion.

- Spring chains (hair, tassels, ears) run in a small deterministic solver.
- Capes, robes, whips and chains use XPBD cloth and rods. They collide with capsules fitted to the skeleton and are
  pinned as F1 declares.

Implement it first in NumPy or Warp. Compare it with [Newton](https://newton-physics.github.io/newton/guide/overview.html):
open source, from NVIDIA, Google DeepMind and Disney Research, with XPBD and VBD solvers for cloth and cables, and
differentiable. On export, bake the simulated cloth into bone chains fitted by least squares (skinning decomposition),
so the GLB plays in any engine. Ship the Behaviour Sheet for engines that simulate at runtime. Physics-based control
of the whole character (RL on a morphology-agnostic policy) stays research until H is done.

- *First proof:* the warrior's cape in the walk and the attack, plus a whip strike.

**K. The director loop: the 9B as optimizer across all methods.** K wraps E–J. Each attempt runs:

1. Compile.
2. Build or fit.
3. Measure (F3 and the critic).
4. The Judge reviews the worst frames.
5. The Director picks one typed edit.
6. Code validates and applies it, re-measures, and keeps the best result.

Two ineffective edits on the same cause escalate. Each typed operation has bounds and a reader:

- `set_behaviour`;
- `set_property`, within bounds;
- `move_joint`, citing detections;
- `add_chain`, for a region and bone count;
- `set_contact`, for an effector and interval;
- `scale_amplitude`, for a joint group, 0.5–1.5;
- `shift_phase`;
- `switch_motion_source`: library, H or I;
- `switch_anatomy_source`: E, F, T0 or T1;
- `regenerate_part`, through E;
- `resegment`, through F.

The Director cannot relax a limit or a hard check. Precedents for agent loops on articulation are
[ArtiMo](https://arxiv.org/abs/2608.20699) (URDF plus VLM self-correction) and
[3AGameFactory-Motion](https://arxiv.org/abs/2611.30013).

#### T. Training our own models: which transformer, at which level

**Why training was a non-goal, and what changes.** Before 2 December the plan listed "training a foundation model"
as a non-goal. That holds for pretraining an image-to-3D generator. TRELLIS.2 has 4 B parameters and was trained on a
large asset corpus on a GPU cluster, and one RTX 5090 cannot compete with that. As a blanket rule it was wrong. The
models Forge actually lacks are small enough to train here, because their data are skeletons, point clouds and
labels, not images.

The rule now: do not pretrain a generator from scratch. Do train or fine-tune task models, and do train new heads on
a frozen generator.

**Where a transformer can sit, and the recommendation.**

| Level | Input → output | Exists today | Trainable on one 5090? | Recommendation |
| --- | --- | --- | --- | --- |
| **T0. Generator with rig** | image → mesh, paint, skeleton, skin, plus our part and behaviour field | [AniGen](https://arxiv.org/abs/2604.08746) (SIGGRAPH 2026, built on TRELLIS, [public code](https://github.com/VAST-AI-Research/AniGen); shape, skeleton and skin); [Rigel3D](https://arxiv.org/abs/2605.13129) (NeurIPS 2026, code pending); PhysX-Anything for articulated objects | Not from scratch. Yes as new decoder heads on its frozen structured latent, with LoRA if needed | Use AniGen as a provider now. Fine-tune heads **third**, once T1's data exists. It is the fastest end state (one pass), but it is tied to one generator family and cannot take a user's mesh. |
| **T1. Anatomy model** | any mesh → parts, behaviour, material, named skeleton, skin weights | Pieces exist: UniRig, SkinTokens (MIT), TailorRig (garment chains), PartField, P3-SAM. None predicts behaviour. | Yes: fine-tune from a rigger's weights | **Train first.** That is where the 2 December failures are. It works on every generator's output and on users' meshes, and it takes over the 9B's weakest job. |
| **T2. Motion model** | named skeleton, Behaviour Sheet and text → root, joint rotations, contacts | UniMate (MIT code, non-commercial checkpoints), AnyTop, SAMoR | Yes, from scratch, at UniMate scale | **Train second.** This gives weights we can release commercially, plus conditioning on props and masses. |
| **T3. Critic** | clip and per-part trajectories → plausibility per part and frame | MotionCritic (human SMPL only) | Yes, in hours | Train with T2, from the same data. |
| T4. Vertex animator | mesh and text → per-vertex trajectories | AnimateAnyMesh++, AnimaSpark | Fine-tuning is possible | Do not train. Keep as a comparison only: it breaks rigidity and produces no game rig. |
| 9B adapter | images and a question → structured answer | `qwen3.5:9b` | QLoRA on a 9B fits | Optional, after calibration labels exist, and only for the semantic questions the 9B keeps. |

**Painting.** The concept's pixels are the colour source (N.2). The projection painter is more faithful than a
generator's own texture, as the cork and stripe cases showed. A generator that paints (T0) fills unseen sides; it
does not replace projection.

**T1 design: the anatomy model.**

- **Input:** 32–64 K surface samples with normals. Each sample also carries image features lifted from 8–12 rendered
  views by a frozen DINO-class encoder, as PartField and VoMP do. The brief's text embedding is optional.
- **Backbone:** the point encoder of a pretrained rigger (SkinTokens or UniRig, both MIT), fine-tuned, not pretrained.
- **Heads:**
  1. a part-embedding field, clustered into part instances (PartField-style contrastive training);
  2. behaviour class and material per point;
  3. the skeleton as autoregressive joint tokens, each with a semantic name and a joint type (UniRig-style);
  4. skin weights by point–joint attention, masked by behaviour: a rigid part goes one-hot to its socket, and cloth
     goes to its chain or to J.
- **Output:** the Behaviour Sheet and an `ArticulationSpec`, with a confidence per part and per joint. It plugs into
  F1, F2 and K unchanged.

**Labels come free from rigged, animated assets.** Nothing is labelled by hand:

- **Part instances:** mesh components, material groups and weight clusters.
- **Behaviour,** read from the asset's own animations:
  - a component that follows one bone, with a Kabsch residual that stays at zero, is rigid: held if that bone is a
    hand, mounted otherwise;
  - weights blended across a joint mean skin;
  - bone chains outside the main skeleton (cape, skirt, hair and tail-cloth chains) mean cloth or a spring chain;
  - long, thin chains mean a rod.
- **Joint names:** bone names, normalised to F2's vocabulary by the 9B as a text-only task, which it does well.
  Check them against the hierarchy.
- **Materials:** material names and textures, mapped to the preset table by the 9B as text, with VoMP as a second
  opinion.

**The fusion augmentation: the key trick.** Clean game assets have a separate sword and cape; generated assets are
fused statues. Close the gap during training:

1. Voxel-remesh each training asset into one watertight surface at the generator's resolution. Sometimes pose the
   props and the cape against the body first.
2. Transfer the labels to the fused surface by nearest point.
3. Re-render a subset and rebuild it with TRELLIS.2, to get the real artefacts: holes, welds and noise.

T1 then learns to find a sword inside a statue, which is exactly the warrior's failure.

**T2 design: the motion model.** A skeleton-agnostic flow-matching transformer in UniMate's style, with graph-aware
attention and a spectral position embedding from the joint graph. It is conditioned on:

- the text;
- the named skeleton: name embeddings, rest offsets and graph distances;
- the Behaviour Sheet: which joints carry rigid props, and the part masses;
- optionally, the compiler's phases and contacts.

It outputs a root trajectory, joint rotations and contact labels. Size it to the data, not to the GPU. UniMate is
8 blocks × 512 wide, a few tens of millions of parameters, trained on 13 K sequences. Grow only as the data grows.

After supervised training, fine-tune on rewards, GRPO-style: F3, T3 and the Judge's semantic verdict.
[SkelGen4D](https://arxiv.org/abs/2607.08246) uses such a Motion-GRPO step. This is where the 9B's judgement becomes
a training signal instead of a per-run retry.

**T3 design: the critic.** A small transformer over per-part trajectories and per-frame F3 features. Positives are the
dataset's own clips. Negatives are automatic corruptions of them:

- proximity-weighted props (bending);
- cloth skinned to the legs (tearing);
- foot skate and jitter;
- joint-limit violations;
- crushed amplitude, time reversal and frozen limbs.

[MotionCritic](https://arxiv.org/abs/2407.02272) showed that a learned critic tracks human judgement better than
formula metrics.

**T0 design: generator heads.** AniGen already decodes shape, skeleton and skin from a TRELLIS-style structured
latent. Add decoder heads for part, behaviour and material on that frozen latent, with LoRA only if needed. Train
them on the same assets as T1, rendered to images for conditioning. Do this after T1, because T1's labels and
benchmark are its training data and its yardstick.

**One data pipeline serves every model.** (Design note from 2 December. The executable version, with exact sources, rules and
contracts, is `docs/data-curation-plan.md`.)

1. **Crawl,** keeping a licence row for every asset:
   - [Articulation-XL2.0](https://huggingface.co/datasets/Seed3D/Articulation-XL2.0): 48 K+, CC BY 4.0;
   - [Anymate](https://github.com/yfde/Anymate): about 230 K rigged assets from Objaverse-XL, licensed per asset;
   - TailorRig's Human-Mix: 38 K humanoids with garments (check its terms);
   - [UniML3D](https://huggingface.co/datasets/Linzhan/UniML3D): 13 K motion sequences;
   - Truebones Zoo: licence unclear, so research use only until checked;
   - animated CC0 and CC-BY models from Objaverse-XL, Sketchfab and CC0 creature packs, plus CMU mocap;
   - research-only sets (AMASS, DeformingThings4D), which go only into research weights.

   Take nothing whose terms forbid ML training, such as game rips or services that forbid it.
2. **Convert** in headless Blender to one record per asset: mesh, components, materials, skeleton, weights, clips,
   eight renders, licence and hashes.
3. **Label and caption:** auto-label as above, caption each clip with the 9B from rendered frames, and apply the
   fusion augmentation.
4. **Shard,** holding out whole assets and whole families for the benchmark.

Record the most restrictive training licence in each trained model's qualification record
(`resources/qualifications/`), so lineage and `export_policy` treat it like any third-party model. The PC's Ethernet
negotiated 100 Mbps on 2 December, which allows about 1 TB a day. Start with subsets, and check the link first.

**Where and when training runs.** On the 5090 under WSL2, the Linux stack the geometry workers already use. Run it as
an unattended queue that pauses while the owner games, with hourly checkpoints and Windows sleep disabled. These
estimates are to be measured, not promised:

| Model | Estimated GPU time |
| --- | --- |
| T1 fine-tune | 2–4 days |
| T2 at UniMate scale | 1–2 days per run |
| T3 | hours |
| T0 heads | 2–5 days |

Each trained model ships as a worker, with its weights' hash and licence in lineage. It competes with the untrained
providers on the same benchmark.

**The flywheel, later.** Assets Forge delivers that pass F3, T3 and a person's acceptance become training data. They
are flagged as Forge-made, so evaluation never uses them.

#### First usable T2 milestone: humanoid walk and idle

Deliver a reusable `WalkForward` loop and a stationary `Idle` loop on the frozen warrior rig. Keep `WalkInPlace`
as a separate candidate for engine-driven movement. Use the existing rig, skin and equipment bindings so the test
isolates motion. Deliver an editable Blender file with both named
actions, one skinned GLB per action, and a short side-by-side preview on the textured character. The decision is
which provider should supply these clips and whether T2 is ready to expand.

**Starting evidence, 3 December.** The 31M-parameter model’s 300-step smoke run produced near-random motion.
With the corrected warmup and a batch of eight, a 64-step pilot reported 10.6 GiB peak PyTorch allocation. On four
fixed held-out examples, prediction error went from 2.00 to 1.11. The two prompts still produced nearly identical
motion. The owner recognized and liked the gait in the later 60K-step preview. Preserve it as the visual baseline.
The three forward-walk samples travelled 0.3–1.5% of rig height over two seconds. Score stride and travel separately.

**Research, 3 December.** [UniMate](https://arxiv.org/html/2609.05415) labels in-place motions explicitly and
normalizes root and non-root features separately. Its appendix measures foot slide before and after IK foot locking.
[Human Motion Diffusion Model](https://arxiv.org/abs/2209.14916) uses position, velocity and contact supervision on
predicted motion. For Forge, establish forward travel with paired examples and a fixed benchmark first. Compare
normalization and loss changes one at a time. Save raw and corrected animations so the same checks distinguish
what the model learned from what the runtime fixed.

**Procedural results, 3 December.** The 2,500-step diagnostic used 240 clips across 20 first-party fixture rigs,
with a separate root-position loss weighted at 0.35. Peak training allocation was 3.1 GiB. The final checkpoint
passed the basic idle check and failed the forward and in-place gait checks across all three seeds on the warrior
and the held-out fixture. On a training example, the model recovered about 0.56 rig heights of forward travel from
a noisy input that still contained the example's motion. From pure noise it recovered less than 0.01, even when
varying sampler steps, guidance and EMA versus live weights. This points to generation from noise as the next
thing to test. Run a matched diagnostic with half of training timesteps drawn uniformly along the flow, motivated
by UniMate's uniform timestep training. Keep the dataset, root loss, initialization and exam fixed.

With half uniform timesteps, the held-out fixture passed the basic forward-walk check on 3/3 seeds and the
in-place walk on 2/3. On the warrior, two forward samples travelled 0.77 rig heights, but only one had sufficient
lift in both ankles. The third barely travelled. The in-place walk also passed 1/3, and idle passed 3/3. The
first candidate's near-floor ankles still skate, so retain the 60K walk as the gait reference and use the new
side-by-side as evidence of forward travel. At the same budget, fully uniform timesteps gave 3/3 basic passes on
each of forward walk, in-place walk and idle on the warrior. The forward samples travelled 0.60–0.73 rig heights
over two seconds. The held-out fixture passed 3/3 forward, 2/3 in-place and 3/3 idle. Near-floor ankle speed on
the warrior's forward walk was still 0.45–0.54 rig heights/s at the 95th percentile. Use fully uniform timesteps
for the reviewed-data comparison and qualify foot contacts and loop seams before export. The comparison video
and per-seed measurements are in `t2mf-native/train/t2-locomotion-uniform-pilot-20261203/`.

1. **Freeze the references and evaluation.** Reopen the existing donor walk and idle exports and verify they play
   cleanly on the warrior. Keep the warrior and a second qualified humanoid from the proof set out of training.
   Use three fixed sampling seeds for both prompts, with the same camera and post-processing for T2 and the donor
   reference. Include the H1 comparison when it can drive the same rig. Keep raw and corrected clips for review.
2. **Build a targeted locomotion cache** with dataset D1 of `docs/data-curation-plan.md`, then "T2 locomotion training run" below. Use reviewed sources and separate forward walk, in-place walk and idle
   by both caption and measured travel. Balance the actions and prefer examples of each on the same rig, so the
   skeleton cannot substitute for the prompt. Rebase horizontal root positions to the start of each window. Keep each
   original take, its variants and related rigs in the same split. Hold out complete rigs for the transfer test and
   compute normalization on training data only. Record clip counts, source hashes and usage rights in the manifest.
   The 3 December 467-clip candidate has 252 clips shorter than 60 frames and zero rigs with all three labels after
   a caption and root-travel screen. Rebuild the candidate before using it for this comparison. Only repeat a short
   walk cycle after checking its seam and carrying the forward trajectory across repeats.
3. **Run the procedural diagnostic.** Train a fresh 31M model on first-party procedural fixtures with equal counts
   of forward walks, in-place walks and idles. Reserve a whole fixture rig and keep the production warrior out of
   training. Compare early and final checkpoints across three seeds for signed forward travel, lateral drift and
   ankle lift. Confirm the model can learn all three actions on the fixtures before scaling.
4. **Train the first candidate on reviewed motion.** Use the 31M model (width 384, eight layers, six heads) for 5,000 steps with
   60-frame windows, batch 8, BF16, base learning rate `0.0002`, and 250 warmup steps followed by cosine decay.
   Use `--uniform-timestep-fraction 1`, with `--root-loss-weight 0.35` for the pilot recipe. Save every 500 steps
   and log every 50. Measure time and peak memory on the curated cache. Inspect the first two checkpoints against
   the fixed tests. If the prompts still yield the same motion and the clips show no useful
   progress, pause and verify that a small set of paired walk and idle examples can be learned before spending more
   GPU time. Record the exact checkpoint used for each preview and retain the best one by motion quality.
5. **Qualify the animation and export.** Watch each clip for three loops at normal speed. Both walks need alternating
   foot plants and a clean cycle boundary. `WalkForward` also needs coherent forward root motion. Idle needs stable root placement and planted
   feet with no visible jitter. Check foot slide, floor penetration and equipment attachment against the accepted donor
   clips. Reimport both GLBs in Blender and verify the skin, named animations and playback match the previews.
   Record passes across all seeds. Use T2 for an action only if at least two of the three warrior samples pass those
   checks and a reviewer can identify the action without seeing the prompt. Repeat on a second qualified rig before
   the size ladder. Compare the same prompts, seeds and GPU time at every size.
   If it falls short, deliver the qualified donor clip for that action and record the failure that blocks T2.

Use the mixed-source checkpoints for research previews under their recorded lineage. For release, use clips or
weights cleared for the intended use. Add running, other skeleton families and equipment-aware training after this
milestone gives an editable result and a comparison that explains where T2 helps.

#### T2 locomotion data (3 December)

The data for the next real-motion T2 run is dataset D1 in `docs/data-curation-plan.md` (section 7). It covers
humanoid `walk_forward`, `walk_in_place` and `idle` from CMU mocap, ACCAD and rights-checked UniML3D Objaverse
clips, and excludes Mixamo and Truebones. The data-preparation AI follows that document up to `ready_for_training`.
Training starts only when the owner asks, with the next section.

#### T2 locomotion training run (after curation, when the owner asks)

This is a separate step from data curation, and it starts only on the owner's word. It consumes dataset D1 in the
data contract of `docs/data-curation-plan.md` (sections 5 and 7).

**Status, 3 December evening: the three trainer gaps are closed** (`resources/training/forge_motion/`). The run
is one command: M1 in the "Training roadmap" below.

- **Gap 1, the cache pulled disallowed sources.**
  - `cache-manifest` (`manifest.build_cache_from_manifest`) reads only a `ready_for_training` dataset.
  - It refuses Mixamo, Truebones, unregistered or excluded sources, and unresolved rights.
  - It checks every file hash and records the manifest and splits hashes and the cache's own licence.
  - The generic `cache` command now requires `--datasets`, refuses Mixamo and Truebones, and says it builds a
    research cache.
- **Gap 2, the split was ignored.** `compute_stats`, `WindowDataset` and validation use the dataset's own
  `split`, and statistics come from train windows only. The trainer refuses other caches with
  `--require-manifest-split`.
- **Gap 3, the windows were wrong.**
  - Windows are exact: no sub-window and no padding.
  - Captions are the canonical one, or an approved paraphrase half the time in training.
  - `meta.json` records the cache's licence.

Tests: `tests/test_motion_manifest_cache.py`.

#### How the methods compare

| Method | Solves | Training | Extra cost per asset | Main risk |
| --- | --- | --- | --- | --- |
| E. Generate apart | fused props and garments; gives riggers the pose they expect | none | one image edit and one 3D job per piece | identity drift in the edit |
| F. Take apart | fused meshes from users | none | segmentation and completion | boundary errors, hidden surfaces |
| G. Detect anatomy | joint placement, fingers, unknown families | none | detectors only | stylised anatomy, hidden joints |
| H. Learned motion | actions for any skeleton | H1 none; H2 is T2 | seconds at inference | data licences, style |
| I. Video prior | actions with no data, such as dragon flight; teacher data for T2 | none | one video generation and a fit (offline as teacher) | depth ambiguity, video artefacts |
| J. Physics | cloth, ropes, hair | none | seconds | stability, collisions |
| K. Director | choosing and repairing | none (T2 uses its reward later) | 9B calls | false approvals until calibrated |
| T0. Generator with rig | one-pass shape, skeleton and skin | provider now; heads later | one generation | tied to one generator; no user meshes |
| T1. Anatomy model | parts, behaviour, joints and weights on any mesh, in seconds | yes (fine-tune) | seconds | data coverage of rare families |
| T2. Motion model | motion for any skeleton, conditioned on props and masses; commercial weights | yes | seconds | data volume per family |
| T3. Critic | plausibility the formulas miss | yes | milliseconds | learning the corruptions instead of plausibility |

#### Proof set and order of work

**Proof set.** Five frozen assets:

- the 2 December warrior, with sword and cape: walk, attack;
- a mage, with staff and robe: walk, cast;
- a dragon, with wings and tail: take-off and flight, bite;
- a rat: run, attack;
- the warrior with a hammer (open three fingers), plus a whip variant (strike).

Verify each method once on the cases it applies to. Use the same renders as the 2 December figures, plus the F3
numbers, the critic's score once it exists, and a blind visual label.

**The fused-statue benchmark: exact ground truth, no labelling.** Blind labels are subjective, and F3's thresholds are
not calibrated yet. The benchmark fixes both:

1. Take held-out, professionally rigged and animated CC0 or CC-BY assets: humanoids with swords, shields, capes and
   hair; dragons; quadrupeds; one mechanical object.
2. Fuse each one into a single watertight statue, with the same fusion augmentation T1 trains on.
3. Run every anatomy and joint provider on the statue: E (from a render), F, G, T0 and T1.
4. Compare with the original asset:
   - part IoU and behaviour accuracy;
   - joint position error;
   - skin-weight error on matched surface points;
   - most important: drive the recovered rig with the asset's **own** clip, and measure surface error and F3 against
     the ground-truth animated mesh.

The original clips also calibrate F3. Their values are the "good" band, and T3's corruptions of them are the "bad"
band.

The benchmark and the five-asset proof set are the only comparisons this plan needs. Together they serve one named
decision: which provider becomes the default at each step (anatomy, joints, motion), for each family.

**Phase 1: make the warrior look right, and start the data.**

- F1, F3, J's spring chains and cloth, and E for the warrior, with the existing donor clips on the A-pose body.
- AniGen (T0) on the same concept, as the one-pass comparison.
- In parallel, on the CPU and the network: the crawler, the Blender converter, auto-labels and the first
  fused-statue benchmark. Training needs that lead time.

*Exit:*

- the sword's rigidity residual and socket drift stay at noise level in every frame;
- the cape stays pinned, with no body penetration beyond tolerance;
- a blind label reads the walk as a walk and the attack as an attack;
- the benchmark runs on at least twenty held-out assets.

**Phase 2: any family, and the first trained model.**

- F; G (hands, plus the curve skeleton and the Labeller); H1 (UniMate, AnyTop, HY-Motion); I for the dragon; and K's
  first operations.
- Train T1 and score it on the benchmark against E, F, G and T0.

*Exit:*

- the dragon's take-off and the rat's attack pass F3 and a blind label;
- "open three fingers" moves exactly the named fingers and reports what happens to the grip;
- T1 matches or beats F and G on the benchmark, at a fraction of their time.

**Phase 3: train motion and the critic.** T3 and T2, then T2's reward fine-tune, with I generating teacher clips for
thin families. Qualify [humanoid walk and idle](#first-usable-t2-milestone-humanoid-walk-and-idle) before expanding
T2 to more actions and rigs. T0's heads come last. Training runs unattended on the 5090 while the owner is not using it.

*Exit:*

- on held-out clips, T3 agrees with blind labels and with the benchmark's ground truth better than F3 alone;
- T2 beats H1 on held-out families, with weights whose lineage allows commercial release.

**Phase 4: Studio.** Wire E–K and the trained models into D2–D7 behind the autonomy gates, as *Prepare asset →
Parts and materials → Find joints → Choose motion → Check movement → Export*. The Behaviour Sheet is an editable
table.

**Retired or reframed.**

- **A (UniRig):** one joint and weight provider inside G.
- **B (PartCrafter):** dropped for now; blocked on quality.
- **C's bounded search:** stays as the solver for mechanical objects and for F3-constrained clean-up of H and I output.
- **D:** replaced by I.
- **The donor clips:** remain the humanoid library.

**Second review, 2 December: what changed, and why.**

1. **Training is a method, not a non-goal.** The old non-goal was kept too broad. Only pretraining a generator from
   scratch is ruled out, and that is for compute reasons. T0–T3 are planned providers.
2. **Ground truth was missing.** The first version leaned on blind labels and uncalibrated F3 thresholds. The
   fused-statue benchmark gives exact errors and calibrates F3 from real clips.
3. **Too much spatial work sat on the 9B,** whose grounding failed on 2 December. T1 takes over parts, types and joint
   names. The 9B keeps word mapping and semantic judgement.
4. **The motion model's size was wrong.** 50–300 M parameters on about 13 K sequences would overfit. T2 starts at
   UniMate scale and grows with the data.
5. **I was misplaced as a per-run method.** It is slow and ambiguous per run, but valuable as an offline teacher for
   T2's thin families.
6. **Gaps that were missing:**
   - paint for surfaces revealed by separation or completion;
   - a deformation proxy for meshes with thin bridges;
   - E's time against the 3-minute target;
   - AniGen as an available one-pass comparison;
   - the licence path from non-commercial checkpoints to our own commercial weights.
7. **Order.** Data preparation starts in Phase 1, because training needs the lead time. T1 is trained before T2,
   because anatomy, not motion, is what broke the warrior.

#### Implementation status, 3 December

The owner asked for everything to be implemented, then to stop using the GPU. All code below runs on the CPU except
the model training and the GPU-sized providers, which are built but were not run beyond smoke tests. Local data is in
`t2mf-native/any-motion-20261202/` (renders, GLBs, reports) and `t2mf-native/data/` (downloads, licences recorded in
each `FORGE_SOURCE.json`).

**Built, in `src/text2model_forge/articulation/`:**

| Plan item | Module | What it does |
| --- | --- | --- |
| F1 Behaviour Sheet | `behaviour.py`, `contracts.py` | Nine typed behaviours with bounded properties and material presets. `Part.behaviour` replaces free-form part kinds. Geometry confirms a part or marks it unknown, checking cloth thinness, rod slenderness, a rigid part's single piece, the grip on the hand's surface and the pin on the body's surface. |
| F2 Named skeletons | `skeletons.py`, `blend_import.py` | Templates at L1–L3 for humanoid, quadruped, dragon, bird, serpent, arthropod and mechanical. Rig-name normalisation covers Mixamo, Unreal, Rigify, Unity, CMU and joint-named rigs. `required_level` reads the request's words. `finger_support` counts separable fingers. |
| F3 Temporal metrics | `metrics.py`, `predicates.py`, `capsules.py` | Every signal in the F3 table, per frame and per part, with thresholds that stay hypotheses until `calibrate` fits them. Action predicates: gait, flight, strike, reach, fingers, jaw, fall, moves, still, loop. |
| F4 9B roles | `roles.py` | Motion compiler (the 9B classifies; code writes predicates on real joint IDs), Typer, Labeller, Judge and Director, all with strict schemas and rule fallbacks. |
| J Physics | `physics.py`, `bake.py`, `export.py` | Small-step XPBD cloth and rods with edge-coloured Gauss–Seidel, long-range tethers, skin-following pins and rest-aware capsule collision. Spring chains and jiggle. Cloth is baked to bones for any engine. |
| K Director | `director.py`, `ik.py` | Fifteen typed operations, keep-best, escalation after two ineffective edits, and hard checks the proposer cannot reach. IK covers hinge-limited foot planting, two-bone reach and finger curls. |
| G Detect anatomy | `joint_fit.py`, `detection.py`, `voxel_binding.py` | Joint centring with consensus global-offset correction. DLT+RANSAC triangulation with whole-body and hand keypoint maps. A Reeb-graph curve skeleton with component bridging. Geodesic voxel binding (Dionne & de Lasa 2013). |
| F Take apart | `segmentation.py` | Multi-view mask voting with visibility, then Potts smoothing over face adjacency. |
| E Generate apart | `assembly.py` | Qwen-Image-Edit-2511 requests for an A-pose body, isolated props and flat garments. Procedural cloth panels, prop placement on sockets, grip closing and part merging. |
| I Video prior | `video_fit.py` | Levenberg–Marquardt fit of rig rotations to 2D tracks from one or more views, with temporal and rest priors. |
| Retargeting | `retarget.py` | Semantic, rest-pose-aligned retargeting (T-pose to A-pose is exact). |
| Runner and CLI | `typed_run.py`, `cli.py` | A config-driven typed run: baseline, typed and director variants, metrics, renders and figures. `forge-amms typed-run`, `voxel-weights`, `centre-joints`, `retarget`, `compile`. |

**Built, in `src/text2model_forge/learn/` and `resources/`:** a source registry with the most-restrictive licence for
any weights (`sources.py`). UniML3D and Articulation-XL2.0 readers, with a data-only unpickler for downloaded pickles
(`records.py`, `anatomy_data.py`). Behaviour auto-labels from animation (`autolabel.py`). T3 corruptions
(`corruptions.py`). The fused-statue benchmark (`benchmark.py`, `statue.py`, `adapters/articulation_fuse.py`). The
T1/T2/T3 PyTorch models and trainer, with token-budget batching and a free-GPU-memory guard
(`resources/training/forge_motion`). Blender adapters for rig export, import and GLB export with a reimport check
(`articulation_blend_export.py`, `articulation_export_glb.py`, `articulation_render_frames.py`). Provider adapters
for UniMate, HY-Motion and AniGen.

**Measured on the frozen warrior (2–3 December, CPU):**

- **Rig defect found.** The 1 December rig sat about 0.09–0.12 body heights in front of the body: its joints were
  placed in the bounding box, which the sword and cape widen. Joint centring brought 17 of 21 bones inside the
  volume. It is the cause behind much of the earlier deformation.
- **Sword and cape.** Typed binding keeps the sword exactly rigid in every frame of every clip: rigidity residual
  0, socket drift 0. The untyped rig gave 0.17–0.33. On the walk, cape stretch outside the cloth band fell from 21%
  to 0.2%, against the 2 December rig with untyped weights. Figures:
  `any-motion-20261202/phase1-figures/{walk_left,attack_back,attack_front}.png`.
- **F3 scores** (lower is better). Each row reads 2 December rig → typed → typed with the director:

  | Clip | 2 December rig | Typed | Typed with director |
  | --- | ---: | ---: | ---: |
  | Walk | 192 | 12.9 | 3.6 |
  | Attack | 306 | 36.9 | 26.1 |

  The donor clips' own defects remain: foot skate, joint-limit excess, and a missing wind-up in the attack.
- **UniMate on our rig.** A text-generated attack scored 3.5 (2.9 after the director) and satisfied the strike
  predicate; the donor attack did not. The UniMate walk satisfied the gait predicate; the donor walk did not. Both
  ran on the CPU, and our conversion matches UniMate's own FK to 9e-16. Research lineage only (CC BY-NC
  checkpoint).
- **Exports.** Walk, attack, idle and death export as GLBs with 33 bones (21 body and 12 baked cape bones). Each
  reimports within 0.09% of height. Files: `any-motion-20261202/glb/`.
- **Fused-statue benchmark.** On the welded warrior statue, both untyped rigs recall neither the sword nor the cape
  (recall 0, part IoU 0.33). Proximity weights give a motion error of 0.020 heights against the typed truth, and
  voxel weights 0.016.

**Not run (no GPU, by the owner's instruction on 3 December):**

- T1, T2 and T3 training. Only a 300-step T2 smoke test ran. It took 130 minutes beside the Strata server, which held
  29 GB; the trainer now waits for free memory instead.
- HY-Motion generation (about 26 GB). The SMPL-H conversion matches SMPL FK to 1e-16.
- AniGen. Its weights (about 22 GB) are not downloaded, and its setup script is written but not run.
- Image edits for E, video generation and tracking for I, and the 2D segmenters for F.

**Earlier proof-of-concept runs are retired** (owner, 5 December). The 3 December T1, T2 and T3 runs and the caches and candidate sets they used are not starting points, baselines or evidence, and nothing derived from them ships. Training restarts from rights-checked datasets: D1.1 onward (`docs/data-curation-plan.md`).

The warrior's sword mask was found to cover only the blade, so the guard and grip bent at the hand. The whole
sword is now rigid (`any-motion-20261202/sword_full_mask.py`), and every clip shows zero rigidity residual.

#### Training programme for T1–T3: data, guardrails, stages and checks (3 December)

The owner's direction, 3 December:

- train each model for a day or more of GPU time, in pausable windows rather than continuously;
- never let training spill into shared memory, RAM or the CPU;
- after the proof of concept, widen the data with more online sources, made uniform and curated by the
  data-preparation AI (itself a Qwen model, so it needs no second local model);
- show the owner random samples of every source to accept or reject;
- check progress at checkpoints;
- end with models better and larger than UniMate.

The software packaging plan follows once this programme is accepted.

**What the proof of concept must show first (today).** These are the gates for spending more GPU time:

- T2 gives distinct, believable walk, strike and jump on the warrior's skeleton, shown as GIFs.
- T1 finds the sword on the fused warrior statue, with recall above 50%.
- If T2 fails, prove first that it can learn walk against idle on a small set (plan above, "First usable T2
  milestone").
- If T1 fails, build the fusion augmentation before any longer run.

**What the retired runs taught, kept as requirements.** T1 needs fused props and capes in its data (D4 Source
B): without them it calls a fused statue rigid. Cache normalization uses training skeletons only. The trainer
has temperature, shared-memory, disk, RAM and throughput pause checks plus keep-awake; the guardrails below say
what is still to verify.

**Targets against UniMate.** UniMate v3 has a 74.1M-parameter denoiser trained 150 K steps on UniML3D: 13,769 clips
on 7,430 skeletons, 60 frames (2 s) per sample, frozen flan-t5-base text
([paper](https://arxiv.org/abs/2609.05415), [checkpoints](https://huggingface.co/dung1234f/UniMate)).

| | UniMate v3 | Forge T2 target |
| --- | --- | --- |
| Denoiser size | 74M | Qualify the 31M model on locomotion first. Promote 120M or 300M only if the scaling ladder shows a visible gain on the same exam. |
| Data | 13.8 K clips, 7.4 K skeletons | ≥ 100 K clips and ≥ 20 K skeletons (research). ≥ 30 K commercially usable clips. |
| Clip length | 2 s | 4 s in pretraining, 8–10 s in fine-tuning, plus loops and continuation. |
| Conditioning | text, skeleton | text, skeleton, Behaviour Sheet (props, masses, rigid chains), loop and contacts |
| Post-training | none published | preference (DPO) and reward (Flow-GRPO) fine-tuning, as HY-Motion 1.0 does ([paper](https://arxiv.org/abs/2512.23464)) |
| Licence | research only | one research model, then a commercially clean retrain |
| Acceptance | — | Owner prefers T2 in ≥ 60% of blind pairs on the exam (below). Action checks pass at least as often as UniMate's. |

T1 targets are:

- on held-out assets, joint recall ≥ 85% and joint error ≤ 0.05 of height;
- prop recall ≥ 90% on fused statues, with ≤ 2% of body points called rigid;
- the whole sword found on the warrior statue.

T3 targets are:

- AUC ≥ 0.9 for every defect, including single-frame pops and prop bending;
- a text–motion alignment head;
- ≥ 80% agreement with the owner on review pairs.

**Data: see `docs/data-curation-plan.md`.** Everything about training data lives in that document:

- sources and exact downloads;
- licence buckets and per-object rights;
- the Mixamo and Truebones exclusions;
- the uniform motion and anatomy formats;
- how the data-preparation AI inspects data visually;
- the owner's review boards;
- the data contract the trainer reads.

It is organised as four datasets:

- **D1:** T2 locomotion v1, ready now;
- **D2:** T2 motion v2, with more actions and families;
- **D3:** T3 critic data;
- **D4:** T1 anatomy data, including synthetic fused props.

This plan covers only what happens after a dataset reaches `ready_for_training`. Training reads that dataset's
accepted manifest rows, its splits and the files they name, and builds its own cache.

**Guardrails: the run must never slow down silently.** We train natively on Windows, as the proof of concept did. The
Control Panel fallback setting is reported not to apply under WSL2.

1. **No silent spill to system RAM.** Set NVIDIA Control Panel → Manage 3D settings → Program settings → the training
   env's `python.exe` → CUDA Sysmem Fallback Policy = Prefer No Sysmem Fallback
   ([PyTorch forum](https://discuss.pytorch.org/t/documented-fix-slow-execution-pytorch-using-gpu-shared-memory/218909)).
   An oversized allocation then fails with out-of-memory instead of crawling. That is what happened on 2 December:
   300 steps took 130 minutes.
2. **Measured memory budget.** A 200-step probe at the planned batch records peak memory. The run starts only if the
   peak plus 15% fits under a cap of 26 GB of the 32 GB card. `set_per_process_memory_fraction` enforces the cap, and
   `expandable_segments` limits fragmentation. On an out-of-memory error, the trainer checkpoints, halves the
   micro-batch, doubles gradient accumulation (so the effective batch is unchanged) and resumes.
3. **Exclusive GPU.** The preflight refuses to start while another process holds more than 1 GB of VRAM: the Strata
   server, Ollama with a model loaded, ComfyUI or a game. It does not start beside them; it waits. Data curation
   is a separate phase that uses no GPU.
4. **Watchdog every 50 steps.** The trainer checkpoints and pauses, with the reason logged, when:
   - the median step time exceeds 1.5× the probe's for three windows;
   - the process's shared GPU memory (Windows counter `GPU Process Memory\Shared Usage`) exceeds 256 MB;
   - the GPU passes 83 °C;
   - available RAM falls below 8 GB, or the process's RAM keeps growing;
   - free disk falls below 50 GB.
5. **Data loading in bounded RAM.** Shards are uncompressed and memory-mapped, with at most four workers and a small
   prefetch. Process memory is logged every window.
6. **Heat and disk.**
   - Power limit 500 W of 600; it drew 467 W today.
   - Checkpoints are atomic (write, then rename) and spaced 30–60 minutes apart, given the earlier SSD heat stalls.
   - Keep the last three checkpoints, the best one and each stage's end.
7. **Pause and resume.**
   - The existing PAUSE file, plus training windows set by the owner.
   - Exact resume: model, EMA, optimiser, scheduler, RNG and sampler position.
   - A warmup–stable–decay schedule, so pausing and extending do not distort the learning rate
     ([WSD analysis](https://arxiv.org/abs/2410.05192)).
   - Keep-awake while running, because Windows sleep killed a run before.
8. **Status without file locks.** Logs are append-only. The status JSON is written atomically, and viewers read a
   copy.

**T3 v2: the critic and judge, trained first because everything else uses it** (about half a GPU day).

- **Heads:**
  - plausibility per frame and joint (existing);
  - a text–motion alignment head trained contrastively, TMR-style, which is T2's semantic reward;
  - a prop and cloth head on per-part trajectories, for bending and tearing.
- **Data:** clean clips from accepted sources. Negatives:
  - the existing corruptions, plus penetration, prop bending, cloth tearing, root floating and pops;
  - shuffled captions for the alignment head;
  - hard negatives from UniMate and T2 samples that fail F3 or the owner's review.
- **Size and schedule:** about 30M parameters (7M today); 20–40 K steps; AdamW with WSD.
- **Calibration:** temperature scaling on the owner's review labels.
- **Also a curation filter:** it scores every clip in the corpus, and the lowest scores go to the review board.

**T2 v2: the motion model** (2.5–3 GPU days for the research model, then about 1.5 for the commercial retrain).

- **Architecture:**
  - keep factorised spatial graph attention (hop-distance bias, joint-name embeddings, rest offsets) and temporal
    attention with RoPE;
  - add cross-attention to text tokens, alongside adaLN-zero for time and the pooled text;
  - add QK-norm, RMSNorm and SwiGLU;
  - add per-joint Behaviour Sheet tokens: prop socket, prop type, mass and rigid chain;
  - add loop and continuation masks, so clips can loop and extend.
- **Text encoder:** a frozen encoder that gives token sequences instead of CLIP's single vector. Candidates are
  flan-t5-base, as UniMate uses, and an Apache-licensed Qwen embedding model. Pick by retrieval accuracy on our
  captions.
- **Objective:**
  - rectified flow with velocity prediction and uniform timestep sampling as the initial recipe, based on the
    3 December locomotion comparison;
  - 10% text dropout for classifier-free guidance;
  - small auxiliary losses on forward-kinematics positions, foot contacts and velocity;
  - EMA 0.9999.
- **Optimiser and schedule:**
  - AdamW (β 0.9/0.95, weight decay 0.05), peak learning rate 3e-4 (120M) or 2e-4 (300M), warmup 2 K;
  - WSD: stable until 85% of the budget, then decay;
  - gradient clipping at 1.0; bf16, SDPA attention and `torch.compile`;
  - token-budget micro-batches with accumulation.
  - Muon is tried in the ladder and kept if it reaches the same validation loss in at least 15% fewer steps. Moonlight
    reports about half the FLOPs of AdamW ([paper](https://arxiv.org/abs/2502.16982)).
- **Scaling ladder** (about 4 hours, after qualifying the locomotion milestone): 30M, 120M and 300M for one hour
  each on the same shards. Compare validation loss, retrieval R@3, action pass rate, foot slide and blind GIFs.
  Record clips seen, steps, time and peak VRAM for each size. Choose the smallest size that delivers the gain.
- **Stage A, pretraining** (1.5 days): all accepted research data; 4 s windows; up to 64 joints, with joint dropout
  for larger skeletons.
- **Stage B, fine-tuning** (4–6 hours): the owner-approved, high-scoring subset, weighted towards locomotion, attacks
  with props, flight and idles; 8–10 s windows.
- **Stage C, post-training** (half to three-quarters of a day):
  1. **DPO.** Sample four motions per prompt from stage B for 2–5 K prompts. Rank them by a reward made of T3
     plausibility, T3 alignment, the F3 physics signals (skate, penetration, floating, jitter), action predicates
     (gait, strike, flight…) and prop constraints. Train on best-versus-worst pairs; owner-labelled pairs count
     double.
  2. **Flow-GRPO.** Groups of eight samples per prompt, with exploration noise. Advantages are normalised within
     each group, and the update is held close to stage B by a KL penalty.
  3. **Reward hacking:** stop when the reward rises but the owner's blind win rate does not.
- **Commercial retrain:** the winning recipe on the C bucket only, with the same exam.

**T1 v2: the anatomy model** (about 2 GPU days for the research model, then about 1 for the commercial one).

- **Backbone:** fine-tune a pretrained 3D rigging encoder (UniRig or SkinTokens, both MIT; check the release) instead
  of training from scratch. Input is 32 K points with normals, and optionally multi-view DINO features. The heads are
  as designed above.
- **Losses:** class-balanced focal loss for behaviour, because props are rare. Hungarian matching for free joints,
  and KL for skin weights. Layer-wise learning-rate decay of 0.7 on the backbone.
- **Stage A, supervised** (about 1 day): Articulation-XL2.0 in full, plus the R sources, plus synthetic fused props.
- **Stage B, fusion emphasis** (about 6 hours): fused statues and generator-style artefacts (holes, welds, noise).
- **Stage C, self-training by verification** (about half a day, two or three rounds):
  1. T1 rigs unlabelled Forge generator meshes.
  2. Three test motions play on each rig.
  3. F3 checks the result: are the props rigid, is the stretch low? The 9B checks renders: is the sword one rigid
     piece, does the cape hang?
  4. Accepted rigs become pseudo-labels for the next round.

**The exam: fixed evaluation at every checkpoint (5–10 minutes of GPU).**

- **Skeletons:**
  - the typed warrior with sword and cape;
  - a held-out humanoid;
  - the eagle;
  - a quadruped;
  - a dragon skeleton with a stand-in mesh;
  - a serpent;
  - a six- or eight-legged creature.
- **Prompts per family:**
  - humanoid: walk, run, idle, turn, jump, strike with the sword, wave, fall;
  - quadruped: walk, trot, sit, attack;
  - bird and dragon: flap, take off, glide, dive, land;
  - serpent: slither.
- **Runs:** about 40 prompt–skeleton pairs × 3 seeds, scored by:
  - T3 plausibility and alignment (R@3);
  - action predicates;
  - F3 physics;
  - diversity across seeds.
- **Owner's view:** UniMate runs the same pairs as the baseline. Twelve headline pairs become GIFs on a training
  progress page, showing the latest checkpoint against the previous one.
- **Gates:**
  - A stage ends early when validation loss improves by less than 1% over three evaluations, or the exam regresses
    twice. A regression rolls back to the best checkpoint.
  - The owner looks at the GIFs at the end of each stage, about ten minutes each.

**Order and budget.** GPU days are estimates, to be replaced by measured throughput after the probe and the ladder.

| Week | Work | GPU | Owner time |
| --- | --- | --- | --- |
| 0 (now) | Proof-of-concept gates; guardrails; FMF adapters; review board; the exam | ~0.5 day (POC) | the POC GIFs |
| 1 | Data curation by the data-preparation AI: source census, downloads, FMF conversion, captions and frame checks; review round 1 | none (curation uses no GPU) | ~1 h |
| 2 | T3 v2; T2 ladder; T2 stage A | ~2.25 days | ~20 min |
| 3 | T1 v2 stages A–C while the owner reviews T2; T2 stages B–C | ~3 days | ~40 min |
| 4 | Blind comparison against UniMate; commercial retrains of T2 and T1 | ~2.5 days | ~30 min |

That is about 8 GPU days over about four weeks, in the owner's training windows.

#### Training roadmap: milestones, gates and one command each (3 December, evening)

This section is the order of work for training. Each milestone names its data, the command, the measured or
estimated time, the gate, and what happens on a pass or a fail. Commands run from any folder with
`C:/Users/oneye/t2mf-native/envs/motion/Scripts/python.exe -m forge_motion.go <recipe>`. Add `--resume` after a
stop; put a `PAUSE` file in the run folder to pause; `go list` shows the recipes.

**Training comes after its own dataset, not after all curation.** Each milestone needs one dataset at
`ready_for_training`:

- M1 and M2 need D1.1. The recipes read `train/t2-loco-data-v1.1`, and `go` refuses until it is
  `ready_for_training`.
- **D1 is no longer usable** (5 December). The CMU reader also composed Euler angles in the wrong order, which
  the cache's placement fix cannot repair. On large root turns the CMU bodies tumbled.
  - D1.1 is `ready_for_training` for the M1 proof (6 December). The owner approved 507 rows from 37 CMU and
    ACCAD groups and the restored 15 v1.4 paraphrases. The verifier passed and the rebuilt screened cache has
    1,385 clips (1,131 train, 132 val, 122 test). Idle is short (27 native rows and one in test). Use the D5
    idle prompts for the proof. The full M1 run and canonical UniMate baseline are queued in
    `t2mf-native/train/m1-t2-loco/queue_status.json`, behind the existing GPU jobs.
  - **M1 was stopped at step 3,600 by a power-off (7 December, 02:42).** Its step-3,500 checkpoint loads (validation
    loss 0.2265, the best so far). Resumed, it finished 5,000 steps at 11:13 (validation loss 0.2168; exam in
    `m1-t2-loco/REPORT.md`). The D5 baseline waits for the Afterimage campaign to end (`m1-t2-loco/run_d5_only.py`).
  - **M1 exam input fix (6 December).** A known forward translation scored −0.9386 h on the previous warrior
    input and +0.9386 h on the frozen D5 warrior, which has the corrected anatomical side labels. M1 now reads
    the hash-verified D5 warrior and Forge fixtures when the D5 manifest exists. Both gate rigs are required
    for a numeric pass. The regression test failed on the previous lookup and passed after the change.
  - **First CPU smoke exam (6 December).** Step 30 ran all three actions on four rigs at seed 1. Zero of twelve
    samples passed. The warrior walk and idle were visually similar despite distinct prompt embeddings, with
    backward travel in the walk and poor planted-foot contact in idle. This verifies the exam path only. The
    full 5,000-step, three-seed M1 proof is queued. Evidence is in
    `t2mf-native/train/m1-t2-loco/smoke-cpu-20261206/first_exam_audit/REPORT.md`.
  - **M1's data path is checked** (5 December, CPU dry run on a scratch copy marked ready). The cache builds
    from D1.1:
    - 1,415 clips: 505 native, 910 copies on Forge rigs. 100 copies were dropped for foot slide, mostly ACCAD
      Female1.
    - **Rerun on the 507-row v1.1r1, 6 December** (CPU, scratch copy with the rows marked accepted): 1,385 clips,
      507 native and 878 copies (136 dropped by the screen). Train 1,131 (idle 54, walk_forward 527,
      walk_in_place 550), val 132, test 122 (idle 3). Commercial licences only.
    - Commercial licences only; 1 row screened out; no ASF placement fixes needed.
    - Train holds 1,125 clips, with idle the thinnest at 48 train and 3 val. M1 needs only the owner's approval
      of D1.1 and its paraphrases.
  - **Retarget copies dropped for foot slide** (100 of 1,010, mostly ACCAD Female1) were investigated on
    5 December, with no change made.
    - The cause is the swinging foot passing lower over the floor on the target's proportions. It is not
      sliding while planted.
    - Planting feet on the plan's contact frames (7.5) clears 3 of 75. Keeping each ankle's height as in the
      source clears 21, but breaks 8 of 60 accepted copies.
    - The gate is right as it is. For more copies, raise `--retarget-per-window`.
    - ACCAD Female1's own walks read 1.6–1.9 h/s of near-floor ankle speed. Answered in the reviewer pass
      (5 December): heel strike and toe-off, not skate. Every performer reads alike (Female1 1.98, Male1 1.90,
      CMU 1.89 h/s at p95), and the slide while planted, the median over real contacts, is 0.025 h/s for
      Female1 (0.023–0.039 for the others). Near-floor speed is not a slide measure; the gate stays as it is.
- **Builder work done on 5 December** (`AGENTS.md`, "Who Does What"):
  - the shared curation package `learn/curation` (D1.1 rebuilds identically through it);
  - D4 Source B, `learn/fused_props` (checked with Blender on a real character);
  - the UniMate baseline on the exam set, `forge_motion.baseline` (one CPU pair run end to end);
  - the mechanical review checks (`curation review`);
  - `forge_motion/features.py` moved to `learn/motion_features.py`, with a re-export left behind.
- M3 needs D4;
- M4 and M5 need D2.1, D6 (after the synthetic pilot MS), D3 and the D5 exam set. Gaps and what counts as enough: `docs/data-curation-plan.md` 8A.
- **Body height:** measurements in `h` use `articulation.motion.standing_height`, in the cache screen, the
  retarget gate and the exam. Rest extents are not standing heights; ACCAD's was 30% short. Feature
  normalisation in `features.py` still uses the rest extent. That is self-consistent, because skeleton and
  motion share the scale, and it keeps existing checkpoints valid.

Curation of the next dataset runs on the CPU while the GPU trains the current milestone.

**What the review found and fixed before any long run.** The training side was not ready, and D1 had a serious
defect (`docs/data-curation-plan.md` section 0).

- **CMU kinematics (data).** The ASF reader applied every rotation one segment too far down: locked thighs and
  T-posed upper arms in all 434 CMU windows.
  - The reader is fixed, with regression tests that fail on the old reader.
  - The cache converts D1's frozen windows exactly and re-grounds them.
  - D1.1 re-converts them at the source.
- **Mislabelled in-place walks (data).** With correct kinematics, 65 of 66 native `walk_in_place` windows turn,
  travel or do not step (dance, boxing, uneven terrain). The cache's screen drops them, so `walk_in_place` is now
  the root-stripped forward walk, which is what a game's in-place loop is.
- **Skeleton mismatch (training).** D1 has two mocap topologies. Every exam rig is a Forge skeleton (A-pose, facing
  −Y, 19–22 joints).
  - The cache now adds two retargeted copies of each window, on 22 Forge humanoid fixture rigs in three
    topologies. They stay in the parent's group and split.
  - Each copy is re-grounded and gated on travel, ankle height, lift and slide, so a bad copy is dropped, not
    trained on. 96% of copies pass.
  - Two fixtures stay out of every cache, for the exam.
- **Root convention (training).** CMU rests at the origin with the standing height in `root_translation`; ACCAD
  rests at hip height, some facing +X. The root channel therefore disagreed by about 0.7 h between sources. Every
  window is now re-expressed on a rest that faces −Y, with the root over the lowest joint; world motion is
  unchanged to 1e-15.
- **The retargeter (shared code).**
  - A joint with several mapped children (the pelvis) is now aligned on all of them (Kabsch), not their mean
    direction, which left the hips free to roll: ACCAD idle copies went from 30% to 100% accepted.
  - Duplicate semantic names now pick the joint whose children match.
- **Joint names.** The model embeds each joint's vocabulary description ("left hip and thigh"), the same text at
  training and sampling, whatever the source calls the bone.
- **Screen.** The cache keeps only rows whose own motion passes the exam's check for their label, and counts every
  drop by reason. On D1 it drops 151 of 591 rows: 65 in-place, 86 idle with steps or turns. 96–100% of the kept
  windows pass the rule they will be examined on.

**What is built and verified, and what is not.**

| Piece | State |
| --- | --- |
| `forge_motion.go` runner: recipes `t2-loco` (M1), `t2-loco-long` (M1b) and `t3-loco` (M2); cache → train → exam → `REPORT.md` | built; one smoke run passed end to end on 3 December |
| `cache-manifest`: rights, splits, exact windows, Forge-rig copies, root and ASF fixes, screen | built and tested |
| Validation loss on the dataset's val split with fixed noise, `best.pt`, WSD schedule, RNG in checkpoints | built |
| Guardrails: wait on `PAUSE`, a busy GPU, GPU ≥ 83 °C or under 50 GB of disk, saving a checkpoint first; a 26 GB PyTorch memory cap (out-of-memory instead of spilling to RAM); on out-of-memory, halve the token budget and carry on; keep-awake | built |
| The exam (`forge_motion.exam`): warrior, two held-out Forge fixtures and the dataset's test rig × each action × seeds 1–3; 7.5 rules; GIFs; progress page `exam/index.html`; numeric gate | built (locomotion only) |
| NVIDIA "Prefer No Sysmem Fallback" for the env's `python.exe` | owner's one-time setting; the runner reminds |
| Step-time, RAM and Windows shared-GPU-memory watchdogs; exact sampler position on resume (resume is per epoch) | not built; low risk at M1's size |
| M1 deliverables: loop extraction (best cycle by pose and velocity match, crossfade), in-place by stripping root XY, GLB export and textured preview wired to the runner | built 6 December (`forge_motion.deliver`, `resources/adapters/render_glb_preview.py`; `go` runs it when the numeric gate passes; tests in `tests/test_motion_deliver.py`). Checked once on the real warrior on the CPU: both GLBs reimport within 0.01%, seamless wraps (×1.0 a normal step), previews rendered by Cycles on the CPU. Model sampling not exercised (no M1 checkpoint yet). The warrior source has no material (its Studio run stopped before paint), so the preview is shaded, not textured; holes in the generated mesh show as dark specks |
| T2 v2: token text encoder with cross-attention, QK-norm/RMSNorm/SwiGLU, Behaviour Sheet tokens, loop and continuation masks, 4 s and 8–10 s windows, joint dropout above 64 joints, size ladder, Muon, DPO, Flow-GRPO | designed 6 December ("T2 v2 design for M4" below; Muon, DPO and Flow-GRPO moved to M5). **Steps 1–4 built 6 December** behind `v2` (builder; "T2 v2 build status" below); steps 5–6 (recipe, ablations) wait for D2.1 |
| T3 v2 heads (text–motion alignment, prop and cloth), calibration on owner labels | not built; needed from M5 |
| T1: training on D4 records with manifest splits, the statue gate as a script, then the pretrained rigger backbone | built 10 December (`go t1-d4`, `forge_motion/t1_d4.py`: D4 splits in memory, patch centres found once, batched losses, prefetch thread, pause and power hold, warrior statue gate; CPU smoke on D4 passed, GPU time not measured); the pretrained backbone is not built |
| Exam for non-humanoid families | built 6 December (`forge_motion.exam_rules`; tests in `tests/test_exam_rules.py`): M1's rules for human locomotion, D2.1's ruled measurements (walk, run, flap, take-off, strikes) for every family; the creature rules below (trot, sit, slither, glide, dive, land) are measured (`creature-v1`, built 6 December, tests with positive and negative clips for each); actions with no rule yet (turn, jump, wave, fall, …) are reported unruled, with the D6 code judge's action check as information. The UniMate baseline scores every pair through it. **Reviewer rules, 6 December** (below, "Exam rules for creature actions") |

**T2 v2 design for M4, any family (reviewer, 6 December).** Today's T2 already runs on any skeleton:
- tokens are (frame, joint) pairs;
- joint identity comes from CLIP embeddings of joint names, rest geometry and spectral features;
- spatial attention carries a graph-hop bias, temporal attention rotary positions;
- adaLN carries flow time and a pooled CLIP text vector.

v2 keeps that core and changes what M4 needs: richer text, per-family root statistics, loops and continuation, and
bigger skeletons. In build order (builder, each step with unit tests and a CPU smoke run; recipes still go through
`go` and `exam`):
1. **Token text.** Cache CLIP ViT-B/32's 77 token states (MIT, already in the cache step; no second text model in
   VRAM) and add cross-attention to them in every block, after temporal attention. The pooled vector stays in adaLN.
   Also, behind the same `v2` config flag: RMSNorm, QK-norm and SwiGLU.
2. **Family and root.**
   - A learned family token (the six families and other) in the conditioning.
   - Root statistics per family: speeds in `h` differ by family (UniMate's separate root normalisation, M1's fail
     step 1, made per family).
   - Flying families keep root height absolute (not relative to the ground).
3. **Frame-mask conditioning.** A known-frame channel: known frames are clamped to their values in the flow, and
   the model learns to fill the rest.
   - Continuation: the first k frames are known.
   - Loops: windows the profile marked as cycles get the flag, plus a loss tying the first frame to the frame after
     the last.
   - This replaces export-time loop cutting once it passes the exam; until then `forge_motion.deliver` cuts loops.
4. **Joint dropout above 64 joints** (dragon wings with digits, eight-legged arthropods). Training samples 64
   joints, always keeping the root, every limb's end effector and the spine. Inference runs every joint.
5. **Recipe `t2-any` (M4).**
   - Data: D2.1, plus D1.1 for humanoids. 120-frame (4 s) windows; 240-frame (8 s) windows in a second phase.
   - Size: 31M first. 120M only when D2.1 yields at least 30K train windows (the size ladder rule).
   - The exam is `forge_motion.exam_rules` on the D5 set: every ruled cell passes 2 of 3 seeds on the template
     rigs. The owner names each family's actions from the GIFs, and a 40-card board of the open prompts is judged.
6. **Ablations, one change per rerun (as M1):**
   - with and without D6;
   - token text against pooled;
   - 31M against 120M (if the data allows).
7. **Later (M5 and after):** Muon, DPO on owner boards, and Flow-GRPO with T3 as the reward. Not in M4's first
   run.

Compute: 31M at 120 frames is about 0.2 s per step at batch 8 (twice M1's tokens), so 50K steps take about 3 h;
120M is about 4× that. Each run needs the GPU free (check WSL and Strata first). M4 waits for D2.1 at
`ready_for_training`. The data path's CPU half is running (6 December).

**T2 v2 build status (builder, 6 December).** Steps 1–4 are in `resources/training/forge_motion` behind `v2=True`
(`--v2` on `train t2`); with it off every v1 name, shape and checkpoint is unchanged. Tests: `tests/test_motion_v2_data.py`
(numpy only) and `tests/test_motion_t2_v2.py` (torch; skipped without it). One tiny CPU run was done end to end:
train, validate, checkpoint, resume, then `generate` with real CLIP token states.

| Step | Built | Where |
| --- | --- | --- |
| 1. Token text | CLIP ViT-B/32 per-token states (the end token's state, projected, equals the pooled embedding to 2e-5); `embed-tokens --cache` adds them to an existing cache; cross-attention after temporal attention in every block, with a learned null token so a dropped prompt never leaves a row with nothing to read; RMSNorm, QK-norm and SwiGLU in the v2 block. The pooled vector stays in adaLN | `model.py` (`BlockV2`, `CrossAttention`), `data.embed_text_tokens` |
| 2. Family and root | A learned family token (the taxonomy's eight families; position-indexed, only ever append) and a loop flag, both added to the conditioning; `compute_stats(family_root=True)` keeps root statistics per family, and a family with under 30 training windows keeps the shared ones. The root channel already counts from the rest standing position, so flying families keep absolute height with no change | `families.py`, `data.py`, manifest clips carry `family` |
| 3. Known frames and loops | A known-frame input (clamped values and a flag per frame): training clamps a random first part (`--known-probability`, default 0.3) in the noisy input and leaves it out of the flow loss; sampling holds those frames through the whole flow. `generate(..., prefix=, loop=)` continues from given frames. Loop seam loss `--loop-loss-weight`: the first frame must equal `2·x[T−1] − x[T−2]` on the model's own clean estimate, over rotations and positions only (frame 0's velocity is zero by construction, and the root's position is travel) | `model.FlowT2.loop_loss`, `train.generate` |
| 4. Joint dropout | Training keeps at most `--joint-budget` (64) joints of a larger skeleton: the root, then the spine, then every end effector, then random joints, with the whole skeleton's hop distances; validation and inference use every joint | `data.select_joints` |

Size: at 384 wide with 6 heads, v2 is 39.3M with 8 layers (v1: 30.9M), 34.6M with 7 and 29.9M with 6. The plan's "31M
first" fits 6 layers; the size ladder is the reviewer's call.

**Reviewer rulings on v2 (evening of 6 December).**
- **No loop windows from data in M4.** Raw mocap has no seamless loops to learn from. On 227 CMU and 100STYLE walk
  windows, cut to whole cycles at the profile's own period, the seam's largest joint jump is 7–17 times a normal
  frame step (median 10.8; evidence in `t2-motion-data-v2.1/review/gate_review/measure_loops.py` and
  `loop_measurements.json`). `loop_error_h` does not separate walks (median 0.022 h) from non-cyclic windows
  (0.011 h).
  - The manifest's `loop` stays false and `--loop-loss-weight` stays 0.
  - Loops stay with `forge_motion.deliver`, whose crossfaded seams measure ×1.0 a normal step.
  - Revisit only if the exam shows deliver's seams pop. The next step would then be crossfaded cycle windows
    (`derived` rows), not raw ones.
  - The flag and loss code stay, idle at their defaults.
- **Known-frame prefixes:** accepted as built (30% of training windows, a uniform 1 to 60 frames). Continuation in
  the product gives 0.5–1 s of context, which this covers.
- **Size:** M4's first run is v2 at 384 wide, 6 layers and 6 heads (29.9M). That matches M1's 30.9M, so the
  comparison holds parameters equal. 120M follows the size ladder rule, as planned.
- **Joint dropout:** a reviewer pass found that `select_joints` read parents from the cached depth channel. That
  channel is depth over 16, so the lookup never matched and would have crashed on the first skeleton over 64 joints.
  The test cache had stored raw depth, so the test passed for the wrong reason. Parents now come from the hop
  distances, and the test cache stores depth the way the real one does; the test fails on the old code.
- **The `t2-any` recipe** is built (7 December): `python -m forge_motion.go t2-any`.
  - The setup: v2 at 384 wide with 6 layers, 4 s windows, root statistics per family, CLIP token states, 50K WSD
    steps.
  - It merges D2.1 and D6 v3's five families into one cache (`manifest.build_cache_from_manifests`). Each dataset
    keeps its own rights, split and window checks.
  - Creature rows keep their own rigs: the Forge-rig copies are humanoid fixtures.
  - D1.1 is left out, because D2.1 holds its sources at 4 s.
  - It refuses to start until every dataset is `ready_for_training`, which means after the owner's boards.
- Not exercised: a GPU run, and `generate` on a real v2 checkpoint (none exists).

**Exam rules for creature actions (reviewer, 6 December).** These are first values, measured on engine-made
positive and negative clips and on the 51 accepted pilot trots, re-made with the fixed leg limits (evidence script:
`train/d6-pilot-v1/review/leg_fix/reviewer_rules_measure.py`). Lengths are in `body_scale` units: standing height,
or body length for serpents and arthropods. The builder adds the measurements to `forge_motion.exam_rules`; D2.1's
own window rules are unchanged.

| Action | Rule | Positive | Negatives |
| --- | --- | --- | --- |
| trot | forward ≥ 0.25 (or in place); diagonal pairs' foot-height correlation ≥ 0.4; same-side ≤ 0.3 | engine trot 0.94 / −0.77; 41 of 51 pilot trots | engine walk −0.28 / 0.07; gallop −0.72; idle 0 |
| sit | pelvis drops ≥ 0.25; chest ends ≥ 0.2 above the pelvis; root range ≤ 0.10 | sit pose 0.42 / 0.42 | lie 0.29 / 0.00; crouch 0.08; rear-up 0 |
| slither | forward ≥ 0.25; median lateral spine wave ≥ 0.03 | 0.57 / 0.084 | straight glide 0.59 / 0; wave in place 0 / 0.084 |
| glide | airborne (root ≥ 0.5 above rest); wing-tip span ≥ 2× its rest span; wing stroke < 0.15; forward ≥ 0.5 | span 1.28 (rest 0.29), stroke 0.07 | flapping (stroke 0.70); wings folded; standing |
| dive | root falls ≥ 1.0 over the clip; forward ≥ 0.5; feet still above 0.1 at the end | falls 2.5, feet 0.51 | landing; standing |
| land | root falls ≥ 0.5; final foot height −0.03 to 0.05 above the world floor; below-floor frames ≤ 5% | falls 1.5, feet 0.01 | dive, standing or buried feet |

- The 10 pilot trots that fail are slow, cautious, sneaky or tired ones. The generator's leg layers broke the
  diagonal rhythm there, and the exam should catch exactly that.
- The saved v1 trots, made under the reversed leg limits, have a median diagonal correlation of only 0.28 (0.79
  re-made). The leg fix changed the gait itself, not only the joint angles.

**Exam rules for the remaining humanoid actions (reviewer, night of 6 December).** The D5 exam set prompts four
humanoid actions that no rule covered: jump, fall, turn ("A person turns around.") and wave. These rules complete the
humanoid exam (rule name `humanoid-v1`); quadruped `bite` is already scored by D2.1's strike rule. The values were measured
on captioned D2.1 takes (each take's best 4 s window) and on 4 s windows of other motion: 100STYLE walks, runs,
idles and sidesteps, and CMU takes whose captions name none of the four. Evidence:
`t2-motion-data-v2.1/review/exam_rules/` (`measure.py`, `numbers.json`, `render.py`, `sheets/`). Lengths are in
`body_scale` units. "The ground" is the feet's 5th-percentile height in the clip.

| Action | Rule | Positives pass | Other motion that passes |
| --- | --- | --- | --- |
| jump | both feet at least 0.05 above the ground together for at least 0.2 s; the root rises at least 0.05 above its median; the root ends within 0.1 of its start height | 55 of 60 (CMU, Adult2Child, ACCAD) | 4% of runs (leaping styles), 0.9% of walks (a bouncy style), 0 idles or sidesteps |
| fall | the root drops at least 0.3 (median of the first 0.5 s to median of the last 0.5 s), and the head ends at most 0.5 above the ground | 8 of 8 | 1 of 6,019 (a breakdance handstand) |
| turn | the heading changes at least 135° within at most 0.5 of root range, with at least one foot lift | in-place turns: 7 of 11 motion matching, 40% of SAM's (many turn 90° toward a sound) | 1.4% of walks (turn-arounds at the edge of the capture area), spinning idle styles |
| wave | a hand stays above its shoulder (the upper-arm joint) for at least 0.5 s and swings side to side at least twice by at least 0.04, with at most 0.5 of root range | 8 of 10 CMU waves | none of the 5,801 walk, run, idle and sidestep windows; 9 of 218 other CMU windows (dances waving raised arms) |

- What fails is meant to fail. The jump misses are running jumps whose best window has no clean take-off, and a
  standing broad jump whose root stays low. The wave misses are a raised hand held still and a beckon.
- `cmu-36-10` (stepping up onto a platform) reads as 1.4 s airborne. The landing rule (end within 0.1 of the start
  height) excludes it; a generated clip has no platform.
- Turn needs 135° because the prompt says "around". The measured `turn` label of 8.0a item 8 stays at 90°.
- **Builder:** add these to `forge_motion.exam_rules` as `humanoid-v1`, with a passing and a failing clip per action
  (engine-made, like the creature rules' tests), and report the four actions as ruled on the exam page.
- **Built (builder, 6 December, night).** `exam_rules.humanoid_rule` (`humanoid-v1`); the exam page reports the four
  actions as ruled. Engine-made clips test each action (`tests/test_exam_rules.py`), and each of the 11 thresholds was
  checked to fail a test when switched off. Replayed on the ruling's own windows (`review/exam_rules/replay_code.py`):
  jump 55 of 60, fall 8 of 8, CMU wave 8 of 10 and the false passes as in the table, except wave on other CMU motion,
  8 of 218 (one hand at a time, and the swing smoothing no longer pads with zeros). With the foot-lift condition, turn
  passes 6 of 11 motion-matching turns and 39% of SAM's (the table's 7 of 11 and 40% counted the angle only).

**Measured speed.** T2 at 31M with batch 8 on 60-frame humanoid windows takes about 0.1 s per step with a
5.3 GB peak, so about 36 K steps an hour. An exam with GIFs takes about 50 seconds. D1's cache has about 1,000
train windows, so 5,000 steps is about 40 passes over it.

**Until D2 exists, data limits progress, not the GPU.** Longer runs on D1 cannot add variety, so the multi-day
budgets belong to M4.

**The milestones.**

| | Data | Command and time | Gate (numbers screen; the owner's eyes decide) | Pass → | Fail → |
| --- | --- | --- | --- | --- | --- |
| **M0** ready | D1 | `go t2-loco --smoke`, 3 min | the chain runs end to end | done 3 Dec | — |
| **M1** T2 locomotion proof of concept | D1.1 (D1 is unusable, 5 December) | `go t2-loco`, about 15 min | Every action passes on at least 2 of 3 seeds on both the warrior and `forge-l1-01`, and the owner names each action from the GIFs without the prompt. | Build the M1 deliverables (loops, GLBs, textured preview), then M2 | One change per rerun, about 15 min each, in this order: (1) `--separate-root-stats` (UniMate's normalisation); (2) sampling CFG 3 → 5, which needs no retraining; (3) four Forge copies per window. After three failed changes, stop and grow the data (D1.1 plus rights-resolved UniML3D bipedal). |
| **M1b** train more | same | `go t2-loco-long`, about 1 h, WSD (extend with `--steps` and `--resume`) | M1's gate plus less foot slide and jitter than M1 at the same seeds | M2 | keep M1's checkpoint |
| **M2** T3 critic | D1.1 cache plus corruptions | `go t3-loco`, about 30 min | Held-out clip AUC ≥ 0.9 for every corruption kind, frame AUC ≥ 0.95 | T3 scores every M1 sample, screens D2.1, and joins D6's code judge | Raise severities (D3 9.4) and retrain |
| **M3** T1 finds props in fused statues | D4 v1.2 (`ready_for_training` 10 December: 2,169 rigged meshes, 3,146 fused statues, 32 Mesh2Motion records; data plan 10.6) | `go t1-d4` (24.8M; 30,000 steps; GPU time to measure, estimated 4–8 h) | On the warrior statue, sword recall ≥ 50% with ≤ 10% of body points called rigid; held-out fused-prop recall ≥ 70% | T1 v2 with the pretrained backbone toward the plan's targets (90% / 2%) | Generator-style artefacts (re-rendered through TRELLIS) before any longer run |
| **MS** synthetic pilot | D6 pilot: quadruped trot and humanoid sword attack (`docs/data-curation-plan.md` 11A) | the D6 loop on local models (tooling built 5 December; `calibrate` passes first); about a day of LLM time, CPU synthesis | The visual judge agrees with the owner on ≥ 85% of 200 pilot cards, accepts ≤ 10% of what the owner rejects, and ≥ 50 accepted clips per cell | D6 at scale over 8A's gap list, family by family, re-checking agreement on 24 cards per family | Fix the rubric, the views or the judge model. Still failing: fill the gaps by own capture and procedural gaits only |
| **M4** T2 broad | Approved windows from D2.1, D6 and D7. D5 and the archetype exam are for evaluation. Release curation is in data plan 11E. | `go t2-any` at 29.9M, with the run order and estimates in "Characters from words" below. The 120M run follows the size ladder. | Humanoid exam action checks pass at least as often as the UniMate baseline. The owner prefers T2 in ≥ 50% of blind pairs. Open-prompt exam ≥ 60% judged right. Every creature family passes on ≥ 1 of 3 seeds. Trained with and without D6: D6 must win on its target cells (≥ 60% blind preference) and lose nowhere | M5 | For each failing cell, use 8A's filling order (another ✅ source, own capture, D6). |
| **M5** post-training | M4 plus T3 v2; T2 as the generator in the D6 loop | T2 writes clips for gap and open prompts; the code judge, T3 and the visual judge rank them into pairs; DPO then Flow-GRPO, half to one day | Blind win rate up ≥ 10 points with no exam regression | M6 | Stop when the reward rises but the win rate does not |
| **M6** release | every training row is ✅ by construction (`docs/dataset-survey.md`) | retrain the winning recipes from scratch on the final data | Matches the best M4 or M5 checkpoint on the exam | Wire into Studio D4–D7 (Phase 4) | Fix the failing cells; never add a non-✅ source to close a gap |

**Changes to the training programme above.**

- **Data, 5 December.** Every training row comes from a ✅ source in `docs/dataset-survey.md`.
  - **Real data:** 48.6 h of human motion in D2.1's converted takes (9,700 takes, measured 7 December), at most
    about 51,000 windows before any are dropped. The "95K" counted every window start; the profile keeps at most 6
    per take.
    - RoboMoCap (200+ h, CC BY 4.0, joining 7 December) roughly quadruples the hours.
    - D6 v3 adds 2,709 creature windows over six families (11A item 13; marine added 7 December, 55 arthropod rows cut
      by the 15% cap).
  - **Gaps:** creatures, weapon attacks, hit reactions, deaths and open prompts. They are filled in 8A's order:
    another ✅ source, then our own capture, then D6 synthetic motion (generate and judge, with local models).
  - **Synthetic data has to prove itself:** M4 runs with D6 and without it.
  - **Restricted data:** research-only and ⛔ data are never trained on, for experiments either. The 3 December
    proof-of-concept runs are retired.

- The size ladder (30M/120M/300M) waits for at least 30 K train windows. At D1's or D2's size, 300M would
  memorise.
- `walk_in_place` is an export option: the forward walk with root XY removed. It is not a separate skill for the
  model to learn, and the M1 deliverable makes it that way.
- Loops are made at export from a generated clip (best cycle plus crossfade) until M4's loop conditioning exists.
- Compare checkpoints on the same frozen rigs, prompts and seeds. M1 uses the locomotion exam. M4 needs the
  family rules in `forge_motion.exam_rules` and the archetype exam on the same report page.

#### Characters from words: archetypes, held items and new body plans (7 December)

**The goal.** The owner describes a character in words, for example "an ice ogre with a club", "a female elf
archer", "a djinn" or "a kaiju". Forge builds the asset and then animates it, and the motion fits the character:

- an ogre lumbers;
- an elf moves lightly;
- a knight walks with the sword held and the shield up;
- a djinn floats;
- a kaiju stomps and swings its tail.

A word the motion data never used, such as "yeti" or "minotaur", should still give a sensible motion, because the
language model knows what a yeti is. This section adds that to the work above. It changes no milestone's order. The
data side is `docs/data-curation-plan.md` section 11B (D7).

**What exists and what is missing.** T2 v2 already conditions on text, the named skeleton and a family token. The
data teaches it families and actions, but not characters:

- every humanoid caption says "A person";
- nothing records what a hand holds;
- every body is a human mocap body or one of 22 Forge fixtures.

So today "an ogre walks" and "an elf walks" give the same motion on the same skeleton.

**Three layers.**

1. **The Character Card says what the character is.** Before any stage runs, the 9B turns the brief (or a reference
   image) into a typed card:
   - the body plan: a family (humanoid, kaiju, floating humanoid, quadruped and so on), with legs, arms, tail and
     wings counted;
   - size: standing height in metres, and build (slight, average, heavy, hulking);
   - how it gets around: walks, hovers, flies, swims or slithers;
   - movement qualities from a fixed list: heavy or light, slow or quick, smooth or jerky, upright or hunched, wide
     or narrow stance, swagger, stiff (a construct), shambling (undead), graceful;
   - held and worn items, each with its hand or socket, its grip (one hand, two hands, on the shoulder, at the hip),
     and a rough length and mass;
   - looks that do not change motion (ice, fire, colours), listed so that nothing downstream acts on them;
   - a canonical motion caption in the training vocabulary (below, "Text the model has never seen").

   The card extends F1's Behaviour Sheet; it is not a new contract. It feeds:
   - the concept and mesh prompts (D0–D2);
   - the skeleton the rig stage must find (T1 and F2);
   - the motion request.

   At the end the 9B judges every card field as a requirement, from measured numbers and chosen frames: the sword
   stays in the right hand and rigid in every frame, and the ogre's measured gait is heavy. A failure changes an
   input (seed, guidance, the canonical caption, the grip, the retime), as for every other requirement.

2. **The motion model learns characters** (T2 training data, the main work here).
   - **Persona captions.** Each training row keeps its plain caption ("A person walks heavily forward.") and gains
     persona captions ("An ogre lumbers forward."). A persona comes from an archetype lexicon and is given only to
     rows whose measured movement qualities fit it. The lexicon covers about 80 archetypes, each with its allowed
     qualities and builds.
     - D2.1 already holds 4,921 100STYLE rows over 100 styles, 40–60 each.
     - The styles map to archetypes:
       - Heavyset, BigSteps and BeatChest: ogre, troll, giant, brute;
       - Dinosaur: lizardfolk, kaiju-like;
       - Zombie, DragLeftLeg and LimpLeft: zombie, ghoul;
       - Old and WalkingStick: old wizard, elder;
       - Proud and March: king, soldier;
       - Robot and Stiff: golem, robot;
       - FairySteps, Tiptoe and GracefulArms: fairy, elf, sprite;
       - Crouched and OnToesCrouched: goblin, thief.
   - **Bodies.** Each row is retargeted onto bodies that fit its persona, from a body bank:
     - parametric proportions: an ogre is wide, long-armed and short-necked, an elf tall and slender, a dwarf or a
       goblin short-legged;
     - Mesh2Motion's 29 human variants, including female, monster and zombie bodies.

     The retargeter and the per-copy gate (travel, ankle height, slide) already exist from M1's Forge copies.
   - **Held items.** Each held item becomes a prop token in T2 v2's Behaviour Sheet tokens: socket joint, category,
     length, mass, and one hand or two.
     - Rows that hold something carry their tokens.
     - Prop dropout (tokens removed, caption kept) also teaches the text route.
     - At run time T1 or the sheet supplies the tokens, so the motion follows what the asset really holds, even
       when the brief did not mention it.
   - **Size and weight.** Giants take longer in seconds. At equal Froude number, stride rate scales with
     1/√height:
     - a 3 m ogre steps 0.76 times as often as a 1.75 m person;
     - a 50 m kaiju steps 0.19 times as often.

     First, `forge_motion.deliver` retimes the clip from the card's height. The model learns size itself only if
     the exam shows that retiming is not enough.
   - **Animation style.** Game animation is keyframed, snappy and exaggerated; mocap is realistic. A source-style
     token (mocap, keyframed, synthetic) keeps the model from averaging the two, and the card can ask for either.

3. **New body plans.** Each is a family with a template, a rig generator, a taxonomy row and reference motion, as
   marine was built in D6 v3.
   - **Kaiju** (approved 7 December): a two-legged body with a heavy tail, covering kaiju, lizardfolk, dragonborn and
     raptor-like monsters.
     - Mesh2Motion's CC0 kaiju has 10 clips: walk (in place and with root motion), idle, roar, attack, tail attack,
       hit, death, swim and a rest pose.
     - 100STYLE's Dinosaur and Heavyset walks are retargeted onto kaiju rigs, with the tail driven by method J's
       spring chain.
     - The anatomy rule: two legs and a tail of three or more joints make a kaiju, not a humanoid.
   - **Floating humanoid** (djinn, genie, ghost, wraith, lich): a humanoid upper body with no legs, or with a smoke
     tail.
     - Sources: Mesh2Motion's levitate and spell clips, and humanoid upper-body motion with the legs removed.
     - The root hovers, and the tail is a spring chain.
   - **Later, composites:** centaur (quadruped body, humanoid torso), naga (serpent body, humanoid torso), harpy
     (humanoid with wings), four arms. These graft two families' motion with the gait phase coupled. They come after
     the single families pass.

**Data found today: Mesh2Motion's human library.** The local copy is `t2mf-native/data/mesh2motion` (assets CC0;
the app's README and `LICENSE-CC0.MD`). It holds:

- 250 humanoid clips: 85 combat, 24 ranged, 24 idles, 55 locomotion, 11 reactions, 9 zombie; 87 come from
  Quaternius;
- the held items they use: sword, shield, bow, staff, spear, polearm, dagger, dual wield, two-handed swings, pistol,
  rifle, torch and lantern;
- character clips: `walk-large`, `walk-female`, `run-female`, `walk-stealth`, `drunk-walk`, levitate and spell
  clips;
- 29 body variants;
- a props library: 13 categories, each prop with its size;
- KayKit and Quaternius CC0 character packs (knight, barbarian, mage, rogue, skeletons, imp).

This fills 8A's emptiest humanoid cells (weapon attacks, block, hit reactions, deaths), which the plan had left to
our own capture. It is keyframed game animation at 24 fps, so it enters with the source-style token and is never
mixed in unmarked. It also feeds T1's D4: separate props on rigged bodies are exactly the input of the fused-prop
augmentation.

**Text the model has never seen.** Two routes, and both are built.

- **The 9B rewrites the brief,** which works from the first day. The card carries a canonical motion caption in the
  training vocabulary. For example, "a djinn drifts toward the door" becomes "A floating humanoid drifts forward,
  arms crossed." T2 gets both the user's words and the canonical caption, and the 9B's world knowledge answers
  "what is a djinn".
- **The model generalises** from persona captions. M4 adds an ablation: CLIP ViT-B/32 token states (current)
  against a stronger, permissively licensed text encoder. The archetype exam picks the winner.

**Movement qualities, measured.** One code module (`learn/motion_qualities.py`) measures every clip:

- cadence, also in Froude-normalised time;
- stride length and speed in h;
- vertical bob, and foot-strike impact (vertical deceleration at contact);
- stance width, trunk lean and posture height;
- arm-swing amplitude;
- smoothness (jerk).

The same numbers gate persona captions, fill the card's checks, score the exam and go to the 9B judge. The lexicon
gives each archetype's ranges in these units, measured from the data rather than guessed.

**The archetype exam** (added to D5 and frozen). It measures wherever it can, rather than judging by eye.

| Check | What | Pass |
| --- | --- | --- |
| Held-out words | 30 archetypes in no training caption (cyclops, yeti, minotaur, nymph, ghoul, mummy, paladin and others), each with a quality range from the lexicon | ≥ 70% inside the range on 2 of 3 seeds |
| Contrast pairs | ogre against elf, zombie against knight, giant against goblin | the measured quality moves the right way in ≥ 90% of pairs |
| Invariance pairs | ice ogre against fire ogre, red dragon against blue dragon | qualities within the seed-to-seed spread |
| Held items | the prop in its hand and rigid in every frame; blade through the body; two-handed grips | 100%; ≤ 2% of frames; both hands on |
| New families | each family's ruled actions on the template rigs | as M4's exam |
| Owner board | 40 open character prompts, end to end (asset, rig, motion) | ≥ 80% named right from the GIFs |

**Phases.**

| Phase | Work | Runs on | Time (estimate) | Gate |
| --- | --- | --- | --- | --- |
| C1 | Kaiju family in D6 v3. Mesh2Motion human library converted (D7) with its props labelled. `motion_qualities`. Lexicon v1, measured on 100STYLE and Mesh2Motion. Body bank. | CPU, now | 2–3 days | verify passes; kaiju board; lexicon page; reviewer pass |
| C2 | Persona captions on D2.1 and D7. Held-item locomotion synthesis (11B). Floating humanoid family. Character Card schema, and the 9B card writer with its canonical caption. | CPU; the 9B needs the owner's GPU go | about 3 days | card writer gets 50 briefs' fields right ≥ 90% (owner checks 20) |
| C3 | T2 v2 with prop tokens, persona captions and the new families. Archetype exam. Text-encoder ablation. Froude retime at delivery. | GPU, after the owner's go | 1–2 GPU days | the archetype exam, with M4's gate |
| C4 | End to end on an exam cast: KayKit knight, barbarian, mage and rogue; Mesh2Motion kaiju and T-rex; Quaternius imp; plus 40 open prompts. The 9B judges every card field. Then composites. | GPU | about 2 days | the owner's board: ≥ 80% named right |

C1 and C2 run on the CPU now, beside the Afterimage campaign. C3 is M4 with these additions; M4 waits for the
owner's boards in any case.

**C1 and C2 progress (7 December, evening).** Everything below is built, tested and run on the CPU. Nothing used the
GPU.

| Piece | State | Where |
| --- | --- | --- |
| Kaiju family | 480 D6 v3 rows, eight actions; verify passes; board built; `ready_for_owner_review` | `d6-v3/kaiju`, `d6-v3/REVIEWER.md` |
| Anatomy rule for kaiju | two legs and a tail at least 0.7 of the height; relabels 16 D2.1 rows (5 raptor-like rigs) at D2.1's next window run | `learn/curation/anatomy.py` |
| Floating humanoid family | template (humanoid above the hips, a 6-joint smoke tail below), rig, taxonomy, anatomy rule (no legs, two arms, a head), 289 rows; idle, drift, cast, gesture, shriek | `d7-characters/floating` |
| D7.1 human library | 250 clips exported; 82 recipes with held items, lead-in idles, verbs, personas and allowed bodies; 2,747 rows on 39 rigs (13 bodies), 154 of them layered held-item walks; verify passes | `learn/synth/v3.py` (`HUMAN_RECIPES`), `d7-characters/human` |
| D7.2 movement qualities | 14 qualities per clip; signs measured per 100STYLE style against its neutral style (96 styles); a style's own windows fit its signs 60–100% of the time, neutral windows 10–45% | `learn/motion_qualities.py`, `learn/curation/archetypes.py`, `resources/registry/archetype_signs.json` |
| Archetype lexicon | 17 archetypes with words, gendered words kept apart, held-out exam words, verbs, bodies and seeds | `resources/registry/archetypes.json` |
| D7.3 body bank | ogre, troll, orc, dwarf, goblin and elf presets beside the earlier ones; 13 bodies, each with a build and, for a woman's body, its sex | `learn/synth/rigs.py` |
| D7.4 persona captions | D2.1: 933 100STYLE rows ("An old man shuffles forward." only where the window measures as its style); human set: 501 rows, given by the rig's body; floating: every row | the D2.1 window profile, `v3.persona_captions` |
| D7.8 contract | held items, source style, body, persona captions; the verifier refuses held-out words in any caption and malformed fields | `profile_d21.character_errors` |
| Training data path | persona captions replace the caption half the time in training (0 for the ablation); held items become prop tokens, hidden 30% of the time; the source style travels with each clip | `forge_motion/data.py`, `manifest.py` |
| T2 v2 prop tokens | each held item's kind and hand are summed into the conditioning (index 0 adds nothing); `generate(..., props=)` | `forge_motion/model.py`, `families.py`, `train.py` |
| Size retime | `deliver_clip(..., height_m=)` plays a giant slower by the square root of its height | `forge_motion/deliver.py` |
| D7.5 held-item locomotion | layering (arms from the item's idle, torso steadied); seven recipes; validated against four native clips | `v3.layer_hold`, `d7-characters/layering/` |
| Character Card | typed card, the 9B's prompt (lexicon included, so an unknown creature takes the nearest archetype), a strict parser, a keyword fallback, the motion request and the measured checks for the judge | `character_card.py` |
| Archetype exam | 20 held-out words, 8 contrast pairs, 5 look-only pairs, 3 two-handed grips, with their scoring | `forge_motion/exam_archetypes.py` |

**Builder pass, 8 December** (data plan 11C): procedural turn, flinch and death fills for the creature families (780
clips) and a lizard and crocodile set from the iguana (240); 32 T1 anatomy records; a combined coverage page; M4's
ablation options and the character exam in the exam page; the Character Card at Studio's D0. All awaiting the
reviewer.

**Reviewer pass, 8 December** (data plan 11D). Every set below is `ready_for_owner_review`; the boards are listed on
`t2mf-native/train/REVIEW.html`.
- **Fills and lizard set: 815 rows.** Legged turns walk their turn. The spider and lizard turns are dropped. Weak
  flinches and long arcs are refused by two new exam rules, `creature-turn-v1` and `hit-v1`, measured on hand-made
  clips.
- **D6 v3 quadruped turn: rebuilt.** The horse turn clips leave the turning to the game engine, so they never rotated.
- **D7 human and floating: regenerated without benchmark rig 2's clips.** 42 of Mesh2Motion's human clips are those
  performances, and rule 1.3 keeps them for evaluation. Verify now refuses a row made from one. See the D7 note for
  the new counts.
- **T1 Source C: 32 records accepted,** and the 9 refusals stand.
- **Designed for the builder:** winged humanoid, digitigrade humanoid, blob, tentacled; the kaiju's 100STYLE mapping.

**M4 run plan** (reviewer, 8 December; runs only after the owner's GPU go). Each run is 31M (v2, 384 wide, 6 layers)
for 50K steps, with the exam every 10K steps. The first estimate, about 3 h a run, came from M1's 0.2 s a step, which
included M1's exams.

**Speed (performance pass, 10 December; owner: the GPU, not Python, must set the pace).** Measured on the CPU on M4's
cache (`train/caches/t2-any-rt0-9423fa83d85c`, 13,849 training windows); no GPU run yet.

| Part of a step | Before | After |
| --- | --- | --- |
| Batch building | 27 ms median, 69 ms p95, before every step (8 window files read from disk) | windows kept in memory (2.7 GiB), 0.5 ms; built on a background thread one step ahead (1.1 ms a batch) |
| Optimizer and EMA | AdamW and the EMA launched kernels per tensor | fused AdamW; one `_foreach_lerp_` |
| Norms and modulation | RMSNorm in 7 passes through float32, scale-and-shift and gated residuals in 2-3 | `F.rms_norm` (one fused CUDA kernel from PyTorch 2.8) and `torch.addcmul`; same parameters, identical results on the CPU |
| Temperature guard | nvidia-smi started in the loop every 50 steps (0.1-0.2 s each) | read on a background thread |
| Validation | a GPU sync per batch | one sync |
| Exam | 274 samples one at a time: 21,920 batch-one forward passes, about 13 min | 19 batches by input shape, 1,520 passes; each sample keeps its own seed's noise |

A median step is 21,600 tokens: 2.17 TFLOP forward and backward, about 34 ms of matrix work on the 5090, and about
4,300 operations, most of them element-wise passes over 16-33 MB tensors.

**Measured on the 5090 (10 December, `train/m4-queue/bench.json`; 300 steps on M4's cache, steps 150-300):**

| Trainer | Step | GPU load | Power | Peak memory |
| --- | --- | --- | --- | --- |
| plain PyTorch, after the pass | 56 ms | 92% | 459 W | 11.8 GB |
| `torch.compile` (`--compile`, Triton from `triton-windows`) | 34 ms | 90% | 465 W | 16.1 GB |

The GPU is the bottleneck in both (about 90% busy). Compilation costs about 5 minutes at the start of a run; the losses
match the plain trainer's. Both draw more than the GPU safety guard's 450 W 5-minute mean, at which it pauses a run a
minute in six: `--power-target 440` holds the draw instead (a short GPU idle every ten steps), at about 10% of speed.
A run is then about 35-40 min of training, about 6 min of validation, about 2 min an exam (six) and 5 min of
compilation: under an hour, against about 3 h estimated before. The queue (`train/m4-queue/m4_queue.py`) runs the six
runs and then the data jobs; a PAUSE file there pauses the running step and frees the GPU (`pause.cmd`, `resume.cmd`). Checks: the trainer gives bit-identical losses and weights
before and after (18 steps with a resume); the prefetched batches equal the inline ones; batched sampling equals
sampling alone (tests in `test_motion_t2_v2.py`, `test_exam_archetypes.py`; the PyTorch tests run in
`t2mf-native/envs/motion`, where they pass, 159 of them).

**Run 1 (10 December, 15:56-17:00, `train/m4-t2-any-release-9423fa83d85c/REPORT.md`).** 50,000 steps in 47 min at
about 40 ms a step with the power hold; best validation loss 0.180 at the last step. Best checkpoint, three seeds:
frozen D5 24 of 52 cases pass; held-out rigs 34 pass, 18 fail, 51 for visual review; held-out performances 7 pass,
4 fail, 17 for review. Humanoid strikes, jumps and runs pass on the warrior and the Forge rigs; idle, turn, wave and
walk in place fail; flap, glide and take-off pass for bird and dragon, dive and land fail; the quadruped walks, sits and
bites but its trot fails. By eye (`exam/best_frames_sheet.png`): the walks, strikes and flight read right; the
mannequin rig barely moves (the model does not carry over to it); idle leans; turn, land and trot need a look at
whether the rule or the motion is wrong. Three fixes for runs 2-6, from what run 1 showed: a batch of one clip
recompiled the model (100 s idle, step 3,143); the final exam's 225 GIFs were drawn one by one (12 min idle, now a
process pool); and the power hold now settles (one update a 50 steps from a 60 s mean) instead of swinging
380-480 W.

**Runs 2-4 and what the exam was really saying (10 December, evening).** Run 2 (balanced sampling) is the best:
27 of 52 frozen D5 cases, held-out rigs 45 pass and 7 fail. Run 3 (no D6) falls to 17: the synthetic creatures are
essential. Run 4 (no persona captions) is no worse, and its archetype numbers are no lower (unseen words 31% against 15%,
small samples): persona captions as built do not teach persona motion. Sampling with guidance 5 changed nothing (27).

Scoring the training data with the exam's own rules found the cause of the humanoid failures: 52 of 60 sampled
"walk forward" windows curve or drift (100STYLE's performers walk in circles; CMU 26 of 34), 51 of 60 "wave" windows
never raise a hand, and half the turns are under 135 degrees. The model learnt the data's meaning. The "ankle slide"
number quoted first is near-floor ankle speed, which the 5 December review found is heel and toe roll, not slide; the
walks failed for drifting and curving. Three changes, each opt-in so runs 5 and 6 stay comparable:

- `go --relabel`: humanoid walk, turn and wave labels read from the motion by the exam's measurements
  (`release.measured_relabel`): 2,846 walks become "walks along a curve to the left/right", 738 turns "turns to the
  side" (39 under 45 degrees leave), 62 waves "gestures with a hand".
- `go --contact-loss W`: the trainer weighs the clean-sample error of feet and paws on the frames the real motion has
  them on the ground (`FlowT2.contact_loss`, masks from `data.contact_mask`: walk 53% of foot frames, run 24%, flight 0).
- Delivery plants feet (`ik.plant_feet`); `exam --plant` scores that output. On run 2's best it lifted the idles
  (0 of 3 seeds to 2 of 3 on three rigs) and the frozen D5 count to 28.

Run 7 (`--relabel --balanced-sampling --contact-loss 1`) follows run 6, then M3 (T1), then the data jobs
(`train/m4-queue/after_m4.py`). Open: persona data whose motion shows the archetype; the D7 walk generator drifts
sideways (8 of 9 sampled walks); new skeleton styles (the mannequin) need copies on more rigs.

**Run 7 and T1 v1 (10 December, night).** Run 7 is the best so far: 32 of 52 frozen D5 cases, 34 with planted feet;
waves pass on every rig. The character exam fails (unseen words 15%, contrast pairs 25%, look-only pairs 0 of 5).
T1 v1 (M3) finds held-out weapons (92%) and the warrior's sword at its best step (83%), but calls the warrior's whole
body `rigid_mounted` (gate fails); T1 v2 (`go t1-d4b`) follows the data jobs.

Why the personas failed, in four parts (reviewer, with contact sheets; each fix has a test that fails without it):

- **No data for the question.** The exam asks "An ogre walks forward." on the base body; D7 says a persona only on a
  body the archetype has (`v3.persona_captions`). New recipe flag `persona_any_body`: the persona is the motion's, said
  on any body, once with the archetype's verb and once with the plain verb ("An ogre walks forward.").
- **Signs that forward walks miss.** The archetype signs pooled forward, backward and sideways walks, and lean and foot
  strike flip with the direction: 100STYLE's own forward Heavyset walks fitted the ogre 0 of 5, Zombie 2 of 8. Walking
  forward now has its own signs (`archetypes.OWN_SIGN_ACTIONS`, 5 windows at least); every archetype's forward seed
  walks fit them (ogre 5 of 5).
- **Another skeleton's medians.** Unseen words were held against 100STYLE's neutral medians, but a Forge rig's
  proportions alone read about 3.5 degrees less lean and a faster foot strike. They are now held against "A person
  walks forward." on the same body and seed, as the contrast pairs are (`exam_archetypes.held_out_score`). A kaiju's or
  a spirit's words keep the absolute test.
- **Retargeting lost the style.** 100STYLE references were moved rest-relative onto every family (`RELATIVE_RIGS`), set
  for the kaiju: onto a person, a zombie's forward arms hung and a heavyset walk lost its spread. Rest-relative is now
  kaiju-only. And planting pinned a dragged foot until the leg was straight (0.49 h behind the pelvis against the
  source's 0.18): on people, `reference.to_rig` keeps the unplanted clip when planting moves a foot over 0.1 h
  further from the root (fires on dragged and shuffling 100STYLE walks, on none of 124 Mesh2Motion walks, runs and
  idles; on a kaiju's long legs planting moves feet that far as a matter of course, so it keeps planting).
- Also: a mocap source that travels now records its travel (`source_travel_h_s`), so its caption says "forward" and its
  row is not in place. The kaiju styles had said "A kaiju walks like a chicken.", D2.1's wording for a walk in place.

**Fix plan after run 7: data first, each fix proven before GPU time (reviewer, 11 December).** Run 7's 18 failing
frozen cases, traced into the training data with the exam's own scorer (`train/m4-queue/data_audit.py`,
`data_audit.json`): what the selection offers each failing cell. Most failures are data the model never saw, or saw
wrong. Training longer helps little (the frozen count is 28 at step 20,000 and 32 at 50,000; train loss 0.06 against
0.21 on held-out rows), and the 30M network fits what it is shown.

| # | Fault (cases) | Measured | Fix | Proof before the GPU | Pass line on the GPU |
| --- | --- | --- | --- | --- | --- |
| 1 | Trot (1) | All 25 training trots fail the exam's trot rule. They are Mesh2Motion's horse "Trot", which is not a trot (diagonal legs -0.22 and -0.55, same side +0.47); the fox's Trot is (+1.00, +1.00). The release held the fox's performance out (test), so training saw only the horse's. | Trot from the fox only (`v3` recipe); the horse's clips leave the selection under `--relabel` (`release.RETIRED_REFERENCES`), and the holdout, which never empties a cell, keeps the fox's in training. | Fox trots on 6 new rigs: generator accepts 6, exam rule passes 5 (horse 0). Selection rebuilt: 22 fox trots in training, 20 pass the exam's rule (was 0 of 25). Done. | Trot case 2 of 3 seeds |
| 2 | Walk in place (4) | The exam says "walks in place"; no caption did, and run 7 fails both wordings ("walks in place", "walks") 0 of 3: data, not words. My relabel captioned all 28 in-place walks "walks along a curve" (fixed, `release.measured_relabel`, test): now 4 step in place (1 in train), 35 stand still and leave. | In-place walks from Mesh2Motion's walk cycles (no added travel): `train/d7-characters/in-place`, 97 rows on the body bank, each passing the exam's in-place rule; captioned "walks in place" by the relabel. Board passed, `ready_for_training`, in M4's recipe. | Relaxed and happy walks pass the exam's in-place rule 15 of 16 (cautious 0 of 8: left out). Done. | 3 of 4 rigs |
| 3 | Idle (3) | 3,066 idle rows all pass the exam rule, but say "stands idle"; the exam says "stands still" and no idle row has a paraphrase. | Verb paraphrases for every action (`taxonomy.VERB_PARAPHRASES`, added by the release under `--relabel`, read by the cache per row): M4's selection had no paraphrase at all (0 of 20,062 rows; only D1's datasets had a paraphrase file). Built 11 December. A wording test with held-out phrasings should replace the idle prompt's role, since "stands still" is now a training wording. | Run 7, unchanged, CPU (`m4-queue/poc_model_side.py`): "stands still" 0 of 3 seeds on the warrior and on forge-l1-01, "stands idle" 3 of 3 on both. The wording is the whole failure. Done. | 3 of 3 rigs |
| 4 | Dive (2) | No dive in training at all (bird, dragon). | `creature_edits.dive` on each family's glide: nose down, a path falling 1.5-2.5 h, ending airborne; `train/d6-v3-dives/{bird,dragon}`, 60 rows each, all passing the exam's dive rule. Board passed, `ready_for_training`, in M4's recipe. | Prototype 6 of 6 per family; its nose pitched up (the rule does not read pitch). The edit's own check now asks the nose down (test fails on the sketch's sign); contact sheets show it. Done. | 2 of 2 |
| 5 | Mannequin (7) | Its top joint is a ground-level control bone above the pelvis; 800 of 800 sampled human training clips have the pelvis on top. It barely moves (forward 0.10 h). | A body-less control bone at the ground above the pelvis is folded out for sampling (`train._request_batch`) and put back at rest by `features_to_clip`, carrying the root path (`motion_features.control_root`); every caller works unchanged. Through the exam's own path on the unmodified rig, run 7 then walks 2.54 h (1 of 3) and runs (3 of 3), as with the pelvis put on top by hand (`m4-queue/poc_control_root.py`). Jumps still fail: a second cause remains. | Run 7, unchanged, CPU: with the pelvis on top the mannequin walks (forward 0.02 h to 2.57 h; 1 of 3 seeds pass) and runs (1 to 3 of 3); jumps still fail (0 of 3), and its run is fast (6 h/s): the layout is the main cause, not all of it. Done. | 5 of 7 |
| 6 | Turn collapse, sideways drift (3) | Training turns pass the rule 36 of 40; the collapse is mid-turn pose, the drift is D7's synthetic walks (8 of 9 drift). | Measure the D7 walk generator's drift and fix it there; turn: look at the collapse frames. | Not yet. | 2 of 3 |
| 8 | T1's warrior gate | T1 v2 learns D4's statues (held-out weapons 91%, statue bodies rigid 10-20%) but flips on the welded warrior: at step 2,000 the sword 57% and the body rigid 54%, at the end 0% and 97%. The warrior is unlike D4's statues. | Statue-style training examples made like the warrior (one welded game mesh, weapon fused in). | A held-out welded statue of that kind, scored by T1 v2 as it is, should fail like the warrior; then the new examples. | Warrior gate |
| 7 | Release holdout | A cell's only correct performance can go to test (the trot). | The holdout already keeps one train performance per cell; it kept the wrong one. Wrong references are retired (row 1), and `m4-queue/data_audit.py` lists cells whose train rows fail their rule. | Rerun the audit after run 9's data. | (data check) |

**Safety net (11 December, the owner's go for "run 8's end, run 9, then decide").** `forge_motion.animate`: the
model's samples, each scored by the exam's rule for the action; when none passes, the action's library clip (the v3
generator: a CC0 Mesh2Motion reference on the rig), scored by the same rule; never a clip that fails a rule. Library
alone, no model (`m4-queue/poc_library.py`): walk, walk in place, stand still, run, jump, turn and strike pass on all
four frozen humanoid bodies, mannequin included (28 of 36); wave (its source raises no hand by the rule) and fall (no
library clip) rely on the model, which passes wave on 4 of 4 and fall on 3. Decision lines for run 9: at least 44 of
52 frozen cases, and walk, strike, run and jump on all four humanoid bodies; run 8's character pairs above 25%, else
characters move to a style lookup (archetype to its 100STYLE seed style) instead of more training.

**Run 8 and the walk cell (11 December).** Run 8 (persona styles): 31 of 52 frozen cases (run 7: 32); character
pairs 12.5%, under the 25% line, so characters move to a style lookup. Its pictures showed why the character exam
could not pass: on the plain L1 body every walk is hunched, "A person walks forward." included (lean 33 degrees; run 7
29), while the warrior leans 10. Two data causes, fixed before run 9 (stopped in its cache build, no GPU used):
the walk forward cell had about 100 rows saying "A person walks forward.", some of them hunched (100STYLE styles D2.1
files as neutral, and the persona set said them plainly: now each says its style as D2.1 does, 0 plain); and the
exam's walk measure took "forward" from the hips at frame 0, which swing each step, so straight synthetic walks read as
drift (14 of 60 passed; 53 of 60 with the facing averaged over the first second, `exam.FACING_WINDOW_S`) and the
relabel had called them curves. Re-scored from saved clips the measure changes little for the models (run 7 31, run 8
32): their walks do drift. New `train/d7-characters/plain-walks`: 86 straight neutral walks and 154 idles on the body
bank, each passing the exam's rule.

**Run 9 and the decision (11 December).** Run 9 (all the fixes above, plain walks): 39 of 52 frozen cases (run 7
32), unseen rows 66 pass and 14 fail. Gains: dives 2 of 2, idle 4 of 4 bodies, fall 4 of 4, the mannequin runs,
falls, turns, waves and strikes. It misses the agreed line (44 of 52, and walk, strike, run and jump on all four
humanoid bodies): walk forward passes on 1 of 4 (the model walks straight but 4-22 degrees off its facing, a crab
walk; training walks are within 1.6 degrees), the mannequin's jump fails, and slither and the dragon's landing slipped.
Characters: contrast 25%, unseen words 31%. By the owner's rule, training stops here. The product uses
`forge_motion.animate` (the model's sample when it passes the action's rule, else the library's clip, which covers
walk, walk in place, idle, run, jump, turn and strike on all four bodies); characters move to a style lookup. The
library also covers slither, both landings, trot and the quadruped walk on the frozen creature bodies, and dives (the
family's glide dived). Delivery turns a forward walk's path to the body's facing before planting the feet
(`deliver.align_travel`, `finish_for_delivery`): on run 9's saved clips the walk then passes 3 of 3 seeds on all four
humanoid bodies (sampled: 1, 0, 2 and 1), runs stay 3 of 3, and the picture shows a walk going where it faces.

**Characters by style lookup (11 December).** `forge_motion.characters`: the prompt's character word (the lexicon's
words, gendered words and held-out words; the longest wins) gives the archetype; walks and idles come from its 100STYLE
seed styles (`learn.synth.style_library`, moved out of the persona-style build), other actions from Mesh2Motion recipes
it is a persona of; each clip is accepted by the generator, aligned and planted as delivered, and must pass the
action's rule and, for a walk, differ from a plain walk on the same rig the archetype's way. `animate` tries it first
for a humanoid prompt that names a character. On the character exam's plain body (`m4-queue/poc_characters.py`):
unseen words 50-67% (the model: 31%; the bar 70%), character pairs 2-3 of 7 by the exam's rule (the model: 25%; the bar
90%). Pictures: the zombie holds its arms out and shambles, the knight marches, the goblin crouches, the ogre holds its
arms out, the elf steps lightly, the plain person walks; they read as six different characters. The pair rule (the
first character's signs against the second's, two thirds of 8-11 qualities) is blunt for two styled walks; it is
reported as it stands.

**The command (11 December).** `python -m forge_motion.make_motion --rig RIG --prompt "..." --out OUT [--run RUN]
[--glb]`: a frozen exam rig, a spec JSON or a Blender file; the action read from the sentence (keywords, "in place", a
character's own verb such as "lumbers"); every clip through `animate`. Live with run 9 on the GPU, 2-10 s each: "An
ogre walks forward." on the warrior (character, big steps), "The warrior swings a sword." (character, strike, textured
GLB exported and reimported cleanly), "A person walks forward." on the mannequin (model, path aligned; one leg kicks
far back in the last frames: it passes the rule, its quality is marginal), "A person walks in place." on forge-l1-01
(library), "A dragon dives through the air." (model, nose down), "A cyclops lumbers forward." (the ogre's walk).

**D7 in the Studio (11 December).** `[stages.D7] motion_source = "checked"` (base.toml, the default): the D7 chain first
runs `forge_motion.studio_motion`, which reads the D5 rig from its Blender file (`reference.export_blend`,
`deform_only`, `load_export`) and hands idle, walk, attack and death over through `animate` (the character the spec
names, the trained model when `motion_model_run` is set and `[workers.motion]` names the motion environment, then the
library); `retarget_humanoid_motion.py --checked-clips` bakes them onto the same armature; everything after the four
actions (grip, equipment, renders, review, surface, sprites, Unity) is unchanged. `"donor"` keeps the old retarget. The
hand-over never mirrors (`make_variant(allow_mirror=False)`; the random draw is kept, so data builds do not change),
and `animate(accept=...)` takes the asset's own check: the attack must swing in the weapon's hand, measured against the
chest. Live (`train/m4-queue/live-d7`): the Mesh2Motion human, remeshed and posed as D3 hands a character over, rigged
by the app's own `blender.propose_short_biped_rig`; the checked worker gave the warrior's idle, walk and strike and the
library's death; the bake ran in Blender and its renders show the skinned body standing, walking, striking and falling.
The chain then stopped at the existing weapon-grip step in both modes ("no geometry past the weapon hand bone": the
rigger runs the hand bone to the fingertips), a limit of the grip step on this body, not of the motion. First caught
live: a mirrored variant put the sword in the left hand (fixed as above).

The grip step then gained a fallback (`socket_grip_v1`): with no finger branches past the hand bone it attaches the
weapon to a grip socket on the hand bone, blade forward and a little up in the rest pose, fingers not curled, and says
so; the equipment binding gate still checks the weapon follows the socket in every action. With it the live D7 chain
completes in checked mode (exit 0): checked clips, Blender bake (hand positions equal the clip's to the millimetre),
weapon, key-pose boards, and the Qwen mediator ("uncertain": idle, walk and strike acceptable; the library death's
mesh compression flagged; digit wrapping cannot be judged). Visual: the strike swings from behind the body across it;
the sword sits a little past the visible hand on this body, where the rigger's hand bone overshoots the fingertips.
Fixed on the way: the checked report's licence (100STYLE CC BY 4.0, Mesh2Motion CC0, model output) and per-clip
provenance, and the review's source-weapon field.

The run then went on through texture (SDXL surface master, Qwen "ready_for_final_render") and sprite render, and
stopped at sprite packaging: two walk directions under the luminance gate (26.95 and 27.89 < 28). The pictures gave two
causes, neither the gate's. (1) The checked walk kept its travel, so the camera framed the whole path and the body came
out small and off-centre; the donor clips the sprites were built on are in place. `studio_motion` now hands the idle
and the walk over as loops (`deliver.best_loop`), the walk in place (`deliver.in_place`) with its ground speed recorded
(`ground_speed_m_s`, for the game to move the sprite), and checks each loop, played twice, by the rule of what it is
now (`walk_in_place` for the walk); a loop that fails is not handed over. (2) The sword floated beside the hand
because the hand bone was 30-37 cm outside the mesh. **D4's rig is a fixed template** (`bounded_short_biped_proportions_v1`,
box fractions for the "stylized chunky heroic figure in a neutral A-pose" the D1 prompt asks for): on a realistic
human its shoulders sit at 0.70 of the height instead of 0.79 and its wrists at hip height, so the hand and wrist
bones got no skin at all. For the live run the arms were fitted through D4's own bounded correction channel
(`landmark_adjustments`, |value| <= 0.20 of the box; measured from the mesh by `live-d7/fit_arm_adjustments.py`):
every arm joint then lies within 2 cm of the surface and the hand and wrist carry skin. Open, for realistic bodies
(elves, tall humans): D4 should measure the arms from the mesh rather than the box, with held equipment kept out of
the measurement (an arm's farthest vertex can be a sword tip), or ask the 9B for the same correction it can already
make. Also note: the adjustment bound is checked in Blender's float32, so 0.20 itself is refused (use 0.199).

With both, the live chain (`live-d7/chain5`) runs through every stage up to Unity: checked clips (the walk a 1.5 s
in-place loop at 0.55 m/s that passes `walk_in_place`, the idle a 2.9 s loop), Blender bake with the sword in the right
fist in every key pose, SDXL surface (Qwen "uncertain": 2.35% of the body's vertices got no paint), sprite render and
packaging (every direction passes; the walk's darkest frame 30.9, was 26.95) and the Qwen sprite review
("ready_for_unity_candidate"); the Unity smoke bundle is built. Unity's batch check stops on the editor's licence
("No valid Unity Editor license found"): the owner activates Unity once in Unity Hub, then the chain is rerun or the
bundle's result is handed back (`--unity-result`). Visual: the strike reads in one of the ten sprite frames (the
clip's lead-in and recovery fill the rest); the library death falls backwards with its legs thrown up, and Qwen flags
its mesh strain (edge ratio 6.6).

Order: 2 and 3 are caption and recipe changes; 1 and 4 regenerate D6 cells; 5 is a reader change with its own test;
they go into run 9 together with run 8's outcome. Each is proven on frozen inputs first, as above.

The persona set is data plan 11E, "Persona styles": 1,258 clips, board passed (2 rejected), `ready_for_training`,
in M4's recipe. Queued (`train/m4-queue/next_run8.py`): run 7 re-scored with the
corrected exam, then run 8 = run 7's recipe with the persona set and the regenerated kaiju styles, once both are
`ready_for_training`.

**Ready (9 December, evening).** The boards are decided (data plan 11E, "Board review") and every source is
`ready_for_training`. The selection `train/releases/t2-any` is built and checked from 20 datasets (the intake and the
kaiju's 100STYLE walking styles joined): 18,992 train, 3,277 val and 3,033 test windows. M4 waits only for the owner's GPU go. The owner chose keyframed motion as the default style for game
characters, and UAL1 stays benchmark-only.

| Run | Command | What it answers |
| --- | --- | --- |
| 1. base | `go t2-any --release` | M4's gate |
| 2. sampling | `go t2-any --release --balanced-sampling` | Do performance weights (1/sqrt(n), data plan 11E) help the thin cells? The better of 1 and 2 is the recipe for the rest. |
| 3. without D6 | add `--skip-datasets d6-v3` (the fills too) | M4's rule that D6 must win on its target cells (≥ 60% blind) and lose nowhere |
| 4. no personas | add `--no-personas` | Do persona captions help the archetype exam? |
| 5. no props | add `--no-props` (masks training, validation and sampling) | Do prop inputs improve held items? |
| 6. paired props | add `--paired-props` | Does an item-and-hand token fix swapped hands (sword left, shield right)? |

- **Gates:** M4's row in the roadmap. Add the archetype exam: held-out words ≥ 70% inside their range on 2 of 3
  sampling seeds, contrast pairs ≥ 90%, held items 100%. Add `creature-turn-v1` and `hit-v1` for the creature
  families' turns and hits.
- **Order:** 1 and 2, then 3 (the gate needs it), then 4 to 6. The 120M run follows only if 31M passes.
- **GPU:** about 6 hours for the six runs after the performance pass (measured step; about 18 hours before).
  - Before each run, check the GPU: WSL (Afterimage) idle, and Strata's 29 GB released.
  - Every run is capped at 400 W through `for fun/gpu-safety`.
- **Data first.** `go t2-any --release` is one command (`--skip-datasets` works with it). It builds the release selection of the
  chosen datasets itself, into `train/releases/`, from [data plan 11E](data-curation-plan.md#11e-release-corpus-and-contact-data-9-december),
  and rebuilds it when a source changes. There is no second approval: it refuses while any source board is not
  `ready_for_training`, so the owner's board decisions are the only gate. It keeps the native rigs for the first release comparison
  (to keep fixture copies out of the rig holdout) and records the selection, audit and build settings in the cache.
- Release checkpoints use the D5 family rules on the frozen rigs and on one native window per family, action and
  holdout type. The report records checks by seed and sends unruled cases to visual review. The training checkpoints
  use the first seed to limit the cost of the comparison, and the best checkpoint uses all requested seeds. A CPU
  replay scored 169 native references and ten saved outputs on the frozen rigs. Of the 169 native captions, 155
  match training captions exactly, so the approved open prompts remain necessary for testing new instructions.
**Not yet built.**
- The kaiju's 100STYLE styles: trialled on 9 December (data plan 11E). The retarget runs; the walks need straight 4 s crops,
  the tail needs handling, and the rows need 100STYLE's CC BY rights.
- Winged humanoid, digitigrade legs, blob, tentacled (designed in data plan 11D).
- The card's measured motion checks, until a motion model runs in D7; composites.
- Floating punches came back on 9 December with the pelvis twist damped (`Recipe.damp`).

**Fixes found on the way.** Each has a test that fails without it.
- A floating row had no body id, so the verifier refused all 289 rows.
- A held item the verb already names is not said twice: "slashes with two swords", not "..., holding a sword in the
  right hand and a sword in the left hand".
- A "like ..." phrase follows the direction: "walks forward like a zombie".
- A persona never repeats its own style: "A zombie rises from the ground", not "... like a zombie".
- Gendered words ("queen", "old woman") go only on a body that records the sex. The 100STYLE performer's sex is not
  recorded.

**Women and men.** A female character's motion comes from her body's proportions (the asset) and from sources that
record the performer: Mesh2Motion's `walk-female` and `run-female`, ACCAD's Female1, and 100STYLE's performer. A
caption says "a woman" only where the source records it. No gait rule is invented from gender.

**Owner decisions.**

1. The default animation style for game characters: decided 9 December, keyframed game style; mocap when the brief
   says "realistic".
2. The GPU go for C2's 9B work and for C3, when the Afterimage campaign allows.

#### Props and timed contacts (9 December; parked until after M4)

**Built:**
- `--paired-props` adds a token for each item-and-hand pair. Summed category and hand embeddings gave the same input when
  a sword and shield swapped hands. It is M4 run 6.
- The landing exam measures feet against the world floor (`land-v2`). The rest pose's floor was wrong once the cache moved
  the bind pose, and all 120 saved bird and dragon landings pass on replay.

**Evidence from the paired trial** (`build/forge-motion-pairs-20261209-v1/`):
- Shields on both arms and two staff clips exported to GLB and kept rigid attachments through Blender reimport.
- A staff plant held its tip within 1 mm from frame 45 to 59, then lifted.

**Parked design**, for after M4 shows whether prop tokens help at all. The path from brief to timed motion goes through the
Character Card (intent), the Behaviour Sheet (parts bound to the rig: owner joint, grip, attachment) and the MotionProgram
(phases and timed contacts with their target frame). T2 would get a token per bound item and optional phase inputs, and the
existing IK would solve plants and grips before export. The first trial must pass a reference clip and fail four faults:
- a wrong hand;
- a sliding tip;
- a late release;
- a broken transition.

Only then compare current tokens, per-item tokens and timed contacts on the same rigs and seeds.

### General-purpose joints, deformation and motion: 1 December priority addendum

**Goal.** Preserve the approved asset while producing a useful, editable, anatomically or mechanically appropriate
rig, including fingers where the source geometry supports them. Start with reliable joints and deformation; then
add compatible existing motions, motion editing and a bounded AI-guided improvement loop. Support non-humanoid
creatures and rigid articulated objects as distinct families, without forcing a human skeleton onto them. A single
image can hide joints and fingers; infer only candidates, mark uncertainty, and provide a correction or an explicit
unavailable result rather than claiming to recover invisible detail perfectly.

**Implementation checkpoint, 1 December.** D4 now writes typed joint-proposal evidence and sends its limitations to
the reviewer, including normalized surface-proposal distances, unverified fingers and possible equipment-in-bounds.
These are diagnostic observations, not a qualified joint detector or deformation gate. The biped worker refuses
unsupported deformable anatomy instead of silently applying its skeleton. Motion and sprite review use the configured
reviewer endpoint, and the motion catalog supports action/family search, optional metadata and SHA-256 validation.
Detailed finger placement, compatible non-biped rigging, dual-weapon motion, motion import UI, the repair loop and
the sorceress end-to-end result remain open below; do not describe this checkpoint as their completion.

**Articulation kernel checkpoint.** The first version now has typed joint hierarchy and motion-contact contracts,
CPU forward kinematics for fixed, revolute and prismatic joints, and edge-strain measurements. Blender's rig probes
record those measurements and the retarget adapter scans every integer frame and renders the worst measured frame.
A replay on the saved diagnostic
warrior found 14,605 edges beyond twice their rest length at attack frame 15, matching the independent audit. These
metrics are diagnostic and their acceptance thresholds remain uncalibrated. Joint fitting, region-aware binding,
ball-joint solving, actual motion optimization, nonhuman workers, and a successful end-to-end run remain open.

**Warrior weight-smoothing probe.** A copy of the diagnostic nearest-bone rig was smoothed for 20 iterations and
compared with the original at the same shoulder/elbow pose. Edges stretched beyond twice their rest length increased
from 7,199 to 8,649, while their share of total rest edge length increased from 2.43% to 2.50%. The 99th percentile
of absolute edge-length change fell from 5.20 to 2.21 and compressed faces fell from 20 to 6. Both images still show
large sheets of visibly stretched geometry. Smoothing is not a qualified fix. The two diagnostic checkpoints,
`rig-comparison.json` and `rig-weight-comparison.png` remain in the warrior test workspace. The saved Studio run
remains failed at D4. A region-aware binding or qualified learned rig proposal remains necessary.

**Warrior part and joint fitting probe.** The next controlled replay marked the blade, back panel, hand grip and
shoulder attachment on calibrated front and side renders. The blade and panel share a connected surface with the
torso on the raw and cleaned mesh. With the annotated attachment areas excluded, neither part seed had a mesh path
to the protected torso seed. This local test supports independent ownership for those two region cores. It leaves
the accuracy of the attachment boundaries and other possible bridges open. The binding code expands the seeds up to
the attachment and rejects a region that reaches protected body. It holds the resulting 2,740 blade vertices to the
hand and 3,798 back-panel vertices to the chest while blending the remaining weights along mesh edges. A second
variant also refits the skeleton using manually marked joint centers. All variants use the same source mesh and
linear skinning. The relinked diagnostic matched the saved rest coordinates within `1e-7` mesh units.

| Test | Original fallback | Region binding, same joints | Refitted joints and region binding |
| --- | ---: | ---: | ---: |
| Shoulder and elbow | 2.430% | 2.226% | 1.225% |
| Hip and knee | 0.719% | 0.386% | 0.067% |
| Idle, worst frame | 0.584% | — | 0.003% |
| Walk, worst frame | 2.257% | — | 0.345% |
| Attack, worst frame | 5.077% | — | 2.863% |
| Fall, worst frame | 4.773% | — | 1.927% |

Values are the share of measured rest edge length stretched beyond twice rest length in the worst evaluated frame.
At attack frame 15 no edge wholly inside either locked region doubled, and each region's maximum edge ratio was
below `1.00005`. Grip and torso transitions still distort in the motion preview. This is a one-mesh diagnostic using
manual marks, provisional joint locations, and the existing donor. It omits the production grip check. The combined
variant changed the initial body weights as well as joint positions, so the improvement cannot be assigned to joint
placement alone. See `rig-part-probe/warrior-comparison.png`, `bind-comparison.json`, `ownership-check.json` and
`motion/diagnostic_report.json` in the saved warrior workspace.

**Production decision.** Carry a hash-bound part and attachment map from D2 through D7. For animation-ready briefs
keep identifiable equipment and rigid parts separate where generation permits. When a source arrives fused, locate
the intended attachments on calibrated views, expand trusted surface seeds, and flag paths beyond those attachments.
Repair a real bridge locally or ask for a corrected boundary, then preserve part boundaries during weld and remesh.
Fit the skeleton from independent joint observations on those parts and solve weights subject to ownership and allowed
influences. Run shoulder, wrist/grip and leg probes before retargeting. A failed pose produces a located request for
reconstruction, joint fitting, binding, or contact repair according to the evidence. Keep learned riggers and the
reviewer as proposal sources. Use measured rest shape, rigid-part integrity, contact, and deformation checks to select
the result. Automatic part and joint observations, boundary repair, and grip/foot-contact solving are still required
before replacing the live D4 worker.

**Warrior live attempt, 1 December.** The text-generated reference was inspected and reused in a guided run after
brief/requirement bugs caused spurious retries. InstantMesh produced a fragmented, incorrectly oriented mesh;
the same reference with TRELLIS.2 produced a recognizable body and sword with an extra back panel. Blender cleanup
iteration 2 passed the topology gate, but D4 failed: bone-heat weighting assigned no usable weights. An isolated
nearest-bone diagnostic produced normalized weights and passed the current numerical stress checks, yet the shoulder
stress visibly stretched geometry into sheets. The normal D7 grip check then failed because it found no geometry past
the weapon-hand bone. A separate unqualified motion probe, with no approved export and without grip validation,
rendered idle, walk, attack and death samples; attack and death visibly deform badly even though the weak retarget
numeric check reported true. Fix joint fitting, segmentation, skinning and independent deformation evidence before
claiming end-to-end animation. Evidence and local logs are in `t2mf-native/warrior-motion-test-20261201`, including
`rig-diagnostic`, `motion-diagnostic.log` and `motion-probe/UNQUALIFIED_motion_keyposes.png`.

**Why this is a priority.** The saved sorceress `asset-20261201-174759-61a03` contains a staff and a sword in its
saved D3 and selected D4 previews. D7 is blocked by the existing one-right-hand-weapon contract. In diagnostic
replays made before this plan, simply allowing two weapons led the grip heuristic to interpret large mesh branches
as fingers; another candidate passed numerical checks but produced visibly twisted attack and collapsed death
poses. The 9B visual review and mediator also rated the visibly bad poses favourably. Reducing motion amplitude
made them less extreme but did not establish a correct rig. The selected rig's approximate 1.96 m height and
reported palm/toe proposal distances of about 0.23/0.44 m merit investigation; the reports do not by themselves
prove the corresponding joint locations are wrong. Equipment influencing overall bounds, uncertain landmarks,
rest-frame/retarget mismatch and skin ownership are plausible interacting causes to isolate, not yet individually
proven causes. Preserve the D3–D6 assets and decisions; do not turn off the existing D7 restriction until a
replacement is qualified. An unvalidated experimental relaxation was removed.

A separate fresh humanoid trial did not reach rigging: after a D2 review routed it back, its latest concept
candidates were all unselectable because of cutout failures, and it stopped awaiting review. This is an independent
end-to-end blocker: bounded retries must change the relevant cause or stop with a useful recovery action, rather
than consume attempts and then present no selectable result. The existing motion-review client also needs to use
the configured endpoint; do not assume a 9B model is reachable at a hard-coded server address.

#### Adaptive mechanical synthesis: implementation status and remaining work

The supplied universal articulation proposal is a research roadmap, not a completed feature. Keep the existing
`text2model_forge.articulation` package as the shared kernel instead of introducing a duplicate AMMS representation.
Learned, component-first and adaptive approaches must remain separately benchmarkable providers; their code and
weights need independent availability and license checks. None is qualified by the work below.

##### Four methodologies and the comparisons we owe

*2 December: the results below are evidence. The plan of record for motion is now
[Any asset, any motion](#any-asset-any-motion-2-december), which reframes A–D.*

The goal is an editable, animation-ready asset from a brief, image or existing mesh, with optional reference
motion. This work must produce **actual artifacts and visual results**, not mock renders, model-shaped placeholders,
or a success report based only on installation or inference completing. Treat hidden anatomy, fused surfaces,
joint limits, contacts and ambiguous motion as explicit hypotheses. The three main construction strategies below
are distinct; video-guided reconstruction is a fourth, optional motion provider that can be paired with any of them.

| Method | What it must actually do | Current status and evidence |
| --- | --- | --- |
| **A. Learned geometry and articulation** | Run Rigel3D from an image to a mesh, skeleton and skin weights; convert and inspect its graph, render joints/weights and test motion. If unavailable, report the existing geometry plus UniRig skeleton/skin as a separately labelled fallback, not joint geometry generation. Check model and asset terms. | Real UniRig fallback inference produced a 34-bone skeleton and skin weights on the unchanged-topology frozen warrior, then an unqualified single-joint GLB reimported with moving vertices. It did not generate the geometry, identify fingers individually, validate grip or demonstrate a full action. The earlier 28-bone simplified-mesh trial damaged topology and remains diagnostic only. Rigel3D has not yet been run. |
| **B. Component-first construction** | Generate or segment separately controlled body/equipment/membrane components; establish semantic correspondence, register their coordinate frames, fit and bind the deformable body, attach rigid parts, and test representative motion. PartCrafter is an experimental geometry provider, not a complete rigging solution. | Real PartCrafter inference ran twice on the same saved warrior concept: three parts in **34.9 s** and four parts in **59.4 s**, excluding setup and rendering. Both are unqualified static geometry. The first has a very small, detached head; the second has separated body/leg pieces and unclear weapon fidelity. Four-view renders and original outputs are in `C:/Users/oneye/t2mf-native/amms-three-methods/`. |
| **C. Adaptive mechanical synthesis** | Infer and refine a semantic mechanical graph, constraints and skinning; compile a bounded motion program, run controlled probes and optimize candidates using numerical evidence and a structured local VLM. Revisit the graph or source component when the failure is structural; keep hard checks authoritative. | The shared kernel, sampled contact/target search, reviewer-guided restart and deformation diagnostics exist. A single-shoulder diagnostic generated renders and an **unqualified** animated GLB, reimported with 21 bones and moving vertices. The rig was manually fitted, its axis is unverified, and this is not a full action or automatic character rig. |
| **D. Video-guided inverse motion** | Given a separately sourced motion video and a qualified or explicitly experimental rig, track time-aligned landmarks with confidence, handle camera/occlusion ambiguity, fit constrained 3D trajectories, and retarget/verify. Compare it as a motion provider with C and donor clips on the same rig. | Planned; no video tracking, fitted animation or video-guided local test has been completed. Do not present generated reference video as ground truth or infer unique 3D movement from a single view. |

**Source-quality blocker observed in this comparison.** The saved warrior concept itself contains large missing
regions around the legs and a green background patch before the new PartCrafter attempts. That can propagate into
geometry and motion. Preserve the original image and its mask; investigate source/cutout quality separately, repair
or regenerate it as a new version when supported, and repeat with both the unchanged original and corrected input.
Do not attribute every bad body part to the downstream provider without this control. A single concept and one seed
cannot establish the comparative quality of either provider.

**9B review failure.** A five-image local `qwen3.5:9b` comparison recommended rejecting both component candidates,
but also claimed that the source image lacked a head and sword, both plainly visible in the input. Its diagnosis
therefore cannot establish which observed defects belong to which image. Preserve `component-review-9b.json`, test
single-image grounding and labelled multiview ordering, and fix or route uncertain evidence before letting this
review trigger automatic changes. Its proposed regeneration is a hypothesis, not validated improvement.

**Learned-provider preprocessing failure.** Reducing the frozen warrior from 203,568 to 50,000 faces using the
UniRig-style simplification produced 203 duplicate triangles and 271 connected components from a single watertight
source; Blender warned about the exported mesh. The original 100,925-vertex mesh remains unchanged. The experiment
now records source/result topology and rejects new duplicate faces, lost watertightness or increased component count.
The subsequent original-topology UniRig trial retained one watertight component and no duplicate faces; its 31-frame
single-joint probe had a worst-frame `0.313%` measured rest-edge-length share above 2×. The reimported GLB contained
34 bones and moving vertices. A separate, manually authored six-joint walk-like diagnostic on the same rig reimported
with moving vertices; it is not a learned or verified walk. Across its 31 samples, a manually marked blade core had
a worst rigid-fit RMS residual of `0.025%` of its bounding-box diagonal, while the marked back panel reached `0.86%`.
The blade is not exactly rigid and the panel is visibly more deformable by this measure; these masks and thresholds
are not independently qualified. These measurements do not qualify motion, fingers, contact or appearance. Do not
compare the 50k-face result or this original-mesh trial numerically against the manually fitted adaptive rig as
though their joint axes and pose programs were identical.

**Experimental protocol and deliverables**

1. Freeze the source image, source mesh, reference video or motion, concept/requirements, provider and model revisions,
   seed, settings, hardware, and licenses. Store input and output hashes, exact commands, timings, peak VRAM, logs,
   all candidate reports and reasons for rejection. Do not overwrite the user's existing run or approved assets.
2. **Controlled rig/motion track:** use the same frozen mesh and a known-good rig where a method supports them;
   separately compare geometry-to-rig fallback, component repair and adaptive probes. Rigel3D generates its own
   geometry, so it cannot be represented as a same-mesh test; label that distinction explicitly. Video tests use
   the same target rig and a pinned, legally usable reference clip.
3. **Image-to-asset track:** provide the same image and brief to A, B and C where supported, and retain every
   regenerated geometry. Use the video provider on compatible resulting rigs rather than pretending it is an
   independent image-to-mesh generator. Include the incumbent as a separately labelled baseline.
4. Start with the frozen warrior plus a known-good controllable rig and one nonhuman or mechanical control; then
   expand to warrior, rat, dragon, spider and an unseen creature, three seeds and three requested motions per
   family. That is 45 cases per applicable strategy, or 180 for four applicable strategies before the additional
   baseline and ablations. Record unsupported cases instead of replacing them with fabricated outputs.
5. For each real output, provide the reference image, comparable front/side/back views, skeleton and influence
   overlays, hand/prop close-ups, a frame strip and playable motion where motion exists, the editable asset and a
   reimported GLB, plus a compact scorecard. Render every strategy with documented cameras, time samples and
   normalization; do not imply independently generated shapes have vertex correspondence.
6. Measure actual skeleton and landmark errors where labelled truth exists, coverage and uncertainty, rigid-part
   residual, edge/triangle distortion, weight leakage, grip, joint limits, self-intersection, contact/foot slip,
   action adherence, texture and identity preservation, runtime, memory and reviewer calls. Calibrate thresholds
   on positive and negative controls; report unmeasured checks as **unknown**. Evaluate actual exported frames,
   including intermediate poses, and independently inspect video, hands and attachments.
7. Supply the 9B reviewer with synchronized views, target/action, camera and coordinate context, localized metrics,
   concise attempt history, accepted constraints and available typed operations. Require it to propose a bounded
   causal change or a structural escalation; preserve its diagnosis, rejected/accepted attempts and evidence.
   Run deterministic checks on each candidate, never let the model relax hard limits, and compare reviewer on/off
   against the same budgets. An independently evaluated improvement, not a model's own approval, is the result.
8. Report baseline and ablations separately: known rig versus inferred rig, original versus corrected source,
   fixed versus region-constrained binding, donor versus adaptive versus video motion, and reviewer on versus off.
   Use independent visual labels and held-out assets; do not claim universal movement, finger accuracy, physical
   plausibility or faster accepted results until measured. Preserve static assets as linked animated revisions.

**Built 1 December:** a typed, bounded cross-entropy search over explicitly supplied revolute/prismatic joints,
smooth single-transition trajectories, sampled world-position contacts and numerical position goals. Every
candidate, constraint residual, input digest and seed is recorded. A structured reviewer can suggest a restart
center; it cannot change the rig, joint bounds, target, contact tolerances or budget, and its candidate is selected
only if it improves the deterministic comparison. Reference linear-blend skinning and rigid-transform residuals
help measure known geometry and weights; single-joint probes report stretch and supplied rigid-region residuals
without inventing pass thresholds. The Blender adapter can extract rest-bone transforms, with joint types,
axes and limits fixed or explicitly provided; it does not infer or certify anatomy. The command-line control and
optimizer are experimental and do not qualify GLB or motion appearance or change Studio's D4–D7 gates. A separate
diagnostic renderer can export an explicitly unqualified single-joint GLB and render a frame strip for inspection.

**Quick evidence:** an artificial one-hinge control reached its target; an impossible contact was rejected. On
the existing manually refitted warrior, the Blender adapter exported 21 bones and, for one diagnostic shoulder
rotation, joint positions agreed with Blender within `3.1e-7` scene units. A target generated from that same graph
was reached within `7e-6` units, and the local `qwen3.5:9b` returned a valid restart that did not improve the
numeric result. Reference skinning agreed with Blender for all 100,925 vertices in that pose within `1.5e-7`
scene units. The same shoulder probe recorded `0.244%` of measured rest-edge length above twice its rest length;
the manually marked blade and panel cores remained rigid. These are consistency controls on an unqualified rig,
not independent proof of joint locations, skinning, physical contacts, visual quality, or a successful end-to-end
animation. The raw evidence is under `C:/Users/oneye/t2mf-native/warrior-motion-test-20261201/rig-part-probe/amms-kernel-check-20261201/`;
the saved source asset remains unchanged.

**Remaining milestones**, in dependency order:

1. Freeze real inputs, establish repeatable per-region deformation, grip, collision, performance and independent
   visual baselines; create known-good rigid, biped and non-biped controls. Keep negative and ambiguous examples.
2. Complete the mechanical contract: explicit frames and scale, bounded ball joints, semantic parts, attachments,
   graph/weight hashes, uncertainty, collision proxies, motion phases and contact semantics.
3. Build calibrated multiview anatomical/part evidence, candidate graph fitting and active individual-joint probes.
   Fit body and equipment jointly; do not treat manually annotated diagnostic masks as automatic perception.
4. Connect region-constrained binding, actual Blender weights and rigid attachment transforms to a frozen mesh;
   test rest preservation, forbidden influence leakage, grip and multi-view stress poses, including fingers.
5. Integrate one licensed and locally runnable learned geometry/rig provider and a separately measured fallback;
   implement component-first assembly as another real provider, checking correspondence and fused components.
6. Extend motion programs beyond one transition: phase/spline/oscillator primitives, compatible motion retrieval,
   retargeting, contacts and IK. Diagnose structural versus trajectory failures, preserve all evidence, and compare
   bounded reviewer edits against independent measurements rather than the optimizing reviewer alone.
7. Add optional physics and video-reference providers after the kinematic path works; verify geometry, collision,
   contact, reimported GLB and engine compatibility independently. Dynamic simulation cannot itself prove them.
8. Only after reliable baseline optimization, evaluate morphology-conditioned learned control and reinforcement
   learning as research, with held-out morphologies and explicit training budgets; do not imply a trained policy exists.
9. Wire qualified providers and evidence into Studio, preserve lineage and static-to-animated revisions, then
   compare baseline, learned, component-first and adaptive approaches on controlled and end-to-end tracks. Deliver
   and inspect the saved two-prop sorceress and a fresh asset before claiming a working animation workflow.

#### Decision: build a shared articulation and motion kernel

**Root cause.** D3 qualifies topology and appearance in one pose. It does not establish that the mesh has usable
limb boundaries, joint centers or freedom of movement. The warrior's best reconstruction is recognizable and its
cleaned export has one watertight component. It also has rough local geometry and an invented back panel. Earlier
InstantMesh attempts were sideways and fragmented, so reconstruction is a separate failure mode. The first confirmed
blocker on the selected warrior is D4, where Blender's bone-heat solver yielded zero influences. The diagnostic rig
substituted proximity weights and stretched visibly under a shoulder-only probe **before any donor motion**. That
isolates a rig/deformation failure upstream of retargeting. The normal donor adapter separately failed its grip check.
The evidence does not isolate the relative contributions of incorrect joint placement, fused surfaces, weight leakage
and source/target axis mapping. We can isolate them by freezing the mesh and changing one of those factors at a time.

The architectural gap is the missing shared representation of **what moves, how it can move, and which geometry
follows it**. The D4 proposal places a symmetric, proportion-based biped from whole-mesh bounds. D5 and D6 adopt
the same worker's results. D7 adds grip-related anatomy using distal mesh branches, and imports a fixed donor set
with no shared per-joint degrees of freedom, contact schedule or validated body/prop ownership. The deformation
probe checks for collapse and the retarget gate checks finite joint transforms and clip names. A stretched triangle
can have positive area and valid transforms. Adding fingers in D7, changing clip amplitude, or passing a different
model's opinion through the same gate cannot resolve that missing contract.

**Quick measurement on the saved warrior.** In Blender 4.5.17, evaluated all 189 integer frames of the four saved
diagnostic clips against the same rest mesh. Used 305,026 edges, excluding 326 whose rest length was below 10% of
the median nonzero length. A pure rigid rotation and translation control changed no edge beyond floating-point
noise. The bind-pose vertex delta was about `4.5e-8` mesh units, so rest accuracy alone also would have missed the
failure. Each clip row reports the frame with the largest **rest edge-length share** that stretched beyond twice
rest length. This ratio is a diagnostic here. Calibrate release bounds by region, motion and asset family.

| Saved diagnostic clip | Frames | Worst frame by affected length | Edges over 2× at that frame | Affected rest edge length |
| --- | ---: | ---: | ---: | ---: |
| Idle | 61 | 47 | 2,011 | 0.58% |
| Walk | 33 | 18 | 6,538 | 2.26% |
| Attack | 37 | 15 | 14,605 | 5.08% |
| Death | 58 | 23 | 14,560 | 4.77% |

The attack's worst frame was between the prior rendered samples. The old retarget check returned true on this
diagnostic even though the grip check had failed separately. The audit took 2.81 seconds including the saved Blender
file load, excluding Blender process startup. Treat it as evidence for inexpensive geometry checks on this mesh,
not a runtime promise or proof that an edge metric alone can qualify a rig. Local files are `motion-probe/edge_strain_audit.py`,
`motion-probe/edge_strain_audit.json` and `motion-probe/UNQUALIFIED_pose_comparison.png` in the warrior workspace.

**What to reuse.** The closest published architecture is [3AGameFactory-Motion](https://arxiv.org/html/2611.30013v1).
It derives a rig hierarchy from calibrated views, constrains skinning by part, probes deformation, and compiles a
motion program into trajectories and IK targets. Its reference comparison uses stronger agents and its own data.
Inspect the [project repository](https://github.com/OpenDCAI/GameFactory-3A) for a reusable executor and verify
which version, code and model assets are actually available and licensed before committing to an integration.
Reuse the interface and evidence pattern even if the executor cannot be integrated. The table records what each
alternative would be responsible for in Forge.

| Published approach | Adoption decision |
| --- | --- |
| [UniRig](https://arxiv.org/abs/2504.12451) and [SkinTokens](https://arxiv.org/abs/2602.04805) | Compare these as skeleton/weight proposal backends. Start with one locally usable pinned worker and the incumbent. Check original vertex correspondence, fingers, rigid equipment and pose quality on frozen inputs before selecting a default. |
| [OpenPose](https://arxiv.org/abs/1812.08008), [multiview hand landmarks](https://arxiv.org/abs/1704.07809) and [SMPL-X](https://smpl-x.is.tue.mpg.de/) | Use human body/hand keypoints as observations on calibrated renders and actual reference images. A fitted human template is an optional prior for stylized bipeds. Check the specific model artifact's terms. |
| [Geodesic voxel binding](https://diglib.eg.org/items/3d3458d9-bdf2-41c7-8b84-5da16b5cd637) and [bounded biharmonic weights](https://doi.org/10.1145/2010324.1964973) | Use length-through-shape distances and constrained smooth weights within an allowed region. Compare on a working proxy and transfer to the master with material and topology correspondence. Disallow diffusion across identified body/prop and finger boundaries. |
| [Articulate-Anything](https://articulate-anything.github.io/), [Ditto](https://openaccess.thecvf.com/content/CVPR2022/html/Jiang_Ditto_Building_Digital_Twins_of_Articulated_Objects_From_Interaction_CVPR_2022_paper.html) and [MuJoCo](https://mujoco.readthedocs.io/en/stable/computation/) | Use rigid links, joint frames and constraint residuals for boxes, hinges and sliders. A true before/after observation helps identify an axis. Use MuJoCo as an optional mechanical validator where dynamics matter. The first version can use forward kinematics and geometry checks. |
| [Gleicher's constrained retargeting](https://graphics.cs.wisc.edu/Papers/1998/Gle98/), [Motion2Motion](https://lhchen.top/Motion2Motion/) and [MoCapAnything](https://arxiv.org/abs/2512.10881) | Start with same-family donor motion plus target-specific constraints. Compare cross-topology transfer and video-driven motion after rig qualification. Motion2Motion uses sparse correspondence and target examples. MoCapAnything expects a rigged target. |
| [AnimaX](https://arxiv.org/abs/2506.19851) and [Animate3D](https://arxiv.org/abs/2407.11398) | Try same-asset, multiview pose/video evidence as an optional source of motion intent. AnimaX is a close precedent for pose triangulation and IK. A generated moving image can still hide contacts or change geometry. |
| [Rigel3D](https://arxiv.org/abs/2605.13129) and [Kinematify](https://arxiv.org/abs/2511.01294) | Research alternatives for briefs known to require motion: generate with a rig-aware shape prior or search over part and joint hypotheses. Compare support and source fidelity before using either as an upstream backend. |

**Package boundary.** Build `text2model_forge.articulation` in the existing repository. Keep it independently
testable on the CPU and callable through the current worker protocol. Reuse numerical libraries, rig proposal models,
Blender I/O, the motion catalog, settings and the existing optimizer. Keep Blender, learned workers and any optional
rigid-body simulator behind adapters. The original implementation we need to own is the common contract, bounded
solver, evidence and repair loop for the *same* asset. Start with four responsibilities and split modules only as needed.

| Responsibility | Inputs and durable outputs |
| --- | --- |
| Contracts | `ArticulationSpec` stores source hashes, scale/axes, rest and bind transforms, stable part/joint IDs, parent links, types, axis frames, limits, attachments, mesh ownership, optional collision proxies and evidence/confidence. Dense weights and masks go in hash-bound binary sidecars. `MotionProgram` stores the rig hash, clip provenance, time units, event phases, root policy, effectors, contact intervals and allowed joints. |
| Fitting and binding | `fit` consumes real rendered views with camera transforms, mesh topology/regions, optional model proposals and user corrections. It returns candidate graphs, allowed weight sets and unresolved evidence. `bind` keeps rigid regions one-owner, solves deformable weights only within allowed regions, and records any local geometry repair as a new revision. |
| Motion | `solve` maps a compatible donor or explicit targets into the target's local joint coordinates, solves limits and contacts over time, and records unsatisfied constraints. Keep the source clip and original rig independently recoverable. |
| Evaluation | `evaluate` checks controlled bends, rigid parts, contacts and interpolation on the evaluated mesh. It returns localized residuals and evidence that Studio and the 9B can both use, including worst frames and affected joint/part IDs. |

**One mathematical representation, several asset families.** Each link has a local bind transform `B_i`, and a
joint transform `J_i(q_i)` parameterized by its allowed degrees of freedom. In a consistent mesh coordinate frame
with column vectors, `T_i(q) = T_parent(q) B_i J_i(q_i)`. A vertex with homogeneous rest position `v` moves by
`v(q) = Σ_i w_vi T_i(q) T_i(0)^−1 v`. Implement revolute, prismatic, fixed and bounded ball joints first.
Represent ball-joint limits as swing/twist bounds in explicit local frames, with a separate calibrated root and
optional coupled axes. Use metres, radians and seconds internally. Rigid armor and props get one owning link and a
constant local transform. Deformable regions require nonnegative normalized weights, limited support and
smoothness inside the region. A foot can move relative to the pelvis and be stationary relative to the world during
stance. Represent both rules explicitly. When two hands hold one prop, close the loop through a contact constraint
on the second hand and keep one authoritative prop transform. Standard GLB carries the baked skin and clips.
Preserve richer authoring constraints in the companion contract and verify the reimported result. [glTF specification](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html)

| Family | First useful articulation and proof |
| --- | --- |
| Humanoid | Pelvis/spine, clavicles and limb joints, feet/toes, wrists and individual digit chains where supported. Fit thumb opposition and finger flexion separately, with local ownership and hand/prop contact tests. With fused or hidden fingers, expose a coarse hand and a precise reason. A bind-pose grip can be retained without silently claiming independent finger movement. |
| Duck or other bird | Torso, neck, legs, foot/toe contacts, wings and optional bill pivot. Validate a waddle with ground contacts and a separate wing probe. A walking motion does not automatically flap the wings. |
| Snake | Segmented centerline with region-specific bend/twist limits and weights along surface/volume distance. Verify a traveling bend, length preservation and self-clearance. A chain resolution setting controls smoothness and runtime cost. |
| Box with an arm | Fixed base, arm link chain, hinge/slider axes and limits, sweep-clearance checks. For unknown mechanisms, prefer a second observed state, a user anchor or explicit alternatives over a confident guessed pivot. |

**Fit, bind and solve as a coupled problem.** At D2–D3, add a motion-readiness preflight alongside mesh checks.
Register observed joints and candidate part boundaries to the actual surface using calibrated projections, depth and
visibility. Use a robust reprojection term plus soft anatomical priors and local geometry constraints. Record which
observations disagree. Evaluate a probe grid of allowed bends after skinning. If the same region stretches in a
single-joint probe, revisit joint placement, ownership or weights before selecting a clip. For compatible geometry,
test one region-aware bind with locked props and compare against the incumbent under the exact same joint poses.
Allow an intentional garment influence band near an attachment. A welded sword/body junction or missing finger
surface can be an upstream geometry constraint, even with a watertight mesh. Route that defect by location and
preserve the approved mesh, UVs and materials in history. Use a segmented remesh proxy only where it improves
deformation and verified transfer back to the original master is possible.

For a clip, initialize from the donor or key poses, then solve over a short time window for pose and root trajectory.
Minimize style/pose deviation, end-effector residuals and temporal acceleration while enforcing joint ranges, active
contacts, fixed-part transforms and collision bounds. Return residuals for unreachable targets. Use phase/contact
events to distinguish request semantics from shape quality. A walk needs alternating stance and swing, plausible
foot travel and loop closure. A stylized action needs the requested phases, pose contrast and held props staying
rigid in hand. A mechanical opening needs a stationary base, its named axis/range and clear swept volume. A clip
with no meaningful movement cannot pass simply because it avoids deformation. Check per-frame kinematics, use
vectorized mesh probes throughout short clips, and render the worst frame plus relevant adjacent frames and close-ups.

**Retain the same character when using two concepts.** A standing and a walking image can constrain pose targets.
Generate motion references from the approved asset's actual camera views and part IDs or accept user references.
Track matching landmarks, identity, scale and prop ownership. Then fit contact and pose targets to the existing rig.
Two independent renders do not determine foot contact timing, back-side geometry or hidden fingers. Use a short
calibrated sequence or donor/contact prior when those matter. Compare the resulting 3D motion across views. Route
to D1/D2 only if geometry genuinely prevents the requested motion. Favor a localized fix or part-level reconstruction
with preservation checks. Avoid a fresh concept on every motion failure.

For new animated briefs, request the intended appendages and props with visible separation, articulated-friendly
silhouette and a usable pose before D2. Where geometry is generated as independent parts, record their bind
transforms and relationship to the approved concept. Compare this with the imported-static-asset route. Static
projects can keep the existing geometry-first path and opt into articulation as a linked revision.

**The 9B optimizer chooses the repair.** Use existing typed optimizer operations and the run record. The observer
gets original intent, candidate hash, annotated joint/region crops, before/after poses and numerical failure cards.
The planner returns one operation, target joint/region IDs, a bounded parameter change, supporting evidence IDs
and expected measurable deltas. Initial operations: refit a joint against cited observations, change a region's
allowed influences, rigid-bind a confirmed separate prop, fix a rest-frame mapping, switch to a compatible clip,
adjust contact timing/target, or route a fused region to geometry. Code rejects absent evidence, unknown IDs,
duplicate repairs, invalid parameters and any request to relax checks. Re-run the relevant probe and compare with
the prior best. Accept only measured improvement with no preservation or required-motion regression. Give the 9B
a compact history of failed actions. Cap automated corrections at two per localized cause in the first trial, then
report the unresolved finding. Compare against a deterministic same-budget repair preset before enabling autonomy.

**Implementation order and first exit.** This sequence owns M5's rig acceptance. The following sections retain
stage integration, equipment, Studio and delivery details.

1. **Turn the quick audit into a reusable regression probe.** Reproduce the saved warrior's false pass and run a
   rigid positive control and a deliberately leaking bind. Use per-region strain percentiles and length-weighted
   affected shares, rigid edge error, collisions and contact drift. Check mode, topology, preserved rest geometry,
   actual joint excursion, and measured presence of fingers/props where required. Record thresholds against labeled
   controls. Keep the current warrior failure visible until the repaired candidate passes the probe.
2. **Implement the contract, FK and bind oracle.** Start with a box/hinge, a known hand with separate fingers and a
   held rigid prop, and a simple multi-segment chain. Require reproducible local axes, rest identity within a
   scale-normalized tolerance, zero cross-part influences on rigid parts, and expected motion under a known angle.
   Exercise incorrect axes, locked fingers, a missing prop contact and a fused digit as explicit negative controls.
3. **Replay the frozen warrior in a copy of the run.** Add 2D/3D evidence for wrists, hips, knees and ankles. Use
   hand crops and visible grip segmentation. Compare three counterfactuals separately: fitter alone on a controlled
   pose, region-aware binding with fixed joints, and retargeting with fixed verified weights. Produce one neutral,
   one shoulder/hand and one leg probe before testing idle/walk. Attempt the held-prop action only after grip and
   clearance qualify. If the mesh cannot deform, return the exact places requiring localized geometry repair. Then
   test the sorceress and both props on the same contract. Keep last valid geometry and decision history.
4. **Prove breadth and the optimizer.** Qualify the box arm and either a duck waddle or a snake bend as separate
   family checks, then add the other family. Compare deterministic repair with the local 9B on a known deforming
   defect and a wrong contact. Measure verified fixes, false passes, unknowns, calls and elapsed time. A target of
   seconds for CPU probes is reasonable to evaluate from the audit, while model loading/rig inference and full
   generation get separate measurements. Use one fresh end-to-end humanoid run after the frozen target qualifies.
   Deliver a reimportable animated GLB, actual playback and labeled comparisons. Report support by family and clip.

#### One connected contract from intent to delivery

1. At D0, record asset family, desired range of motion, required detail, moving parts and their relationships,
   requested clips, equipment and confidence. Classify as deformable, rigid articulated, mixed, or static;
   retain an unknown/other path and allow corrections. A dragon, spider, bird or robot is not a biped just because
   it has limbs. Check source topology and policy before promising a rig or a motion. Save the original prompt and
   selected image/asset hashes as the invariant intent.
2. At D2–D3, retain the source master, materials, textures and transforms. Identify the body, accessories, connected
   or fused parts, clothing and probable moving regions; distinguish what was detected from what was inferred.
   Use visible source views, actual rendered views, mesh structure and the brief together. Mark occlusions and
   fused, missing or too-coarse fingers; do not invent geometry or delete a prop in order to satisfy a skeleton.
   Feed intended animation requirements back before expensive paint, since a static-looking mesh may be impossible
   to deform well. Route a confirmed geometry defect upstream with a proposed localized change and a preservation
   comparison; request attention when that change cannot be made safely.
3. At D4 propose an editable joint graph, coordinate frames, rest pose and attachments with confidence and evidence
   per joint. D5 creates the appropriate armature, rigid hinges or a combination; D6 binds deformable regions and
   validates ownership. D7 selects, retargets and validates motions on that *same* qualified asset. D8–D10 preserve
   texture, rig, attachments, requested motion and lineage through delivery. Use the existing Studio stages and
   worker contracts; serialized `AssetStage` IDs remain unchanged.
4. Keep a versioned typed run context linking original intent, selected artifacts and hashes, asset family,
   reference cameras, joint graph and confidences, mesh/part ownership, rest transforms, weights, attachments,
   motion constraints, failures, attempted actions and outcomes. Give the 9B concise role-specific slices plus
   selected image crops and numerical summaries. Code enforces invariant hooks; typed skills describe real,
   bounded operations. Never let a model invent an unsupported operation, approve a hard-gate failure, or turn
   an unknown observation into a pass.

#### Find and place the actual joints, including fingers

- **Gather evidence before fitting.** Use the original concept or photo, calibrated renders of the selected mesh
  from several real viewpoints, part masks, depth and occlusion. Record camera transforms, object scale, handedness
  and axis conventions. A 2D pose detector such as OpenPose is one candidate for visible keypoints, not a 3D rig:
  it cannot reliably establish depth or hidden joints from one view. Evaluate a suitable whole-body and hand
  detector locally alongside mesh/3D-aware proposals and existing learned riggers; compare their licenses, model
  availability, hardware, supported families and failures before choosing defaults. Do not assume OpenPose or a
  particular 3D rigger is installed or works well on stylized/non-human geometry. Generated views are hypotheses,
  not independent ground truth.
- **Fit a family-specific graph.** For a human-like character propose pelvis, multiple spine joints, neck/head,
  clavicles, upper and lower arms, wrists and hands, hips, knees, ankles, feet and toes. When supported, represent
  each finger separately with joints for its segments, including the thumb and appropriate palm/metacarpal options;
  higher-detail face and toe rigs are optional. For quadrupeds, wings, tails, tentacles, extra limbs, claws and
  mechanical pivots use appropriate graph templates or a constrained discovered hierarchy, not a human template.
  Expose semantic labels, parentage and local axes; classify a low-confidence extra limb as unknown until resolved.
- **Make the geometry drive placement.** Combine 2D reprojection, 3D surface and topology evidence, plausible
  segment lengths and orientations, contact, family-specific constraints and soft symmetry. Fit a small number of
  candidates; use symmetry only as a weak prior, never as proof. Exclude separate or identified equipment from
  body bounds, while retaining its original placement. Infer joints inside the body where possible; attach
  uncertainty to each position and to the camera or mesh observations supporting it. Support arbitrary starting
  poses, nonuniform scaling and transformed assets, and explicitly resolve bind/rest axes instead of silently
  assuming a T-pose. A fitted skeleton must not alter the source mesh at rest.
- **Handle fine detail honestly.** Finger-level joints require identifiable separate fingers or other usable
  geometry. Detect fused fingers, mittens, hand-held props fused to hands, self-intersections and missing/occluded
  digits. Offer a coarse hand rig or a user-approved localized geometry repair where fine deformation is unsupported;
  preserve the textured master and report the distinction. More bones alone do not create usable digits. Provide
  per-joint confidence, an overlay and editable joint markers in Studio, with front/side/3D views and undo.

#### Bind without deforming the original asset

- Separate semantic ownership of deformable body, fingers, clothing, rigid armour and props before assigning
  weights. Identify genuinely separate mesh components; for fused geometry, use reviewed segmentation and
  spatial/topological evidence rather than assuming every branch belongs to a hand. Preserve visible shape and
  materials at rest. Never silently detach, remesh or replace the user's sword, staff or other equipment.
- Compare a qualified learned rigger and bounded heat/distance or other existing weighting methods on frozen inputs;
  choose by evidence and keep the fallback visible. Normalize finite weights, cap influences to the export target,
  ensure every deforming vertex has an owner and validate bone hierarchy and transforms. Use appropriate deformation
  methods for the mesh and format; investigate dual-quaternion versus linear skinning where supported rather than
  promising either eliminates artifacts. Rigid accessories attach via sockets or bounded rigid weights with their
  original bind transforms. Where segmentation is ambiguous, surface the uncertainty.
- Verify rest-pose image and geometry preservation, finger bends/spreads, wrist and shoulder movement, limbs, spine,
  floor contact, tail/wing or hinge motions as applicable, including occluded views. Measure local volume loss,
  surface displacement/stretch, extreme weights, intersections, detached pieces, self-collision and movement of
  rigid equipment. Per-family and scale-normalized thresholds start as calibration hypotheses, not validated
  guarantees. Pair these with independent visual review and explicit unknowns; finite matrices and clip names are
  necessary but insufficient. Never bypass existing topology, visual-change, lineage or approval gates.

#### Equipment and motion as constraints, not special cases

The [props and timed contacts trial](#props-and-timed-contacts-9-december-parked-until-after-m4) extends these constraints through
the motion data, T2 conditioning, D7 solver and engine-import checks.

- Represent zero, one or many props, sockets, grip sides, handedness, stowed state and optional two-hand contacts
  explicitly. The saved sorceress requires independent staff and sword ownership and transforms; avoid automatically
  reshaping her hands or substituting a different weapon. Support compatible unarmed, single-, dual- and two-handed
  actions incrementally. A clip that needs another grip is incompatible until adapted; report the mismatch and offer
  a compatible clip or a deliberate edit instead of silently switching equipment or weakening a gate.
- Build a searchable local motion catalog that can also import user-provided and separately downloaded free motions.
  Each entry records provenance, license and attribution/redistribution terms, checksum, skeleton family, joint
  mapping, pose and axes, frame rate, length, root-motion convention, contacts, required props, and action tags.
  Preview before selection. Check rights and compatibility before download, import or export; not every free motion
  is redistributable. Reuse the existing motion-library catalog and lineage policy. Search and source integrations
  are future work; no online discovery or license verification was performed for this addendum.
- Retarget with explicit source/target rest frames, semantic bone maps and scale, then use constrained IK/contact
  correction for hand grips, foot planting, floor, joint limits and prop paths. Preserve intentional root motion and
  timing; keep original and adapted clips as separate artifacts. Account for a character's family and number of
  limbs: only offer a cross-family conversion when a mapping and validation exist. Provide editable clip trim,
  speed, keyframes, hand/foot targets, blending and equipment timing; never present a generic four-clip donor set
  as proof it matches the requested action.

#### The 9B as an optimizer, with independent checks

Use the local vision-capable 9B by default when available, with the existing configurable provider rather than a
model-specific hard dependency. Its job is to diagnose and propose the next *bounded* adjustment, not just reject
or assert that motion looks good. A larger model is optional and must earn its cost through evaluation.

For each unsuccessful attempt, produce a compact, typed failure card containing the intended action and required
equipment; family, rest pose and mapped joints; relevant contact/weight/geometry metrics and confidence; a short
history of attempted changes and outcomes; and synchronized front/side/close-up keyframes plus a short motion
preview. A planner proposes an operation from a stage's validated catalog, affected joints or frames, bounded
parameters, expected effect and measurable success criterion. Examples: adjust a wrist landmark from supported
evidence; change the hand-to-prop attachment; correct source/target rest axes; select a grip-compatible donor;
constrain a foot contact; or route an irreparable fused hand back to geometry. Require a real implementation and
reader for each override. Do not retry the same configuration as if it were an informed repair.

After applying one change, run deterministic constraints and compare against both the prior candidate and the
approved source. Independently assess action semantics, requested props and visual preservation with relevant views
and frame sampling across the *whole* clip, not just a thumbnail or a few favourable frames. Measure whether
the requested motion is recognizable and whether the change introduced new defects. Keep the best valid candidate,
record regressions and stop after bounded ineffective attempts or resource limits with a specific next action.
When evidence conflicts or visibility is inadequate, report unknown and ask for correction according to the
configured autonomy level. The reviewer and planner need independently qualified prompts/evidence; the 9B's prior
false approval demonstrates why its verdict alone cannot override measurements or establish accuracy.

#### Studio, recovery and practical performance

- Show a simple progression: **Prepare asset → Find joints → Check movement → Choose motion → Export**. Preview
  the textured asset with an optional joint/weight overlay, side labels and low-confidence markers. Provide hand
  close-ups, pose scrubbing, saved source-versus-posed views, individual joint adjustments and clear undo. Basic
  mode should make a sensible choice; advanced mode exposes model, mapping, constraints, prompts/skills/hooks,
  iterations and validated configuration. Show actual work and progress, not invented accuracy or time estimates.
- A static asset can become animated through a linked revision from its approved geometry and surface; preserve
  the original, lineage and approvals, then evaluate whether its topology is rig-ready. Support continuing the
  saved sorceress from its approved upstream artifacts after the new D4–D7 contracts and gates are qualified;
  do not regenerate or overwrite the existing run just to bypass D7.
- Cache source renders, segmentation, joint evidence and compatible motion metadata by input/model/config hashes.
  Recompute only affected joints, frames or stages after a change. Prefer lightweight deterministic screens before
  expensive model calls, batch views where supported, and use the GPU for models or geometry operations only after
  profiling and memory checks. Schedule competing GPU work to avoid out-of-memory failures. Track per-stage and
  per-attempt wall time, GPU/CPU utilization, cache hits, retries and quality alongside total time to an accepted
  asset. Profile native-code opportunities before proposing C/Rust; quality and whole-run correctness take priority.

#### Stage integration and delivery checks

1. **Evidence and safeguards.** Freeze the saved sorceress artifacts and distorted replays; document endpoint routing,
   anatomy/equipment uncertainty and the fresh-run concept/cutout blocker. Add typed joint/part/motion evidence and
   a rest-pose preservation check. Keep current restrictions until replacement checks work.
2. **General joint proposal.** Integrate and compare candidate local detectors/riggers on frozen assets, including
   hands. Add family-specific graph and confidence contracts, rig overlays and manual correction. Unknown family or
   invisible fingers must remain unknown; prove that source appearance is unchanged at rest.
3. **Binding and attachments.** Validate body/prop ownership and granular weights with an unarmed character and the
   saved two-prop sorceress, then generalize to at least one non-humanoid and one rigid or mixed articulated case.
   Check both hands and representative appendages in stress poses and from multiple views; fail safely on fused or
   insufficient geometry. A working skeleton without deformation tests does not complete this milestone.
4. **Motion and repair.** Qualify one compatible clip on each supported family before expanding coverage. Add catalog
   import, retargeting and typed AI-guided edits with independent per-frame checks, comparison and bounded retries.
   Demonstrate that a deliberately damaged grip or rest-axis mapping is diagnosed and corrected without losing
   the approved asset. Route unsupported motions or semantic uncertainty to a clear recovery path.
5. **Complete flow.** Resume a copy or linked revision of the actual sorceress, producing an animated reimportable
   GLB retaining both weapons, textures, intended action and approval history. Then run one fresh humanoid brief
   end to end and record any concept, geometry, rig, motion or delivery failures; a stopped attempt is not success.
   Independently inspect resulting motion, including continuous playback and hand close-ups. Track supported
   non-human families separately and do not claim universal animal or object motion from a single example.

Follow `AGENTS.md`: implement a complete planned step, then verify once with its relevant contracts, suite/demo,
one frozen-input replay and one live trial. Extend only where a named unresolved decision warrants it. Maintain
held-out labelled examples and blind human/agent visual labels for critical defects, report unknown and false-pass
rates and timings including failures, and calibrate targets before advertising them. The saved-warrior audit above
qualifies the observed failure on that diagnostic rig. The shared articulation prototype exists; qualified
replacements for the live rig and motion workers remain to be built and tested.

### Directional character sprites

Render every requested direction and clip from the same rigged, textured master with the same equipment sockets,
camera scale, pivot and animation time. Sheet QA compares visible pixels at matched frames across directions and
reports copied footage; east/west get an advisory facing check. The 27 November spot check of 24 sheets flagged idle
and walk on both characters and up to 10 px alpha drift in 256 px cells
([renderer and QA](sprite-renderer.md#directional-consistency)). Next proof: one asymmetric biped with a one-sided
feature in four directions, saving camera, frame time, master hash and projected sockets, qualified on a clean
control, a swapped label, a copied view, a wrong-side attachment and a one-frame equipment slip.

## 5. The judge and the measurements (accuracy contract)

**Foundation: a labelled evaluation set and a scorecard.** About 100 frozen items: the 28 crate/barrel meshes in
`forge-bench/detector-set-20261128/` (fill `label_me.csv` without reading the manifest), 40 delivered GLBs across
stool, crate, barrel, chair and sword, 20 concept images, and clean/defect controls. Split by source mesh into a
development and a held-out part. An AI reviewer other than the 9B labels the rendered boards and mechanically
generated controls with the model's answers hidden; the owner does not label. Record the label's source, supporting view or measurement and ambiguous cases. A second
reviewer can spot-check a release sample. Use separate counts for programmatic truth, visual review and ambiguous
items. One command reports false accepts, false rejects, unknowns and seconds per check. Run it on every changed
judge, detector, prompt, threshold or model configuration.

**Per-requirement judge (built 29 November: `requirements.py`, `requirement_judge.py`).** D0: the 9B lists typed
requirements, each quoting the user's words (invented ones are dropped); code adds counts, sided equipment and
must-haves. Stages: parts, counts, placement, shape and states at D1, D2, D3, D10; materials and colours at D1, D8,
D10; absences and style at D1, D10. Surface wear is style (minor), never a blocking state. One call per requirement,
four at a time: the model first lists what it sees (parts), or gives boxes for head and item (left/right is computed
by code: asked directly, it answered "middle" 8 of 8 times), or names a colour or material class that code matches.
Failures, counts and placements are asked a second time with other pictures; disagreement is `unknown`. When cleanup
barely changed the shape (<2% of pixels), D3 currently reuses D2 passes. The candidate identity and the affected
part's evidence must drive that reuse (§2.8). Measurements answer leg counts and seat shape.

Rules for checks:

1. **Requirements come from the brief, once**: ID, the user's wording, expected value, owning stage, how it is
   verified (measure, question, or not verifiable → reported as unknown), and evidence on the exported GLB hash.
   First test: a correct knight and a hand-swapped copy must get different verdicts.
2. **Measure first**; an ambiguous measurement is `unknown`, never `pass`. Every measurement reports value, units,
   threshold and **location**.
3. **Fix the thin detector with location:** crop the flagged region, then decide per family (planks, walls) from
   labelled data; keep a real web, spike and junk case beside every change.
4. **Questions the evidence can answer:** material class, not species; counts of named parts; same-angle concept and
   mesh for fidelity; native-resolution crops for texture; underside and three-quarter views for counts.
5. **One narrow question per call**, "yes" means pass, `cant_tell` allowed, temperature 0, reasoning off. Ask a second
   view order only where the first answer is not a confident pass; disagreement is `unknown`.
6. **Choose by enum, not by free-form IDs**; a malformed answer is retried once, then handled by code, never counted
   as an asset defect.
7. **The model never overrules a measurement.** It may add evidence or choose a repair.
8. **Report coverage**: which requirements were verified, which stayed unknown, who approved.

### 5.1 What the labels must prove

- **Intent coverage.** Before evaluating the judge, label which requirements the user actually stated. Include
  contradictions, explicit sides, negation, and relationships such as “lock on the front” and “held by the hand.”
  The chest brief asks for a front lock, but its compiled requirements checked only lock presence, colour and other
  properties. The saved top and front views show two distinct metallic-looking internal bands. The edge trim differs
  visually, so record what the annotation counts and leave the underlying alloy unknown from images alone.
- **Evidence coverage.** Compare true part removal, a mirrored asset, correctly sided but detached equipment, and a
  pose with clipping. Use a character-local frame and attachment/contact evidence. Validate that a posed or
  reimported export supports the verdict, and identify answers inherited from a prior artifact.
- **Decision accuracy.** For labels compare clean, defect and unresolved cases in a blinded, source-family holdout.
  Track failure versus unknown by requirement and asset as well as predicted owning stage. Evaluate the D10 route,
  verified repair, false repair and protected-check regression on the same cases. Distinguish package/reimport,
  requirement coverage, visual acceptance and release readiness in reporting.
- **Release evidence.** Freeze the cohort, labels and model digest. Retain the goal of zero observed critical defects
  approved and the target of at most 5% critical false approvals, at most 10% clean rejections, at least 90% clean
  passing and under 20% clean unknown. Publish sample sizes and uncertainty. Zero failures among 59 independent
  critical-defect cases gives a one-sided 95% upper bound below 5%. Related meshes and multiple defects from the
  same source need grouping. The earlier development set approved 0/17 defective stools and passed 1/5 clean ones.

### 5.2 Calibration on finished assets (29 November)

29 finished assets from 17 brief families, labelled by Claude from the final textured renders before the current judge ran on them. These are model labels, independent of the 9B and its prompts, not a person's. 11 older assets were unseen; for the 18 built that day the one-line live summary had been read. 157 labels: 141 met, 11 defects, 5 unsure. Data and scripts: `forge-bench/calibration-20261129/` (`prepare.py`, `score.py`, `labels_claude.json`, `judged*.json`).

| Judge (D10 evidence, legs and seat measured) | Met: pass / fail / unsure | Defects: caught / passed / unsure | Critical defects passed |
|---|---|---|---|
| Current: full brief in the prompt | 134 / 4 / 3 | 4 / 3 / 4 | 3 of 7 |
| Requirement only, no brief | 124 / 7 / 10 | 7 / 2 / 2 | — |
| Object type only | 129 / 7 / 5 | 6 / 4 / 1 | — |

Right per kind (current): material 32/33, part 29/30, style 18/19, absent 11/12, state 6/6, placement 5/6, shape 13/15, colour 10/13, count 14/18. Median 5.3 s of judging per asset. The three critical defects it passed: a chest with two bands for three (it read the brief back: “counted 3”), the knight's lantern floating below the right hand (right side, not held) and a purple stopper where cork was asked. Defects no requirement covered: a shield delivered with the sword, an armrest on one side of a chair, vertical stripes for “a stripe around the middle”.

What fixes them, by evidence rather than wording: count repeated parts by locating each one (boxes) and counting in code, or from the mesh where the part is geometric (hoops, bands, legs); judge a small part's colour or material on a crop of that part; verify “held” and “attached” by contact on the mesh and by linking a floating piece to the requirement whose subject it is; measure a footprint's shape from the top outline; parse shades as modifiers. Exit for M2: no critical defect passed and at least 8 of 11 defects caught on this set, met requirements still passing at least 95%, then the same on new families labelled the same way.

**After the run-checklist change (30 November, same set and labels; `scripts/scorecard.py`).** These are development
numbers: the last four changes below were chosen on this set. Defects caught 10 of 11 (was 4), 1 passed (was 3), no
unsure; critical defects passed 1 (was 3). Met requirements passed 133 of 141 (was 134), failed 6, unsure 2. Counts
18/18 (was 14/18), placement 6/6, material 33/33. Two of the six wrong fails are lone "dark" shades, which live runs no
longer judge. The first pass of the new judge failed 13 met rows, mostly parts: without the user's words for that part
only 19 of 29 were right, with them 28, and on 94 parts the assets did not have, none was claimed present. A floating
piece now fails only the item on its side (one loose lantern had failed the shield too), the side is left out of a
part's words, and a whole object's colour is asked apart from stripes and trim. Remaining miss: a purple cork stopper
passed as cork.

Thin-sheet detector set (28 crate and barrel meshes): labelled blind by Claude, agreeing with the author on 20 of 21 cases both decided. The current measurement reports sheet regions on all 28, so it separates nothing; the four crates with junk inside are not flagged as different. Replace it by a located finding checked against the concept (§5 rule 3).

## 6. Models as settings, first run, and gates

| Step | Setting | Now | Candidates to measure on the scorecard | Licence note |
|---|---|---|---|---|
| Concept | `studio.concept_backend` | Z-Image Turbo | other resolutions; view control | lineage |
| Image to 3D | `stages.D2.backend` | Hunyuan3D 2.0, 20 steps by default | Pixal3D and TRELLIS.2 for higher detail and alignment; multi-view input where available (N.0) | Check each checkpoint and dependency against the requested use and territory |
| Texture | `stages.D8.*` | SDXL base + depth ControlNet with guarded projection; optional TRELLIS.2 existing-mesh texturing | Locked reference texels plus masked completion (N.0, N.2); SUPRA-Tex research comparison; Hunyuan3D-Paint 2.1 for multiview PBR | Check the painter, material estimator and image encoder individually |
| Rig | D4 settings | heuristic | SkinTokens, UniRig | §4 |
| Motion | `stages.D7.donor_motion_id` | CC0 donor clip | HY-Motion 1.0 Lite | territory terms |
| Judge and optimizer | `studio.model` | `qwen3.5:9b` | 27B as an option | Apache 2.0 |

Compare image-to-3D workers on the same reference inputs. Defaults are chosen by human-accepted assets per start
and reference fidelity, then median time. Keep separate defaults for different GPU capabilities and the three
detail levels, each linked to the evidence that supports it. See N.0 for the geometry, surface and attempt controls.

**First run, still open**
- A fresh Ubuntu GPU install through an interrupted download; Windows without cached models; macOS core mode. Record
  time to Studio, to model readiness, to first live concept and to first independently reimported textured GLB.
  Verify the D8 checkpoint and ControlNet from a clean cache. The launcher and model manager should place the
  files automatically, and the final report should open outside the container or checkout.
- The launcher sets the model-server options from §3, preloads models, and runs `doctor --deep` plus a worker smoke
  check before the first project.
- Front door: README leads with one real example (brief → concept → mesh → verdict, rejection included); the empty
  dashboard's main action opens the sample; label *Recorded live run* and *Synthetic walkthrough* apart.
- While it works: phase, attempt, latest preview, elapsed time, the observation behind a retry, and for a repair the
  retained and new preview, the one setting changed, and the target value before and after. Progress never goes back.
- When it finishes or stops: brief beside final evidence, weakest requirement with its crop, saved vs AI-approved vs
  release-confirmed, and one valid next action. Portable report that opens on another machine, without private paths.
- Accessibility: keyboard at desktop and narrow widths, status messages announced, decisions visible as still images
  and text.
- Five first-time users: four of five find the example and explain its verdict within 60 s unaided; each can say which
  mesh will export and why the last repair was kept.
- Optional **Inspect my GLB** uses the existing component audit and renderer to produce four views, triangle count,
  file size, components and a budget comparison with model services offline. Test a single mesh and a scene with
  transformed or repeated meshes. Verify the original file keeps its hash.
- Adoption, measured lightly: GitHub traffic over 14-day windows, independent reproductions, useful failure reports.

**Gates:** levels 1–3, `human_stages`/`ai_stages` overrides and hands-off. Tests: level 3 and hands-off never block in
Studio, CLI or MCP; levels 1–2 stop at exactly their gates; settings survive resume. A route upstream is only a
recommendation when a person owns a gate. One MCP job from creation to export opens in Studio with matching decision
ownership and hashes.

Run an image-only project through Studio, CLI and MCP. Verify that each uses the uploaded reference, shows the
cutout for inspection and resumes the same project after a service interruption.

**Stage names:** Studio D3 is cleanup and D4 canonical structure, while the worker `AssetStage` enum persists
`D3_anatomy` and `D4_topology`. Label the namespace before changing any wire value
([stage identifiers](pipeline.md#stage-identifiers)).

## 7. Tests and the data they leave

| Tier | What | Budget | When |
|---|---|---|---|
| T0 | Unit tests (verdicts, repair decisions, contracts) | ~4 min | every change |
| **TS** | **Scorecard on the labelled set (§5)** | minutes | every judge, detector, prompt or model change |
| **TP** | **Profile**: stage, call, node and GPU timings of one cold and one warm run | ~5 min | every performance change |
| T1r | Repair bench on saved failures (§2.7) | ~5 min | optimizer or playbook change |
| T3 | Stage replays on saved inputs (D2, D3, D8) | 10–60 s | performance change |
| T4 | Campaign: five props × repair arms × 3 | ~45 min | nightly or on demand |
| T5 | Clean container: cold install, then a crate | download-bound | release candidates |
| T6 | Browser walkthrough at desktop and phone widths | ~5 min | interface change |

Build into the repo (today they are ad-hoc scripts in `forge-bench/profile-20261129/`): a cross-run profiler on top of
the existing `profile` command (per-kind time, uncovered time, node timings, GPU sampling) and the scorecard command.
Every run keeps writing repairs to `optimizer/episodes.jsonl` ([data dictionary](run-data.md)).

For each campaign, write per-case results as they finish and resume by case, arm and repetition. Record the source
revision and working-tree diff, model digest and quantization, settings and seeds, prompt/schema versions, input
hashes, hardware, driver, Blender version and device, cache state and any skipped check. Use hashes for cached views.
Keep raw prompts and paths local. Publish a redacted summary with all attempts and the number of judgeable pairs.

## 8. Order of work

Use the saved runs to reproduce each failure and freeze a comparison before implementation. The 29 November
working tree includes the initial requirement judge, targeted paint and upstream routes, and vectorized mesher.
Record the code and model digests at comparison checkpoints.

**M1 — Finish the intent and evidence contract.** Build on the typed requirements already used at D1, D2, D3, D8
and D10. Fix unique, atomic call records first. Validate extraction against exact source spans, attach verification
to the selected candidate and its dependencies, and add the initial evidence hooks and skills from §2.8.
Add the one run checklist and role-specific context (§2.8): system requirements, one combining rule, relations and shades in the requirement schema, requirements as the one intent, no repair of unverifiable rows, verified repairs at every stage, escalation after two ineffective repairs. Retire the broad critics and the duplicated keyword questions.
*Exit:* wrong-side extraction surfaces a conflict, a discarded mesh cannot supply a pass, a D9 attachment loss
routes to its owner, and resume preserves each call and every decision. Replaying the anvil and lantern runs makes no repair of an unverifiable requirement, and the ten calibration briefs lose no position or relation.

**M2 — Qualify accuracy.** Start from the labelled set in §5.2. Build the evidence it calls for: locate-and-count,
part crops, contact for attachment, footprint shape from the mesh. Then collect spatial evidence for planks, actual webs,
spikes, attachment, closed/open state and appearance. Add the requirements that matter for an equipped model and a
rigged export. Evaluate a matched concept/mesh pair whenever hidden geometry can explain a disagreement.
*Exit:* report unsupported or unverified requirements, reject missing and detached equipment in the controls,
and meet the frozen-set acceptance targets with zero observed approvals of critical defects.

**M3 — Prove the optimizer during executed repairs.** Pair ordinary retry, a deterministic executable preset and
the 9B using the same inputs, budgets and verify-after hooks. Test the missing-shield scenarios, an ambiguous
thin-sheet correction and a paint defect. Label completed assets blind to arm and detect unnecessary routes
or regeneration. Keep model-based decisions where they improve acceptance or cost over the preset.
*Exit:* publish verified repairs, unchanged and regressed assets, unknowns, and time per accepted asset, including
failed and cancelled starts.

**M4 — Speed to under 60 s.** Use the results from M1–M3 to reduce D1 candidate fan-out, D2 repeat jobs and D8
duplicated work. Reproduce the anvil's unsupported shade check before qualifying retry reductions. Start with
candidate screening and the atlas-free vertex-color delivery path. Then test bulk vertex projection and single-job
painting for simple props. Evaluate GPU baking for outputs that use an atlas. Measure the remaining native-kernel
opportunities after those changes. Use §3.2 for the calibration baseline, §3.3 for the one-pass stage budgets and §3.4 for duplicate judging.
*Exit:* under 60 s median for five matched warm stools with equal or stronger acceptance, plus timing for the
crate and equipped cases and a separate cold result.

**M5 — Qualify characters and directional sprites.** Follow the [shared articulation and motion kernel](#decision-build-a-shared-articulation-and-motion-kernel)
in §4, including its staged support for non-humanoid and articulated assets. In parallel with M1–M4 on frozen inputs, check capabilities
at intake, compare a learned rig with the heuristic, and deliver an unarmed and an equipped textured rig. Reimport
each with zero clips, verify weights, joints, attachment and clearance in two poses, then attach a compatible
clip without regenerating the geometry. Render matched directional frames from that same rig and validate
one-sided equipment. The earlier knight statue run used the static path.
*Exit:* both case types complete the rig, clip and reimport checks in §4. Surface unsupported character and clip
combinations at intake. From 2 December, M5 runs as Phases 1–4 of [Any asset, any motion](#any-asset-any-motion-2-december).
Phase 1 (the warrior with a straight sword and a cloth cape) comes first.

**M6 — First use and release.** Run Windows and cold Ubuntu GPU setup through a real export and macOS core
through the walkthrough. Verify interruption and resume. Studio should show the retained result, latest attempted
change, the decision evidence and any unresolved requirement. Finish the first-use trials and release evidence in §9.

Refactor stages when a shared contract needs a clear owner or measurements expose duplicate work. Changes to
module layout alone have no speed target.

**Done on 29 November, tested offline only.** M1: unique atomic call records, selected-candidate verdicts, extraction validation, the run checklist, positions and relations in the schema, verification of every applied repair, escalation, broad critics skipped when requirements are judged. Corrections applied at a gate had never been recorded; fixed. M2: located counts, part crops, mesh checks for floating and separate pieces and base shape; the sheet detector now only reports outside legged furniture. M3: the preset and retry arms exist. M4: atlas bake skipped where vertex colors replace it, vectorized projection, shared diagnostic views, faster polling. M5: the intake warning. M6: repairs shown in the report, Studio and MCP. `optimizer.py` stays: the biped rig adapter imports it.

**Still open, in one list.** First: rescore and rebuild with the last measured checks (stripe colour and band, cork colour), which have not all run live. M1: replay the anvil and lantern runs. M2: contact evidence for "held", a located thin-sheet finding, new families labelled. M3: run the three-arm trial. M4: D1 candidate screening, single-job painting, then re-profile (§3.2–3.4); the renderer still runs as a separate process, and measurements are not cached because each run measures three different files. M5: character rigging and motion remain unqualified; evaluate the SkinTokens setup and its access and license terms. M6: fresh installs, the remaining Studio status pages, first-use trials, release gates.

**Approved-concept surface continuity.** On 30 November, D8 started feeding the approved cutout to its colour
description, its multiview anchor and an independent appearance review. A comparison marked mismatched or uncertain
cannot receive an unflagged AI approval. A live mage trial using approximate front projection restored colour, but a
lantern trial transferred colour into an open window, so that projection was removed. The prompt and anchor changes
did not establish reference fidelity. They are superseded by registered, occlusion-tested projection, measured
fidelity and the run-wide supervisor ([Next](#next-paint-that-matches-the-concept-and-one-supervisor-that-sees-the-whole-run-30-november), N-a to N-d), which come first.

## 9. Release and openness

Publishing the code for review is reasonable before these pass; claiming a qualified text-to-3D release is not.
Every gate is pass or fail; [release checklist](../.github/RELEASE_CHECKLIST.md) is the step list.

| Gate | Pass condition |
|---|---|
| Live usefulness | Static-prop corpus yields valid textured GLBs, human-accepted, for 8 of 10 prompts per supported GPU configuration (the 8 GB recorded corpus was 0 of 10) |
| Accuracy | §5 release qualification |
| Clean installs | Windows, Ubuntu and macOS core mode from a hash-locked install; wheel installs outside the checkout |
| Container | Compose validates and the pinned non-root image builds and becomes healthy |
| Evidence | Every published sample carries timings, peak VRAM, hashes, backend revisions, decisions and licence lineage |
| Licences | No globally blocked model reaches a globally cleared release; territory limits carried by lineage |
| Privacy | Secret scan clean; the owner accepts historical author email exposure; reports free of private paths |
| Integrity | Tag matches version; archives, wheel, sdist, checksums, SBOMs and attestations |
| Security | Dependency audit, full-history secret scan and CodeQL green |
| Identity | Neutral product name; trademark review if commercial use is planned |

**Order:** CI green on a private repository → fresh installs per OS → corpus and accuracy gates → licence re-check →
signed `v0.2.0-rc.1` → public. Portable bundle with relative paths, reimport and engine smoke tests (Unity and Godot
adapters later, glTF validation as the baseline).

Run `text2model-forge golden evaluate` on all ten real 8 GB corpus attempts and attach the results and portable
evidence gallery to the exact release revision. Verify protected-branch checks, private vulnerability reporting
and issue templates as part of the linked release checklist.

## 10. Working rules

- **Commit at checkpoints.** The current tree mixes two authors; a snapshot of the state between them is in
  `forge-bench/snapshot-after-codex-20261128-1614/`. AGENTS.md applies: no assistant trailers or attribution.
- **One writer at a time.** If more than one agent works here, check `git status` and file times first, snapshot before
  building on another's uncommitted work, and don't edit while a campaign runs.
- **Implementation before testing (the owner, 30 November).** Build the whole of a planned step, then verify it with
  its unit tests, the suite and demo, one replay on frozen inputs and one live run. Do not start campaigns, batches of
  live briefs or multi-arm trials unless the owner asks, or unless a decision in this plan cannot be made without
  one. In that case, name the decision.
- A detector, prompt or model change needs the scorecard (§7); a speed change needs the profile; neither may pass by
  weakening a check. Run them once per finished step, not after every edit.
- Never commit `config.local.toml`.

## Appendix: evidence log (dated, compact)

- **25–26 Nov.** First-run defects (install, forms, retries) fixed; broad 9B judge rejected clean stools and approved
  3/17 defects; checklist approved 0/17 (22-case development set).
- **27 Nov.** Concept wording (single leg at the back: clean 5/6 against 1/6); native Windows install 43 min; stool
  117 s → 91.5 s median; D2 decided by checks; repair loop; paint 10 steps; likeness check; D10 second look.
- **28 Nov.** Audit: settings and effective worker actions given to the reviewer; D3 remesh no-op refused; verification
  against the retained parent; curator counts applied changes only. Corners no longer read as strands (206 meshes:
  unknown 85 → 3, failures 57 → 50); mesh measuring 2.4 s → 0.5 s; thin-wall 9B override tried and removed; route
  back to the concept verified live; mediator runs only on a raised problem.
- **29 Nov.** Handedness swap undetected; first-choice rule fits 43/43; profile in §1. Later: per-requirement judge
  built (§5). Development probes (author labels): concepts 55/56, shape and final renders 44/45; extraction right on
  six real briefs. Live chest 9.2 min → 4.4 min after the backdrop and base-coat fixes; knight 14 min → 5.3 min after
  the negation and retry fixes. Warm stools with the judge: 104 and 105 s (6/6 requirements), against 78 s before;
  four server slots changed nothing end to end. With the S1 mesher: 95 s with one attempt per stage, 120 s with a D1
  retry. Judge calls themselves are about 2.5 s at D0, 4 s at D1 and 1 s at D8; the rest varies with the mesh. Tests 831 passed, 6
  skipped. Data: `forge-bench/requirements-20261129/`, `forge-bench/requirements-live-20261129/`.
- **29 Nov, evening.** Vectorized surface net (Hunyuan job 15.1 → 7.2 s, identical meshes). Second audit: 13 runs profiled, 29 finished assets and 28 detector meshes labelled blind by Claude, ten new briefs built (`forge-bench/calibration-20261129/`, `forge-bench/rca-20261129/`). Results in §1.4 rows 5–9, §3.4 and §5.2.
- **9 December.** The motion intake passed the D2.1 verifier, and the duplicate audit and draft release
  weights are recorded in [data plan 11E](data-curation-plan.md#11e-release-corpus-and-contact-data-9-december).
  The replacement splits, sampling comparison, timed contact labels, D7 solver trial and M4 exam wiring
  remain planned work.
- Records: `forge-bench/campaigns/`, `repair-bench-20261127/`, `repair-bench-loo-20261128/`,
  `optimizer-audit-20261128-68eefabc/`, `detector-set-20261128/`, `d8-replay-20261127/`, `profile-20261129/`.

## Non-goals and risks

**Non-goals:** claiming generated output is production-ready by itself; hosting Studio
unauthenticated; hiding model or territory restrictions behind the installer.

**Risks:** speed changes can quietly lower quality, so every one reports the scorecard; labels from one person can be
biased; a playbook fed by weak checks learns the wrong lesson; model licences and VRAM floors may force different
defaults per region and card.

## Sources

[Huang et al. 2024](https://arxiv.org/abs/2310.01798) · [OPRO](https://arxiv.org/abs/2309.03409) ·
[Revisiting OPRO](https://arxiv.org/abs/2405.10276) · [OPT2I](https://arxiv.org/abs/2403.17804) ·
[Idea2Img](https://arxiv.org/abs/2310.08541) · [LL3M](https://arxiv.org/abs/2508.08228) ·
[SceneCraft](https://arxiv.org/abs/2403.01248) · [ACE](https://arxiv.org/abs/2510.04618) ·
[Eval3D](https://arxiv.org/abs/2504.18509) · [Set-of-Mark](https://arxiv.org/abs/2310.11441) ·
[Qwen3.5 tags](https://ollama.com/library/qwen3.5/tags) ·
[Cognition: Don't build multi-agents](https://cognition.ai/blog/dont-build-multi-agents) ·
[MAST: why multi-agent LLM systems fail](https://arxiv.org/abs/2503.13657) ·
[Anthropic: context engineering](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) ·
[Agent Skills](https://agentskills.io/) ·
[ComfyUI TRELLIS.2 and Pixal3D](https://blog.comfy.org/p/trellis2-and-pixal3d-are-now-native) ·
[TRELLIS.2 texturing](https://huggingface.co/microsoft/TRELLIS.2-4B/blob/main/texturing_pipeline.json) ·
[Pixal3D](https://github.com/TencentARC/Pixal3D) · [MV-Adapter](https://huggingface.co/huanngzh/mv-adapter) ·
[Hunyuan3D 2.1](https://arxiv.org/html/2506.15442v1) ·
[TRELLIS.2](https://huggingface.co/microsoft/TRELLIS.2-4B/blob/main/README.md) ·
[Hunyuan3D-2mv](https://huggingface.co/tencent/Hunyuan3D-2mv) · [HY-Motion 1.0](https://github.com/Tencent-Hunyuan/HY-Motion-1.0) ·
[W3C status messages](https://www.w3.org/WAI/WCAG22/Understanding/status-messages.html)
