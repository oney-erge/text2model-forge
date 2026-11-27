# Text2Model Forge plan

Updated 27 November 2026 · the single plan for this repository. It replaces the first-run and adoption plan and the judge and
speed addendum (both kept in [docs/archive/](archive/) for their evidence), the work items that were in
[ROADMAP.md](../ROADMAP.md), and the two earlier plan pages. Change this file instead of starting another plan, and
date every number you add.

## What done means

1. **Text or a picture in, a usable game asset out.** A typed brief, a concept image (or the user's picture, cut out),
   a 3D mesh, cleanup, texture, and an optional rig and animation. The result is a GLB that reimports and matches the
   brief. A user can stop at a textured model or at a rig and add motion later without regenerating anything.
2. **Fast on the machine it runs on.** On an RTX 5090, a stool goes from brief to judged, textured GLB in **under 60 s
   warm**, then 30 s. A textured, rigged humanoid with one clip takes under 3 minutes. Cold start and model downloads are
   reported separately and never hidden.
3. **A local 9B judge that works.** Use `qwen3.5:9b` wherever a stage needs visual judgment or a typed correction. Let measurements settle geometric questions, ask the reviewer narrow questions with the evidence it needs, and compute the verdict in code. Qualify this configuration first on a held-out corpus.
4. **The AI optimizes; the person chooses how often to be asked.** Autonomy 1 (guided), 2 (checkpoints), 3 (autopilot),
   plus a documented hands-off setting that asks nothing at all. Every AI decision is recorded as the AI's.
5. **Every model is a setting.** Concept, image-to-3D, texture, rig, motion and judge are config keys. Their defaults are
   chosen by measurement on the target hardware, with the licence checks that already exist.
6. **A first run without friction.** One command installs everything, including the 9B, with real progress. A sample
   project opens before any download, and the README shows a real result.
7. **Every run leaves data an AI can analyse.** One documented layout records time, model calls, renders, measurements,
   decisions and environment, so an agent can find where to optimize without rerunning anything.

## Where it stands

Evidence reviewed 27 November 2026. The run IDs and paths below refer to local records in the sibling `forge-bench/` directory. A fresh checkout can reproduce the *procedure* using the commands in [Setup](setup.md#fresh-machine-checks) and [Run data](run-data.md). The original run folders and model weights are outside Git.

| Area | Observed evidence | Remaining decision |
|---|---|---|
| First run | Stock Ubuntu 24.04 opened Studio in 14 s, opened the synthetic tutorial, and restarted in 2 s. That fresh GPU install stopped after **62 min** with curl exit 92 (HTTP/2 transfer interrupted), before `make`. Earlier install/repair timings of 29m58s and 27m42s came from a separate attempt. | A subsequent launcher change resumes interrupted downloads. Prove recovery on a fresh GPU install and repeat the complete path through a verified GLB on the current revision. Time Windows and macOS core installs separately. |
| Geometry and speed | Run C took 26m26s. `speed1` took 233 s with backdrop trapped between stool legs. After the cutout fix, `speed2` took 195 s and produced a clean round seat but four legs for a three-legged brief. Both speed runs used the earlier 8B reviewer. | Preserve the better cutout and improve agreement with the brief and surface. |
| Live 9B | On 26 November 2026 (Guatemala time), RTX 5090 run `speed3` failed at D8 after 261 s. `speed4` delivered a 14,393,176-byte GLB in 181 s of pipeline work. The D10 review flagged intersecting or floating legs and lost wood grain. The manifest records AI approval, needs attention at D3/D8/D10 and `release_eligible=false`. Its D10 checklist ran in shadow mode. | No five-run accepted median or human-confirmed release from these examples. See the deciding-checklist campaign below. |
| Live deciding checklist | The 27 November RTX 5090 campaign started five stools. Four finished in the saved snapshot (median **169.6 s** for those four). One passed the campaign acceptance rule in 176.2 s with D8 flagged. Three had four ground supports and received `reject` at D10 despite reaching `completed`. The fifth run was interrupted at D2. **Causes, from the saved runs:** all three four-legged results came from concepts that *passed* the D1 leg count, but drawn front-on with one leg pointing at the camera; Hunyuan3D then added a hidden fourth leg. In one run a later three-legged mesh passed every measured check, yet the visual referee kept the four-legged one, and the D2 reviewer had rejected it for raw topology that D3 repairs. Both of those are fixed in `e160e4e`; the front-on concept is not. | Require a viewpoint at D1 that shows every leg separately (§10 step 1), then rerun `stool-speed`. Record the fifth outcome and obtain independent visual verdicts. The campaign manifest says `unversioned`. Capture a verifiable source revision for a published baseline. |
| Live stack check | 27 November, Ubuntu container on the RTX 5090: `doctor --deep` passed every live check (ComfyUI nodes and checkpoints, Z-Image, depth ControlNet, the 9B endpoint, Blender). The first one-stool smoke run then failed at D9 with `FileExistsError`: worker job folders were machine-wide and the campaign reused an earlier campaign's run id; a stage that failed before output also could never be resumed. Fixed in `19deec6`; the rerun completed brief to GLB in **188 s** with visible wood grain, and D10 correctly rejected it (11 of 12 checks): its concept again showed three legs front-on and the mesh had four. On this Windows host Studio runs, but ComfyUI was never installed, so native Windows generation is untested. | Rerun the smoke after every change to workers or launchers (`forge-bench/tools/run-long.sh smoke`). Qualify the Windows full install (§7). |
| 9B offline judge | On 22 labelled stools, the broad strategy approved 3/17 defective cases and rejected all five clean cases. The fixed-reference checklist approved 0/17 defective cases, passed **1/5** clean cases, rejected one and returned uncertain on three (2.14 s/case excluding rendering). Two clean and two defective cube/sphere development controls gave one clean pass, one clean uncertain and zero defect approvals. | Improve material evidence and validate on independently labelled source meshes before claiming general accuracy. Frozen fixture scores do not measure whole-pipeline latency. |
| Runtime judge | Native launchers, catalog, base profile and judge bench use `qwen3.5:9b`. The `8gb` profile uses 4B. Compose's optional model pull and Studio config now agree on 9B. D1 records brief checks, D2/D3 use measurements, and D10 now defaults to `decide` on the static delivery path. | Exercise the measurement-unavailable fallback on live assets and validate on new asset families. [Pipeline behavior](pipeline.md) |
| Optimizer and gates | D1–D3 accept typed corrections. The plateau limit is one. The hands-off profile exists. Ordinary level 3 keeps the human release hold. | Measure whether corrections improve accepted yield. D8 exposes a static-paint denoise setting and still has no typed optimizer operations. |
| Animation | The biped path has a heuristic rig and donor-clip retargeting. Static props skip D4–D7. | Qualify a rig-only textured delivery and adding motion later (§5). |
| Campaign and diagnostics | The resumable `campaign` command, bundled plans, stage measurements, `profile` and the [data dictionary](run-data.md) exist. | Distinguish mechanical acceptance, judge uncertainty, infrastructure failures and independent human acceptance in published results. |

## 1. Speed: where the stool's 233 s went and how to reach 30 s

`speed1` was before the cutout fix; `speed2` after it. Each lever is tested first as a stage replay on saved inputs,
then end to end.

| Stage | `speed1` | `speed2` | What the time was (`speed1`) | Lever | Target |
|---|---:|---:|---|---|---:|
| D0 brief | 7.8 s | 7.1 s | One free-text call took 6.5 s for 30 tokens, which is model load. | Load the 9B at run start, in parallel with ComfyUI, and keep it loaded. | 2 s |
| D1 concept | 24.5 s | 22.8 s | Two Z-Image jobs took 12.9 s including load, and two plan calls 6.6 s. | Keep Z-Image loaded and make one plan call. Check the concept against the brief (leg count, single object, plain backdrop) **before** paying for D2. `speed2` shows this is the top quality fix as well. | 6 s |
| D2 mesh | 92.9 s (3 tries) | 61.0 s (2 tries) | 3 Hunyuan3D jobs (50.6 s), 3 diagnostic renders (17.6 s), 15 model calls (21 s). | (a) One attempt: the cutout fix took this from three to two. (b) Measure the raw mesh (0.5 s) before any model call and reject it on measured defects. (c) ~~Fewer sampler steps or Hunyuan3D-2 Turbo~~ measured 27 Nov on saved three-leg cutouts: 10 and 5 steps lost legs (1 support), and Hunyuan3D-2mv Turbo took 11 s against 17 s but built four legs on both; not adopted. (d) TRELLIS.2 at 512³, a *textured* mesh in ~3 s on an H100 per its README, which would also remove D8 for props. | 5 s |
| D3 cleanup | 42.3 s (3) | 39.2 s (2) | 27 renders took 23 s. | One attempt. Skip candidate renders while measured checks pass; render once for the final review. | 4 s |
| D8 paint | 54.8 s | 55.0 s | Two SDXL paint jobs (22 s) and 30 verification renders (20 s). | One paint pass with measured underside coverage and fewer verification renders. Skip D8 when the D2 backend returns texture. | 8 s (0 with native texture) |
| D9 delivery | 8.8 s | 8.3 s | Four source renders (7.5 s). | Reuse earlier renders by content hash; render the judge views once. | 2 s |
| D10 review | 1.7 s | 1.9 s | One broad review call. | The checklist judge: measurements plus 2–3 narrow calls, about 2 s each when warm. Measure the live deciding checklist separately. | 5 s |
| **Total** | **233 s** | **195 s** | 30 model calls (56.9 s), 50 renders (50.7 s); `speed2`: 24 calls (47.5 s), 46 renders (42.0 s) | | **≈ 32 s** |

**Order.** (1) Keep the saved cutout regression and use `speed2` as the first post-fix baseline. (2) Keep models loaded: measure peak VRAM with Z-Image Turbo, the
Hunyuan3D shape model, SDXL and the 9B together. If they fit in 32 GB with margin, a 5090 profile stops unloading
between stages; if not, unload only the largest. (3) Measure first: no model call where a measurement already decides.
(4) Replay D2 across steps, Turbo and TRELLIS.2 with [replay_hunyuan.py](../scripts/replay_hunyuan.py) and a matching
TRELLIS replay, and rank by accepted meshes per attempt, then time per accepted mesh. (5) Single-pass paint or native texture. (6) Render
reuse by hash across D3, D8, D9 and D10.

**Done when** five matched warm stool runs have a median under 60 s and later under 30 s, all five are accepted by
the checklist judge and a person agrees, and the trace accounts for every second. Cold start is reported beside it.

## 2. The 9B judge: use it so it works

On the frozen stool set, changing the questions and evidence changed the verdicts with the same 9B model. The following is the target review contract. The current wiring is in [Pipeline](pipeline.md).

1. **Measure first.** [mesh_measures.py](../src/text2model_forge/mesh_measures.py) answers supports at ground level,
   floating pieces, holes, thin sheets and strands, seat shape, uprightness and triangle budget in under 3 s. Each
   measurement reports its assumptions, and an ambiguous measurement is reported as `unknown`, not `pass`.
2. **Requirements come from the brief, once.** D0 writes a typed list: id, source text, severity, how it is verified
   (measured or visual) and which evidence it needs. D1, D2, D3, D8 and D10 judge the same list. The written brief
   outranks a generated concept: a three-legged brief with a four-legged concept fails at D1.
3. **One narrow question per call.** Phrase it so "yes" means pass, put the observation field before the answer, and
   allow `cant_tell`. Use temperature 0, hidden reasoning off, a strict JSON schema with a small enum answer, and about
   300 answer tokens. Ask about palette, grain and parts separately, never "is it good?".
4. **Give each question evidence that can answer it.**
   - Leg count: an underside view and a three-quarter view.
   - Sheets or fragments: a crop of the region the measurement flagged, marked, beside the same region unmarked.
   - Material and grain: a native-resolution crop under even light.
   - Parts against the concept: a render from the concept's camera angle.
   - Every image is labelled with its view and scale.
5. **Ask critical visual checks twice** in a different view order. Disagreement counts as `unknown`.
6. **Code decides.** A failed critical or major check rejects, and an unknown required check is uncertain. For an
   uncertain check, fetch better evidence once (another view, a crop, a measurement). If it is still unknown, follow the
   autonomy setting: level 3 delivers the best attempt flagged *needs attention*, and levels 1–2 ask.
7. **A verdict feeds the optimizer.** The failed check, its evidence and its numbers go into one typed correction (§3).

**Target stage coverage.** D1 currently derives checks from the compiled brief. A single versioned D0 requirement list shared by every applicable stage remains open.

| Stage | What it checks | What happens on failure |
|---|---|---|
| D0 | Extracts the requirement list (text only) | Chunked structured extraction, as today |
| D1 | Concept against requirements: count visible, single object, plain backdrop, parts | Regenerate with a typed prompt correction before any 3D work |
| D2 | Measured checks on the raw mesh, then one visual check against the concept | Seed, steps or octree correction, or back to D1 with "show all three legs clearly separated" |
| D3 | Measured topology and the visual-change budget | Cleanup correction (as today) |
| D8 | Measured paint coverage, then palette, grain and material on crops | Paint correction (new: denoise strength, material wording, an underside view) |
| D4–D7 | Weight coverage, posed deformation, foot contact, equipment drift, measured first; narrow questions on posed renders | Rig or retarget parameter correction |
| D10 | The full checklist on the reimported GLB | Deliver, deliver flagged, or ask, per autonomy |

**Model.** Hold `qwen3.5:9b` and its digest fixed while testing changes to the views, measurements and questions. Record quantization, renderer and cache state with each result. Benchmark another quantization only when the acceptance or latency target identifies a need.

**Qualification.** `decide` is the configured D10 default. A live `shadow` comparison records the checklist beside the broad review. For release qualification require:

- smoke set: 0 critical defects approved, and hiding evidence must produce `uncertain`;
- held-out set: at most 5% critical false approvals, at most 10% clean rejections, at least 90% decisive answers on
  clearly observable checks, and under 3 s per warm call.

Freeze the cases, references, labels and model digest before scoring. Split by source mesh to prevent leakage. Report raw counts and denominators for false approvals, clean passes, clean rejections and abstentions by asset family and source. Report clean acceptance and the denominator for missing critical observations explicitly. Require at least 90% of objectively clean held-out assets to pass so abstaining on every clean asset cannot qualify the judge.

**Bench gaps to close first.**
- Independently sourced references for held-out cases. The development stools already have procedural reference meshes.
- Material crops.
- Add crate, barrel, chair and sword families beyond the existing cube/sphere controls.
- A held-out set grouped by source mesh.
- Labels reviewed by a person who did not write the fixture.

## 3. The optimizer loops

- D1–D3 support typed corrections. When two attempts have the same gate status and different recorded counts of measured failures, the one with fewer wins before the visual referee is asked. The plateau limit is one. This comparison ranks two attempts at the same stage. Routing a defect to an earlier producer is the proposed work in §4.
- **Add**, each with a stage that genuinely reads the value and a test:
  - D1 prompt corrections driven by failed concept checks;
  - D2 corrections driven by measured failures;
  - D8 paint operations.
- **Acceptance rule:** a correction is kept only if the failed check now passes and no other measured check gets
  worse. The referee decides only visual-only comparisons.
- **Benefit is a number:** the campaign runs optimizer-on and optimizer-off arms with the same seeds and reports
  accepted assets per start, time per accepted asset, and checks fixed. A tie or loss is reported like a win.

## 4. Gates and autonomy

Keep levels 1–3 and the `human_stages`/`ai_stages` overrides. The `hands-off` profile sets level 3 with
`release_requires_human = false`. A successful hands-off run records the AI actor and can be release-eligible without human confirmation. Worker failures can still stop it. Ordinary level 3 retains the release hold by default.

Test that level 3 and hands-off never block on input in Studio, the CLI or MCP. Test that levels 1 and 2 stop at exactly
their gates. Test that the settings survive resume and reopening in another interface.

### Cross-stage recovery and end-to-end reliability

A measured example of error propagation: in the 27 November campaign the approved concepts had the right leg count, but drew it front-on with one leg toward the camera. Reconstruction then invented a hidden fourth leg, and every later D2/D3 attempt on the same cutout repeated it. The defect shows at D2, but only D1 (a different viewpoint) can fix it, so another reconstruction is a poor use of the remaining budget. A wrong count in the concept itself propagates the same way. For a character, a pauldron can look correct at rest and collide with a helmet when the arm rises. Carry the intended use, the evidence that supports it and the stage that can change it through the run.

| Where to check | Shared requirement and evidence | Cheapest useful next action |
|---|---|---|
| D0 → D1 → D2 | Store each required part, count, handedness, attachment and requested motion under a stable requirement ID. Use the motion requirements during generation. For a shield raise, keep the shoulder joint identifiable in the concept and allow clearance under the pauldron in the mesh. Check both outputs against the same requirement ID. | If the concept already has the wrong count, correct D1. If the concept passes and the mesh loses a part, change D2. Preserve the original brief as the authority. |
| D2/D3 → D4–D7 | For an articulated brief, try an inexpensive proxy rig and two poses taken from the requested motion, e.g. a raised shield and a bent elbow. Record joint coverage, weight normalization, equipment attachment and collision evidence, with tolerances from the spec. | Bad landmarks go to D4, detached weights to D6, and geometry restricting a sound joint to D2/D3. Try a retarget edit at D7 only when the rest mesh and pose probes pass. |
| D8/D9 → delivery | Reimport the selected mesh, rig, skin, material and clip together. Render the rest pose and the same stress poses with the final equipment and surface. Bind every check to the hashes it examined. | Repaint material drift at D8. A failed deformation or changed mesh reopens its owning stage. Reuse valid upstream evidence and rerun all checks that consumed a changed artifact. |

**Smallest implementation.** Extend the existing typed spec, evidence and optimizer episode with requirement ID, producing stage, observed failure, candidate hashes and one allowlisted repair target. Start with count drift on the stool and equipment/arm clearance on one biped. Use the existing decision and invalidation mechanisms. Preserve earlier decisions and their hashes. Pause at any explicitly human-owned gate before replacing its approved candidate. Reject stale evidence after resume. Defer a general dependency scheduler until these two cases demonstrate a need.

**Autopilot policy to compare.** Keep today's local retry as the control arm. The proposed arm may request a more informative observation for an unknown, apply one local typed correction for a localized defect, or route once to the earliest producer supported by evidence. Track repair attempts per requirement and the remaining run budget across stage changes. Prevent a repeated candidate/operation cycle, retain the best verified candidate, and stop with an explicit unresolved requirement on exhaustion. With `deliver_best` this may save a flagged candidate. With `fail` it stops. Neither outcome counts as a quality pass. Keep the human release policy independent.

**Joint worker trial.** After the proxy check works, compare the sequential biped path with one optional worker that proposes topology, a skeleton and skin weights together. Require the existing worker response to identify all artifacts, coordinate system, vertex/weight correspondence and lineage. Promote the compatible set atomically after two pose probes and reimport. A partial output or a version mismatch leaves the previous set selected. Keep the same brief, evidence, evaluation poses and budget for both arms.

**How to measure propagation.** For a path with eight required stages, first-attempt end-to-end success is the product of the eight *conditional* probabilities of passing given that all preceding stages passed. If each is 90%, the illustrative yield is 43.0% (`0.9⁸`). This is not a measured Forge rate. Marginal pass rates, repeated attempts on the same mesh, and paths that skip rigging cannot be multiplied together. Measure each asset family and autonomy policy separately:

- Record starts, first-pass yield, accepted deliveries per start within budget, time per accepted asset (including failed starts), and uncertainty. Keep infrastructure errors in the starts denominator and report their count separately.
- Track the first stage where a defect existed, where it was detected, the chosen repair, retries, regressions and human verdict. Freeze briefs, seeds, model digests and budgets when comparing the local and routed policies.
- Force three regressions before promotion: wrong concept count survives a locally faithful reconstruction, static armor passes while a posed arm clips, and an outage yields no verdict. Accept the new policy only if the correct producer reopens, stale evidence cannot approve delivery, human decisions survive, and the paired corpus improves human-accepted yield within the same budget. Report ties, losses and the sample size.

**Contract migration.** Studio D3 is cleanup and D4 is canonical structure. The worker/compiler `AssetStage` enum persists `D3_anatomy` and `D4_topology`. Their ordinal suffixes cannot identify the same work across systems. Label the namespace in reports and MCP outputs, introduce an explicit role-based mapping for new events and requests, and round-trip old worker requests, approvals and resumable projects in tests before changing any wire values. [Current stage vocabularies](pipeline.md#stage-identifiers)

## 5. From text to animation

| Path | Stages |
|---|---|
| Static prop | D0 brief → D1 concept → D2 mesh → D3 cleanup → D8 texture → D9 package → D10 review |
| Character | adds D4 rig, D5/D6 skin and structure checks, and an optional D7 motion |

Work, in order:
1. **Texture before motion, and rig-only delivery.** A skinned, textured GLB with zero clips gets its own delivery role
   and hash. "Add motion" works on that saved rig without regenerating mesh or texture.
2. **A learned rig.** Qualify UniRig against the heuristic on 20 varied meshes for landmarks, normalized weights and
   deformation in two poses. Confirm its licence on the repository before it enters the catalogue.
3. **Motion.** The licensed donor-clip library stays the default. Qualify HY-Motion 1.0 Lite (text to motion, humanoid
   only) as an option. Its Tencent community licence has territory terms, which the existing lineage checks must carry.
4. **Judging motion:** measured foot contact, joint limits and equipment drift first, then narrow questions on posed
   renders.

**Done when** an armoured humanoid from text, and one from a plain-background picture, each reimport as textured and
skinned with zero clips, then gain one clip later, in under 3 minutes warm.

### Directional character sprites

Render every requested direction and clip from the same rigged, textured master with the same equipment sockets, camera scale, pivot and animation time. The baked surface and locked master already support this. Sheet QA now compares visible pixels at every matched frame across directions and reports copied footage. East/west clips also get an advisory facing check. In a 27 November spot check of 24 existing sheets from two characters, both idle and walk pairs appeared to face the same way on the contact boards. The advisory flagged idle and walk on both characters. With cell dimensions and frame counts taken from their Unity import metadata, the existing baseline check also found up to 10 px of alpha-bound drift in 256 px cells using the default 1 px tolerance. The boards and hashed QA reports are listed under Sources. This spot check used existing sheets. Attachment side still needs socket evidence. [Renderer and QA behavior](sprite-renderer.md#directional-consistency)

For a minimal next proof, use one asymmetric biped with a shield or other one-sided feature. Export the same idle, stride and contact poses in all four cardinal directions. Alongside the sheets save the camera orientation, frame time, master hash and projected socket/visibility for each view. Compare only visible landmarks at the same phase. An occluded hand is unknown, and a screen-side reversal can be correct when the camera rotates. Show source evidence and final cells side by side at gameplay size. Qualify on a clean control, a swapped view label, a copied view, a wrong-side attachment and a one-frame equipment slip. Require the expected finding with the affected direction and frame, and no failure on the clean or legitimately occluded controls. Re-render from the same master for a camera error and route a proven attachment defect back to its producer.

## 6. Every model a setting, defaults by measurement

| Step | Setting | Now | Candidates to measure | Licence note |
|---|---|---|---|---|
| Concept | `studio.concept_backend` | Z-Image Turbo / SDXL turbo | Z-Image Turbo at 768 and 1024 px | Checked by lineage |
| Image to 3D | `stages.D2.backend` | Hunyuan3D 2.0, 20 steps | TRELLIS.2 512³/1024³ (fewer steps and 2mv Turbo were measured and rejected, §1) | Hunyuan3D has territory exclusions; TRELLIS.2 is MIT per its model card and needs 24 GB or more |
| Texture | `stages.D8.denoise` (static paint strength) | SDXL depth-guided paint, denoise 0.8 (0.44 painted wood flat; one stool) | denoise on non-wood props; single pass; native TRELLIS.2 texture | Checked by lineage |
| Rig | D4 rig settings (backend selection planned) | heuristic | UniRig | Verify before use |
| Motion | `stages.D7.donor_motion_id` | donor-clip retarget | HY-Motion 1.0 Lite | Community licence, territory terms |
| Judge and optimizer | `studio.model` | `qwen3.5:9b` on the native stack | hold digest fixed during judge evaluation | Apache 2.0 |

Select defaults from comparable campaigns (§8) by human-accepted assets per start first and median time second. Lineage must permit
the intended release. The 5090 profile and the 8 GB profile keep separate defaults, and each default records the
campaign that chose it.

## 7. First run and the user's experience

Implemented (historical evidence in the archived plans):
- setup form ownership and image-only start;
- service-retry drafts and "budget unmeasured";
- release status from standing approvals, and MCP attribution;
- report path scrubbing;
- depth ControlNet install and preflight.

Still open, in order:
1. **Qualify the existing full-install command** on a fresh machine and through an interrupted download. Show bytes per file, collect licence choices before the download, and resume verified partial progress. Record the result of `doctor --deep` and a live worker smoke check before the first project. Keep the sample usable while models download.
2. **The front door.**
   - The empty dashboard now makes **Open offline walkthrough** its primary action. Test whether first-time users find it without guidance.
   - The README now gives the recorded stool result and reproduction command. Publish a shareable concept, mesh preview and verdict together once provenance is checked.
   - A real example is labelled *Recorded live run*; the tutorial is labelled *Synthetic walkthrough*.
3. **While it works.** Studio and the CLI show phase, attempt, the latest preview, the check that triggered a retry,
   and elapsed time. Progress never goes backwards.
4. **When it finishes or stops.**
   - Show the brief beside the final evidence, the weakest check with its crop, and one valid next action.
   - Make the difference clear between a saved candidate, an AI-approved asset and a release-confirmed asset.
   - Report the reason in plain words and keep the raw log expandable.
5. **Clean installs on Windows 11 and macOS core mode,** timed for Studio, first concept and first GLB separately.
6. **Five first-time users:** four of five find the example and explain its verdict within 60 s, unaided.
7. *Optional:* "Inspect my GLB" — four views, triangle count, size and budget for a model the user already has.

## 8. Tests and the data they leave

| Tier | What | Budget | When |
|---|---|---|---|
| T0 | Unit tests: verdict truth tables, missing images, stale caches, contracts | full suite ~3.5 min; judge rules in seconds | every change |
| T1 | Judge smoke: 9B on cached renders, clean, defective, ambiguous and real cases | ~1 min | every prompt, schema or camera change |
| T2 | Full judge set plus held-out set, view order repeated | ~5 min | before merging a judge change |
| T3 | Stage replays from saved inputs: D2 (`replay_hunyuan.py`), D3 and D8 on frozen meshes, render benchmark | 10–60 s each | every performance change |
| T4 | Campaign: five props (stool, crate, barrel, chair, sword) × optimizer on/off × 3 seeds, warm, one GPU job at a time | ~30 min at 1 min per run | nightly or on demand |
| T5 | Clean container: cold install, then the default crate (pass `--brief` to test the stool) | download-bound | release candidates |
| T6 | Browser walkthrough: tutorial, image start across a service outage, completion view at desktop and phone widths | ~5 min | user-interface changes |

The installed campaign runner ships `stool-speed` (five repetitions), `static-props` (five props once) and `optimizer-ab` (three props, two arms, three repetitions). T4 above is the target matrix. Bundled repetitions currently have no explicit shared seed. Use the [campaign commands, resume rules and acceptance definition](run-data.md#a-campaign) when reporting results.

## 9. Documentation

[Setup](setup.md) owns install commands, failure recovery and prerequisites. [Pipeline](pipeline.md) owns stage inputs, outputs and judge modes. [Run data](run-data.md) owns file locations and benchmark recipes. [Autonomy](autonomy-and-optimizer.md) owns gate and optimizer settings. Keep the [README](../README.md) example tied to an identified run and the [worker guide](worker-guide.md) tied to actual hardware qualification.

## 10. Order of work

1. **Qualify the stool and the 9B verdict.** First fix the measured cause of three of four rejections: a D1 concept
   check (and prompt wording) for a viewpoint that shows every leg separately, verified on the saved concepts before a
   GPU run. Then run the held-out judge checks in §2, then five matched warm generations with the current D10 mode. Record all starts, failures, abstentions and a person's verdict on each GLB. Pass when all five meet the three-leg, round-seat, grain and no-sheet brief and the median pipeline time is under 60 s. Report the first cold run separately.
2. **Establish the five-prop baseline and optimizer benefit.** Exercise the first cross-stage repair on the wrong-count fixture (§4) before expanding the corpus. Extend the existing campaigns with paired generation seeds, a warm-up policy and separate infrastructure-error accounting. Compare accepted assets per start and time per accepted asset, report the number of pairs and blinded human preferences, then choose backend defaults. Retain the 30 s stool goal as a later performance milestone.
3. **Prove first use.** On a clean Ubuntu GPU machine record the download, interruption/resume, service readiness, first concept, first GLB, bundle verification and release state. Time Windows and macOS core walkthroughs separately. Then test whether four of five first-time users can find the example and explain its verdict within 60 s (§7).
4. **Qualify rigged and animated delivery.** Compare the sequential and joint biped paths with the pose and directional sprite tests in §§4–5. Reimport the textured rig, add a clip on the saved rig, and check weights, deformation, foot contact and preserved equipment for both text and image inputs (§5).

**Release exit criteria** (from the roadmap):
- Clean installs pass on Windows, Ubuntu and macOS core mode.
- The static-prop corpus yields valid textured GLBs for 8 of 10 prompts per supported GPU configuration.
- Every published sample carries timings, peak VRAM, hashes, backend revisions, review decisions and licence lineage.
- No globally blocked model reaches a globally cleared release.
- Archives and containers ship checksums, an SBOM and provenance.

Later: optional Unity and Godot validation adapters, with glTF validation as the portable baseline.

**Non-goals.**
- Training a foundation model.
- Claiming generated output is automatically production-ready.
- Hosting Studio as an unauthenticated public service.
- Hiding model or territory restrictions behind the installer.

**Risks.**
- Faster settings can lower quality, so every speed change reports the accepted-asset rate beside the time.
- The synthetic labels have not been reviewed by anyone independent.
- Hunyuan3D's territory licence and TRELLIS.2's memory floor may force different defaults per region and per card.

## Sources

- [Qwen3.5 model tags](https://ollama.com/library/qwen3.5/tags). Record the installed 9B digest with each comparison.
- [TRELLIS.2 README](https://huggingface.co/microsoft/TRELLIS.2-4B/blob/main/README.md): 512³ ≈ 3 s, 1024³ ≈ 17 s on an H100; 24 GB minimum.
- [FlashVDM](https://github.com/Tencent/FlashVDM) and its [paper](https://arxiv.org/abs/2503.16302): Hunyuan3D-2 Turbo shape in about 1 s.
- [UniRig](https://github.com/VAST-AI-Research/UniRig) and the [Puppeteer paper](https://arxiv.org/abs/2508.10898): learned rigging candidates.
- [HY-Motion 1.0](https://github.com/Tencent-Hunyuan/HY-Motion-1.0) and its [paper](https://arxiv.org/abs/2512.23464): text to motion, humanoid only, with a Lite model.
- Local evidence: `forge-bench/judge/results/`, `forge-bench/stage-replay-20261126/`, `forge-bench/fresh-install-20261126/`, `forge-bench/campaigns/stool-speed-24edd66/`, `forge-bench/sprite-review-20261127-1b0b4e2b/`, and the archived plans.
