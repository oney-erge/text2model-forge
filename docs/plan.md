# Text2Model Forge plan

Updated 1 December 2026 · **the only plan for this repository.** It absorbs the earlier plans, the roadmap and the
public-readiness execution order (their full text is in Git history). Change this file instead of starting another
plan, and date every number you add.

The first-run and adoption work is in §6 and M6. The judge and speed addendum is covered by §§2–3, §5 and §7.
The roadmap’s priorities are in §8, and the public-readiness gates are in §9. The
[release checklist](../.github/RELEASE_CHECKLIST.md) tracks the checks for a particular release commit.

**The priority is to preserve the user's intent and the evidence for each selected candidate from brief to export.** The per-requirement 9B judge and repair actions are wired into the static pipeline. The 29 November audit found that a quoted requirement can be interpreted incorrectly, a selected candidate can inherit another attempt's verdict, and parallel calls can overwrite their own logs. Fix those hand-offs first, then qualify accuracy and the optimizer on labelled assets, then remove measured work from the critical path. Run rig-only qualification alongside this work on frozen inputs.

A second audit the same evening profiled 13 runs end to end, built ten new briefs and labelled 29 finished assets blind (§1.4 rows 5–9, §3.4, §5.2). Its main finding is holistic: **the loop spends most of its extra time chasing requirements it cannot verify, and nothing remembers that.** Ten new briefs used 41 extra stage attempts. The six repairs that were verified all failed, and concept, paint and final-stage repairs were never verified. The order stays: hand-offs and one run checklist first, then accuracy, then speed.

**30 November: the next work is [paint that matches the concept and one run-wide supervisor](#next-paint-that-matches-the-concept-and-one-supervisor-that-sees-the-whole-run-30-november).** The painter
never used the concept's pixels, and the optimizer had neither a record of what earlier stages saw nor levers that
could act on paint.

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
| Characters | Not working end to end: the heuristic rig does not fit generated meshes, and motion needs exactly one right-hand weapon. |
| First run | Windows full install measured once. Fresh Ubuntu GPU install not repeated since the download-resume fix. |
| Your requirements | Judged per requirement at D1, D2, D3, D8 and D10 since 29 November. Calibration on 29 finished assets in §5.2 (judge before the run-checklist change): reliable for parts, materials, states and absences; weak for counts of repeated parts (14/18), shades and colours on lit renders (10/13) and attachment. Intent lost something in 10 of 17 brief families, mostly positions. |
| Run checklist (29 November, later) | Built: positions and corrections from the user's words, system rows, the observer no longer sees the brief, located counts, part crops, mesh checks for floating, separate pieces and base shape, verdicts per candidate, reviews written from the verdicts, a repair ledger with verification and a stop after two ineffective changes, composed concept prompts for generator backends, skills on the failure card, a `chooser` setting. 30 November: scorecard in §5.2; ten briefs rebuilt in 1699 s (2292 s before) with 73 rows against 41. **Biggest gap:** D8 paints vertical lines for a horizontal stripe and cannot give one part its own colour (a cork stopper stays purple) although the concept shows both. |
| Thin-sheet detector | Flags all 28 meshes of the detector set, including the 12 that two labellers call clean; misses the four crates with junk inside (§5.2). |
| Tests | Windows working tree, 1 December: 891 passed, 7 skipped; offline demo completes D10. Earlier Linux snapshot: 737 passed. |
| Repository | Work is on `work/first-run-ux`; keep checkpoints focused and preserve machine-local configuration (§10). |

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
calibration of D8/D10 part measurements, `surface.recolor_part`, hidden-side and exclusion repairs remain open. The existing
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

**This comes before the rest of §8.** The shapes are right; the paint is not. In the 30 November rebuilds, the
potion's concept shows a brown cork and the delivered GLB has a purple one. The mug's concept shows two clean red
bands; the GLB has dripping vertical red streaks. Compare `D1_concept/.../geometry_ready_rgba.png` with
`D9_delivery/.../source_front.png` in `forge-bench/implement-live-20261130/ws/studio/runs/potion3` and `mug4`. The
optimizer saw these failures and could not fix them. Each problem has one root cause.

### N.1 Why the paint does not match

1. **The concept's pixels never reach the surface.** D8 renders the mesh. SDXL img2img (10 steps, denoise 0.8, depth
   ControlNet) then repaints every view in one grid. It works from a *text* prompt over a semantic base coat
   (`sprites/bake.py`, `resources/adapters/bake_surface.py`), so colours, stripes and part colours are re-imagined
   from words. The uncommitted 30 November change puts the concept cutout in the grid's first cell and its colour
   names in the prompt. That cell is not aligned with the mesh and is repainted too, so it only nudges the palette.
2. **The one projection tried had no camera registration and no occlusion test.** It coloured the mage correctly
   but painted the lantern's open window wrongly, and was removed.
3. **Nothing measures colour against the concept.** D8 asks the 9B about lit renders. Colour on lit renders is the
   judge's weakest kind (10/13, §5.2), and a purple cork passed as cork.
4. **The repair levers cannot act.** D8 offers `surface.repaint` (the same text painter at a higher denoise) and
   `route.concept`. Neither can put the concept's brown on the cork. D10's `route.surface` reruns the same painter.

### N.2 The new painter: the concept is the colour source

For each surface point, the first source that covers it wins:

| Source | Where it applies | How |
|---|---|---|
| 1. The concept, projected | Surface the concept camera sees nearly head-on | Register the concept camera to the mesh, then project with a depth test |
| 2. The reconstruction's own colour | Everywhere, if the D2 backend generates colour (TRELLIS.2, Pixal3D: N.6) | Carry it through D3 by closest-surface transfer |
| 3. Symmetry | The hidden side of a symmetric object (mug, potion, barrel, stool) | Mirror or rotate the projected side, chosen by a symmetry measurement on the mesh |
| 4. Generated | Hidden surface not covered above | SDXL + depth ControlNet *inpainting* only the uncovered pixels of each view. Prompt it with the concept's measured palette; start from colour grown outward from the seen surface |
| 5. Semantic base coat | Last resort | Today's base coat |

1. **Register the concept camera** (code, about 0.5 s). Extend `geometry_metrics.silhouette_agreement` from its four
   axis-aligned guesses to a small search: facing axis, yaw ±20°, elevation 0–35° (the mug concept looks down at
   about 20°), orthographic or a 30–50° field of view. Then fit scale and offset by silhouette IoU against the
   concept's alpha. Save the camera, the IoU and a per-pixel agreement mask as D8 evidence. Below an IoU of 0.80
   (initial value), project only where the masks agree locally.
2. **Flatten the reference** (code). Concepts carry outlines and painted highlights, and the potion has both. Cluster
   the cutout's colours in Lab (k≈8) and replace each pixel with its cluster's colour, which removes painted
   highlights. Then remove thin dark outline strokes. Setting: `stages.D8.reference_flatten = "palette" | "none"`.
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
- **Per part.** Do this for every colour, material and painted-part requirement:
  - The anchor (N.4 item 2) gives the part's box and its dominant Lab colour in the concept.
  - The same box, projected through the registered camera, gives the painted part's dominant colour.
  - The row's result follows from ΔE: pass at 12 or less, fail at 20 or more, unknown in between. These are initial
    values, to be set from the four controls in N.7.
- **Hidden side.** Measure the share of back and side pixels whose nearest concept-palette colour is within ΔE 15.
  Below 0.8, ask the 9B one narrow question with the front albedo beside the back albedo: does the back carry the
  front's colours and pattern?
- **Seams and leakage.** Measure the colour gradient along projection boundaries. Projected colour on surface the
  concept camera cannot see is a hard failure; the lantern control tests this.
- **Replaced.** These checks replace the broad surface critic and the free-text appearance review added on
  30 November. The 9B never overrules a measured row (§5 rule 7).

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
cork stopper (material)  pass brown    pass  pass  FAIL ΔE 34 purple  -
purple glass (colour)    pass purple   -     -     pass ΔE 7          -
F1 regression at D8: cork stopper. Concept brown Lab(48,14,33), paint purple Lab(58,30,-31).
   Part box 40-60% x, 12-26% y. The concept camera sees it (IoU 0.91).
SKILLS for F1: surface.recolor_part · surface.reproject   (route.concept not offered: D1 passed)
TRIED: nothing
```

### N.5 Faster as well as more accurate

- Projection replaces the full SDXL repaint for everything the concept shows.
- Anchors reuse the D1 boxes.
- The supervisor is called only when there are findings.
- Measured rows replace two broad critics and the appearance review.

Expected effect: D8 drops from 31 s to about 10 s. Fewer D10 routes are needed, because D8 regressions are fixed
where they happen.

### N.6 Backends that paint while they build (second step)

ComfyUI 0.46.0 on this machine already ships native TRELLIS.2 and Pixal3D nodes (`comfy_extras/nodes_trellis2.py`).
It also has `PaintMesh`, `BakeTextureFromVoxel`, `RenderMesh`, `UnwrapMesh` and `BakeTextureFromViews`
(`nodes_mesh_postprocess.py`). Their weights are not installed.

- **TRELLIS.2** generates colour together with the shape, from the image. It is MIT-licensed and needs at least 24 GB.
  Official figures on an H100: about 3 s at 512³ and 17 s at 1024³.
- **Pixal3D** builds on TRELLIS.2 and aligns the mesh to the input pixels, which would make concept projection exact.
  Its weights' licence is reported as custom; read it before making Pixal3D a default.

Add both as `stages.D2.backend` options and carry their colour through D3 by closest-surface transfer. Choose the
default per GPU profile using the four controls in N.7 plus the stool, crate and chair. Hunyuan3D 2.0 with projection
remains the path for the 8 GB profile.

If hidden sides are still poor after N.2, fall back to image-conditioned multiview texturing:
- MV-Adapter ig2mv: Apache-2.0, about 14 GB.
- Hunyuan3D-2.1 Paint: 21 GB, territory-limited.

### N.7 Order, exit and the testing budget

1. **N-a Painter** (N.2, N.3), with D8's new typed operations. Keep the `--reference-image` plumbing from the
   30 November tree. Drop the grid anchor cell and the free-text appearance review once the measured rows run.
2. **N-b Dossier, anchors, hooks, continuity** (N.4 items 1–4), shown in the report, Studio and MCP (`explain run`).
3. **N-c Skills, supervisor and context builder** (N.4 items 5–7). D10's `route.surface` then applies a surface
   skill instead of a text repaint.
4. **N-d Native-colour backends** (N.6).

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
  - an equipped figure whose shield has its own colour (the 29 November knight, or a new concept if its shield colour
    is not distinct);
- one live end-to-end run.

No campaigns, scorecard reruns or multi-arm trials until N-a to N-c are in.

*Exit:*
- On the four controls, every colour or material row the concept shows passes by measurement at D8 and D10.
- No projected colour lands on surface the concept cannot see.
- A planted D8 regression (shield painted brown) is found as a D8 finding and fixed by a surface skill without a
  concept redraw.
- D8 takes under 15 s warm.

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

**Done when** an unarmed and an equipped biped, one from text and one from a plain-background picture, each reimport
textured and skinned with zero clips, then gain one clip later, in under 3 minutes warm.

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
| Image to 3D | `stages.D2.backend` | Hunyuan3D 2.0, 20 steps | TRELLIS.2; Hunyuan3D-2mv with generated views | Hunyuan3D excludes EU, UK, South Korea; TRELLIS.2 MIT, 24 GB |
| Texture | `stages.D8.*` | SDXL base + depth ControlNet, 10 steps, from text | registered concept projection + inpainted hidden sides (Next, N.2); colour from TRELLIS.2 or Pixal3D (N.6); MV-Adapter ig2mv | MV-Adapter Apache-2.0; Hunyuan3D-2.1 Paint territory-limited; Pixal3D weights' licence unread |
| Rig | D4 settings | heuristic | SkinTokens, UniRig | §4 |
| Motion | `stages.D7.donor_motion_id` | CC0 donor clip | HY-Motion 1.0 Lite | territory terms |
| Judge and optimizer | `studio.model` | `qwen3.5:9b` | 27B as an option | Apache 2.0 |

Compare image-to-3D workers on the same crate, a handled mug and an asymmetric prop. Defaults are chosen by
human-accepted assets per start, then median time; the 5090 and 8 GB profiles keep separate defaults, each recording
the campaign that chose it.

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

**M5 — Qualify characters and directional sprites.** In parallel with M1–M4 on frozen inputs, check capabilities
at intake, compare a learned rig with the heuristic, and deliver an unarmed and an equipped textured rig. Reimport
each with zero clips, verify weights, joints, attachment and clearance in two poses, then attach a compatible
clip without regenerating the geometry. Render matched directional frames from that same rig and validate
one-sided equipment. The earlier knight statue run used the static path.
*Exit:* both case types complete the rig, clip and reimport checks in §4. Surface unsupported character and clip
combinations at intake.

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
- Records: `forge-bench/campaigns/`, `repair-bench-20261127/`, `repair-bench-loo-20261128/`,
  `optimizer-audit-20261128-68eefabc/`, `detector-set-20261128/`, `d8-replay-20261127/`, `profile-20261129/`.

## Non-goals and risks

**Non-goals:** training a foundation model; claiming generated output is production-ready by itself; hosting Studio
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
