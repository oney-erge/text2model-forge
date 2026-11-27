# Text2Model Forge plan

26 November 2026 · the single plan for this repository. It replaces the first-run and adoption plan and the judge and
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
3. **A local 9B judge that works.** `qwen3.5:9b` reviews and optimizes every stage. It answers narrow questions about
   the right evidence in strict schemas, measurements answer everything they can, and code computes the verdict. No
   step needs a bigger model. Qwen3.8 exists only at 27B, so Qwen3.5 9B is the newest 8–9B Qwen with vision.
4. **The AI optimizes; the person chooses how often to be asked.** Autonomy 1 (guided), 2 (checkpoints), 3 (autopilot),
   plus a documented hands-off setting that asks nothing at all. Every AI decision is recorded as the AI's.
5. **Every model is a setting.** Concept, image-to-3D, texture, rig, motion and judge are config keys. Their defaults are
   chosen by measurement on the target hardware, with the licence checks that already exist.
6. **A first run without friction.** One command installs everything, including the 9B, with real progress. A sample
   project opens before any download, and the README shows a real result.
7. **Every run leaves data an AI can analyse.** One documented layout records time, model calls, renders, measurements,
   decisions and environment, so an agent can find where to optimize without rerunning anything.

## Where it stands (26 November, measured)

| Area | Now | Evidence |
|---|---|---|
| Install | Clean Ubuntu 24.04 container to Studio in 14 s, restart 2 s, offline tutorial opens. A first full GPU install stopped at 29m58s; the repaired install resumed for 27m42s, dominated by model downloads. Windows and macOS clean installs have not been run. | `forge-bench/fresh-install-20261126/`, [archived first-run plan](archive/first-run-and-adoption-plan.md) |
| Stool speed | **26m26s** (Run C) → **3m53s** (`speed1`, 233 s). The changes: GPU drawing in WSL (d3d12), cached source renders, numpy mesh analysis, 16-sample EEVEE, a point renderer for huge meshes, and cleanup defaults that fit an isosurface mesh. `speed1` still ran D2 three times. | `forge-bench/e2e/speed1/`, `profile` |
| Root cause of torn stools | The green-screen cutout filled from the border only, so backdrop seen *between the legs* stayed opaque and Hunyuan3D built it as walls. In `speed1` this made a flat slab. Fixed on 26 November: 0 backdrop pixels left in all three saved concepts, 0.2 s instead of 3 s, regression test proven to fail without the fix. | `make_chroma_alpha` in [studio_comfy.py](../src/text2model_forge/studio_comfy.py) |
| After the fixes | `speed2` (same brief, clean container, 26 November 22:31): **195 s**. The mesh is now clean: 0 sheets, 0 strands, 0 floating pieces, and a round seat (fill 0.79). But it has **4 legs**, because the concept drew four and nothing checked the concept against the brief before 3D. The concept's wood grain was also lost in painting. D2 and D3 still took two attempts each, and D8 took 55 s. The judge flagged D1, D2, D3, D8 and D10 *needs attention* and shipped. | `forge-bench/e2e/speed2/`; `profile`, `mesh_measures` |
| Judge | On 22 labelled stools with `qwen3.5:9b`, the single broad D10 question approved **3/17** defective stools and rejected **5/5** clean ones (8.3 s/case). The checklist judge (measurements plus narrow questions) approved **0/17**, rejected 1/5 clean and was uncertain on 3/5 (1.98 s/case). Its uncertainty came from material grain at render scale and synthetic cases without a real concept. Measurements alone caught every geometric defect; they missed only material defects. | `forge-bench/judge/results/shadow-9b-complete-20261126/` |
| Reviewer default | Inconsistent. The installer pulls `qwen3-vl:8b-instruct`, while `base.toml` and seven code defaults name `qwen3_6_27b`. The bench used `qwen3.5:9b`. | `model_installer.py`, `profiles/base.toml` |
| Optimizer | Typed corrections at D1–D3, a blinded referee, a plateau stop (now 1), and no retries at an escalated gate. Not wired at D8 or later. No measured benefit yet. | [autonomy-and-optimizer.md](autonomy-and-optimizer.md) |
| Autonomy | Levels 1–3 work in tests and live. Level 3 ran unattended to D10, and the release hold (`release_requires_human = true`) stayed on. | [autopilot live runs](autopilot-live-runs-2026-11-25.md) |
| Animation | D4–D7 exist for bipeds (heuristic rig, retargeting from a donor clip); static props skip them. There is no learned rig, no text-to-motion and no rig-only delivery, and D8 paints D7's retargeted file, so motion comes before texture. | [studio_pipeline.py](../src/text2model_forge/studio_pipeline.py) |
| Data | `trace.jsonl`, `llm/NNNN.json` and `env.json` per run, the `profile` command, and a resumable judge bench. No campaign runner, no per-run measurements file, and no data dictionary. | [trace.py](../src/text2model_forge/trace.py), [run_profile.py](../src/text2model_forge/run_profile.py), [judge_bench.py](../src/text2model_forge/judge_bench.py) |
| Source control | Nothing from 25–26 November is committed (`work/first-run-ux`). The full suite passes: 681 passed, 6 skipped, and the demo completes. | `pytest tests -q` |

## 1. Speed: where the stool's 233 s went and how to reach 30 s

`speed1` was before the cutout fix; `speed2` after it. Each lever is tested first as a stage replay on saved inputs,
then end to end.

| Stage | `speed1` | `speed2` | What the time was (`speed1`) | Lever | Target |
|---|---:|---:|---|---|---:|
| D0 brief | 7.8 s | 7.1 s | One free-text call took 6.5 s for 30 tokens, which is model load. | Load the 9B at run start, in parallel with ComfyUI, and keep it loaded. | 2 s |
| D1 concept | 24.5 s | 22.8 s | Two Z-Image jobs took 12.9 s including load, and two plan calls 6.6 s. | Keep Z-Image loaded and make one plan call. Check the concept against the brief (leg count, single object, plain backdrop) **before** paying for D2. `speed2` shows this is the top quality fix as well. | 6 s |
| D2 mesh | 92.9 s (3 tries) | 61.0 s (2 tries) | 3 Hunyuan3D jobs (50.6 s), 3 diagnostic renders (17.6 s), 15 model calls (21 s). | (a) One attempt: the cutout fix took this from three to two. (b) Measure the raw mesh (0.5 s) before any model call and reject it on measured defects. (c) Fewer sampler steps or Hunyuan3D-2 Turbo (FlashVDM: "within 1 second on a 4090" per its authors). (d) TRELLIS.2 at 512³, a *textured* mesh in ~3 s on an H100 per its README, which would also remove D8 for props. | 5 s |
| D3 cleanup | 42.3 s (3) | 39.2 s (2) | 27 renders took 23 s. | One attempt. Skip candidate renders while measured checks pass; render once for the final review. | 4 s |
| D8 paint | 54.8 s | 55.0 s | Two SDXL paint jobs (22 s) and 30 verification renders (20 s). | One paint pass with measured underside coverage and fewer verification renders. Skip D8 when the D2 backend returns texture. | 8 s (0 with native texture) |
| D9 delivery | 8.8 s | 8.3 s | Four source renders (7.5 s). | Reuse earlier renders by content hash; render the judge views once. | 2 s |
| D10 review | 1.7 s | 1.9 s | One broad review call. | The checklist judge: measurements plus 2–3 narrow calls, about 2 s each when warm. Slower, but it is the one that works. | 5 s |
| **Total** | **233 s** | **195 s** | 30 model calls (56.9 s), 50 renders (50.7 s); `speed2`: 24 calls (47.5 s), 46 renders (42.0 s) | | **≈ 32 s** |

**Order.** (1) Verify the cutout fix end to end. (2) Keep models loaded: measure peak VRAM with Z-Image Turbo, the
Hunyuan3D shape model, SDXL and the 9B together. If they fit in 32 GB with margin, a 5090 profile stops unloading
between stages; if not, unload only the largest. (3) Measure first: no model call where a measurement already decides.
(4) Replay D2 across steps, Turbo and TRELLIS.2 with [replay_hunyuan.py](../scripts/replay_hunyuan.py) and a matching
TRELLIS replay, and pick by *accepted meshes per attempt × time*. (5) Single-pass paint or native texture. (6) Render
reuse by hash across D3, D8, D9 and D10.

**Done when** five matched warm stool runs have a median under 60 s and later under 30 s, all five are accepted by
the checklist judge and a person agrees, and the trace accounts for every second. Cold start is reported beside it.

## 2. The 9B judge: use it so it works

The broad question failed because of how it was asked, not because of the model size. The fixes:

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

**Where it runs.**

| Stage | What it checks | What happens on failure |
|---|---|---|
| D0 | Extracts the requirement list (text only) | Chunked structured extraction, as today |
| D1 | Concept against requirements: count visible, single object, plain backdrop, parts | Regenerate with a typed prompt correction before any 3D work |
| D2 | Measured checks on the raw mesh, then one visual check against the concept | Seed, steps or octree correction, or back to D1 with "show all three legs clearly separated" |
| D3 | Measured topology and the visual-change budget | Cleanup correction (as today) |
| D8 | Measured paint coverage, then palette, grain and material on crops | Paint correction (new: denoise strength, material wording, an underside view) |
| D4–D7 | Weight coverage, posed deformation, foot contact, equipment drift, measured first; narrow questions on posed renders | Rig or retarget parameter correction |
| D10 | The full checklist on the reimported GLB | Deliver, deliver flagged, or ask, per autonomy |

**Model.** Use `qwen3.5:9b` everywhere: the installer, every profile and every code default. In the bench, compare
three quantizations of that one model: `q4` (installed, 6.6 GB), `q8`, and `mtp-nvfp4` (native to Blackwell and
likely the fastest). Keep `qwen3-vl:8b-instruct` as a control. Pin the digest per campaign.

**Promotion.** The checklist replaces the broad D10 question after it runs in shadow mode on the same frozen evidence.
It must then meet these numbers:
- smoke set: 0 critical defects approved, and hiding evidence must produce `uncertain`;
- held-out set: at most 5% critical false approvals, at most 10% clean rejections, at least 90% decisive answers on
  clearly observable checks, and under 3 s per warm call.

Report raw counts separately for synthetic, real and non-stool cases.

**Bench gaps to close first.**
- Independent concept images for the synthetic cases.
- Material crops.
- Non-stool families: crate, barrel, chair, sword, cube and sphere.
- A held-out set grouped by source mesh.
- Labels reviewed by a person who did not write the fixture.

## 3. The optimizer loops

- **Today:** typed operations at D1–D3, a blinded A/B referee, `plateau_limit = 1`, no retries at an escalated gate.
- **Add**, each with a stage that genuinely reads the value and a test:
  - D1 prompt corrections driven by failed concept checks;
  - D2 corrections driven by measured failures;
  - D8 paint operations.
- **Acceptance rule:** a correction is kept only if the failed check now passes and no other measured check gets
  worse. The referee decides only visual-only comparisons.
- **Benefit is a number:** the campaign runs optimizer-on and optimizer-off arms with the same seeds and reports
  accepted assets per start, time per accepted asset, and checks fixed. A tie or loss is reported like a win.

## 4. Gates and autonomy

Keep levels 1–3 and the `human_stages`/`ai_stages` overrides. Add a documented **hands-off** preset: level 3 with
`release_requires_human = false`. It never asks and finishes with a delivered asset labelled *AI-approved, no human
review*. The release hold stays on by default because that label is what keeps AI decisions honest.

Test that level 3 and hands-off never block on input in Studio, the CLI or MCP. Test that levels 1 and 2 stop at exactly
their gates. Test that the settings survive resume and reopening in another interface.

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

## 6. Every model a setting, defaults by measurement

| Step | Setting | Now | Candidates to measure | Licence note |
|---|---|---|---|---|
| Concept | `studio.concept_backend` | Z-Image Turbo / SDXL turbo | Z-Image Turbo at 768 and 1024 px | Checked by lineage |
| Image to 3D | `stages.D2.backend` | Hunyuan3D 2.0, 20 steps | fewer steps, Hunyuan3D-2 Turbo, TRELLIS.2 512³/1024³ | Hunyuan3D has territory exclusions; TRELLIS.2 is MIT per its model card and needs 24 GB or more |
| Texture | `stages.D8` | SDXL depth-guided paint | single pass; native TRELLIS.2 texture | Checked by lineage |
| Rig | `stages.D4` | heuristic | UniRig | Verify before use |
| Motion | `stages.D7` | donor-clip retarget | HY-Motion 1.0 Lite | Community licence, territory terms |
| Judge and optimizer | `studio.model` | inconsistent (§ status) | `qwen3.5:9b` q4, q8, mtp-nvfp4; `qwen3-vl:8b-instruct` control | Apache 2.0 |

The campaign (§8) picks each default by accepted assets per start first and median time second. Lineage must permit
the intended release. The 5090 profile and the 8 GB profile keep separate defaults, and each default records the
campaign that chose it.

## 7. First run and the user's experience

Already fixed in the working tree (see the archived plans):
- setup form ownership and image-only start;
- service-retry drafts and "budget unmeasured";
- release status from standing approvals, and MCP attribution;
- report path scrubbing;
- depth ControlNet install and preflight.

Still open, in order:
1. **One command installs everything,** including `qwen3.5:9b` and the D2 and D8 weights. It shows byte progress per
   file, resumes after an interruption, asks for licence choices up front, and runs `doctor --deep` so every worker
   loads its files before the first project. Downloads run in parallel while the sample project is already usable.
2. **The front door.**
   - Studio's empty dashboard leads with *Open sample project*.
   - The README leads with a real stool: concept → mesh → verdict, with its time and a reproduction command.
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
| T5 | Clean container: cold install, then one stool | download-bound | release candidates |
| T6 | Browser walkthrough: tutorial, image start across a service outage, completion view at desktop and phone widths | ~5 min | user-interface changes |

**Campaign runner (to build).** `text2model-forge campaign --plan <file.toml> --out <root>`.
- The plan file lists props, briefs, seeds, arms and timeouts.
- Runs are resumable and execute one GPU job at a time, each with a timeout.
- Infrastructure errors are counted separately from asset rejections.

It writes `<root>/<date>-<revision>/`:
- `manifest.json`: git revision plus a hash of uncommitted changes, model digests and options, hardware, driver,
  Blender version, actual renderer, and cold or warm.
- `runs/<id>/`: `run.json`, `events.jsonl`, `trace.jsonl`, `llm/`, `env.json`, `measurements.json`, `judge.json` and
  the asset.
- `results.csv`: one row per run with prop, arm, seed, accepted, verdict, seconds per stage, attempts, model calls,
  renders, triangles and failed checks.
- `summary.md` and a redacted `share/` folder.

The judge bench keeps its current layout.

**Data dictionary for agents.** `docs/run-data.md` names every file and field. It also shows how to answer the three
standing questions from saved data:
- Where did the time go? Use `profile`.
- Which check failed, and on what evidence? Use `judge.json` and `llm/`.
- Did the optimizer help? Compare the two arms in `results.csv`.

## 9. Documentation

| File | Change |
|---|---|
| `docs/plan.md` | this file, kept current |
| `docs/pipeline.md` (new) | the D0–D10 flow for an AI agent: inputs and outputs per stage, the files each writes, where the judge and optimizer act, and how to replay one stage |
| `docs/run-data.md` (new) | the data dictionary in §8 |
| `README.md` | real example with time, the 9B judge, hands-off mode, current status table |
| `docs/setup.md`, `docs/8gb-local-stack.md` | install times, what is downloaded, the 5090 and 8 GB profiles |
| `docs/autonomy-and-optimizer.md` | the checklist judge, the loops in §2–3, hands-off |
| `docs/worker-guide.md` | backends and stage replays |
| `AGENTS.md` | point to this plan and `pipeline.md`; invariant: verdicts are computed in code, never taken from one model answer |
| `CHANGELOG.md`, `ROADMAP.md` | changes; the roadmap points here |

## 10. Order of work

1. **The stool, right and fast.**
   - Commit the 25–26 November work in focused commits (with the owner's go-ahead).
   - Verify the cutout fix end to end.
   - Make `qwen3.5:9b` the reviewer everywhere.
   - Write requirements at D0 and check the concept at D1.
   - Run the checklist in shadow mode at D10, then let it decide.
   - Speed steps 2–6 from §1.

   *Done when* five warm stool runs are accepted, a person agrees (three legs, round seat, no sheets), and the median is
   under 60 s.
2. **Five props and real defaults.**
   - Build the campaign runner and `run-data.md`.
   - Measure the backend matrix in §6.
   - Measure the optimizer benefit.
   - Bring the stool under 30 s.

   *Done when* all five props have measured time and quality, the defaults cite their campaign, and the optimizer
   benefit is a number.
3. **First run.** Everything in §7 and the documentation in §9.

   *Done when* a clean Windows, Ubuntu and macOS install reaches the sample without help, and a GPU machine reaches a
   first GLB with every download shown.
4. **Characters and animation.** Everything in §5.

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

- [Qwen3.5 tags in the Ollama library](https://ollama.com/library/qwen3.5/tags) and [Qwen3.8](https://ollama.com/library/qwen3.8), checked 26 November 2026: the 9B has `q4`, `q8`, `mxfp8`, `nvfp4` and `mtp-*` builds; Qwen3.8 is 27B only.
- [TRELLIS.2 README](https://huggingface.co/microsoft/TRELLIS.2-4B/blob/main/README.md): 512³ ≈ 3 s, 1024³ ≈ 17 s on an H100; 24 GB minimum.
- [FlashVDM](https://github.com/Tencent/FlashVDM) and its [paper](https://arxiv.org/abs/2503.16302): Hunyuan3D-2 Turbo shape in about 1 s.
- [UniRig](https://github.com/VAST-AI-Research/UniRig) and the [Puppeteer paper](https://arxiv.org/abs/2508.10898): learned rigging candidates.
- [HY-Motion 1.0](https://github.com/Tencent-Hunyuan/HY-Motion-1.0) and its [paper](https://arxiv.org/abs/2512.23464): text to motion, humanoid only, with a Lite model.
- Local evidence: `forge-bench/judge/results/`, `forge-bench/stage-replay-20261126/`, `forge-bench/fresh-install-20261126/`, and the archived plans.
