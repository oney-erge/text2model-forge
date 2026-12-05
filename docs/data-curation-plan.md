# Text2Model Forge data curation plan

3 December 2026. This document covers everything needed to prepare training data for the Forge's three learned
models, except the training itself:

- **T2:** text to motion;
- **T3:** the motion critic;
- **T1:** the part and skeleton finder.

It names every source and how to download it, how licences are checked, how the data is made uniform, how the AI
looks at the data with its own eyes, how the owner reviews it, and the exact files the training step receives.

Training, trainer code, GPU jobs and evaluation runs are in `docs/plan.md`. That document points here for its data.
Nothing in this document trains a model.

**Who does the work.** A data-preparation AI follows this document. It is a Qwen model with vision, so it does the
language and visual work itself and never calls another local model. Its language and visual work covers:

- captions and paraphrases;
- bone-name suggestions;
- inspecting frame strips, GIFs and renders.

Code does everything else: conversion, measurement, filtering, deduplication, grouping and splitting. The owner
decides on the review boards.

**Order.**

1. **D1** (section 7) is done (`ready_for_training`, 3 December). **D1.1** (section 7A) fixes it and runs next.
   Training does not wait for it (M1 in `docs/plan.md` corrects D1 in its cache), but D2 and D3 inherit from it.
2. **D2, D3 and D4** (sections 8–10) start only when the owner says "continue to D*n*". Each needs the earlier
   datasets' outputs, as noted. D4 is independent and is the one T1 is waiting for.
3. **D5** (section 11), the frozen exam set, is small and runs with D1.1.

Every dataset ends at the status `ready_for_training`, after the owner's decisions are applied. The AI then stops.

**Facts checked on 3 December 2026.** Every URL, byte count, licence quote and local path in this document was
checked on that date. Where a fact could not be settled in advance, the step says how to settle it and what to do
if it fails. Never guess around a failed step: report it.

## 0. Status and review (3 December, evening)

**Where it stands.**

- **D1** reached `ready_for_training` (owner: approve as is): 591 windows from 96 takes in 47 groups, all
  commercial (CMU 434, ACCAD 157).
- **D2** has started: readers copied and 20 CMU, 40 ACCAD and 20 UniML3D takes converted. It has no windows yet.
- **D3 and D4** have not started.

**What the review of D1 found.** Of these findings, 1 and 2 are serious.

1. **The CMU motion is anatomically wrong: 434 of 591 rows.**
   - The ASF reader placed each joint where its segment *ends*, but gave it that segment's rotation. Every
     rotation therefore turned the next segment down.
   - In every CMU clip the thighs stay locked to the pelvis, the legs pivot at the knee, and the upper arms stay
     in the T-pose while the forearms hang.
   - Measured: the CMU thigh swings about 11° in a walk, against about 45° for ACCAD and about 40° in real
     walking.
   - Neither the AI's strip review nor the board caught it. The feet still alternate and the root still
     travels, which is all those checks looked for.
   - **Fixed in the reader** (`learn/mocap_formats.py`): joints now sit where their segment starts, and leaf
     segments get tip joints. The regression tests fail on the old reader.
   - The training cache converts the frozen D1 windows exactly (`forge_motion.manifest.fix_asf_placement`).
     D1.1 (section 7A) re-converts them at the source.
2. **Native `walk_in_place` is mislabelled.**
   - 64 of its 68 native rows come from four CMU trials: "wash windows… dance… boxing" (15-04, 15-05) and
     "walk on uneven terrain" (36-04, 36-06).
   - With correct kinematics, 65 of 66 turn more than 30°, travel, or do not step.
   - The rule that the trial description must agree with the label (7.5) was not enforced.
3. **Idle includes weight shifts and steps.** Before the fix, 22% of native idle windows lifted an ankle by more
   than 0.02 h. `cmu-105-05` ("mummyWalk") was labelled idle.
4. **The thresholds were loosened to fit the counts,** beyond this plan's 7.5 rules:
   - idle range 0.06 → 0.10 h, contact 90% → 80%, penetration up to 40%, foot speed up to 2.0 h/s;
   - in-place range 0.075 → 0.12 h, contact 0, foot speed up to 7.0 h/s;
   - no heading limit on in-place or idle.

   Rule 1.9 below now stops this.
5. **The contract drifted:**
   - rights sit under `rights{}` rather than at the top level;
   - rows have no `review` field and no per-row `visual_review` (verdicts exist only per board section);
   - rest skeletons are not canonical: CMU rests at the origin with the standing height inside
     `root_translation`, while ACCAD rests at hip height and some ACCAD rests face +X.

   Training now normalises all three. Section 5.1 now requires them.
6. **Skeleton variety is low:** two topologies (CMU, 31 joints; ACCAD, 22) and 47 performer rigs. Every evaluation
   rig is a Forge skeleton (A-pose, facing −Y, 19–22 joints). Training therefore adds retargeted copies on Forge
   humanoid rigs (`docs/plan.md`, "Training roadmap").

**Is the direction right?** Yes. The sources, the rights work, group splits, rebased windows and the board are the
right design. The failures are in execution: a reader bug, rules not enforced, and thresholds bent to reach the
counts. They are fixed in D1.1 and guarded by rules 1.9–1.10 and the kinematic check (4.5).

---

## 1. Hard rules (every dataset, every step)

1. **No disallowed data.** Never admit, convert or keep, even as a derivative:
   - **Mixamo** content, wherever it appears. Adobe's Mixamo additional terms (2021) forbid using it to train or
     improve ML systems. This covers UniML3D's `mixamo` subset and its Mixamo characters, and any Articulation-XL or
     Objaverse item whose `fileIdentifier` or path contains `mixamo` (any case).
   - **Truebones Zoo.** It is a commercial library that may not be redistributed.
   - Anything whose terms forbid ML training, and anything whose rights cannot be resolved. Unresolved items go to
     the review queue, never into a dataset.
2. **One provenance record per source and per item.** No row enters a manifest without:
   - a licence;
   - a terms URL;
   - a bucket: `commercial` or `research` (section 3);
   - an attribution string where one is required.
3. **Benchmark assets never enter any dataset, split, statistic or fit:**
   - the warrior: `C:/Users/oneye/t2mf-native/any-motion-20261202/warrior_centred_spec.json`, its mesh, and its
     fused statue `any-motion-20261202/imports/warrior_statue.npz`;
   - benchmark rig 2: the Quaternius Universal Animation Library mannequin and its clips, which are the donor
     reference for evaluation only;
   - anything Forge-made that is marked for evaluation.

   Every `verify_dataset.py` asserts their hashes are absent.
4. **Code measures; the AI judges in separate fields.**
   - The AI's judgements are stored in `visual_review`, `caption_ai` and `mapping_suggestions`.
   - They never overwrite a measured value and never silently change a label. A disagreement goes to the review
     queue.
5. **Scope.**
   - No training, and no CUDA or GPU compute jobs.
   - Preview rendering (matplotlib, or Blender Workbench through the repo's Blender) is allowed.
   - Do not modify `resources/training/forge_motion/`, `src/text2model_forge/studio_*.py` or anything in
     `resources/qualifications/`.
   - Write only inside the dataset's run directory, plus the code this document names.
6. **Preserve and version.**
   - Downloads stay byte-identical. Derived data is versioned (`v1`, `v2`, …), and existing directories are never
     overwritten.
   - Status files are written atomically: a temp file, then a rename. Never open another run's live `status.json`.
7. **Git.** Commit nothing unless the owner asks. Add no AI attribution anywhere: no co-author lines, no
   "generated by" text.
8. **Honesty.**
   - Record whether a sample was actually looked at. If an image cannot be opened, report it; do not infer its
     content from metadata.
   - Counts in reports come from files, not memory.
9. **Thresholds are set before counting.**
   - The rules in a dataset's section are the thresholds.
   - Loosening one to reach a count target needs an owner decision on the board, showing before and after
     counts and three windows that the change admits.
   - A dataset that misses its count target ships short and says so; it does not lower the bar.
10. **Labels agree with their source text.**
    - A native window's label must be supported by its trial description or caption, through the keyword table
      of the dataset section (7A.3 for D1).
    - Where the text names another activity (dance, boxing, terrain, pick up, sit…), the window is rejected as
      `label_mismatch`, whatever the measurements say.

## 2. Machine, folders and tools

| Item | Value |
| --- | --- |
| Repository | `C:/Users/oneye/Documents/for fun/text2model-forge` (code, tests, `docs/`) |
| Data root | `C:/Users/oneye/t2mf-native/` (`data/` downloads, `train/` run directories) |
| Python for repo code | `C:/Users/oneye/t2mf-native/envs/motion/Scripts/python.exe`: Python 3.11; the repo is on its path through a `.pth` file. Use it to import `text2model_forge` and `forge_motion`. |
| Python for download helpers | create `C:/Users/oneye/t2mf-native/envs/data` (`uv venv` or `python -m venv`) for packages such as `objaverse`, so the motion env stays unchanged |
| Blender | `C:/Users/oneye/Documents/for fun/text2model-forge/runtime/tools/blender-4.5.17-windows-x64/blender.exe`, always run with `--background --factory-startup` |
| Repo tests | `python -m pytest tests -q` from the repository, after any code change. The suite needs no GPU. |
| Disk | about 1.4 TB free on C:. Check before any download over 5 GB. |
| RAM | 61.5 GB. Other local services can hold a lot of it, so check free RAM before loading any file over 5 GB. |
| Network | about 11.6 MB/s (the Ethernet link negotiates 100 Mbps), so roughly 1 TB a day. Download with `curl -L --retry 5 -C -` and keep partial files resumable. |
| GPU | not used by curation |

## 3. Licences and provenance (every source)

1. **Source record.** Each source folder gets `FORGE_SOURCE.json` with:
   - `source_id`, `url` (each file), `retrieved_at`, `bytes`, `sha256`;
   - `terms_url`, `terms_quote` (verbatim), `licence`, `bucket`, `attribution`;
   - `notes`.

   Register every `source_id` in `src/text2model_forge/learn/sources.py`, the `SOURCES` table, with `use` set to
   `commercial`, `research` or `excluded`. Manifest `source_id` values must match registry keys.
2. **Buckets.**
   - **`commercial`:** CC0; CC BY (any version, with attribution); terms that explicitly allow use in commercial
     products (CMU); permissive code licences (MIT, Apache-2.0, BSD).
   - **`research`:** CC BY-SA, CC BY-NC, CC BY-NC-SA, CC BY-ND, CC BY-NC-ND, and "free for research".
   - **`excluded`:** the hard-rule list, anything else, "all rights reserved", and missing terms.
3. **Per-object rights for Objaverse content.** UniML3D clips and Articulation-XL assets come from Objaverse.
   Resolve each item's licence individually:
   - **`<32 hex>` ids** are Objaverse 1.0 Sketchfab UIDs. Use `objaverse.load_annotations(uids)` and record
     `license`, `uri` and the author.
   - **`<24 hex>_{fbx,glb,gltf}` ids, and Articulation-XL `fileIdentifier` URLs,** are Objaverse-XL objects. Use
     `objaverse.xl.get_annotations()`, which has `fileIdentifier`, `source`, `license` and `sha256`. Articulation-XL
     joins directly on `fileIdentifier`.
     - For UniML3D's 24-hex ids, the id rule is not documented. Read UniMate's `data_process` code
       (github.com/Friedrich-M/UniMate) to find it, and implement the join.
     - Validate the join on 20 ids against `metadata.csv` (`num_vertices`, `num_joints`) of the Hugging Face
       dataset `Linzhan/Objaverse-XL-Rigged-Animated`, revision `a2afbb4e49be307d6f8bccdfcd4ee0ccce6ea0aa`.
     - If no rule validates on all 20, mark that whole id family `rights_unverified`.
4. **Attribution file.** Every dataset writes `ATTRIBUTION.md`, listing every commercial-bucket item that needs
   credit: author, title, URL, licence.

## 4. How the AI looks at the data

The AI must open and look at the images itself. A verdict counts only if the image was viewed. These four
renderers are shared by every dataset; write them once in `src/text2model_forge/learn/previews.py`, with a smoke
test.

**4.1 Renderers.**

- **`motion_strip(window, out_png)`:** CPU and matplotlib.
  - Six evenly spaced frames, in three rows: front view (camera at −Y looking +Y), side view (camera at +X) and top
    view.
  - A ground grid at z = 0 with 0.25 body-height spacing. The root path is drawn as a line, with an arrow at −Y for
    "forward".
  - Left-side bones are blue, right-side bones red, centre bones black, and feet in contact are marked with a dot.
  - One fixed camera per window, scaled from that window's bounds, with frame numbers printed.
- **`motion_gif(window, out_gif)`:** real time at 30 fps, 320 px. Front and side views side by side, with the same
  colours.
- **`mesh_render(record, out_dir)`:**
  - Writes `rest`, `faces`, `frames` (one frame: the rest pose) and `labels` to an npz.
  - Runs `resources/adapters/articulation_render_frames.py` in Blender with
    `--views front,left,back,three_quarter --size 512`.
  - Its label colours are 0 body (grey), 1 rigid prop (blue), 2 cloth or rod (orange) and 3 other (green). Map T1
    behaviour classes (`learn.autolabel.BEHAVIOUR_CLASSES`) as follows: `skin` and `static` → 0; `rigid_held`,
    `rigid_mounted` and `rigid_jointed` → 1; `cloth` and `rod` → 2; the rest → 3.
- **`skeleton_overlay(record, out_png)`:** matplotlib, three views. Surface points are coloured by part, joints drawn
  as dots and bones as lines, with semantic joint names printed for named joints.
- **`pair_strip(clean, corrupted, bad_frames, out_png)`:** two motion strips stacked, with labelled bad frames
  outlined in red.

**4.2 What to check.**

| Data | The AI checks | Typical failures to catch |
| --- | --- | --- |
| Motion window | Does the action match the label and caption? Does it move along −Y when it should? Do the feet plant and alternate? Are left and right consistent (blue limb on the character's left)? Does it stay on the ground? Is the speed plausible? | Inverted or swapped limbs, wrong facing, a moonwalk where forward was expected, sliding feet, floating, sinking, jitter, a frozen pose, a caption describing a different action |
| Anatomy record | Is the skeleton inside the body, with joints at anatomical places (hips, knees, shoulders, elbows)? Is every prop one whole blue piece, cloth orange and the body grey? | Joints outside the body, a prop half grey (like the warrior's sword handle on 3 December), body parts marked rigid, missing limbs |
| Critic pair | Is the corruption visible where the labels say, and the clean clip actually clean? | An invisible corruption, a corruption in the wrong frames, a "clean" clip with its own defects |

**4.3 What to record.** Each check is one JSON object in the row's `visual_review` field:

```json
{"label": "<the AI's label>", "agrees_with_measurement": true, "confidence": 0.0, "issues": ["skate"],
 "note": "short reason", "image": "<relative path>", "image_sha256": "<hash>", "reviewer": "<model name and version>"}
```

Confidence below 0.7, or disagreement with the measured label, sends the row to `review_queue.jsonl`. The AI never
edits measurements.

**4.4 How much to look at.**

- **Strips or renders:** 20% of rows, randomly sampled and stratified by source and class.
- **Uncertain rows:** every row a code check marks uncertain.
- **Rare classes:** every row of any class with fewer than 50 rows.
- **Review boards:** every sample.
- **Synthetic sets** (D3 corruptions, D4 fused props): 24 per kind or variant type.

Report how many were looked at, the agreement rate and the issues found, with three example images each.

**4.5 Kinematic sanity, in code, before any visual check.** A six-frame stick figure does not show a locked
thigh or a T-posed upper arm unless you look for it (D1, finding 1). Every reader and every converted source passes
these checks on 20 random takes per source before windowing. A failure stops that source.

- **Pivots.** The joint that carries a segment's rotation sits at that segment's start. The femur's joint is
  within 0.1 h of the hip; the tibia's is at the knee.
- **Swing in walks.** Thigh sagittal swing is at least 25°. Upper-arm elevation from straight down has a median
  under 60°, unless the caption says the arms are raised.
- **Rest.** The rest faces −Y with its left on +X, and its lowest joint is at z = 0 within 0.02 h.
- **Reference strip.** Every board card and every AI strip shows the window beside a fixed known-good reference
  of the same action (for D1, an ACCAD walk and an ACCAD stand), drawn at the same scale.

## 5. Data contracts (what the training step receives)

**5.1 Motion take** (`converted/<source_id>/<take_id>.npz`), one per source file.

- **Skeleton:** `spec_json` (a serialised `ArticulationSpec`) and `joint_ids`.
- **Motion:** `rotations` float32 (T, J, 4), local delta rotations, xyzw, relative to rest; `root_translation`
  float32 (T, 3); `fps` = 30.
- **Measurements and transform:** `fps_source`, `units_to_m` (null if unknown), `rest_height`, `ground_z` and
  `transform` (4×4).
- **Rest convention:**
  - each joint sits at the pivot its rotation turns about;
  - the rest faces −Y with its left on +X;
  - the rest root is at x = y = 0, with the rest's lowest joint at z = 0;
  - `root_translation` is the displacement from that rest, so a standing idle has `root_translation` ≈ 0.
- **Identity and provenance:** `source_id`, `take_id`, `performer_id`, `rig_id`, `caption_original` and
  `provenance` (JSON).
- **Axes:** Z-up, facing −Y; the character's left is +X.

**5.2 Motion window** (`windows/<window_id>.npz`). Same fields as a take, plus:

- `features`, float32 (frames, J, 12), from `forge_motion.features.clip_features(spec, clip)`, called read-only;
- `start_frame`, `end_frame`.

Frames are exactly the dataset's window length, with no padding. The root's horizontal position is 0 at frame 0, so
`features[0, root, 6:8] == 0`.

**5.3 Manifest row** (`manifest.jsonl`, one per window or record).

| Field | Values |
| --- | --- |
| identity | `row_id`, `take_id` or `asset_id`, `rig_id`, `performer_id`, `group_id`, `split` (`train`, `val`, `test`) |
| class | dataset-specific: action, family, behaviour classes |
| provenance | `source_id`, `licence`, `bucket`, `terms_url`, `attribution`, `item_id`, `item_sha256` |
| text | `caption_canonical`, `paraphrase_set`, `caption_original`, `caption_ai` (the AI's suggestion, separate) |
| conversion | `fps_source`, `rest_height`, `ground_z`, `transform_version`, `mapping_confidence`, `mapping_suggestions` |
| lineage | `derived`, `parent_row_id`, `trimmed`, `mirrored`, `fused`, `variant` |
| measured | `metrics` (JSON) and `quality_flags`, plus `thresholds_version` |
| review | `visual_review` (or `not_checked`), and `review`: `pending`, `accepted`, `rejected` or `unsure`, with reviewer, reason and evidence hash. Both are required on every row. |
| file | `file` and `file_sha256` |

The provenance fields may sit at the top level or under one `rights` object; D1 v1 used `rights`, and the trainer
reads both. Keep one form per dataset.

**5.4 Other files.**

- `groups.json`: group id → member row ids, and the reason links.
- `splits.json`: `{"version", "seed", "algorithm", "train": [...], "val": [...], "test": [...], "excluded_hashes": [...]}`.
- `census.json`: counts by source, licence, bucket, class and split; native vs derived; rows vs takes or assets vs
  groups.
- `thresholds.json`: thresholds and their version.
- `rejections.jsonl` and `review_queue.jsonl`: one row each, with `reason` and the evidence that triggered it.
- `ATTRIBUTION.md`, `REPORT.md` and `status.json`.

**5.5 `verify_dataset.py`.** Every dataset ships one in its run directory. It exits non-zero on any failure and
prints a summary. It checks at least:

- every row's file exists and its hash matches;
- shapes, frame counts and finiteness are right;
- the frame-0 root is 0 (motion);
- no group sits in more than one split;
- every split contains every class the dataset requires;
- no excluded source and no benchmark hash;
- every non-rejected row has a licence, a terms URL and a bucket;
- augmentation appears only in train;
- the counts equal `census.json`.

## 6. Owner review boards (every dataset)

- **Location:** a static page at `<run>/review/board/index.html`, with `samples.json` and the images or GIFs
  beside it. It opens directly in a browser, with no server and no special tools.
- **Samples:** one section per pseudo-source (a source, or a derived or synthetic subset). Each section has 24
  samples, seeded and stratified by class and group.
- **Each card shows:**
  - the GIF or render;
  - the key measurements;
  - the original and canonical text;
  - the licence and attribution;
  - the code flags;
  - the AI's verdict.
- **Controls:** Useful, Not useful, Unsure, and a comment. Choices are saved in the browser's local storage.
- **Export:** an "Export decisions" button shows a JSON block for the owner to save as `<run>/review/decisions.json`.
- **Also on the board:** proposed paraphrase sets and thresholds, for approval.
- **Before handover:** the AI inspects every card itself and writes a one-paragraph verdict per pseudo-source in
  `REPORT.md`.
- **Pass rule:** a pseudo-source passes at 20 useful out of 24.
- **After the owner's decisions:**
  - rows of failed pseudo-sources become `rejected`;
  - approved paraphrases are locked;
  - split constraints are re-checked and `verify_dataset.py` re-runs;
  - `census.json` and `REPORT.md` are updated;
  - the status becomes `ready_for_training`.

**Statuses** (in `status.json`, with the open items listed by name):

- `needs_curation`;
- `ready_for_owner_review`;
- `ready_for_training`.

## 7. D1: T2 locomotion v1 (run now)

**Goal.** Rights-checked 60-frame (2 s) windows of humanoid `walk_forward`, `walk_in_place` and `idle`, for the
next 31M T2 run. Aim for 100–300 accepted windows per action across at least 3 independent groups each, with at
least 2 groups having all three actions.

Run directory: `C:/Users/oneye/t2mf-native/train/t2-loco-data-v1/`.

**Why a new set.** The 467-clip candidate in `train/programme-checks-20261203/` was selected from
`train/cache-full`. The generic `forge_motion.train cache` command built that cache. It includes 2,006 Mixamo
clips, ignores per-object rights, uses a random skeleton split and keeps clips under 60 frames. Its screen found:

- 59 forward walks, 25 in-place walks and 64 idles;
- 252 clips under 60 frames;
- no rig with all three actions.

The procedural pilot (`train/t2-locomotion-uniform-pilot-20261203/`) stays a separate baseline and is never mixed
in.

**7.1 Sources: exactly these.**

| `source_id` | What | Where | Terms and bucket | Expected use |
| --- | --- | --- | --- | --- |
| `uniml3d-objaverse` | UniML3D clips from rigged Objaverse-XL objects, `category == bipedal` only | Local: `C:/Users/oneye/t2mf-native/data/uniml3d/features/objaverse/` (`cond.npy`, `motions/*.npz`, captions), plus `clips.csv` and `skeletons.csv` | Per object (section 3.3); captions ODC-BY 1.0 | `idle` (≈450 clips ≥ 60 frames), `walk_in_place` (≈314), `walk_forward` (≈96), before screening. Of these, 32-hex ids are between a third and a half. |
| `cmu-mocap` | CMU Graphics Lab mocap, 2,435 trials (617 descriptions mention "walk", 26 "stand") | `http://mocap.cs.cmu.edu/allasfamc.zip`, 1,083,549,385 bytes, Last-Modified 6 Apr 2007. Trial index: `http://mocap.cs.cmu.edu/search.php?subjectnumber=%&motion=%`, saved once as HTML. | "This data is free for use in research projects. You may include this data in commercially-sold products, but you may not resell this data directly, even in converted form." (`http://mocap.cs.cmu.edu/`). Bucket `commercial`; never redistribute the data. Attribution: "The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217." The site asks not to be crawled, so take only these two files. | `walk_forward` (main); `idle` from standing trials and standing lead-ins |
| `accad-open-motion` | ACCAD Open Motion Project, BVH | `https://accad.osu.edu/sites/accad.osu.edu/files/Female1_bvh.zip` (5,171,377 bytes, 81 files), `Male1_bvh.zip` (3,283,636 bytes, 69 files), `Male2_bvh.zip` (7,242,625 bytes, 149 files), plus the description PDFs linked on `https://accad.osu.edu/research/motion-lab/mocap-system-and-data` | "Open Motion Project by ACCAD/The Ohio State University is licensed under a Creative Commons Attribution 3.0 Unported License." Bucket `commercial`, with that attribution. | `walk_forward`; `idle` from standing segments |

Set `cmu-mocap`'s registry licence to the verbatim statement. Register `accad-open-motion` and
`uniml3d-objaverse`. Register `quaternius-ual-standard` (CC0, local copy
`C:/Users/oneye/Text2ModelForgeRuns/sources/quaternius_universal_animation_library_standard/`) as evaluation-only.

**7.2 Download and verify.**

- Fetch the five files and the PDFs, and check each byte count. A mismatch stops that source; do not substitute
  mirrors.
- Write `FORGE_SOURCE.json`.
- Parse the CMU index into `sources/cmu-mocap/trials.csv`: subject, trial, description, frame rate.
- Parse the ACCAD PDFs (or the BVH file names) into `sources/accad-open-motion/takes.csv`.

**7.3 Readers** (new: `src/text2model_forge/learn/mocap_formats.py`, tests in `tests/test_mocap_formats.py`). Each
reader returns an `ArticulationSpec`, a `MotionClip` (see `articulation/motion.py`) and a metadata dict.

- **`read_bvh(path)`:**
  - channel order and Euler angles as written in the file;
  - frame rate from `Frame Time`;
  - centimetres if the hips sit above 10 units.
  - Cross-check one ACCAD file against Blender's bundled BVH importer (`bpy.ops.import_anim.bvh`). World joint
    positions must agree within 1e-4 of rest height on every frame.
- **`read_asf(path)` and `read_amc(path, asf, fps)`:** the Acclaim format.
  - Scale lengths and root positions by `(1.0/0.45)*2.54/100.0 = 0.056444` to get metres (CMU FAQ).
  - Angles are in degrees, and Y is up.
  - Local rotation is `C · M · C⁻¹`: `C` comes from the ASF `axis` and `M` from the AMC `dof` values, each composed
    in the order the ASF lists them.
  - The frame rate comes from `trials.csv`.
  - **Verification on subject 07 trial 01 (a walk):**
    1. bone lengths stay constant to 1e-6;
    2. feet alternate, with stance heels within 0.03 m of the ground;
    3. the AI views a `motion_strip` and sees forward walking with no inverted limb.

    If a check fails, try the other composition order and keep the one that passes all three. Record the choice in
    `REPORT.md`.
- **UniML3D:** reuse `learn.records.iter_uniml3d(root, ("objaverse",))`, `uniml3d_spec` and `uniml3d_clip`. These
  clips are cut to 200 frames and scaled to a leaf-to-leaf diameter of 2, so screen in body heights.

**7.4 Canonical takes** (contract 5.1). Processing, in this order:

1. **Facing.** Forward is `normalize(up × (right_hip − left_hip))` at frame 0, projected to the ground. Rotate about
   Z so forward is −Y. Check that left-named leg joints have a larger mean X; otherwise flag `lr_mismatch` and send
   the take to review.
2. **Names.**
   - Map bones with `articulation.skeletons.normalize_bone_name`, which covers CMU and MotionBuilder names.
   - Require both hips, knees, ankles or feet, and a head or neck. A take missing any goes to `rejections`
     (`missing_effectors`).
   - For unknown names, the AI may suggest a mapping in `mapping_suggestions`. Below 0.8 confidence, the take goes
     to review.
3. **Ground and height.** `ground_z` is the 5th percentile of the lowest foot or toe joint over the take; move it
   to 0. `rest_height` is the Z extent of the rest pose.
4. **Resampling.** To 30 fps, with slerp per joint and linear root interpolation.
5. **Round trip.** `features.clip_features` then `features_to_clip`, with forward-kinematics positions within 1e-5
   of the rig extent.

**7.5 Measurements and labels v1** (units: body heights `h`, seconds). Store these in `thresholds.json` as `v1`.

- **Root motion:**
  - horizontal root speed, smoothed over 0.5 s;
  - signed forward travel `d_f` along the frame-0 forward;
  - lateral drift `d_l`;
  - heading change `Δψ`, from the hips.
- **Feet:**
  - lift per foot;
  - lift events at 0.02 h, with hysteresis;
  - contacts: foot height under 0.02 h and foot speed under 0.15 h/s;
  - alternation;
  - penetration: foot height under −0.01 h;
  - near-floor foot speed: the 95th percentile while the foot is under 0.03 h, in the world frame.
- **Glitches:** a root jump over 0.25 h in one frame, an angular speed over 30 rad/s, or a non-finite value.

| Label | Rule over 60 frames |
| --- | --- |
| `walk_forward` | `d_f ≥ 0.25`; `|Δψ| ≤ 30°`; `d_l ≤ 0.15`; at least 2 alternating lift events; mean speed ≤ 1.6 h/s |
| `walk_in_place` | horizontal root range ≤ 0.075; at least 2 alternating lift events with lift ≥ 0.03 |
| `idle` | horizontal root range ≤ 0.06; no lift events; both feet in contact on ≥ 90% of frames |

The measured label must agree with the caption or trial description. Otherwise the window is rejected
(`label_mismatch`), never silently relabelled.

**7.6 Windows.**

1. **Find runs.** Find runs of frames with a constant smoothed label, trimming a 0.5 s guard at each transition.
2. **Slide windows.** Use 60-frame windows at a 30-frame stride. Keep windows that pass their label's rule.
3. **Cap.** At most 4 windows per take per action, preferring windows far apart.
4. **Standing segments.** Standing lead-ins and lead-outs that pass `idle` become `idle` windows from the same take.
5. **Canonicalise each window:**
   - rotate the frame-0 facing to −Y;
   - subtract `root_translation[0, :2]` from every frame;
   - keep vertical motion.
6. **Derived in-place walks.** For each accepted `walk_forward` window, write a copy with the horizontal root
   displacement removed on every frame.
   - The feet keep stepping and the root stays put, as game in-place loops do.
   - Flag it `derived: root_horizontal_removed`, set its parent, and keep it in the parent's group.
   - Re-measure it against the `walk_in_place` rule.
   - Cap derived windows at 50% of each split's `walk_in_place` count. Report native and derived counts
     separately.
7. **No loops and no padding.**

**7.7 Deduplicate, group, split.**

- **Duplicates.** Exact duplicates share a SHA-256 of window arrays. Near-duplicates have cosine similarity above
  0.995 between rest-normalised joint positions resampled to 20 frames. Compare across sources too, because
  Objaverse assets can reuse CMU mocap.
- **Groups:** union-find over:
  - the same take;
  - the same rig;
  - the same performer (CMU subject; ACCAD `Female1`, `Male1` or `Male2`);
  - near-duplicate links;
  - derived-from links.
- **Splits:** about 80/10/10 by group. Every split must hold all three actions, and at least one test group must
  have all three. Use a stratified greedy assignment over seeds 0–49, and record the seed.
- **Mirroring:** a left–right swap plus X reflection, after splitting, on train only, flagged `mirrored`.

**7.8 Text.**

- **Canonical captions:** `A person walks forward.`, `A person walks in place.`, `A person stands still.`
- **Paraphrases:** the AI writes three faithful paraphrases per class in `paraphrases_v1.json`, for owner approval
  on the board.
- **Original text:** keep `caption_original` verbatim.

**7.9 Look, review, finish.**

1. Run the visual checks of section 4: 20%, stratified, plus every uncertain window.
2. Build the board (section 6). Its pseudo-sources are the three sources plus `derived-in-place`.
3. Write `verify_dataset.py` (section 5.5) with these extra checks:
   - 60 frames;
   - `features[0, root, 6:8] == 0`;
   - derived windows ≤ 50% of `walk_in_place` per split.
4. Run `pytest tests -q`.
5. Stop at `ready_for_owner_review`. After the owner's decisions, finish at `ready_for_training`.

## 7A. D1.1: fix D1 (run next)

**Goal.** The same three actions, with correct CMU kinematics, labels that agree with their source text, and the
plan's thresholds. Run directory: `C:/Users/oneye/t2mf-native/train/t2-loco-data-v1.1/`.

- Reuse D1's downloads by path: `t2-loco-data-v1/sources/`. Copy nothing.
- Never modify `t2-loco-data-v1/`; it stays as the record of what was approved.

**7A.1 Re-convert CMU** with the fixed `read_asf` (joints at segment starts, tip joints, `ASF_SEMANTICS`).

- Pass section 4.5's kinematic checks on 20 takes before windowing.
- ACCAD needs no re-conversion, but its rests must be canonicalised to the 5.1 convention: facing −Y, root over
  the lowest joint.

**7A.2 Thresholds `v1.1`.** Use section 7.5's rules exactly, plus:

- a heading limit of 30° on `walk_in_place` and `idle`;
- `idle`: no lift events at 0.02 h, and near-floor ankle speed p95 at most 0.3 h/s;
- ground and lifts measured on ankles (`foot_l` and `foot_r`), not toes. Ankles exist on every rig, and toe
  joints are noisy in CMU.

Any change from these is a 1.9 decision.

**7A.3 Label agreement (rule 1.10).** A native window keeps its label only if its trial description or file name
matches the label and names no other activity.

| Label | Must match (any) | Must not match (any) |
| --- | --- | --- |
| `walk_forward` | walk, walking, stroll, march forward | run, jog, dance, box, turn around, back, side, stair, terrain, carry, pick, sit, crawl, limp, drunk, mummy, zombie |
| `walk_in_place` | in place, on the spot, march in place, step in place, treadmill | turn, dance, box, wash, paint, terrain, wander |
| `idle` | stand, standing, idle, wait, rest pose | walk, run, dance, box, sit, crouch, bow, pick, skip |

Standing lead-ins of walk trials ("stand to walk") may still give `idle` windows from their standing frames.

**7A.4 In-place convention.**

- `walk_in_place` means a game in-place loop: a forward walk with the horizontal root motion removed (7.6, step 6).
- Native marching on the spot becomes a separate label, `march_in_place`. It is kept only if 7A.3 admits it, and
  it is not mixed into `walk_in_place`.
- Lift D1's 50% cap on derived rows. The derived rows are the class, flagged `derived` as before.

**7A.5 Contract.** Every row carries:

- `review` (`accepted` after the owner's decisions);
- `visual_review` or `not_checked`;
- the 5.1 rest convention.

`verify_dataset.py` gains the 4.5 checks.

**7A.6 Board.**

- Only the sections that changed: CMU (all three actions), ACCAD idle, and derived in-place.
- Each card has the reference strip of 4.5.
- Stop at `ready_for_owner_review`.
- Report D1 → D1.1 counts by action and source, and every 7A.3 rejection by trial.

## 8. D2: T2 motion v2, with more actions and creature families (after D1)

**8.0 Before D2 continues (3 December review).**

- **Re-convert the 20 CMU takes** already in `t2-motion-data-v2/converted/` with the fixed reader. They were read
  with the bug of section 0. Apply sections 4.5, 7A.2's ankle-based measurement and rules 1.9–1.10 throughout.
- **Skeleton variety is a target, not a by-product.** Report distinct topologies (by joint graph) and rigs per
  family. Aim for at least 30 humanoid topologies once UniML3D's bipedal rigs are rights-resolved. Mocap alone
  gives two.
- **Measured attributes go into captions.** Code measures:
  - speed (slow, normal or fast, by h/s quantile within the action);
  - direction (forward, backward, left or right);
  - turn angle (bucketed by 45°);
  - stride, and loop period.

  The canonical caption template fills the manner and direction slots from these measurements, never from the AI.
  This is what gives T2 controllable text rather than a lookup of three captions.
- **Loops.** For cyclic actions (walk, run, idle, trot, fly_flap):
  - store `cycle_period_frames` (from foot-contact or wing-beat periodicity);
  - store a `loop_error`: the pose and velocity distance between frames t and t + period at the best t, in h.

  Training uses these for loop conditioning and the export step for clean cycle boundaries.
- **The commercial volume gap.** D2's sources give at most about 15–20 K commercial windows: CMU about
  2,400 trials, ACCAD about 300 files plus 5 figure sets, and the commercial share of UniML3D Objaverse. That is
  short of T2's 30 K commercial target (`docs/plan.md`). Candidates to verify, admitted only if verified (3.2):
  - Quaternius's other animated CC0 packs (animals, monsters and characters, not the evaluation-only Universal
    Animation Library). These are also the first source of non-humanoid commercial motion.
  - 100STYLE and AIST++ (8.1).
  - Kenney's and Poly Pizza's animated CC0 models.
  - The SFU and KIT motion databases (check their terms; both have been used in research).
  - A first-party procedural source, `forge-procedural` (gaits on Forge templates of every family). It is
    registered as its own source, never used for the exam, and capped at 20% of any action's train windows.

**Goal.** Broaden T2's data beyond walking to the actions in the owner's requests (walk, run, fly, attack, jump…) and
to non-human skeletons.

- Run directory: `train/t2-motion-data-v2/`.
- Prerequisite: D1 is at `ready_for_training`. Reuse D1's readers, canonicalisation and checks.

**8.1 Sources.**

- **D1's three sources, without D1's restrictions:**
  - all CMU trials;
  - all ACCAD BVH sets, plus the figure clips on the ACCAD page: `walkdog_BVH.ZIP`, `quickwalk_BVH.ZIP`,
    `sprint_BVH.ZIP`, `swagger_BVH.ZIP`, `handspring_BVH.ZIP`;
  - all UniML3D Objaverse categories: `bipedal`, `quadrupedal`, `avian`, `insectoid`, `serpentine`, `marine`.
- **Verify before use, admitted only if verified:**
  - **AIST++** dance: annotations reported as CC BY 4.0. Confirm on the official AIST++ page.
  - **100STYLE** stylised locomotion: the project page says CC BY 4.0, but a Zenodo record lists other licences.
    Resolve it from the Zenodo record and the project page together. If unresolved, exclude it.
- **Excluded for v2:**
  - Mixamo and Truebones (hard rules);
  - Bandai Namco (CC BY-NC-ND), Motion-X (CC BY-NC-SA), and AMASS and HumanML3D (non-commercial). Use them only if
    the owner asks for a research-only set.

**8.2 Action taxonomy (closed set).**

- **Locomotion:** `walk_forward`, `walk_in_place`, `run`, `jog`, `walk_backward`, `turn`, `strafe`, `crawl`,
  `climb`.
- **Stationary:** `idle`, `sit`, `stand_up`, `crouch`, `lie`.
- **Actions:** `jump`, `attack_strike`, `attack_thrust`, `punch`, `kick`, `block`, `throw`, `pick_up`, `wave`,
  `gesture`, `dance`, `fall`, `die`, `get_up`.
- **Flight and swimming:** `fly_flap`, `glide`, `take_off`, `land`, `dive`, `swim`.
- **Creature-specific:** `slither`, `trot`, `gallop`, `bite`, `tail_swing`.
- **Fallback:** `other`.

Each row has one primary action and optional secondary tags. The AI maps captions and trial descriptions to the
taxonomy as a text task, stored as `caption_ai.action` with a confidence. Code accepts the mapping only if a
measurement rule exists for the action and passes, or if the visual check agrees.

**8.3 Measurement rules.**

- **Locomotion:** D1's rules, plus `run` (speed above 1.6 h/s with a flight phase, meaning both feet off the ground)
  and `walk_backward` (`d_f ≤ −0.25`).
- **Flight** (`fly_flap`, `take_off`): wing-tip vertical oscillation and root lift, as in
  `articulation.predicates` (the flight check). Strike actions use the strike predicate there.
- **Everything else:** the visual check is mandatory. Look at 100% of classes under 200 rows and 30% of larger
  ones.

**8.4 Families.**

- A skeleton family comes from the UniML3D `category`, mapped to the Forge families in `articulation.skeletons`:
  humanoid, quadruped, bird, serpent, arthropod, marine, other.
- The AI confirms it on a rest-pose `skeleton_overlay` for every rig in a rare family and 10% of the others.
- **Family holdouts for the test split:** at least one whole quadruped rig family, one avian rig, and one rig of each
  remaining family. There is no dragon mesh source; record that gap.

**8.5 Windows.**

- Two lengths, as separate subsets: 120 frames (4 s), the standard, and 240 frames (8 s), the long set, from takes
  long enough. Stride is half the window, with at most 6 windows per take per action.
- Canonicalisation, dedup, groups and splits follow D1.
- Mirroring applies only to families with left–right symmetry.

**8.6 Text.**

- **Captions:** one canonical caption per row, from templates. The template is `"<Subject> <action phrase>[,
  <manner>][, <direction>]."`, where the subject is "A person", "A four-legged animal", "A bird", "A snake", "A
  creature" or "An object", by family.
- **Kept text:** UniML3D's original captions ("An object …") stay as `caption_original`.
- **Paraphrases:** five per action class, from the AI, for owner approval.

**8.7 Balance and review.**

- **Balance:** report counts per action and family. Cap any single action at 15% of the train windows by
  downsampling, and record what was dropped.
- **Board:** one pseudo-source per source × family, plus one for every action class under 50 rows.
- **Finish:** stop at `ready_for_owner_review`, then `ready_for_training`.

## 9. D3: T3 critic data (after D1, or D2 for the broad set)

**Goal.** Clean windows, damaged copies whose damage is labelled frame by frame, and preference pairs, so T3 learns
what broken motion looks like.

- Run directory: `train/t3-critic-data-v1/`.
- Every row comes from a parent window in D1 or D2 and keeps that window's split. A damaged copy never crosses a
  split.

**9.1 Positives.** Accepted windows from the source dataset, by reference: `parent_row_id`, not copies.

**9.2 Skeleton-level negatives.**

- Use `learn.corruptions.corrupt(clip, spec, kind, rng)` for `jitter`, `limit_violation`, `crushed_amplitude`,
  `time_reversal`, `frozen_limb`, `foot_skate` and `pop`.
- Make 3 per parent window, with a recorded seed and severity.
- Store the damaged window (contract 5.2), `bad_frames` (T,), `bad_joints` (J,), `kind`, `severity` and `note`.

**9.3 Mesh-level negatives** (`prop_bending`, `cloth_skinned`).

- Use `learn.corruptions.mesh_corruptions(spec, weights, part_masks, body_weights)` on D4 assets that have props or
  cloth, once D4 exists. Until then, record these kinds as `pending_d4`.
- Never use the warrior.

**9.4 Visual QA.** For each kind:

1. render 24 `pair_strip`s;
2. the AI confirms the damage is visible, and visible in the labelled frames;
3. a kind with fewer than 20 of 24 visible gets its severity range raised and is re-checked;
4. it is dropped if it still fails.

Record the final severity ranges in `thresholds.json`.

**9.5 Preference rows.**

- Each owner decision on any review board ("Useful" against "Not useful" on samples of one class) becomes a
  preference row, stored separately as `owner_preferences.jsonl`.
- Rows the AI rated low and the owner rejected become hard negatives.

**9.6 Board and finish.**

- The board has one pseudo-source per corruption kind.
- `verify_dataset.py` also checks that every damaged row's parent is in the same split.
- Stop at `ready_for_owner_review`, then `ready_for_training`.

## 10. D4: T1 anatomy data (independent of D1–D3; start when the owner says)

**Goal.** Point-cloud records with parts, behaviour classes, named joints, parents and skin weights. They include
fused statues where a prop and a cape are welded into the body, which is the case T1 failed on 3 December: it
called the whole warrior statue rigid.

- Run directory: `train/t1-anatomy-data-v1/`.

**10.1 Source A: Articulation-XL2.0** (Hugging Face `Seed3D/Articulation-XL2.0`, revision
`11f777d83a1e7ee7c5a22201da4e140cafac1837`).

| File | Bytes | Use |
| --- | --- | --- |
| `articulation_xlv2_test.npz` | 1,154,853,607 | local already, at `C:/Users/oneye/t2mf-native/data/articulation-xl2/` |
| `articulation_xlv2_diverse_pose_train.npz` | 7,198,775,002 | download first (v1) |
| `articulation_xlv2_diverse_pose_test.npz` | 373,957,623 | download (v1) |
| `articulation_xlv2_train.npz` | 30,963,035,141 | v2 only. The converter unpickles a whole file into RAM, so start only with at least 45 GB of RAM free; otherwise stop and report. |
| `meta_Articulation_XL_2.0.csv` | 10,413,737 | local already. Columns: `uuid`, `source`, `vertex_count`, `face_count`, `joint_count`, `bone_count`, `category_label`, `fileType`, `fileIdentifier`. |

- **Licences:** the annotations are CC BY 4.0. Each mesh's licence is resolved per object by joining
  `fileIdentifier` to the Objaverse-XL annotations (section 3.3).
- **Excluded:** every row whose `fileIdentifier` contains `mixamo` (any case), and every row resolving to the
  excluded bucket.
- **Conversion:** `learn.anatomy_data.convert_articulation_xl(npz_path, out_dir)` writes per-asset records: points,
  normals, part, behaviour, joints, parents, joint vocabulary indices, skin weights and `uuid`. The converter writes
  a constant licence string, so the manifest row carries the real per-asset licence.
- **Cross-file duplicates:** keep a `uuid` only once across files. A diverse-pose variant of the same `uuid` shares
  its group.

**10.2 Source B: synthetic fused props.** New code: `src/text2model_forge/learn/fused_props.py`, with tests.

- **Characters:** accepted Articulation-XL humanoids, where `category_label` contains "character" or "humanoid",
  the rig has named hands (`joint_vocab` for the hand joints), and the licence is commercial or research.
- **Props:** Quaternius "LowPoly Medieval Weapons": 22 weapons (FBX, OBJ, Blend), CC0. Download it from the
  OpenGameArt page `https://opengameart.org/content/low-poly-medieval-weapons`, recording the file URL found there;
  the itch.io page `https://quaternius.itch.io/lowpoly-medieval-weapons` is the alternative. Convert the props to
  vertices and faces with Blender headless. Register `quaternius-lowpoly-medieval-weapons` (CC0, commercial).
- **Per character, 10 variants:**
  1. **Prop placement.** Pick a weapon at random, a hand at random and a roll from 0 to 360°. Place it with
     `articulation.assembly.place_prop(prop_vertices, grip_point, grip_axis, socket_position, socket_axis, roll=...)`.
     The grip point and axis are the weapon's handle centre and long axis; the socket is the hand joint and its
     bone direction.
  2. **Cape.** Half the variants add one, with `articulation.assembly.cloth_panel(attachment, down, length)`: the
     attachment line runs across the shoulders behind the neck, and the length is 0.35–0.6 of the height.
  3. **Merge.** `articulation.assembly.merge_parts(body, {"prop": ..., "cape": ...})`.
  4. **Fuse.** Write `vertices` and `faces` to an npz and run `resources/adapters/articulation_fuse.py --rig <npz>
     --out <statue.npz> --voxel 0.008` in Blender.
  5. **Transfer labels.** Move behaviour labels (body `skin`, prop `rigid_held`, cape `cloth`) and skin weights
     (nearest vertex; the prop goes one-hot to its hand joint) onto the statue, with
     `learn.autolabel.transfer_labels`.
  6. **Write the record.** Sample 32,768 surface points with normals, area-weighted, and write a record in
     `convert_record`'s format with `fused: true`, `variant` and `parent_uuid`.
- **Groups:** every variant of a character shares the character's group.

**10.3 Visual QA.**

- `mesh_render` and `skeleton_overlay` for 20% of the Source A records, stratified by `category_label`, and 24 of
  each Source B variant type: prop only, prop plus cape.
- The AI checks the section 4.2 anatomy list. For Source B it also checks:
  - the whole weapon is blue, guard and grip included;
  - the cape is orange;
  - no body region is blue.

  Any failure sends that variant type back for fixing before more are generated.

**10.4 Splits.**

- About 80/10/10 by group: `uuid` for Source A, the character for Source B.
- Hold out whole categories for test: at least one quadruped category and one mechanical category.
- The warrior and its statue are never included.

**10.5 Board and finish.**

- Pseudo-sources:
  - one per Source A category bucket: humanoid, quadruped, bird, mechanical, other;
  - Source B with props only;
  - Source B with a cape.
- `verify_dataset.py` also checks:
  - point counts;
  - joint indices in range;
  - skin weights summing to 1;
  - `rigid_held` points present in every Source B record.
- Stop at `ready_for_owner_review`, then `ready_for_training`.

## 11. D5: the exam set (evaluation only; runs with D1.1)

**Goal.** The fixed rigs and prompts every checkpoint is examined on (`forge_motion.exam`, `docs/plan.md`,
"Training roadmap"), frozen and hashed so no dataset can absorb them. Run directory:
`C:/Users/oneye/t2mf-native/train/exam-set-v1/`.

- **Rigs:**
  - the warrior spec (benchmark);
  - the Quaternius Universal Animation Library mannequin (evaluation-only, CC0), converted with its rest
    canonicalised;
  - Forge fixtures `forge-l1-00` and `forge-l1-01` (`forge_motion.manifest.fixture_rigs`);
  - one Forge template rig per family: quadruped, bird, dragon, serpent and arthropod (`articulation.skeletons`,
    first-party).
  - Later, one held-out UniML3D rig per family, with its group excluded from D2.
- **Prompts:** the canonical captions of `docs/plan.md`'s exam: per family, the actions listed there.
- **Baseline:** UniMate's clips for the same pairs and seeds 1–3. These are research-only and used for
  comparison, never for training.
- **Output:**
  - `exam_set.json` (rig files with hashes, prompts, seeds);
  - the rig files themselves;
  - an `excluded_hashes` list that every `verify_dataset.py` imports.

## 12. Handoff to training

When a dataset reaches `ready_for_training`, the training step in `docs/plan.md` takes over ("Training roadmap"):

- **D1 / D1.1:** M1 and M2;
- **D4:** M3;
- **D2 and D3:** M4 and M5.

The training step reads only:

- `manifest.jsonl` (accepted rows);
- `splits.json`;
- the files those rows name;
- `census.json`;
- `ATTRIBUTION.md`.

The training step builds its own cache from these. Curation never builds caches.

`REPORT.md`, for every dataset, lists:

- counts by source, licence, bucket, class, family and split, as native vs derived or synthetic, and rows vs
  takes or assets vs groups;
- rejection reasons, with three examples each;
- what the AI looked at, its agreement rate and the issues found;
- reader and conversion decisions;
- open items;
- how to open the board.

## 13. Prompts to give the data-preparation AI

**D1.1 and D5, next:**

> Read section 0 of `text2model-forge/docs/data-curation-plan.md`, then follow section 7A (D1.1) and section 11
> (D5), together with sections 1–6. The ASF reader in `src/text2model_forge/learn/mocap_formats.py` is already
> fixed; do not change it. Re-convert CMU from the sources in `train/t2-loco-data-v1/sources/` into
> `C:/Users/oneye/t2mf-native/train/t2-loco-data-v1.1/`, and pass the 4.5 kinematic checks before windowing. Use
> the 7A.2 thresholds exactly; if a count target is missed, ship short and say so (rule 1.9). Enforce the 7A.3
> label table (rule 1.10). Never modify `t2-loco-data-v1/`. Build the board for the changed sections, with
> reference strips, and stop at `ready_for_owner_review`. Reply with the D1 → D1.1 counts and every rejected trial.
> Data curation only: no training, no GPU, no changes to `resources/training/forge_motion/`, no commits, and no AI
> attribution anywhere.

**D1 (done, kept for the record):**

> Follow section 7 (D1) of `text2model-forge/docs/data-curation-plan.md` from start to finish, together with
> sections 1–6, which apply to every dataset. Obey the hard rules: data curation only, no training, no GPU jobs, no
> changes to `resources/training/forge_motion/`. Use only the three D1 sources, at the exact URLs and byte counts.
> Write everything to `C:/Users/oneye/t2mf-native/train/t2-loco-data-v1/`. Add the readers, previews and registry
> entries with tests, and run `pytest tests -q`. Convert, measure, window, deduplicate, group and split in code.
> Write the paraphrases and do the visual checks yourself, opening every image you judge; do not call another model.
> Build the review board and stop at `ready_for_owner_review`. Reply with how to open the board, the counts from
> `REPORT.md` and the open items. When I give you `review/decisions.json`, apply it and finish at
> `ready_for_training`. Do not commit, and add no AI attribution anywhere.

**D2, D3 or D4, later:** the same prompt with "section 8 (D2)", "section 9 (D3)" or "section 10 (D4)", that
dataset's run directory, and that dataset's sources. For D2, start with 8.0. D4 is the one T1 waits for.

## Sources

- CMU Graphics Lab Motion Capture Database: [home and terms](http://mocap.cs.cmu.edu/), [FAQ: archive, units and frame rate](http://mocap.cs.cmu.edu/faqs.php)
- [ACCAD Motion Lab data, CC BY 3.0](https://accad.osu.edu/research/motion-lab/mocap-system-and-data)
- [UniML3D](https://huggingface.co/datasets/Linzhan/UniML3D) (licensing section) and [Objaverse-XL-Rigged-Animated notice](https://huggingface.co/datasets/Linzhan/Objaverse-XL-Rigged-Animated)
- [Objaverse-XL](https://huggingface.co/datasets/allenai/objaverse-xl), with per-object licences in its annotations
- [Articulation-XL2.0](https://huggingface.co/datasets/Seed3D/Articulation-XL2.0), CC BY 4.0 annotations
- Quaternius [Universal Animation Library](https://quaternius.com/packs/universalanimationlibrary.html) (CC0) and [LowPoly Medieval Weapons](https://opengameart.org/content/low-poly-medieval-weapons) (CC0)
- [Mixamo additional terms (2021)](https://wwwimages2.adobe.com/content/dam/cc/en/legal/servicetou/Mixamo-Addl-Terms-en_US-20210623.pdf), which forbid ML training
- [UniMate](https://arxiv.org/abs/2609.05415): the UniML3D data pipeline and the 24-hex object ids
