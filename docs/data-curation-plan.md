# Text2Model Forge data curation plan

Started 3 December 2026, status updated 16 December. This document covers everything needed to prepare training data for the Forge's three learned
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

**Where the data stands (16 December).** Read this first; the dated sections below are the record.

| Data | Size | State | Open work |
| --- | --- | --- | --- |
| Human motion (D2.1: 100STYLE, AIST++, CMU, SAM, Adult2Child, ACCAD) | 18,693 windows | trains | CMU's styled walks say so since 16 December (`cmu_styles.py`) |
| RoboMoCap | 17,289 rows, 10,267 of them 4 s; 8,211 of those train since the new split | trains | — |
| Creatures (D6 v3, fills, dives, R1 fills, floating) | 5,444 clips from 107 source animations on 490 skeletons | trains | One source library; see the next row |
| **packs-v1** (section 15): animals, monsters, characters, procedural snakes, fish and landings | about 3,350 windows, 11 sets | `ready_for_training`, not trained yet | Thin: fall, crawl, a second spider walk |
| Characters (D7 human, personas, in-place walks) | 4,497 rows | trains | — |
| Captions | 29,940 training sentences (were 5,308) | cache built 16 December, `caches/t2-any-rt0-be969232395c-words` | Train on it (plan W2) |
| Damaged copies for the critic (D3) | 71,357 | trains | Frozen-limb and reversed-time copies are often not visibly wrong |
| Statues for T1 (D4 v1.2) | 5,347 records | trains | Statues rebuilt by the real 3D generator (plan W7) |
| Exams (D5 frozen, wording v1) | 52 cases; 75 development and 50 reserved sentences | frozen | The swing rule accepts waves (plan W4) |

The history in short: D1 was wrong in two ways and D1.1 replaced it. D2 was redone as D2.1. D6 fills creature gaps with
synthetic motion, and D7 adds characters. Every dataset ends at `ready_for_training`, after the reviewer's pass and the
owner's decisions (section 6). Where a fact could not be settled in advance, the step says how to check it. Never guess
around a failed step: report it.

## 0. Status and review

### 9 December changelog

- The new intake contains five source archives with license and hash records, and 559 normalized takes. KayKit
  contributed 173 takes, Quaternius UAL2 Standard contributed 43 (39 of them performances D7 already has, on benchmark
  rig 2's skeleton: excluded, 11E), Ultimate Monsters contributed 311 and the Labrador
  archive contributed 32. The Animated Animal Pack's 12 rigs are now converted (152 takes, 11E). Originals
  are in `t2mf-native/data/forge-curation-20261208-v1/`.
- The review manifest has 92 windows, including 12 from the existing RoboMoCap conversion. The D2.1 verifier
  reported zero errors and the M4 reader loaded the manifest, with nine train windows at the recipe's exact
  120-frame length. The intake awaits review in `t2mf-native/train/forge-curation-20261208-v1/review-corpus/`.
- The M4 audit checked 25,495 saved windows at 30 fps with zero file or array errors. The duplicate pairs,
  split findings, sampling proposal and open data work are in [11E](#11e-release-corpus-and-contact-data-9-december).
- A second CPU pass built a release selection and reviewed the 92 intake windows. The review board, split receipts,
  sampler replay and reference scores are in the local `build/forge-curation-20261209-v2/` folder for owner review.
- The paired trial downloaded three new sources and normalized ten takes in `build/forge-motion-pairs-20261209-v1/`.
  Robin Lamb’s hero supplied nine takes. The original attack is reserved for evaluation, and its review GLB fixes the
  sword and shield weights that named missing bones. The SceneView dragon file supplied a flying loop, while Drummyfish’s
  CC0 dragon has attack, death, idle and walk actions.
- The release build now corrects unilateral prop labels and captions on legacy D7 mirrors. The saved motion, donor and
  split identify the same take after this metadata correction. There were 302 corrected windows across the draft, including
  221 train windows; the D7 human set was regenerated at the source on 9 December, so a new build corrects none of them. The revised landing exam uses the world floor and passed all 120 saved landings after cache replay.

**Where it stands.**

| Dataset | State | Next |
| --- | --- | --- |
| D1 | superseded: wrong CMU rotations and mislabels | none; kept as the record |
| D1.1 | `ready_for_training` for the M1 proof (6 December). The owner approved all 507 windows and 15 paraphrases. The verifier passed with one warning: only 27 idle windows and one in test. The owner receipt binds the manifest, splits and paraphrases in `t2-loco-data-v1.1/review/owner_decision_20261206.json`. | M1 uses the rebuilt cache of 1,385 clips from the approved dataset. The full proof is queued behind existing GPU work (`m1-t2-loco/queue_status.json`). |
| D2.1 | `ready_for_training` (9 December). The board review failed 8 of 34 actions whose windows miss the action; the reviewer's measured rule then took back 136 windows that contain it (sit, crouch, get_up, fall, attack_strike; `board_review/d21_recovered.json`). 310 of 18,693 rows carry `review: rejected`. The reviewer pass is in `t2-motion-data-v2.1/review/REVIEWER.md`; decisions in `review/decisions.json`. | The visual queue of 578 takes and the RoboMoCap reading wait for the GPU go. |
| D3 | v1 built 10 December: 71,357 damaged copies of the 25,302 reviewed M4 windows plus 15 board hard negatives, severity in body heights, per-kind visibility floors from 192 QA strips, `ready_for_training` (section 9.7). | Mesh-level negatives (prop bending, cloth skinned) need motion on D4's meshes; T3 v2 recipe. |
| D4 | v1.2 built 10 December: 5,347 records (Sources A, B, C), verify passes, `ready_for_training` (section 10.6). | M3 trains on it (`go t1-d4`); denser joints-inside check. |
| D5 | The owner approved all 100 open prompts on 6 December. The current nine rigs and prompts are frozen. An exact holdout audit of 10,599 saved windows, 329 M1 cache skeletons and 31,555 text records found no frozen-rig or open-prompt matches. One of 156 canonical UniMate pairs was run as a CPU smoke test and its clip hash is excluded. | Complete the 156-pair baseline on the queued GPU run after M1. Recheck overlap on the full D2.1 manifest and later add held-out UniML3D rigs. The audit and CPU sample are in `exam-set-v1/review/audit-20261206/`. |
| D6 synthetic | v1 trot 51/65, strike 64/65. The owner-board audit (6 December) verified 20/28 agreement and 4/24 false accepts among accepted clips with owner decisions. All four received full visual scores for the action and missed a requested style. Saved cases and frames are in `d6-pilot-v1/review/audit-20261206/`. v2 style calibration was unfit, and v2 stopped for GPU memory before producing a clip. | Retest the already authorized unstyled v2 pilot on an idle GPU and score its blind board before scaling D6 (11A). |
| D6 v3 | `ready_for_training` (9 December): 3,180 rows over seven families (dragon 660, quadruped 827, bird 420, serpent 299, arthropod 314, marine 180, kaiju 480), regenerated after the grounding, snap and planting fixes (11E) and verified. Every action passes its board; 5 single clips rejected. | none |
| D6 v3 fills | `ready_for_training` (9 December): 815 rows over eight sets, regenerated after the grounding fixes and verified; every action passed its board, 5 single clips rejected. | none |
| D7 characters | `ready_for_training` (9 December): human set 2,402 rows, floating set 410 rows, regenerated after the grounding, snap and planting fixes and verified. walk_cautious fails its board (6 clips keep a one-frame leg snap at the end of the stance) and 2 single clips: 26 rows. | walk_cautious's stance release (generator). |

**D2.1 measured trial audit (6 December).** The trial is separate from the full run. Its 7,010 rows come from
2,317 takes and 14 groups (SAM 6,630 rows from 12 groups; motion matching 380 rows from 2 groups). The verifier
reported zero errors, and the split audit found zero shared groups, takes or exact motion hashes across splits.
Only three humanoid actions have rows, and 0 of 102 coverage cells meet both 8A targets. Each populated cell has
14 groups against the target of 20. A 40-window visual sample (20 per source) found walk labels on reactive steps
and mixed walk/crouch clips, and idle labels on standing arm gestures. Before admitting measured rows as core
actions, review sustained gait, turns and upper-body activity on those examples. Preserve meaningful curved walks
and reaction context where the label describes them. The next agent can use the exact window IDs, rendered strips,
counts and source priorities in `t2mf-native/train/t2-motion-data-v2.1-measured-trial/audit-20261206/REPORT.md`.
The full run's saved preparation and reading logs are in `t2-motion-data-v2.1/`.

**CPU follow-up (6 December).** The D2.1 windowing step now puts measured walk windows with brief or mixed motion and
idle windows with large upper-body gestures into the review queue. Replaying 7,010 saved windows would hold 2,316 walks
and 377 idles. The continuous curved walk, straight walk and quiet stand controls were retained and six known mixed
clips were held. A held label needs review. The replay leaves the saved manifest and splits intact. Exact row IDs and
evidence: `t2-motion-data-v2.1-measured-trial/cpu-label-review-20261206/REPORT.md`. **Replaced by the reviewer ruling
(8.0a item 9, night of 6 December):** SAM gives no measured walks; measured walks, idles and turns have new rules; and a
measured window that fails is dropped with its reason, not held. The builder implements it before the full run's
window step.

The D1.1 idle search screened 2,700 converted CMU and ACCAD takes. Its three new performer representatives were all
styled or posed, so none was recommended for neutral idle. Six quiet SAM samples from six performers were prepared as
measured-only review candidates. Their captions describe reactions, so they stay outside the approved D1.1 admissions.
Evidence: `t2-loco-data-v1.1/cpu-idle-candidates-20261206/REPORT.md`.

**What the 4–5 December review found** (the data AI's D1.1 and D2 runs, checked by the reviewer):

1. **A second CMU reader bug: Euler order.**
   - Acclaim's "rx ry rz" is Rz·Ry·Rx; the reader used Rx·Ry·Rz.
   - At small angles the error is subtle: arms about 17° too high on every CMU walk.
   - At a large root yaw the body tumbles: in 81_02 the knees were above the hips and the head below the ankles
     in 154 of 544 frames.
   - The reader is fixed with regression tests that fail on the old reader (`tests/test_learn_mocap_formats.py`).
   - D1, D1.1 attempt 1 and D2 were all converted with the bug.
2. **The data AI's gate measured nonsense.** It reported a thigh swing of 180°, which is impossible, on 8 CMU
   takes and did not notice. It then stopped all of CMU because 6 of 20 sampled takes failed. All 6 were the
   reader bug, and one failed at 60.04° against 60°. D1.1 attempt 1 shipped 193 rows from 3 performers and failed
   its own verifier, yet set `ready_for_owner_review`.
   - Section 4.5 now defines each measurement exactly, adds plausibility limits, and separates reader-level
     failures (which stop a source) from content failures (which reject one take). Rules 1.11 and 1.13 cover the
     rest.
3. **Body height `h` was wrong for ACCAD by about 30%.** Rests are not standing poses: ACCAD's BVH rest is bent
   90° forward (1.29 m for a performer who stands 1.72 m). Every threshold in `h` was skewed. Section 4.6 now
   defines `h`, with one function shared by curation and training.
4. **Labels:**
   - D1.1 attempt 1 took idle from any pause in a walk ("Dinosaur Walk", "careful walk and search") when 7A.3
     allows only standing lead-ins.
   - It kept animal imitations ("Chicken Wait") and mixed activities ("walking, stretching, punching").
   - D2 tagged human performers flapping their arms as the `bird` family.
   - Rules 1.10 (v2), 1.12 and 1.14 now cover these.
5. **Litter.** The run left debug scripts in `Documents/for fun/` and reproduction steps that depend on
   `AppData/Local/Temp/kilo/`. Rule 1.15 covers this.

**Is the division of work right?** Yes, with one change: a reviewer pass between the data AI and the owner (section
6A). The data AI does the volume work (conversion, windows, boards, captions). The reviewer checks the measurements
and the decisions that rules can't settle. Both D1 failures, and both 4 December failures, were plausible numbers
that nobody compared with a picture or a known-good reference.

## 0b. Review of D1 (3 December, evening)

**Where it stands.**

- **D1** reached `ready_for_training` (owner: approve as is): 591 windows from 96 takes in 47 groups, all
  commercial (CMU 434, ACCAD 157).
- **D2** has started: readers copied and 20 CMU, 40 ACCAD and 20 UniML3D takes converted. It has no windows yet.
- **D3** v1 is built (section 9.7). **D4** v1.2 is built (section 10.6).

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
     Objaverse item whose `fileIdentifier`, path or joint names contain `mixamo` (any case; auto-rigged meshes
     carry `mixamorig*` joints and are often not named in the path). Joint names also count when the prefix is
     stripped: Mixamo's own naming with an export suffix (`Hips_01`, `LeftHandThumb4_017`) is refused too
     (10 December; `articulation.skeletons.mixamo_skeleton`). Code enforces it (`learn.records.iter_uniml3d`,
     `learn.anatomy_data.is_mixamo_rig`, `learn.fused_props`, `learn.asset_import`, `learn.curation.rights`).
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
   - **The same goes for a rule's scope.** Widening which takes, texts or frames a rule admits (for example,
     idle from any pause in a walk, when the rule says standing lead-ins) is a loosening too.
10. **Labels agree with their source text** (v2, 5 December).
    - A native window's label must be supported by its trial description or caption, through the keyword table
      of the dataset section (7A.3 for D1).
    - Where the text names another activity (dance, boxing, terrain, pick up, sit, punch, kick, stretch, shake
      hands, step over, flip…), the window is rejected as `label_mismatch`, whatever the measurements say.
    - **Core locomotion labels are neutral.** Where the text names an animal or character imitation (cat,
      chicken, dinosaur, monkey, Mickey, Frankenstein, zombie, robot…) or a strong style (sneak, stiff, bent,
      on toes, angry, careful, balancing, wounded, exaggerated), the window is rejected from D1.1. Styled motion
      belongs to D2, where style is part of the label.
11. **Sanity before scale.** Before any measurement runs on a whole source:
    - run it on the reference takes of section 4.5 and check that the values fall inside the expected ranges
      given there;
    - a value outside its plausibility limit (a thigh swing over 150°, a head below the hips in a walk or stand,
      a knee above the hip in a stand, a negative length, a NaN) is a bug in the reader or the measurement,
      never a property of the data. Stop, find the bug, and report it. Do not stop a source, reject takes or
      tune a threshold because of one.
12. **Family is anatomy, not action.** `family` describes the skeleton: humanoid, quadruped, bird, dragon
    (four legs and wings), serpent and so on; six or more legs is an arthropod, winged or not. Human mocap is always `humanoid`, whatever the performer imitates. "Flap arms like a bird" is a
    humanoid gesture with the style "bird". A non-humanoid family needs a non-humanoid rig.
13. **Status is earned.**
    - `ready_for_review` and later statuses need `verify_dataset.py` to pass with no errors.
    - A run with errors is `blocked`, with the errors listed. It is never moved forward with the errors noted
      in the report.
14. **A dropped share is a stop.** If a step removes more than 30% of a source, or a dataset is more than 30%
    smaller than the version it replaces, stop. Render 10 of the removed items beside the reference strip and
    report before going on. Attempt 1 of D1.1 lost 70% of its rows this way.
15. **Files stay in the run directory.**
    - Scratch, debug and one-off scripts go in `<run>/_scratch/`. They never go in `Documents/for fun/`, the
      repository root or a Temp folder.
    - `REPORT.md` reproduces the run only with scripts inside the run directory.
    - Delete `_scratch/` only when the owner says so.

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

**Which sources are allowed at all** is in `docs/dataset-survey.md`: 73 datasets with their licences and
verdicts, kept current by `python -m text2model_forge.learn.dataset_survey all`. A source whose verdict is not
✅ Yes or ✅ Per item does not enter a dataset unless the owner decides so in writing. The rules below then govern
how an allowed source is recorded.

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

**4.5 Kinematic sanity, in code, before any visual check** (v2, 5 December). A six-frame stick figure does not show
a locked thigh or a T-posed upper arm unless you look for it (section 0b, finding 1), and a check that has never
been compared with a known-good take can measure nonsense (section 0, finding 2). Run every check on **every
converted take** and write one verdict per take to `gate.json`. The working code is
`t2-loco-data-v1.1/checks.py` (gate `d1.1-v2`); copy it for later datasets.

*Reference takes, first.* Before a source runs, the checks run on ACCAD `Male1_B3_Walk` (a walk) and
`Male1_A1_Stand` (a stand). They must read inside the "expected" column. If they do not, the check is wrong:
fix it before going on (rule 1.11).

| Check | Exact definition | Expected on a real walk or stand | Level |
| --- | --- | --- | --- |
| Pivots | the joint carrying a segment's rotation sits at the segment's start: the femur's joint within 0.1 h of the hip midpoint, the knee within 0.15 h of the hip–ankle line at rest | always | reader |
| Rest | faces −Y with the left on +X; lowest joint at z = 0 within 0.01 h; root over the origin | always | reader |
| Body upright | fraction of frames with the head below the mean hip height | 0 (limit 1%) | reader |
| Thigh swing (walks) | per frame, the hip→knee vector's angle in the pelvis's sagittal plane: forward = up × (right hip − left hip), angle = atan2(thigh · forward, −thigh_z). Swing = p95 − p5 over the take, the larger side. Never max − min; never a sign taken from world axes | 30–80° (ACCAD reference about 35°) | content below 25°; reader above 150° |
| Upper-arm elevation (walks) | median over frames and both sides of the angle between shoulder→elbow and straight down | 10–30° (reference about 15°) | content above 60°, unless the caption says the arms are raised |
| Knee above hip | fraction of frames with a knee more than 0.03 h above its hip | 0 (limit 2%) | content |

*What a failure does.*

- **Reader-level failure in the 20-take random sample (seed 1729), or in more than 5% of the source:** the source
  stops. Fix the reader, not the threshold.
- **Content failure, or more than 25% of the source:** stop and report (rule 1.14).
- **Otherwise:** a failing take is rejected on its own (`kinematic_gate`, with its failures), and the source stays.

**Reference strip.** Every board card and every AI strip shows the window beside a fixed known-good reference of
the same action (for D1, an ACCAD walk and an ACCAD stand), drawn at the same scale.

**4.6 Body height `h`.** Every measurement "in h" divides by
`text2model_forge.articulation.motion.standing_height(spec)`. For a humanoid, that is the head joint's height when
standing straight, from bone lengths: ankle height + shin + thigh + pelvis above the hips + the spine chain to the
head.

- Never use the rest's vertical extent. Rests are not standing poses. ACCAD's BVH rest is bent 90° forward, and
  CMU's has the legs in a V.
- Sanity: `h` is within 0.95–1.10 of the p95 head height in the take's own motion. If not, report it.
- Training's cache screen and the exam use the same function.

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

**Statuses** (in `status.json`, with the open items listed by name), in order:

- `needs_curation`;
- `blocked`: `verify_dataset.py` has errors, or a stop rule fired (1.11, 1.14, 4.5). The errors are listed.
  Never skip from here to a later status (rule 1.13).
- `ready_for_review`: the verifier passes, the board is built, and the AI has inspected every card. The data AI
  stops here.
- `ready_for_owner_review`: the reviewer's pass (6A) is done and its fixes are applied.
- `ready_for_training`.

### 6A. Reviewer pass (between the data AI and the owner)

A stronger model, Claude, runs this before the owner sees a board. It writes `<run>/review/REVIEWER.md` with a
verdict per item and fixes what it can in the run's code. Where a fix changes counts, it re-runs the pipeline and
the verifier. It takes about an hour per dataset. The data AI does not run this pass.

It starts from the mechanical checks:
`python -m text2model_forge.learn.curation --run <run> review --previous <the version it replaces> --litter-dir "C:/Users/oneye/Documents/for fun"`.
This writes `<run>/review/REVIEW_CHECKS.md`, which settles items 2 and 5–8 in code. Items 1, 3, 4 and 9 still
need the reviewer's eyes.

1. **Numbers against pictures.** Render 8 random windows per action and source (side view, the root path from
   the top, at one scale beside the reference strip) and look at them. Upright, legs swinging, feet planted, the
   root path matching the label.
2. **Measurements against references.** Every 4.5 check reads inside its expected range on the reference takes,
   and no metric anywhere in `gate.json` exceeds its plausibility limit. `h` agrees with the motion (4.6).
3. **Labels against text.** List every distinct source caption per label, with counts. Each must pass 1.10 and
   the dataset's keyword table. Each must also mean the label to a person: no imitation, mixed activity or
   style in a core label.
4. **Rules against the plan.** Diff the thresholds and the scope of every rule (which takes, texts and frames
   count) against the dataset's section. Any widening is reverted or goes to the owner (1.9).
5. **Families and rigs.** Each row's family matches its rig's anatomy (1.12).
6. **Splits.** Every split has every action. Val and test each hold at least 10% of groups, or at least 3
   groups, whichever is larger. No group crosses splits.
7. **Shrinkage.** The counts against the previous version, by source and action. Explain every drop over 30%.
8. **Status and files.** The status matches the verifier (1.13). Reproduction needs only the run directory
   (1.15). Nothing is left in `Documents/for fun/`.
9. **Readers.** For a new reader or source: a regression test with a real take, and one take checked against
   a second implementation or the format's documentation. The Euler-order bug passed every single-axis test.

## 7. D1: T2 locomotion v1 (run now)

**Goal.** Rights-checked 60-frame (2 s) windows of humanoid `walk_forward`, `walk_in_place` and `idle`, for the
next 31M T2 run. Aim for 100–300 accepted windows per action across at least 3 independent groups each, with at
least 2 groups having all three actions.

Run directory: `C:/Users/oneye/t2mf-native/train/t2-loco-data-v1/`.

**Why a new set.** Earlier candidate sets were not rights-checked row by row and are retired (`docs/plan.md`).
Every training row now comes from a curated dataset.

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

## 7A. D1.1: fix D1 (approved for M1)

**Goal.** The same three actions, with correct CMU kinematics, labels that agree with their source text, and the
plan's thresholds. Run directory: `C:/Users/oneye/t2mf-native/train/t2-loco-data-v1.1/`.

- Reuse D1's downloads by path: `t2-loco-data-v1/sources/`. Copy nothing.
- Never modify `t2-loco-data-v1/`; it stays as the record of what was approved.

**State (5 December).** Attempt 2 is built and passes the verifier. Its `REPORT.md` lists every change from
attempt 1 (kept in `_attempt1-20261204/`).

| action | rows | sources | train / val / test |
| --- | ---: | --- | --- |
| `walk_forward` | 240 (cap) | CMU 167, ACCAD 73 | 196 / 24 / 20 |
| `walk_in_place` (derived) | 240 (cap) | CMU 148, ACCAD 92 | 196 / 24 / 20 |
| `idle` | 26 (short) | ACCAD 16, CMU 10 | 16 / 1 / 9 |

That is 38 groups in all. The pipeline is `pipeline_convert.py` → `checks.py` → `pipeline_window.py` →
`verify_dataset.py`. **Do not re-tune it; 7A.6 is next.**

**7A.1 Re-convert CMU** with the fixed reader: joints at segment starts, tip joints, `ASF_SEMANTICS`, and Acclaim
Euler order (5 December).

- Pass section 4.5's checks on every take before windowing.
- ACCAD's rests must follow the 5.1 convention: facing −Y, root over the lowest joint. `h` comes from 4.6 for
  both sources.

**7A.2 Thresholds `v1.1`.** Use section 7.5's rules exactly, plus:

- a heading limit of 30° on `walk_in_place` and `idle`;
- `idle`: no lift events at 0.02 h, and near-floor ankle speed p95 at most 0.3 h/s;
- `idle` is an upright stand: median head height at least 0.93 h. This removes crouched "ready" stances such as
  CMU 140 "Idle", with the head at 0.86–0.91 h; real stands read 0.96–1.00 h;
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

For every label, also reject the imitation, mixed-activity and style words of rule 1.10 (v2). The exact list is
`_STYLE_OR_MIXED` in `t2-loco-data-v1.1/pipeline_window.py`.

Standing lead-ins of walk trials may still give `idle` windows from their standing frames. The trial text must
say "stand", as in "stand to walk" or "stand still; casual walk forward". A pause inside any other walk does not
count.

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

**7A.6 Board and review.**

- Build it with a copy of `t2-loco-data-v1/build_review_board.py` and `build_review_gifs.py`, adapted to
  `t2-loco-data-v1.1`.
- **Sections:** CMU `walk_forward`, CMU idle, ACCAD `walk_forward`, ACCAD idle, and derived `walk_in_place`.
  Each has 24 seeded samples, or all of them if fewer.
- Each card has the reference strip of 4.5: an ACCAD walk and an ACCAD stand at the same scale. Show the side
  view and the root path from the top.
- **Look at every card yourself** and write `visual_review` per row. The questions:
  - Is the body upright?
  - Do the thighs swing on a walk?
  - Are the feet planted on a stand?
  - Does the in-place loop stay put?
  - Does the card look like its label to a person?

  Write a one-paragraph verdict per section in `REPORT.md`.
- Report D1 → D1.1 counts by action and source, and every 7A.3 and `kinematic_gate` rejection by trial (they
  are in `rejections.jsonl`).
- **Write `ATTRIBUTION.md`** (3.4): the CMU attribution and the ACCAD CC BY 3.0 notice, with the row counts
  taken from `manifest.jsonl`. D1.1 has none yet, and training reads it (section 12).
- **Propose paraphrases** for the three actions (5 each) on the board for the owner's approval. The training
  cache records `paraphrases_approved: false` until they are approved.
- **Do not change** `pipeline_*.py`, `checks.py`, the thresholds or the reader. If a card looks wrong, list it
  as an open item with its row id and a sentence.
- Stop at `ready_for_review` (section 6), which needs the verifier to pass. The reviewer pass (6A) moves it to
  `ready_for_owner_review`.

## 8. D2: T2 motion v2, with more actions and creature families (after D1.1)

**8.0a D2.1: the redo design (reviewer, 5 December).** `t2-motion-data-v2/` was built on 4 December: 2,491 rows
and 571 groups. Do not review its board and do not train on it. Build `t2-motion-data-v2.1/` and keep v2 as the
record. Where this section disagrees with 8.1–8.7, this section wins.

*What was wrong with v2, measured on its files:*

| Problem | Evidence |
| --- | --- |
| CMU read with the Euler-order bug | all 1,435 CMU rows |
| Family taken from the action | 111 CMU rows `bird`, 56 `serpent`, 26 `marine`, 4 `quadruped`, and 15 ACCAD rows `bird`; all are human performers |
| Actions from keywords, not from reading | `caption_ai` is empty on all 2,491 rows. "dances in place, repeatedly throwing its arms up" → `throw`; "runs in place with quick strides" → `walk_in_place` |
| Captions machine-like | "A quadruped strikes (speed is slow, direction is forward, turn is moderate, stride is 0.46 rest heights)." |
| No kinematic gate | no `gate.json` |
| Splits | test 3 of 571 groups, val 5; most actions have no test rows |
| Rights | all 762 UniML3D rows `research` with "mixed: per object" licences unresolved |
| Fallback class | `other` 120 rows; `jog` 0 although CMU has jog trials |

*Prerequisite: done (5 December).* D1.1's converter, gate (v2), windowing and verifier now live in
`src/text2model_forge/learn/curation/` (`convert`, `gate`, `window`, `verify`), with tests in
`tests/test_learn_curation.py`.

- Rebuilt from the downloads through the package, D1.1 came out identical in content: all 251 converted takes,
  all 506 windows, the manifest, splits, gate and rejections. Only the zip timestamps inside `.npz` files
  differ.
- D1.1's scripts are now thin wrappers around the package; the originals are in
  `_scripts-before-package-20261205/`.
- Run a step on any dataset with
  `python -m text2model_forge.learn.curation --run <run_dir> [--sources <run with downloads>] <convert|gate|window|verify|review> [step options]`.
- The thresholds, label tables and actions in `window.py` are still D1.1's. For D2.1, a builder adds its
  taxonomy as a second profile, with tests. Do not edit D1.1's.

*D2.1 builder tools: built 5 December, tests in `tests/test_d21_tools.py`.*

| Tool | What it does |
| --- | --- |
| `learn/curation/taxonomy.py` | the closed D2.1 taxonomy: 44 actions with tiers per family, keyword candidates (`propose_actions`), the closed style list (`detect_style`), word-only captions (`caption`) and the 8A cells |
| `learn/curation/coverage.py` | 8A coverage: windows and groups per cell against the tier targets, real vs synthetic, a heatmap and the ordered work list. Step `coverage` of the curation CLI (`--include-synthetic` counts D6) |
| `learn/objaverse_rights.py` | step 9's per-object licences from the Objaverse 1.0 annotation shards on Hugging Face (only the shards needed, cached), and the buckets above. Used instead of `pip install objaverse` |
| `learn/keypoint_fit.py` | AIST++ `keypoints3d` (COCO-17, any up axis and unit) to a Forge humanoid rig and clip by two-vector frames; 1.2 cm mean error on a round trip |
| `learn/asset_import.py` | animated FBX, glTF or GLB (Quaternius, per-item Objaverse) through headless Blender to a rig and one clip per action; refuses Mixamo rigs and a missing licence |

**D2.1 pipeline: built 5 December** (builder), tests in `tests/test_d21_convert.py` and `tests/test_d21_profile.py`.
D1.1's outputs are unchanged: 8 re-converted D1.1 takes are byte-identical.

| Piece | What it does |
| --- | --- |
| `learn/curation/convert_d21.py` | listings and converters for 100STYLE (trimmed by `Frame_Cuts.csv`, styles from `Dataset_List.csv`, its Holden skeleton named by `NAME_TABLES`), BVH sets (Edinburgh, Adult2Child, motion matching, SAM; units from `SOURCE_UNITS` or the rest's size), HDM05 (ASF/AMC by actor), AIST++ (`keypoints3d` through `keypoint_fit`, `ignore_list.txt` honoured) and game packs (`asset_import`; `licence.json` required). Each take records the 8.0a step 1 height check and its anatomy |
| `learn/curation/anatomy.py` | family from the skeleton (rule 1.12): names first, by chain starts; shape when names say nothing (then not confident). Biped-skeleton quadrupeds (arms that reach the ground) count as four legs |
| `learn/curation/rights.py` | step `rights`: per-object licences for UniML3D takes (`rights.json`), Mixamo mentions excluded, and 3 objects for the hand check (`rights_handcheck.json`, rule 1.11). Until it is recorded, UniML3D rows stay `research` |
| `learn/curation/profile_d21.py` | `window --profile d2.1`: general checks (step 2), family, reading (`--prepare-reading` writes 40-take batches; the data AI writes `caption_ai.jsonl`), acceptance by candidate or rule (8.3), 120/240-frame windows, measured attributes, words-only captions, splits, the 15% cap, `review_queue.jsonl` and `dropped.jsonl`. `verify --profile d2.1` is its contract |
| `learn/sources.py` | the D2.1 sources registered with their licences; Edinburgh, Adult2Child and motion matching stay `research`, with no terms URL, until the data worker confirms them at the source (the verifier refuses their rows until then) |

Commands, in order (from the repo, with its virtual environment; `<run>` is `train/t2-motion-data-v2.1`,
`<v2>` is `train/t2-motion-data-v2`, whose `sources/` holds every ACCAD set):

```text
python -m text2model_forge.learn.curation --run <run> --sources <D1 run> convert --source cmu --all-trials
python -m text2model_forge.learn.curation --run <run> --sources <v2> convert --source accad --all-trials
python -m text2model_forge.learn.curation --run <run> convert --source uniml3d-reground --root <v2>/converted/uniml3d-objaverse
python -m text2model_forge.learn.curation --run <run> convert --source 100style      # likewise hdm05, aistpp, sam, ...
python -m text2model_forge.learn.curation --run <run> convert --source assets --root <pack> --source-id quaternius-animated --blender <blender.exe>
python -m text2model_forge.learn.curation --run <run> gate --source cmu,accad,100style,hdm05,aistpp
python -m text2model_forge.learn.curation --run <run> rights
python -m text2model_forge.learn.curation --run <run> window --profile d2.1 --prepare-reading
python -m text2model_forge.learn.curation --run <run> window --profile d2.1
python -m text2model_forge.learn.curation --run <run> verify --profile d2.1
```

**Reviewer rulings on the builder's proposals (5 December).**

1. **UniML3D is re-grounded, and ACCAD re-converted** (step 1 above). Re-grounded at the per-frame lowest joint,
   120 of 120 sampled UniML3D takes pass step 2's checks (they were 47%). v2's ACCAD takes stored the bent-over
   rest's height (1.22–1.29 m for 1.67–1.76 m performers), so every measurement in `h` was about 37% too large.
2. **Family from anatomy: accepted, with the order fixed.** Six or more legs comes before wings (a winged insect
   is an arthropod); four legs and wings is `dragon` (rule 1.12 now says so); a named body chain with no limbs is
   a serpent by name; a winged rig's arm-named wing bones are never front legs. It agrees with UniML3D's category
   on 679 of 750 takes (bipedal 530/555, quadrupedal 96/111, avian 26/37, insectoid 19/30, marine 7/15,
   serpentine 1/2); every disagreement goes to the review queue with an overlay, as step 3 says. `review.py`'s
   6A.5 check now uses the same implementation.
3. **100STYLE stays one group, in train.** Its one performer would leak into test if grouped by style, and the
   split rule's group is the performer. The guard (a group above 10% of windows and 5 times the median group)
   keeps it in train. Its styles are tested by D5's styled prompts and the owner, not by a held-out split.
4. **The 100STYLE name table is accepted.** Rendered after conversion, Kick_FW stands upright, faces forward and
   kicks forward with left on +X.
5. **The proposed numbers are accepted** as D2.1's thresholds (`profile_d21.py`): short takes of 30–119 frames
   as one `short` window; 0.25 h of forward progress for a walk, measured along the body's facing frame by frame;
   a flight phase at 0.02 h; strikes at 1.5 h/s, flaps at 0.15 h, take-off at 0.3 h of lift; no 15% cap with
   fewer than 7 actions. Any later change is a 1.9 decision.
6. **D2.1 windows turn the motion, not the rig** (`window_root_yaw_v2`). D1.1 turns both (`window_yaw_v1`);
   training's `canonical_root` turns humanoid rests back, but it finds no thigh pair on a creature, whose
   windows would have kept a turned rest. World positions are identical either way (tested).
7. **Units: accepted.** The data worker records the unit the first take of each BVH set reads in
   `REPORT.md`; a set whose rests are not human-sized is refused, never rescaled by hand.

8. **Caption-less sources (reviewer, 6 December).** The motion-matching data (63 BVH named `a1_1` and so on) and
   SAM (numeric ids) carry no text, so the reading step has nothing to read.
   - **Motion matching:** labels come from measurement, with `label_source: measured` on the row. D2.1's own rules
     set `walk_forward` and `run` (`rule_passes`) and `turn` (|turn| at least 90° with a root range of at most
     0.5); idle is the existing idle rule. A window matching none of them is dropped. The caption is the canonical
     one, and the data AI looks at a rendered sample of 20 windows, as for any `visual_required` action.
   - **SAM:** its id encodes source direction, distance and genre, and `audio.txt` gives the sound's class.
     - The caption names the reaction's setting, for example "A person reacts to a dog barking behind them."
     - The action comes from measurement, as above, or `other`.
     - Performers come from `subject_ids.txt`, and `ignore_list.txt` takes are skipped.
   - **Built (builder, 6 December).** Both mappers, the child subject and the converter's `--shard K/N` option (SAM is
     3,009 takes, and converts as eight parallel slices, then `--merge-shards`).
     - **Measured labels:** `profile_d21.MEASURED_SOURCES` (`motion-matching-env`, `sam`). Their windows skip the
       reading step, take their label per window from `measured_action` (`run` and `walk_forward` by `rule_passes`;
       `turn` at |turn| ≥ 90° with root range ≤ 0.5 h; idle by D1.1's rule), carry `label_source: "measured"`, and are
       `visual_required` where no 8.3 rule exists (turn, idle). A window matching none is dropped with its reason.
     - **Measured-label review checks (6 December; replaced by the reviewer ruling in item 9).** Before accepting a measured walk, look for at least two
       alternating foot-lift switches, forward pace in every quarter of at least 25% of the whole-window pace,
       and a 10th-to-90th-percentile root height change of at most 0.14 h. Pace is along the changing body facing,
       so a continuous curved walk can pass. For measured idle, hold upper-body excursion above 0.20 h in the
       actor's facing frame. The root, heading and planted-foot rules still apply. Missing supporting joints or a
       failed review check put the window's action, frame span and reasons in `review_queue.jsonl` for inspection.
     - **SAM:** `convert_d21.sam_caption` writes, for example, "a person reacts strongly to a dog barking behind
       them, far away" from the id digits (direction, distance, the sensitive/neutral/insensitive genre as "strongly"
       or "a little") and `audio.txt` (the sound); takes with no performer in `subject_ids.txt` are skipped and
       counted, so none can reach a split by accident.
   - **Adult2Child:** the performer comes from the file name (`adult001`, `child013`: 17 performers, fixed and tested
     6 December), not the folder. Captions of child performers use the subject "A child" (taxonomy `caption`
     subject override; built 6 December: `profile_d21.CHILD_PERFORMERS`), as D6's briefs already do.
   - **Two reader fixes (reviewer, 6 December).** The first conversion refused both sets.
     - Adult2Child (Vicon) writes each bone's offset into position channels on every joint. `read_bvh` now accepts
       child position channels that stay within 1% of the bone's length of its offset (Adult2Child's stay within
       0.00005 cm), and still refuses joints that really move. Tested both ways.
     - The motion-matching skeleton uses the Holden naming that 100STYLE uses (`RightHip` is the thigh), so it is
       listed with `NAME_TABLES["holden"]`.
     - **Z-up recordings.** After those two fixes, Adult2Child converted 960 of 973 takes, but the gate failed
       318.
       - Six performers failed almost every take: adults 007–009 and children 001–003, with the head below the hips
         in up to 100% of frames.
       - Their sessions keep a Y-up skeleton but bake a +90° X tilt into the root, so the body stands along +Z.
       - `convert_d21._z_up_world_to_y_up` detects this per take (the head above the hips along Z, not Y) and turns
         the root's world motion back. Child joints are local and unchanged.
       - Checked on four performers: all upright, with hips at 0.82–0.90 m for adults and 0.57–0.66 m for children.
         The test fails without the fix. Adult2Child is re-converted.
     - **SAM's up axis (reviewer, evening of 6 December).** Two more faults, both fixed in
       `convert_d21._z_up_world_to_y_up`, each with a test that fails without its fix:
       - The Z-up test averaged the head's direction over the take. Seven SAM performers bend or duck for 20–40%
         of a take, which pulled the mean along Y, so those takes stayed lying on their side. These are exactly
         SAM's seven `body_inverted` gate failures. The test is now a vote over frames: sam-0040200 is upright along
         Z in 82% of frames and along Y in none.
       - SAM's skeleton is itself Z-up: its offsets run along Z. Turning only the root stood the motion up but left
         the rest pose lying flat, so `family_from_anatomy` called all 3,009 SAM skeletons quadrupeds. A skeleton
         whose rest stands along Z now turns whole: the offsets rotate and every rotation is conjugated.
         Adult2Child's tilted sessions (a Y-up skeleton with the tilt in the root) keep the root-only turn.
       - All of SAM was re-converted (`scripts/pipeline_cpu_sam_restfix.sh`). The old conversions are in
         `superseded/sam.rest-lying.2026-12-06/`.

9. **D2.1's gate (reviewer, evening of 6 December).** D1.1's 4.5 gate was written for walking and standing. D2.1
   reused it and drops every take it refuses (602 of 8,950), so sit, lie, crawl, get_up, fall, jump, kick and dance
   lose most of their data. Evidence is in `review/gate_review/`: contact sheets, `window_measurements.json`, the
   scans `scan_windows.*` and `scan_upright.jsonl`, and the scripts that made them.
   - **What the refusals are.** Most are the motion itself: cartwheels, flips and breakdance; golf bends, where the
     head goes below the hips; floor work and swimming strokes; crawling, getting up and squats, where the thigh
     swings over 150°; sitting and kicking, where a knee goes above the hip. The other refusals are:
     - real defects: dead mocap and body-sinking glitches (Adult2Child) and SAM's up axis (fixed above);
     - CMU performers 106 and 141 (68 takes), who share a skeleton whose hip joints are 0.257 h apart, twice the
       CMU norm of 0.12–0.15 h. The mapping (`lfemur`) is right and the walk renders normally, but the femur
       tolerance of 0.10 h refuses it.
   - **The same defects pass the gate elsewhere.** On 4 s windows at a stride of 2 s:
     - 86 Adult2Child takes that passed hold 330 frozen windows. One "walk" is frozen mid-stride for 35 s, and
       some takes hang 1.5–2.6 h in the air.
     - Five AIST++ takes that passed have joint spikes; the fits jump 50–105 h/s.
   - **Rule (gate profile `d2.1-v1`; D1.1 keeps `d1.1-v2` unchanged for its board):**
     - *Take level (reader).* D1.1's rest checks stay: rest root, rest lowest joint, left on +X, facing −Y, thigh
       and calf present, and `tibia_pivot_not_knee` at 0.15 h. `femur_pivot_not_hip` widens to 0.15 h: the wide
       skeleton reads 0.128 h, and a thigh mapped to the knee reads at least 0.2 h. These failures drop the take
       and count toward the source stop rules of 4.5: any failure in the 20-take sample, or more than 5% of the
       source.
     - *Window level, every action* (in the window step, each drop recorded with its reason). Drop a window that is:
       - **frozen:** no joint moves 0.005 h. The stillest real idle measured moves 0.019 h (ACCAD Female1 stand),
         and dead mocap moves 0.000 h.
       - **floating:** the lowest joint's median height is over 0.25 h. This is dead mocap hanging in the air, or a
         body on a structure the data lacks, such as CMU's playground climbs and ladders. With no scene in the data,
         both teach floating.
       - **sunk:** that median is under −0.10 h.
       - **spiking:** any joint moves faster than 20 h/s. The fastest clean motion measured is 10.9 h/s (a CMU
         backflip); AIST++ fit spikes reach 50–105 h/s.
     - *Window level, locomotion and idle only* (the actions D1.1's checks were written for: `walk_forward`,
       `walk_in_place`, `run`, `jog`, `backward`, `strafe`, `turn`, `idle` and the like): D1.1's thresholds,
       per window instead of per take. The head below the hips in over 1% of frames, or a knee above its hip in
       over 2%, drops the window. Every other action keeps those frames: they are the motion.
     - *Not applied in D2.1:* `implausible_thigh_swing` and D1.1's content checks (`thigh_swing`,
       `upper_arm_elevation`, take-level `knee_above_hip`). The window rules and 8.3's per-window action rules
       replace them.
     - *Measured and rejected:* a "never upright" take check (head 0.25 h above the hips in under 10% of frames).
       It would refuse 60 takes, most of them real content: 100STYLE's bent-forward, hands-between-legs, rocket and
       sweep styles, ACCAD's crawls and lies, CMU's swimming.
   - **Expected effect** (scan of 5,941 non-SAM takes and the 3,009 SAM takes):
     - About 590 of the 602 refused takes come back. Still refused: `tibia_pivot_not_knee`, 12 Adult2Child takes
       of child006 and child005, whose rest legs are bent.
     - About 500 windows from takes that passed are dropped as frozen, floating or spiking.
   - **Built (builder, 6 December).**
     - `gate --profile d2.1` (`d2.1-v1`, `gate.PROFILES`): rest and skeleton checks only; the femur tolerance is 0.15 h;
       the motion numbers are measured and carried for information. The failures are reader-level (they count toward
       4.5's stop rules), the source policy is written to `gate_policy.json` (`gate.source_policy`), and a stopped
       source is printed. D1.1's profile is unchanged.
     - `profile_d21.window_defect`: frozen, floating, sunk and spiking windows for every action, and D1.1's inversion
       thresholds for locomotion, idle and turn only; each drop is recorded with its reason in `dropped.jsonl`.
     - `profile_d21.run` refuses a gate that is not `d2.1-v1` (naming the command to run), drops the sources the
       gate stopped, makes the family `humanoid` by source (`HUMAN_SOURCES`), and holds a take whose anatomy
       disagrees in the review queue instead of relabelling it.
     - Tests (`tests/test_d21_profile.py`), each proven to fail with its rule switched off: a frozen, a floating, a
       sunk and a spiking window each dropped; an inverted window kept for fall, kick, dance, get_up and crouch but
       dropped for walk and idle; CMU 106's skeleton (0.257 h) passing and a thigh mapped to the knee refused; a
       cartwheel-like take passing the gate with its motion reported; the stop rules; the gate-version guard; the
       family rule. D2.1 verify reads no gate output, so nothing there needed to change.
     - **Result on the run** (gate re-run 20:00): 8,938 of 8,950 takes pass (D1.1's gate: 8,348). The 12 refused are
       Adult2Child `tibia_pivot_not_knee` (children 005 and 006). No source is stopped (Adult2Child: 12 of 960, none
       in its sample). The D1.1-gate outputs are in `superseded/d1.1-gate-2026-12-06/`. `window --prepare-reading`
       now writes 164 batches, 6,494 takes to read (was 6,002).
   - **Open for the reviewer: SAM's measured labels (builder's audit, evening of 6 December).** A trial window step on
     SAM and the motion-matching data alone (`t2-motion-data-v2.1-measured-trial/`, scratch) gives 7,010 windows: idle
     2,286, turn 1,338, walk_forward 3,386 (SAM 6,630, motion matching 380); 8,066 windows match no rule and are dropped,
     and the window defect rules drop 15 frozen, 5 inverted-for-walk and 24 knee-above-hip windows. Contact sheets
     (`look/`) and 250-window samples per action show where the ruled measurements label motion that is not the
     action. Nothing was changed; these are the numbers to rule on:
     - `walk_forward` passes 8.3's displacement rule on a body that drifts while ducking or recoiling: 33% of SAM's
       sampled walk windows have a foot with fewer than two lifts in 4 s (motion matching: 10%). Example:
       sam-0441212, a duck with the arms over the head that moves 0.65 h.
     - `turn` (at least 90° within 0.5 h of root range) fires on a startle: 16% of SAM's sampled turn windows have
       over 60% of the turn in their last quarter, and 95% have no stepping at all. Example: sam-0521012, a person
       standing still for 100 frames, then a flinch.
     - `idle` is right (a standing person), and SAM's `idle` rows are 2,286 windows, a third of all idle data.
     - Options: a gait check for `walk_forward` on these sources (foot lifts on both feet), a spread rule for `turn`,
       or keep them as they are and let the 20-window sample and the owner's board decide.
   - **Reviewer ruling: measured labels (6 December, night).** It settles the question above and replaces item 8's
     measured-label review checks. Evidence: `t2-motion-data-v2.1/review/sam_labels/` (`measure.py`,
     `measure_steps.py`, `measure_more.py`, their JSON files, and the contact sheets in `sheets/`).
     - **Findings.**
       - SAM's measured walks are mostly reactions. Of 12 rendered SAM walk windows across the range below, 2 are
         walks. The others are turn-arounds, wandering steps, arm flails and a panicked run.
       - No measurement separates them. *Walking share* is the share of frames whose forward pace along the body's
         facing, averaged over 0.5 s, is at least 0.3 h/s. A share of 0.5 or more keeps 22% of SAM's walks, flails
         included. SAM's upper-body motion in its walks (median 0.23 h) overlaps captioned walks (CMU 0.20, motion
         matching 0.19).
       - Item 8's walk checks hold real walks: 11% of 100STYLE's forward walks, 39% of CMU's captioned walks and 56%
         of motion matching's. Their step counter also undercounts. It re-arms only 0.005 h above the window's
         lowest ankle height, so a stance ankle that varies more than that merges steps: a five-step walk reads 2.
       - SAM's idles are mostly quiet: 78% have an upper-body excursion of at most 0.10 h (median 0.022 h). Quiet
         stands measure under 0.04 h (100STYLE's neutral idle, motion matching). A window at 0.19 h holds clasped
         hands at the chest, and one at 0.34 h waves both arms.
       - SAM's turns are mostly real turn-arounds toward the sound. In 14% (190 of 1,327), over 60% of the turn falls
         in the window's last quarter: a person stands still, then spins in a startle. Re-measured with the window
         step's own lift events, 93% of SAM's turns lift a foot (motion matching: 91%). The builder's earlier "95%
         have no stepping" is withdrawn.
     - **Rules.**
       1. **Measured actions per source** (`MEASURED_ACTIONS`). Motion matching may give `walk_forward`, `run`, `turn`
          and `idle`; SAM gives `turn` and `idle` only. A SAM window measured as a walk or a run is dropped as
          "measured walk not used for a reaction source". D2.1's walks come from captioned sources (100STYLE, CMU,
          ACCAD, Adult2Child), which hold thousands. A new caption-less source gets its list from a reviewer pass
          like this one.
       2. **Measured walk:** a walking share of at least 0.5. This keeps 152 of motion matching's 362 walk windows
          and drops the step-and-stop ones.
       3. **Measured idle:** an upper-body excursion of at most 0.10 h (item 8 had 0.20 h).
       4. **Measured turn:** dropped when over 60% of the heading change falls in the window's last quarter.
       5. **Drop, don't hold.** A measured window that fails 1–4 is dropped, with its reason in `dropped.jsonl`. It
          does not go to the review queue: it has no text to read, and the 20-window visual sample per action still
          checks what is kept.
       6. Item 8's alternation, quarter-pace and stance-height checks are removed.
     - **Expected effect on the trial** (7,010 windows): no SAM walks (was 3,024); about 150 motion-matching walks;
       about 1,785 of 2,286 idles; about 1,150 of 1,338 turns.
     - **Builder:** implement 1–6 in `profile_d21`, with a test for each that fails without it. Use the controls named
       here and in the trial audit, replay the trial and report the counts.
     - **Built (builder, 6 December, night).** `profile_d21.MEASURED_ACTIONS`, `walking_share`,
       `turn_last_quarter_share` and `measured_window_defect`; the item 8 checks are removed, and a failed window goes to
       `dropped.jsonl`, not the review queue. Each of the five rules has a test that was checked to fail with the rule
       switched off. Replayed on the trial's 7,010 windows (`review/sam_labels/replay_ruling.py`): 3,084 kept. SAM walks
       3,024 → 0; motion-matching walks 362 → 152; idles 2,286 → 1,785; turns 1,338 → 1,147. Dropped: 3,024 SAM walks,
       210 walks not sustained, 501 idles with upper-body movement, 191 late turns. The older
       `cpu-label-review-20261206/replay.py` imports the removed function and no longer runs.
   - **Open for the reviewer: 100STYLE's styles are lost from its captions (builder, night of 6 December).** 8.0a item 6
     says D2.1 keeps styled rows with the style in the caption. The closed style list names only a few of 100STYLE's 100
     styles: of its 810 takes in the reading queue, `taxonomy.detect_style` finds a listed style in 136 and gives 674
     `neutral`, although only 8 takes are 100STYLE's own `Neutral` style. So "arms raised above the head", "hands on
     hips" and the like would be captioned "A person walks forward." Training reads `caption_canonical` only
     (`forge_motion.manifest`); `caption_original` keeps the style but is not used. This affects the core walk, run,
     idle, strafe and backward cells. Nothing is changed; the reading is unaffected (it labels the action), and the
     window step re-runs on the CPU once ruled. Options:
     1. a short caption phrase per 100STYLE style (about 90 phrases from `Dataset_List.csv`'s descriptions), added to
        the caption;
     2. the style's name in the caption ("… in an aeroplane style"), with no new phrases but weaker text for the model;
     3. keep only 100STYLE's neutral and listed styles in D2.1 (136 + 8 takes).
     The builder recommends 1: it keeps the data and tells the model what it is seeing.
   - **The height check** (8.0a step 1) stays a report. None of the outliers is a units error: each source has one
     unit and human rest heights (1.0–1.6 m).
     - Over 1.25: arms overhead (AIST++ ballet jazz, SAM reactions, children jumping).
     - Under 0.8: crouched breakdance.
     - 1.8–4.7: Adult2Child's dead mocap, which the window rules drop.
   - **UniML3D hand check (rule 1.11), done.** The three objects in `rights_handcheck.json` match Sketchfab's own
     record: CC Attribution, and the same three authors. The file is marked `checked`/`matches`. UniML3D rows can
     leave `research` at the next window step.

*D2.1 sources (owner, 5 December: "get all the permissible ones").*

- Every ✅ Yes and ✅ Per item row of `docs/dataset-survey.md` whose "For" column includes T2 or T3:
  - CMU (all trials) and ACCAD (all sets);
  - **100STYLE** and SAM (HDM05 dropped, owner, 6 December: its host refuses all access, HTTP 403 even in a
    browser, and it adds little over CMU and ACCAD);
  - AIST++: the `keypoints3d` annotations only, fitted to a Forge rig by IK. The SMPL model files are
    non-commercial, and the videos and music are under other terms;
  - Adult2Child, the Environment-aware Motion Matching data and Edinburgh locomotion. Confirm each licence at
    its source first;
  - the Quaternius CC0 animated packs;
  - the UniML3D objaverse subset, per item.
- About 53 hours of human motion, roughly 95K two-second windows before Forge-rig copies. Nothing else enters
  D2.1. 8.1's list is superseded where it differs.

*D2.1 steps, in order:*

1. **Convert.** Re-convert all CMU and all ACCAD with the current package, and re-ground UniML3D (reviewer,
   5 December: v2's ACCAD takes carry the old body height, 1.29 m for a 1.76 m performer, and v2 grounded
   UniML3D at the 5th percentile of all joints, so its feet sit below the ground). Take `h` from
   4.6 for every rig. For non-humanoids, `standing_height` falls back to the rest's vertical extent; check it
   against the motion's p95 height (4.6) and report rigs outside 0.8–1.25.
2. **Gate (4.5 v2).** Humanoids run the 4.5 checks on every take, reference takes first. Every family also runs
   the general checks:
   - bone lengths constant within 1%;
   - no NaN;
   - no root jump over 0.25 h in a frame;
   - the lowest joint under −0.05 h in at most 5% of frames;
   - a flying window may leave the ground, but not go under it.
3. **Family from anatomy (rule 1.12).** Code assigns it from the rig, never from the action or caption:
   - two legs, two arms and a head: `humanoid`;
   - four legs: `quadruped`;
   - wings: `bird`; four legs and wings: `dragon`;
   - no limbs: `serpent`;
   - fins and no legs: `marine`;
   - six or more legs: `arthropod`, winged or not;
   - otherwise `other`.

   UniML3D's `category` is a hint, and a disagreement goes to the review queue with a `skeleton_overlay`. All
   CMU and ACCAD rows are `humanoid`.
4. **Action, by reading.** Do it in three steps, and report the agreement rate:
   - Code proposes `action_candidates` from keywords.
   - The data AI then reads every caption and trial description itself, about 1,100 takes in batches of 40. It
     writes `caption_ai = {action, secondary[], style, in_place, confidence}`, with `action` from the closed
     taxonomy (8.2).
   - Code accepts the AI's action if it agrees with a candidate, or if the action's measurement rule (8.3)
     passes. Otherwise the row goes to the review queue.
   - Rules for reading:
     - "dances … throwing its arms up" is `dance`;
     - "runs in place" is `run` with `in_place: true`;
     - "flaps its arms like a bird" is `gesture` with style `bird` on a `humanoid`;
     - "walks like a zombie" is `walk_forward` with style `zombie`.
5. **In place is measured.** `in_place` is true when the horizontal root range is at most 0.075 h. For D1.1
   compatibility, `walk_in_place` is `walk_forward` with `in_place: true`. Derived in-place copies (root XY
   removed) are allowed for `walk_forward`, `run` and `jog`, flagged `derived`.
6. **Style.** The style comes from a closed list:

   `neutral, sneaky, angry, sad, happy, tired, injured, old, drunk, proud, stiff, careful, exaggerated, zombie,
   robot, animal:<name>`

   It is `neutral` unless the text names one. Core D1.1 labels stay neutral (rule 1.10). D2.1 keeps styled rows,
   with the style in the caption.
7. **Captions, words only.**
   - The template is `"{Subject} {verb phrase}[ {style adverb}][ {speed}][ {direction}][ {turn}]."`
   - Subject by family: "A person", "A four-legged animal", "A bird", "A snake", "A fish", "A creature".
   - Speed: "slowly" or "quickly", by within-action tercile, and empty when normal.
   - Direction: "forward", "backward", "to the left" or "to the right".
   - Turn: "turning left" or "turning right", above 45°.
   - **No numbers and no parentheses.** For example: "A person walks sneakily forward, turning left."
   - Keep UniML3D's rich original caption as `caption_original`. Also store it with "An object" replaced by the
     family subject, as `caption_detailed`. Training can use both.
8. **`other` is not a label.** Rows the AI cannot place in the taxonomy are dropped and counted. Check the label
   table against CMU's trial index for every taxonomy action that ends with 0 rows (rule 1.14 applies to
   "jog = 0").
9. **Rights for UniML3D Objaverse.**
   - **32-hex ids** (Sketchfab UIDs; 280 objects in v2): resolve per object with
     `objaverse.load_annotations(uids)` (`pip install objaverse`, Objaverse 1.0). It fetches only the needed
     metadata shards. Record `license`, `name`, `user.username` and `viewerUrl`. First, check 3 uids by hand
     against their Sketchfab pages (rule 1.11).
   - **Buckets:** `cc0` and `by` are `commercial`, with an attribution of name, author and URL. `by-sa` is
     `research` until the owner decides whether share-alike reaches trained weights. `by-nc`, `by-nd`,
     `by-nc-sa`, `by-nc-nd` and anything else are `research`.
   - **24-hex ids** (199 objects): `research` until the id-to-`fileIdentifier` join is documented; do not
     guess it.
   - **Mixamo:** UniML3D renames bones (`000_Hips`…), so joint names cannot show a Mixamo origin. An object
     whose annotation name, tags or description mention Mixamo is excluded. The rest of the risk is why
     24-hex objects never become `commercial`.
10. **Splits.**
    - The group is the performer (CMU subject, ACCAD figure) or the object (UniML3D).
    - Val and test each hold at least 10% of groups or 3 groups, whichever is larger.
    - Every action with at least 3 groups has test rows.
    - Hold out whole rigs per non-humanoid family (8.4).
    - Report every action with no test rows.
11. **Stop at `ready_for_review`** with the verifier passing (rule 1.13), then the reviewer pass (6A). Report the
    v2 → v2.1 differences by source, family, action and split.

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

- Run directory: `train/t2-motion-data-v2.1/` (v2 is kept as the record; 8.0a).
- Prerequisite: D1.1 is at `ready_for_training`, and the shared curation package of 8.0a exists. Reuse its readers, canonicalisation and checks.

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

- The data AI reads the text itself. A keyword table may propose candidates, but it never replaces the reading.
  v2 did that, and `caption_ai` was empty on every row (8.0a, step 4).
- `other` is not a training label (8.0a, step 8).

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

## 8A. Coverage, gaps and what is "enough" (5 December)

**Units.**

- A *cell* is a (family, action) pair of the taxonomy (8.2).
- Counts are two-second training windows (60 frames at 30 fps), after deduplication and before Forge-rig copies.
- *Groups* are independent performers or rigs. Many windows from one performer teach one body and one style.

**Enough, per cell.** These are working targets, to revisit with M4's per-action exam results.

- **Tier A, core game actions** (enough: ≥ 1,000 windows, about 33 min, from ≥ 20 groups):
  - humanoid: idle, walk_forward, run, jog, walk_backward, strafe, turn, jump, attack_strike, attack_thrust, punch,
    kick, block, hit_react, die, fall, get_up, crouch;
  - per creature family: idle, walk, run (trot or gallop), turn, attack, hit_react, die;
  - for winged families also fly_flap, glide, take_off and land; for serpents, slither and strike.
  - Real share: humanoid ≥ 30% real. A creature cell may be all synthetic until real data exists.
- **Tier B, common** (≥ 300 windows from ≥ 10 groups):
  - sit, stand_up, lie, crawl, climb, swim, wave, gesture, pick_up, throw, dance, roar, eat, sleep and similar.
  - Real share: humanoid ≥ 20% real.
- **Tier C, open vocabulary:** anything else a prompt names.
  - It is not counted per cell. It is measured by D5's open-prompt exam: 100 held-out prompts, ≥ 60% judged
    right by the owner.
  - It comes from compositions and edits of A and B (11A, edit mode).
- **Whole model:**
  - ≥ 30K train windows before a 120M T2.
  - ≥ 100K before 300M, and only once D6 has passed its with-and-without test.

**Where we stand, as an estimate before D2.1 measures it.**

- The figures come from the dataset survey, plus D2 v2's keyword-labelled counts. D2 v2 capped each action at
  120 windows, and its CMU used the bug-era reader, so the figures are indicative only.
- In D2 v2, non-humanoid actions had at most 32 windows each, weapon attacks 12, block 0, and die and hit_react 0.

| Cells | Real permissive data | Sources | Fill with |
| --- | --- | --- | --- |
| Humanoid walk, run, jog, backward, strafe, turn | plenty (well over the target) | CMU, ACCAD, 100STYLE, HDM05, SAM | nothing more |
| Humanoid idle, jump, punch, kick, pick_up, throw, wave, gesture, sit, stand_up | some to thin | CMU, ACCAD, HDM05, SAM, 100STYLE | own capture, D6 edit mode |
| Humanoid weapon attacks, block, hit_react, die | none to thin | a few CMU takes | **own capture first**, D6 |
| Humanoid fall, get_up, crouch, lie, crawl, climb | thin | CMU, HDM05 | D6, own capture |
| Humanoid swim | none | — | D6 (in-place swim cycles) |
| Humanoid dance | about 5 h | AIST++ keypoints, CMU | enough for tier B |
| Quadruped (all tier A cells) | thin: a few rigs | Quaternius CC0, Objaverse per item | **D6** |
| Bird, dragon (flight cells and ground cells) | none to thin | Quaternius, Objaverse per item | **D6** |
| Serpent, arthropod, marine | none to thin | Objaverse per item | **D6** |
| Open prompts (tier C) | — | compositions of the above | D6 edit mode; T2 itself in M5 |

**The first output of D2.1 measures this table.**

- D2.1 writes `coverage.json` and a heatmap on its board: windows and groups per cell, by source, real against
  synthetic, against the tier targets.
- The reviewer turns every cell under target into a line of the D6 work list.

**Filling order for a gap:**

1. another ✅ real source from the survey;
2. our own capture (humans: an inertial suit or video), which is fully ours;
3. D6 synthetic;
4. accept the gap and record it.

## 9. D3: T3 critic data (after D2.1; not needed for M2)

**Goal.** Clean windows, damaged copies whose damage is labelled frame by frame, and preference pairs, so T3 learns
what broken motion looks like.

- **When (reviewer, 5 December).**
  - M2, the locomotion critic, does not wait for D3: its recipe damages D1.1's windows inside its own cache.
  - D3 is the broad critic set for T3 v2 and M5. It starts after D2.1, so its parents span all actions and
    families.
  - Do not build it on D1 or D2 v2: both have the CMU reader bug.
- Run directory: `train/t3-critic-data-v1/`.
- Every row comes from a parent window in D1.1 or D2.1 and keeps that window's split. A damaged copy never crosses a
  split.

**9.1 Positives.** Accepted windows from the source dataset, by reference: `parent_row_id`, not copies.

**9.2 Skeleton-level negatives.**

- Use `learn.corruptions.corrupt(clip, spec, kind, rng)` for `jitter`, `limit_violation`, `crushed_amplitude`,
  `time_reversal`, `frozen_limb`, `foot_skate` and `pop`.
- Make 3 per parent window, with a recorded seed and severity.
- Store the damaged window (contract 5.2), `bad_frames` (T,), `bad_joints` (J,), `kind`, `severity` and `note`.
- **Severities are in `h` (4.6),** so a jitter of 0.01 h means the same on every rig.
- **`time_reversal` is not a defect on its own.** A reversed walk is a plausible backward walk, and D2.1 teaches
  `walk_backward` as valid. Apply it only to actions whose reverse is implausible: `jump` (landing before take-off),
  `fall`, `get_up`, `sit`, `stand_up`, `throw` and the strikes. Do not apply it to locomotion, idle, turns or
  loops. For those, a reversed clip is a **text-mismatch** negative: the same motion with the opposite caption
  ("walks forward" against a backward walk), stored as `kind: text_mismatch` for the alignment head.
- **Reference check first (rule 1.11).** Damage the reference walk at the lowest severity of each kind and look
  at the `pair_strip`. If the damage is not visible, the minimum is too low. Fix it before generating more.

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
- **Only motion-quality decisions count.** A board card can be rejected for a wrong label, a style or a licence,
  and none of these says the motion is bad. Boards from D2.1 on therefore add a reason to "Not useful":
  `bad_motion`, `wrong_label`, `style` or `other`. Only `bad_motion` becomes a preference row or a hard negative.
  Earlier boards have no reasons, so their decisions are not used.
- Rows the AI rated low and the owner rejected as `bad_motion` become hard negatives.

**9.6 Board and finish.**

- The board has one pseudo-source per corruption kind.
- `verify_dataset.py` also checks that every damaged row's parent is in the same split.
- Stop at `ready_for_owner_review`, then `ready_for_training`.

**9.7 Built (10 December): D3 v1, `ready_for_training`.** `train/t3-critic-data-v1/` (`manifest.jsonl`, `census.json`,
`thresholds.json`, `verify.json`, `hard_negatives.jsonl`, `qa/`). The owner delegated the board to the reviewer
(9 December).

- **Parents (reviewer ruling).** The reviewed M4 selection (`train/releases/t2-any`, 25,302 windows over nine families),
  not D1.1 and D2.1 alone: the critic must judge every family T2 makes. Positives are the parents by reference.
- **Negatives.** 71,357 copies, three kinds per parent, in the parent's split and group: jitter 12,014, limit
  violation 11,484, foot skate 11,868, crushed amplitude 10,557, pop 9,337, frozen limb 7,843, text mismatch 5,909,
  time reversal 2,345. Time reversal is damage only where the reverse is implausible (jumps, falls, strikes, throws,
  take-off, landing); a reversed walk is a text-mismatch negative with the opposite caption. Foot skate needs feet and
  ground; crushed amplitude needs an action that moves.
- **Calibration (shared code, with tests).** Severity is the worst joint shift in any frame, in body heights
  (`corruptions.severity_h`): an average over all joints hid a pop on one limb. Skate drift scales with the rig (at least
  0.45 h/s, above the board's 0.4 h/s slide rule), the jitter floor rose to 0.06 rad, and pops and twists go on joints
  that carry at least 0.1 h of body (`corruptions.visible_joints`).
- **Visual QA (9.4).** 24 strips per kind, centred on the damaged frames. By eye, pops, frozen limbs and twists under
  about 0.12 h cannot be seen, so floors of 0.15 h (pop, frozen limb, limit violation) and 0.10 h (jitter) removed
  8,381 copies (`thresholds.json`). Jitter and skate are motion over time: their stills differ less than their speeds.
- **Hard negatives (9.5).** 15 board rows rejected as `bad_motion` (slides, snaps), by reference. Rejections for a label,
  a style or a licence are not used.
- **Open.** Mesh-level negatives need motion on D4's meshes; the T3 v2 recipe reads this set.

## 10. D4: T1 anatomy data (independent of D1–D3; start when the owner says)

**Goal.** Point-cloud records with parts, behaviour classes, named joints, parents and skin weights. They include
fused statues where a prop and a cape are welded into the body, which is the case T1 failed on 3 December: it
called the whole warrior statue rigid.

- Run directory: `train/t1-anatomy-data-v1/`.

**10.0 Reviewer notes (5 December), applied below.**

- **State.**
  - Convert Source A afresh with the current converter (rule 1.1 joint-name check); earlier conversions are
    retired.
  - T1 needs Source B, fused props and capes, more than more of Source A.
- **Who writes the code.** `learn/fused_props.py` (10.2) is new shared code, so a builder writes it with tests
  (`AGENTS.md`, "Who Does What"). The data worker runs it and does the QA. It does not write it.
- **RAM.** The machine has 62 GB, and about 30 GB is free while the Strata server runs. Convert a file only
  when free RAM is at least 3 times its size. That rules out `articulation_xlv2_train.npz` (31 GB) unless the
  converter streams; stop and report rather than trying. `diverse_pose_train` (7.2 GB) fits.
- **Prop leakage.** 22 weapons from one pack, split only by character, put the same blade shapes in train and
  test. T1 would learn those meshes, not "a rigid thing held in a hand". 10.2 and 10.4 now hold out weapons and
  add procedural props.
- **Joints inside the body.** The 1 December warrior rig failed because its joints sat outside the mesh. Every
  record is checked for it (10.3).

**10.2 built (5 December).** `learn/fused_props.py` and `tests/test_learn_fused_props.py`.

- **Checked on a real Articulation-XL character with Blender.** The weapon and the cape weld into the body's
  main piece, every joint sits inside the body (0.98–1.0), and the labels land where they should.
- **The data worker runs:**
  `python -m text2model_forge.learn.fused_props --axl <file.npz> --meta <meta csv> --props <obj folder> [--grips grips.json] --splits <D4 splits.json> --out <run>/records_b --blender <blender.exe>`.
  `--limit N` makes a smoke run.
- **Builder choices for the reviewer to confirm:**
  - prop length 0.3–1.2 of the **body height**, not the forearm (forearm lengths would make every prop a
    dagger);
  - the grip a palm's width (0.03 h) past the wrist joint;
  - blades, shafts and capes at least two remesh voxels thick (0.016 h);
  - the cape's top on the back surface, measured below the neck, so it welds;
  - labels moved onto the statue from a dense surface sample, every 0.004 h, not from vertices. Low-poly props
    have no vertices along their shafts, so vertex transfer labelled a hammer's shaft as the arm.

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
- **Excluded:** every row whose `fileIdentifier` or joint names contain `mixamo` (any case; the converter
  enforces it), and every row resolving to the excluded bucket.
- **Conversion:** `learn.anatomy_data.convert_articulation_xl(npz_path, out_dir)` writes per-asset records: points,
  normals, part, behaviour, joints, parents, joint vocabulary indices, skin weights and `uuid`. The converter writes
  a constant licence string, so the manifest row carries the real per-asset licence.
- **Cross-file duplicates:** keep a `uuid` only once across files. A diverse-pose variant of the same `uuid` shares
  its group.

**10.2 Source B: synthetic fused props.** New code, written by a builder with tests (10.0):
`src/text2model_forge/learn/fused_props.py`. The data worker runs it.

- **Prop variety and holdout (reviewer, 5 December).**
  - **Hold out weapons.** Before generating anything, hold out 5 of the 22 weapons, chosen at random with seed
    1729 and recorded in `splits.json` under `held_out_props`. Use them only in val and test variants. Train
    variants never use them.
  - **Procedural props.** 30% of variants use a first-party procedural prop instead:
    - a blade, a shaft with a head, or a shield disc;
    - built from primitives, with random length 0.3–1.2 of the forearm length and random thickness;
    - registered as source `forge-procedural-props`, first-party and commercial.

    This teaches "a rigid object held in a hand" rather than 22 specific meshes. The warrior's sword is in
    neither set.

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

- **Reference first (rule 1.11).** Before converting a whole file, render 3 records you know are good: the first
  three humanoids of the test split, with labels and skeleton. Check them by eye.
- **Joints inside the body,** in code, on every record. At least 90% of joints must lie inside the body, judged
  from the point cloud: a joint is inside when points surround it on at least 5 of 6 axis directions within
  0.15 h. A record that fails goes to `rejections.jsonl` as `joints_outside`. The 1 December warrior rig failed
  exactly this way, because the sword and cape widened its bounding box.

**10.4 Splits.**

- About 80/10/10 by group: `uuid` for Source A, the character for Source B.
- **Source B val and test use only held-out characters with held-out or procedural props** (10.2). Train never
  sees a held-out weapon.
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

**10.6 Built (10 December): D4 v1.2, `ready_for_training`.** 5,347 records in `train/t1-anatomy-data-v1/`
(`manifest.jsonl`, `splits.json`, `verify.json` passes, `ATTRIBUTION.md`, `status.json`). The owner delegated the board
to the reviewer (9 December); the evidence sheets are listed in `status.json`.

| Source | Records (train / val / test) | Made from |
| --- | --- | --- |
| A, rigged meshes | 2,169 (1,608 / 218 / 343) | Articulation-XL 2.0 Sketchfab items, CC BY 4.0 (one CC0) per object |
| B, fused statues | 3,146 (2,382 / 358 / 406) | 369 Source A characters × 10, with 22 CC0 weapons or procedural props; 1,572 with a cape |
| C, Mesh2Motion | 32 (29 / 1 / 2) | reviewed 8 December |

- **Rights (reviewer ruling).** Only the 6,622 Sketchfab items are considered: 5,937 are CC BY or CC0 per object
  (`objaverse_rights`), 304 are non-commercial or share-alike and 381 mention Mixamo. The 42,015 GitHub-sourced items
  are excluded: a repository's licence does not cover the game assets committed in it, which are often Mixamo or Asset
  Store characters. Of the cleared items, 2,452 have Mixamo rigs and are refused (rule 1.1). A scan of the bone
  names then found 138 more with Mixamo's naming and the prefix stripped (`Hips_01`, `LeftHandThumb4_017`); they
  are refused too (v1.1, `mixamo_like.json`), and rule 1.1 now reads stripped names everywhere it reads bone
  names (`articulation.skeletons.mixamo_skeleton`). No statue was built from one.
- **Two reader faults fixed, with regression tests.**
  - Articulation-XL's `pc_w_norm` is twice the vertex coordinates. Read as given, every skeleton sat at half size
    inside its points and each point took its labels from the wrong vertex. 79% of records failed the joints-inside
    check; after the fix, 31%. The converter now samples the mesh itself. Every earlier T1 record built from
    Articulation-XL had this fault, including those of the retired T1 runs.
  - The 31 GB train file is read in bounded memory (`iter_articulation_xl(stream=True)`, about 2 GB).
- **Props.** 22 weapons: Quaternius Low Poly Medieval Weapons (8, CC0, OpenGameArt) and the KayKit Adventurers pack's
  weapons and shields (14, CC0; colour variants dropped). The OpenGameArt pack has 8 weapons, not 22. Grips are set
  by weapon type and checked by eye (`props/grips.json`, `props/zoom2.png`). Held out for val and test (seed 1729):
  KayKit two-handed axe and wand, Quaternius club, double axe and simple axe.
- **Builder choices confirmed, two changed (reviewer).**
  - Prop length by kind (`fused_props.SIZE_H`): one 0.3–1.2 h range made daggers longer than the character and a
    shield three-quarters of the statue.
  - 70% of statues hold the prop 60–90° from the forearm, 30% within 30°. Every prop used to continue the forearm's
    line, which a held sword does not.
- **Splits.** By uuid, 80/10/10 by `crc32`. Test also holds out every label with "vehicle" or "electronic device"
  and every non-anthropomorphic mythical animal. A statue shares its character's split.
- **Rejections.** Source A: 1,035 `joints_outside`. By eye most are real (bones outside the mesh, tails and wings
  past their surface), but some thin-limbed humanoids fail on sparse points (`qa_a_rejected.png`). Source B: 466
  `joints_outside` (thin fingers lost in the weld) and one statue whose dagger vanished in the weld.
- **More characters for statues (v1.2).** Placement reads names with an export suffix (`upper_arm_L_5`,
  `bip_hand_L_Armature`) and Rigify's numbered spine, and takes the head's parent when a rig has no neck
  (`fused_props.placement_name`): 92 more characters, 842 more statues (`records_b_extra/`). Record labels keep
  `joint_vocab_index`, so a statue's labels still match its character's Source A record.
- **Open.** A denser joints-inside check; 477 statue candidates still lack named thighs or arms (partial rigs,
  creatures, names in other languages); D4 v2 only with an asset-level licence check for GitHub items.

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
  comparison, never for training. Running UniMate is model inference, so the builder or the training step adds the baseline. The data worker does not.
- **Output:**
  - `exam_set.json` (rig files with hashes, prompts, seeds);
  - the rig files themselves;
  - an `excluded_hashes` list that every `verify_dataset.py` imports.
- **`exam_set.json` format** (the baseline tool reads exactly this):

  ```json
  {"version": "exam-set-v1", "seeds": [1, 2, 3],
   "rigs": [{"id": "warrior", "family": "humanoid", "file": "rigs/warrior.json", "sha256": "<file hash>"}],
   "prompts": {"humanoid": {"walk_forward": "A person walks forward.", "walk_in_place": "A person walks in place.",
                            "idle": "A person stands still."}},
   "excluded_hashes": ["<every rig file and baseline clip hash>"]}
  ```

  - Rig files are `ArticulationSpec` JSON.
  - A rig whose hash does not match its file is refused.
- **Baseline (builder or training step, built 5 December):**
  - The command is
    `python -m forge_motion.baseline --exam-set C:/Users/oneye/t2mf-native/train/exam-set-v1 [--device cpu]`.
  - It writes `baseline-unimate/baseline.json` with each clip's exam measurements and pass result, and each
    clip's hash.
  - On the CPU, one rig, action and seed takes about 3 minutes. The humanoid set (about 5 rigs × 3 actions ×
    3 seeds) takes about 2.5 hours, and it resumes where it stopped.
  - After a run, add its clip hashes to `excluded_hashes`.
- **Open-prompt exam (tier C of 8A, added 5 December).**
  - 100 held-out prompts, beyond the canonical actions: compositions, styles, creatures doing specific things.
    The owner writes or approves them, and no dataset caption may match one.
  - Seeds 1–3, on the exam rigs of each prompt's family.
  - Judged by the owner on a blind board, with the D6 visual judge as a second opinion whose agreement is tracked.

## 11A. D6: synthetic motion by generate and judge (5 December)

**Goal.** Fill the 8A cells that real permissive data cannot:

- creatures of every family;
- the game actions mocap lacks (weapon attacks, hit reactions, deaths, swimming);
- compositions for open prompts.

**How.**

1. A local language model writes the motion as numbers, through a short **motion program**.
2. Code turns the program into a clip on a rig.
3. Code checks the clip, and a local vision model looks at it.
4. Their feedback goes back to the writer, until the clip passes or the budget runs out.
5. Accepted clips enter D6 with their full lineage.

**Owner's decision (5 December).** This loop calls locally deployed models, the LocalDeploy-served model or
models, through an OpenAI-compatible endpoint, as generator and judge. It is the one exception to "the data AI
never calls another local model" (section 1, *Who does the work*). The Forge's runtime 9B judge is not part of
it.

**Why a program, not raw frames.**

- A language model cannot reliably write thousands of joint rotations, but it does well with structured numbers:
  timing, phases, angles, targets.
- A program is short, readable and editable, so the judge's feedback can say "lift the front legs higher in
  frames 10–20", and the next program does that.
- Code guarantees what language models get wrong: smooth interpolation, feet that stay planted, joint limits, and
  the physics of tails, ears, wings and cloth.

**Roles.** The data worker runs the loop; the models are tools inside it.

| Role | Who | Sees | Writes |
| --- | --- | --- | --- |
| Brief sampler | code | the 8A gap list, the taxonomy, and lists of styles, speeds and body proportions | a brief: family, rig, action, style, speed, duration, loop or not |
| Generator | a local language model | the brief, the rig's joints with limits, the program schema, three example programs and, on retries, the judges' feedback | a motion program |
| Synthesizer | code: `articulation` gait engine, keyframes, IK, physics, director operations | the program | a clip on the rig, and a list of what it clamped |
| Code judge | code | the clip | measurements (below), and T3's score once M2 passes |
| Visual judge | a local vision model, in a separate call, and never the generator's model. It never sees the program, the generator's reasoning or the brief's text | the family, a contact sheet (side, front and top views; 8 frames; limbs coloured by side), the code judge's numbers, and a forced choice: the brief's action among three actions the sheet can tell apart, plus "none of these" | the letter it picks, `broken` yes or no, a score 1–5 and typed issues: part, frames, problem, suggested change. Code decides the pass |
| Repair | the generator, in a fresh context | the issues and numbers | a revised program |
| Owner | the board | 24 samples per cell | Useful, or Not useful with a reason |

**The motion program (schema v1).** Distances are in body heights, angles in degrees, times in seconds.

```json
{
  "brief": "a fox trots forward, tail swaying",
  "rig": "template:quadruped:L2",
  "fps": 30, "duration_s": 2.0, "loop": true,
  "root": {"path": "line", "speed_h_s": 0.9, "turn_deg": 0, "bob_h": 0.01},
  "gait": {"pattern": "trot", "cycle_s": 0.5, "duty": 0.45, "stride_h": 0.3, "lift_h": 0.06},
  "layers": [
    {"joints": "tail_*", "curve": "sine", "axis": "yaw", "amp_deg": 20, "period_s": 0.5, "lag_per_joint": 0.08},
    {"joints": ["head"], "curve": "keys", "axis": "pitch", "keys": [[0.0, -4], [0.25, 3], [0.5, -4]]}
  ],
  "poses": [{"t": 0.0, "pose": "neutral"}],
  "targets": [],
  "physics": {"secondary": ["ears", "tail_end"]}
}
```

- **`gait`:** a phase-based pattern from a table per family:
  - quadrupeds: walk, trot, pace, canter, gallop, bound;
  - bipeds: walk, run, hop;
  - hexapods: tripod;
  - wings: flap cycles;
  - serpents: lateral wave.

  The model picks a pattern and a few numbers, and the engine places the feet and solves the legs by IK.
- **`layers`:** additive rotation curves (sine, keys with ease or cubic, or seeded noise), on named joints or
  wildcards.
- **`poses`:** a named pose library per family ("guard", "wind_up_overhead", "wings_spread", "coiled"), blended
  over time. Anticipation, action and follow-through become three timed poses.
- **`targets`:** goals for an effector, solved by IK, for example "hand_r reaches (0.3, −0.2, 1.1) in body space
  at t = 0.4".
- **Edit mode:** `{"base": "<accepted real clip id>", "edits": [...]}`. The edits are typed: retime, speed,
  mirror, add a layer, splice the upper body of one clip onto the lower body of another, or chain clips with a
  transition. This is how real permissive clips become new compositions for open prompts, so prefer it wherever
  a real base clip is close.
- The synthesizer clamps values to joint limits and reports every clamp. A program that needs many clamps is
  rejected.

**Code judge** (every check must pass):

- no glitches;
- foot slide and penetration within the family's 7.5-style limits;
- joint limits held;
- jerk at or below the p95 of real clips for the action, or of D6's accepted clips where no real ones exist;
- the action predicate passes where one exists: gait, flight, strike, still, loop;
- the clip is not a near-duplicate of an accepted one (feature cosine under 0.98), so the set stays varied.

**Acceptance.**

- The code judge passes.
- The visual judge passes twice: in two independent looks, with a different view layout or a second judge
  model. A look passes when the judge picks the brief's action, marks nothing broken and scores it 3 or more.
- At most 4 repair rounds, keeping the best attempt. Otherwise the clip is rejected, with its last issues
  recorded.

**The judge earns trust before scale.**

- **Pilot:** two cells, quadruped trot and humanoid sword attack. Shuffle 50 accepted and 50 rejected clips per
  cell into an owner board.
- **Bar:** the visual judge must agree with the owner on ≥ 85% of cards, and accept ≤ 10% of the clips the owner
  calls "not useful". Otherwise fix the rubric, the views or the model, and run the pilot again.
- **Each new family:** check agreement again on 24 cards before generating at scale.

**Caps, lineage and licences.**

- **Lineage.** Every row carries `lineage.synthetic`:
  - `kind: "llm-program"` or `"llm-edit"`;
  - `program_sha256`;
  - the generator and judge models, with their versions;
  - `rounds` and the scores.
- **Labels.** They come from the brief, and the judge confirms them by picking the brief's action blind.
- **Training share.**
  - In humanoid tier A and B cells, at most 50% of a cell's train windows may be synthetic.
  - A creature cell may be fully synthetic until real data exists.
  - D6 has its own val and test splits, by program seed and rig. It never enters D5 or the test split of a real
    dataset.
- **Model licences.** The generator and judge models must allow their outputs to be used as training data.
  Qwen's Apache-2.0 models do; some other licences forbid training other models on outputs, so check before
  swapping a model. Record the models in `ATTRIBUTION.md`.

**Does it help?** That is the only test that counts.

- M4 is trained twice, with D6 and without, on the same exam.
- D6 stays only if it wins on the cells it targets (the owner prefers it in ≥ 60% of blind pairs on those prompts)
  and does not lose on the others.
- Real held-out clips are the reference wherever they exist.

**Later, T2 becomes the generator (M5).** Once T2 exists, it writes clips for the gap prompts. The code judge, T3
and the visual judge rank them. The ranked pairs become DPO and GRPO data, and the best clips become new D6 rows.

**Build order (builder): all built 5 December**, in `src/text2model_forge/learn/synth/`, tests in
`tests/test_synth.py`:

1. the schema and its validator: `program.py` (`schema_text()` is what the generator reads);
2. the synthesizer: `engine.py`, with a gait engine for every family, layers, the pose library (`poses.py`),
   targets, planted feet, secondary motion, joint-limit clamps and edit mode; test rigs per family in `rigs.py`;
3. the code judge (`judge.py`; 189 of 200 real D1.1 clips pass it) and the contact-sheet renderer (`render.py`);
4. the loop runner (`loop.py`, `llm.py`, `briefs.py`): budgets, keep-best, lineage and resume, with generator and
   judge as local OpenAI-compatible endpoints;
5. the board, with the owner's reasons (`learn/curation/board.py`);
6. the judge check (`calibrate.py`), added after the first live runs (below).

Commands, from the repo with its virtual environment:

```text
python -m text2model_forge.learn.synth examples  --out <dir>    # the worked examples, no models
python -m text2model_forge.learn.synth calibrate --out <dir>    # check the judge first; exits 1 if unfit
python -m text2model_forge.learn.synth pilot     --out <dir>    # quadruped trot + humanoid sword strike, 50 each
python -m text2model_forge.learn.synth run       --out <dir> --cells quadruped:gallop,bird:fly_flap --per-cell 50
python -m text2model_forge.learn.synth board     --out <dir>    # the owner's blind board
```

Defaults: `--generator kilo_qwen36_35b`, `--judge kilo_qwen38_27b`, `--rounds 4`, LocalDeploy at
`http://127.0.0.1:8000/v1`. A run resumes where it stopped.

**What the first live runs found (5 December).**

1. **A judge that reads the brief agrees with it.** qwen3-vl 8B, told the brief, failed every clip when asked to
   be strict ("no sword visible", "robotic"), and passed every clip, wrong ones included, when asked
   yes-or-no "does it match?". A fox trot captioned "a fox lies down and sleeps" passed. So the judge now picks
   blind from four actions and "none of these", and code decides.
2. **The 8B is too weak a judge even blind:** 13 of 20 looks agreed with the truth; it read a sword strike as a
   collapse and a bite as sniffing. **qwen3.8 27B** agreed on 26 of 28 looks, rejected all 12 bad ones, and took
   about 9 s per look. It is the default judge. Its two misses were "none of these" on good clips, which is the
   safe direction.
3. **The contact sheet must follow the body, and show fast motion.** With every panel spanning the whole path,
   a trotting wolf was a few pixels tall. The side and front views now follow the body, with ground ticks for
   travel, and the top view marks the start. A 0.2 s strike or lunge falls between the 8 sampled frames, so
   faint trails show where the hands, feet, head and tail tips moved since the previous panel. With the trails,
   and the judge at temperature 0 so its verdicts repeat, `calibrate` went from 23/28 (unfit) to 25/28.
   The wolf bite still reads as "sniffs" in stills; bites need the owner board's look.
4. **The generator and the judge share the GPU.** LocalDeploy loads one and unloads the other, and the loop
   retries after a 503. The 35B generator needs 20.6 GB free. If other programs hold the GPU (a browser and a
   game held 10 GB that day), close them, or pass `--generator kilo_qwen36_27b`. The loop stops with the server's
   reason and resumes on the next run.
5. **The full loop works.** In the live smoke (generator qwen3.6 27B, judge qwen3.8 27B), both pilot briefs, "a
   wolf trots forward" and "a person swings a weapon down in a strike, proudly", were accepted in round 1. The
   reviewer checked both sheets, and both read as their brief. Watch two things in the pilot: the generator's
   programs stay close to the worked examples (variety), and the strike holds its final guard for half the clip.
6. **The pilot (`train/d6-pilot-v1/REPORT.md`).** Trot: 51 of 65 briefs accepted, 2.1 rounds on average.
   Strike: 64 of 65, 1.7 rounds. One accepted clip a minute.
   - **The visual judge rejected none of its 230 looks.** The code judge did every rejection. The top causes
     were near-duplicates (55 rounds), spin glitches (32: back legs turning 60 to 80° in one frame on fast
     trots), joints past their limits (18), jerky motion (12) and comma-joined joint names (8).
   - **The reviewer opened 20 clips and agreed with the loop on all 20.**
   - **Builder fixes after the pilot:**
     - in-place actions other than gaits and flight now keep the foot-slide check;
     - a new limit, `in_place_travel_h` = 1.0 h, applies to in-place actions (a strike had glided 1.2 h and
       another charged 2.7 h). It rejects 5 of the 64 accepted strikes;
     - glitch messages name the joint and its angle;
     - comma-joined joint strings get the list to write.
   - **Variety is thin.** Accepted clips sit just under the 0.98 duplicate limit. The strikes reuse one
     pose-library core, and the quadruped species share one set of proportions. Next for the builder: give each
     brief a concrete variation (cycle, stride, head carriage, striking arm) and widen the proportions.
   - **The final guard was not a problem:** 1 strike of 64 holds still for half the clip or more.
   - **Style words rarely show.** "Proudly" is visible; "tiredly" and "sneakily" mostly change pace.
7. **The variety fix (builder, after the pilot).**
   - **Rigs are shaped per subject** (`rigs.SUBJECT_BODY`): a deer has long legs and neck, a bear a long, wide
     body and almost no tail, a fox short legs and a long tail. Body length over height now ranges 0.43–0.90
     across the quadruped subjects. A brief with no listed subject, and every D5 exam rig, is built as before.
   - **Each brief carries a seeded variation** (`briefs.variation`) that the generator must follow, naming
     program fields:
     - gaits get a speed (from the slow or fast third when the style says so), a cycle, a step height, and a
       head and tail carriage;
     - strikes get a wind-up length, feet planted or one short step, a lean or twist, and an ending.

     The draws come after the rig seed, so the pilot's briefs keep their ids, texts and rigs.
   - The duplicate limit is unchanged. Run pilot v2 after the owner's board, and compare the accepted cosines
     with the pilot's (median 0.95 and 0.96).
8. **The owner's first look at the pilot board (5 December).**
   - The owner found it repetitive: one body per family, and a one-handed downward strike as the only humanoid
     action. That was the pilot's scope (two cells), and the repetition confirms item 7.
   - **Gaps the owner named, to build before the full run:**
     - archery: a new action (draw, aim and release a bow) in the taxonomy (reviewer) and in the briefs (builder);
     - a hands knob for weapon actions: one-handed or two-handed (builder, in `briefs.STRIKE`);
     - humanoid subjects shaped like quadrupeds already are (a child, a woman and a large man), in
       `rigs.SUBJECT_BODY` (builder).
   - **The board ask is cut to the first 40 cards** (the order is random, so they include rejected clips). The 11A
     bar is unchanged. The owner judges each clip on its own text and ignores body shape and repetition.
   - **Result (owner marked 33 cards; `d6-pilot-v1/review/REVIEWER.md`):** the judge fails the bar: 71% agreement
     (85% needed), and it accepted 4 of the owner's "not useful" clips out of 24 decided (17%; at most 10% allowed).
     All four carry a style the judge never checked (three "sneakily" strikes, one "angrily" trot).
9. **Builder round after the board (5 December, built; tests in `tests/test_synth.py`).**
   - **The style question.** The brief now carries its `style`. The visual judge picks the style blind from three
     looks, one of each kind (`briefs.style_choices`): slow (slowly, tiredly, cautiously, sneakily), fast (quickly,
     angrily) and bright (proudly, happily). The last option is "none of these". A miss fails the look, as a wrong
     action does, and the generator is told which style the judge read. `calibrate` adds six styled-walk cases
     (`STYLE_CASES`) and reports them on their own (`result["style"]`).
   - **Style cues for the generator** (`STYLE_PROGRAM`): each style names program fields, for example sneakily:
     `root.height_h` -0.05 to -0.12, slow, head low.
   - **Styles fit the action** (`STYLE_FIT`): gaits drop "angrily"; run and gallop also drop "sneakily"; strikes and
     archery drop "sneakily" and "happily"; flights keep slowly, quickly and tiredly; falls keep slowly and quickly.
     A drawn style that does not fit is redrawn from the fitting ones (a seeded stream of its own). A brief whose
     style fits keeps its pilot id, text and rig seed.
   - **Grip.** `attack_strike` and `attack_thrust` draw one-handed or two-handed. Two-handed says so in the text
     ("swings a two-handed weapon down in a strike") and has its own poses: `wind_up_overhead_2h`, `strike_down_2h`
     and `thrust_2h`, with the hands 0.05–0.09 h apart (0.7 h one-handed). A two-handed worked example is added.
   - **Archery.** A new D6 action, `shoot_bow` ("draws a bow, aims and shoots"): in place; poses `bow_draw` (side-on,
     the bow arm 0.44 h forward at shoulder height, the draw hand at the face) and `bow_release` (the draw hand moves
     back); knobs for draw speed, aim hold, aim height and follow-through; a worked example that passes the code
     judge.
   - **The generator sees the most relevant examples first** (`briefs.examples_for`: the most words shared with the
     brief).
   - **Human bodies per subject** (`rigs.HUMAN_BODY`): child (0.65 size, short legs, large head), woman (narrower
     shoulders, wider hips), knight and warrior (broad), soldier, old man, robot (broad, blocky). Each walks and
     strikes within limits.
   - **Hind hock (the trots the code rejected but the owner liked).** Close-ups, with a summary of all 65 pilot
     trots, are in `d6-pilot-v1/review/hock/`. *(The builder concluded below that the limit is right; the reviewer
     found it is not: item 10.)* Neither the motion nor the limit is wrong; the engine is:
     - The gait's leg solver plants the hock and holds the hind cannon bone at its standing angle
       (`two_bone_ik(..., keep_effector_orientation=True)`).
     - Whenever the leg folds, that forces the hock to bend backwards. All 65 trots ask for this, 15–33° past the
       limit in about a quarter of their frames. The clamp hides it, so the clips look right.
     - Crouched trots ask for 69–122°, past the 30° `clamp_deg` limit, so they are rejected: the three "sneakily"
       trots in the owner's sample (c0003, c0011, c0020).
     - The generator cannot repair this, because the solver, not the program, sets the hock.
   - **For the reviewer to rule (builder's proposals):**
     1. `STYLE_FIT` and `STYLE_LOOK`, as listed above.
     2. **The hind-leg solve.** A pantograph leg: hock flexion follows stifle flexion, so leg length depends on one
        flexion angle. Bisect that angle for the hip-to-paw distance, then aim the leg from the hip, as two-bone IK
        does. This is the anatomy of quadruped hind legs (the reciprocal apparatus). The stopgap is to leave clamps on
        joints the gait solver sets out of `within_limits`, since the clamped result is what the owner approved.
        Until one of these lands, "sneakily" trots will keep failing; pilot v2 can drop "sneakily" from quadruped
        gaits instead.
     3. Whether a judge whose style score is below the bar (`result["style"]["fit"]`) stops the loop, or the loop runs
        without the style question.
     4. `shoot_bow` in the D2.1 taxonomy (`curation/taxonomy.py`), so captions with bows and archers map to it.
10. **Reviewer rulings (5 December, after item 9).** Evidence: `d6-pilot-v1/review/hock/reviewer_*`.
   - **Finding: the leg hinges of the quadruped, dragon and bird templates bend the wrong way**
     (`articulation/skeletons.py`).
     - Affected hinges: `back_calf` (stifle), `back_foot` (hock) and `front_lower_leg` (elbow) for quadrupeds and
       dragons; `calf` (knee) and `foot` (intertarsal joint) for birds.
     - Each one allows only 10° of its natural flexion, and up to 140° of bending the other way. A side-view render
       of each hinge at ±60° shows it (`reviewer_quadruped_hinges.png`, `reviewer_bird_hinges.png`).
     - The stifle bends like a human knee (the hock moves back and up), and the hock folds the paw forward. The
       template has both reversed, probably from the belief that "a dog's knee bends backwards" (the backward-bending
       joint is the hock).
     - Consequences:
       - in every pilot trot, the stifle sits at its 10° flexion limit for half the frames, and the hock asks for
         more flexion than it is allowed (item 9);
       - the quadruped crouch, sit and pounce poses end with the hind paws in the air, because the planting IK
         cannot flex the legs;
       - the product's two-bone IK (`articulation/ik.py` tries both bend directions within the limits) and its
         joint-limit metric (`metrics.joint_limit_signal`) read the same ranges. Where the product solves one of
         these legs with IK and needs more than 10° of flexion, it bends the joint the wrong way.
     - It is not the cause of the owner's misses: in the accepted v1 trots the hind toe never slides and moves at
       most 0.03 h while the hock is planted.
   - **Ruling 1, the template ranges** (degrees from the template rest pose; + turns the bone below the joint
     backward, about the hinge axis +X). The values are canine goniometry against the template rest angles: full
     flexion about 40° and full extension about 160–165° for the elbow, stifle and hock; the template rests with
     the stifle at 140°, the hock at 133° and the elbow straight.

     | Joint | Now | Ruled |
     |---|---|---|
     | quadruped/dragon `back_calf` (stifle; flexion +) | -140..10 | -20..100 |
     | quadruped/dragon `back_foot` (hock; flexion −) | -10..140 | -95..30 |
     | quadruped/dragon `front_lower_leg` (elbow; flexion −) | -10..140 | -140..10 |
     | bird `calf` (knee; flexion +) | -140..10 | -20..110 |
     | bird `foot` (intertarsal; flexion −; a perched bird folds it almost flat) | -10..140 | -120..30 |

     **Builder:**
     - change these;
     - re-author the leg poses of `synth/poses.py` (quadruped and dragon crouch, pounce_ready, sit, lie, rear_up;
       bird crouch) so the paws are on the ground and the legs flex the natural way;
     - render every leg pose before and after, side view, into the run's `review/`;
     - re-synthesize the 65 pilot trot programs and report the hock clamps, and how often the stifle sits at a
       limit;
     - say which product paths solve quadruped, dragon or bird legs with IK, and whether a stored example shows the
       wrong bend;
     - rebuild `exam-set-v1` (its rigs carry the limits; keep the leakage check).

     A new test checks that a lowered hind-paw target flexes the stifle (the hock ends behind the stifle) and the
     hock (the paw folds forward). The reviewer checks the pose renders before pilot v2.
   - **Ruling 2, the hind-leg solve.**
     - The pantograph (hock = −stifle) is accepted as the better model. The reviewer checked that it keeps the
       cannon at its rest angle to the thigh exactly, and the ruled ranges mirror under it.
     - It is deferred: pilot v2 runs on the corrected ranges with today's solver. Build it if the owner's v2 board
       finds the hind paws stiff, or if crouched trots still fail.
     - The stopgap (no clamp counts on joints the solver sets) is rejected: in the rejected crouched trots, the
       clamped hind toe slides up to 0.89 h/s and lifts 0.12 h while the hock is planted.
   - **Ruling 3, styles.** The owner's 33 cards by style: "sneakily" strikes 0 useful of 4; "sneakily" trots 2
     useful, 1 unsure; "angrily" trots 1 of 2; proudly, tiredly, cautiously and angry strikes 8 of 9 (1 unsure);
     timing styles (slowly, quickly) 7 of 7; no style 6 of 8 (2 unsure).
     - `STYLE_FIT` and `STYLE_LOOK` are approved as built.
     - Amendment: the timing styles (slowly, quickly) leave the visual question. A contact sheet cannot show timing,
       and the owner found all seven useful.
     - Builder: for gaits, the code judge checks that the measured root speed lies in the style's third of
       `GAIT_SPEED`, within 10% of the range (check `style_speed`). For other actions, timing styles are not checked.
       `style_choices` returns no question for them, but they stay as distractors.
   - **Ruling 4, the style gate.** The style question runs only when `calibrate` reports `style.fit`. Otherwise the
     data worker runs with `--no-styles`, a builder flag that keeps brief ids and drops the style word, cue and
     question; it reports the style score. If a fit judge still lets style misses through on the owner's v2 board,
     D6 drops styles altogether, and styles come from mocap (100STYLE in D2.1).
   - **Ruling 5, code checks for the new variety** (first values; builder; reviewer decisions like the rest):
     - **two-handed** (`grip`): from 20% to 80% of the clip, the hands stay within 0.15 h of each other;
     - **`shoot_bow`**: for at least 0.2 s, one hand is at least 0.3 h out from the pelvis horizontally and at least
       0.2 h above it, while the other hand is within 0.15 h of the head (the worked example: 0.46 h, 0.28 h, under
       0.12 h).
   - **Ruling 6, taxonomy (done by the reviewer, tested in `tests/test_d21_tools.py`):**
     - `shoot_bow` (humanoid, tier B): archers, drawn or shot bows and arrows, never a bow as a greeting, never "hit
       by an arrow";
     - `dive` (bird and dragon, tier B; the D5 exam's open item).
     - The D5 open prompt op043 tested archery as an unseen action; it now tests a held-out combination ("An archer
       walks forward, stops, draws a bow and shoots upward.").
   - **Order:** builder (rulings 1, 3, 4, 5), reviewer (the pose renders), data worker (calibrate, then pilot v2 per
     section 13), owner (a short board).
11. **Builder round for item 10 (5 December, built; tests in `tests/test_synth.py`).** The owner asked for pilot v2
    straight after it, so the reviewer's look at the pose renders comes with the v2 review, not before it.
    - **Ranges** changed as ruled (`articulation/skeletons.py`).
    - **Two IK defects** found and fixed in `articulation/ik.py`, which the product's director also uses
      (`director.run_director` → `ik.plant_contacts`):
      - The middle joint's bend was computed from a straight bind pose. A rest-bent stifle (40°) got the wrong
        magnitude, and the solver picked the "closer" of two wrong options: the stifle went to its extension limit.
        It now solves reach = distance exactly. Of the solutions inside the limits, it keeps the one on the side the
        joint is bent to, or, near straight, the joint's natural side (where most of its range lies), so a deepening
        bend cannot flip.
      - A held hinged effector (a hock) held its world angle about every axis. When a planted foot faded out (a body
        rolling onto its side) it twisted off its hinge. It now holds only about its hinge, blended by the planting
        weight.
    - **Planting** (`synth/engine._plant_feet`): hinged feet and animal paws hold their posed world angle; human
      ankles keep the posed local angle, as before. The old workaround comment blamed the reversed limits.
    - **Poses re-authored:** quadruped and dragon crouch, pounce_ready, sit, lie, rear_up; bird crouch. Renders are
      in `d6-pilot-v1/review/leg_fix/` (`before_*.png`, `after_*.png`, `*_poses.json`):
      - no pose clamps on any family or subject;
      - hind paws are on the ground in crouch, pounce and sit;
      - lie is a sphinx lie (elbows down, forearms forward; the hind paws 0.05 h up);
      - the front paws tip up 0.05 h in crouch, because the wrist's 50° swing limit stops it holding the paw flat.
        The reviewer may want that limit looked at.
    - **The 65 pilot trots re-synthesized** (`review/leg_fix/resynth_trots.json`):
      - the worst clamp is now 25° (it was 122°), under the 30° `clamp_deg`;
      - the three crouched trots the code rejected for the hock now pass the code judge;
      - the stifle sits at a limit in 20% of frames (median; the extension end during push-off);
      - one accepted trot now fails `action`: its program asked for the minimum foot lift (0.02 h) and got 0.0199.
    - **Checks:**
      - `style_speed`: gaits with slowly or quickly; the speed must lie in the style's third of `GAIT_SPEED`, within
        10% of the range;
      - `two_handed`: `grip` two, hands within 0.15 h from 20% to 80% of the clip; a new `guard_2h` pose starts
        and ends two-handed clips;
      - `shoot_bow`'s action check: a held aim of at least 0.2 s.
    - Timing styles leave the visual question, and `--no-styles` is added.
    - **The new leg test fails without each fix** (shown):
      - old ranges: the stifle bends to −140;
      - old IK: the stifle sticks at −20 and the bird's foot misses its target by 3 cm.
    - **Exam set rebuilt** (`exam-set-v1`, backup in `_scratch/before_leg_fix_20261205/`):
      - the three creature template rigs have new hashes; the old ones stay excluded (14 in all);
      - the held-out check now covers the two-handed phrases: 12,491 texts, no match.
    - **Product check:**
      - the only product path that solves creature legs with IK is the articulation director's `set_contact`;
      - forge-bench holds no stored quadruped, dragon or bird director runs, so no stored example shows the wrong
        bend.

12. **Reviewer rulings, 6 December (after item 11).**
    - **Pose renders** (`d6-pilot-v1/review/leg_fix/after_*.png`):
      - **quadruped and bird:** accepted. The legs fold the natural way, the paws are down, and no pose clamps.
      - **dragon:** accepted, except `pounce_ready` and `lie`, where the hind foot stays 0.06–0.08 above its standing
        height. **Fixed (builder, 6 December):** the dragon has no toes, so its hind "foot" is the hock and its height
        follows only the thigh and stifle angles. `DRAGON` now has its own `pounce_ready` (stifle −60° instead of −70°)
        and `lie` (stifle −90° instead of −100°, root pitch 0): hind foot 0.077 h and 0.049 h (standing 0.064 h),
        with no clamp. Renders: `d6-pilot-v1/review/leg_fix/after2_dragon.png` against `after_dragon.png`;
        `tests/test_synth.py` fails on the old poses.
    - **Front wrist:** the 50° swing cone stays. A dog's carpus hyperextends about that far when bearing weight at
      speed, and the crouch's 0.05 paw tip is cosmetic.
    - **Judge noise:** pilot v1's 25/28 and v2's 23/28 came from contact sheets that were pixel-identical, so the
      same judge at temperature 0 answers differently between runs.
      - `calibrate` runs every case three times (`--repeats 3`, the default; built 6 December: each look is built
        once and shown three times, the result carries per-look agreement and `unstable_looks`).
      - A judge is fit when its **median** agreement over the repeats reaches 85% **and** it rejects every bad look
        in every repeat. The style score follows the same rule.
      - In the loop, the two looks per accepted clip stay (they already absorb one noisy look).
      - The owner's board stays the real calibration.
    - **Licences** (checked at the sources, recorded in `learn/sources.py` and the registry):
      - SAM, Adult2Child (Kinder-Gator 2.0) and the Environment-aware Motion Matching data are **CC BY 4.0, usable**
        (`commercial`, attribution recorded). Take SAM's BVH only.
      - **Edinburgh locomotion: not used.** Its source states no terms, it bundles other labs' mocap, and its CMU and
        HDM05 parts are taken from their own sources.
    - The creature exam rules and the D8 repair order are in `docs/plan.md` ("Exam rules for creature actions";
      the D8 lever in `repair_playbook.toml`).

**What the forced choice does not judge.** Style ("tiredly", "angrily") and details like a swaying tail are not
among the options, so only the owner's board checks them for now. If the board shows style misses, add a second
blind question that picks the style from three.

The data worker then runs `calibrate` and the pilot (prompt in section 13), and the reviewer calibrates the judge
against the owner. `calibrate` is a floor, not the calibration: the owner's pilot board is.

13. **D6 v3: start from real animation, not from nothing (reviewer, 7 December; the owner asked for a method that
    works for dragons).** It replaces the from-scratch loop of items 1–12 as D6's main method. The engine, the program
    schema and its edit operations stay; the local vision judge leaves the accept path.
    - **Why v1/v2 cannot reach dragons.** Evidence: `d6-pilot-v2/review/dragon_diagnosis/engine_*.png`, the engine's
      own dragon examples.
      - The engine builds motion from sine layers and a few poses. The walking dragon holds its wings half-open and
        stiff, and its neck never moves. Its wings flap as one rigid arc, with no fold on the upstroke, no forward sweep
        and no body pitch, while the legs hang straight down. Its take-off rises like a lift, with no crouch, leap or
        power stroke.
      - The code judge passes all four: it checks physics and a crude action number, not whether it looks like a
        dragon.
      - The local vision judge was meant to catch that, and could not. On the owner's board it agreed on 20 of 28,
        accepted 4 of 24 clips the owner rejected, and failed the style calibration.
      - A language model writing per-clip programs cannot repair the engine's vocabulary. Its variety is random, not
        controlled, and every clip costs model time.
    - **The method.** Real artist animation of something that resembles the target is the seed. Code moves it onto our
      rigs and varies it; models write recipes and review samples, not frames.
      1. **Reference library** (✅ sources only; registry entries of 7 December):
         - **Mesh2Motion** (CC0, hand-keyed): a dragon with walk, take-off, flap, glide, land, roar, fire breath,
           attack, hurt, death and idle; bird, fox (cat, dog, horse and panda meshes), horse, snake, spider, shark and
           whale, kaiju and T-rex; about 200 human clips, including sword attacks, hit reactions and deaths.
         - **Quaternius** (CC0): Ultimate Monsters (including two dragons), the animated animal packs, the animated
           monster pack (flying).
         - **Sketchfab** (CC0 and CC BY only; no NoAI tag; no Mixamo rig; author and URL kept): 600+ animated
           downloadable dragons, 600+ dinosaurs, 501 wolves, 253 horses, 48 griffins, 29 wyverns in the 7 December
           search, about 88% CC BY. Needs the owner's Sketchfab API token.
         - **UniML3D Objaverse** creature clips per object (already in D2.1's rights step), Blender open movies (CC BY,
           later), and, if the owner buys, CGTrader listings without "No AI".
         - **Never:** the Unity Asset Store (its EULA bars AI training), Fab or Sketchfab NoAI items, Mixamo,
           MoCap Online, KitBash3D, game rips (OmniZoo's Planet Zoo extraction is one).
      2. **Import and read.** glTF, FBX and .blend into the converted-take format (`learn.asset_import`, which already
         requires `licence.json`). The family and body-part roles come from anatomy (spine, neck, head, tail, front and
         hind leg chains, wing chains). Clip names ("Fly Glide", "Take_Off") go through the reading step like D2.1's
         captions. These clips are real data: they enter as their own source, D2.2 creatures, with the 4.5 gate and
         the window rules.
      3. **Move them by roles, not by joint names** (the approach of Spore's creature system, Hecker et al., SIGGRAPH
         2008). Limb ends follow their source paths scaled by limb length; spine, neck and tail follow their curves
         by position along the chain; wing chains keep their fold and sweep angles. This carries a clip onto our
         template rigs and onto other rigs of the family, and between families where the anatomy matches:
         - quadruped gaits to a dragon's ground motion, with the dragon's own folded-wing pose layered on;
         - bird and dragon flight to every winged rig;
         - kaiju and T-rex walks to wyverns, which walk on their hind legs.
      4. **Rig augmentation** (as "How to Move Your Dragon", ICML 2025, which grew about 1,000 artist clips into
         26,000 motions): bone lengths 0.8–1.2×, symmetric; joints added or removed along chains; the rest pose
         reset. Every augmented skeleton is retargeted, so the motion keeps its dynamics.
      5. **Controlled variation, in code:** retime within the action's measured band, scale amplitudes per role,
         mirror, splice and blend phase-matched clips (walk → take-off → flap → glide → land), and layer secondary
         motion. These are the program schema's existing edit operations, applied to a reference clip instead of an
         empty one. Every variant records its parameters, and the caption comes from them, so the text matches the
         motion by construction. A style word needs a measured definition before it is used.
      6. **Accept by measurement.**
         - Physics: planted feet do not slide, nothing goes through the ground, joint limits hold, no jerk spikes.
         - The action's exam rule: `creature-v1`, D2.1's flap, take-off and strike rules, plus the dragon rules below.
         - The variant stays inside its reference envelope: cycle time, stroke amplitude, duty factor and similar
           features within the range the real clips of that action show, with a margin the reviewer sets from the
           first pilot.
         - No vision model decides acceptance.
      7. **Review once per recipe, not per clip.** For each family and action, the reviewer (Opus) looks at 24 rendered
         samples, as contact sheets and frame strips with the timing numbers beside them. Pass: 20 useful of 24. Then
         the owner's board, as section 6. The builder (Sonnet) changes the recipe until it passes. The local data
         worker runs the runbook at volume: downloads, conversion, recipes, boards. It judges nothing.
    - **New exam rules needed for dragons** (reviewer, from Mesh2Motion's dragon and the Sketchfab pilot): the
      folded-wing walk (wing tips within a set distance of the body while the feet step), a roar (head and jaw
      extension), a breath attack (neck extended forward and held), and a hover (airborne with little forward speed).
      Take-off, flap, glide, dive and land already have rules.
    - **Pilot, dragons first. Each step has a gate.**
      | Step | Work | Who | Gate |
      | --- | --- | --- | --- |
      | P0 | Download Mesh2Motion's assets (CC0, about 600 MB) and Quaternius Ultimate Monsters; import; render each dragon, bird and quadruped clip | builder | every clip stands upright and moves as in its source (reviewer looks) |
      | P1 | Role retargeting and rig augmentation of the 12 Mesh2Motion dragon clips onto the dragon template and 20 augmented dragon rigs | builder | 20 useful of 24 rendered samples (reviewer) |
      | P2 | Sketchfab: 50 dragons through the licence, NoAI and Mixamo filters, import, read the clip names | data worker, with the owner's token | the share usable per model, and the clips per action, decide the scale |
      | P3 | Variation and measured acceptance for walk, take-off, flap, glide, land, roar and attack | builder, reviewer | 20 of 24 per action, then the owner's board |
      | P4 | The same for quadruped, bird, serpent, spider and marine, from their own references | builder, data worker | as P3 |
    - **Not first, kept for later:**
      - **Physics with learning** (Won et al., "How to Train Your Dragon", SIGGRAPH Asia 2017: reinforcement learning
        turns keyframe examples into a simulated flapping controller). Creature Lab's MuJoCo setup could host it.
        It costs GPU days, and only pays off once kinematic data exists to imitate.
      - **Video model priors** (articulated kinematics distilled from video diffusion, CVPR 2025; 4D reconstruction of
        generated video). Research-grade, noisy for dragons, and heavy on the GPU.
      - **T2 as its own generator** (M5): once T2 v2 trains on real and transferred data, it writes new variants
        that T3 and the rules screen.
    - **What changes in the old loop.** The local language model no longer writes clips from nothing. It may fill a
      gap with no reference only as an edit of a reference clip (a splice or a layer), and that clip is accepted by the
      same measurements. Opus or Sonnet writes that program when the local model cannot.
    - **Built and run (7 December, night; the owner: "make the synthetic stuff work").**
      - **Code:**
        - `learn/synth/reference.py` reads a reference rig, moves clips by roles, grounds them, lifts tails and
          repairs pops.
        - `learn/synth/v3.py` holds the recipes, variation, measured acceptance, and output in the D2.1 row format.
        - `resources/adapters/blend_append_actions.py` and a slot fix in `articulation_blend_export.py` (below).
        - `articulation.retarget(..., reversed_chains=True)`.
        - Tests in `tests/test_synth_v3.py`.
        - Run: `python -m text2model_forge.learn.synth.v3 --out RUN --family dragon --rigs 30 --per-rig 2
          --reference-dir <exports>`.
      - **Mesh2Motion import.** Its animation files link their rig from the author's disk (`C:\git\...`), so the rig
        file is opened and every clip's action appended to it. Blender 4.4+ plays an appended action only once one of
        its slots is bound; unbound, 8 of the 11 dragon clips exported as a still rest pose. The exporter now binds the
        slot.
      - **Retargeting fixes found on the pictures** (reviewer). Each was a defect on the renders, and each now has a
        rule:
        - The template's wing hand follows Mesh2Motion's finger base, not its short metacarpal: the folded walking
          wing had come out twice as wide.
        - Tails are shared out by position along them.
        - A tail that the reference's angles drive through the ground is lifted (up to 0.28 h before).
        - Soles, toes included, rest on the ground.
        - A chain matches only the horizontal root position (a lead-in had put attacks 0.05–0.09 h under the floor).
        - One-frame flips in the source are eased (Mesh2Motion's take-off turns a foot 134° in one frame).
        - An in-place walk's speed is read from its stance feet by height, before planting.
      - **Rulings made on the evidence** (reviewer):
        - **Joint limits are recorded, not enforced.** Retargeting copies the reference's posture, so angles against
          the template's rest pose are large even in an idle. Clamping a hinge to its axis also reshaped whole wings: a
          glide's spread fell from 0.91 to 0.75.
        - **Smoothness and one-frame turns are judged against the reference itself.** A clip may be 1.5× as jerky
          as its reference and turn 1.3× its fastest step. The keyframe-era absolute limits rejected every hand-made
          landing and every real trot.
        - **The glide exam rule is now `creature-v2`.** The wings must be spread: the tip's sideways reach is at least
          0.8 of the wing's length. Spread glides reach 0.86–0.91; folded wings 0.0–0.66. The old test (span ≥ 2× the
          rest span) assumed folded rest wings, but the dragon template rests with open wings, so a real glide reached
          only 1.1–1.4×.
        - **The landing rule now finds toes by any name containing "toe".** It had missed `front_toe_l`, so on rigs
          with toes the foot read 0.05 above a toe-level floor.
        - **Dragons gain `breathe_fire`** in the taxonomy, from Mesh2Motion's dragon.
      - **Dragons (P0–P3), `t2mf-native/train/d6-v3/dragon/`.** All 11 Mesh2Motion dragon clips were moved onto 30
        dragon rigs (seeds 100–129, L1–L3 in turn; the last 3 rigs are val, the 3 before them test), 2 variants each.
        - 649 of 660 were accepted. The 11 rejected are take-offs with a remaining one-frame flip.
        - Accepted per action: walk 60, idle 60, flap 60, glide 60, take-off 49, land 60, roar 60, bite 60, hit
          reaction 60, die 60, breathe fire 60.
        - The reviewer looked at 8 rendered samples of each action (`review/review_<action>.png`), 88 in all, and found
          every one useful.
        - The walk travels 0.22–0.31 h/s on planted feet with folded wings.
        - The take-off crouches, raises its wings, launches and climbs.
        - Flap and glide fly forward at altitude; the landing flares and touches down; die collapses onto its side.
        - Bite lunges, hit reaction recoils, roar and fire breath hold the neck and spread the wings.
      - **All five families (P4), the same night.**
        - Role maps from Mesh2Motion's fox and horse (both onto the quadruped template), bird, snake (serpent) and
          spider (arthropod). Legs and feet are read from each rig (`rigs.legs`).
        - A footless body rests on its lowest joint. Serpents and arthropods scale their path by body length.
        - The snake's head-rooted chain maps onto the serpent template head to tail (`retarget(..., reversed_chains=True)`).
        - Three more generic fixes, each found on the renders, each with a test that fails without it:
          - the clip is re-grounded by its lowest joint after blending;
          - one-frame flips left by planting are eased;
          - the blend into an action is left out of the envelope measure, on both sides.
        - Fox "Sit" is a held sitting pose, so the sit recipe blends into it over 0.9 s and skips the envelope check.
        - 30 rigs per family, 2 variants per rig and recipe:

          | Family | Accepted | Recipes (reference clips) | Rejected for |
          | --- | --- | --- | --- |
          | dragon | 660 of 660 | 11 actions (Mesh2Motion dragon) | — |
          | quadruped | 829 of 840 | walk, sneaky walk, trot, gallop, idle, bite, die, jump, sit, sleep, stand up, roar (howl, bark), eat, turn (fox, horse) | the bite rule 7, planted feet 3, jerk 1 |
          | bird | 420 of 420 | walk, idle, flap, glide, take-off, land, die | — |
          | serpent | 300 of 300 | slither (sidewinding), idle (idle, coiled), strike, hit reaction, die | — |
          | arthropod | 375 of 420 | walk, idle, bite (bite, attack), hit reaction, eat, roar (threat), die (two) | envelope 23, jerk 17, planted feet 7 |

        - **2,584 clips accepted** (2,529 after the action cap cut 55 arthropod rows), every one a 4 s window in the
          D2.1 row format, with its reference, licence and
          variation in `lineage`. The splits hold out rigs: the last 3 rigs of each family are test, the 3 before
          them val.
        - Reviewer's look (`<family>/review/review_<recipe>.png`, 4–8 samples per recipe): every sample reads as its
          caption. Trots move diagonal pairs, gallops bound, the sneak is low, the sit lowers its hind end, the bird
          launches and climbs, the snake travels in S-waves, the spider steps all eight legs.
        - **The owner's boards**, 24 GIFs per recipe: `t2mf-native/train/d6-v3/<family>/review/board/index.html`
          (`python -m text2model_forge.learn.synth.v3_board --run RUN`). Each section passes at 20 useful of 24. The
          datasets stay `needs_curation` until then, and training refuses them.
      - **Not yet:** Sketchfab (needs the owner's API token); Quaternius packs (their pages hand out the files through
        a scripted download button, so the owner downloads them); kaiju (it needs a two-legged creature family with a
        tail, which changes the shared anatomy rule: an owner decision). Marine was added on 7 December (below).

    - **100STYLE's styles in captions (ruled and built, 7 December).** `taxonomy.STYLE_PHRASES_100STYLE` holds a phrase
      for each of the 100 styles, written from `Dataset_List.csv`'s descriptions (where a name and its description
      disagree, as LeanLeft, the description wins). The phrase replaces the closed list's adverb on 100STYLE takes:
      "A person walks forward with hands on hips.", "A person runs, hopping on the left foot." The test fails without
      the change. The window step re-runs to apply it.
    - **RoboMoCap joins D2.1 (7 December).**
      - CC BY 4.0, confirmed at the source; only each session's BVH, `annotations.json` and `meta.json` are taken
        (about 50 GB).
      - `convert_d21.list_robomocap` makes one take per valid episode, trimmed to its time span, with the task
        instruction as its caption and the participant as its performer.
      - The finished download (49.8 GB) lists 11,810 episodes; 17 have no BVH.
      - It then goes through convert, the 4.5 gate (which drops the reported all-zero skeletons), rights, reading,
        window and verify, like every other source.
    - **Rights-excluded takes never become rows (7 December).** The overnight verify stopped a manifest that held rows
      from UniML3D objects the rights step had excluded (rule 1.1); the window step had checked only the take's id,
      caption and joint names. It now drops every take whose rights bucket is `excluded`, and a rebuild deletes the
      window files its new manifest no longer lists. Both tests fail without their fix. Nothing reached training, and
      the converted takes of those objects were deleted (the owner's instruction of 6 December).
    - **Reviewer pass on D2.1 (7 December; `<run>/review/REVIEWER.md`).** 18,693 windows from 423 groups, verifier
      passing. Rulings:
      - **Calibration T-poses are never windows.** Kinder-Gator takes open, and some end, in the capture's T-pose:
        464 of 978 windows cut from a take's start held it. The window step lays windows out between a take's
        opening and closing T-pose (`profile_d21.calibration_span`: both hands within 0.06 h of shoulder height and
        92% of the arms' span apart; the run ends after 15 frames without it, plus 15 more). A T-pose inside a take
        is motion and stays.
      - **Terrain, apparatus and other gaits are not plain walks.** A take read as a walk or run whose source text
        names uneven terrain, stairs, a ladder, a beam, stepping over, skipping or marching is dropped
        (`NOT_PLAIN_LOCOMOTION`); 100STYLE is exempt, since its phrase carries the gait into the caption.
      - **The walking-share rule stays with measured sources.** On captioned walks it would drop a third of CMU and
        100STYLE, nearly all slow or styled gaits that its pace threshold reads as standing.
      - **Plausibility (6A.2).** The 110 takes past the 150° thigh-swing limit are breakdance, ballet, floor work, kicks
        and lying down; their rows look right, and D2.1's gate reports such motion without refusing it.
      - **Thin actions (6A.6).** An action with fewer than 3 groups cannot be in every split; the creature ones come
        from D6 v3.
      Both new rules' tests fail without their change. Open: RoboMoCap's rows (after reading), the 578 takes in the
      review queue (the data AI's visual check) and the owner's board (`review/board/`, 12 windows per action).
    - **D6 v3 verified as D2.1 rows (7 December; `d6-v3/REVIEWER.md`).** Every D6 v3 row failed `verify --profile d2.1`
      because its root did not start over the origin; `v3.at_origin` now moves each window when it is written (heading
      kept), and the written windows were moved in place. Arthropod, with seven actions, held 15.8% per action in train
      against the 15% cap; `v3.cap_rows` applies `cap_actions` and cut 55 rows. All five families now pass the
      verifier (2,529 rows) and are `ready_for_owner_review`.
    - **Marine, and captions that say "forward" (7 December).**
      - A `marine` family: a template (`skeletons.template("marine")`: a root behind the head, one eight-segment body
        and tail chain at every level, head and jaw, pectoral fins and, from L2, pelvic fins), a synthetic rig laid
        out as Mesh2Motion's shark is (a joint's direction is the mean of its children, so each fin starts at the next
        body joint), taxonomy cells (swim, idle, turn, bite, hit reaction and death at tier A, eating at B; never roar,
        sleep or legged actions) and verbs that suit a fish ("hovers in place"). The anatomy reader already called a
        rig with fins and no legs `marine`, and the training family list already had it.
      - Recipes from the shark: swim, hover and hit reaction, in open water at 0.3–1.0 body lengths above the floor.
        Not used: its "Bite" snaps the jaw without a lunge (it fails the bite rule, rightly) and its "Dead Floating"
        is belly up from the first frame, a dead fish rather than a dying one. 180 rows, the verifier passes; D6 v3
        now holds 2,709 rows over six families.
      - Two generator fixes it needed, each with a test that fails without it: a body with no feet takes its altitude
        from its lowest joint, and an airborne recipe's idle lead-in hovers at the action's depth.
      - **Captions say "forward" when the clip travels**, as D2.1's do: there "A person walks." is a walk in place, so
        "A dragon walks." taught the wrong thing. A verb's clause now follows the how and where: "A dragon flies
        quickly forward, flapping its wings." Every family was regenerated with the same seeds
        (`d6-v3/scripts/regen_all.py`): every earlier row came back with the same motion, only the 694 captions of
        travelling recipes changed, and the board GIFs with a changed caption were re-rendered.

## 11B. D7: characters, held items and new body plans (7 December)

This is the data half of `docs/plan.md`, "Characters from words". The goal is that T2 learns what an ogre, an elf,
a knight with sword and shield, a djinn or a kaiju moves like. Everything here is CPU work, except the data AI's
visual reading, which needs the owner's GPU go.

**Sources** (all ✅; record each in the dataset survey with `all` before use):

| Source | What | Licence | Where |
| --- | --- | --- | --- |
| Mesh2Motion human library | 250 clips at 24 fps (combat 85, ranged 24, idles 24, locomotion 55, reactions 11, zombie 9; 87 from Quaternius), 29 body variants | CC0 (assets), MIT (code) | `t2mf-native/data/mesh2motion/app/static/assets/human` |
| Mesh2Motion kaiju | 10 clips: Walk, Walk RM, Idle, Roar, Attack, Tail Attack, Hit, Death, Swim, Rest Pose | CC0 | `.../assets/kaiju`; T-rex model in `assets/3d-models` |
| Mesh2Motion props | 13 categories (sword, shield, axe, bow, arrow, dagger, fist weapon, halberd, hammer, spear, staff, wand, guns), each prop with its size | CC0 | `.../assets/props`, `props_manifest.json` |
| KayKit and Quaternius packs | adventurers (knight, barbarian, mage, rogue), skeletons, imp, puglin, modular characters | CC0 | `assets/CC0-packs` (exam cast and T1's D4) |
| D2.1 100STYLE | 4,921 rows over 100 styles | CC BY 4.0 | D2.1 manifest |

**D7.1 Convert the human library.**

- Export each clip with the rig through headless Blender, as `d6-v3/export_rigs.py` does for the creature rigs.
- Map the bones to F2's names with `reference.ROLE_MAPS`.
- Write one row per clip, then the usual D2.1 windows (4 s; a shorter clip is one window).
- **Action and props table.** The builder writes it once, and the reviewer checks it. Each clip gets:
  - its taxonomy action;
  - its held items: category, hand, grip;
  - its source style (`keyframed`, or `mocap` for the 16 clips tagged motion-capture).

  For example:
  - `idle-sword`: idle, sword in the right hand;
  - `sword-block`: block, sword in the right hand;
  - `idle-shield`: idle, shield in the left hand;
  - `bow-pull`: shoot_bow, bow in the left hand;
  - `polearm-run`: run, polearm with two hands;
  - `rifle-walk`: walk_forward, rifle with two hands;
  - `idle-torch`: idle, torch in the right hand;
  - `walk-carry`: walk_forward, a box with two hands.
- A clip with no clear action (dab, golf, fishing, driving) is kept with its own caption only, as open vocabulary.
- **Root.** `-rm` clips keep their root motion. In-place clips are captioned in place, as D2.1's convention.
- **Bodies.** Every row is retargeted onto at least three bodies from the body bank (D7.3), through M1's copy gate.

**D7.2 Movement qualities and the lexicon.**

- `learn/motion_qualities.py` measures every row of D2.1, D7 and D6 v3: cadence, stride, speed, bob, impact, stance
  width, lean, posture height, arm swing and jerk (`docs/plan.md` lists the definitions).
- The lexicon is `resources/registry/archetypes.json`. Per archetype it gives:
  - the family;
  - the builds;
  - the allowed quality ranges (measured as the 10th to 90th percentile of its seed styles' rows, widened by 10%);
  - its seed styles or clips;
  - whether it is held out for the exam.
- **Starting rows:**

| Archetype (exam held-outs in brackets) | Family | Build | Qualities | Seeds |
| --- | --- | --- | --- | --- |
| ogre, troll, giant, brute (cyclops, yeti) | humanoid | heavy, hulking | slow, heavy impact, wide stance, hunched | 100STYLE Heavyset, BigSteps, LegsApart, BeatChest; `walk-large`, `two-handed-overhead-slam`, `attack-ground-pound` |
| orc, barbarian, warrior (minotaur) | humanoid | heavy, average | swagger, wide stance | Angry, Proud; two-handed swings, sword combos, `fighting-idle` |
| knight, soldier, guard (paladin) | humanoid | average | upright, measured | March, Proud; sword-and-shield idles, `sword-block`, `shield-dash-rm`, `walk-formal` |
| elf, fairy, sprite (nymph) | humanoid | slight | light, quick, graceful | FairySteps, Tiptoe, GracefulArms, Elated; bow clips for archers |
| rogue, thief, assassin, ninja | humanoid | slight, average | crouched, quiet, quick | Crouched, OnToesCrouched; `walk-stealth`, `run-stealth`, `crouch-walk`, `dagger-stab` |
| wizard, mage, sorcerer | humanoid | slight, average | upright, casting | spell clips, `staff-combo`, `staff-spin`, `two-hand-blast` |
| old wizard, elder, hermit | humanoid | slight | slow, bent, walking stick | Old, WalkingStickLeft, WalkingStickRight, BentForward |
| king, queen, noble | humanoid | average | slow, upright, proud | Proud, ArmsBehindBack; `walk-formal` |
| zombie (ghoul, mummy) | humanoid | any | shambling, arms out, dragging | Zombie, DragLeftLeg, DragRightLeg, LimpLeft, LimpRight; `zombie-*` |
| golem, robot, construct | humanoid | heavy | stiff, mechanical | Robot, Stiff |
| goblin, imp, gremlin | humanoid | small | quick, hunched, jittery | Crouched, OnToesBentForward, Chicken |
| djinn, genie, ghost, wraith (banshee) | floating humanoid | any | hovering, drifting | `levitate-idle`, `levitate-entrance`, spell clips |
| kaiju, lizardfolk, dragonborn | kaiju | heavy | stomping, tail swing | Mesh2Motion kaiju; Dinosaur, Heavyset |

- The data AI may propose new archetypes from the survey's character lists. The reviewer accepts each with its
  seeds, and the code measures its ranges.

**D7.3 Body bank.**

- Parametric humanoid proportions from the Forge fixture generator: leg, arm, torso and neck length, shoulder and
  hip width, and height.
- Named presets: ogre, dwarf, goblin, elf, giant, child.
- Mesh2Motion's 29 variants.
- Each body records its height in metres and its build.
- Rows are retargeted onto bodies whose build the row's persona allows. A Heavyset walk goes onto ogre and brute
  bodies, never onto a sprite.

**D7.4 Persona captions.**

- A row gets at most two persona captions. Each is drawn from archetypes whose ranges hold every one of the row's
  measured qualities, and whose builds include the row's body.
- Wording: "An ogre lumbers forward." The verb comes from the archetype's quality words, and the action stays the
  taxonomy's. Held items join the caption: "A knight walks forward, sword in the right hand and shield raised."
- The data AI may write the persona caption. Code then checks that the archetype and action in the text match the
  row's labels, which is the agreement rule (8.0a).
- The plain caption stays. Persona captions are kept apart (`text.persona_captions`), so M4 can train with them and
  without them.
- Held-out archetypes never appear in any caption.

**D7.5 Held-item locomotion synthesis (D6 edit mode).** This is how games build sword-and-shield locomotion: the
lower body comes from a walk, the upper body from a hold pose.

- **Hold poses:** `idle-sword`, `one-hand-weapon-idle`, `idle-shield`, `polearm-idle`, `rifle-idle`, `pistol-idle`,
  `idle-torch`, `idle-lantern`, `walk-carry`, and the bow and staff idles.
- **Locomotion:** D2.1 and D7 walks, runs, strafes and backward walks, persona styles included.
- **Layering:**
  - from the shoulder down, the holding arm takes the hold pose;
  - the source's clavicle and spine swing are kept, scaled by 0.3, so the item moves with the body;
  - with two hands, the second hand is solved by IK to the prop's second grip point.
- **Code judge (each check must pass):**
  - the prop is rigid in the hand in every frame (true by construction, but checked);
  - prop capsules pass through body capsules in ≤ 2% of frames;
  - the feet keep the source's contacts;
  - a two-handed grip keeps both hands within 0.02 h of their grip points.
- **Validation before scale.** Five native Mesh2Motion clips are re-made by layering from their own idle and a plain
  walk: `polearm-run`, `rifle-walk`, `rifle-run`, `pistol-walk` and `sword-dash-rm`. The board shows each beside the
  native clip. The owner or the reviewer must prefer the layered clip, or call it equal, in at least 4 of 5.
- **Cap:** layered rows are at most three times the native held-item rows of the same action, whatever the item (7 December: swords have no native walk at all, so a cap per item would forbid the most wanted cell). M4's with-and-without test covers them, as for all of D6.
- **Built (7 December, evening):** `v3.layer_hold` and seven layered recipes: sword, sword and shield, torch, lantern and spear walks, a sword run, and an ogre lumbering with a club. The torso keeps its average lean and 30% of its twist (`HOLD_SPINE_SWING`).
  - **Validation** (`d7-characters/layering/validation.json`, four native clips re-made):
    - layered hands sit 0.12 h from the native rifle walk's, against 0.33 h for a plain walk;
    - the polearm run's hand spacing is 0.598 h, against the native 0.583 h;
    - a two-handed grip's spacing varies by 0.01 h at most;
    - steadying the torso cut the run's hand movement against the chest from 0.32 to 0.10 h (native 0.007).
  - The native pistol walk holds the pistol low in one hand, so it was relabelled from two hands.
  - Trial: 80 of 82 variants accepted (2 slow sword runs fail the run rule).

**Built on 7 December (evening).**
- D7.1: 82 recipes in `v3.HUMAN_RECIPES`, run on 39 rigs (three of each of 13 bodies); 2,747 rows after the layered recipes joined. The hands were read
  from the clips: the forward or raised hand holds the shield, torch, bow and spell.
- D7.2: `learn/motion_qualities.py`; signs per 100STYLE style in `resources/registry/archetype_signs.json`. Archetypes
  without a 100STYLE seed (warrior, archer, wizard, dwarf, brawler, spirit) have no signs yet; the exam reports them
  unscored.
- D7.3: six fantasy bodies added to `rigs.HUMAN_BODY`; `BODY_BANK`, `BODY_BUILD`, `BODY_SEX`.
- D7.4: persona captions in D2.1 (933 rows, through the window profile and applied in place to the current manifest),
  the human set (501 rows) and the floating set (all rows).
- D7.7: the floating set, 289 rows. Its punches and hit reactions wait for a short-clip envelope.
- D7.8: `profile_d21.character_errors` in `verify`.
- D7.5: layering built and validated (below).

**D7.6 Kaiju (D6 v3's seventh family).** Built on 7 December (`d6-v3/kaiju`). It has 480 rows, 60 for each of the
eight recipes below; the swim recipe uses `kaiju:Swim`. All 480 variants were accepted, the verifier passes, and every
rest alignment is under 3 degrees. The 100STYLE second source is not built yet. The design follows.

- **Template:** pelvis, spine and neck leaning forward, head with jaw, two arms (short or long), digitigrade or
  plantigrade legs, and a tail of 6–10 joints. The L1 to L3 levels are as for the other families.
- **Rig generator:** proportions from upright kaiju to horizontal-spined theropod. Mesh2Motion's kaiju and T-rex give
  the layouts.
- **Recipes:**

| Recipe | Source | Notes |
| --- | --- | --- |
| walk_forward | `kaiju:Walk RM` | with root motion |
| walk in place | `kaiju:Walk` | captioned in place |
| idle | `kaiju:Idle` | |
| roar | `kaiju:Roar` | |
| bite or claw | `kaiju:Attack` | whichever the clip shows; the reviewer reads it |
| tail_swing | `kaiju:Tail Attack` | |
| hit_react | `kaiju:Hit` | |
| die | `kaiju:Death` | |
| swim | `kaiju:Swim` | at depth, as marine |

- **Second source:** 100STYLE Dinosaur and Heavyset walks, retargeted from the human legs, spine and arms. The tail
  is a spring chain (method J) and the stride is retimed for size.
- **Anatomy rule:** two legs and a tail of three or more joints make a kaiju. Rows already labelled humanoid that
  have such a tail are relabelled, and the count is reported.
- **Taxonomy:** subject "A kaiju". Kaiju is added to idle, walk, turn, roar, bite, claw, tail_swing, hit_react, die and
  swim.
- **Family token:** kaiju goes before "other" in `forge_motion/families.py`. No v2 checkpoint exists yet, so the
  order can still change.

**D7.7 Floating humanoid.**

- **Template:** the humanoid upper body. The lower body is either nothing or a smoke tail of four to six joints.
- **Motion:**
  - Mesh2Motion's levitate and spell clips;
  - humanoid upper-body motion (gestures, attacks, casting, idles) with the legs dropped;
  - a root that hovers 0.2–0.6 h above the ground with a slow bob;
  - a spring-chain tail.
- **Actions:** idle (hover), drift forward, turn, cast, attack, hit_react and die (dissolve or sink).
- Its exam rules go in `forge_motion.exam_rules`, with a positive clip and a negative clip each.

**D7.8 Contract additions** (section 5; the shared verifier learns them):

- `props`: a list of held items, each with socket, category, length in metres, mass in kilograms, grip and hand;
- `source_style`: `mocap`, `keyframed` or `synthetic`;
- `body`: bank id, height in metres, build;
- `text.persona_captions`: a list of strings;
- `qualities`: the measured movement qualities.

**D7.9 Boards and status.**

- Per family, as D6 v3: kaiju and floating humanoid.
- One persona board: 12 rows per archetype, each shown with its persona caption.
- One held-item board: 12 per prop and action, with the layered-against-native panel.
- The status follows section 6: reviewer pass, then the owner's boards, then `ready_for_training`.

## 11C. Coverage after D7, and the next creatures (7 December, night)

**Measured across every dataset** (D2.1, the seven D6 v3 families, D7 human and floating), against 8A's targets (tier A:
1,000 windows from 20 groups; tier B: 300 from 10).

| Family | Tier A cells met | Tier B cells met | Windows | Thinnest tier A cells (windows / groups) |
| --- | --- | --- | --- | --- |
| humanoid | 4 of 18 | 3 of 17 | 21,383 | block 87/41, attack_thrust 84/42, attack_strike 198/45, kick 265/69, punch 282/62, run 300/63, jog 324/56; walk_backward and strafe have the windows but 13–15 groups |
| quadruped | 0 of 8 | 0 of 9 | 868 | hit_react 0, trot, gallop, turn, die 60/30 |
| bird | 0 of 10 | 0 of 6 | 438 | turn 0, hit_react 0, bite 0 |
| dragon | 0 of 12 | 0 of 9 | 660 | trot 0, gallop 0, turn 0 |
| serpent | 0 of 7 | 0 of 3 | 300 | turn 0, bite 0 |
| arthropod | 0 of 6 | 0 of 3 | 320 | turn 0, walk_forward 38/22 |
| marine | 0 of 6 | 0 of 1 | 180 | turn 0, die 0, bite 0 |
| kaiju | 0 of 6 | 0 of 6 | 480 | turn 0 |
| floating | 0 of 5 | 0 of 3 | 289 | turn 0, hit_react 0 |

**What the numbers hide.**
- **Creature groups are rigs, not animators.** Each creature cell's motion comes from one Mesh2Motion clip, moved onto
  30 rigs and varied. Its "30 groups" are 30 bodies and one performance. Variety needs more sources per family, not more
  rigs.
- **Humanoid fighting is thin.** Weapon attacks, blocks, punches and kicks are a fifth or less of the tier A target.
  Mesh2Motion gives one to six clips per weapon.
- **Held items:** sword 365 windows; spear 153; shield 132; rifle 114; pistol 75; torch 54; lantern 51; greataxe,
  staff, dagger, knife and grenade 39 each; bow 25; phone 23; box 22; club 8. There are no wands, hammers, maces,
  scepters or two-handed swords.
- **Personas:** 48 words over 17 archetypes. Six archetypes have no measured signs (no 100STYLE seed): warrior, archer,
  wizard, dwarf, brawler and spirit. The exam reports them unscored.

**Is every game dataset in one format, without the GPU?** Every motion source we have is in the same format, made on
the CPU:
- Forge-semantic skeleton;
- 30 fps;
- 4 s windows;
- root over the origin, facing -Y;
- one manifest contract;
- one verifier (`verify --profile d2.1`).

The GPU is needed only for:
- reading RoboMoCap's captions with the local model (its conversion is CPU and running);
- the visual check of D2.1's 578 queued takes;
- the D5 baseline;
- training.

These game assets on disk are not converted yet:

| Asset (local) | What it is | Use | Licence |
| --- | --- | --- | --- |
| Mesh2Motion iguana rig, 2 clips (idle, walk) | a sprawling reptile, 108 bones | quadruped recipes: lizards, crocodiles, salamanders | CC0 |
| KayKit Adventurers and Skeletons | segmented characters, no armature. Checked 8 December: all 75 "actions" are one still frame, so there is no motion | exam cast and T1 part labels only; no converter | CC0 |
| Mesh2Motion creature meshes (cow, crocodile, deer, dog, eagle, giraffe, husky, panda, wolf, whale, T-rex, iguana) | meshes, no animation | T1 and D4 (rig and skin targets), the asset-side exam cast | CC0 |
| Quaternius Imp, Puglin, modular women, fantasy outfits | meshes, no rig | the same | CC0 |
| psx-lowpoly characters (Elbolilloduro) | meshes behind Mesh2Motion's human variants | the same | CC0 (itch page) |
| `3d-models/CC-SA` (bunny, carrot, jay, sintel, sophia) | share-alike meshes; also four of Mesh2Motion's human variants | **excluded**: share-alike is never bundled (owner's licence rule) | CC BY-SA |

**The next creatures, by priority.**
- **P1** cells many games need.
- **P2** new body plans that fantasy games use.
- **P3** after the families above pass.

| Priority | Creatures | Body plan | Source (licence) | Work |
| --- | --- | --- | --- | --- |
| P1 | turn, hit reaction and death for every creature family | existing | procedural edits of each family's own clips (D6 edit mode): yaw with stepping, an additive flinch, a fall | builder, CPU |
| P1 | wolves, big cats, bears, deer, horses, cattle, rabbits, frogs (hop gait) | quadruped | Quaternius animal packs (CC0; owner's download click), Mesh2Motion creature meshes as bodies | owner download, then builder |
| P1 | lizards, crocodiles | quadruped, sprawling | Mesh2Motion iguana (local) | builder, CPU |
| P1 | dinosaurs: raptors and T-rex (kaiju); triceratops-like (quadruped) | kaiju, quadruped | Quaternius dinosaur pack (CC0; download); Mesh2Motion T-rex mesh | owner download, then builder |
| P1 | demons, cyclops, yeti, mushroom men, blob monsters | humanoid, blob | Quaternius monster packs (CC0; download; check the contents) | owner download, reviewer, builder |
| P1 | more weapon fighting for people | humanoid | other CC0 game animation packs; T2's own samples ranked by the judge (M5) | reviewer picks sources |
| P2 | angels, demons, fairies, gargoyles with wings | **winged humanoid** (new): two legs, two arms, wings. Today the anatomy rule reads them as birds. | humanoid motion plus the dragon and bird wing clips, grafted | reviewer rule, then builder |
| P2 | werewolves, minotaurs, satyrs | humanoid with digitigrade legs (new template level) | human motion retargeted through a hock joint (as on the kaiju) | reviewer mapping, then builder |
| P2 | wyverns, bats | two legs and wings, no arms (today read as bird) | dragon wing clips with bird legs | reviewer rule, then builder |
| P2 | slimes, blobs, elementals | **blob** (new): a core and a few radial joints | procedural squash, stretch and hop | reviewer family, then builder |
| P2 | octopus, kraken, squid, jellyfish | **tentacled** (new): radial chains | procedural waves with spring chains | reviewer family, then builder |
| P2 | scorpions, crabs, flying insects | arthropod with pincers, tail or wings | spider clips plus procedural pincers, tails and wing beats | builder, after a reviewer rule for winged arthropods (today six legs wins) |
| P3 | centaurs, nagas, mermaids, harpies, arachne | composites | grafts of two families with the gait phase coupled | reviewer design, then builder |
| P3 | treants, golems of stone | humanoid, heavy and stiff | golem persona plus the body bank | builder |
| P3 | riders and mounts | two characters | later: needs contacts between rigs | reviewer design |

**Built by the builder, 8 December** (all CPU; each set `ready_for_review`):

- **Fills:** turn, flinch and die for every creature family that lacked them, 780 clips in `train/d6-v3-fills/<family>`
  (own recipes and folders, so the reviewed sets are unchanged). 0 rejected, verify passes.
  `learn/synth/creature_edits.py`; the reviewer's list of choices is in `d6-v3-fills/BUILDER.md`.
- **Lizard set:** Mesh2Motion's iguana on lizard and crocodile bodies, 240 clips (`train/d6-v3-fills/lizard`).
- **T1 Source C:** 32 rigged Mesh2Motion meshes as anatomy records, 9 refused by the unchanged joints-inside check;
  share-alike variants never used (`train/t1-anatomy-data-v1/SOURCE_C.md`, `learn/rigged_records.py`).
- **Combined coverage page** over every dataset: `train/coverage/index.html`
  (`python -m text2model_forge.learn.curation.coverage --out <dir> <datasets...>`). With the fills, the empty core
  cells left are dragon trot and gallop, and the bite of birds, serpents and fish.
- **M4 options:** `go t2-any --no-personas`, `--no-props` (ablations) and `--skip-datasets d6-v3-fills` while the fills
  await review; the character exam runs inside the exam for T2 v2 checkpoints.
- **Studio D0:** a character or creature gets a Character Card as evidence, checked against the compiled spec
  (`studio_character.py`). It adds no requirement.

**Who does what next** (AGENTS.md roles; the reviewer's column was done on 8 December, and 11D's table replaces this one).

| Reviewer (Opus) | Builder (Sonnet) | Data worker (local Qwen; GPU) | Owner |
| --- | --- | --- | --- |
| Anatomy rules: winged humanoid, wyvern and bat, winged arthropod; templates: digitigrade humanoid, blob, tentacled | New families once ruled | RoboMoCap captions; then its window, verify and reviewer look | Boards: D2.1, the seven D6 v3 families, D7 human, D7 floating, the fills and lizard |
| Exam rules for the new actions (creature turn and hit, cast, dodge, shoot) and the short-clip envelope (floating punches and hits) | Recipes for the downloads below once they arrive | The visual check of D2.1's 578 queued takes | Downloads: Quaternius animal, monster and dinosaur packs; KayKit animation packs; the Sketchfab token |
| The kaiju's 100STYLE mapping (human legs onto a hock) | The measured motion checks of the Character Card once a motion model runs in D7 | D6 generate-and-judge for gap cells (11A) | The GPU go (with a 400 W cap) for M4 with D7 |
| M4's recipe and gates with D7: persona ablation, prop tokens, the archetype exam; licence registry entries for Mesh2Motion human and kaiju; the choices in `d6-v3-fills/BUILDER.md` and `SOURCE_C.md` | Composites last | | The default animation style |
| Reviewer passes on each new set, with pictures | | | |

## 11D. Reviewer rulings: fills, turn and hit rules, the benchmark, new body plans (8 December)

**Fills and the lizard set pass the reviewer** (`train/d6-v3-fills/REVIEWER.md`; each set `ready_for_owner_review`).
After the final regeneration there are 815 rows. The table counts rows; the rejections are listed in the reviewer
note.

| Set | Rows |
| --- | --- |
| quadruped hit | 94 |
| bird turn and hit | 92 |
| dragon turn | 60 |
| serpent turn | 57 |
| marine turn and die | 120 |
| kaiju turn | 60 |
| floating turn, hit and die | 180 |
| lizard walk, idle and hit | 152 |

There is no arthropod fill.

**Turn rulings.**
1. **A legged creature walks its turn.** It travels along the arc at its own walking speed (`Recipe.turn_walks`). Its
   feet are planted only where planting adds at most 20% jerk. A turn in place with sliding feet is refused.
2. **The spider and lizard turns are dropped.** By eye, the spider's feet jerk when planted and skate when not; the
   iguana's walk does not carry a turn. They return when a hand-made turning clip exists.
3. **The horse turn is fixed.** Mesh2Motion's horse turn clips leave the turning to the game engine, so their root never
   rotated. `Recipe.source_turn` gives them their 90 degrees. D6 v3 quadruped was regenerated: its 60 turn rows
   changed and 769 rows came back identical (`train/d6-v3/REVIEWER.md`, "Corrected on 8 December").
4. **Captions by size.** A turn of 135 degrees or more says "turns around, turning left". A smaller one says "turns
   left" or "turns right".

**Two new exam rules** (`resources/training/forge_motion/exam_rules.py`). They gate every edited turn and hit in
`synth.v3`, and they score T2 samples in the exam. Thresholds were set on hand-made clips only
(`d6-v3-fills/review/rule_features.json`). Lengths are in body heights (h).

- `creature-turn-v1`, for the eight creature families. The root's heading changes by at least 60 degrees (medians of
  the first and last 0.3 s). The root stays within 2 h.
- `hit-v1`, for any body. The head, relative to the root, jolts at 20 times its median speed or more and at least
  0.25 h/s. It ends within 0.05 h of where it started.

| Clips measured | n | Pass turn | Pass hit |
| --- | --- | --- | --- |
| D2.1 mocap turns | 75 | 73 | 2 |
| D2.1 mocap walks | 186 | 68 (curved walks) | 0 |
| D2.1 mocap idles | 139 | 0 | 0 |
| hand-made turns: horse (engine-driven) / people | 22 / 7 | 0 / 7 | 0 |
| hand-made hits (creatures and people) | 214 | 7 | 213 |
| hand-made idles | 403 | 8 | 0 |
| hand-made walks | 289 | 0 | 0 |
| hand-made roars | 131 | 0 | 0 |
| hand-made bites | 126 | 0 | 124 |
| hand-made punches | 8 | 0 | 8 |
| fill turns / fill hits (measured, set nothing) | 98 / 62 | 95 | 54 |

What the rules cannot do:
- The turn rule passes curved walks, so it checks that a turn clip turns. It does not tell a turn from a walk.
- The hit rule passes bites and punches, because each is one sharp jolt. The recipe's label says which one it is.

**Judged by eye, with no numeric rule:** cast, shoot and dodge, and claw and roar for people. No measurement told them
apart from their idles on the samples we have. The reviewer's contact sheets and the owner's board judge them.

**Short clips.**
- A clip with under 0.5 s of action is judged by its action's own rule, not the reference envelope (`Recipe.short_clip`).
  On a 10 to 26 frame punch the envelope's energy ratio read 0.1x and 4x.
- A short clip whose action has no rule is refused.
- Floating punches are out: they pass the numbers but thrash by eye, because the tail whips with the hip twist. Builder
  work is to damp the hip twist on floating bodies, then judge them again.

**Rule 1.3 is now enforced.** Benchmark rig 2 is Quaternius's Universal Animation Library, volume 1, and is used for
evaluation only. 42 of its performances are in Mesh2Motion's human library, and D7's human recipes used them.
- `learn/curation/benchmarks.py` names the 42 clips.
- `verify --profile d2.1` refuses a row made from one: its reference clip, its lead-in idle (now recorded in lineage
  as `params.lead_idle`) or its held-arms layer.
- The recipes that had no other source are dropped: walk_formal, jog, run (Sprint), swim, idle_torch, idle_spell,
  crouch, gesture_talk, walk_torch and run_sword.
- The sword, block and strike idles now use "One Hand Weapon Idle". The pistol idle is "Pistol_Idle_Aim". Cast has
  no idle.
- D7 human and floating were regenerated, then verified, given new contact sheets and new boards.
- Every D6 v3 and fill row was scanned: none uses a benchmark clip.
- Releasing UAL1 for training is the owner's call. The reviewer advises against it: the benchmark would then measure
  training data.

**Boards.**
- Each board folder has its own browser-storage key. D6 v3 keeps `d6-v3:{family}`, so decisions already made stay.
- "Export" downloads `<key>.decisions.json` to Downloads.
- Cards are grouped by action. Each section header shows its useful count against its pass rule.
- A button marks every undecided card useful.
- All boards are listed, with their paths and pass rules, on `train/REVIEW.html`.

**New body plans** (rulings; the templates and generators are builder work, judged with pictures first).

| Body | Ruling | Motion source |
| --- | --- | --- |
| winged humanoid: angel, demon, fairy, gargoyle | new family `winged_humanoid`. It has two arm chains, two leg chains and two wing chains, so the anatomy rule stops reading it as a bird. Its actions are the humanoid ones plus take_off, fly_flap, glide and land. | humanoid motion with a wing layer grafted at the shoulder blades (dragon and bird wing clips: fold, flap, glide) |
| wyvern, bat | stay `bird`: two legs and wings, no arms. The words are persona captions, and size comes from the body bank. | bird clips now; dragon wing clips on bird legs later |
| winged arthropod: wasp, dragonfly | stays `arthropod`: six legs wins. The wings are an extra chain. | spider clips plus a procedural wing beat |
| werewolf, minotaur, satyr | a humanoid template option, `digitigrade`. A hock joint goes between shin and foot, and the family stays humanoid. | human motion through the hock, mapped as on the kaiju (below) |
| slime, blob, elemental | new family `blob`: a core and 4 to 8 radial joints, no limbs. Actions: idle, move (hop or slide), hit_react, die (melt). | procedural squash, stretch and spring chains |
| octopus, kraken, jellyfish | new family `tentacled`: a core and four or more radial chains of three or more joints. Actions: idle, swim, grab, hit_react, die. | procedural travelling waves on spring chains |

**The kaiju's 100STYLE mapping** (reviewer design; builder implements; trial of 8 styles on 4 rigs, with sheets).

| Kaiju part | Driven by |
| --- | --- |
| pelvis and spine | the human pelvis and spine rotations relative to the human's rest, added to the kaiju's own forward-leaning rest |
| thigh, calf | the human thigh and calf |
| ankle (the hock segment) | the human foot |
| foot | the human toe, so the kaiju stands on its toes as the human stands on the ball of the foot |
| arms | the human arms at half amplitude (small arms) |
| neck and head | the human neck and head |
| tail | no human source: a spring chain driven by the pelvis, as on D6 v3 kaiju |

- Rest offsets per joint come from the two rest poses, as `ROLE_MAPS` and `CHAINS` do now.
- Feet are planted at the contacts measured on the human, with the jerk gate.
- Time scales by the Froude rule on leg length (`deliver.retime_for_size`), so a kaiju's stride is slower.
- A clip is accepted by the creature-v2 walk rule, the envelope against its human source, and the style's measured
  signs (`fits_style`). The caption carries the style ("A kaiju stomps forward angrily").

**Licences.**
- In use:
  - Mesh2Motion rigs, animations and rigged meshes: CC0. Not its share-alike mesh variants, and not the 42 benchmark
    clips.
  - 100STYLE: CC BY 4.0. The credit travels in each row's `rights` record.
  - Quaternius: CC0. Its clips reach us through Mesh2Motion's human library.
  - psx-lowpoly: CC0, per its itch page.
- Not used for training yet: KayKit (CC0), for the exam cast and part labels only.
- Never bundled: share-alike or non-commercial content, and assets of the kind the owner's rule excludes.

**Work assignments on 8 December.** The current intake and release tasks are in 11E.

| Reviewer (Opus) | Builder (Sonnet) | Data worker (local Qwen; GPU) | Owner |
| --- | --- | --- | --- |
| Pictures of each new family's first trial; exam rules for blob, tentacled and winged humanoid after them | Templates and generators: `winged_humanoid`, `digitigrade`, `blob`, `tentacled`; the kaiju's 100STYLE trial | RoboMoCap captions, then its window, verify and reviewer look | Boards: decided 9 December by the reviewer on the owner's delegation (11E, "Board review") |
| M4 gates once the boards are in (plan.md, M4) | Damped hip twist for floating punches | The visual check of D2.1's 578 queued takes | Downloads: Quaternius animal, monster and dinosaur packs; KayKit animation packs |
| Reviewer passes on each new set | Recipes for the downloads once they arrive | D6 generate-and-judge for gap cells (11A) | The GPU go (400 W cap). Decided 9 December: keyframed default style; UAL1 stays benchmark-only |

## 11E. Release corpus and contact data (9 December)

The training data should record which rows share a performance. Two consequences follow:
- A clip moved onto 30 bodies is one performance, not 30, so its training weight should reflect that.
- A held-out test can then measure an unseen rig, an unseen performance, or both.

`go t2-any --release` builds that selection from the chosen datasets (`forge_motion.release`, into `train/releases/`). It:
- gives each row a performance ID that survives crops, mirrors, retimes, retargets and edits;
- records lead-ins and layers as contributors;
- moves held-out performances to test, without leaking them through a lead-in or layer;
- drops exact copies, rows on a frozen exam rig and benchmark contributors (rule 1.3);
- drops rows whose text matches one of the 100 open prompts;
- weights each row `1/sqrt(n)`, where `n` is the rows its performance has in its family and action cell.

`--balanced-sampling` uses those weights; M4 compares it with uniform windows. The selection needs no approval of its own:
it is refused while any source board is short of `ready_for_training`.

**Findings and what was done** (the CPU data audit, then the reviewer and builder passes of 9 December):

| Finding | Done |
| --- | --- |
| Five exact-copy pairs in D6 v3. Retimes rounded to the same frame count, and a tail sway did nothing on a tail-less rig. | The generator refuses a repeat on the same rig and `verify` checks it. Quadruped, serpent and arthropod were regenerated. |
| 490 mirrored D7 rows named the wrong hand for their held item. | `props_for_clip`. The human set was regenerated, so a build corrects nothing now. |
| UAL2 Standard: 39 of its 43 clips are performances that Mesh2Motion's human library also carries, and D7 already uses them. The match was checked by name, frame count and hand path. | `benchmarks.UAL2_IN_MESH2MOTION` gives each pair one performance ID. Only 3 are new: Idle_No, Sword_Heavy_Combo and TreeChopping. |
| UAL2's takes are on benchmark rig 2, with the same 65 joints and rest pose as the UAL mannequin. Its 9 intake windows were in validation. | `release.skeleton_key` matches frozen exam rigs by structure, not file hash. Those rows are excluded (rule 1.3). |
| The SceneView dragon's licence came from a demo app's page. | The author's Sketchfab page ("Animated Dragon Three Motion Loops", LasquetiSpice) shows CC BY 4.0, with no other restriction. Attribution is recorded with the asset. |
| Animal Pack rigs carry IK controllers as extra roots. | `load_export(main_root_only=True)` gives 152 takes in `train/forge-animals-20261209/`. |
| UniML3D Objaverse rows have mixed item rights (458 rows). | Excluded until each item is cleared. |

**Today's selection at 120 frames:** 13,660 train, 2,340 validation and 2,364 test windows, covering all 104 existing
family and action cells. The frozen-exam search found:
- zero matches to D5's hashes, recorded UAL1 sources or the open prompts;
- on a sample of saved test windows, 66 passed the rules, 10 failed and 93 need visual review.

The failures include walk, idle and trot. Check them before using those motions as references.

**The 92-window intake** (`train/forge-curation-20261208-v1/review-corpus/`) awaits the owner's board:
- Six RoboMoCap walks are straight; six others drift or turn.
- The KayKit chop needs a work caption, not a weapon one.
- Similar rotation tracks across the monster rigs may be one performance; check that before giving them separate IDs.
- Its UAL2 rows now fall out by the rig rule.

**Data work in order.**

| Order | Task | Done when |
| --- | --- | --- |
| 1 | The owner's boards (`train/REVIEW.html`), then `go t2-any --release` builds the selection. | Every source is `ready_for_training`. The selection's audit has counts per family, action, source and performance, and no held-out performance has a training relative. |
| 2 | The 92 intake windows. For a short attack, guard, cast or reaction, use D6/D7's lead-in and recovery from the same rig, keep the event timing and mark the active interval. | Review renders and measured checks. The manifest keeps parent performance IDs and counts the windows that M4's 4 s cache can use. |
| 3 | Data already on disk: Animal Pack windows and labels; Labrador windows by measured gait with a whole-take holdout; RoboMoCap's 1,836 carry and lean takes, checked against their object tracks. | Labels, holdouts and a board for each. |
| 4 | Independent takes for the thin cells, kept out of training until the test takes are set aside. These cells are: sword attacks with a mounted shield, guard and recovery, one-handed staff carry, staff-assisted limping, and dragon take-off, banking and landing (48 windows each, from one performance). | Source receipts, and held-out takes set aside before any variants are made. |

Contact annotations (grip, plant and release frames) wait until the props and contacts trial is scheduled (plan.md,
"Props and timed contacts", parked until after M4).

### Builder pass on the review (9 December, afternoon)

| Work | Result |
| --- | --- |
| Mirrored prop hands, fixed at the source | The D7 human set was regenerated with `props_for_clip`: 490 mirrored rows that said "right hand" for an item in the left now say left, and 168 captions changed. All 2,442 rows kept their motion. A new release build corrects none of them. |
| Exact copies | The generator refuses a variant whose motion matches another on the same rig (`same motion as ...`), and `verify` refuses a repeat (`motion_sha256`). D6 v3 quadruped, serpent and arthropod were regenerated: the five copies the audit found are gone (the arthropod action cap then cut four more rows), and every other row kept its motion. |
| One approval | `go t2-any --release` builds the selection of the chosen datasets itself and refuses while a source board is not `ready_for_training`. The separate release approval is gone. |
| Animal Pack | The 12 rigs have IK controller chains as extra roots. `load_export(main_root_only=True)` keeps the main chain, whose legs are baked, and folds the controllers' skin weights into the nearest kept bone. 152 takes (the GLB holds every action twice) are converted in `train/forge-animals-20261209/`, with a contact sheet. Windows, labels and a board are still to do. |
| Floating punches | Back, with the pelvis twist damped to 0.3 (`Recipe.damp`) and judged as a short clip. The smoke tail now hangs steady. |

**Kaiju 100STYLE trial** (`d7-characters/try-kaiju-style/review/trial.png`): the role map of 11D (human thigh, calf, foot, toe
to the kaiju's thigh, calf, ankle, foot) retargets six styles mechanically through `reference.to_rig`. It is not a dataset yet:
the 100STYLE windows are 8 s and curve and turn, so each needs cropping to a straight 4 s walk (the walk rule), the tail
(no human source) comes out in a wide loop, and its rows must carry 100STYLE's CC BY 4.0 rights, not the generator's CC0 line.

The trial was rebuilt as a dataset on 9 December ("Kaiju walking styles" below).

### Board review (9 December, evening)

The owner delegated the clip-by-clip board review to the reviewer: 4,029 clips on 19 boards. His own marks (D2.1
dance, all useful) and his three answers (keyframed style by default; UAL1 stays benchmark-only; GPU jobs wait) are
kept as his. Evidence: `train/board_review/` (measurements of every clip, one sheet per action, the flagged clips,
verdict files and `apply_summary.json`).

**Method.** Every clip was measured (lowest point, floating, height drift, foot slide, one-frame jumps, jitter,
motion), flags were compared within each action, and every action sheet (each clip at 4 moments, side and front) was
looked at. A flag became a verdict by its size, checked against GIF frames around the event.

**Generator defects found and fixed** (`learn/synth/v3.py`, tests in `test_synth_v3.py`, each shown to fail without
its fix):
- A clip was raised by its deepest frame, so one dipping frame left the rest floating: D7 get_up stood 0.11 h above
  the floor, the quadruped stand-up 0.12 h, arthropod legs 0.12 h. Now only the frames under the ground are raised,
  eased over 0.2 s; a grounded clip that floats is set down (not take-offs or landings).
- A tiled cycle carried its height step into every repeat: the gallop rose 0.17 h in 4 s, run_ninja sank 0.14 h.
  Now only the travel carries.
- Every D6 v3, fill, lizard and D7 set was regenerated with the same seeds and verified: 14 of 17 sets changed motion,
  no row was lost but 6 D7 human variants, and the arthropod set gained 15 accepted variants.

**Verdicts.**

| Board | Failed actions | Rows rejected |
| --- | --- | --- |
| D2.1 | sit, crouch, attack_strike, get_up, fly_flap, fall, attack_thrust, dive: windows that miss the action (a walk before the sit, a rise out of a crouch, ACCAD attack windows standing still), bodies captioned with the wrong family | 445 of 18,693 |
| D7 human | walk_cautious (the right knee turns 17 then 43 degrees in two frames, under the 50 degree pop repair), gesture_help (hand and finger snaps) | 56 of 2,436 |
| D6 v3 arthropod | walk_forward (4 variants sprawl flat with the body on the ground) | 43 of 328 |
| other 15 boards | none | 14 single clips |

Rejected rows carry `review: {status: rejected, reason}`; the release excludes them ("source board review"). The
intake (`forge-curation-20261208-v1/review-corpus`) stays `ready_for_review`: 19 KayKit windows sink under the floor,
the monster rigs repeat one performance (one performance ID), and its 9 UAL2 rows are rejected by rule 1.3.

**Release.** `train/releases/t2-any` is `ready_for_training` with no source waiting: 18,435 train, 3,203 val and
3,003 test windows; 458 rows excluded for release rights and 459 by the boards.

**Follow-ups.** Pop repair for one-frame knee and chain snaps (builder); D2.1 re-windowing of the rejected actions
(reviewer rule, data worker); the intake fixes (data worker); the arthropod flat-legged rigs.

### Builder pass (9 December, night)

The owner asked for all builder and data work now, leaving only the GPU. Evidence: `train/board_review/`.

| Work | Result |
| --- | --- |
| Leg snaps after planting | `reference.repair_snaps` eases a leg joint's step above 20 degrees and 3x its 90th percentile, after `plant_contacts` in walks. Walk knee steps fell from 49 to 20 degrees, but walk_cautious still swings the leg through in a few frames: the two-bone IK flips the knee. It stays rejected; the guard belongs in `articulation/ik.py` (reviewer). |
| Blends across large pose changes | `chain` lengthens a blend so no joint turns faster than 300 degrees a second on average (cap 1 s). gesture_help's two-arm clips still drop the arms faster than its one-arm clips; it stays rejected. |
| Spider walk | Kept off L1 rigs (`Recipe.levels`): L1 legs end at the tibia, and planting those tips splayed every L1 walk flat. Six L2/L3 walks still drag a foot at walking speed (contact missed on eight legs); the walk stays rejected. |
| Regeneration | All 17 synthetic sets again, same seeds, each verified; the boards rebuilt and decided by the same rules (`apply_summary.json`). |
| Intake | KayKit does not sink: its "root" control bone sits under the floor while the feet stand on it (the 19 earlier rejections were wrong and are withdrawn). The monster Duck, Wave, Idle and Flying_Idle clips are one performance each on 7-11 bodies (speed curves correlate 0.98-1.00): each is now one group in one split, with one extra Duck and one extra Wave body cut for the 15% cap. KayKit's Tools Chop and Chopping now say "chops wood with an axe". Verify passes; 81 rows kept, the 9 UAL2 rows rejected by rule 1.3. It is not in the M4 recipe; adding it is the reviewer's call. |
| D2.1 rejected actions | A measured proposal (`rewindow_proposal.jsonl`, sheets `rewindow__<action>.png`): sit 43 of 234 windows show the pelvis dropping, crouch 22 of 76, get_up 20 of 36, fall 7 of 11, attack_strike 44 of 54, attack_thrust 4 of 6, fly_flap 12 of 12 (too loose: two wing-held clips pass), dive 0. The pictures support get_up and fall fully, sit and crouch mostly. The rule is a measurement definition, so the rows stay rejected until the reviewer confirms it. |
| Animal Pack | `load_export(drop_unweighted_leaves=True)` drops IK pole targets and re-roots a skinless control root at its one child (tests in `test_any_motion.py`). 40 windows from 35 takes verify (`forge-animals-20261209/d21`, `ready_for_review`); 90 takes still fail `below_ground`: the legs end at the lower-leg bone with no hoof joint, and gallop tails swing 0.3 h under the floor. How to ground such rigs is a reader decision (reviewer). |
| Not started | The kaiju's 100STYLE styles and the four new families (winged humanoid, digitigrade, blob, tentacled): multi-hour builder work each. |

The release `train/releases/t2-any` was rebuilt: 18,436 train, 3,208 val and 2,982 test windows, `ready_for_training`.

### Reviewer pass (9 December, late)

| Item | Ruling and result |
| --- | --- |
| Plant release (`articulation/ik.py`) | The walk_cautious "knee snap" was the plant release: at the end of a long stance the locked foot sat 0.2 h behind its animated place and came back in 3 frames. Entry and release now ease so the correction moves at most 2 leg lengths a second, up to 12 frames and never more than half the swing to that foot's next contact (a longer release made a trot's foot drift along the floor at 3 h/s). Tests in `test_synth.py`, each shown to fail without its part. walk_cautious improved but 6 of 24 clips keep a snap: it stays rejected. |
| Snap and jitter rules | A snap must be a one-frame spike (3x its own neighbouring frames) and faster than anything in its own reference clip (a sword combo keyed at 0.66 h a frame is the source's style). Jitter needs accelerations that reverse frame to frame, against the action's own median (a walk's foot strikes reverse too). Sliding counts only for a foot on the floor at least 20% of the time (a swinging spider foot brushing the floor is not a slide). gesture_help (smooth fast arm drops), the spider walk and strike_sword pass under these rules. |
| D2.1 re-windowing | Confirmed for sit, crouch, get_up, fall and attack_strike: the window contains its action (pelvis drop or rise, a falling speed, a hand speed), checked on 12-window sheets per action (sit 11 of 12, crouch 10 of 11, attack_strike 10 of 12, get_up 11 of 11, fall 7 of 7). 136 windows return to training. attack_thrust and fly_flap stay rejected (uniml3d-objaverse, excluded for rights anyway; the fly_flap rule passed wing-held clips), dive stays rejected. |
| Intake | Joins M4's recipe (`go.py`, `train/forge-curation-20261208-v1/review-corpus`): every source is commercial (KayKit CC0, Quaternius CC0, RoboMoCap CC BY 4.0), its board passed after the corrections, and it adds weapon attacks, blocks and casts on new bodies. `ready_for_training`; skip it with `--skip-datasets review-corpus`. |
| Animal Pack | Not in M4. The visible legs and hooves move in IK controller chains (`IKFrontLeg`, `FF`, `FFB`) that a rotation-only skeleton cannot carry; a sole joint riding the lower leg missed the true hoof by 0.2-1.4 units (up to 0.4 h), so it was not kept. Fix: bake the IK into the deform bones in the Blender export (visual keying), then convert again. |

**Release.** `train/releases/t2-any`, 19 datasets: 18,647 train, 3,234 val and 2,986 test windows, `ready_for_training`;
458 rows excluded for release rights and 265 by the boards.

### Kaiju walking styles (9 December, late night)

The kaiju's 100STYLE mapping (11D) is built: `train/d6-v3/kaiju-style` (`scripts/build.py`), `ready_for_training`, in M4's
recipe.

| Step | Result |
| --- | --- |
| Crops | From every accepted 100STYLE walk_forward window, the straightest 4 s (heading change < 15 degrees, drift < 0.08 h, travel > 0.8 h): 47 takes. D2.1 labels most 100STYLE styles "neutral" (its style vocabulary is small), so 10 styles remain. |
| Mapping | Role map `100style/human` (`reference.py`): human thigh and knee to the kaiju's thigh and calf, the foot to the hock, the toe to the foot; no tail source (rest plus the generator's sway). Retargeted rest-relative (`retarget(relative=True)`, `RELATIVE_RIGS`): aligned bone to bone, the kaiju stood upright like the person with its tail hanging to the floor. Test in `test_synth_v3.py`. |
| Variants | 30 kaiju rigs, 2 per style, retimed x1.15-1.45 (a big body walks slower). 439 of 600 pass: the cat and zombie walks fail the walk rule on every variant (too slow once retimed) and stiff on half. 8 styles: neutral, chicken, dinosaur, quail, limp, proud, sad, stiff. |
| Rights and splits | Rows carry 100STYLE's rights (CC BY 4.0 and its attribution; `v3.run(rights=...)`). Each row names its take (`100style/human:<take>`), and the release maps it to that take's own performance (`release.TAKE_RIGS`), so a take used on people and on a kaiju sits in one split. Under one ID per rig, all 435 rows had gone to test. Test in `test_motion_cache_split.py`. |
| Board | Screened and judged by the board rules: every style passes; 4 proud walks rejected (feet slide). |

**Release.** `train/releases/t2-any`, 20 datasets: 18,992 train, 3,277 val and 3,033 test windows, `ready_for_training`.

**Travel captions (10 December).** The kaiju styles keep their 100STYLE root path, but said "A kaiju walks like a
chicken.", D2.1's wording for a walk in place, with `in_place: true`. The generator now records a travelling source's
own travel (`source_travel_h_s`): the caption says "forward" and the row is not in place. Regenerated with the same seed
(`scripts/regen_travel.py`; the reviewed copy is `kaiju-style-v1-backup`): all 439 clips' motion is identical to the
reviewed copy, the board's four rejections are applied again by row id, and no row is in place. Rest-relative retargeting stays the kaiju's (`RELATIVE_RIGS` is now keyed by target family).

### Persona styles (10 December, night)

Run 7's character exam asks "An ogre walks forward." on the base body, and D7 never said a persona there: a persona
caption went only on a body the archetype has. `train/d7-characters/persona-style` (`scripts/build.py`) puts the
archetypes' 100STYLE seed styles on the body bank, base and woman included, with persona captions
(`Recipe.persona_any_body`).

| Step | Rule |
| --- | --- |
| Crops | Every accepted 100STYLE walk_forward window of a seed style, straightened, then its straightest 4 s (heading change < 15 degrees, drift < 0.08 h, travel > 0.8 h); idle windows, their first 4 s; crops of a take 2 s apart. 100STYLE's performers walk circles (up to ~45 degrees a second; 13 of ~300 forward windows hold a straight 4 s, the neutral style none), so a window is straightened first: each frame's body turned about the vertical by its path's slow turn (travel heading over 1 s), its steps re-laid along the first heading; at most 180 degrees is taken out of a crop. 53 walk crops of 20 styles, 102 idle crops. |
| Recipes | One per (archetype, style, action), persona on any body: bodies base, woman and the archetype's own; retime 0.95-1.05, so a style keeps its speed and cadence. Persona captions: the archetype's verb and the plain verb ("An ogre lumbers forward.", "A troll walks forward."). |
| Retarget | Aligned bone to bone (rest-relative was the kaiju's and hung a zombie's forward arms). On people, planting is not kept where it pulls a foot over 0.1 h further from the root (`reference.to_rig`): a dragged foot read as a contact and was pinned until the leg was straight. A kaiju keeps planting (its foot slide doubled without it). |
| Signs gate | Against 100STYLE's neutral style moved onto the same rig: a walk is kept when it differs from the neutral walk the archetype's way (its main style's forward-walk signs, the exam's contrast rule), an idle unless it differs against its own style's idle signs. 1,435 generated, 177 dropped (elf 47 of 72 measured walks, elder 47, ogre 33, noble 24), 1,258 kept. |
| Rights and splits | 100STYLE's rights (CC BY 4.0 and its attribution). Rigs are seeds 600-651 (D7's are 100-138, the exam's 9001); the last tenth go to val and test. Each row names its take, so the release puts a take's people and kaiju in one split. |
| Board | `board_review/persona_board.py`: the 9 December rules on this board alone. 969 cards, 43 actions, every action passes; 2 clips rejected (an elder's walking-stick walk on one rig: a joint snaps 0.36 h in a frame). Sheets looked at: zombies hold their arms forward, heavy walks their arms out, crouched walks stay low. 1,256 rows accepted, `ready_for_training` (reviewer, board review delegated by the owner). |

The forward-walk signs are now measured on forward walks (`archetypes.OWN_SIGN_ACTIONS`): pooled with backward and
sideways walks, the lean and foot strike flipped with the direction, and 100STYLE's own forward Heavyset walks fitted
the ogre 0 of 5. `resources/registry/archetype_signs.json` is regenerated from the same quality file.

Not started: the four new families (winged humanoid, digitigrade, blob, tentacled). Each is a new template rig, generator and
recipes; blob and tentacled have no reference motion to move.

## 12. Handoff to training

When a dataset reaches `ready_for_training`, the training step in `docs/plan.md` takes over ("Training roadmap"):

- **D1.1:** M1 and M2 (D1 is superseded);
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

**Next (5 December): the D1.1 board, D5, and tidying.**

> Read sections 0, 1 and 6 of `text2model-forge/docs/data-curation-plan.md`, then do three things.
>
> 1. **D1.1 board, section 7A.6.** D1.1 is already rebuilt and verified in
>    `C:/Users/oneye/t2mf-native/train/t2-loco-data-v1.1/`; read its `REPORT.md` first. Do not change
>    `pipeline_convert.py`, `checks.py`, `pipeline_window.py`, `verify_dataset.py`, the thresholds or anything in
>    `src/`. Build the board for the five sections in 7A.6, with the reference strip and a top-down root path on
>    every card. Open every card image yourself and write `visual_review` per row and a verdict per section in
>    `REPORT.md`. Write `ATTRIBUTION.md`, and put the paraphrase sets of `paraphrases_v1.json` on the board for
>    approval: 5 per action, without `march_in_place`, which has no rows. Run `verify_dataset.py`; if it passes,
>    set the status to `ready_for_review`, otherwise to `blocked`, listing the errors (rule 1.13).
> 2. **D5, section 11,** into `C:/Users/oneye/t2mf-native/train/exam-set-v1/`: the rigs, prompts, seeds,
>    `exam_set.json` with hashes and the `excluded_hashes` list. Leave out the UniMate baseline; the training
>    step adds it.
> 3. **Tidy, rule 1.15.** Move your `tmp_d11_*` files, `tmp_02.asf` and `tmp_02_1.amc` from
>    `C:/Users/oneye/Documents/for fun/` into `t2-loco-data-v1.1/_scratch/`.
>
> Reply with the board's path, the counts per section, every card you judged wrong (row id and one sentence) and
> the D5 file list. Stop there. Data curation only: no training, no GPU, no changes to
> `resources/training/forge_motion/`, no commits, and no AI attribution anywhere. If anything reads outside the
> expected ranges of section 4.5, or looks impossible, stop and report it (rule 1.11); do not work around it.

**D2.1, next after D1.1's board, when the owner says (the pipeline is built: 8.0a, "D2.1 pipeline"):**

> Read sections 0, 1, 4.5, 4.6, 6, 8 (start with 8.0a: its source list, "D2.1 pipeline" and "For the reviewer")
> and 8A of `text2model-forge/docs/data-curation-plan.md`. Build `C:/Users/oneye/t2mf-native/train/t2-motion-data-v2.1/`
> from the D2.1 sources only; keep `t2-motion-data-v2/` unchanged as the record.
>
> 1. Download each source into `<run>/sources/<source id>/` (100STYLE: `100STYLE.zip` only, not the labelled zip).
>    For Edinburgh, Adult2Child and the motion-matching data, first confirm the licence at the source and record
>    it in `sources/<id>/LICENCE.md` with the URL; skip a source whose terms you cannot confirm (rule 1.2).
> 2. Run the commands of 8.0a "D2.1 pipeline" in order: convert each source, gate the humanoid sources, run
>    `rights`, then `window --profile d2.1 --prepare-reading`.
> 3. Read every batch in `reading/` yourself, as `reading/INSTRUCTIONS.md` says, and write `caption_ai.jsonl`.
>    Never copy the keyword candidates as your answer. Check 3 objects of `rights_handcheck.json` by hand on
>    their Sketchfab pages and record what you saw (rule 1.11).
> 4. Run `window --profile d2.1`, then `verify --profile d2.1`, then `coverage`. Look at the rendered windows of
>    every `review_queue.jsonl` entry and every `visual_required` action under 200 rows (8.3); write your verdicts.
> 5. Stop at `ready_for_review`. Reply with the counts by family, source, action and split, the reading
>    agreement rate, the review queue by reason, the dropped takes by reason, every cell under its 8A target, and
>    the v2 → v2.1 differences.
>
> Same limits: curation only, no GPU, no changes to `src/` or thresholds, no commits, no AI attribution. A check
> that fails or cannot be run is a stop and a report (rules 1.9–1.15).

**D6 pilot (the tooling is built; 11A). Done 5 December, `d6-pilot-v1/REPORT.md`.** The owner's board failed the
judge (11A item 8), the builder round of item 9 is built, and the reviewer ruled (item 10). **Pilot v2 waits on the
builder's work for item 10 (leg hinge ranges, poses, style checks, `--no-styles`) and the reviewer's look at the
pose renders.** Then use this prompt with these changes:
- the work folder is `d6-pilot-v2/`;
- step 2 also reports the style score; if `style.fit` is false, add `--no-styles` to step 3 (11A item 10, ruling 4);
- step 3 is `run --cells quadruped:trot,humanoid:attack_strike,humanoid:shoot_bow --per-cell 30`, so archery is
  tried too.

> Read sections 0, 1, 6, 8A and 11A of `text2model-forge/docs/data-curation-plan.md`. Work in
> `C:/Users/oneye/t2mf-native/train/d6-pilot-v1/`, from the repo with its virtual environment. Check first that
> LocalDeploy answers at `http://127.0.0.1:8000/v1` and that nothing else holds the GPU (no training, no Strata).
>
> 1. Run `python -m text2model_forge.learn.synth examples --out <run>/examples`; every example must pass.
> 2. Run `python -m text2model_forge.learn.synth calibrate --out <run>/calibrate`. If it exits 1, stop and report
>    `calibration.json`; do not run the pilot with an unfit judge.
> 3. Run `python -m text2model_forge.learn.synth pilot --out <run>/pilot --per-cell 50` with the default models.
>    If it stops with a 503, report the reason it printed, wait, and run the same command again: it resumes.
> 4. Run `python -m text2model_forge.learn.synth board --out <run>/pilot`.
>
> Do not change anything in `src/`, the schema, the rubric, the thresholds, the models or the round budget.
> Open 10 accepted and 10 rejected GIFs yourself and say in one sentence each whether you agree with the loop. Set
> `status.json` to `ready_for_review`. Reply with the acceptance rate per cell, the mean number of rounds, the
> five most common issues with three examples each, your 20 opinions and the board path. Curation only: no
> training, no commits, no AI attribution.

**D1.1 first attempt (4 December, kept for the record).** This prompt produced attempt 1; see section 0 for what
went wrong.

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

## 14. Release data (11 December)

Phase R1 of [plan.md, "Next: trained models on Hugging Face"](training-log.md#next-trained-models-on-hugging-face-11-december).
It prepares the data the release models train on and the datasets we publish. It ends at `ready_for_training` for
the release selection, and at `ready_for_owner_review` for each published dataset. Like the rest of this plan, it
makes no calls to the local 9B; the D6 loop keeps its exception (11A).

**R1.1 Rights audit, row by row.** For every row of the release selection (`train/releases/t2-any`), the audit writes
its source, licence text, licence class and whether it may be redistributed. Sources on 11 December, D2.1 part:

| Source | Rows | Licence | Train | Redistribute |
| --- | ---: | --- | --- | --- |
| 100STYLE | 4,921 | CC BY 4.0 | yes | yes, with attribution |
| AIST++ (3D keypoints only, fitted without SMPL) | 3,916 | annotations CC BY 4.0 | yes | yes, the fitted motion with attribution; never the videos or music |
| CMU Graphics Lab | 3,691 | free use, may be in products, not resold | yes | yes, free of charge, with the no-resale terms stated |
| SAM (BVH only) | 2,660 | CC BY 4.0 | yes | yes, with attribution |
| Adult2Child (Kinder-Gator 2.0) | 2,598 | CC BY 4.0 | yes | yes, with attribution |
| UniML3D, Objaverse subset | 458 | per object | only rows whose object is CC BY or CC0 | the same rows |
| ACCAD Open Motion | 349 | CC BY 3.0 | yes | yes, with attribution |
| Motion-matching environment | 100 | CC BY 4.0 | yes | yes, with attribution |

The D6 and D7 rows (synthetic from CC0 references, and 100STYLE styles) inherit their references' terms. The audit
refuses any row with a missing or non-✅ licence, any share-alike or non-commercial source, and any SMPL, SMPL-X or
MANO path (rule 1.1 and the dataset survey). It writes `ATTRIBUTION.md` and `licences.json` from the rows, not by
hand.

**R1.2 Thin cells.** Run 9's cache, after relabelling, trained on: fall 3, wave 6, crawl 6, crouch 8, trot 22,
dodge 25, bow shot 26, sleep 27, gallop 31, thrust 33, gun shot 33, claw 33, cast 39, lie 39. Target: at least 100
train clips per core cell, from at least 3 performers or sources, with synthetic clips at most half of a cell. Fill
order, per 8A: another ✅ source (RoboMoCap, confirmed CC BY 4.0; BONES-SEED if its owners say yes); Mesh2Motion CC0 recipes
times persona variation (as D7); the D6 loop for creatures; own capture last. Every new clip goes through the measured
relabel, its action rule and a board.

**R1.3 Style tags.** Every row gets a structured `style`: the 100STYLE style name, the persona archetype, or `plain`.
This is the label the model's style input reads (plan R2). Rows whose style is unknown are marked `unknown`, never
guessed.

**R1.4 Published datasets.**

- **Curated motion:** the redistributable rows, as BVH and npz files with a parquet index (row id, source, licence,
  action, caption and paraphrases, style, family, rig, measurements, split).
- **Synthetic creatures:** D6 and D7.
- **The benchmark:** the frozen exam rigs, prompts, rules and scorer, and the open-prompt exam.

Each gets a contact sheet per action cell, a card (sources, licences, how rows were selected and checked, known gaps)
and a verify script that recomputes its counts and hashes. Private paths and machine names are scanned out.

**R1.5 Gate.** The reviewer runs 6A on the release selection and on each published dataset, with pictures. The
owner's board covers the newly filled cells. Then `ready_for_training`, and `ready_for_owner_review` for publishing.

**Done, 11 December (reviewer, under the owner's "go full ahead, don't stop"; boards decided by the reviewer).**

- **RoboMoCap** (`train/t2-robomocap-v1`, `ready_for_training`). The reviewer read its 288 task texts once each
  (`scripts/reading.py`; the data AI's reading step, done by the reviewer). New in the window step: a reading may say
  `measured` (a take that walks, stops and turns: each window labelled by measurement; RoboMoCap may give walk, run,
  turn and idle, reviewer ruling in `MEASURED_ACTIONS`), and may give a `phrase` and held items, so a carrying walk is
  captioned "A person walks forward, carrying a box in both hands." and carries the box token. 17,289 windows, 10,096
  of them 4 s: walk forward 6,067 (2,856 with a phrase), jump 848, walk backward 768, dance 432, strafe 331, kick 318,
  turn 216, sit 183, crouch, punch and wave 150 each, throw and bow draw 126 each, idle 125. Sheets showed some windows
  of repeated sit-and-stand takes standing most of the time, so every sit, crouch, jump, kick, punch, throw, bow-draw
  and wave window must show its action, measured (`scripts/evidence.py`); 381 of 4,138 are marked rejected. Dodge and
  charades stay in the review queue (276 takes): no keyword or rule confirms them.
- **Synthetic fills** (`train/r1-fills/<family>`, `ready_for_training`): trot 80, gallop 80, breathe fire 80,
  slither 80, serpent strike 80, tail swing 80; for people thrust 160, get up 159, gun shot 86, lie 79, cast 75,
  claw 80, wave 80. Verify passed on each; the sheets read as labelled.
- **Still thin:** crawl and fall (no recipe, no source); dodge (RoboMoCap's takes unconfirmed).

## 15. Packs-v1: the animals and characters that never trained (16 December)

`train/packs-v1/` holds 11 sets, all `ready_for_training`. Rebuild with `scripts/build.py [set]`, draw with `scripts/sheets.py`.

| Set | Windows | Source movements | From |
| --- | ---: | ---: | --- |
| quadruped | 1,079 | 133 | Quaternius and poly.pizza (CC0, CC BY), Sketchfab animals cleared by hand (CC BY); trots made from their walks |
| dog-capture | 596 | 16 | A captured Labrador (Lifelike, CC BY 4.0) |
| people | 773 | 90 | KayKit (CC0), Quaternius characters (CC0, CC BY): thin actions only |
| slither, swim | 239, 240 | 239, 240 | Procedural (`synth.trails`) |
| land-bird, land-dragon | 85, 119 | 85, 119 | Procedural approach, flare and touchdown onto a library stand |
| kaiju, arthropod, bird, marine | 80, 50, 36, 60 | 8, 5, 3, 3 | Quaternius, poly.pizza, Sketchfab |

**How a file becomes rows.** `creature_packs` reads the GLB, keeps one tree of real bones, turns it to face −y and reads its legs, head and tail from
its shape (people: from their bone names). `synth.packs` cuts one true cycle, measures the travel from the feet that stand, carries it onto generated
skeletons with each foot on its own path, and judges every window. One animation is one performance, whatever bodies or files repeat it.

**Rulings.**

- Planting is off for these walks: the contact test read 75–100% stance on clean cycles and pinned feet across steps.
- Refused by a rule made from the sheets: kneeling front legs; a body that ends its death with the hips over 0.2 body heights up; a crawl whose arms or
  legs hang. Round game bodies lie with their hips high, so 57 of 112 deaths, 30 of 32 get-ups and 20 of 24 crawls went.
- Refused by eye: upright insects, a hopping rabbit, rolls, slams, dragon and bat imports, the three-bone cobra.
- People's walks, runs, jumps, punches and kicks from cartoons are left out: our captures of them are better.
- **Never used:** Mixamo skeletons, and Quaternius's Universal Animation mannequin, which is the exam's own rig.
- Gobkit (412 CC0 models) was rejected: about 100 animals share one animation and their legs have one bone.

**RoboMoCap's split** is by performer: validation `huruoxuan`, test `xiaobo`, the rest train (`t2-robomocap-v1/scripts/resplit.py`; the old files are kept
as `*.before-resplit`).

**Which clips are one animation** (fixed 16 December, found by a test). `mark_repeats` averaged the difference over every joint, so KayKit's
block, block attack and block hit, two different jumps and left and right hit reactions counted as one performance. Now: no joint differs by
12°, or the clip names match and the whole body stays close. People went from 90 to 105 performances, quadrupeds from 133 to 142.

**A fault worth remembering.** One-shot actions froze in their last pose because the idle they return to was looked up as `Idle`, and these files call it
`Armature|Idle`. Every number passed; only the contact sheet showed it.

## Sources

- CMU Graphics Lab Motion Capture Database: [home and terms](http://mocap.cs.cmu.edu/), [FAQ: archive, units and frame rate](http://mocap.cs.cmu.edu/faqs.php)
- [ACCAD Motion Lab data, CC BY 3.0](https://accad.osu.edu/research/motion-lab/mocap-system-and-data)
- [UniML3D](https://huggingface.co/datasets/Linzhan/UniML3D) (licensing section) and [Objaverse-XL-Rigged-Animated notice](https://huggingface.co/datasets/Linzhan/Objaverse-XL-Rigged-Animated)
- [Objaverse-XL](https://huggingface.co/datasets/allenai/objaverse-xl), with per-object licences in its annotations
- [Articulation-XL2.0](https://huggingface.co/datasets/Seed3D/Articulation-XL2.0), CC BY 4.0 annotations
- Quaternius [Universal Animation Library](https://quaternius.com/packs/universalanimationlibrary.html) (CC0) and [LowPoly Medieval Weapons](https://opengameart.org/content/low-poly-medieval-weapons) (CC0)
- [Mixamo additional terms (2021)](https://wwwimages2.adobe.com/content/dam/cc/en/legal/servicetou/Mixamo-Addl-Terms-en_US-20210623.pdf), which forbid ML training
- [UniMate](https://arxiv.org/abs/2609.05415): the UniML3D data pipeline and the 24-hex object ids
