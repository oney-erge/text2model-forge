# Text2Model Forge plan

I want to describe a character, change its clothes or equipment and tell it how to move. If I replace its sword with a mace after watching the walk, I want to keep the face and the walk. I also want to open the previous version in the game.

**Start with G0.** Run the [two-second walk](design/editable-assets.md#first-assignment) on the CPU. The program accepts this edit today and the dragon preview refuses it. Carry the requested action and target through the compiler and measure the feet in the resulting GLB. The [work queue](#work-queue) sets the order for the rest of the application.

Use the hybrid method for development. Keep the Old Forge method, the new language method and their original examples available separately. The default in Studio stays in place while the comparison is open. The training queue runs independently.

## Work queue

For the 19 December 2026 revision, use the [execution design](design/editable-assets.md) for the contracts, controls and evidence. The [earlier work orders](#work-orders-19-december) supply the component tests. Use one change and one result for an overlapping assignment.

| ID and dependency | Work on the same saved asset | Evidence to close the assignment |
| --- | --- | --- |
| G0, ready on the CPU | [Compile a walk](design/editable-assets.md#first-assignment) with an arbitrary phase name. Keep the verb, part, time and contact requirements through playback. | The grounded edit passes the independent foot check. Both earlier flights retain their original checks. Unsupported instructions give a reason and leave the parent selected. |
| G1, after G0 | [Connect the program to Studio](design/editable-assets.md#one-editable-asset). Use the hinged chest and the armoured character. Reuse PE, S11 and S12. | Color, swap, retime, append and undo survive a restart. Two clients editing the same parent cannot silently overwrite each other. Each accepted change names its actual output. |
| G2, after G0 | [Transfer the movement](design/editable-assets.md#movement-on-another-body) to another rig using P4. Start with the existing skinned model. Then try an independently generated body. | Walk alone and walk, take off, fly, land and walk again on a different skeleton. Preserve the existing surface and clips. Report manual and automatic mapping separately. |
| G3, ready alongside G1: separate equipment needs the assembly, not the program editor | [Build from a picture](design/editable-assets.md#from-a-picture-to-editable-parts). Use S0, S2 through S7, S9 through S12, P2, R2 and R3 as applicable. | A new warrior and mage each retain the approved design through a prop swap and a local color edit. No duplicated weapon, bent shaft or lost hand. Check the face on the delivered file. |
| G4, after G1 and G2 | [Compose actions](design/editable-assets.md#actions-and-physical-behavior) with S1, S8, R5 and P3. Apply the same actions to the G3 bodies as they arrive. | Trigger independent clips, loop and transition in either root mode. A chest opens about its hinge, a shield stays mounted and cloth moves without pulling the arm. Test a robot and a different quadruped. |
| G5, after G1 | [Connect the text editor and optimizer](design/editable-assets.md#text-and-repairs) to supported operations. Add G2 to G4 capabilities as each passes. | Unseen wording produces the requested change in the output or an explicit refusal. Compare the planner with fixed choices at equal cost. Record unintended changes and failures. |
| G6, start with the G1 files | [Import and play](design/editable-assets.md#engine-playback) in Unity, then Unreal. Finish with the G2 to G5 outputs. | Reopen a clean project, trigger actions, change equipment, reload and undo. Provide an import report and playback from each tested engine. |
| J0, ready now | Measure the local 9B judge on saved delivered files: ones with a known defect (bent or detached weapon, missing clothes, wrong colour, missing part) and sound ones. | False approvals and false rejections on a frozen labeled set, against a fixed rule-only check. The owner confirms the labels; until then they count as AI labels. |
| G8, ready on the CPU | First run without friction: one command installs, and a sample opens before any model download. | A clean machine or container, timed, with the download size. Today's measured first run on Windows is 43 min and 40 GB. |
| G7, reserve cases alongside G0, score after G1 to G6 | [Test transfer and decide defaults](design/editable-assets.md#deciding-what-generalizes) alongside P0. | Publish the comparison internally with failures, unsupported requests, human interventions and cost. Decide per capability. Retain the old route for regressions. |

Close every step on a character generated from a picture as well as on a hand-built one, with one page of pictures for the owner; a step that only passes on hand-built parts stays open. G3 is the proof the owner judges by eye, so it does not wait for the editor.

G1, G2 and G3 can proceed in parallel once the phase contract is fixed. Reserve the G7 families and prompts before tuning and use the existing replay files only for development. The engine worker can prepare the import project and the image worker can check the supplied picture path now. Neither needs to write to the training checkout.

For P5, [check the current jobs](design/training-experiments.md#existing-pilot) and keep the T2 and T3 comparisons running independently of the pending T1 label decision. T1 is a fallback for uncertain imports; known parts keep their own ids and grips. The proposed grip study waits until authored grips are shown to fail on a generated character. P6 covers publication separately for each model.

## Reference

| To find | Open |
| --- | --- |
| Build the dragon, edit its speed or swap the warrior and mage weapons | [Independent preview commands](asset-language.md#dragon-flight) and [results](design/character-integration.md#separate-experiments) |
| Compare the warrior and mage, then isolate the weapon error | [Two methods and the grip test](design/character-integration.md#warrior-and-mage) |
| Reproduce the training audit on a new snapshot | [CPU checks](design/training-experiments.md#first-assignment-cpu-only) |
| Run the editable character and check the export | [Forge programs and the armoured biped](asset-language.md#the-editable-character) |
| Worker instructions, assigned files, outputs and stop conditions | [Character integration](design/character-integration.md) |
| Model sizes, memory, data sources and the 20 GPU hour pilot | [Model comparisons](design/model-comparison.md) |
| What makes T1, T2 and T3 useful, short runs first, order and GPU time | [Making T1, T2 and T3 useful](design/useful-models.md) |
| Commands and controls for T1, T2, T3 and Hugging Face | [Training and evaluation](design/training-experiments.md) |
| Every training run, its numbers and its decision | [training log](training-log.md) |
| The whole method reviewed stage by stage, what is proven, what is missing, options (18 December) | [method review](method-review-2026-12-18.md) |
| How we got here: exam passes one and two, the revisions of 16 to 18 December, work orders W1 to W8 | [record of December](plan-record-2026-12.md) |
| How characters, rigs and motion are designed (old §4) | [characters and motion](design/characters-and-motion.md) |
| How props, paint, the judge and the repair loop are designed (old §N.0–N.7, §1–3, §5–8) | [static pipeline](design/static-pipeline.md) |
| Training data: sources, rights, rulings, runbooks | [data plan](data-curation-plan.md) |
| Which datasets we may train on | [dataset survey](dataset-survey.md) |

Code comments that cite "plan §…" mean these files; section numbers and titles did not change when the text moved on
15 December.

## What we want

A game developer describes an asset or supplies a drawing, makes changes in everyday language and imports the result into a game. The asset may be static, have moving parts like a chest or have a skeleton like a person, animal or robot.

Choose the construction method for each part of the asset independently. For a character with a detailed textured body from a drawing, attach the weapon at its grip and bind the cape to the shoulders. A chest needs a pivot, while a static crate needs no skeleton or motion. Once Forge can identify the required parts, joints and contacts, the same program should work on another model.

Keep the approved drawing with the whole outfit as the design reference. Derive the empty-handed body view and separate drawings of equipment from that design. A single drawing does not show the back of a shield or a hidden hand. Record which surfaces were inferred. When a supplied picture still shows the weapon, remove it from the construction view before attaching a separate one.

The [experimental language](asset-language.md) names parts, their physical behavior, the features to preserve and the actions in order. D0 owns the full spec, D1 the accepted picture and D2 the corresponding 3D surface. D3 prepares a working mesh, D4 through D6 bind its skeleton, D7 makes motion and D8 handles surface work. D9 and D10 must measure the actual assembly. A release still needs the existing human and lineage checks.

The practical test is a new body and a new instruction after the implementation is frozen. Normal use should require no code, joint numbers, per-character prompt, hand-placed landmarks or edits in Blender. Report separately when the user supplied a missing landmark, when the program needed a new solver and when the requested action remained unsupported.

## What works on 19 December 2026

In the [two new trials](design/character-integration.md#warrior-and-mage), Old Forge preserved more of the drawings. Both weapons bent when the walk was applied. The new language kept both weapons rigid using hand-built parts and calculated walks. It takes a program as input and has no image reader.

The [hybrid trial](design/character-integration.md#separate-experiments) now splits two textured TRELLIS.2 characters and swaps weapons without changing their walks. A geometry rule proposed both development grips but declined all six older meshes. The separate dragon trial reuses one saved body for two flight timings. Both experiments remain optional with the existing Studio defaults.

The dragon uses a purpose-built surface, skeleton and calculated motion. Changing the cruise rate changes the motion. Changing the words alone can leave the pose tracks identical. The handoff from `Program.performance` to `MotionProgram` keeps phase names and times but loses each verb and target. Test the motion handoff separately from the direct flight preview in G0 because the latter reads the original phases.

For the [armoured biped](asset-language.md#the-editable-character), the local model selected a design from a small set of parts. The new compiler built the geometry, joints, materials and motion directly from the program. The original and five edits produced six GLBs. Repeating the model calls reproduced the six files byte for byte on this machine. Replaying the stored programs also recovered all six versions.

The cape changed color, a mace replaced the sword, the walk slowed down, a jump followed the walk and the helmet gained spikes. Blender replayed 966 samples across the same six GLBs that played in the browser. The Unity project and both scripts are ready for the import test. On this machine the Editor returned 198 before import because the licence was inactive.

On ten development requests, the [constrained reader](design/character-integration.md#4-check-the-entire-motion-and-compare-edit-readers) made ten exact edits and the general reader made four. Both readers used the same model on one character designed for this example. It uses a common skeleton and known attachment points. It bypasses image reconstruction, automatic skin weights, diffusion painting and learned motion. Keep this path for supported designs and as a source of known answers for the experiments. A supplied picture, different body, two handed grip or arbitrary clothing still needs the general pipeline.

In the [local browser editor](asset-language.md#edit-in-the-browser), a new branch from the original character combined a flamberge, a visor and a jump. Undo returned to the original and Redo recovered the new version. The editor refused a flail because the kit has no chain simulation.

The third [ten-brief test](plan-record-2026-12.md) produced nine animated files, although none passed every recorded requirement. The number includes faulty reviews and cannot stand in for a visual acceptance rate.

The experimental branch (`work/asset-language`) adds a program compiler, scoped edits, a local model interface and GLB previews. The user can request an animated chest, change the lid color and check the resulting motion. Blender reimport preserved the hinge and base at all 73 samples. A separate test on a saved robot changed the forward hip speed from 0.730 to 0.547 m/s for an example target of 0.55. The walk interval was identified manually and the four remaining clips were preserved.

The first textured dwarf in `w6pc-dwarf` retained both embedded images through D9, including the visible eyes. Its axe tore away in the D4 shoulder test and in the exported swing. D10 returned it to geometry. The replacement failed D3 on iteration 3 and passed cleanup on iteration 4. Passing cleanup alone says nothing about the grip.

The branch includes changes through `6604f28`, including the new lighting for judging a textured surface. D8 can skip repainting a generator surface, D3 remeshes the working copy on the first attempt, animation labels and unmet requirements reach delivery, and the separate equipment path checks materials, background and gross shape. Verify all these changes with a fresh character before closing the work orders.

## Libraries, measurements and decisions

The [comparison tables](design/model-comparison.md) separate parameter counts, checkpoint sizes, inference memory and training data. The [cleanup comparison](design/character-integration.md#compare-the-working-mesh) found damage to the knight and wizard during voxelization. D2 itself also needs a check before and after export. Keep the working mesh separate from the textured model that ships.

The timings here are observations from saved runs on one RTX 5090. The three raw comparisons used the same cutouts for both generators. The seeds, model settings and output budgets differed from those used for the [earlier measurements](plan-record-2026-12.md).

| Stage and implementation | Evidence | Use or change |
| --- | --- | --- |
| D0 and review, Qwen 3.5 9B through LocalDeploy or Ollama | The wizard's held staff became a pickup. A general edit schema also let a paint request replace the lid. | Keep one structured operation per change. Let the model select an existing ID, and let code compute transforms and verify scope. |
| D1, ComfyUI with Z-Image Turbo | All nine delivered characters used it. Median D1 time including repeats was 29.4 s. | Keep for drawings. Test consistent front and side views and equipment removal before training another image generator. |
| D1, Qwen Image Edit and chroma keying | The edit workflow exists. A green shield on a green background shows why subject color matters. | Check the actual key color, reject ambiguous masks and compare identity outside the edited region. Retain deterministic cutouts for user images. |
| D2, InstantMesh large | Fast alternative while the DINOv3 encoder was gated. The dwarf, wizard and knight had 49,700, 46,160 and 32,660 triangles with no embedded images. | Keep for drafts and separate thin props while their geometry checks are built. Its current 128 grid is fixed. Increasing diffusion steps cannot refine it. |
| D2, Hunyuan3D via ComfyUI | A 256 resolution mage passed mechanical checks. There is no paired result for the three characters. | Keep as the lower memory option. Compare octree resolutions 128, 256 and 384 on fixed cutouts and steps. |
| D2, TRELLIS.2 4B with DINOv3 | The same characters had 298,757, 280,712 and 297,054 triangles, two images each, in 161, 148 and 150 s. The sword stopped at 482 s. | Prefer for textured bodies on the configured machine. Check worker limits, encoder access, qualification and export rights independently. A triangle target controls reduction. |
| D3, Blender, trimesh and NumPy | A saved knight had 33,902 components by indices and 204 by identical positions. There were still 10,541 edges belonging to more than two faces. | Analyze a geometric copy while retaining corner UVs and materials on the render mesh. Measure holes and duplicate surfaces before welding. Retain existing hard limits. |
| D4 to D6, SkinTokens, Blender weights and socket assembly | Three shoulder tests gave identical pixels. In one pose 1,381 edges exceeded twice their rest length. The two knight props had reflected frames. | Correct frame handedness, identify rigid parts before skinning and measure two hand contacts separately. Train T1 on fused imports. |
| D7, captured motion, library clips and Forge motion | Of 21 custom step records in nine deliveries, 11 came from capture, 10 from the library and none from T2. | Record eligible sources, actual selection and refusal reasons. Test goals on exported trajectories, including speed, hand, order, takeoff and landing. |
| D8, SDXL and depth conditioned view painting | Direct projection transferred zero reference vertices on all nine. In the first cycle, the textured dwarf spent 85.7 s repainting a surface D9 replaced. | Preserve native texture first. Keep local UV repair for missing detail. Save the carrier needed by D9 before removing redundant paint work. |
| D9 and D10, Blender, glTF and the vision reviewer | The first separate knight was judged from a picture without its props. A later build introduced a detached lower leg. | Verify the assembly hash, all views, part inventory, measurements and final colors. Record an unmeasured part as unknown. |
| Import, Unity and GLB | Blender playback checked the rigid example. Engine import of the full editing sequence remains open. | Verify units, winding, texture color space, pivots, sockets, clip names and root motion after a clean import. |

The highest priority is preserving the right geometry and attachments through a change. In the first cycle, the textured dwarf spent 184 s in D2, 133.2 s in D4 and 76.4 s in D7. Repeating the same D4 input cost 49.1 s. A retry should identify the failed part, the effective parameter change, the expected measurement and the parent candidate to keep if the result gets worse.

### Experiments that can change the choice

1. Compare all three D2 implementations on the same approved pictures, with a common delivery budget, fixed seed lists and both native and delivered renders. Record facial landmarks, thin parts, missing geometry, weight transfer, total time, peak device and host memory, file size and critical misses. Keep separate results for bodies and props.
2. Start with a small model for part correspondence, grip location and attachment confidence. Render known separate assets with part IDs, depth, masks and sockets. Fuse, occlude and remesh copies. Split by the underlying body and prop families before augmentation. Compare with known sockets, simple geometry rules and T1. Use only cleared data.
3. Consider a geometry or texture adapter if errors remain on the original D2 surface after holding pose, cleanup and binding constant. Train a full generator only if the paired test identifies a recurring deficit that a smaller change cannot correct and a data and compute estimate supports it.

## Training and Hugging Face

**The training plan is [Making T1, T2 and T3 useful](design/useful-models.md)** (20 December, revised 21 and 22 December; **section 2C holds the full re-evaluation of 22 December: read it first**; 2A the interim check, 2B what a person can ask and where it ends, 3A how it is tested, and section 8 the timetable): what a person gets from each model, why each falls short, and the rule that a change is tried for minutes, then for half an hour, before any long run. Follow the [P5 and P6 instructions](design/training-experiments.md) for the runs, splits and packaging. Use the [20 hour limit](design/model-comparison.md#an-experiment-limited-to-20-gpu-hours) for the separate grip experiment. Count the first timed trial against that allowance and budget the longer T2 and T3 comparisons separately. Keep a single training or heavy inference job on the GPU at any time.

Use [the release audit](../scripts/motion_release_audit.py) on the actual index, evaluation folders and staged checkpoint. The [training log](training-log.md) records the experiments. Development scores, performance on new rigs and owner preference answer separate questions.

| Track | Current evidence and remaining gap | Next experiment and budget reference |
| --- | --- | --- |
| T1 anatomy | 22 December: the picture finder passes 31 of 37 new characters at 90% of the item found and at most 3% of the body taken; its line of 36 of 40 is missed. It never took over 0.6% of a body. Misses: two shields half found, a broken club, a dagger at 88%, two refusals. The product does not call it by default. | [Section 2C](design/useful-models.md#2c-full-re-evaluation-22-december-what-each-model-is-for-and-whether-its-numbers-can-be-trusted) and [6](design/useful-models.md#6-t1-the-held-object-finder): a graph cut after the vote, twelve fresh characters of the kinds that failed, then on by default and one live strike. On Hugging Face it is the finder as a tool; there is no trained T1 to upload. |
| T2 motion | 22 December: the numbers are not yet trustworthy, because exam rules pass clips that show nothing. Old exam: on the product's 21-bone skeleton 96% of requests within three tries, on a 65-bone skeleton with fingers 70%, and 91% when the sampler leaves fingers and floor bone out. 14 of people's 36 actions have no rule. By eye 16 of 16 passing clips show the action. | [Section 2C](design/useful-models.md#2c-full-re-evaluation-22-december-what-each-model-is-for-and-whether-its-numbers-can-be-trusted): repair the rules and judge the saved exams again, sample on the core body, put every performance on other kinds of skeleton, then one release run. The long runs queued on 21 December were taken out. |
| T3 critic | 22 December: finds damaged copies of real clips (AUROC 0.94) and names the action of 81% of real clips. Not shown to pick a better try than chance; the product does not call it. | [Section 2C](design/useful-models.md#2c-full-re-evaluation-22-december-what-each-model-is-for-and-whether-its-numbers-can-be-trusted): no training. The picture judge and a test on real faults decide its job; it is released as a checker with a command. |
| Creature dataset and exam | 7,966 rows. Only 14 of 1,025 test rows had an unseen movement ID, rig ID and primary caption together. Those rows cover two movements. | Keep the retargeting split, add a blind language and motion split, check source ancestry, rights and credit, then publish the data with the scored examples and evaluator. |

The T2 reader estimate of 112/156 combines parsed requests with known case outcomes. Run the complete director on those requests before reporting a product score. For all three models, publish independent model cards with the precise use case, source permissions, weights and manifest hashes, coordinate system, examples, raw predictions, evaluation script, failure cases and compute. A physical critic needs a standalone scoring interface and calibration data. T1 needs a labeled mesh example and a test for the wrong body parts.

The staged T2 submission is still at 50,000 steps with a different training manifest. Keep it separate. Rebuild weights, statistics, wheel, Space, scorer and examples from one selected checkpoint. Verify installation and sample playback offline for each model before deciding on its release. Training times above describe prior runs and exclude the work to collect and review data. The owner controls publication.

## Work orders, 19 December

Use the [work queue](#work-queue) to set priorities and keep these IDs for older runs and issue references. An old order stays open until its own acceptance check passes. A successful preview closes none of the Studio checks by itself.

| Order | Work | Acceptance |
| --- | --- | --- |
| S0a, S0b | Finish the textured character test. The experimental checkout selects TRELLIS.2 for animated bodies, InstantMesh for separate equipment and automatic separation on supported text briefs on this machine. | Dwarf, wizard and knight complete with measured grips and visible faces. Preserve explicit overrides and the small card route. |
| S0c | Test the implemented repaint skip on fresh runs and the painted route when sprites are requested. | Identify the selected D2 input. A failed transfer with no repaint must request the painted path and a new D8. |
| S0g, S0h | Repeat the dwarf shoulder pose with separate equipment. Compare the saved and fitted carrier on the same input. | Verify an intact weapon, correct hand and forearm, positive winding and no lost body parts in the final clip. |
| S0d to S0f, P2 | Set a delivery triangle budget, bound thin prop memory and time, compare topology on the geometry copy and inspect chain mail. | D3 accepts a sound asset without hiding a hole. A failed thin part gets a local retry or an identified procedural replacement. |
| S10 | Review the exact D9 assembly against the full D0 spec. The branch adds source and image hashes and removes impossible routes. | Run the saved knight with present, absent, malformed and stale props. A missing view requests a new render. It never asks for a new body. |
| S11, S12, S7 | Share one D0 spec, retain equipment IDs and hashes and report missing parts. Add color and backdrop checks, geometric tests and best candidate selection for each type. | For every carried ID, show its material, joint, primitive range, bend and grip trace. A two-handed axe needs a second hand constraint. Missing contact evidence cannot count as a pass. |
| S1, S8, R5 | Label actions and map times through blending. Check stance, sliding, counts and order, including a left-handed attack. | Each requested phase has a measured interval and a worst frame. A missing second step or wrong hand fails the action. |
| S3, S9, R1 | Compare the visible face on the approved concept and the final file. Treat a visor, side view or missing observation separately. | Detect wrong or missing eyes despite a matching hat. Preserve intended faceless designs. |
| S2, S4 to S6, R2, R3 | Verify the motion text filter. For repaint only, align reference depth and pose, expose strength and transfer local pixels into UVs. | Compare the unpainted source and repaired region at fixed seed. Keep original detail elsewhere. Test the registration before tuning strength. |
| PE | Bind the program to the Studio run and immutable version history. Keep the ID through D3 changes, record triangle correspondence and invalidate dependent recipes only. | Change a cape, swap a weapon, retime a walk into a jump and undo each edit. Reimport in Unity and verify untouched data. |
| P0 | Use the ten fixed briefs to measure improvement once the focused cases work. | Report false approvals, regressions, runtime, memory and owner judgment. The product claim needs 8/10 clean. |
| P3, P4 | Simulate pinned cloth, secondary chains and hair. Map fitted wolf and dragon joints by family. | Demonstrate collision and stretch limits, bake to bones and replay the wolf and dragon on unseen motions. |
| P5, P6 | Run the model experiments and release checks above on separate schedules. | Freeze the split and scorer before training. Publish each result with its own evidence and limitations. |

## Waiting for the owner

1. **Delete `C:\frames48`**: 240 picture frames a render wrote to the drive's root on 19 December (a relative path, fixed). The original cleanup was blocked by a safety check on the drive root.
2. Publish the model card now, or after the exam passes 8 of 10 clean (P6).
3. Names and licence on Hugging Face: `oneyerge/…`, Apache-2.0 for weights, CC BY 4.0 for the dataset. Recommended: yes. The owner uploads.
4. The image-edit model for PE (about 20 GB; licence to confirm before the download).
5. Pushing the branch: its commits are local only.

## What done means

| Goal | Target | Measured |
| --- | --- | --- |
| Text or picture in, usable asset out | A GLB that reimports and matches the brief; rig and clip optional | Props 28 of 32. Characters 0. |
| Fast | Prop under 60 s, then 30 s. Textured, rigged character with one clip under 3 min | Prop 77.7 s warm (29 November) |
| Accurate | 0 critical defects approved; at most 10% good assets rejected | 3 of 7 critical defects passed (29 November, AI labels) |
| A 9B that repairs | Better acceptance than a fixed rule | No measured benefit yet |
| Motion that fits | T2's release bar: ≥ 46 of 52 known, ≥ 60% of new sentences, ≥ 85% unseen rigs, owner prefers or ties ≥ 50% against UniMate | 44/52 known, 83/156 new wording. Unseen rig review and blind votes pending |
| First run without friction | One command; a sample opens before any download | Windows 43 min / 40 GB |

## Release gates for the code (old §9)

Every gate is pass or fail; the [release checklist](../.github/RELEASE_CHECKLIST.md) is the step list. The code is public
for review; claiming a qualified text-to-3D release is not allowed before these pass.

| Gate | Pass condition |
|---|---|
| Live usefulness | Static props: human-accepted, valid textured GLBs for 8 of 10 prompts per supported GPU |
| Accuracy | [static pipeline §5](design/static-pipeline.md#5-the-judge-and-the-measurements-accuracy-contract) |
| Clean installs | Windows, Ubuntu and macOS core from a hash-locked install; the wheel installs outside the checkout |
| Container | Compose validates; the pinned non-root image builds and becomes healthy |
| Evidence | Every published sample carries timings, peak VRAM, hashes, backend revisions, decisions and licence lineage |
| Licences | No blocked model reaches a release; territory limits carried by lineage |
| Privacy | Secret scan clean; the owner accepts historical author email exposure; no private paths |
| Integrity, security | Tag matches version; checksums, SBOMs, attestations; dependency audit and CodeQL green |
| Identity | Neutral product name; trademark review if commercial use is planned |

## Working rules (old §10)

- **No edit to the live chain's files while a make or an exam pass is running on them.** Use the second checkout, or wait
  for the gap between two makes.

- **One writer per file.** Check `git status` and file times first. Commit finished work the same day: on 15 December, 23
  files had been uncommitted for four days and two fix branches waited behind them.
- **Build the whole step, then verify it once** (the owner, 30 November). No campaigns unless the owner asks or a decision
  here needs one.
- **Compare like with like.** Same recipe, same length, two seeds. A single run moves by 3–4 cases of 52 by chance, so
  never quote the best of several runs as the score.
- **Test with sentences, rigs and performers the model never saw**, and give a rival its own prompt format.
- No detector, prompt or model change passes by weakening a check.
- One GPU job at a time; never force-stop one. Never commit `config.local.toml`.
- Progress reports follow the owner's format in `AGENTS.md`.

## Non-goals and risks

**Non-goals:** production-ready claims without a person's look; hosting Studio unauthenticated; hiding model or territory
restrictions; beating NVIDIA on human motion.

**Risks:** our rules decide what "pass" means, so a loose rule flatters the model; one person's labels are biased; a
bigger lab may release a commercial any-skeleton model, which would remove T2's reason to exist but not the dataset's or
the exam's.
