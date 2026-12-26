# Text2Model Forge plan

I want to describe a character, change its clothes or equipment and tell it how to move. If I replace its sword with a mace after watching the walk, I want to keep the face and the walk. I also want to open the previous version in the game.

**Start here for motion.** Use the [continuous performance editor](asset-language.md#write-one-continuous-performance) on the saved pair. Run both [the original](../examples/asset-language/performance/duel.forge) and [the opposite turn](../examples/asset-language/performance/right.forge) unchanged on each body. Keep the [four-action regression](asset-language.md#repeat-the-armed-humanoid-test), [measured baseline](design/editable-assets.md#four-action-replay) and the rejected mage, orc, surveyor and fox as controls. Reuse saved inputs for every reproducible defect. Keep the knight out of the reserved evaluation set.

**Start here for generated game sets.** [Gaps](gaps.md) lists what full production runs were missing, what was changed and what is open. The run of December 2026, a game with 167 figures and 933 drawings, is in [G63](gaps.md#g63-a-hand-closed-on-the-air-beside-what-it-holds) to [G71](gaps.md#g71-a-figure-made-on-another-computer-counted-as-another-figure). Start a pack with `program build ... --stop-after drawings` and look at its pages before anything is modelled. The next open item is [hands that open and hold](gaps.md#g9-bodies-have-no-hands-that-open-or-hold). [Open scans and real-time models](design/real-time-models.md) have to be loaded in an engine once before they count as qualified. [A card smaller than the model](design/small-cards.md) is admitted now. `512` ran on 8 GB, and `1024` is next.

Run the [editable sword test](asset-language.md#edit-a-sword-swing) on the same input. Change the blade elevation at the cut to 40°, rebuild from the saved skin and measure the angle on the exported animation. Compare the [grip and tip paths](design/editable-assets.md#weapon-path-and-grip) against the previous clip. Check that an unreachable grip fails before export. Repeat with the other hand and a different weapon on a new body before making this the Studio default.

1. Inspect the weapon hand from the side at full reach, both feet at landing, armor at peak strain and the rear surface. Reject new wrist, cloth, sole or silhouette defects even if all automatic checks pass.
2. Keep the [imported pair](asset-language.md#one-score-on-several-actors) and the [locally generated pair](asset-language.md#build-two-people-from-local-prompts) as separate regression tests. Both pairs passed the same movement checks and both Unity playback modes. The local test ran in stages. Repeat it through the integrated reconstruction command on the next exclusive GPU slot. Compare input hashes and worker settings, retain rejected poses and time each stage.
3. Keep the [fixed hand](asset-language.md#fit-the-body-face-and-hands-from-saved-inputs), the surface-only gesture and the [15-joint replay](asset-language.md#drive-an-articulated-grasp) as three controls. Recompile the same power grip on the two local bodies after any pose, weight or importer change. Inspect the open palm, strike, release and floor impact in Unity. Record all wrist and carry checks and compare with the development measurements below.
4. Test another skeleton family with different arm proportions. For reconstruction, withhold a measured three-quarter view from the fit. Compare the front-only and fitted bodies against that view at identical scale and pose. Check eye detail, face shape, hood and hair seams, rear straps, shoulders and boots before binding. Count inconsistent generated views and unsupported designs as failures. Preserve source hashes, before and after renders, CPU times and playback receipts. Keep human release review.
5. Compare the same requests through ordinary Studio D0–D10. D9 now measures separate equipment on the exported character. The reference motion solver remains a separate path. Verify each stage consumes the same body, grip and action revision before changing defaults.

Use the hybrid method for development. Keep the Old Forge method, the new language method and their original examples available separately. The default in Studio stays in place while the comparison is open. The training queue runs independently.

## Whole-body motion and surfaces

Start with [walk and turn](asset-language.md#walk-and-turn-with-the-whole-body). The experimental compiler shares a load-transfer clock across biped and drake routes. The body solver assigns the free arms, occupied hand, head and trunk different jobs. The drake uses four contacts, wings and a trailing tail. The [pair script](../examples/asset-language/handling/Build-HandlingPair.ps1) now defaults to coordinated gait and independent digit timing. The earlier sources remain available. Ordinary Studio still uses its own motion path.

**Development evidence, 21 December.** Both frozen local reconstructions ran through the reference builder, handling and Unity. The old free upper arm rotated less than 0.001° while walking. The revised range was 38° on both sides, with 41.5 and 45.0 cm of wrist excursion relative to the pelvis. The separate armed route walked, turned 90° in place and walked on. Unity measured less than 0.001 mm of mount drift. The procedural drake followed the same directions with at least two planted feet in the solver. Neither a new creature rig nor arbitrary free-form prompting has been qualified.

**Arm evidence.** During the same strike the [elbow solve and arm binding](asset-language.md#preserve-the-tool-path-while-moving-the-elbow) reduced mean section width error from 14.46% to 10.24% for the pilot and 12.99% to 10.17% for the fighter. In the separate elbow-only comparison, the maximum change in the weapon tip at 240 Hz was 0.27 and 0.46 mm respectively. These tests used the same local geometry and source images. The fighter’s rear garment needed a lining and a recessed rim. The pilot’s garment needed neither.

1. **Verify the sleeve and armpit.** Compare both sword arms at full reach from the side, rear and a moving camera. Match source hashes, time and lens. Inspect the high-strain frames and frames with maximum section loss. Run `python -m text2model_forge.asset_language.arm_sections BEFORE_BUILD AFTER_BUILD --phase strike`. Add `--paired-motion` when changing the joint solve. Keep the first build fixed across comparisons. Count new overlaps between distant chest and limb triangles as regressions even if edge strain improves. Keep visual approval pending on the pilot and fighter.
2. **Protect garment intent.** Verify the closed garment has no exposed opposite wall through the turn or strike. Inspect the rim at grazing angles and count new nonmanifold edges. Check `shell.json` for flat fills. Reusing a connected swatch reduced the fighter’s mean rim color error from 0.01140 to 0.00561 in linear RGB. Test a patterned garment before relying on this method for decorative fabric. Keep open collars, armor gaps and cloaks as negative controls. If the original reconstruction joins the arm to the torso, separate the surfaces before binding or request another construction view.
3. **Keep one clock through the cut.** The experimental performance path now covers acquisition, ground travel, steering, braced strikes, jump, hold and release. Retain the earlier routes as controls. Run the regressions below whenever navigation, the grip, support code or an importer changes. Test a shield and cloth on the same clock before enabling this path in ordinary Studio.
4. **Qualify generalization.** Use one held-out tall and one short humanoid, a new quadruped and an incompatible skeleton. Resolve limb roles, reach, hinge direction and support order from measured data. Reject uncertain bindings. Compare exact requests and the configured local planner on identical reachable and impossible requests. Check for dropped actions, incorrect signs, frozen chains, slips, collisions and changed unrelated assets. Keep the drake as a procedural control.

### Equipped performance in Unity

Use the [equipped pair](asset-language.md#bind-one-performance-to-different-tools-and-clothing) as the reference for weapon and cloth work. On 21 December the local Qwen3 4B planner produced one 9.2 s body score. Both saved Z-Image, Qwen and TRELLIS.2 reconstructions were fitted again. Sentinel carried an axe in the right hand and wore a simulated red cape. Wayfarer carried a mace in the left hand. Unity 6 replayed 1,627 samples per actor including grip and release. The second audit of the imported joints measured peak free wrist bend falling from 38.08° to 2.17° and from 29.96° to 2.19°. Forward foot shifts in Unity reached 1.22 and 1.21 mm. Keep these separate from the GLB sole-centre metric.

1. Repeat the [common score](../examples/asset-language/performance/equipped/performance.forge) unchanged. Compare the score SHA across both deliveries. Check the actual edge at the named impact, all weapon materials in WebGL, the open palm, rear cape and garment clearance after loading a live edit. A default material looked correct in the editor and turned pink in the player. The axe must strike edge first. A radial head must reject an edge requirement. A 2 m/s² gust on the walk must move the hem and preserve the body clock.
2. At the next exclusive GPU slot, run [Cairn and Reed](../examples/asset-language/performance/equipped/pending) from the new text declarations. Only declaration checks and dry construction requests are complete. Use `--prepare`, [local construction and reconstruction](asset-language.md#build-two-people-from-local-prompts), generated back and right views, then the same equipped replay. Retain each failed seed, identity discrepancy and input hash. Do not count the saved pair as fresh generations. Leave the separate training queue under its owner's control.
3. Improve source fidelity before expanding the motion vocabulary. Inspect bare forearm cross sections in the unposed mesh and compare the same points at guard and contact. Wayfarer has a contour irregularity before animation. A trial that concentrated weights on the forearm failed to remove it. Compare source, mesh, textured neutral, final pose and Unity at the same scale for a held-out camera. Preserve real cuffs. Compare face detail, palm color, elbow shape and cape texture separately.
4. Keep the [comparison with existing methods](asset-language.md#relationship-to-other-motion-systems) current. Add candidate motion providers behind the score, starting with measured loaded locomotion and strike recovery. Keep the same contacts, timestamps, hidden poses, solver and renderer for each trial. Gate changes on paired review and measured failure rate. Keep missing evidence distinct from zero error.

### Continuous performance regression

The current two subjects are local reconstructions. One grips left, the other right. In the 13.55 s take Unity replayed 1,627 samples per character with 15 finger joints. The same 90° turn preceded the strike. The pelvis followed gravity in flight. Planted sole centres moved under 0.03 mm on the GLBs. Unity's fitted handle error stayed under 0.001 mm. At 60 Hz the largest change between successive knee rotation increments during the jump fell from about 5.4° to under 3°. The first learned jump suppressed arm drive. The current fit preserves authored drive if the captured gesture disagrees. The improvement in walking style is subtle.

1. Run `python -m pytest tests/test_performance.py tests/test_motion_prior.py tests/test_studio_performance.py -q`. Compile both scores in separate output folders per actor. Verify grip, body degrees of freedom, plant windows, final heading and the airborne interval in `handling.json`. Try a slip ceiling of 0.0001 mm. The current pair should fail and leave no playable GLB. Reject an unsupported clause and confirm the previous take still plays.
2. Run `python -m scripts.check_handle_contact TAKE --output TAKE/carry.json` and `python -m scripts.check_carried_body TAKE --fps 60 --output TAKE/body-contact.json` for each promoted take. Inspect the release in palm view. The rigid object must depart during opening once the exit is clear. Compare the reported detach time with the first wrist-relative displacement. Confirm the floor bounce and final rest. Test delayed fingers, altered release time and an obstructed exit. A duration change must recompute gravity.
3. In the editor copy the right-turn score to both bodies. Check the shorter 11.8 s clip, right 60° pivot, head track, and a jump with no capture contribution. Export and compare hashes with Unity's import receipt. Repeat grip retiming and a failed build, then reopen the original. Keep the 90° and 60° takes separate.
4. For generalization, hold out one tall and one short body with unfamiliar proportions. Compare the same score with `prefer authored 1` and the default measured preference, using the same lens, trajectory and time. Measure contact, joint-speed changes, arm excursion, and judged motion quality separately. The [capture fit](training-log.md) covers neutral steps and vertical jumps. Obtain licensed turns, loaded walks, cuts and recovery transitions with held-out performers before expanding its authority. A successful contact test alone cannot establish realism.
5. The hand material transfer now samples physical distance, separates abrupt cuff transitions from lighting ramps and bounds the correction by pigment agreement. It can still flatten real variation. Test a bare hand, dark glove and patterned cuff on unseen geometry. Compare unlit sRGB, roughness and metal maps at corresponding wrist, knuckle and fingertip regions. Hold the motion fixed and preserve source detail.

## Joint motion across body types

Use [the joint inspector and language reference](asset-language.md#describe-an-arbitrary-skeleton) for the first CPU pass. The direct Forge path now supports branched chains, ordered axes, coupled drivers, metric observations, hinge fitting, timing replay, reach and sphere targets, branch clearance and named neutral skins. The regular Studio build and the 15-bone handling path are still separate. Keep training and release gates unchanged.

| Evidence on development inputs | What it establishes |
| --- | --- |
| Human hand, asymmetric claw, gripper, wings, arm, sphere contact, calibrated hinge and recorded index | All eight animated GLBs survived Blender import. Every sampled joint origin and weighted link vertex matched within 0.001 mm. The same close, turn, release and return commands move seven finger hinges or two sliders. A 55% edit round-tripped through the browser for both. |
| Open hand, 24 axes and 11 controls | Reflection, rotation, translation and scale tests pass on synthetic landmarks. The closest thumb-to-finger centerline distance in the authored example increased from 1.7 to 11.2 mm. A 10 mm clearance rule rejects the old motion. The sensor adapters still need independent human captures. |
| Ember and Tide | One unchanged head-turn program animated both weighted skins. Replay of the shared index closing motion reduced peak skin-marker error from 12.9 to 2.8 mm. This is a replay of an existing grip, with synthetic upstream markers. The two characters share the finger motion. |
| Body constraints | The original clips exceeded chest and knee limits. The bounded solver passed the 20-joint checks on both final deliveries at keys and midpoints. Unity rotations matched the GLBs within 0.000011° at 240 Hz. The same reference replays still had peak 99th-percentile edge stretch of 31.9% and 40.0%. Check the surface separately. |

Do the following in order. Start from the saved assets and record failed attempts with the same source hashes as successful attempts.

1. **Bind measured axes to the actual digits.** Handling version 3 supports independent timing along each fitted path and verifies 15 imported joint tracks. Preserve those paths and corrective shapes as controls. Extract the wrist seam, finger branches and neutral frames. Map calibrated flexion, spread and opposition to the same skin without changing the bind transforms. Change one driver at a time. Fail on an unexpected moving branch, unweighted digit, torn seam or excessive corrective displacement. Verify the final vertices in Blender and Unity. A release needs per-pad surface checks even if centerlines pass.
2. **Calibrate independent motion.** Record an open pose and isolated flex, spread, opposition and wrist sweeps for each side. Use metric 3D observations and rigid upstream landmarks. Hold out a complete movement and a different hand. Compare marker error, off-axis angle, joint speed, range and skin motion for authored, fitted single-axis and multi-axis models. The distal thumb missed a one-axis fit by about 3.3° in the current exports. Measure the additional axis before changing limits. Reject uncertain scale, swapped markers, insufficient motion and moving anchors.
3. **Test an unseen nonhuman mesh.** Use an asymmetric three-digit skin and a mechanical gripper, each built independently of the examples. Declare branches, axes, gains and radii once. Reuse the exact action lines. Test a blocked digit, moved target, mirrored frame and a missing bone. Confirm the same command produces correct tip travel and no changes outside the bound subtree. Keep unknown anatomy unresolved until there is evidence or explicit author input.
4. **Connect contact to ownership.** Replace point-only targets with surfaces derived from measured object geometry. Check all moving links and rendered pads between keys, then verify load, slip and release against a physics replay. Compare a sphere, handle, box and offset load. Require a support or verified grasp before carrying a body. Make the resulting shared skeleton and intent revision visible in both editors before enabling default Studio builds.

## Grasp and surface work

The two new local development actors share a motion program. Ember holds the sword in a gloved left hand. Tide uses his bare right hand. The separate raised support, measured stance, five three-joint chains, rigid carry and floor drop are implemented. The browser can retime a loaded take immediately. A grip edit can trigger a local CPU bake and fresh Unity import. Body generation remains a separate guarded job.

| Regression | Development result | Next check |
| --- | --- | --- |
| Wrist and sword | Both wrist joins stayed within 0.001 mm. The two exported GLBs had no sampled hand–weapon intersections over 15,658 carry samples. | Run `scripts.check_handle_contact` on every rebuilt GLB. Compare the actual moving surface with the independent Unity samples. Require all 15 joints to have positive weights and measurable local rotation. |
| Appearance | The paired UV edge error fell from 3.73 to 1.20 on Ember and 4.80 to 1.09 on Tide, in 8-bit RGB levels. The pilot's floating thigh pieces disappeared after branch assignment. | Compare the original, bind and moving views at the same scale. Inspect wrists, elbow crease, armpits, face, hair, both hips and back. A numeric pass cannot approve the image. |
| Thin garment | In the same 4,582 triangles on Tide at 8.15 s, the shared weight field reduced intersecting pairs from 3,474 to 729. The undeformed source already had 680. | Repair the folded source before skinning. Keep this area as a regression case and add whole-body surface checks. Verify that the repaired silhouette, texture and material boundaries survive the change. |

1. Identify near-coincident oppositely oriented layers on the unrigged mesh. Measure connected components, nonmanifold edges, self-intersections, thickness and visibility from all available views. Classify intentional garment openings separately. Compare local exterior reconstruction and texture transfer to the unchanged input. Reject new holes, dark inner faces, welded fingers or erased trim before a motion bake.
2. Vary handle diameter, guard clearance and thumb position independently. Keep the current two characters for development. Use two unseen body proportions and two real handle diameters for acceptance. Preserve all failed poses. Check the minimum per-pad distance, thumb opposition and finger speed at subframes, including the rendered corrective shapes. Compare pure bones, pure morphs and joint-plus-correction output on the same body.
3. Add a measured approach, lift and regrasp. Require a support or an actual reachable prop at each transfer of ownership. Solve arm reach, wrist frame, finger clearance and grasp stability together. Reject trajectories through the guard, garment, other hand, feet or environment. Test interrupted actions and a missed catch. Preserve deterministic exports for replay. The current kinematic grip makes no force or arbitrary-object guarantee.
4. Keep normal Studio integration separate until edited and original deliveries both satisfy the same checks. Keep the local generation stop in force between authorized jobs. No training changes are needed to repeat the saved-asset checks.

## Physical motion work

Run the [physical track examples](asset-language.md#edit-a-physical-track) before changing any motion solver. The [measurements and limitations](design/editable-assets.md#physical-controls-and-verification) cover a knight, dragon, cape and lid. Keep their legacy sources as controls.

1. Reproduce the arm sweep from a saved skin. Compare tracking errors, stance slip, clearance and armor strain with the existing score on the same body. Inspect the worst grip error during recovery. Require a new dense replay and both Unity imports after selection.
2. Replay unchanged tracks on two unseen humanoids with different proportions. Include a left-handed weapon and a separate garment. Run exact cloth contact and independent replay. Record rejected targets and every manual intervention.
3. Compare direct edits and local model proposals on the same requests. Include impossible targets, incompatible rigs, track removal and stale revisions. Record the chosen address, keys, units, measured error and elapsed time. Check that unrelated parts and clips stay unchanged.
4. Wire the checked Studio worker only after its output matches the reference solver for these cases. Keep the early refusal until then. Replace kit-specific joint names with measured joint roles one family at a time. Require a passing unseen rig and a rejected incompatible rig for each family.

## Work queue

For the 19 December 2026 revision, use the [execution design](design/editable-assets.md) for the contracts, controls and evidence. The [earlier work orders](#work-orders-19-december) supply the component tests. Use one change and one result for an overlapping assignment.

| ID and dependency | Work on the same saved asset | Evidence to close the assignment |
| --- | --- | --- |
| G0, typed worker verified on development rig | [Compile a performance](design/editable-assets.md#first-assignment) with arbitrary phase names. `make --motion-program` passes the authored program and rig-bound intent to the checked D7 worker. | Check the exact request and hash on a fresh normal Studio D0–D10 run. Refuse missing actions. |
| G1, scoped editor working | [Connect the program to Studio](design/editable-assets.md#one-editable-asset). Automatic named materials and intervals plus explicit UV-region bindings are available. The mage's color, weapon and rate edits survive undo and redo. | Resolve arbitrary part regions and verify the production run handover. Keep all material and motion bindings hash-bound to the selected revision. |
| G2, independent biped and quadruped development evidence | [Transfer the movement](design/editable-assets.md#movement-on-another-body). The mage, orc and surveyor support bounded pose-specific corrections; the 53-joint fox now uses its weighted paw surfaces and a non-reversing knee bend. | Improve residual body strain, learn garment boundaries and qualify interpolation and ground clearance on reserved designs. Resolve dragon clearance and contacts. |
| G3, local replay and early rejection working | [Build from a picture](design/editable-assets.md#reference-driven-character). Verify the D1 and D2 pair, preserve native PBR, inspect three views and fit equipment against the animated hand. | Require new local designs with registered rear views and separate fingers. Test ambiguous fused parts, sleeve fragments, grip contact through full actions, armor rigidity and unloaded hands. |
| G4, sequential actions and measured cape repair | [Compose actions](design/editable-assets.md#actions-and-physical-behavior). Exact triangle constraints and surface-aware particle steps replace capsule-only evidence for qualifying the cape. | Check shoulder fit, self-collision and stretch across new designs; rebake timed edits. Add independently verified simultaneous actions and linked equipment. |
| G5, measured visual repair working | [Connect the text editor and optimizer](design/editable-assets.md#text-and-repairs). The local vision model repaired a cape color in an isolated project and the numeric objective improved. | Run paired no-repair, fixed-rule and model repair on reserved requests. Measure unintended changes, time and refusals. |
| G6, independent Unity sequences verified | [Import and play](design/editable-assets.md#engine-playback). The mage, orc and surveyor original and edited action packages and the existing-rig fox walk load in Unity with measured root travel. | Qualify residual body and cloth defects, test live equipment and revision changes, physics interactions and native Unreal playback. |
| J0, ready now | Measure the local 9B judge on saved delivered files: ones with a known defect (bent or detached weapon, missing clothes, wrong colour, missing part) and sound ones. | False approvals and false rejections on a frozen labeled set, against a fixed rule-only check. The owner confirms the labels; until then they count as AI labels. |
| G8, ready on the CPU | First run without friction: one command installs, and a sample opens before any model download. | A clean machine or container, timed, with the download size. Today's measured first run on Windows is 43 min and 40 GB. |
| G7, reserve cases alongside G0, score after G1 to G6 | [Test transfer and decide defaults](design/editable-assets.md#deciding-what-generalizes) alongside P0. | Publish the comparison internally with failures, unsupported requests, human interventions and cost. Decide per capability. Retain the old route for regressions. |

Close every step on a character generated from a picture as well as on a hand-built one, with one page of pictures for the owner; a step that only passes on hand-built parts stays open. G3 is the proof the owner judges by eye, so it does not wait for the editor. Reserve G7 families and prompts before tuning and use the existing replay files for development. The [next worker assignments](design/editable-assets.md#next-worker-assignments) give inputs, outputs, comparison controls and stop conditions. The training checkout has its own schedule.

For P5 and P6, use the [training and evaluation instructions](design/training-experiments.md) and the newest entries of the [training log](training-log.md). The application experiments here did not modify the training jobs. The skin and attachment measurements supply new development cases for T1, with T2 and T3 evaluated against the same typed intent and final physical checks. Publish each model under its own reviewed data and model-card evidence.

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

## What works on 20 December 2026

The [earlier reference build](design/editable-assets.md#reference-driven-character) demonstrated separate props, cape and Unity playback. The front projection hid the loss of detail in the unobserved surface. The wrist attachment test missed a folded hand. Preserve CPU TripoSR as a draft and compare actual D2 texture, animated hand geometry and rear appearance before judging the next candidate.

In the [two new trials](design/character-integration.md#warrior-and-mage), Old Forge preserved more of the drawings. Both weapons bent when the walk was applied. The new language kept both weapons rigid using hand-built parts and calculated walks. It takes a program as input and has no image reader.

The [hybrid trial](design/character-integration.md#separate-experiments) now splits two textured TRELLIS.2 characters and swaps weapons without changing their walks. A geometry rule proposed both development grips but declined all six older meshes. The separate dragon trial reuses one saved body for two flight timings. Both experiments remain optional with the existing Studio defaults.

The first dragon uses a purpose-built surface, skeleton and calculated motion. Changing words alone can leave the pose tracks identical. `Program.performance` now carries the typed action, target, words, timing and checks for each phase. Preview and the checked D7 worker accept that input. The independent 99-joint transfer is a more demanding diagnostic and still fails grounded contact requirements.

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
| Import, Unity and GLB | The fresh mage and edited revision play a two-action sequence on one body in Unity. Independent Blender samples exposed robe deformation and between-key floor penetration. | Keep both checks. Complete native Unreal import and compare rendered surfaces, physical contacts and revision changes. |

The highest priority is preserving the right geometry and attachments through a change. In the first cycle, the textured dwarf spent 184 s in D2, 133.2 s in D4 and 76.4 s in D7. Repeating the same D4 input cost 49.1 s. A retry should identify the failed part, the effective parameter change, the expected measurement and the parent candidate to keep if the result gets worse.

### Experiments that can change the choice

1. Compare all three D2 implementations on the same approved pictures, with a common delivery budget, fixed seed lists and both native and delivered renders. Record facial landmarks, thin parts, missing geometry, weight transfer, total time, peak device and host memory, file size and critical misses. Keep separate results for bodies and props.
2. Start with a small model for part correspondence, grip location and attachment confidence. Render known separate assets with part IDs, depth, masks and sockets. Fuse, occlude and remesh copies. Split by the underlying body and prop families before augmentation. Compare with known sockets, simple geometry rules and T1. Use only cleared data.
3. Consider a geometry or texture adapter if errors remain on the original D2 surface after holding pose, cleanup and binding constant. Train a full generator only if the paired test identifies a recurring deficit that a smaller change cannot correct and a data and compute estimate supports it.

## Training and Hugging Face

**The training plan is [Making T1, T2 and T3 useful](design/useful-models.md)** (20 December, revised 21 to 24 December; **section 2E is the plan for making T2 great, with its result of 26 December at the top: start there**; **section 2D holds the end-to-end pass of 23 December and 2C the full re-evaluation of 22 December: read them first**; 2A the interim check, 2B what a person can ask and where it ends, 3A how it is tested, and section 8 the timetable): what a person gets from each model, why each falls short, and the rule that a change is tried for minutes, then for half an hour, before any long run. Follow the [P5 and P6 instructions](design/training-experiments.md) for the runs, splits and packaging. Use the [20 hour limit](design/model-comparison.md#an-experiment-limited-to-20-gpu-hours) for the separate grip experiment. Count the first timed trial against that allowance and budget the longer T2 and T3 comparisons separately. Keep a single training or heavy inference job on the GPU at any time.

Use [the release audit](../scripts/motion_release_audit.py) on the actual index, evaluation folders and staged checkpoint. The [training log](training-log.md) records the experiments. Development scores, performance on new rigs and owner preference answer separate questions.

| Track | Current evidence and remaining gap | Next experiment and budget reference |
| --- | --- | --- |
| T1 anatomy | 23 December: the picture finder passed its deciding test, 11 of 12 characters made fresh for it (10 were asked for), and is on by default. The product's own code agrees on four of them, and one character made live kept its sword and shield whole through an attack (seen, not measured). Known gap: a thing the generator drew and the brief does not name is not looked for. | [Section 8](design/useful-models.md#8-order-gpu-time-and-dates): nothing queued. On Hugging Face it is the finder as a tool (`t2mf-p5/release-t1`); there is no trained T1 to upload. |
| T2 motion | 26 December: a person's motion comes from a model of people (55 million parameters, one body, moved onto the character). By eye 58 of 60 clips look right on five characters of three makers (38 before), 47 of 56 for 14 more requests, 10 of 12 at first look on a new character (12 of 12 after the hips were repaired). Creatures keep the model of 24 December (174 of 202 requests without a fault). Weak: jumping jacks, side steps, short-legged cartoon bodies, animals of other makers (3 of 12); block, dodge, cast and shoot have no rule. | The package and its card are ready (`t2mf-p5/release-t2/bundle-people`). No more training now. Before any next run: write the CMU lessons again with level hips, look at ACCAD's reader and take the wrung backs out ([log](training-log.md)). |
| T3 critic | 24 December: the trained critic found 31% of real faults at best (bar 70%) and is not released. The measured checker (`forge-motion check`) picks among T2's tries, is printed with every clip the command makes, and ships with T2. It also names a body that hangs in the air. | No training. |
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
| Text or picture in, usable asset out | A GLB that reimports and matches the brief; rig and clip optional | Props 28 of 32. The production character exam has no clean accepted case. The prepared hybrid warrior has passed the narrower Unity attachment and animation checks. |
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
