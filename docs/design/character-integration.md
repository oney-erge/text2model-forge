# Character integration and acceptance tests

Start with [the grounded walk](editable-assets.md#first-assignment) and follow the [work queue](../plan.md#work-queue) for the remaining assignments. Use this file for the original S0, S7, S8, S10 through S12 and program editor (PE) experiments. Use the [model comparison](model-comparison.md) for the generation experiments and [the training instructions](training-experiments.md) for P5 and P6.

## Start here

For the G1 editor and G3 equipment assignments, keep the original comparison available as a control.

1. Record the current commit, worker versions and resolved profile. Work in a separate checkout with its own output directory. Check for active training and Studio jobs before reserving the GPU. Use copies of the saved inputs. Never change a run under review.
2. Reproduce [the six character versions](../asset-language.md#the-editable-character). Run the Blender test, then the Unity test on a machine with an active Editor licence. If Unity stops before import, record the error and continue with the isolated geometry comparison.
3. For G3, complete the equipment test while another worker checks the saved geometry on the CPU. Keep the reserved evaluation subjects separate. Defer new grip training until the controls and labels exist.
4. Write one result directory per attempt with the program, parent revision, hashes of every input, settings, actual worker request, outputs, per-frame measurements and renders. Include wall time, device and host memory, exit status, and the first failure. Use the actual GLB in every final check. Keep failed attempts in the comparison.
5. At handoff, update the corresponding row in the plan. Include the code revision, input and result directory, command, numerator and denominator, worst frame and unresolved decision. Never change a measurement threshold to make the example pass.

## Warrior and mage

On 19 December the two methods used the same design briefs. The inputs, amount of manual work and walks differed. Use these examples to diagnose failures. They cannot rank two automatic generators.

| Method | Where the model came from | Where the walk came from |
| --- | --- | --- |
| Old Forge method | A fresh transparent drawing for each character went through the TRELLIS.2 4B worker. Seed 42, reduction target 300,000 triangles, texture size 2,048. The warrior took 170.25 s and the mage 192.45 s at D2. | Forge fitted its 21 bone skeleton by proportions on a voxel copy. Blender estimated how much each bone moves each vertex. Forge mapped [Mesh2Motion](https://github.com/Mesh2Motion/mesh2motion-assets) `Walk_Relaxed` (Scott Petrovic and contributors, CC0) to that skeleton and transferred weights back to the textured surface. The walk plays in place. |
| New language method | [Two hand-written programs](../asset-language.md#warrior-and-mage) and purpose-built parts. The mage uses a MakeHuman head. Both grips and skeletons are known at construction. | Code places the feet and solves the leg angles from their lengths. The weapon follows the hand. The cape has its own motion. Blender replayed 121 poses at 60 Hz per character. The warrior advanced 0.900 m and the mage 0.792 m. Measured grip drift was zero on both. |

The old models resemble the drawings more closely. The mage's hood hides the eyes, the beard has gaps and the raw file has seven invalid normals. During the walk both shafts bend and the mage's free hand tears. The new mage remains stylized. Its staff clears the ground by 33 to 54 mm and touches only the grip among the tested surfaces. This is a carried staff. A planted staff needs a different contact rule.

The four animated GLBs had zero Khronos validation errors. Each old export had one warning about the parent of a skinned mesh. The comparison exercised workers and Blender directly. It did not exercise all Studio approvals, D10 or Unity. Neither route used a new trained motion model.

### Change only the weights on the old exports

On copies of the two old files, mark the weapon by hand. Fit one rigid transform to nearby grip points at each of the 36 exported key times. Give the marked vertices full weight on that new joint. Keep the original geometry, materials and body tracks. On a narrower shaft mask, fit the best rigid transform from rest to each pose. The values below are the largest RMS errors across poses, divided by the rest shaft's bounding box diagonal.

| Old export | Shaft vertices | Automatic weights | Manual rigid grip | Remaining failure |
| --- | ---: | ---: | ---: | --- |
| Warrior | 6,090 | 9.57% | <0.001% | The 95th percentile length of edges crossing the mask rises from 1.12% to 3.27% of body height. |
| Mage | 3,644 | 4.91% | <0.001% | The free hand and cape are still damaged. |

This isolates the effect of weights on shaft bending. The hand and weapon still share triangles. A straight shaft can therefore make the join worse. The hand masks belong to these two examples only. Exclude them from any held-out test. The delivery reader now checks an explicit grip joint separately and keeps the remaining body checks.

### Which component to replace first

1. Give the character an empty hand before fitting bones. Generate the weapon separately and place its handle at a named point in the palm. Move the whole weapon with the hand. Give the cape separate joints. Check the hand, shaft, cape, other arm and ground over every frame after export. Retain the complete concept as the visual target.
2. On a single empty-handed body compare the current placement and Blender weights with [UniRig](https://github.com/VAST-AI-Research/UniRig), which predicts bones and weights. Record bone names, map the same walk, freeze the same grip and compare joint movement, hand damage, foot sliding and worst frame. A previous 34 bone result with unnamed joints barely moved. Count an unmapped rig as a failure. [Puppeteer](https://github.com/Seed3D/Puppeteer) is a further candidate. Neither has earned a default change.
3. If a known grip fails, repair the assembly or export before training. If only the inferred grip fails, run the [grip study](training-experiments.md). If a missing hand or shaft is already visible on the raw mesh, rerun the [matched D2 comparison](model-comparison.md). Retain the original failures.

## Separate experiments

The December 19 [flight and equipment commands](../asset-language.md#dragon-flight) keep the old demos intact. Use the same part and phase syntax for different ways of making a model. A generator supplies the surface. A separate binding states which triangles and joints belong to which parts. A movement solver supplies a performance. A new body needs its own binding before its motion can be trusted.

| Experiment | What was measured | What remains open |
| --- | --- | --- |
| Calculated flight | The same stored 34 joint dragon advanced 29.562 m and rose 3.62 m. A cruise rate edit from 1 to 0.75 reduced cruise speed from 5.80 to 4.35 m/s over 17.4 m. Playback lasted 10 and 11 s. The 9,731,452 bytes containing the rest surface, skin and textures matched. | The animated GLBs were checked at 60 Hz in Blender, with 601 and 661 samples. Each walk retained at least two contacts. Maximum stance slip at those keys was 0.025 mm. Smoothing shifted takeoff and touchdown by a sample relative to the nominal change. This checks the designed rig. The 45 joint archive dragon and 99 joint Mesh2Motion dragon have different rest poses and hierarchies. |
| Reconstructed bodies with separate equipment | The program swapped the axe and staff in both directions. Each pair retained an identical animated body buffer. Blender reimport checked all 61 keys on each motion and grip alignment was within 0.000001 model units. A short handle fills the hidden section inside the grip. | Original gaps remain on the mage's beard and cape and behind the shield. The shield still travels with an arm region. Neither cape is a cloth simulation. |
| Surface stretching | Over 24 samples, the worst share of edges over twice rest length went from 2.175% to 0.022% on the warrior and from 4.263% to 0.249% on the mage. | The old denominator includes the weapon and the new one covers the body. Rig, movement and topology all changed, so the improvement cannot be assigned to one change. Keep the fixed-motion diagnostic above. |
| Grip proposal | On the two development meshes the proposed weapon triangles overlapped the manual selections by 96.8% and 98.4% intersection over union for warrior and mage. The same settings returned no grip on either saved D2 iteration of the wizard, dwarf or knight in w6pc. | Six files represent three extra designs. The wizard has a sleeve reaching the shaft, the dwarf a slanted axe and the knight a sword. Inspect the first missing contour before assigning a cause. A refused proposal still counts against coverage. |

Keep the following comparisons independent.

1. Freeze a new group of complete characters with upright staffs, angled axes, blades, occluded grips and empty hands. Mark hand regions, equipment triangles, grip point and axis. Include both hands and record which hidden surfaces are absent. Keep every view of a design in one split. The eight inspected files are development examples.
2. Compare separate generation against importing and splitting a fused surface. Give the empty-handed body and the weapon separate IDs from D0. For imports compare the circle detector, three manually placed points along the weapon including the grip, and T1. Score equipment overlap, hand loss, shaft angle, grip offset, abstentions and false attachments. Return uncertain cases to the editor. Apply the [P5.1 rules](training-experiments.md) before spending additional GPU time.
3. For flight, map the independent rig's shoulders, wrists, hand, toes and wing fingers to roles. Preserve rest angles and link lengths and solve the landing contacts in target space. Compare with the rig's own animation. Record clearance, planted foot motion, joint limits and the worst rendered frames. Reject incomplete mappings and keep the body unchanged. Do not treat a bone rename as a verified transfer.
4. Keep the textured import, procedural and hybrid methods selectable. Run all three on common briefs before changing defaults. Check the exported files in Unity when a licensed Editor is available. Continue the existing release and lineage checks.

## Which implementation to use

| Requirement | Current result | Next decision |
| --- | --- | --- |
| Armoured biped from a brief | Good within the supported parts. The example builds directly in GLB and is editable. | Keep as a selectable route. Validate the requested parts and motion before using it. Ask for an alternative on an unsupported feature. |
| Specific reference face, silhouette or outfit | Unverified by this example. The kit rejects a reference hash. | Keep D1 and D2 for a supplied picture. Preserve both the complete drawing and any edited construction views. |
| Native texture | Good on the first textured dwarf. The axe arm failed. | Keep the two checks independent. Save the rendered surface and inspect after skin transfer. |
| Fused rigid equipment | Failed on that dwarf. D4 cut 374 arm edges and detected no carried piece. | Author separate equipment or identify it before skinning. Treat missing contact evidence as unknown. |
| Voxel cleanup | Mixed. A single closed component can have severe surface damage. | Compare working meshes on the same source and run the shoulder test before choosing. |
| SDXL repaint | Poor retention of visible eye detail on the earlier nine. | Use only for uncovered regions after alignment. Compare against the unmodified native texture and a dedicated texture model. |
| Unity playback | Pending. The Editor refused its licence before loading the project. | Record the imported motions, material samples and six screenshots. Only then mark engine playback verified. |

The character example is one development case with known sockets and proportions. It does not measure arbitrary text generation or image fidelity. The earlier campaign had different briefs and different inputs. A comparison of one working example to zero fully confirmed campaigns would give a misleading success rate.

## Compare the working mesh

The [CPU experiment](../../scripts/compare_geometry_routes.py) uses the raw D2 export as a shape reference. At four camera angles, count the shared visible pixels whose depth changes by more than 1% of the longest side of the D2 bounding box. A missing pixel is outside that denominator. Inspect silhouette overlap, parts and renders as well.

| First D2 source selected for the original delivery | Saved Blender working mesh | Fitted shell | Indexed pieces in fitted shell |
| --- | --- | --- | --- |
| Knight | 9.18% | 4.68% | 8 |
| Wizard | 4.26% | 2.24% | 1 |
| Dwarf | 1.03% | 1.96% | 1 |

The knight's chest and helmet show holes after cleanup. The wizard loses detail at the beard and shoes. The fitted shell reduces the depth change on these two models but can join nearby surfaces. The Manifold comparison preserved 99.51% to 99.84% silhouette overlap and left hundreds of indexed pieces. On the first dwarf, joining coincident positions reduced the boundary count from 208,650 to 3, with 8,837 edges still incident to more than two faces. The visual and topological tests answer different questions.

The experiment ran on both D2 iterations of each character. The table uses the three original selected pairs, D2 iteration 1 and D3 iteration 2. Their D9 events recorded the generator surface. D3 is the working mesh for rigging. A hole there is a reason to inspect the transferred weights, and does not prove a visible hole on D9.

Run in a disposable environment, with the repository as the current directory. First check the selected evidence ID in the event log. Change the paths if replaying a different pair.

```powershell
$work = Join-Path $env:TEMP (New-Guid)
python -m venv "$work/env"
$python = "$work/env/Scripts/python.exe"
& $python -m pip install "numpy==2.5.5" "scipy==1.18.1" "trimesh==5.2.1" "pillow==13.0.0" "libigl==2.6.3" "manifold3d==4.0.0" "scikit-image==0.26.0" pytest
foreach ($name in 'knight','wizard','dwarf') {
    $root = "$HOME/Text2ModelForgeRuns/studio/runs/w6pc-$name"
    $raw = "$root/D2_geometry/iteration-01/trellis2.4b/trellis2_candidate.glb"
    $carrier = "$root/D3_cleanup/iteration-02/blender/candidate.glb"
    & $python scripts/compare_geometry_routes.py $raw --d3 $carrier --output "$work/$name"
    if ($LASTEXITCODE) { throw "Inspect the failed case $name" }
}
```

Read each `metrics.json` and `comparison.png`. Check the exact hashes and whether every method ran. The generated candidate shells deliberately omit textures. Never replace a textured source with them. Next, compare Blender and the fitted shell as carriers on the identical rig, motion and D2 source. Reject candidates with missing limbs, webbing between the weapon and body, failed hard gates or worse shoulder stretch. If neither survives, keep the earlier parent.

## Implementation order

### 1. Split generation from export

In `resources/adapters/trellis2_worker.py`, add an experimental export comparison behind an explicit switch. Inspect the pinned pipeline and record the actual inference resolution. Capture one sampled mesh before the exporter mutates it. Make two independent copies and compare the current remeshing option enabled and disabled with 300,000 triangles and 2,048 texture size. Hash the sampled input to both exports. Keep the production output path unchanged. Include a test where the first exporter mutates its argument.

Record raw face count, visible gaps, eye coverage, duplicate surfaces, connected components by indices and position, and nonmanifold edges. Then rerun D3 on both copies. If a defect exists before export, compare generators. If it first appears at export, change the exporter. If it first appears in D3, compare the carriers. A model swap cannot answer all three questions at once.

### 2. Keep a stable assembly

- Read the full D0 record once. Use the existing `prepare_assembly` and `make_props_apart` paths. Preserve ID, expected kind, material, side, parent, grip frame, source evidence and hash on each item.
- For text, retain the equipped design and generate the body construction view with empty hands. For an input drawing, compare the original with a masked removal and check the uncovered hand. A failed removal must stop a second weapon from being attached.
- Attach a one-handed sword at its grip using a right-handed frame. Keep the shield on its own forearm. For a two-handed axe, hold the first attachment rigid and solve for the other hand, respecting arm reach. If the second hand cannot reach, change the pose or grip spacing.
- Reuse the same body and motion for a rigid switch. Check maximum distances between grip and intended hand, top and bottom of the shield, blade length and direction, equipment intersections and movement of the protected eyes. Save the worst frame. Use known assemblies as positive controls, then detach a grip, reflect a frame and bend a blade as negative controls.
- At D9 save a table mapping each ID to node, mesh, primitive, material, rig joint and clip intervals. A fused mesh also requires a triangle map. Never reuse triangle indices after a remesh without checked correspondence. At D10 verify every source digest and use only the rendered assembly. Missing views require another render.

### 3. Turn the example into a general editor

The shipped experiment rebuilds this small program and compares the decoded outputs. The next worker should connect `asset_language/assembly.py` to Studio version storage. Preserve the full D0 constraints outside the editable projection. Store program, source digest, worker revision, effective settings and output digest separately. A cached result requires matching inputs and an intact output.

For each edit, load the selected parent, check the patch revision, compile, run only the necessary operations and read the resulting GLB again. Compare every protected selection and every unrelated mesh and clip. If any required change is missing or another property changes, keep the parent selected and retain the rejected result separately. Undo selects an existing parent and redo selects its child. Neither action grants approval.

Test a plain cape and a textured one. For a shared material, first identify the cape primitive or mask, then make an independent material or texture copy. Compare visible unlit color inside the mask and check unchanged pixels outside. For a flail, define separate handle, links and weight with joint limits. Reject a request for that simulation until the executor and collision tests exist.

### 4. Check the entire motion and compare edit readers

Persist D7 intervals through trimming, retiming and blending. For each phase, store its original words, target, hand, source, frame range and expected contact. Recover the exported world transforms at each keyed time and at 60 Hz. Compare the support foot during stance, root travel, both feet at takeoff and landing, and the expected hand trajectory. Flag a missing interval even if the whole clip is smooth.

Run `python scripts/score_armour_edits.py --out edits.jsonl` with the local model available and a new destination. Both readers start from the same program, alternate order and use the same executor. Count an exact edit only if all unrelated fields remain equal. Report refusal, bad schema, wrong operation, timeout and elapsed time per reader. These ten sentences are development cases. Freeze new wording, negations, repeated actions and unsupported edits before claiming an improvement.

| Reader, Qwen 3.5 9B locally | Exact edits | Total elapsed time for ten attempts |
| --- | --- | --- |
| General program reader | 4/10 | 12.10 s |
| Reader with supported operations and literal constraints | 10/10 | 4.98 s |

The general reader missed a flamberge, a helmet change, both rate changes and both action additions. The constrained reader uses the words in the request to limit valid options before asking the model. Its score includes this deterministic work. The timing includes retries and preview builds for successful proposals. This was one pass on one character, with no paired user preference test.

For optimization, offer only operations valid for the selected backend. Save the expected change, actual input difference, proposed value, score, cost and rejected alternatives. Compare three proposals with three deterministic choices at the same seed. A missing measurement cannot win. Disallow modifications to gates and approval state. Repeat on new characters before changing the default.

### 5. Decide whether to expand the kit

Run the same text brief through both routes. Keep the seed list, hardware, deliverable budget and maximum retries fixed where applicable. Score a failure to represent the brief as a failure in the overall table. Also show the supported subset separately. Include a supplied drawing, a fully covered face, a left-handed weapon, a two-handed axe, a staff, a chain, an ordinary unarmed figure and a hinged object. Compare editable versions, preservation outside each edit, time, peak memory, contact errors, import success and blind visual choices.

Keep the existing ten-brief exam separate. Continue the specialist route if it preserves the target parts and yields fewer failed edits within its declared scope. A general switch requires the existing product criteria, including eight of ten clean and no approved critical failure. Keep a human review of the final file and the existing release checks.
