# How Forge should build an editable asset

The [project plan](../plan.md#work-queue) gives the order of implementation. This is the proposed interface between the editor, Studio and the existing workers. The [language reference](../asset-language.md) describes the commands that run today.

If a mage carries a staff, changing it to a mace should leave the face and stride alone. Asking the mage to plant the staff on the ground changes the arm movement, the contact point and possibly the stride. The two operations need different information even if both start with the same picture.

```mermaid
flowchart TD
  U[Text, image, existing model or edit] --> D[Full brief and current program revision]
  D --> Q{Check available parts and actions}
  Q -->|Known dimensions and joints| P[Build the part and record its joints]
  Q -->|Reference appearance| I[Keep or reconstruct the textured surface]
  Q -->|Missing evidence| N[Name the missing part, view or capability]
  P --> B[Map part IDs to surfaces, joints and sockets]
  I --> B
  B --> A[Assemble and solve the requested actions]
  A --> E[Export and measure the actual file]
  E -->|Specific defect| R[Try a bounded change on a copy]
  R --> D
  E -->|Requirements met| V[Import, play and review]
```

A mage can use both branches in one revision. Keep the original image as the visual target even when making the staff separately. A crate can go from assembly directly to export. The same part ID identifies what the user selected before generation, after a remesh and in the game.

## Implementation results

The following experiments used the existing development assets on 19 December 2026. Local evidence is in `outputs/forge-holistic` beside the repository. The model training runs use another checkout.

| Experiment | Result | Remaining work |
| --- | --- | --- |
| Grounded procedural walk | Blender evaluated 833 samples at rate 1 and 648 at rate 1.3. Both advanced 2.079 m, with at least two contacts and maximum stance slip below 0.08 mm. | The live D7 worker still needs to consume the typed phases. |
| Persistent editor | Built the chest and six armoured character revisions, checked scope and reopened the saved projects through the CLI and Studio. Stale generation tests passed. | Adopt a full D0 run with automatic bindings and verified texture regions. |
| 45-joint transfer | The original mesh, texture, skin and dive remain in the GLB. The imported rig has labelled chains and aligned transforms. A reach adjustment and three corrections of the skinned soles reduced stance drift to micrometers in the sampled walks. | The source model is a simplified development asset. The worst surface penetration is about 4.8 mm and the full flight has a 70.5 mm sole target error during its performance. Do not qualify a new rig on these measurements. |
| Bound hybrid warrior | Changed the original two-second walk to 2.667 seconds, then replaced the axe with a staff from a prepared donor. Both retain the original body and motion keys. | Generate the next body with explicit part identities and acquire a new prop automatically. |
| Bound robot | Verified the requested 0.55 m/s against three rate candidates. The stored revision achieved 0.5475 m/s from an original 0.7300 m/s, preserving the other four clips. | Test the planner and more speed requests on a reserved set. |
| Unity | Unity 6000.5.3f1 imported five dragon clips in both root modes and the edited hybrid warrior. Each clip was sampled at 61 times with skin movement, duration and root travel checked. | Verify transitions, runtime controls and additional bodies. Unreal playback remains untested. |
| FBX conversion | Each of the five dragon actions exported to its own FBX and reimported in Blender with 34 bones, the original duration and 13 materials. | Verify material rendering and native Unreal playback. |

The Unity warrior report measures a 2.667-second walk, 16 bones and movement of its skin. The grip gap and relative grip angle were both zero at the sampled times. Blender separately measured a maximum gap of 15 nm across 81 frames on the axe and staff versions. Those results establish the rigid attachment and retiming for this development asset. The original source was textured with TRELLIS.2 and its hand locations were measured during the earlier hybrid experiment.

The current Studio runtime preserves preview artifacts under `studio/programs/<id>/revisions` and a single selected revision in `head.json`. It uses the Studio workspace lock and a generation counter. A typed D0 snapshot can be retained from a matching run. An imported interval is pinned to its exact input GLB and program hash, and every successful scoped edit publishes a new selected revision. The browser fetched the GLB's embedded images as blob URLs, which the page's content security policy rejected. Allowing those connections on model-viewer pages restored the colors in the running Studio.

## First assignment

G0 began with a two-second grounded walk from the saved flight program. This isolates a language and motion failure without changing the body, model weights or Studio settings. The grounded preview now passes. Use the regression and finish the connection to the live D7 worker. Reserve the [evaluation cases](#deciding-what-generalizes) independently.

From the checkout root in PowerShell 7 with the development environment active, run the [walk edit](../../examples/asset-language/flight/walk-only.edit) against the [original program](../../examples/asset-language/flight/dragon.forge). Confirm the imported package belongs to this checkout if several are installed.

```powershell
python -c "import text2model_forge as f; print(f.__file__)"
$e = 'examples/asset-language/flight'
$work = Join-Path ([IO.Path]::GetTempPath()) (New-Guid)
New-Item -ItemType Directory -Path $work | Out-Null
python -m text2model_forge program edit "$e/dragon.forge" "$e/walk-only.edit" --out "$work/walk.forge.json" > "$work/edit.json"
if ($LASTEXITCODE) { throw 'Check the example and its base revision' }
python -m text2model_forge program preview --flight "$work/walk.forge.json" --out "$work/walk.glb" > "$work/walk.json"
$code = $LASTEXITCODE
Write-Output "$work (preview exit $code)"
```

With this fixture at `b3b6b48`, `edit.json` reported `intent_only` for child revision `6c07ed37...` and proposed reusing the shape, paint, rig and bindings. Preview exited 2 with `expected takeoff, fly and land in order, optionally walking before and after`. The sequence edit replaces the flight in the original brief with a walk. The phase ID `crossing` differs from the verb `walk` to catch code that infers an action from a name. The current preview should exit 0 and write the GLB. Verify it in Blender using the independent JSON program.

```powershell
blender --background --factory-startup --offline-mode --python-exit-code 12 -P scripts/check_flight_glb.py -- "$work/walk.glb" --program "$work/walk.forge.json"
```

1. Turn this into a regression in [the language tests](../../tests/test_asset_language.py) and [the preview tests](../../tests/test_flight_preview.py). First record the existing failure. Prove separately that the motion handoff loses information. Compile two valid programs with identical phase IDs and durations, one walking and one waiting. The receiving code must distinguish their actions even if the free text is identical.
2. In [program.py](../../src/text2model_forge/asset_language/program.py), retain the original `Phase` through execution. `Program.performance()` currently puts the asset ID in `MotionProgram.action` and only the ID and fractional times in each `MotionPhase`. Add a typed companion per phase, keyed by program revision and phase ID. Carry action, target ID, words, seconds, rate, required roles, expected contacts and checks. Preserve old serialized files. Convert phase IDs longer than the motion name limit with a reversible table or reject them explicitly. Never truncate two IDs to the same name.
3. Feed the same typed phases to preview and the D7 adapter. Add a unit test at the adapter boundary even before Studio uses it. Distinguish an unbound requirement, a resolved target and an observed contact. Bind each check to its phase after the rig is known. Keep `program compile` usable without a rig. It can report missing bindings. A successful compile alone cannot establish playback.
4. In [flight_motion.py](../../src/text2model_forge/asset_language/flight_motion.py), accept a single grounded walk and keep the original flight sequences legal. Remove the unconditional takeoff lookup in `_sample` for the grounded case. Reuse the existing stride and leg solution. Preserve duration and rate limits. Move the old `[WALK]` rejection in [the motion tests](../../tests/test_flight_motion.py) to a positive test. Keep the broken flight orders, missing landing and reversed sequence negative.
5. Extend [the Blender reader](../../scripts/check_flight_glb.py) to accept the expected program independently of the export receipt. Match its revision, target, action and intervals to the selected clip. A walk requires no flight events. A full flight still requires one departure and one return inside the requested intervals. A static rest file must stay static. A corrupt receipt must fail even if the mesh looks right.
6. Run the command again and keep `walk.json` beside `walk.glb`. Compare against the [original and retimed flights](../asset-language.md#dragon-flight), then measure the independently imported walk. Use the same stored body as the control for the reuse check. A referenced rest GLB changes the program revision, so derive the patch base from that program before replaying the edit. Keep the original fixture unchanged.

### Walking between animation keys

At rate 1 compare 121 observations over two seconds with the approach in the original flight. Expect 2.079 m forward travel within the reader's 0.1 mm tolerance, four distinct first liftoffs, at least two supporting feet throughout and no airborne interval. Use the original 0.05 mm contact band and 1 mm limits for stance slip and floor penetration. Freeze the reference stance windows from the original solved gait. Measure displacement from the first contact point of each stance over the whole window. Losing contact between keys must not restart the slip calculation.

In a CPU replay of the first walk in the original flight, all 121 stored poses had at least two feet in contact. At 80 of the 120 midpoints fewer than two sole centers fell within the contact band. The vertical difference was a fraction of a millimeter, enough to affect the measurement of foot contact. A visible jump would require separate evidence.

| Keys per second requested | Midpoints with fewer than two contacts at rate 1 | At rate 1.3 |
| --- | --- | --- |
| 60 | 80 of 120 | 70 of 93 |
| 120 | 0 of 240 | 2 of 185 |
| 180 | 0 of 360 | 0 of 277 |

For the grounded example, try storing 180 keys per second while retaining the 60 Hz comparison grid. The extra keys affect the exported animation size. Measure that cost and try adaptive insertion around failing intervals before applying this to other bodies. Keep the original flights as controls with their original checks. Compare those with the new interpolated measurements separately.

To reproduce the comparison, use the first walk of the original sequence at `b3b6b48`. Sample `pose` on equal intervals, rounding the interval count up from duration times requested frequency. Store local rotations and root translation as 32-bit floats. Confirm the rate 1 tracks at 60 Hz agree with the saved flight. Interpolate between keys with spherical interpolation for rotations and linear translation. Apply the skin and inverse binds to the ten sole vertices per foot identified by the Blender reader. Check their centroids at keys, eighths of each interval and the comparison grid. Use exact timestamps at rate 1.3. The higher densities were measured in memory on this approach only. Verify the new walk GLB and the full skin in Blender before adopting a setting.

Reject a stationary copy, a sliding foot and a clip with flight mislabeled as walk. Compare rest positions, skin, images and materials with the parent.

Keep the original flight's 10 and 11 second results and separate the two-second walk from any claim of general transfer. For source changes, follow [repository verification](../../AGENTS.md#verification), including the full tests and demo. Return the old failure, new commands, GLB, input and output digests, playback measurements, side view and worst frame. If Blender is unavailable, report which checks ran and leave playback open. G0 needs no model training.

## One editable asset

G1 stores the program and a mapping from its parts to the delivered file alongside the full D0 spec. Use the current [Studio models](../../src/text2model_forge/studio_models.py), [assembly projection](../../src/text2model_forge/asset_language/assembly.py) and [articulation types](../../src/text2model_forge/articulation/contracts.py). Keep the [Studio and worker stage identifiers](../pipeline.md#stage-identifiers) compatible.

| Record to persist | Owner and minimum content | Failure to catch |
| --- | --- | --- |
| Design revision | Coordinator. Asset ID, parent revision, full spec hash, program hash, ordered patch, original words, references, protected regions, negative constraints and proposed changes. | Projecting D0 into a program discards a shield, a constraint or a request. |
| Part binding | Assembly. Part and parent IDs, physical behavior, source and current mesh hashes, triangle or primitive selection, material and UV set, skeleton role, socket frame, scale, confidence and evidence source. | An old triangle number now identifies the face. |
| Body and action binding | Rig and motion workers. Rig hash, axes, rest transforms, roles, limits, contact sites, per-phase inputs, source clip or solver, output times, blend windows and root policy. | A left-hand strike becomes a right-hand strike or the second walk disappears. |
| Build result | Coordinator. Input digests, effective settings, worker and model revisions, seeds, selected source and fallback reason, output hashes, cost, errors and inherited rights. | A cached file came from another generator or a changed reference. |
| Delivery observations | Independent reader. Exact output and assembly hashes, part and phase IDs, requirement, method, units, expected value, measured value, status, worst time and view. | The reviewer saw the body alone or measured yesterday's clip. |

Extend Studio's typed contracts with a versioned field that old runs can omit. Open those runs through the current path until the user opts in and preserve their original evidence. Keep the immutable design revision separate from the Studio save counter. Use the program hash to validate `Patch.base` and the selected design and run revisions to reject a concurrent write. Two builds can share an identical program and have different source meshes.

- D0 keeps the full intent. `from_spec` currently projects static or deformable bodies and rigid equipment. Preserve every remaining field. Require explicit joints for a chest and pin locations for a cape. Store concept, construction view, rest GLB and finished GLB as distinct typed references. The flight example currently uses `reference` for the rest file. An old hash alone cannot identify the type.
- Keep `.forge` v1 and its JSON equivalent readable. Start with the existing part, phase and patch operations. Put evidence outside the authored language. Version any new syntax, supply a lossless converter and keep old fixtures. A language model may propose edits. Only the coordinator may select files, bind IDs, write revisions or invoke workers.
- Before building, intersect the requested behaviors with what the installed executor supports, the available bindings and the permitted sources. Return the missing action, role or selection when that intersection is empty. A missing wing can block flight while walking still works. Never silently change the requested body or action.
- Build a child in a fresh directory. Reuse a recipe only after matching all effective inputs, including setup, code, bindings and actual output hashes. Reopen the child, check the promised change and verify everything outside its scope. Save atomically against the selected parent. A stale, failed or interrupted attempt keeps the parent usable and records its reason. Undo and redo select saved versions. A new edit after undo creates another child.
- Preserve `StudioStore.decide()`, append-only evidence and the existing invalidation rules. An edit, retry or rejection still invalidates downstream stages. Cache reuse can save computation when dependencies match. Recompute evidence for the current assembly and obtain the required decisions. Only D0 can change applicability. Test a recompile from static to animated, stale approvals, rollback and an old run with no program.

### Which parts to rebuild

| User edit | Rebuild and measure | Protect |
| --- | --- | --- |
| Make the cape red | Isolate its material or texture region, measure color and recheck the export. | Face, other texels, rig and decoded motion tracks. |
| Replace a sword with a mace | Replace just the prop. Refit grip, measure reach and collision. If a pose change is needed, expose that change before applying it. | Body surface, other equipment and unrelated clips. |
| Slow the walk, then jump | Change the selected rate and add one phase. Recompute the clock, transitions, contacts and dependent cloth. | Static geometry, skin, textures and unrelated clips. |
| Lengthen the legs | Rebuild the affected anatomy, skin, dependent sockets and motion fit. Recheck the original design. | Other part identities, action intent and unaffected texture regions. |
| Convert a box to a chest | Split base and lid, supply hinge and stops, rebuild stage applicability. | Base dimensions and exterior finish if requested. |

Compare exact hashes for reused buffers. Repacking can move bytes, so also compare decoded geometry, topology, texels and tracks in common coordinates. If the order changed, keep the affected check unresolved until the correspondence has been verified. Reopen a saved revision in a fresh process, replay its patch chain, undo it and compare the selected artifacts to their stored hashes.

### Bound imports

The existing interval and material readers can edit an imported GLB within a persistent project. The binding must name the exact source hash and program revision. Retiming preserves the original binary and changes the selected clock. A prepared rigid prop replacement copies its mesh, materials and embedded texture buffers to the assembly and retains all previous animation channels. The prop must already be aligned at the named socket.

To reproduce the textured warrior trial, set `$source` and `$donor` to the two saved GLBs from the earlier [hybrid experiment](../asset-language.md#textured-equipment-experiment). Use `warrior.glb` and `warrior-staff.glb` from its prepared assembly folder. Their grip placements were reviewed during that experiment.

```powershell
$e = 'examples/asset-language/hybrid'
$workspace = Join-Path ([IO.Path]::GetTempPath()) (New-Guid)
New-Item -ItemType Directory $workspace | Out-Null
$program = python -m text2model_forge program compile "$e/warrior.forge" | ConvertFrom-Json
$binding = @{
    kind = 'interval'; revision = $program.revision
    source_sha256 = (Get-FileHash -LiteralPath $source).Hash.ToLowerInvariant()
    phase = 'march'; clip = 'walk'; start_s = 0.0; end_s = 2.0
}
$binding | ConvertTo-Json | Set-Content "$workspace/binding.json" -Encoding utf8NoBOM
python -m text2model_forge program project --workspace $workspace --id warrior import "$e/warrior.forge" $source "$workspace/binding.json"
@("from $($program.revision)", 'rate march 0.75') | Set-Content "$workspace/slower.edit" -Encoding utf8
$edited = python -m text2model_forge program project --workspace $workspace --id warrior edit "$workspace/slower.edit" --generation 0 | ConvertFrom-Json
python -m text2model_forge program edit "$e/warrior.forge" "$e/warrior-staff.edit" --out "$workspace/donor.program.json"
@("from $($edited.receipt.revision)", 'shape weapon staff', 'paint weapon "walnut and turquoise"') | Set-Content "$workspace/staff.edit" -Encoding utf8
python -m text2model_forge program project --workspace $workspace --id warrior replace "$workspace/staff.edit" --part weapon --donor $donor --donor-program "$workspace/donor.program.json" --generation 1
python -m text2model_forge program project --workspace $workspace --id warrior export --generation 2 --out "$workspace/warrior.glb"
```

Inspect the stored receipts and open the GLB in Studio. Use the [hybrid Blender reader](../../scripts/hybrid_equipment/stills.py) on the exported file to verify the hand parent, scale and grip at every sampled frame. An import with one interval binding can optimize a forward speed when the binding identifies the measured joint. For the [saved robot](../asset-language.md#studio-and-motion), import its program, GLB and interval JSON, then run `program project --workspace $workspace --id robot speed 0.55 --generation 0`. The current candidate set is the existing timing optimizer's three rates.

## Movement on another body

First transfer the movement to a known skeleton, then ask Forge to identify its joints automatically. Fit a skeleton to a newly generated surface only after those tests pass. Testing all three operations at once can make a bad shoulder weight look like a bad flight algorithm.

| Input | Use | Expected evidence |
| --- | --- | --- |
| Procedural 34-joint rest model | Control for solving, exporting and measuring. | Original flight, slower flight and the G0 walk. |
| Archived 45-joint textured dragon | Develop the adapter on a different skeleton. Compare a reviewed role map with the automatic proposal on the same file. | An added walk and flight. The original dive, skin and material stay intact. |
| 99-joint dragon from Mesh2Motion | Use for an automatic challenge after freezing the adapter. Its inspected structure makes it a development case. | No new code or hand mapping. A refusal is a coverage miss. Use separate native motions only for comparison. |
| Fresh textured reconstruction | Test the complete D1 through D10 path on a previously unused concept. | Verify actual rig fitting, weights, transfer and playback separately. An unskinned input must first go to rigging. |

The transfer command now accepts a normalized articulation specification and a matching embedded GLB. It derives chains from groups and parent relations, checks the inverse binds, estimates sole patches from skin weights and appends the new animation. A grounded action can use the same solver on four-legged rigs without wing roles.

```powershell
$out = Join-Path ([IO.Path]::GetTempPath()) (New-Guid)
New-Item -ItemType Directory $out | Out-Null
$archive = '../outputs/forge-motion-hf-submission/model/examples'
python -m text2model_forge program transfer examples/asset-language/flight/dragon.forge --source "$archive/dragon-textured.glb" --rig "$archive/dragon.json" --out "$out/transfer.glb" > "$out/transfer.json"
blender --background --factory-startup --offline-mode --python-exit-code 12 -P scripts/check_transfer_glb.py -- "$archive/dragon-textured.glb" "$out/transfer.glb" "$archive/dragon.json" --out "$out/playback.json"
```

The next adapter should handle the inspected 99-joint skeleton's rotated bind frames, extra root above its hips, toes and branching wing fingers. Reconstruct the original mesh in its rest frame and prove the inverse transform before solving. Identify the effector from its semantic foot role even when toe joints follow it. The current importer refuses the nonaligned rig. The Blender reader reports the result as a diagnostic because a matching joint trajectory can still have a deformed or penetrating surface.

The saved 34 and 45 joint models have three common joint names and no identical named parent-child edges. The ratio of the spans between wing hands is 4.28. The ratio of front to rear foot spacing is 2.06. One scale factor cannot reproduce both. Measure the actual links and contact sites of the target.

Resolve `outputs` beside the checkout and `t2mf-native` under the user's home directory. Check each local file against its recorded SHA-256. If unavailable, keep the portable G0 test and register a new licensed pair under distinct fixture IDs. Keep private inputs out of source control.

| Relative path | SHA-256 |
| --- | --- |
| `outputs/forge-motion-hf-submission/model/examples/dragon-textured.glb` | `43bb01db1d3c5a994b20ba9cde9c39a74e6e72a2163504da62decc9dc8cce36c` |
| `outputs/forge-motion-hf-submission/model/examples/dragon.json` | `0d9785bd2bc49a6c63d8c255f176644a4fa84e794f31fecb6774504c4ca53928` |
| `t2mf-native/data/mesh2motion/app/static/assets/dragon/model.glb` | `ef7210fa742197fc884e4f8df78f8472c1e42afd9d2f59698faa60cd1cbcb479` |

1. Read the hierarchy, rest pose, skin, inverse bind matrices, mesh transforms, units and clips. Reconstruct the skinned surface at rest before applying motion. Use meters. For the flight Y-up, +Z-forward convention to the Z-up, -Y-forward solver use `(x, -z, y)`, then the inverse on export. Convert rotations by basis change, include the scene parent once and test a round trip with asymmetric landmarks. Detect reflections and left-right swaps.
2. Describe chains by role, side, order, local axes, rest lengths, joint limits and contact patches. Start from [semantic_map](../../src/text2model_forge/articulation/retarget.py). Rank alternatives by hierarchy, direction, sidedness and reach. Save a target-to-source table and ambiguous or missing roles. A forefoot and a wing wrist are different roles. A second candidate with the same evidence needs review. Keep optional extra joints at rest relative to their parent or specify how rotation is distributed down their chain.
3. Run identity transfer, the existing relative retargeter and a target-space solve on the same source action. The current retargeter requires identity bind rotations. For nonidentity binds, derive a reversible aligned working rig and verify the reconstructed rest pose before solving. Until supported, refuse that transfer with a reason. Retain the original inverse binds in the render file. Never overwrite a source's rest rotations to satisfy the reader.
4. Fit stride and clearance to leg reach, wing stroke to span and joint limits, and landing to the actual ground. Start with the target rest pose, place the feet and solve joint angles. Keep declared distances and speeds in world units. If the target cannot reach, report which constraint failed. [plant_contacts](../../src/text2model_forge/articulation/ik.py) corrects horizontal sliding. Measure vertical penetration separately. Set `loop=False` for a traveling sequence.
5. Measure the exported skin at every key, exact phase boundary, interpolated midpoint and on a 60 Hz grid. Use bound sole and wing patches across primitives in world space. Report support, penetration, slip per stance, joint limit violations, wing clearance, displacement, lift and touch times. Preserve the current G0 fixture limits. For other scales freeze physical tolerances and contact definitions against reviewed native motion before judging transfer. Include meters and fraction of leg length. Check the worst front, side and rear frames.
6. Remove a required wing role, exchange the feet, mirror the frame, offset a bind and demand an unreachable step. Missing data must produce an explicit reason. An invalid body must never be marked playable. If the reviewed map fails, fix coordinate conversion, skinning or the solver. If only the inferred map fails, work on role identification. If both maps pass, freeze the code before opening the reserved rig.

Keep [the current flight loader](../../src/text2model_forge/asset_language/flight.py) strict about its own rest hashes. Test general import and mapping in the articulation package with renamed joints and reordered nodes. Any solver that selects a special case by character name, asset hash or a fixed joint count fails the automatic transfer test.

## From a picture to editable parts

In G3 keep one assembled design as the visual reference. For construction use an empty hand and a separate prop whenever possible. A damaged imported hand can require another view or a newly generated region. Preserve the old file and label the reconstructed region as inferred.

| First place the defect is visible | Compare on the same input | Action |
| --- | --- | --- |
| D0 or D1 | Original request, side, part count, protected features, approved drawing and construction views. | Repair the description or a local image region. Keep unedited areas registered to the original. |
| Raw D2 or its export | Native sample, two independent exports of that sample and matched cameras. | Compare generators only for errors on the native sample. Inspect reduction, remeshing and UVs for export damage. |
| D3 to D6 | Render surface, working mesh, transferred weights, rest pose and shoulder movement. | Repair the carrier or correspondence. Check the rendered skin again before changing the generator. |
| D7 | Correct rest pose, wrong movement, hand, grip or landing. | Check target roles, clock, reach, selected motion and constraints. |
| D8 | Original texture and unlit crops before and after a local repair. | Check visibility, camera alignment, UV coverage and the chosen material. Revert changes outside the target. |
| D9, D10 or engine | Same decoded assembly and pose, package, review board and imported asset. | Correct the missing primitive, stale view, shader, transform or clip mapping at the first divergence. |

This comparison decides whether to invest in training a generator, fitting a joint or fixing a file conversion. Keep the same pose and cameras while isolating a cause. Use the [matched comparisons](character-integration.md#implementation-order) to change one component at a time.

### Reference image and level of detail

- Trace [the make command](../../src/text2model_forge/cli_make.py), [assembly preparation](../../src/text2model_forge/articulation/assembly.py) and [Studio D1](../../src/text2model_forge/studio_pipeline.py). An equipped user image can remain unchanged after removing the weapon from the construction spec. Test a supplied image with explicit separate props. Require the approved original, a verified empty hand and one isolated image per intended prop. Block duplication before D2. If reliable separation is unavailable, offer the fused import route explicitly. Keep deterministic image cutouts.
- Test the original fused import, a separate build and a procedural control on the same brief. Start with a right-handed weapon, left-mounted shield, a carried staff and an unarmed negative. Include a two-handed axe and a sleeve hiding a grip. Use the [generator and memory comparison](model-comparison.md) before changing the default. Keep TRELLIS.2 as the first textured body candidate on qualified hardware. Use InstantMesh for draft tests and Hunyuan3D as an alternative. Record the actual route and any unavailable worker.
- Separate reconstruction detail from delivery cost. Expose the supported sampling resolution, texture size and reduction budget per part. Report the actual values read by the worker. A fixed sampling grid stays fixed even when the triangle target increases. Preserve a detailed source. Derive lower detail meshes from that source and verify thin edges, eyes, sockets, skin weights and protected features again at each level.

### Face, equipment and export

Carry each visible eye from the approved view into matched neutral and moving crops. Save camera, side, landmark, region mask, image coordinates, visible surface, triangle and material correspondences. Inspect unlit color before changing a texture, then relight for review. When an approved visor hides an eye, check the visor and mark the eye as unobserved. If an eye should be visible, the absence of that eye fails its own requirement even when the hat and colors match. If the eye was present in D2, find where it disappeared before trying new paint. A D4 skeleton landmark alone cannot locate painted pixels.

D9 must read both skinned primitives and rigid child nodes. [The inventory](../../src/text2model_forge/asset_language/assembly.py) can say `joined_unmeasured` for a matching source hash and bone. Extend [delivery measurements](../../src/text2model_forge/articulation/delivered.py) to establish actual contacts. Apply the known offsets to the hand and handle frames, then measure their world-space separation and angular error through every action. Measure shaft rigidity separately because a rigid weapon can still detach. Test [a 10 cm displacement](training-experiments.md#grip-pilot-to-implement), wrong hand, duplicate weapon, bent blade and missing arm. Save the worst pose for each.

Keep D10's existing full spec and view hash checks when comparing the requested, constructed, joined, rendered and imported IDs. Rebuild missing views when the file is intact. An approval for the body alone cannot settle a requirement on a shield.

## Actions and physical behavior

G4 gives each action required body roles, entry and exit conditions, allowed contacts, units, adjustable parameters, supported motion sources and measurable results. Reuse [the existing predicates](../../src/text2model_forge/articulation/predicates.py). Require a working producer and a check before exposing a verb to the editor. A new family should describe how its parts connect and which actions apply. A genuinely new behavior can require a new solver, captured motion or training.

| Behavior | Reuse across assets | Contract |
| --- | --- | --- |
| Static or hinged | Crate, lid, door, robot panel | A fixed parent, local pivot, signed angle and stops. Keep the base still. |
| Rigid held or mounted | Mace, staff, shield, helmet | Preserve distances within the part. Follow a named grip or mount. A second hand constrains the pose. A planted staff also needs a ground interval. |
| Locomotion | Person, wolf, winged quadruped, robot | Declare leg chains, gait, support pattern and terrain. Reuse contact solving. Preserve different footfall orders. |
| Wings and tail | Dragon, bird, mechanical wing | Select stroke and secondary chain behavior independently from the ground gait. A prescribed path makes no aerodynamic claim. |
| Cloth or articulated links | Cape, hair, flail | Pin cloth at the shoulders. Give the flail a rigid grip, jointed links and a weight. Measure collisions and stretch. Bake supported motion. Refuse unsupported simulation. |

Start with a flat floor. Compile a timeline for a one-shot performance and a set of callable clips for gameplay. Give each repeated action its own phase ID and track the requested times through trimming and blending. For an authored phase, elapsed seconds equal nominal seconds divided by rate. A speed in m/s is a separate request and needs a measured distance. Keep simultaneous actions on disjoint joints or solve shared constraints together. If carrying a shield conflicts with a two-handed grip, ask which action to keep.

Test walk alone, walk twice with different rates, walk then jump and a full flight. A grounded body needs a launch before sustained flight and an airborne body can land. A loop must join in relative pose, velocity and contact state after removing intended root travel. For a transition such as takeoff, verify continuity at both boundaries. A walk with a start and a stop needs a separate continuous cycle for looping.

For each phase first check source eligibility, including rights, compatible joints, contacts and requested style. Use a known solver for precise controls, a compatible recorded clip for available performances and T2 as a candidate for new motion. Apply the same target fit and independent playback checks. A fallback that changes the requested action needs explicit review. Store which source actually played and why alternatives failed.

## Text and repairs

The editor needs to know what the selected asset can do. A user should be able to type "keep the wings folded and walk", select the affected phase, see the proposed changes, preview the child and undo the edit. Offer a text field and part or timeline selection over the same patch interface. A saved structured patch must replay without calling the language model again.

1. Generate the allowed IDs, operations, value ranges and action prerequisites from the current asset and installed workers. Resolve clear quantities and explicit IDs in code. Use the local model for language variation and ambiguity. Retain the user's words and unresolved clauses. A request containing two edits must account for both before committing either.
2. Translate to a validated draft or patch with the current revision. Compare the result with the semantic requirements. Distinguish "make the cape red" from "keep the cape red" and "slow the second walk" from changing both walks. Show the proposed changes and cost. Refuse a stale revision, unknown part or unsupported operation. Changing only the prose to "hover and breathe fire" must never count as execution.
3. Feed the observer the requirement, selected part, traces, matched views and worst frames. For a wrong cape color, determine whether the intended material exists, whether another part shares it and whether the error appears under neutral lighting. For a missed landing, inspect clearance and support through the whole interval. A pair of images cannot establish either a loop or a planted foot.
4. Reuse [the stage optimizer](../../src/text2model_forge/stage_optimizer.py). Each allowed repair has a bounded input, a worker that reads it, a predicted measurement and a rollback. Code rejects unchanged effective requests, repeated failed candidates and out-of-scope changes. Run a child under the existing attempt, time and memory budgets. Keep the parent on failure, an unknown required measurement or a regression on a protected feature. Preserve all attempts and the cost of rejected ones.
5. Compare no repair, a fixed rule and the local planner from identical parents. Use the [paired repair protocol](character-integration.md#4-check-the-entire-motion-and-compare-edit-readers) with at most three attempts per repair method, subject to the tighter existing budget. Measure corrected outputs, new defects, extra time and actual settings read. Keep the simpler method on a tie. T3 may rank surviving motions after physical checks. It cannot waive a failed contact or decide release.

The observer describes evidence, the planner proposes a change and the coordinator writes it. Keep Studio's existing ownership, autonomy, lineage and export checks. Distinguish a manual decision from an agent or judge decision. The editor must show which requirement is unresolved, the last good version and the next useful action.

## Engine playback

Use [glTF 2.0](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html) for the common GLB and deliver the editable source separately. Keep a manifest linking each part, material, socket, clip, event and revision to its exported ID and file hash. Include scale, axes, collision shapes, level of detail, expected root displacement, controller transitions and the permitted source lineage. A renamed animation needs an explicit mapping.

| Check | Method | Reject or leave open |
| --- | --- | --- |
| Independent read | Decode the GLB, validate it and sample the imported object in Blender. Compare bind, textures, animation and world-space contacts. | Missing primitives, unexpected root transform, unresolved UVs or invalid skin. |
| Unity | Start from [the animated GLB project](../asset-language.md#import-in-unity) with its pinned package. Extend its character-specific checks to read the manifest. Inspect [glTFast import results](https://docs.unity3d.com/Packages/com.unity.cloud.gltfast@6.14/manual/ImportEditor.html). | Sprite tests, compiling the script or a license exit leave playback unverified. |
| Unreal | Make a skeletal FBX and separate animation files for the same skeleton. Use [Epic's FBX workflow](https://dev.epicgames.com/documentation/en-us/unreal-engine/fbx-animation-pipeline-in-unreal-engine). Match each imported sequence and material to the manifest. | A Blender reimport only verifies the conversion. Record native results separately. |

For the tested Unity import, generate a named clip package and stage a clean project. Use the licensed Unity Editor matching the version in `examples/asset-language/unity/ProjectSettings/ProjectVersion.txt`.

```powershell
$out = Join-Path ([IO.Path]::GetTempPath()) (New-Guid)
New-Item -ItemType Directory $out | Out-Null
$program = 'examples/asset-language/flight/dragon.forge'
python -m text2model_forge program preview --flight $program --out "$out/dragon.glb"
python -m text2model_forge program clips $program --source "$out/dragon.glb" --clip sea_drake --root body --out "$out/actions.glb" > "$out/actions.json"
& ./examples/asset-language/unity/Stage-ForgeActions.ps1 -Glb "$out/actions.glb" -Manifest "$out/actions.json" -Destination "$out/Unity"
```

With `$editor` set to the Unity executable, start the Editor in batch mode. Repeat from a new folder with `--in-place` on the clip extraction command. The importer writes `Evidence/actions-import.json`. Open `Assets/ForgeActions.unity` to select and preview the independent actions.

```powershell
$arguments = '-batchmode -nographics -quit -projectPath "' + "$out/Unity" + '" -executeMethod ForgeActions.Import -logFile "' + "$out/Unity.log" + '"'
$process = Start-Process -FilePath $editor -ArgumentList $arguments -PassThru -Wait -WindowStyle Hidden
if ($process.ExitCode) { throw "Unity returned $($process.ExitCode)" }
Get-Content "$out/Unity/Evidence/actions-import.json"
```

The current importer measures the requested clip duration, movement of joints and sampled baked skin, and actual horizontal travel. For a prepared hybrid attachment, the manifest can specify `attachment_part` and `attachment_socket`. The same reader verifies their relative transform through the renamed or retimed clip. Its scene player selects individual actions. Gameplay transitions, collision-safe weapon swaps and native rendering are separate verification tasks.

First verify a basic walk, then use the chest, the edited biped, the textured equipment and the transferred dragon. Import into a clean project and compare with the measurements required by the source revision. Check handedness with an asymmetric item, measure height and distance in meters, confirm skin displacement and inspect unlit and lit surfaces. Include a deliberate missing clip and a wrong material as controls.

Build a controller with separate walk, takeoff, flight and landing actions where supported. Trigger a walk from idle, change speed, transition into flight, loop, land and resume walking. Reload the saved project and repeat. For a character, change equipment during playback and verify the same clip time, grip and body. For the chest, command the lid independently of the base. Compare a fresh import and an update of the previous revision. Capture the actual running view and decoded positions at the same action times.

When testing root motion, apply the clip's intended travel once through the animation. In place, remove the chosen travel from the skeleton and let the controller supply it. Record which system owns vertical movement and measure foot travel in the resulting world frame. Fail a moving test if the resulting displacement doubles or drops to zero. Keep the GLB verdict and each engine verdict separate.

## Deciding what generalizes

G7 uses the existing product exam and a separate transfer assessment. The following counts are a proposed minimum for the latter. Freeze the design families, sources, rig ancestry, prompts, expected operations, allowed intervention, budgets and measurement definitions before tuning. While the reviewer locks the private sample, work on controls and classify any inspected example as development data.

| Reserved group | Task on a new design | Deliberate failure for the reader |
| --- | --- | --- |
| Static and hinged objects | Preserve a static asset. Change a lid and open it on another object. | Translate the entire base. |
| Equipped bipeds | Recolor a cape, switch a weapon and walk then jump. Include an equipped input image. | Duplicate the weapon, detach a grip or erase a visible eye. |
| Mechanical characters | Repeat a walk at two rates and raise the specified arm. | Move the opposite arm or warp a rigid panel. |
| Ground quadrupeds | Plant feet and change stride on different proportions. | Slide a stance foot. |
| Winged creatures | Grounded walk, launch, sustained flight, landing and walk. Include a new reconstruction. | Omit the landing or freeze a wing. |
| Flexible or linked parts | Carry a pinned cape or swing an articulated chain. | Detach a pin or bend a rigid link. |

Use four independently sourced designs per group, two from text and two from a supplied image or model. That gives 24 designs. For each, lock an initial instruction and two successive edits, each with a separate paraphrase. Run the same edit chain with each wording from a clean parent. Keep grouped results by design. Rewording, seeds, repeated frames and alternate views do not increase the number of independent designs. Exclude all three inspected rigs, derivatives and related movements from the blind set. An unavailable evaluator or missing input leaves a test open.

Keep the negative controls separate from user tasks. For each injected defect, regenerate a valid test receipt for the altered file in an isolated fixture and retain an intact sibling. Require the intended defect, part and phase to be identified on the altered file only. Test stale hashes separately so a rejected digest cannot earn credit for detecting a sliding foot.

Record four comparisons separately.

- Old Forge method, using its normal inputs and the same time and retry limits. Preserve an untouched checkout and configuration snapshot.
- New language method, using only its supported constructors and solvers. Count unsupported designs in total coverage.
- Hybrid method, with automatic bindings. Hold the drawing, seed list, hardware and delivery budget fixed where the methods share them. Compare paired outcomes on the same subjects. Keep native results beside delivered ones.
- Hybrid method with reviewed bindings, as a diagnostic. Record the corrective work and minutes spent. Exclude assisted outputs from automatic successes.

To attribute an improvement, change only the mapping on one rig, the skin on one mesh, the generator on one drawing or the motion source on one target. For a change in appearance, use matching cameras and blind visual choices. Score the first result and the final result after retries separately.

Report initial asset quality and common physical tests separately from the full editing task. A missing revision history in Old Forge cannot justify replacing its motion or geometry worker.

For an automatic pass, both wordings must produce the requested asset and both edits in the designated engine. Require every check to pass, every protected feature to survive and undo to recover the parent. Count manual repairs, unsupported operations and unresolved requirements against coverage. Report completed designs over all reserved designs, results by input type, exact edits over attempts, critical false approvals, false rejections, refusals, manual minutes, median and worst elapsed time and peak memory. Include individual failures and a paired win, tie or loss for each design.

Use this small set to decide the next experiment. For a proposed default, require all negative controls detected, no newly broken previously passing design in its declared scope, an improvement in completed designs over the current route and no critical defect approved. If the methods tie, keep the current default. Preserve the separate [P0 and release criteria](../plan.md#what-done-means), including the ten-brief product exam. A family with an unresolved case stays experimental. A new family needs its own reserved test before advertising support.

### What to return with a change

Use one output directory per attempt, outside the source tree. Record the commit, command, input manifest, required and observed IDs, settings, model versions, seeds, revision chain, actual worker requests, verdicts, manual steps and resource ledger. Include the editable source, bindings, exported artifact, per-phase traces, worst-frame renders and import reports. Refer to existing files by digest and keep private data and paths out of published examples.

Update the matching row in [the work queue](../plan.md#work-queue) with the result, evidence location, remaining failures and next decision. Record any training in [the training log](../training-log.md). For a failed change, retain the previous implementation, document the first broken boundary and send that case to its owner. Turning off the experimental path must restore the previous Studio behavior without rewriting earlier assets.
