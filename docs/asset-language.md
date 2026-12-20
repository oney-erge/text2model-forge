# The Forge asset language

When the color of a shield changes, the part keeps its name and the same attachment to the forearm. The compiler records which property changed and lists the operations that depend on that property. The previous program and GLB can be used to undo the edit.

This is an experimental interface to the existing [part and motion contracts](../src/text2model_forge/articulation/contracts.py). Its commands produce proposals and local previews. They have no access to Studio approvals or release confirmation.

The [work queue](plan.md#work-queue) links each assignment to its [execution design](design/editable-assets.md), including the proposed Studio connection, reusable actions and engine tests.

## Persistent editor

Run Studio from this checkout and open **Editable assets**. Create a chest, armoured character or dragon from the example buttons. Use the Forge patch field for exact changes, or request an edit from the configured local model. Saved revisions can be opened with Undo, Redo and the revision selector after returning to the application.

For a command-line example, open PowerShell at the checkout root with the development environment active.

```powershell
$workspace = Join-Path ([IO.Path]::GetTempPath()) (New-Guid)
python -m text2model_forge program project --workspace $workspace --id drake create examples/asset-language/flight/dragon.forge --backend flight
python -m text2model_forge program project --workspace $workspace --id drake edit examples/asset-language/flight/walk-only.edit --generation 0
python -m text2model_forge program project --workspace $workspace --id drake undo --generation 1
python -m text2model_forge program project --workspace $workspace --id drake redo --generation 2
python -m text2model_forge program project --workspace $workspace --id drake export --generation 3 --out "$workspace/walk.glb"
python -m text2model_forge studio --workspace $workspace --open-browser
```

Each revision has its own program, GLB hash and build evidence. The generation counter detects edits from an old browser tab. The editor stores its preview projects separately from the production run's review and release records.

An assembled GLB can also be imported with a [verified binding](design/editable-assets.md#bound-imports). The editor supports the bound operation, such as retiming a named interval. The command-line rigid replacement accepts a donor asset already attached at the same socket. Automatic discovery of a donor from an arbitrary image remains open.

For game export, select an action and download the clip package. The package includes the GLB, original animation, named action clips and their durations and root motion. The in-place option removes horizontal travel while retaining vertical motion. It still needs a game controller to apply horizontal travel. The [Unity action player](design/editable-assets.md#engine-playback) loads the clips by their names.

## Dragon flight

The [dragon program](../examples/asset-language/flight/dragon.forge) declares a body, a pair of wings and five actions. The program supplies the order, durations, rates and material colors. The [body](../src/text2model_forge/asset_language/drake_form.py), [wings](../src/text2model_forge/asset_language/flight_wing.py) and [motion](../src/text2model_forge/asset_language/flight_motion.py) each have their own implementation. This is an original procedural model. There is no image input, learned motion or borrowed animation clip in this example.

The solver reads the action, time and rate while the words in quotes record the request. The [grounded walk](design/editable-assets.md#first-assignment) now builds on its own. Extract callable clips from the full performance with `program clips`. The Studio editor provides a preview and export for each action.

With the development environment active, use a new directory for every run. The simplest preview is

```powershell
$out = Join-Path $env:TEMP (New-Guid)
New-Item -ItemType Directory -Path $out | Out-Null
$program = 'examples/asset-language/flight/dragon.forge'
python -m text2model_forge program preview --flight $program --out "$out/direct.glb"
```

To develop movement and appearance independently, make a body once and freeze it. These commands use PowerShell 7. In this preview the reference is the SHA-256 of the stored rest GLB.

```powershell
$lines = Get-Content $program
$lines | Where-Object { $_ -notmatch '^phase ' } | Set-Content "$out/rest.forge" -Encoding utf8
python -m text2model_forge program preview --flight "$out/rest.forge" --out "$out/rest.glb" > "$out/rest.json"
if ($LASTEXITCODE) { throw 'Check the body first' }
$hash = (Get-FileHash "$out/rest.glb" -Algorithm SHA256).Hash.ToLowerInvariant()
@($lines[0], "reference $hash") + $lines[1..($lines.Count-1)] | Set-Content "$out/flight.forge" -Encoding utf8
python -m text2model_forge program preview --flight-base "$out/rest.glb" "$out/flight.forge" --out "$out/flight.glb" > "$out/flight.json"
if ($LASTEXITCODE) { throw 'Check the rest file and the phase order' }
$revision = (Get-Content "$out/flight.json" -Raw | ConvertFrom-Json).revision
@("from $revision", "rate cruise 0.75") | Set-Content "$out/slower.patch" -Encoding utf8
python -m text2model_forge program edit "$out/flight.forge" "$out/slower.patch" --out "$out/slower.intent.json"
python -m text2model_forge program preview --flight-base "$out/rest.glb" "$out/slower.intent.json" --out "$out/slower.glb" > "$out/slower.json"
if ($LASTEXITCODE) { throw 'Inspect the edited program' }
blender --background --factory-startup --offline-mode --python-exit-code 12 --python scripts/check_flight_glb.py -- "$out/flight.glb" "$out/slower.glb"
```

Use Blender 4.5 on PATH for playback. Keep the JSON receipts beside their GLBs. The checker creates new `*.playback.json` files. Use `--dry-run` after the file arguments to repeat without writing. A change to a body part needs a fresh rest export and reference. The loader accepts matching `flight-v1` rest files only.

Takeoff, flight and landing must occur in that order with an optional walk at either end. The nominal durations in seconds are 0.8 to 12 for a walk, 1.1 to 3 for takeoff or landing and 1 to 20 for flight. Each duration is divided by its rate, between 0.5 and 1.5. Transitions ease into the new rate. The solver calculates planted foot targets and leg angles, offsets strokes along the wings and progressively tucks or extends the feet. The trajectory is prescribed. The solver does not calculate lift or simulate air pressure.

## Textured equipment experiment

The [hybrid programs](../examples/asset-language/hybrid) bind to two unmodified TRELLIS.2 GLBs by hash. The experiment cuts the weapon away from the hand, keeps the original texture coordinates and images and moves the weapon with a rigid hand joint. The experiment supplies its own walk and hand locations. The [earlier demo](#warrior-and-mage) stays available separately.

Set `$sources` to the old comparison's `old` directory with `warrior-raw.glb`, `mage-raw.glb` and the two animated exports. Set `$out` to a fresh directory as above. Run these from the repository root.

```powershell
python -m scripts.hybrid_equipment.build --sources "$sources" --out "$out/manual"
python -m scripts.hybrid_equipment.build --sources "$sources" --out "$out/inferred" --infer-grip
foreach ($trial in 'manual','inferred') {
    $folder = Join-Path $out $trial
    blender --background --factory-startup --offline-mode --python-exit-code 12 --python scripts/hybrid_equipment/stills.py -- $folder warrior mage warrior-staff mage-axe
    if ($LASTEXITCODE) { throw 'Check import, skin and grip' }
    python -m scripts.hybrid_equipment.audit --sources "$sources" --out $folder
    if ($LASTEXITCODE) { throw 'Inspect the body, attachments and original texture hashes' }
}
python -m scripts.hybrid_equipment.propose "$sources/mage-raw.glb" --side right
python -m pytest tests/test_flight_motion.py tests/test_flight_preview.py tests/test_hybrid_equipment.py -q
```

The inferred version estimates only the grip point, shaft radius and split from the mesh. Both versions use the other measured landmarks and equipment scale in `bindings.json`. The standalone proposal command assumes a single upright textured TRELLIS primitive, Y up, forward along positive Z. An abstention needs review. The output cannot approve a Studio asset. See the [results and next tests](design/character-integration.md#separate-experiments).

## Warrior and mage

The [warrior](../examples/asset-language/armour/warrior.forge) and [mage](../examples/asset-language/robed/mage.forge) are hand-written programs for two sets of parts. The brief in quotes records the intended design. The parts and phases below it determine the preview. Editing the quoted words alone will leave the geometry unchanged. Neither command reads a concept image.

Run these commands from the repository in an active development environment. The preparation script downloads two pinned CC0 data files from MakeHuman and checks their hashes. The mage uses the head and an age adjustment. The hood, beard, robe, cape, staff and walk come from code in this repository.

```powershell
$work = Join-Path $env:TEMP (New-Guid)
python scripts/prepare_robed_head.py "$work/head"
python -m text2model_forge program preview --armour examples/asset-language/armour/warrior.forge --out "$work/warrior.glb"
python -m text2model_forge program preview --robed "$work/head" examples/asset-language/robed/mage.forge --out "$work/mage.glb"
python -m pytest tests/test_armour_warrior.py tests/test_robed.py tests/test_delivered.py -q
```

Try changing the last color on the mage's `part cape` line to `#B31935` in a copy. Preview it under a new filename. The staff must stay attached to the right hand. The robed preview supports walk and wait, requires the body, head and hood and accepts an optional beard, cape and staff. Its cape moves on animated joints. See the [comparison](design/character-integration.md#warrior-and-mage) for what Blender playback established.

## The editable character

The [program](../examples/asset-language/armour/start.forge) describes an armoured dwarf with a sword, shield and blue cape. The [requests](../examples/asset-language/armour/requests.json) change one property or action at a time. The source and all five edits are included. The examples use PowerShell 7 from a checkout with the development environment active.

```powershell
$work = Join-Path $env:TEMP (New-Guid)
$kit = Join-Path $work 'guardian'
python scripts/armour_demo.py --out $kit
python -m pytest tests/test_armour.py -q
```

The command writes numbered programs, GLBs, receipts, patches and `history.json`. Revision 0 is the original. Revision 1 has a red cape, 2 has a mace, 3 walks more slowly, 4 jumps after the walk and 5 has a spiked helmet. Selecting an earlier GLB and its program undoes all later changes. The demo rebuilds each parent and compares its bytes to check that undo works.

### Change the character

With the configured local model available, run the full text regression or issue an independent request. The first command runs the exact example and stops to save any different answer for inspection. The other commands create a new branch of the history.

```powershell
python scripts/armour_demo.py --live --out "$work/live"
python -m text2model_forge program ask --armour "$kit/0.json" "Trade his sword for a flamberge." --out "$work/blade.json"
python -m text2model_forge program edit "$kit/0.json" "$work/blade.json" --out "$work/new.json"
python -m text2model_forge program preview --armour "$work/new.json" --out "$work/new.glb"
```

To start over, use `program draft --armour "An armoured guard with a copper beard and a sword. Walk forward." --out guard.json` and read the resulting program before previewing it. To work offline, copy `start.forge`, edit the text directly and run the same preview command. A patch requires the exact parent revision on its first line.

The [sentry](../examples/asset-language/armour/sentry.forge) is a second program written by hand for a character with a flamberge and visor and no shield or cape. The sentry jumps first, stands still for half a second and walks forward. Use this example to check that changing the order of the actions changes the motion.

```powershell
python -m text2model_forge program preview --armour examples/asset-language/armour/sentry.forge --out "$work/sentry.glb"
```

| Slot | Supported changes |
| --- | --- |
| Body and head | One armoured biped with a beard or visor. Eye nodes have their own geometry. |
| Helmet | Horned, plain, spiked or absent |
| Weapon and shield | Sword, flamberge or mace in the right hand. Optional round shield on the left forearm. Both can be omitted. |
| Cape | Optional pleated cloth. Seven joints produce a baked motion. |
| Color | Hex sRGB on the main finish of each part. Trim has its own material. |
| Movement | Walk, wait and jump. Effective duration must be 0.4 to 12 seconds and 0.72 to 1.25 seconds for a jump. A rate of 0.75 stretches a two second walk to 2.667 seconds. |

The [compiler](../src/text2model_forge/asset_language/biped.py) generates the mesh and motion from the parameters. Most plates move as rigid objects on a joint hierarchy. During stance, a two segment leg reaches the fixed foot position. The jump uses 9.81 m/s² during flight. The cape joints follow the action without a cloth collision solver. It does not fit an arbitrary image, infer an arbitrary skeleton or generate a flail simulation.

### Inspect the files independently

Use Blender 4.5 with the following check. It samples the imported clips at 60 Hz and checks foot support, grip, scale, eye location, cape stretch and ten pairs of equipment and body surfaces. It compares the shared poses between revisions using fixed expectations for this example.

```powershell
$blender = "$HOME/Text2ModelForgeRuns/tools/blender-4.5.17-windows-x64/blender.exe"
& $blender -b --factory-startup --offline-mode --python-exit-code 1 --python scripts/check_armour_blender.py -- $kit "$work/blender.json"
if ($LASTEXITCODE) { throw 'Check the Blender report' }
```

The optional HTML viewer embeds the actual files, source and animation tracks. Build it with Node and open the result locally. Drag to rotate, use the slider to pause at takeoff and select a revision to compare earlier changes. The viewer follows the character while the GLB retains forward travel.

```powershell
npm install --prefix "$work/web" --no-audit --no-fund three@0.180.0 esbuild
$env:NODE_PATH = "$work/web/node_modules"
node examples/asset-language/review/build.cjs $kit "$work/Vanguard.html"
```

### Edit in the browser

To build new versions, start the [local editor](../scripts/armour_editor.py) with the HTML file from the previous step. Open [the editor](http://127.0.0.1:8767/) on this computer to make changes, or open the file directly to play the recorded versions.

```powershell
python scripts/armour_editor.py "$work/Vanguard.html"
```

Select **Original sword**, open **Edit character** and choose **Flamberge**, **Visor** and **+ Jump** before clicking **Build revision**. This produces a new branch with 18,852 triangles and three seconds of motion. Undo returns to the original, and Redo selects the new branch. To change other parts or actions, edit the program in the same window. Try replacing its contents with the [sentry](../examples/asset-language/armour/sentry.forge). The lines after the brief define the parts and motion.

The default editor runs the CPU compiler. To enable one natural language instruction per build, stop the server with Ctrl+C and restart it with `--live` when the local model is available. The preview reads the supplied program and keeps up to 20 additional versions in the tab. Since the editor writes nothing to Studio, save the GLB and the program before reloading.

### Import in Unity

Use the [isolated project](../examples/asset-language/unity/) for animated GLBs and the older Unity smoke project for sprite sheets. The following command requires a licensed Editor and package access for glTFast. It stages files in a new folder, verifies the source hashes and runs the Editor with graphics enabled for the six captures.

```powershell
$editor = 'C:/Program Files/Unity/Hub/Editor/6000.5.3f1/Editor/Unity.exe'
$project = "$work/UnityGuardian"
& ./examples/asset-language/unity/Stage-ForgePreview.ps1 -Kit $kit -Destination $project
$arguments = '-batchmode -quit -projectPath "' + $project + '" -executeMethod ForgePreview.Import -logFile "' + $work + '/editor.log"'
$process = Start-Process -FilePath $editor -ArgumentList $arguments -PassThru -Wait -WindowStyle Hidden
if ($process.ExitCode) { throw "Editor exited with $($process.ExitCode). See $work/editor.log" }
$report = Get-Content "$project/Evidence/report.json" -Raw | ConvertFrom-Json
if (!$report.passed -or $report.revisions.Count -ne 6) { throw 'Import checks failed' }
```

Open `Assets/ForgePreview.unity` and press Play, then use the arrow keys to select versions and Space to pause playback. Inspect the six screenshots in `Evidence` and check camera angle, shadow, hue and grip visually. If the Editor stops before import with a licence error, playback remains unverified even when the C# scripts compile.

## The hinged chest

Run the first example from the repository root with the Forge environment active, using a new file name for each output. It runs on the CPU without calling a language model.

```powershell
$e = 'examples/asset-language'
$p = "$e/chest.forge"
$report = python -m text2model_forge program preview $p --out chest.glb | ConvertFrom-Json
python -m text2model_forge program edit $p "$e/red-lid.edit" --out red.json
python -m text2model_forge program preview red.json --out red.glb
```

The [chest](../examples/asset-language/chest.forge) has a base, lid and latch. The lid turns 90 degrees around its rear edge and carries the latch with it. The opening, the 0.75 s hold and the closing movement are preserved when the paint changes.

With the local model running, the same interface takes plain text. The endpoint must be on the local machine. `draft` and `ask` send the relevant text to the configured model. Only these commands need it.

```powershell
python -m text2model_forge program draft --blockout "Make a small cedar chest with a blue lid. Open it, keep it open for a second, then close it." --out cedar.json
$r = python -m text2model_forge program preview cedar.json --out cedar.glb | ConvertFrom-Json
python -m text2model_forge program ask cedar.json "Make the lid red (#b51d32). Keep all the movement the same." --out lid.json
@{
    kind = 'material'
    revision = $r.revision
    source_sha256 = $r.source_sha256
    part = 'lid'
    mesh = $r.materials.lid.mesh
    primitive = $r.materials.lid.primitive
} | ConvertTo-Json | Set-Content selection.json -Encoding utf8NoBOM
python -m text2model_forge program execute cedar.json cedar.glb selection.json --patch lid.json --out red-cedar.glb
```

The proposed dimensions and action times determine the wall geometry, hinge position and rotation. Review these values in the program before executing the material change. In this example the requested color is explicit, so only the part selection goes to the model. The coordinator supplies a binding that identifies the program revision, GLB and primitive. The paint operation duplicates the material for this primitive and checks the remaining GLB after decoding it.

## Source and edits

Write each directive on a separate line and quote any text containing spaces. A line beginning with `#` is a comment, while a hex color within a directive specifies an sRGB value. Use `-` for an absent parent or socket in a text program. The same program can be read from the JSON object returned under `program`.

```text
asset 1 traveller "An armored traveller with a sword and cape"
part body skin - - "armored body" bronze
part weapon rigid_held body hand_right longsword steel
part cape cloth body shoulders "short wool cape" navy
protect body left_eye
protect body right_eye
phase approach walk body 2 1 "Walk forward"
phase leap jump body 1 1 "then jump"
```

| Directive | Arguments in order |
| --- | --- |
| `asset` | Version 1, ID, original brief |
| `reference` | Optional SHA-256 of the approved design. This records identity only. |
| `part` | ID, behavior, parent ID, socket, shape, paint |
| `protect` | Part ID and region ID. A region still requires a measured correspondence. |
| `box` | Part ID, three coordinates of the pivot relative to the parent pivot, three coordinates of the center relative to its pivot and three dimensions in meters. Y is up and +Z is forward. |
| `phase` | ID, action, target ID, nominal seconds, relative rate and original words. Duration equals nominal seconds divided by rate. |

The supported behaviors are `skin`, `static`, `rigid_held`, `rigid_mounted`, `rigid_jointed`, `cloth` and `rod`. Actions include walk, run, stop, jump, raise, swing, open, close and wait. The compiler checks the assembly tree and the available targets for each action, including repeated actions with different phase IDs. A program can have up to 64 parts and 16 phases, with up to 32 edits per patch. The rate range is 0.5 to 1.5.

An edit starts with `from` and the revision printed by `compile`. A change can set `paint`, `shape` or `socket` on a part, or `rate` on a phase. Use `put` with the part arguments to insert or replace a complete part. Use `remove ID` to delete one. The optional final `sequence` starts a replacement list of phases. Inspect the [flail](../examples/asset-language/flail.edit) and [walk, stop and jump](../examples/asset-language/sequence.edit) examples.

```powershell
python -m text2model_forge program schema
python -m text2model_forge program compile "$e/traveller.forge"
python -m text2model_forge program edit "$e/traveller.forge" "$e/flail.edit" --out flail.json
python -m text2model_forge program edit "$e/traveller.forge" "$e/red-cape.edit"
```

The red cape changes three recipes, its paint, export and inspection. The flail changes the grip assembly and the contacts, and requires a chain simulation. Recipe hashes describe what can be reused. An executor must also match the worker revision, source evidence and actual output hashes. The flail simulation and arbitrary shape generation are pending.

## Studio and motion

- `make --motion-program design.forge` carries the typed phase sequence through the normal Studio run. At D7 it writes the program and the target-rig-bound performance with the declared timing. The checked worker selects and adapts motion sources for the typed actions and refuses a failed requested performance. An existing run resumes with its original program.
- `program from-spec asset_spec.json --out draft.json` reads a complete D0 spec. It imports the body and rigid equipment. Keep the original spec for components, appearance constraints and animation requests. A list of clip names has no timing information.
- `program compile draft.json --rig rig.json` checks the joint names against an ArticulationSpec. It emits the MotionProgram when phases exist. Semantic sockets need mapping to the actual rig. The unbound parts have zero measured confidence.
- `program check wizard.forge motion.json --request request_1` compares the intended phases with the D7 reader and director output. Use the [wizard program](../examples/asset-language/wizard.forge). A mismatch or missing evidence returns exit code 1. A matching record still needs geometric evaluation. Invalid input returns 2.
- `program execute` can change one named material or retime a bound interval in an existing clip. The timing operation appends clocks and checks every pose track. A nonconstant linear track needs keys at the edit boundaries. The experimental optimizer tries three rates for the mean velocity of one joint along +Z. If none improves the target, it returns the original revision and writes no GLB.

```powershell
$robot = "$HOME/Text2ModelForgeRuns/studio/runs/w6p4-robot/D9_delivery/iteration-01/character.glb"
python -m text2model_forge program execute "$e/robot.forge" $robot "$e/robot.interval.json" --speed 0.55 --out slower.glb
```

The [binding](../examples/asset-language/robot.interval.json) refers to a specific archived file and a manually identified interval. Supply new bindings for other assets. The output includes the child program and updated binding for that operation. After changing the timing, remeasure the other intervals and keep the parent program, binding and GLB in case the change needs to be reversed.

## Build a reconstructed reference character

Use a straight-on, isolated construction view. Keep hands visible, separate from the torso and empty. Give held equipment and independently simulated cloth their own parts. Keep the full design for comparison. The commands below operate in fresh folders and never approve a Studio stage.

### Local inputs

For a new image use an installed local ComfyUI with the repository's Z-Image Turbo workflow and its local text encoder, diffusion weights and VAE. The command submits one job to a loopback address only. It records the prompt, seed, workflow, output hashes and deferred parts in `construction.json`. It does not call a hosted image service, load a supplied reference or create the 3D model. Inspect a dry run before spending GPU time. Remove `--dry-run` and change the destination to generate an image.

```powershell
python -m text2model_forge program construct mage.forge --dry-run --out request
python -m text2model_forge program construct mage.forge --out drawing
```

Use the unarmed image as a Studio input with the local textured D2 worker. For example, run `python -m text2model_forge make "A human mage in embroidered robes with empty hands" --image drawing/construction.png --geometry trellis2.4b --autonomy 1` on a configured machine. Use the exact D2 `geometry_seed_rgba.png` and static GLB with `--image` and `--source`. The file path accepts other compatible local models and reports that file origin is unverified. Check model licenses separately.

For a Studio run that generated D1 itself, `--studio-run $run` replaces both file flags. It verifies the local Z-Image workflow, approved D1 bytes, exact D1 cutout and D2 seed, and TRELLIS.2 candidate against retained evidence. Set `$run` to the run folder containing `run.json`. Use `--iteration N` to examine a retained D2 attempt. Replaying an earlier candidate confers no approval. No image or geometry worker starts during replay.

### Reject early and reuse the binding

Run from the source checkout. The pose adapter needs an environment with MediaPipe, NumPy, Pillow and local pose and face task files. Set `$posePython`, `$poseModel` and `$faceModel` accordingly. Full motion builds use the repository's motion package and local clip library. SciPy is optional for sparse weight smoothing.

```powershell
$env:PYTHONPATH = "$PWD/src;$PWD/resources/training"
python -m text2model_forge program inspect-reference --studio-run $run --out screen
if ($LASTEXITCODE -ne 0) { throw "See screen/review.json and comparison.png" }
$image = (Get-Content screen/review.json -Raw | ConvertFrom-Json).provenance.image_path
& $posePython resources/adapters/pose_landmarks.py $image --pose-model $poseModel --face-model $faceModel --out landmarks.json
python -m text2model_forge program build-reference mage.forge --studio-run $run --landmarks landmarks.json --stop-after skin --out binding
if ($LASTEXITCODE -ne 0) { throw "Inspect binding/checkpoint.json" }
python -m text2model_forge program build-reference mage.forge --studio-run $run --landmarks landmarks.json --reuse-skin binding --out trial
if ($LASTEXITCODE -ne 0) { throw "Inspect trial/checkpoint.json" }
python -m text2model_forge program review-build trial --blender $blender --out playback
```

Use `--stop-after fit`, `skin` or `motion` to isolate a failure. `--reuse-skin` rechecks surface, rig, method, requested iterations and skin hashes. Change the program's action or prop and use another output folder. A changed rest surface, pose fit or bind recipe needs a fresh binding. Each checkpoint records cumulative wall seconds. Exit 1 means a measured blocker, exit 2 means an invalid request or execution failure. Exit 0 still requires visual review.

`inspect-reference` renders actual GLB base colors on CPU at up to 640 pixels. Review the face, hand silhouettes and back in `comparison.png`. Add `--landmarks` for registered facial crops. `--projected` compares a previous static Y-up painted export. `--back-image` compares a distinct, registered rear image. Without it the back remains inferred. Native PBR defaults to +Z front and +Y up. Other axes must be supplied explicitly, for example `--front-axis=-z`. The native path retains texture, UV, normal and metallic/roughness data.

Optional `--refine front`, `back` or `both` on inspection or build applies a bounded color and local detail adjustment on a single-material +Z-front native mesh. Use the same option when binding and reusing. Rear repair needs a separate rear observation. Reject overlapping texels, grazing angles and occluded points. Verify the rendered opposite view stays unchanged and registered color error falls. Compare the variant to the original, especially around eyes and across seams. A lower error cannot prove identity. The input stays untouched.

For cheap geometry experiments use [the TripoSR adapter](../resources/adapters/triposr_cpu.py) with its pinned source, CPU dependencies and `triposr_cpu_compat.patch`. The adapter converts display values to linear float glTF colors. Use `program project-reference` on vertex-color drafts only for inspection. A front-only projection cannot repair the back. The character builder rejects these drafts before pose fitting, UV unwrapping or animation.

An example of the program that controls the resulting build follows. It uses the normalized humanoid `hand_r` and `chest` IDs. The cape color is explicit. The body paint comes from the reference image. A new action or different part behavior must be supported by the typed worker and assembly executor.

```text
asset 1 arcane_mage "A realistic gray-haired mage in slate robes with cape and staff"
part body skin - - "slate embroidered mage robes" reference
protect body left_eye
protect body right_eye
part cape cloth body chest "long shoulder-pinned pleated cape" #781f37
part weapon rigid_held body hand_r staff "dark wood brass and turquoise"
phase crossing walk body 2 1 "Walk forward"
phase leap jump body 1.6 1 "Jump"
```

The default binder uses `volume-taper`, surface weight smoothing, distal anchors and observed walk planting. Set `--skin-smoothing-iterations` from 1 to 512. `--no-plant-walk` and `--no-cape-surface-collision` are ablations. Held props require at least three distinct distal branches and a bounded static curl. The solver measures contact around the actual handle and samples the prop against the posed body. A fused hand needs a different mesh. The skin checkpoint stays open-handed for future edits.

A complete build writes the continuous `asset.glb`, callable `actions.glb` and `in-place.glb`, plus stage receipts. Supply `--workspace $workspace --id mage` together for an editable preview. In `build-reference`, an optional `reference` hash pins the original reconstruction. Direct motion transfer pins the supplied skin. Each deformation report covers every motion key and lists each phase's worst frame. The build stops if the 99th percentile of absolute edge length change exceeds 45% in any frame.

### Edit a physical track

A track changes a quantity such as the pitch of the blade during a particular phase. In [plate-tracks.forge](../examples/asset-language/armour/plate-tracks.forge) the knight starts with the visor raised, carries the sword low and transfers weight onto the lead foot. The shape of the sword, the grip, the motion of the feet and the jump can change independently.

```text
track PHASE PART CHANNEL UNIT FRACTION VALUE FRACTION VALUE ...
track approach weapon aim.pitch deg 0 0 0.2 -6 0.8 -6 1 0
track strike body drive.forward leg 0 0 0.30 -0.05 0.56 0.09 0.72 0.06 1 0
track leap body jump.height height 0 0.14 1 0.14
```

The first line gives the grammar and the next three come from the example. From 20% to 80% of the walk the blade pitches down 6° relative to its underlying pose. During the swing the pelvis moves back 5% of a leg length, then forward 9%. For an actor who stands 1.8 m tall, the requested rise is 25.2 cm above takeoff and the time in the air follows from gravity.

| What to edit | Channels | Where to run |
| --- | --- | --- |
| Grip position and blade orientation | `grip.out`, `grip.forward`, `grip.up` in arm lengths and `aim.pitch`, `aim.yaw` in degrees | `build-reference` with `motion PART auto` |
| Shoulders, stance and free arm | `body.turn`, `body.lean`, `guard.flex`, `guard.retract` in degrees and `body.drop`, `stance.stagger`, `drive.side`, `drive.forward` in leg lengths | Same measured humanoid. Negative stagger leads with the opposite foot. |
| Head and jump | `head.pitch`, `head.yaw` in degrees and `jump.height`, `jump.tuck` in actor heights | `build-reference` with or without a weapon |
| Cape acceleration | `cloth.back`, `cloth.left` in m/s², spelled `m/s2` | [Mage](../examples/asset-language/controls/wind-mage.forge) with a separate pinned cape |
| Winged flight | `flight.speed` in m/s, `flight.altitude` in m, `flight.bank` in degrees and `wing.flap` in Hz | [Dragon](../examples/asset-language/flight/dragon-turn.forge) with `preview --flight` |
| Lid and attached latch | `hinge.angle` in degrees | [Case](../examples/asset-language/controls/hinged-case.forge) with `preview` |

Use `program schema` for bounds and `program curves` for the choices on a specific asset. Each track has 2 to 64 keys, begins at 0 and ends at 1. Adjacent keys must be at least one 60 Hz frame apart in playback time. A constant control such as jump height repeats its value. A matching control continues through the next phase at the same value, or returns to zero at a missing neighbor. When a wait follows a hinge motion, the lid stays at the last angle until the next action.

```powershell
$p = "examples/asset-language/armour/plate-tracks.forge"
python -m text2model_forge program curves $p --samples 17
python -m text2model_forge program build-reference $p --studio-run $run --landmarks landmarks.json --refine front --reuse-skin binding --out measured
python -m text2model_forge program score-motion $p --rehearse measured --sweep strike aim.pitch 0.73,0.82 -7 0 3 7
python -m text2model_forge program score-motion $p --against measured/asset.glb
python -m text2model_forge program review-build measured --blender $blender --dense --out inspected

$f = "examples/asset-language/flight/dragon-turn.forge"
python -m text2model_forge program curves $f --total cruise body flight.speed 20 --emit twenty.forge
python -m text2model_forge program preview twenty.forge --flight --out twenty.glb
python -m text2model_forge program preview examples/asset-language/controls/hinged-case.forge --out case.glb
```

Use fresh output paths and the local inputs from the [four-action test](#repeat-the-armed-humanoid-test). If the character has no saved skin, omit `--reuse-skin binding` for the first build.

Flight speed and flap frequency use authored seconds, so changing the playback rate preserves the distance traveled in cruise and the number of wing cycles. In the 20 m example the command integrates the speed during cruise, excluding launch, landing and ground travel. If meeting the requested distance would push any key beyond its speed range, Forge rejects the edit.

For a local model, try `program ask $p "Raise the jump in leap to 16 percent of body height" --out leap.json`. After checking the selected phase, part and height, apply the proposal with `program edit $p leap.json --out changed.json`. An exact edit file begins with `from REVISION` followed by a complete track line. Use `untrack leap body jump.height` to restore the inferred height. Rebuild from the saved skin after a support, head, timing or cloth change. A bound GLB only admits paint edits while it carries physical tracks.

The sweep tries 1 to 32 allowed values at the listed interior fractions of an existing grip or aim track. It keeps the original if no valid candidate scores better. Its score measures how closely the arm follows each candidate's own target. Only offer alternatives that still express the intended gesture. Inspect `tuning.trials` for errors and `tuning.patch` for the replayable change. The arm rehearsal omits cloth, collision, strain and leg support. Rebuild and inspect the chosen result. `--emit` expands weapon defaults into explicit beats, which can change the source revision. Keep the original and its patch when revision identity matters.

### Edit a sword swing

Use [plate-vector.forge](../examples/asset-language/armour/plate-vector.forge) for a measured humanoid with a separate weapon. The original [plate-sequence.forge](../examples/asset-language/armour/plate-sequence.forge) reproduces the previous arm motion on the same body. The new file adds one motion declaration and a series of poses (beats). Each beat places the grip and points the blade at a particular time.

```text
motion weapon auto
beat strike load 0.29 grip 0.93 0.37 0.18 aim 0.30 -0.36 0.91 turn -22 sink 0.05 lean 4
beat strike cut 0.51 grip 0.29 1.17 -0.15 aim 0.12 0.86 0.49 turn 18 sink 0.10 lean 13
beat strike follow 0.65 grip -0.14 0.87 -0.66 aim -0.90 0.41 -0.04 turn 29 sink 0.105 lean 14
```

At 51% of the strike the grip is 1.17 arm lengths forward of the chest. The positive first coordinate puts it on the weapon side. At 65% the hand has crossed the body. The sword remains rigid in the hand as the elbow extends.

| Field | Meaning |
| --- | --- |
| `motion PART auto` | Select the profile from the declared shape. Sword and flamberge share a cut. Mace and staff have separate defaults. Forge needs a rigid part on `hand_l` or `hand_r`. It cannot identify a weapon fused to the character. |
| `beat PHASE NAME T` | Override a named pose or insert a new one in time order. Time runs from 0 to 1 within this phase. A phase lasts `seconds / rate`. Adjacent phases must agree where they meet. |
| `grip OUT FORWARD UP` | Position from the chest in arm lengths (shoulder to elbow plus elbow to wrist). Positive OUT changes sides with the weapon hand. |
| `aim OUT FORWARD UP` | Direction from handle to tip. Components range from -1 to 1. Forge normalizes the vector. A negative UP lowers the point. |
| `turn` and `lean` | Torso rotation and forward lean in degrees. A positive turn drives the weapon shoulder forward. |
| `sink` | Requested drop in leg lengths. Floor contact and leg reach constrain the result. |

The declaration alone supplies defaults. Use `--emit` to write all of them into a new editable source. To try a different weapon profile, start with the declaration and the new shape. Explicit beats take precedence over the defaults.

```powershell
$p = "examples/asset-language/armour/plate-vector.forge"
python -m text2model_forge program score-motion $p
python -m text2model_forge program build-reference $p --studio-run $run --landmarks landmarks.json --refine front --reuse-skin binding --out scored
python -m text2model_forge program score-motion $p --against scored/asset.glb
python -m text2model_forge program score-motion $p --rehearse scored --fit-pitch strike cut 40 --emit higher.forge
python -m text2model_forge program build-reference higher.forge --studio-run $run --landmarks landmarks.json --refine front --reuse-skin scored --out higher
python -m text2model_forge program score-motion higher.forge --against higher/asset.glb
```

Use the same local inputs as the [four-action test](#repeat-the-armed-humanoid-test) and omit `--reuse-skin binding` if the character has no previous binding. `--rehearse` takes a completed scored build and accepts beat edits and upper-body curves for the same actor and clock. It solves the arm on the CPU, without generating an image, reconstructing a body or rendering frames. `--fit-pitch` varies only `aim.up` at the selected interior beat and returns the trials with a revision-bound patch. The fit must meet the path limits and approach the requested elevation within one degree.

A local model can also propose an edit using `program ask $p "Lower the tip at the cut in strike" --out edit.json`. Inspect the patch, then run `program edit $p edit.json --out changed.json` and `program score-motion changed.json --rehearse scored`. After a pose or weapon change, rebuild from the original skin and recheck support, clearance, deformation and engine import.

`score-preview.json` records the early arm check. `weapon-path.json` records the requested poses and the measured grip, direction, tip and speed on the exported clock. Inspect `reasons` and `worst` if the comparison fails with exit code 1. The [solver and measurements](design/editable-assets.md#weapon-path-and-grip) explain which defects still need inspection.

To inspect a single scored build, run `python -m scripts.inspect_motion_tracks scored scored-frames motion.html --ffmpeg $ffmpeg` after capturing the frames. Open the resulting file locally and select an action. Step through the motion or click a point on the graph to see the source line, the requested grip and blade vectors and the nearest measured GLB sample. For the physical track example, substitute the `measured` folder and its corresponding frame directory.

#### Compare two exported performances

Render the previous build in `trial` and the scored build in `scored` with the same camera. The overlay projects the tip of the rigid weapon from Blender into each frame. It reads the beat names from the scored build and checks both asset hashes, camera scales and action schedules.

```powershell
foreach ($folder in "trial", "scored") {
    & $blender -b --factory-startup -t 4 --python-exit-code 12 -P scripts/check_reference_playback.py -- "$folder/asset.glb" --clip plate_knight --duration 5.6 --sample-fps 25 --prop weapon --socket hand_r --render-frames 140 --view oblique --movie --lock-camera --camera-height 1.085 --camera-scale 3.35 --out "$folder-frames"
    if ($LASTEXITCODE -ne 0) { throw "Playback failed for $folder" }
}
python -m scripts.compare_weapon_paths trial-frames scored-frames trial scored comparison.mp4 --ffmpeg $ffmpeg --view oblique
python -m scripts.compare_weapon_paths trial-frames scored-frames trial scored cut.mp4 --ffmpeg $ffmpeg --phase strike --slow 2
```

### Repeat the armed humanoid test

Use the [plate sequence](../examples/asset-language/armour/plate-sequence.forge) with the matching empty-hand construction image, local D2 result and pose receipt. Supply fresh output paths. The first command also works without `--reuse-skin binding`. Add the same `--refine front` flag when creating that binding. The second and third commands are independent of each other.

```powershell
$program = "examples/asset-language/armour/plate-sequence.forge"
python -m text2model_forge program build-reference $program --studio-run $run --landmarks landmarks.json --refine front --reuse-skin binding --review-blender $blender --out trial
if ($LASTEXITCODE -ne 0) { throw "Inspect trial/checkpoint.json and trial/playback/review.json" }
python -m text2model_forge program review-build trial --dense --blender $blender --out verified
if ($LASTEXITCODE -ne 0) { throw "Inspect verified/review.json" }
& ./examples/asset-language/unity/Test-ForgeActions.ps1 -Build trial -Destination engines -Editor $editor
```

The first command checks the imported GLB on CPU at 16 Hz plus action boundaries, contact endpoints, peak strain times and full weapon reach. Inspect `trial/playback/review.png` before the dense run. Look at front, side and back, the grip, windup, peak tip speed, full reach, recovery, takeoff, apex and landing. The dense command repeats the import at 240 Hz. Compare the GLB hash in `verified/review.json` with `engines/imports.json`. The Windows test script runs the licensed Unity Editor on two fresh projects. Each uses one body to play the ordered actions. Neither test grants visual or release approval.

`protect body closed_helmet` requests a curved band over small enclosed openings in the rear head surface. `protect body closed_torso` requests a side plate over an enclosed lateral opening in the breastplate. Use these only for closed armor. They add fitted surfaces after the original skin checkpoint, sample the adjacent material and record their extent in `shell.json`. Check the repaired geometry under motion. The surface behind it is inferred. Inspect exposed limbs, fine edges and any intentional vents separately. Cloth needs its own collision playback check even with `--dense`.

For edits, change the program and repeat with the same binding and a new output folder. Keep the approved source immutable. A new action does not require another image or reconstruction.

To make a portable review for this 5.6 s example, use the following commands after the dense and Unity checks. The report packages the local movie, event stills and construction comparison in one HTML file. Use a fresh frames folder. The report checks the build, review, render and engine receipts against the same asset hash. The data is for inspection, without any release decision.

```powershell
& $blender -b --factory-startup -t 4 --python-exit-code 12 -P scripts/check_reference_playback.py -- trial/asset.glb --clip plate_knight --duration 5.6 --sample-fps 25 --prop weapon --socket hand_r --render-frames 140 --view oblique --movie --out frames
if ($LASTEXITCODE -ne 0) { throw "Inspect the Blender render log" }
python -m scripts.playback_report trial verified frames engines review.html --ffmpeg $ffmpeg
```

The bound project supports multiple material and motion bindings, and can be imported from an existing GLB using `program project import-auto`. An explicit `Region` binding selects UV triangles and names protected regions; it is appropriate only when the UV correspondence and overlap checks are satisfied. Named plain materials can be changed without repainting the rest of the surface. A texture region edit clones the image and material and checks protected texels. Use `show` to inspect the selected program, bindings and generation before applying a change.

```powershell
python -m text2model_forge program project --workspace $workspace --id mage show
python -m text2model_forge program project --workspace $workspace --id mage ask "make cape blue and replace staff with mace and rate crossing 0.75" --generation 0
python -m text2model_forge program project --workspace $workspace --id mage export --generation 1 --out edited.glb
python -m text2model_forge program project --workspace $workspace --id mage undo --generation 1
python -m text2model_forge program project --workspace $workspace --id mage redo --generation 2
```

For a prepared rigid prop, `program attach` mounts a static donor at the program socket, with an optional measured offset and an upright-phase adjustment based on the rig and motion. `program project replace` takes a patch, donor GLB, donor program and part ID, and checks that the donor's grip frame matches the receiving asset. For separately mounted held equipment with a measured body, an ordinary `shape` edit or direct text request can construct a staff, mace, sword or flamberge in the existing socket frame. The scope check preserves unrelated skin and animation bytes. `program correct-strain` and `build-reference --correct-strain` optionally append bounded body morph corrections for the authored performance. Run this on the animated skin before adding cloth. `program bake-cape --surface-collision` projects an actual triangle-surface clearance constraint, resimulates against the moving body if necessary and checks the result against a stretch limit. Inspect `accepted_for_preview` in both receipts and independently sample the exported GLB at 240 Hz. A timing edit can retime the baked morphs and joints. A physically validated edited cape requires a new simulation at the changed motion speed.

```powershell
python -m text2model_forge program correct-strain program.json --source attached.glb --rig rig.json --motion motion.npz --out corrected-body.glb
python -m text2model_forge program bake-cape program.json --source corrected-body.glb --rig rig.json --motion motion.npz --part cape --surface-collision --out corrected-asset.glb
```

The correction morphs are specific to the authored skin, motion and clock. Independent `scripts/check_reference_playback.py --sample-fps 240 --cloth-collision` measures actual surface overlap, strain, floor and contact. See [the generalization results](design/editable-assets.md#character-generalization) for scope and remaining work.

The local vision repair command receives a supplied render and an explicit color goal, and only commits an improving bound material edit. Supply a render of the selected revision. The receipt records both the render and asset digests; automatic rendering and binding those two digests is a remaining integration task. The `--endpoint` must be loopback when provided.

```powershell
python -m text2model_forge program project --workspace $workspace --id mage repair-color cape '#244dc2' --render mage-render.png --endpoint http://127.0.0.1:11434 --model qwen3.5:9b --generation 3
```

For Unity, stage each of the action packages with `examples/asset-language/unity/Stage-ForgeActions.ps1`. Run `ForgeActions.Import` as described in the [engine playback design](design/editable-assets.md#engine-playback). The generated scene provides an action selector and an authored ordered sequence on a single body, including root-motion or controller-supplied travel. The importer verifies duration, bones, actual skin movement, rigid socket transform, cloth morph movement, root displacement and the phase boundary. Keep the independent Blender 120 Hz surface check alongside the native report. An active Editor licence and its pinned glTFast package are required.

## One score on several actors

The [cast](../examples/asset-language/transfer/duet.cast) is a short program for compiling and checking a movement on more than one character. The score supplies the phases, timing, rates, weapon beats and physical tracks. Each actor file supplies the body, equipment, sockets and materials. Use a separate file for each of the three.

```text
cast 1
perform wayfarer
perform sentinel
limit all grip.rms 0.05 arm
limit all blade.rms 3 deg
limit all mount.drift 1 mm
limit all sole.slip 3 mm
limit sentinel cloth.strain 15 percent
```

`perform x` reads `x.forge` beside the cast. The asset ID must be `x`. Give it a single skin, one rigid weapon on either hand and at most one chest cape. Omit the phases. The actor and score must agree on the weapon profile. Changing the actor's socket changes the striking arm, the guarding arm and the stance. A cape without a track responds to the simulated motion. A score that addresses a missing garment fails.

In `limit WHO METRIC MAX UNIT`, WHO is an earlier actor or `all`. Every applicable limit must pass. All values are upper bounds. A missing measurement fails. The physical checks in the builder, Blender and Unity still apply if a cast specifies a more generous bound.

| Metric | Quantity |
| --- | --- |
| `grip.rms` | Root mean square distance from the scored grip path divided by shoulder-to-elbow plus elbow-to-wrist length |
| `blade.rms` | Root mean square angular error of the shaft in degrees |
| `mount.drift` | Largest change of the weapon position relative to its socket during Blender replay, in mm |
| `sole.slip` | Largest planted-foot displacement in either Unity delivery or Blender, in mm |
| `cloth.strain` | Worst absolute change of an edge length as a percentage of its rest length, including compression inside a morph interval |

### Coordinate system

Measure the shoulder midpoint S, pelvis P and arm length L at bind. Set C = S − 0.10(S − P) using the anatomical profile in `base.toml`. Carry C in the chest's local frame during animation. In Forge coordinates, +X points to the character's left, −Y points forward and +Z points up. For left and right hands use h = +1 and h = −1 respectively. Let D = diag(h, −1, 1).

At time t the grip target is C(t) + L D g(t) and the blade direction is D a(t). The solver fits a ball shoulder, hinged elbow and ball wrist. The blade tip follows the rigid grip plus the measured distance along the shaft. The verifier reads the actual transforms in the exported GLB, subtracts C(t), divides translation by L and applies D again. This gives the observed grip and direction in the units of the original score. The measurements distinguish a sword that stays attached from a sword that follows the intended path.

The source retains the donor's exact words. Only `bound-program.json` resolves an explicit hand in a swing instruction to the actual socket. Use that file for the action compiler and for an agent explaining which arm acts. The SHA-256 movement fingerprint covers role-relative phases, expanded beats, authored keys and sampled values, including midpoints. It identifies the movement prescription. Each output file has its own hash.

### Run the transfer

Use the source checkout with the local motion library, Blender and the configured Unity editor. Supply one unanimated GLB per actor in `$inputs`. Each input must have one skin, named humanoid joints in the original palms-down T pose, metres, Y up, +Z forward, identity mesh transforms and up to four weights per vertex. The review renderer needs opaque embedded materials. Omit the weapon and cape from the body. The builder adds both separately.

```powershell
$cast = "examples/asset-language/transfer/duet.cast"
$score = "examples/asset-language/armour/plate-tracks.forge"
python -m text2model_forge program cast $cast --score $score --out compiled
if ($LASTEXITCODE) { throw "Cast did not compile" }
foreach ($id in "wayfarer", "sentinel") {
    python -m text2model_forge program build-rigged "compiled/$id.forge" --source "$inputs/$id.glb" --out "$id-build"
    if ($LASTEXITCODE) { throw "Inspect $id-build/checkpoint.json" }
    python -m text2model_forge program review-build "$id-build" --dense --blender $blender --out "$id-review"
    if ($LASTEXITCODE) { throw "Inspect $id-review/review.json" }
    & ./examples/asset-language/unity/Test-ForgeActions.ps1 -Build "$id-build" -Destination "$id-unity" -Editor $editor
}
python -m text2model_forge program cast $cast --score $score --out checked `
    --take wayfarer wayfarer-build wayfarer-review wayfarer-unity `
    --take sentinel sentinel-build sentinel-review sentinel-unity
```

Use fresh output directories. With no takes the cast only compiles. With takes, provide exactly one build, dense review and Unity directory per actor. The command checks the source revisions, GLB hashes and both engine packages. It writes the editable actor programs and `cast.json`. Exit 1 means a measured limit failed. Exit 2 means an invalid input or missing evidence. A passing measurement leaves visual approval open. Inspect the grip, both boots at landing and the cape from behind.

For one actor, use `program retarget SCORE ACTOR --out NEW.forge`. For a body reconstructed from a registered image, run `program build-reference` on the compiled file and keep its original appearance checks. Imported GLBs receive a front and rear bind comparison. They supply no evidence of fidelity to a 2D concept.

### Fast iteration

For cheap checks, stop the build with `--stop-after motion`. For later upper-body edits use `program score-motion compiled/wayfarer.forge --rehearse wayfarer-build`. Test proportions with `python -m scripts.rehearse_reach wayfarer-build --ratio 1 1 --ratio 0.8 1.2`. Each pair scales upper arm and forearm. This tests the arm solver on a frozen base performance. Rebuild to check foot support, skinning, equipment and cloth.

For an optimizer, read each actor's `checks`, `excess` and `worst` in `cast.json`. Use `weapon-path.json` for errors by beat and `grip-hand.json` for hand contact. Change one shared track in the score and rerun the whole cast. Preserve the current score if a different actor or a previously clean check regresses. A low grip error cannot clear a missing hand, a bad source surface or an unverified delivery.

To compare two recorded takes, run `python -m scripts.compare_retargets BUILD_A FRAMES_A BUILD_B FRAMES_B pair.mp4 --labels Ranger Wayfarer --ffmpeg PATH`. Both movie directories must contain continuous frames and playback records from the same camera view, rate and movement. The movie replays the strike at half speed. Use `python -m scripts.inspect_motion_tracks BUILD FRAMES inspection.html --ffmpeg PATH` for frame stepping and path plots.

## Limits

The box preview supports rigid geometry with X hinges and is intended for checking proportions and motion. The reference builder currently requires a registered humanoid construction view and has limited prop and cloth constructors. Arbitrary fused-part segmentation, multi-view reconstruction, finger articulation, complete cloth collision, further physical behaviors and native Unreal playback require more work. Plain material and explicit UV triangle edits are supported; ambiguous, overlapping or unbound regions require correspondence evidence before editing. The timing code accepts embedded GLBs with dense floating point pose and supported morph tracks. It cannot prove ground contact or grip quality from a description. The normal evidence, lineage and human review rules still apply.
