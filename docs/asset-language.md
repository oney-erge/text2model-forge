# The Forge asset language

When the color of a shield changes, the part keeps its name and the same attachment to the forearm. The compiler records which property changed and lists the operations that depend on that property. The previous program and GLB can be used to undo the edit.

This is an experimental interface to the existing [part and motion contracts](../src/text2model_forge/articulation/contracts.py). Its commands produce proposals and local previews. They have no access to Studio approvals or release confirmation.

## A working example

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

- `program from-spec asset_spec.json --out draft.json` reads a complete D0 spec. It imports the body and rigid equipment. Keep the original spec for components, appearance constraints and animation requests. A list of clip names has no timing information.
- `program compile draft.json --rig rig.json` checks the joint names against an ArticulationSpec. It emits the MotionProgram when phases exist. Semantic sockets need mapping to the actual rig. The unbound parts have zero measured confidence.
- `program check wizard.forge motion.json --request request_1` compares the intended phases with the D7 reader and director output. Use the [wizard program](../examples/asset-language/wizard.forge). A mismatch or missing evidence returns exit code 1. A matching record still needs geometric evaluation. Invalid input returns 2.
- `program execute` can change one named material or retime a bound interval in an existing clip. The timing operation appends clocks and checks every pose track. A nonconstant linear track needs keys at the edit boundaries. The experimental optimizer tries three rates for the mean velocity of one joint along +Z. If none improves the target, it returns the original revision and writes no GLB.

```powershell
$robot = "$HOME/Text2ModelForgeRuns/studio/runs/w6p4-robot/D9_delivery/iteration-01/character.glb"
python -m text2model_forge program execute "$e/robot.forge" $robot "$e/robot.interval.json" --speed 0.55 --out slower.glb
```

The [binding](../examples/asset-language/robot.interval.json) refers to a specific archived file and a manually identified interval. Supply new bindings for other assets. The output includes the child program and updated binding for that operation. After changing the timing, remeasure the other intervals and keep the parent program, binding and GLB in case the change needs to be reversed.

## Limits

The box preview supports rigid geometry with X hinges and is intended for checking proportions and motion. Generating the traveller from the description still requires the character pipeline. Material edits require an individually identified primitive with a plain base color. Textures, vertex colors, instancing and protected regions require another edit path. The timing code accepts embedded GLBs with dense floating point translation, rotation and scale tracks. The language cannot prove ground contact or grip quality from a description. The normal evidence, lineage and human review rules still apply.
