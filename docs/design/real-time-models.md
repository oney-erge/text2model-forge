# Open scans and models for real-time engines

A Design change, started on 23 December 2026. It adds two things the asset language could not do: take in what somebody has already scanned, and hand over a model that a real-time engine can draw. This page says what failed, where each part lives, what it replaces and how it is measured. How to use it is in [the asset language](../asset-language.md#real-things-from-open-libraries).

## What failed

A game in Unreal was the second consumer of a [pack](../asset-language.md#build-a-whole-game). The first one is seen from above and loads sprites. The second one walks among the things, two metres from the camera.

| Seen | Cause | Gap |
| --- | --- | --- |
| Rock, bark and ground were invented from words, although thousands of real ones are free | A part could only be drawn or modelled by a model on this machine | [G53](../gaps.md#g53-nothing-real-could-be-used) |
| The game had a loop of its own around `sculpt` and `preview`, and copied every GLB by hand | A pack delivered sprites, stills, pictures, frames and effects, and no model | [G54](../gaps.md#g54-a-pack-could-not-deliver-a-model) |
| 120,000 triangles for a body, one long clip for all its actions, no normal map | What leaves `preview` was made to be rendered once, not sixty times a second | [G8](../gaps.md#g8-meshes-are-heavy-and-have-no-lower-levels-of-detail) |
| A better generator would have lost its materials and most of its body | `sculpt` knew only meshes without a surface | [G56](../gaps.md#g56-a-better-generator-lost-its-own-surface) |
| Prompts said "hand-painted" whatever the style line asked for | The manner of painting was written into the prompts | [G55](../gaps.md#g55-every-picture-was-asked-to-look-painted) |

## Where it lives

| Part | Home | Why there |
| --- | --- | --- |
| `scan PART surface\|object\|sky "LIBRARY:ID"` | `Scan` in `program.py`, beside `Sculpt` and `Picture` | It is the third way a part gets its look. A part has one of the three |
| Search, download, credit and check of a file | `library.py` | One place talks to the outside. Nothing else in the language does |
| `model TRIANGLES [levels N] [texture PIXELS]` | `Model` in `program.py`, `models.py`, `resources/blender/build_program_models.py` | A new kind of delivery beside `sheet` and `finish`. Blender already is the worker for anything that needs a bake |
| `look real` | one word in `Program`, read by `sculpting.prompt` | The manner belongs to a program, or to the file a set shares |
| The surface a generator made itself | `Own` in `projected_paint.py`, beside the paint from drawings | It is the second source of the same thing, a `Coat` |
| Copying meshes, materials and pictures between glTF documents | `gltf_parts.py` | It was inside `props.py`, for one use. Three need it now |

Replaced and deleted: the copying code in `props.py` and the second copy of it in `kit_mesh.py`. A game no longer needs a script of its own around `sculpt` and `preview`.

Nothing here knows a game. A program without these lines keeps its revision, its prompts and its bytes.

## Decisions

**Only libraries with one free licence for all they have.** Poly Haven and ambientCG publish everything under CC0. A mapping office may ask that it is named ([measured land](measured-land.md#decisions)). A library with a licence for each item would need a decision for each item. Megascans and MetaHuman are free of charge and not open. They belong to one engine, are bound to an account and stay outside.

**The program names the scan, and code never chooses one.** `program find surface "mossy rock"` lists what there is. The line that is written into the program names one, so a build next year makes the same thing.

**A download is checked before and after.** The size is known before the first byte, and one tree was 478 MB. `library.largest_mb` refuses it with the numbers. Files are taken over HTTPS from the hosts of the library only and are compared with the checksum it publishes. ambientCG publishes none, so there only the size and the content of the archive are checked. The receipt beside each download says what it was.

**A scan keeps what it is.** Its own texture coordinates, normal map, roughness and materials go through unchanged. Only words are painted over, never a scan.

**One file for each level.** There is an extension for levels inside one glTF file, `MSFT_lod`. Unity's importer lists it as not looked at, and no page of Epic's says that Unreal reads it. A file for each level is loaded by every engine.

**Every level has its own texture.** A shared one would tear along its seams when triangles are joined. Half the side for each level makes a third more pixels in total.

**The skeleton and the motion are not touched.** Blender only simplifies, unwraps and bakes. The forge writes the file, so joints and keys are those that `preview` measured. What Blender's own exporter would do to them never has to be asked.

**A clip for each phase.** A gait is one whole cycle on the spot, and the manifest says how fast the figure goes. This is the rule that sprites already follow.

**The processor is enough.** Baking runs on it on purpose, so a build of models never waits for a card that something else holds.

## How a lighter model is made

1. Triangles that lie back to back and loose crumbs go, then Blender's reduction takes the rest down to the number asked for.
2. The surface is cut into pieces by the six directions it faces. Small pieces join their neighbour, and rings are cut open.
3. Every piece is laid flat with little stretch. One that comes out folded or torn is projected along its direction instead.
4. Colour, glow and relief of the full model are baked onto the new layout.
5. The forge writes the file. Joints, skin weights and keys come from the full model. The weights follow from the nearest place on it.

Gloss and metal are baked too, where the full model has them. That is for things with one picture and no relief of their own, which is what `sculpt` makes. A thing with its own normal map or with several materials, as every scan is, keeps its layout. It only loses triangles, and its pictures are made smaller. This also keeps the leaves of a plant cut out. Parts without a picture, and faces that blend from one shape to another, are left as they are.

An engine with virtual geometry, such as Nanite in Unreal, thins out triangles by itself and wants the full model. `model 10000000 texture 4096` gives it: a level that may have more triangles than there are is the model as it was made. The largest scanned trees have two million.

## How it is measured

Every level is drawn beside the model it came from, from four sides, at the size on the screen that it is meant for. Two numbers are in `model.json`:

- `outline`: the share of the outline both have in common, where a difference of one pixel does not count. Below `models.least_outline` the level is refused.
- `paint`: how far the colour is off in the worst area, a twelfth of the picture wide. Above `models.most_paint` the level is refused. Good ones had 0.01 to 0.11. An arm that had come out black had 0.37, and an average over the whole picture did not see it.

This is also the first check that looks at a finished model ([G11](../gaps.md#g11-no-check-looks-at-a-generated-picture-or-fighter)).

## What stays open

- The files were loaded, posed and rendered in Blender. No engine has loaded them yet.
- No reader for Unreal. It imports GLB itself. What a reader would add is putting the levels of one model together.
- A drawing laid over a shape has no roughness of its own. `model` writes the one value it always had.
- Lighting baked into a drawing stays in it. A scan has none.
