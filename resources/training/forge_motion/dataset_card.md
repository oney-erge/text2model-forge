---
license: cc-by-4.0
pretty_name: Forge Creature Motion
tags:
- motion
- animation
- 3d
- bvh
- creatures
- text-to-motion
---

# Forge Creature Motion

This dataset contains $clips animation clips of creatures such as four-legged animals, dragons, birds, snakes, fish, spiders, large monsters and floating spirits. Each clip is 4 seconds long at 30 frames per second, comes with a sentence that describes it and is given in three formats (GLB, BVH and npz). It can be useful for people who want to train or test a motion model on creatures, or who need a walk, a bite or a flight for a game character and have to know where it comes from.

Creature motion that can be used in a product is hard to find. Some of the public motion data comes with non-commercial or unclear terms. Here, every clip carries the licence and the attribution of its source.

I built it for [Text2Model Forge](https://github.com/oney-erge/text2model-forge), my open-source tool that turns a text or a picture into a rigged and animated 3D model, since its motion model needed creature data that can be shared. I am publishing it in case it is helpful to somebody else.

## What is inside

$family_table

The clips are not all different movements. There are $animated animated or captured movements and $procedural procedural variations (slithers, swims and landings generated with code), which are carried onto $skeletons skeletons of different shapes and sizes. For example, one walk of a wolf gives a walk for many different four-legged bodies. Therefore, the number of movements describes the variety of the data much better than the number of clips.

## How the clips were made

The movements come from open animations (Mesh2Motion, Quaternius and other creators on Poly Pizza, and Sketchfab models whose licences were checked one by one), from motion capture (a Labrador dog, and the 100STYLE walking styles of human performers, moved onto the large monsters) and from code. Each movement is moved onto generated skeletons of its body type. Then every clip is checked with measured rules, such as jumps between frames, smoothness, feet going under the floor and the rule of its action where one exists. Additionally, samples of the clips were reviewed on contact sheets.

## Files

- `index.jsonl` and `index.parquet`: one row per clip with the body type, action, sentence, split, source movement, skeleton, licence, attribution and file paths
- `npz/`: the skeleton, the joint rotations (quaternions), the root translation and the frame rate, in meters, with z up and the character facing -y
- `bvh/`: y up, in centimeters
- `glb/`: the skeleton with its animation, drawn with lines (there is no character mesh)
- `sheets/`: one picture per body type and action
- `ATTRIBUTION.md`, `summary.json` and `verify.py`

```
python verify.py
```

The command above checks that every file is present and unchanged and that the counts match the index.

## Licence

Each clip keeps the licence of its source, which is given in the index and in `ATTRIBUTION.md`:

$licence_list

A CC BY clip requires the credit of its author. The index and this card are released under CC BY 4.0.

## Limitations

- $single of the $cells combinations of body type and action have only one source movement, so a model can not learn much variety from them
- Most movements are keyframed by hand or generated with code, and only a part of them is captured from real performers or animals
- The skeletons are generated shapes of each body type, not measured real animals
- There are no people in this dataset
