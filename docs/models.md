# The Forge Models

Three parts of Text2Model Forge can be used by themselves, without Studio. I built them for the pipeline and share them in case they are useful to somebody else.

| Name | What it does | What it needs |
|---|---|---|
| Forge Held Item Finder | Finds the sword, the shield or any other held item on a character that came as one mesh | A GPU, Ollama and the SAM 2.1 weights ([its page](https://huggingface.co/oneyerge/forge-held-item-finder)) |
| Forge Text to Motion | You describe a motion, and your own rigged character does it | The model folder from [Hugging Face](https://huggingface.co/oneyerge/forge-text-to-motion), and a CPU or a GPU |
| Forge Motion Check | Measures what is wrong in an animation, where and when | A CPU, no model |

![Eight requests on four characters](assets/models/forge-text-to-motion.webp)

*Eight requests on a knight that Text2Model Forge generated, on two free characters by Quaternius and on a mannequin by Mesh2Motion. I chose these clips, and the tests are on the [model card](https://huggingface.co/oneyerge/forge-text-to-motion).* [A short video](https://youtu.be/0KguonjcGWM) shows the three of them.

## Forge Held Item Finder

Image to 3D models return a character and its weapon as one surface. A rig then bends the sword with the arm. The finder marks the held items on the mesh, so that the rig can keep them rigid.

It combines two existing models, and nothing was trained for it. Qwen3-VL 8B lists what the character holds and draws a box around each item in eight views. Then, SAM 2.1 turns the boxes into masks, and the masks are carried back to the mesh.

```bash
pip install -e ".[motion]"
ollama pull qwen3-vl:8b-instruct
python resources/adapters/held_item_finder.py --mesh character.glb --weights sam2.1-hiera-large --output-directory out
```

`out/held_items.npz` has a label for every vertex, and `out/held_items.json` has the verdicts. In the final test, all 22 generated characters passed, including one with empty hands where nothing was marked. It was tested on standing characters with one or two items.

## Forge Text to Motion

You describe a motion, and your own character does it. This is a neural network that I trained on about 118 hours of human motion. It takes a rigged GLB, glTF or BVH file and a sentence, and writes the same character back with one more animation. `--device cuda` uses your GPU, and it also runs without one.

```bash
pip install "text2model-forge[motion] @ git+https://github.com/oney-erge/text2model-forge.git"
forge-motion sample --model forge-motion-model --rig character.glb --prompt "She turns around and waves." --out animated.glb
```

`forge-motion-model` is the folder of the model from [Hugging Face](https://huggingface.co/oneyerge/forge-text-to-motion), which `hf download oneyerge/forge-text-to-motion --local-dir forge-motion-model` downloads. It holds a model of people with 55 million parameters, a smaller one for animals and creatures, 601 real recordings with free licenses, and the reader that finds the action in the sentence. Up to eight clips are made for a request, and fixed rules pick one.

The bones are found by their names. If the names say nothing, a person is read from the shape of the skeleton. The motion of a person is first made on the one body that the model learned, and then it is moved onto your skeleton.

It works for characters with the body of a person and for plain requests such as walk, run, kick, jump, wave, sit and fall. Dancing is still stiff, and a sword or a shield can go into the body. With 55 million parameters it is a small model, and I will keep improving it. On the test skeletons, each of the 280 requests with a rule got a clip that shows the action without a measured fault.

Small cartoon figures and animals of other makers do not look right yet (3 of 12 animals did), so I would use it for people for now.

## Forge Motion Check

The checker measures an animation of any GLB or BVH file, also one that was not made here:

```bash
forge-motion check --clip animated.glb
```

It prints each fault with its joint and its time span. It finds a body part under the floor, feet that slide, a joint that jumps in one frame, shaking, a twisted back, legs that go through each other and a body that hangs in the air. For an animal, add its kind, e.g. `--family quadruped`. Text to Motion uses the same rules to pick among its clips.

I trained a model for this task first, and it found only 31% of the faults in real clips. Therefore, the measured rules replaced it.

## Where the Numbers Come From

Every run, its numbers and its decision are in the [training log](training-log.md). The data sources and their licenses are in the [dataset survey](dataset-survey.md).
