# Model comparisons for game characters and props

The first textured dwarf in `w6pc-dwarf` had visible eyes, and the two images in the exported GLB matched the images
in the generated model. The axe separated from the arm in the shoulder test, even without the swing.
For this character, I would keep the surface and spend the next experiment on the grip.

The [plan](../plan.md) gives the results on the RTX 5090 and the work orders. The 20 December
2026 [reference character experiment](editable-assets.md#reference-driven-character) adds a CPU reconstruction comparator, projection and delivered skin measurements. The paired GPU tests below remain open.

## Model size, training data and memory for inference

The tables give the number of parameters in billions (B) or millions (M) and the GPU memory for inference in GB.
The file sizes are decimal GB. A repository can include several models and a checkpoint can require other files.
The [installer](../../src/text2model_forge/model_installer.py) gives the sizes of the files selected for Studio.
A dash or a size given only in GB means the corresponding count could not be verified for that version in the linked sources.
The authors' memory figures apply to their implementation, and training requires a separate estimate.

### From the description to the shape

| Model | Parameters and files | Inference memory | Training data | What to compare |
| --- | --- | --- | --- | --- |
| [Qwen3.5 9B](https://huggingface.co/Qwen/Qwen3.5-9B), D0 and review | 9B per architecture description. [19.3 GB repository](https://huggingface.co/Qwen/Qwen3.5-9B/tree/main). Local quantization varies. | – | – | Can it tell a held staff from a pickup and name the exact part to change? |
| [Z-Image Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo), D1 | 6B. Studio uses 6.20 GB for the generator, 5.63 for the text encoder and 0.34 for the autoencoder. | Fits 16 GB per authors | – | Keep the approved face, silhouette and separate equipment pictures. |
| [Qwen Image Edit 2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511), D1 | 20B. [20.5 GB mixed FP8](https://huggingface.co/Comfy-Org/Qwen-Image-Edit/tree/main/split_files/diffusion_models) for the generator alone. | – | – | Remove a sword and inspect the newly visible hand and changes outside the mask. The [workflow](../../src/text2model_forge/studio_comfy.py) alone does not establish local availability. |
| [InstantMesh large](https://arxiv.org/html/2404.07191v1), D2 | [1.51 GB mesh and 1.73 GB diffusion files](https://huggingface.co/TencentARC/InstantMesh/tree/main), plus dependencies. | – | About 270,000 filtered Objaverse objects | Fast draft. Six synthetic 320 × 320 views feed a fixed 128 grid. Measure the blade edge and gap between the shield and arm. |
| [Hunyuan3D 2.0](https://github.com/Tencent-Hunyuan/Hunyuan3D-2), D2 | 1.1B shape, 1.3B paint. Studio loads the 4.93 GB repackaged shape checkpoint. | 6 shape, 16 with paint | [Distinct asset count unknown](https://arxiv.org/html/2501.12202v1) | Try the finer octree on the same drawing. The Studio route here produces geometry. |
| [TRELLIS.2](https://github.com/microsoft/TRELLIS.2), D2 and D8 | 4B. [16.2 GB repository](https://huggingface.co/microsoft/TRELLIS.2-4B/tree/main) plus a separate [1.21 GB DINOv3 encoder](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m/tree/main). | At least 24 on Linux | [About 800,000 assets, 16 views each](https://arxiv.org/html/2512.14692v1) for generation | First choice here for textured bodies. Inspect the original surface and its copy after skinning. Time thin props separately. |
| [TripoSG](https://github.com/VAST-AI-Research/TripoSG), D2 | 1.5B. [7.95 GB repository](https://huggingface.co/VAST-AI/TripoSG/tree/main). | At least 8 | 2 million image and signed distance field pairs | Keep the [earlier topology comparison](../../resources/registry/candidates.json) as a reference. |
| [TripoSR](https://huggingface.co/stabilityai/TripoSR), experimental D2 | 1.68 GB checkpoint measured locally. Parameter count unverified. | CPU inference verified with 8 threads | – | 128/192/256 grids delivered 21k/51k/90k triangles in the paired mage grid experiment. Fast CPU baseline, with blurred facial material and side/back detail. |
| [Pixal3D](https://github.com/TencentARC/Pixal3D), research | [46 GB repository](https://huggingface.co/TencentARC/Pixal3D/tree/main). | – | – | Test where a book, hand or face consistently shifts. Fix resolution explicitly. Its low memory option also changes the default resolution. |

### Separate parts, rigging and motion

| Model | Parameters and files | Inference memory | Training data | What to compare |
| --- | --- | --- | --- | --- |
| [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects/blob/main/doc/setup.md) | [6.69 and 4.91 GB](https://huggingface.co/facebook/sam-3d-objects/tree/main/checkpoints) for the two generators alone. | At least 32 | [Nearly 1 million images and 3.14 million meshes](https://ai.meta.com/blog/sam-3d/) in the annotation process | Reconstruct a masked shield in context. The stated minimum takes the entire nominal memory of this card. Check headroom first. |
| [PartCrafter](https://github.com/wgsxm/PartCrafter) | [3.97 GB repository](https://huggingface.co/wgsxm/PartCrafter/tree/main). | At least 8, varies with part count | [About 50,000 labeled objects and 300,000 parts](https://arxiv.org/html/2506.05573v1) | Generate separate meshes from the drawing. Check for a finger assigned to the sword. |
| [Hunyuan3D-Part](https://github.com/Tencent-Hunyuan/Hunyuan3D-Part) | [9.5 GB repository](https://huggingface.co/tencent/Hunyuan3D-Part/tree/main). The release includes a lighter X-Part. | – | [P³-SAM](https://arxiv.org/html/2509.06784v1) reports 3.7 million meshes. [X-Part](https://arxiv.org/html/2509.08643v1) reports 2.3 million objects. | Segment an existing mesh first. Test completion of the hidden grip separately. |
| [SkinTokens and TokenRig](https://arxiv.org/html/2602.04805v1), D4 | 110M shape backbone and a 0.6B autoregressive architecture. [1.62 GB repository](https://huggingface.co/VAST-AI/SkinTokens/tree/main). | – | Articulation 2.0, VRoid Hub and ModelsResource in a 70/20/10 mix. Total unknown. | Rig the body alone. Compare weight transfer to the full mesh with rigid attachment at the wrist. |
| [HY-Motion 1.0](https://github.com/Tencent-Hunyuan/HY-Motion-1.0), D7 comparison | 1B standard. [4.17 GB checkpoint](https://huggingface.co/tencent/HY-Motion-1.0/tree/main/HY-Motion-1.0). | 26 | Over 3,000 hours of pretraining data and 400 for fine tuning | Compare human motion with T2 and captured clips after retargeting. [UniMate](https://arxiv.org/html/2609.05415v1) also covers different skeletons. |

The meshes alone leave a decision to the author. An axe on a wall and one held with both hands can have identical
geometry. Keep the part ID, grip and intended joint from the description when they are known. For a flail, the
handle follows the hand and the links rotate about their joints. A single rigid label for the whole weapon would
give the wrong result.

### Texture generation and repair

| Model | Parameters and files | Inference memory | Training data | What to compare |
| --- | --- | --- | --- | --- |
| [SDXL Base](https://arxiv.org/html/2307.01952v1) and [Xinsir depth ControlNet](https://huggingface.co/xinsir/controlnet-depth-sdxl-1.0), D8 | 2.6B denoiser, 817M text encoders, about 1B depth control. Studio files total 6.94 + 2.50 GB. | – | – | Baseline for filling uncovered surfaces. Record which checkpoint actually ran. |
| [Hunyuan3D 2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1) | 3.3B shape and 2B paint per the 2.1 release. [14.9 GB repository](https://huggingface.co/tencent/Hunyuan3D-2.1/tree/main). | 10 shape, 21 paint, 29 combined | [Over 100,000 shape and 70,000 texture examples](https://arxiv.org/html/2506.15442v1) | Run paint alone on the approved mesh. Keep 2.1 results separate from Studio's 2.0 geometry. |
| [SUPRA-Tex](https://github.com/Supra-3D/SUPRA-Tex/blob/main/docs/texturing.md) | [16.9 GB repository](https://huggingface.co/supra3d/supra-tex/tree/main). | [24 with CPU offload](https://github.com/Supra-3D/SUPRA-Tex) tested for the full pipeline | – | Try supplied material maps and depth. Check the [separate research terms](https://github.com/Supra-3D/SUPRA-Tex#license) on the Qwen adapter. |

The other two controls are the unchanged D2 surface and [TRELLIS.2 on an existing mesh](https://github.com/microsoft/TRELLIS.2/blob/main/example_texturing.py).
Save a render of each under the same camera and lighting. Verify UVs and topology before copying a result back.
The [static tests](static-pipeline.md) include a stool where an extra texture pass added gray rings to the seat.

For the application architecture, keep MediaPipe-style observed landmarks, visibility-aware CPU UV projection, geodesic skinning, Blender evaluation, NumPy geometry, trimesh IO and glTFast engine import as replaceable workers. The fresh reference build demonstrates that a lower-cost D2 model can supply a useful shape while deterministic projection restores visible image detail. The strongest remaining measured defect in that build is delivered body deformation. A paired GPU architecture comparison and a garment/skin repair are higher priority than training another general image-to-3D model. A held-out data split and timed pilot remain necessary for any claim that a new training run outperforms an existing generator.

## How to reproduce the comparison

1. **Freeze the inputs.** Use the approved dwarf, wizard and knight cutouts and a separate sword. Add a
   faceless visor and a chest with a hinge. Save the actual RGBA bytes, camera, visible part masks and source
   hashes. Reserve unseen body and equipment families for confirmation and keep the ten product briefs out of tuning.
2. **Change one setting.** Start with the [Studio defaults](../../src/text2model_forge/profiles/base.toml).
   For Hunyuan 2.0 compare `octree_resolution` 128, 256 and 384 at 20 steps and guidance 8. For TRELLIS.2
   compare export targets of 300,000 and 100,000 triangles at 2,048 pixels, then change only the atlas to 1,024.
   The [worker](../../resources/adapters/trellis2_worker.py) uses the upstream sampler default and exports once.
   For a controlled test, the same sampled surface must be saved and exported three times.
   Raising [InstantMesh diffusion steps](../../resources/adapters/instantmesh_worker.py) changes the views feeding its grid.
   Save the effective worker request, model revision and hashes, including the image encoder.
   Use seeds 42 and 43 for the stochastic comparisons, keeping in mind that equal seeds across models give different noise.
3. **Compare two deliveries.** Keep the native results and make a second copy of each at the maximum
   triangle and texture budgets agreed for the target game.
   In both copies, count the missing parts, holes and nonmanifold edges.
   Measure silhouette overlap per view and visible landmark error divided by face width. Report failures,
   cold and warm times, peak device and host memory and GLB size per case. Include timeouts in the denominator.
4. **Trace one pair of eyes.** In all nine delivered `w6p4-*` cases, zero vertices received color directly from the approved reference.
   Check whether the [painter](../../src/text2model_forge/sprites/bake.py) used the same mask, scale, camera and depth at yaw 0.
   Compare unchanged color, registered transfer and a local repair at 0.15 and 0.44 with the same seed.
   Keep the global 0.80 overlap guard and measure the coverage of both visible eyes on unlit renders.
   Record the changes outside the repair region and repeat the measurements after GLB import.
   An occluded eye is marked as unknown, and an intentional visor is exempt from this check.
   A saved UV region or part mask can locate an eye when the anatomy differs from a human face.
5. **Check the movement.** Record body vertices classified as rigid, weapon recall and abstentions. Measure
   the maximum grip separation in cm and the change in distances between points on the blade over every frame.
   Inspect the worst frame. Compare a known socket, a geometric estimate and the learned estimate on the same
   clip. For a walk followed by a jump, measure speed, support intervals, takeoff and landing. Record which
   motion source ran and report its score before and after retargeting.

Retain the parent GLB. A reviewer can propose one change to a named part and predict a measurable improvement.
Keep the candidate only when the measurement improves and the protected parts and motion pass their checks.
An absent view calls for a new render. Reconstructing the body would discard the evidence needed for comparison.

## An experiment limited to 20 GPU hours

For a direct comparison with T1, I would try to predict the rigid part, the grip position and the confidence
in that assignment for a fused mesh. The [TRELLIS.2 authors](https://arxiv.org/html/2512.14692v1) trained
the individual generative transformers on 32 H100s, and [PartCrafter](https://github.com/wgsxm/PartCrafter)
describes eight H20s for fine tuning TripoSG. The reported hardware gives no basis for promising a comparable
generator from scratch in 20 hours on one 5090.

Start with [the CPU assignment](training-experiments.md#first-assignment-cpu-only), followed by the
[known-socket test and pilot specification](training-experiments.md#grip-pilot-to-implement).
This section and P5.1 describe **one shared grip budget**. The grip trainer and framewise evaluator are
still missing. Before reserving the GPU, verify that the measurement catches a deliberately displaced grip,
the source boards are approved, the split is frozen and the training code can checkpoint inside the limit.
Use the authored assembly for supervision. A generated picture or plausible-looking grip is insufficient
evidence for a true attachment label.

| Maximum GPU hours | Proposed work | Decision |
| --- | --- | --- |
| 2 | Controls and timing. Compare authored sockets, geometry and the existing T1 on the same copies. Use at most one of these two hours to time 500 training steps and a checkpoint. | Fix assembly first if the authored grip fails. Save measured seconds per step, overhead, memory and the feasible common step count. |
| 3 | D2 diagnosis. Reuse saved outputs with matching inputs and settings. For missing cells start with seed 42 on InstantMesh large, Hunyuan 2.0 at 256 and TRELLIS.2. | Save raw and delivered meshes, effective parameters, times and matched views. Stop on a machine limit. Mark incomplete pairs unmeasured. |
| 8 | Grip training. Compare clean examples with clean, fused and occluded examples using the same P5.1 point network. Use seeds 0 and 1, at most two hours per run. | Select using validation data only. Keep both seeds and record body errors, grip accuracy, coverage and negative controls. |
| 4 | Evaluation. Lock settings and thresholds. Evaluate both seeds of the selected recipe once on the reserved families against the same controls and swings. | Apply the P5.1 continuation rule and report paired wins, losses, abstentions and worst frames. Stop on either seed failing. |
| 3 | Reserve for recovery, export and independent reimport. | Check contacts and rigidity again after import. Return unused time. |

For each training cell, subtract the measured setup, validation and final save time from 7,200 seconds.
Divide the remainder by the measured seconds per step and round down. Use the smaller of 4,000 steps and
the lowest feasible count across the cells. If 4,000 steps will not fit, record the shortened recipe as a
timing pilot and compare all four cells at that common length. Abort an infeasible cell before starting
another one. Do not tune on the reserved families.

Use one private `gpu-time.csv` for the study. Each reservation has a unique attempt ID, row of the budget,
arm, seed, UTC start and end, elapsed seconds on the occupied card, outcome and evidence directory. Include
warmup, failed attempts and partial runs. Charge each interval once. Reused archive results and CPU work
consume zero GPU seconds. The timing trial is already included in controls. A recovery attempt comes out of
the reserve and receives a new ID. Stop at the earlier of the applicable row limit and 72,000 seconds
overall. The trainer has no automatic study timer. Reserve the measured save time and pause early.

Return the ledger, split and checkpoint hashes, controls, per-frame traces, worst frames and a decision in
the [training log](../training-log.md). The [T1 anatomy, T2 and T3 comparisons](training-experiments.md#how-much-gpu-time-to-reserve)
are separate estimates. Completing this pilot does not qualify those models for release.

## Where the labels would come from

The [Quaternius weapons](https://quaternius.com/packs/medievalweapons.html) and
[modular fantasy outfits](https://quaternius.com/packs/modularcharacteroutfitsfantasy.html) pages list CC0.
Check the exact files against the [dataset survey](../dataset-survey.md) and the
[data preparation rules](../data-curation-plan.md) before inclusion. Record each source, terms, attribution,
hash and permitted use. Keep evaluation packs and derivatives of test assets out of training.

Author the socket once on a separate prop. Render the assembly with part IDs, depth and visible masks.
Fuse, remesh and occlude copies after splitting by original body and prop family. Transfer known labels
through saved surface correspondences and exclude ambiguous contact triangles from supervision.
Include an empty hand, staff, shield, flexible cape and hinged object. For the reviewer and owner to judge the
variety of the examples, report the number of original families separately from the number of rendered views.

Record the result in the [training log](../training-log.md). Check the [candidate registry](../../resources/registry/candidates.json),
[machine qualifications](../../resources/qualifications/) and terms of every dependency before a release.
Publishable weights, redistributable data and exportable game assets each need their own provenance.
