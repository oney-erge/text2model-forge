# Characters, rigging and motion: design and evidence

Reference for §4 of the old plan: parts and behaviours, rigs, the motion kernel, the four synthesis methods, characters
from words, props and contacts. Moved word for word on 15 December 2026, so code comments that cite "plan §4" mean this
file. Dates in it are the dates it was written. The runs that trained the models are in
[the training log](../training-log.md). **What to do next is in [the plan](../plan.md), not here.**

## 4. Characters

1. **Check support at intake:** which clips and equipment the pipeline can handle, said before generating anything.
2. **Rig-only delivery first:** a textured, skinned GLB with zero clips, reimported and posed in two stress poses
   (shoulder raise, elbow bend) with joint, weight and equipment-clearance evidence. Then attach one clip to that
   same rig, later and without regenerating.
3. **A learned rigger, compared on frozen meshes:** [SkinTokens](https://github.com/VAST-AI-Research/SkinTokens)
   (MIT code and weights, commit `273b691`, torch 2.7 + CUDA 12.8, 14 GB, no compiled extensions) against the
   heuristic; [UniRig](https://github.com/VAST-AI-Research/UniRig) (MIT) and
   [Puppeteer](https://github.com/Seed3D/Puppeteer) (Apache-2.0 code) as alternatives. SkinTokens setup script:
   `forge-bench/skintokens/setup.sh` — written, not run (needs the owner's go-ahead for a root container that
   downloads third-party code and about 1.6 GB of weights).
4. **Clips beyond one right-hand weapon:** unarmed and two-handed donor clips; HY-Motion 1.0 Lite as an option
   (territory terms carried by lineage).
5. **Green subjects:** choose a key colour far from the subject's colours, measured on real renders.
6. **Franchise likeness** (done 27 November: the 9B names the copied character or writes none). Needs a larger
   labelled set with original characters.
7. Cross-stage checks: proxy rig and stress poses before texturing, routed to the owning stage when they fail.

The warm-time figure above is an aspirational target, not a measured guarantee. Character qualification and the
broader joint and motion work now follow the plan below; do not treat two bipeds as proof for every asset family.

### Any asset, any motion (2 December)

**The goal, in the owner's words.** Give Forge any 3D asset (a humanoid, a dragon, a rat, a box) and a request
("walk", "fly", "attack", "open three fingers of the hand holding the hammer") and it moves the way a game asset
moves. A sword stays a sword and a shield stays a shield. A cape behaves like cloth and a whip like a whip. The body
bends only where it has joints. This section is the plan of record for that goal. The 1 December material below
stays as evidence, and its kernel is reused.

**What the four methods showed.** Renders and numbers are in `t2mf-native/amms-three-methods/`
(`comparison-four-methods.png`, `comparison-attack-front.png`, `four_method_scorecard.json`).

| Method | What the renders show | Why |
| --- | --- | --- |
| Baseline donor retarget | The motion is recognisable. The sword folds into a V in the walk's side view, and in the attack and death the back panel (the cape) tears into sheets. Max edge ratio is 142× in the walk; 5.1% of edge length is beyond 2× at attack frame 15. | Proximity weights gave blade and cape vertices influence from arm and leg bones. |
| A. UniRig | Low strain (0.036% beyond 2×), but the mean vertex motion is 0.043 against the baseline's 0.121. It barely moves, and no attack exists. | The learned rig is reasonable on the body. Nothing knew what to do with its 34 unnamed bones. |
| C. Adaptive search | Lowest strain (0.031%), reached by reproducing smaller oscillations of the incumbent walk. The attack is a weak arm swing. | It searches amplitudes it is given. It has no knowledge of what an attack or a flight looks like. |
| B. PartCrafter | The head is fused into the torso, the legs float and the sword is missing. | Provider quality. Blocked. |
| D. Video | Not run. | — |

Choosing among A–D cannot work, because three things are missing from all four:

1. **Asset anatomy.** Every method animates one fused, watertight statue. TRELLIS.2 welds the sword to the hand and
   the cape to the back, and the concept itself had holes in the legs from the cutout. Nothing records that the
   sword is rigid steel held in the right hand, or that the cape is cloth pinned at the shoulders.
   `articulation.contracts.Part.kind` knows only `deformable`, `rigid` and `fixed`, and nothing fills it automatically.
2. **Motion knowledge for an arbitrary skeleton.** Donor clips exist for one humanoid set, and oscillators know no
   actions. Nothing in Forge knows how a dragon takes off or how a rat lunges.
3. **Measurement over time.** Edge strain was the only check, and low strain was achieved by not moving. The 9B
   approved visibly broken poses.

**The methodology: assemble, type, then move.** Games do not animate statues. An artist delivers:

- a body in a neutral pose;
- props that attach to sockets;
- garments that the engine simulates;
- a skeleton whose joints have names and limits.

Animation drives only the skeleton, and physics drives the cloth. Forge will build that same structure automatically.
Each step has competing providers, so they can be compared and the best kept:

```
brief / image / mesh
 1. Anatomy   E: generate it apart | F: take a fused mesh apart | T0: a generator that also outputs the rig (AniGen)
 2. Typing    Part Behaviour Sheet: T1 (trained anatomy model) proposes; geometry confirms; the 9B maps the user's words
 3. Joints    T1 named skeleton + weights | G: detected joints down to fingers | learned riggers (UniRig, SkinTokens, TailorRig)
 4. Motion    donor library | H: learned any-skeleton motion (UniMate now, our T2 later) | I: video prior fitted to the rig
 5. Physics   J: cloth, ropes, chains and jiggle, driven by the skeleton
 6. Measure   temporal metric suite + T3 learned critic + 9B verdict on the worst frames
 7. Direct    K: the 9B picks one typed edit; code applies it, re-measures and keeps the best
```

Trained models (T0–T3) are first-class providers, not a later research option. See
[Training our own models](#t-training-our-own-models-which-transformer-at-which-level). Every provider is scored on
the [fused-statue benchmark](#proof-set-and-order-of-work). That benchmark has exact ground truth.

#### Shared foundation (F1–F4), used by every method

**F1. The Part Behaviour Sheet.** These are the property values each part declares, as game engines declare them.
Extend `articulation.contracts.Part`; do not fork it. Add a `behaviour` discriminated union whose properties follow
established engine components: sockets, physics-asset capsules, cloth pin and stiffness settings, and spring bones.
Every number has pydantic bounds. The 9B selects a behaviour and a material preset, and it may scale a property only
within its bounds.

| Behaviour | Moved by | Key properties | Examples |
| --- | --- | --- | --- |
| `skin` | weighted bones | allowed influence joints, detail level, volume preservation | body, face |
| `rigid_held` | one socket on a hand | socket joint, grip point and axis, contact fingers, mass | sword, hammer, staff |
| `rigid_mounted` | one socket on a body joint | socket, offset, clearance | shield on the forearm, helmet, pauldron |
| `rigid_jointed` | its own hinge or slider | axis, limits, damping | visor, chest lid, jaw |
| `cloth` | simulation | pinned region and pin joints, stretch and bend stiffness, damping, density, collision set | cape, robe, banner, skirt |
| `rod` | simulation | anchor end, segment count, bend and twist stiffness, density | whip, rope, chain |
| `spring_chain` | simulated bone chain | stiffness, gravity, drag, collision radius | hair, tassels, ears, antennae |
| `jiggle` | damped spring on a parent joint | stiffness, damping, maximum offset | belly, pouches |
| `static` | nothing | — | base, scenery |

```yaml
# The warrior, as the sheet would record it
body:       {behaviour: skin, skeleton: humanoid, detail: L2}
sword:      {behaviour: rigid_held, socket: hand_r, grip: handle_center, material: steel, mass_kg: 1.4,
             contact_fingers: [thumb_r, index_r, middle_r, ring_r, pinky_r]}
cape:       {behaviour: cloth, pin: shoulder_band, pin_joints: [clavicle_l, clavicle_r, spine_03], material: wool,
             stretch: 0.01, bend: 0.15, damping: 0.05, collide: body_capsules}
belt_pouch: {behaviour: jiggle, parent: pelvis, stiffness: 0.6, damping: 0.4}
```

Geometry confirms the 9B's typing:

- a `cloth` part must be thin relative to its extent;
- a `rod` must be elongated;
- a rigid prop must be one component after separation;
- a pinned region must touch its pin joints.

When geometry disagrees, the row is **unknown**, never a pass. Material presets come from one table (steel, wood,
leather, wool, silk, chain, rope, hair) with densities, so masses and centres of mass follow. Candidate second
opinions for materials and object articulation are
[VoMP](https://arxiv.org/abs/2510.22975) (per-voxel Young's modulus, Poisson's ratio and density),
[PhysX-Anything](https://openaccess.thecvf.com/content/CVPR2026/html/Cao_PhysX-Anything_Simulation-Ready_Physical_3D_Assets_from_Single_Image_CVPR_2026_paper.html)
and [PhysX-Omni](https://arxiv.org/abs/2605.21572). The sheet is hash-bound and travels from D0 to D10. It ships
beside the GLB for engines that simulate at runtime.

**F2. Named skeletons at a requested level of detail.** Every joint carries a semantic name and a short description,
such as "left wing, second digit, tip". The 9B can then map a request to joints, and learned motion models can embed
the names. There are three levels:

- **L1:** coarse limbs.
- **L2:** game standard, with fingers.
- **L3:** fine detail: finger phalanges, toes, jaw, and tail and wing chains at a chosen resolution.

D0 sets the level from the request; "open three fingers" needs L2 hands. A geometry check refuses a level the mesh
cannot support: a fused mitten hand is reported, with a hand repair offered through E or F. Family templates cover
humanoid, quadruped, bird and dragon, serpent, arthropod and mechanical. In a dragon, each wing is an arm with long
digits and a membrane. Unknown families get a discovered graph.

**F3. Temporal metric suite: the mathematical representation.** Compute these on the exported, reimported clip, at
every frame and for each part. Summarise them as the worst frames per signal. Each signal applies only to behaviours
where it means something. Calibrate the thresholds per behaviour and family, on good controls and on deliberately
broken ones.

| Signal | Definition (frame t, part p) | Catches |
| --- | --- | --- |
| Rigidity residual | `min over R,T of RMS(R·X_p(0) + T − X_p(t)) / diag_p` (Kabsch) | a bending sword or warping shield |
| Socket drift | change of `T_socket(t)^-1 · T_prop(t)` from its bind value, in mm and degrees | the sword sliding in the hand |
| Behaviour stretch | per edge `ℓ_e(t)/ℓ_e(0)`: P99, and the length-weighted share outside that behaviour's band (skin wide near joints, cloth about 3%, rod about 1%) | cape sheets |
| Volume and area | local signed volume and triangle-area ratio around each joint | candy-wrapper wrists, collapsing shoulders |
| Penetration | depth and count of cloth and prop vertices inside the body's capsules or SDF | the cape through the legs, the blade through the thigh |
| Pin drift | distance of pinned cloth or rod vertices from their anchors | the cape sliding off |
| Contacts | foot skate (horizontal speed while in contact), ground penetration, contact timing against the program | ice-skating, sinking |
| Balance and flight | centre of mass against the support polygon in stance; root acceleration against gravity when airborne; lift against wing stroke | walks that would fall, floating jumps, a dragon rising without flapping |
| Joint limits | frames outside each joint's swing and twist bounds (family priors learned from data, H) | backwards knees |
| Smoothness | jerk energy `Σ‖d³q/dt³‖²`, spectral energy above a family cut-off, per-frame pops | jitter, popping |
| Self-intersection | intersecting triangle pairs between non-adjacent parts (BVH) | an arm through the torso |
| Motion amount | RMS excursion per joint group against the request's minimum and maximum | "it barely moved" (the UniRig and C rows) |
| Action predicates | written by the 9B from the request and computed by code. Walk: alternating contacts, stride against leg length, loop closure. Fly: stroke frequency in a band, symmetric wings, root lift. Attack: anticipation, strike, recovery, and a peak in weapon-tip speed | an "attack" that never strikes |
| Rest identity | maximum vertex and texture change at the bind pose | rigging that alters the asset |
| Learned critic | plausibility score from the critic in H | what the formulas miss |

Extend `articulation.deformation`, `rigidity` and `probes` and the edge-strain audit; do not build a parallel
package. Vectorise each signal per clip. The reference cost is the 1 December audit: 189 frames in 2.81 s.

**F4. The 9B in five narrow roles.** The rest of Forge's rules apply here too: measure first, use strict schemas,
compute verdicts in code. The 9B never overrules a number. The 9B's spatial grounding is its weakest skill. On
2 December it claimed the warrior concept had no head and no sword. So once T1 exists, T1 does the spatial work:
finding parts, typing them and naming joints. The 9B then maps the user's words onto T1's parts and judges
semantics. Typer and Labeller remain as fallbacks for families T1 does not cover, and geometry must still confirm
them.

- **Typer:** sees a part crop with a numbered overlay and the user's words for that part. It returns a behaviour and a
  material preset.
- **Labeller:** sees the numbered branches of a discovered skeleton and names each joint (Set-of-Mark style).
- **Motion compiler:** turns the request into a `MotionProgram`: phases with durations, effector goals, contacts,
  style words, and the action predicates F3 computes.
- **Judge:** sees the metric card, the worst frames and the matching rest frame. It answers semantic questions only,
  for example "is this a take-off?" or "which end is the handle, 1 or 2?".
- **Director:** picks one typed edit from K's catalogue. It cites the evidence and states the measurable change it
  expects.

#### The methods

**E. Generate it apart: animation-ready generation and assembly.** This is the main bet for generated assets: do not
rig the posed statue. Instead, start from the approved concept and use a local image-edit model in ComfyUI (Qwen-Image-Edit
or FLUX Kontext class) to produce:

- the same character in A-pose, with empty hands and no loose garments;
- each prop alone, in an orthographic view;
- each garment flat, or on an invisible form.

Hunyuan3D Studio uses the same A-pose standardisation step ([paper](https://arxiv.org/abs/2509.12815)). Each piece
then goes through TRELLIS.2.

Simple garments (cape, banner, loincloth, skirt panel) are rebuilt as procedural cloth panels. They take their width,
length and attachment line from measurements, and their texture is projected from the concept. Ropes and whips become
tubes along a fitted centreline. Fitted garments such as a mage's robe get auxiliary bone chains, as in
[TailorRig](https://arxiv.org/abs/2611.02902) (garment-aware skeleton chains; code and its Human-Mix dataset are
listed).

To place a prop, the 9B names the handle end. Code puts the grip centre on the hand socket, aligns the grip axis and
closes the fingers by IK until they touch. Identity between the original concept and the A-pose body is checked with
part crops judged per requirement, plus feature similarity on face and armour crops. If identity drifts, fall back to
F.

Each piece is painted by the D8 projection painter (N.2) from its own crop of the approved concept, so colours match
across pieces.

- *Fixes:* the bending sword, the tearing cape and the cutout holes, by construction. It also gives the riggers the
  pose they were trained on.
- *Risks:*
  - identity drift in the edit;
  - time: E adds an image edit and a 3D job per piece, against the target of under 3 minutes for a rigged humanoid
    with one clip. Measure it on the first proof, and skip pieces the request does not move.
- *Alternative to compare:* T0 (AniGen) generates shape, skeleton and skin in one pass from the same image. It is
  faster if it works. It does not separate props or type them.
- *First proof:* the frozen warrior as an A-pose body, a sword and a cape, then walk and attack. Render them in the
  layout of `comparison-attack-front.png`.

**F. Take it apart: decompose a fused mesh into typed parts.** This serves user-supplied meshes, and generated assets
when E drifts.

1. Render calibrated views.
2. Collect text-prompted 2D masks ("sword", "cape", "shield", "hair") from SAM 3 class models, and 3D part proposals
   from [P3-SAM](https://arxiv.org/abs/2509.06784) and [PartField](https://arxiv.org/abs/2504.11451).
3. Vote the masks onto faces, with visibility. Refine each boundary with a graph cut on geodesic and normal terms.
4. The Typer labels each part.
5. For each part, either:
   - **cut and complete:** fill the hidden surface behind a removed part (the palm under the grip, the back under the
     cape) with [X-Part](https://arxiv.org/abs/2509.08643) or a HoloPart-style completion; or
   - **lock in place:** use region-constrained binding. This is already prototyped: on 1 December, region binding kept
     the hand-marked blade's maximum edge ratio below 1.00005.

F automates the marks that the 1 December probe drew by hand. Steps 2–4 are what T1 replaces with one feed-forward
pass once it is trained. Keep them as the fallback, and as a second opinion when T1's confidence is low.

Two extra points:

- A completed surface (the palm, the back) has never been painted. It goes through the N.2 projection painter, with
  inpainting where no view saw it.
- Where a dense generated surface has thin bridges that tear under any skinning, deform a clean proxy instead. Use
  a quad remesh that preserves part boundaries, and transfer the deformation back to the master. Then verify that
  the transfer reproduces the rest pose.

- *First proof:* the same frozen warrior mesh, without regeneration, compared with E.

**G. Detect the anatomy: deterministic joints, down to fingers.** This is the detection route the owner described.
Render calibrated multi-view images and run per-family detectors:

- **Humans:** whole-body keypoints (133-point DWPose or RTMPose class).
- **Hands:** 3D hand models (HaMeR or WiLoR class, 21 joints per hand) for the finger chains.
- **Quadrupeds:** animal keypoint models (SuperAnimal or ViTPose++ class).
- **Anything else:** a curve skeleton of the mesh (mean-curvature-flow skeletonisation), whose branches the Labeller
  names.

Then build the skeleton:

1. Triangulate across views with confidence-weighted DLT and RANSAC.
2. Pull each joint inside the volume, towards the medial axis.
3. Fit the family template, with bone-length priors and only a weak symmetry prior.

Every joint gets a confidence and evidence IDs. Run the learned riggers (UniRig, SkinTokens, TailorRig) on the same
body, and choose per joint by agreement with the detections. Skin weights come from the best learned rigger,
restricted by F1 ownership.

Finger commands become joint targets. Take "open three fingers of the hand holding the hammer":

1. The compiler names three finger chains, and code extends them.
2. The `rigid_held` contact check decides whether the thumb and remaining finger still hold the hammer.
3. If they do not, Forge says so and offers two choices: keep a two-finger grip, or let the hammer drop under J.

- *First proof:* the hammer variant of the warrior, opening three fingers, with contact evidence.

**H. Learned motion for any skeleton.** The motion model works on the skeleton only, never on vertices. It receives
the named skeleton and the Behaviour Sheet from step 2 and moves bones. Props follow their sockets and cloth follows
J. That separation is what guarantees the sword cannot bend, whatever the model does.

- **H1. Use pretrained any-topology models now.** Feed them F2's named skeleton. Our solver then enforces F3's
  contacts, limits and sockets, and J adds secondary motion. Non-commercial checkpoints are for preview and
  research only, and lineage marks them that way. A commercial release needs our own T2. Candidates:
  - [UniMate](https://arxiv.org/abs/2609.05415) (SIGGRAPH Asia 2026) generates motion for arbitrary skeletons from
    a rigged asset and text. It is a flow-matching transformer, 8 blocks × 512 wide. It was trained on UniML3D:
    13,006 sequences across bipeds, quadrupeds, birds, marine animals, insects, serpents and rigid objects. Code is
    MIT; checkpoints are reported as CC BY-NC 4.0 (verify).
  - [AnyTop](https://arxiv.org/abs/2502.17327), trained on Truebones Zoo.
  - [SAMoR](https://arxiv.org/abs/2607.02148), with functional joint groups shared across species (check the code).
  - HY-Motion 1.0, for humanoids.
- **H2. Our own motion model (T2), trained as described below.** It is conditioned on the Behaviour Sheet as well
  as the skeleton and the text, and it is fine-tuned on rewards.
- **Why skeleton-level, not vertex-level.** Per-vertex animators such as
  [AnimateAnyMesh++](https://arxiv.org/abs/2604.26917) and [AnimaSpark](https://arxiv.org/abs/2606.10988) move
  every vertex. Unless they were told what is rigid, they would learn the bent sword all over again. Keep them as a
  comparison, not the main path.
- **First proof:** H1 UniMate on the E/F warrior (walk, attack), a dragon (take-off, bite) and a rat (run, attack).

**I. Borrow motion from video models: a video prior fitted to the typed rig.** This is for creatures and actions with
little motion data. Its main role is offline: it is a teacher that makes training data for T2. Generating a video
takes minutes and a single view leaves depth ambiguous, so in a live run I is a fallback, used when H has no
confident answer. Offline it can run unattended:

- generate many dragon take-offs, crab scuttles or tail swipes;
- fit each one to rigs from the training set;
- keep only the fits that pass F3 and T3;
- add them to T2's data, with the video model's licence in their lineage.

The fitting procedure is the same in both roles:

1. Render the assembled, textured asset.
2. Animate it with a local image-to-video model, for example "the dragon beats its wings and takes off, side view,
   fixed camera".
3. Track points on joints we can already project (CoTracker-class tracker).
4. Fit **only the rig's joint angles and root**. Minimise reprojection error plus F3 regularisers through
   differentiable skinning, with props kept rigid and cloth left to J.

Several views, or a second generated view, reduce depth ambiguity. A single view gives a lower-confidence hypothesis.
Precedents:

- [AnimaX](https://arxiv.org/abs/2506.19851);
- [Puppeteer](https://arxiv.org/abs/2508.10898);
- [MoCapAnything](https://arxiv.org/abs/2512.10881) (monocular video to arbitrary skeletons, CVPR 2026);
- NVIDIA's [JCA](https://arxiv.org/abs/2610.28632), which co-generates video and rig motion. No verified code yet.

I replaces Method D.

- *First proof:* the dragon's take-off, compared with H1. Then ten offline teacher clips, to measure how many
  survive F3 and T3.

**J. Physics for secondary motion: cloth, ropes, chains, jiggle.** This is not a motion source. It is a mandatory
layer after H, I or library motion.

- Spring chains (hair, tassels, ears) run in a small deterministic solver.
- Capes, robes, whips and chains use XPBD cloth and rods. They collide with capsules fitted to the skeleton and are
  pinned as F1 declares.

Implement it first in NumPy or Warp. Compare it with [Newton](https://newton-physics.github.io/newton/guide/overview.html):
open source, from NVIDIA, Google DeepMind and Disney Research, with XPBD and VBD solvers for cloth and cables, and
differentiable. On export, bake the simulated cloth into bone chains fitted by least squares (skinning decomposition),
so the GLB plays in any engine. Ship the Behaviour Sheet for engines that simulate at runtime. Physics-based control
of the whole character (RL on a morphology-agnostic policy) stays research until H is done.

- *First proof:* the warrior's cape in the walk and the attack, plus a whip strike.

**K. The director loop: the 9B as optimizer across all methods.** K wraps E–J. Each attempt runs:

1. Compile.
2. Build or fit.
3. Measure (F3 and the critic).
4. The Judge reviews the worst frames.
5. The Director picks one typed edit.
6. Code validates and applies it, re-measures, and keeps the best result.

Two ineffective edits on the same cause escalate. Each typed operation has bounds and a reader:

- `set_behaviour`;
- `set_property`, within bounds;
- `move_joint`, citing detections;
- `add_chain`, for a region and bone count;
- `set_contact`, for an effector and interval;
- `scale_amplitude`, for a joint group, 0.5–1.5;
- `shift_phase`;
- `switch_motion_source`: library, H or I;
- `switch_anatomy_source`: E, F, T0 or T1;
- `regenerate_part`, through E;
- `resegment`, through F.

The Director cannot relax a limit or a hard check. Precedents for agent loops on articulation are
[ArtiMo](https://arxiv.org/abs/2608.20699) (URDF plus VLM self-correction) and
[3AGameFactory-Motion](https://arxiv.org/abs/2611.30013).

#### T. Training our own models: which transformer, at which level

**Why training was a non-goal, and what changes.** Before 2 December the plan listed "training a foundation model"
as a non-goal. That holds for pretraining an image-to-3D generator. TRELLIS.2 has 4 B parameters and was trained on a
large asset corpus on a GPU cluster, and one RTX 5090 cannot compete with that. As a blanket rule it was wrong. The
models Forge actually lacks are small enough to train here, because their data are skeletons, point clouds and
labels, not images.

The rule now: do not pretrain a generator from scratch. Do train or fine-tune task models, and do train new heads on
a frozen generator.

**Where a transformer can sit, and the recommendation.**

| Level | Input → output | Exists today | Trainable on one 5090? | Recommendation |
| --- | --- | --- | --- | --- |
| **T0. Generator with rig** | image → mesh, paint, skeleton, skin, plus our part and behaviour field | [AniGen](https://arxiv.org/abs/2604.08746) (SIGGRAPH 2026, built on TRELLIS, [public code](https://github.com/VAST-AI-Research/AniGen); shape, skeleton and skin); [Rigel3D](https://arxiv.org/abs/2605.13129) (NeurIPS 2026, code pending); PhysX-Anything for articulated objects | Not from scratch. Yes as new decoder heads on its frozen structured latent, with LoRA if needed | Use AniGen as a provider now. Fine-tune heads **third**, once T1's data exists. It is the fastest end state (one pass), but it is tied to one generator family and cannot take a user's mesh. |
| **T1. Anatomy model** | any mesh → parts, behaviour, material, named skeleton, skin weights | Pieces exist: UniRig, SkinTokens (MIT), TailorRig (garment chains), PartField, P3-SAM. None predicts behaviour. | Yes: fine-tune from a rigger's weights | **Train first.** That is where the 2 December failures are. It works on every generator's output and on users' meshes, and it takes over the 9B's weakest job. |
| **T2. Motion model** | named skeleton, Behaviour Sheet and text → root, joint rotations, contacts | UniMate (MIT code, non-commercial checkpoints), AnyTop, SAMoR | Yes, from scratch, at UniMate scale | **Train second.** This gives weights we can release commercially, plus conditioning on props and masses. |
| **T3. Critic** | clip and per-part trajectories → plausibility per part and frame | MotionCritic (human SMPL only) | Yes, in hours | Train with T2, from the same data. |
| T4. Vertex animator | mesh and text → per-vertex trajectories | AnimateAnyMesh++, AnimaSpark | Fine-tuning is possible | Do not train. Keep as a comparison only: it breaks rigidity and produces no game rig. |
| 9B adapter | images and a question → structured answer | `qwen3.5:9b` | QLoRA on a 9B fits | Optional, after calibration labels exist, and only for the semantic questions the 9B keeps. |

**Painting.** The concept's pixels are the colour source (N.2). The projection painter is more faithful than a
generator's own texture, as the cork and stripe cases showed. A generator that paints (T0) fills unseen sides; it
does not replace projection.

**T1 design: the anatomy model.**

- **Input:** 32–64 K surface samples with normals. Each sample also carries image features lifted from 8–12 rendered
  views by a frozen DINO-class encoder, as PartField and VoMP do. The brief's text embedding is optional.
- **Backbone:** the point encoder of a pretrained rigger (SkinTokens or UniRig, both MIT), fine-tuned, not pretrained.
- **Heads:**
  1. a part-embedding field, clustered into part instances (PartField-style contrastive training);
  2. behaviour class and material per point;
  3. the skeleton as autoregressive joint tokens, each with a semantic name and a joint type (UniRig-style);
  4. skin weights by point–joint attention, masked by behaviour: a rigid part goes one-hot to its socket, and cloth
     goes to its chain or to J.
- **Output:** the Behaviour Sheet and an `ArticulationSpec`, with a confidence per part and per joint. It plugs into
  F1, F2 and K unchanged.

**Labels come free from rigged, animated assets.** Nothing is labelled by hand:

- **Part instances:** mesh components, material groups and weight clusters.
- **Behaviour,** read from the asset's own animations:
  - a component that follows one bone, with a Kabsch residual that stays at zero, is rigid: held if that bone is a
    hand, mounted otherwise;
  - weights blended across a joint mean skin;
  - bone chains outside the main skeleton (cape, skirt, hair and tail-cloth chains) mean cloth or a spring chain;
  - long, thin chains mean a rod.
- **Joint names:** bone names, normalised to F2's vocabulary by the 9B as a text-only task, which it does well.
  Check them against the hierarchy.
- **Materials:** material names and textures, mapped to the preset table by the 9B as text, with VoMP as a second
  opinion.

**The fusion augmentation: the key trick.** Clean game assets have a separate sword and cape; generated assets are
fused statues. Close the gap during training:

1. Voxel-remesh each training asset into one watertight surface at the generator's resolution. Sometimes pose the
   props and the cape against the body first.
2. Transfer the labels to the fused surface by nearest point.
3. Re-render a subset and rebuild it with TRELLIS.2, to get the real artefacts: holes, welds and noise.

T1 then learns to find a sword inside a statue, which is exactly the warrior's failure.

**T2 design: the motion model.** A skeleton-agnostic flow-matching transformer in UniMate's style, with graph-aware
attention and a spectral position embedding from the joint graph. It is conditioned on:

- the text;
- the named skeleton: name embeddings, rest offsets and graph distances;
- the Behaviour Sheet: which joints carry rigid props, and the part masses;
- optionally, the compiler's phases and contacts.

It outputs a root trajectory, joint rotations and contact labels. Size it to the data, not to the GPU. UniMate is
8 blocks × 512 wide, a few tens of millions of parameters, trained on 13 K sequences. Grow only as the data grows.

After supervised training, fine-tune on rewards, GRPO-style: F3, T3 and the Judge's semantic verdict.
[SkelGen4D](https://arxiv.org/abs/2607.08246) uses such a Motion-GRPO step. This is where the 9B's judgement becomes
a training signal instead of a per-run retry.

**T3 design: the critic.** A small transformer over per-part trajectories and per-frame F3 features. Positives are the
dataset's own clips. Negatives are automatic corruptions of them:

- proximity-weighted props (bending);
- cloth skinned to the legs (tearing);
- foot skate and jitter;
- joint-limit violations;
- crushed amplitude, time reversal and frozen limbs.

[MotionCritic](https://arxiv.org/abs/2407.02272) showed that a learned critic tracks human judgement better than
formula metrics.

**T0 design: generator heads.** AniGen already decodes shape, skeleton and skin from a TRELLIS-style structured
latent. Add decoder heads for part, behaviour and material on that frozen latent, with LoRA only if needed. Train
them on the same assets as T1, rendered to images for conditioning. Do this after T1, because T1's labels and
benchmark are its training data and its yardstick.

**One data pipeline serves every model.** (Design note from 2 December. The executable version, with exact sources, rules and
contracts, is `docs/data-curation-plan.md`.)

1. **Crawl,** keeping a licence row for every asset:
   - [Articulation-XL2.0](https://huggingface.co/datasets/Seed3D/Articulation-XL2.0): 48 K+, CC BY 4.0;
   - [Anymate](https://github.com/yfde/Anymate): about 230 K rigged assets from Objaverse-XL, licensed per asset;
   - TailorRig's Human-Mix: 38 K humanoids with garments (check its terms);
   - [UniML3D](https://huggingface.co/datasets/Linzhan/UniML3D): 13 K motion sequences;
   - Truebones Zoo: licence unclear, so research use only until checked;
   - animated CC0 and CC-BY models from Objaverse-XL, Sketchfab and CC0 creature packs, plus CMU mocap;
   - research-only sets (AMASS, DeformingThings4D), which go only into research weights.

   Take nothing whose terms forbid ML training, such as game rips or services that forbid it.
2. **Convert** in headless Blender to one record per asset: mesh, components, materials, skeleton, weights, clips,
   eight renders, licence and hashes.
3. **Label and caption:** auto-label as above, caption each clip with the 9B from rendered frames, and apply the
   fusion augmentation.
4. **Shard,** holding out whole assets and whole families for the benchmark.

Record the most restrictive training licence in each trained model's qualification record
(`resources/qualifications/`), so lineage and `export_policy` treat it like any third-party model. The PC's Ethernet
negotiated 100 Mbps on 2 December, which allows about 1 TB a day. Start with subsets, and check the link first.

**Where and when training runs.** On the 5090 under WSL2, the Linux stack the geometry workers already use. Run it as
an unattended queue that pauses while the owner games, with hourly checkpoints and Windows sleep disabled. These
estimates are to be measured, not promised:

| Model | Estimated GPU time |
| --- | --- |
| T1 fine-tune | 2–4 days |
| T2 at UniMate scale | 1–2 days per run |
| T3 | hours |
| T0 heads | 2–5 days |

Each trained model ships as a worker, with its weights' hash and licence in lineage. It competes with the untrained
providers on the same benchmark.

**The flywheel, later.** Assets Forge delivers that pass F3, T3 and a person's acceptance become training data. They
are flagged as Forge-made, so evaluation never uses them.

#### How the methods compare

| Method | Solves | Training | Extra cost per asset | Main risk |
| --- | --- | --- | --- | --- |
| E. Generate apart | fused props and garments; gives riggers the pose they expect | none | one image edit and one 3D job per piece | identity drift in the edit |
| F. Take apart | fused meshes from users | none | segmentation and completion | boundary errors, hidden surfaces |
| G. Detect anatomy | joint placement, fingers, unknown families | none | detectors only | stylised anatomy, hidden joints |
| H. Learned motion | actions for any skeleton | H1 none; H2 is T2 | seconds at inference | data licences, style |
| I. Video prior | actions with no data, such as dragon flight; teacher data for T2 | none | one video generation and a fit (offline as teacher) | depth ambiguity, video artefacts |
| J. Physics | cloth, ropes, hair | none | seconds | stability, collisions |
| K. Director | choosing and repairing | none (T2 uses its reward later) | 9B calls | false approvals until calibrated |
| T0. Generator with rig | one-pass shape, skeleton and skin | provider now; heads later | one generation | tied to one generator; no user meshes |
| T1. Anatomy model | parts, behaviour, joints and weights on any mesh, in seconds | yes (fine-tune) | seconds | data coverage of rare families |
| T2. Motion model | motion for any skeleton, conditioned on props and masses; commercial weights | yes | seconds | data volume per family |
| T3. Critic | plausibility the formulas miss | yes | milliseconds | learning the corruptions instead of plausibility |

#### Proof set and order of work

**Proof set.** Five frozen assets:

- the 2 December warrior, with sword and cape: walk, attack;
- a mage, with staff and robe: walk, cast;
- a dragon, with wings and tail: take-off and flight, bite;
- a rat: run, attack;
- the warrior with a hammer (open three fingers), plus a whip variant (strike).

Verify each method once on the cases it applies to. Use the same renders as the 2 December figures, plus the F3
numbers, the critic's score once it exists, and a blind visual label.

**The fused-statue benchmark: exact ground truth, no labelling.** Blind labels are subjective, and F3's thresholds are
not calibrated yet. The benchmark fixes both:

1. Take held-out, professionally rigged and animated CC0 or CC-BY assets: humanoids with swords, shields, capes and
   hair; dragons; quadrupeds; one mechanical object.
2. Fuse each one into a single watertight statue, with the same fusion augmentation T1 trains on.
3. Run every anatomy and joint provider on the statue: E (from a render), F, G, T0 and T1.
4. Compare with the original asset:
   - part IoU and behaviour accuracy;
   - joint position error;
   - skin-weight error on matched surface points;
   - most important: drive the recovered rig with the asset's **own** clip, and measure surface error and F3 against
     the ground-truth animated mesh.

The original clips also calibrate F3. Their values are the "good" band, and T3's corruptions of them are the "bad"
band.

The benchmark and the five-asset proof set are the only comparisons this plan needs. Together they serve one named
decision: which provider becomes the default at each step (anatomy, joints, motion), for each family.

**Phase 1: make the warrior look right, and start the data.**

- F1, F3, J's spring chains and cloth, and E for the warrior, with the existing donor clips on the A-pose body.
- AniGen (T0) on the same concept, as the one-pass comparison.
- In parallel, on the CPU and the network: the crawler, the Blender converter, auto-labels and the first
  fused-statue benchmark. Training needs that lead time.

*Exit:*

- the sword's rigidity residual and socket drift stay at noise level in every frame;
- the cape stays pinned, with no body penetration beyond tolerance;
- a blind label reads the walk as a walk and the attack as an attack;
- the benchmark runs on at least twenty held-out assets.

**Phase 2: any family, and the first trained model.**

- F; G (hands, plus the curve skeleton and the Labeller); H1 (UniMate, AnyTop, HY-Motion); I for the dragon; and K's
  first operations.
- Train T1 and score it on the benchmark against E, F, G and T0.

*Exit:*

- the dragon's take-off and the rat's attack pass F3 and a blind label;
- "open three fingers" moves exactly the named fingers and reports what happens to the grip;
- T1 matches or beats F and G on the benchmark, at a fraction of their time.

**Phase 3: train motion and the critic.** T3 and T2, then T2's reward fine-tune, with I generating teacher clips for
thin families. Qualify [humanoid walk and idle](../training-log.md#first-usable-t2-milestone-humanoid-walk-and-idle) before expanding
T2 to more actions and rigs. T0's heads come last. Training runs unattended on the 5090 while the owner is not using it.

*Exit:*

- on held-out clips, T3 agrees with blind labels and with the benchmark's ground truth better than F3 alone;
- T2 beats H1 on held-out families, with weights whose lineage allows commercial release.

**Phase 4: Studio.** Wire E–K and the trained models into D2–D7 behind the autonomy gates, as *Prepare asset →
Parts and materials → Find joints → Choose motion → Check movement → Export*. The Behaviour Sheet is an editable
table.

**Retired or reframed.**

- **A (UniRig):** one joint and weight provider inside G.
- **B (PartCrafter):** dropped for now; blocked on quality.
- **C's bounded search:** stays as the solver for mechanical objects and for F3-constrained clean-up of H and I output.
- **D:** replaced by I.
- **The donor clips:** remain the humanoid library.

**Second review, 2 December: what changed, and why.**

1. **Training is a method, not a non-goal.** The old non-goal was kept too broad. Only pretraining a generator from
   scratch is ruled out, and that is for compute reasons. T0–T3 are planned providers.
2. **Ground truth was missing.** The first version leaned on blind labels and uncalibrated F3 thresholds. The
   fused-statue benchmark gives exact errors and calibrates F3 from real clips.
3. **Too much spatial work sat on the 9B,** whose grounding failed on 2 December. T1 takes over parts, types and joint
   names. The 9B keeps word mapping and semantic judgement.
4. **The motion model's size was wrong.** 50–300 M parameters on about 13 K sequences would overfit. T2 starts at
   UniMate scale and grows with the data.
5. **I was misplaced as a per-run method.** It is slow and ambiguous per run, but valuable as an offline teacher for
   T2's thin families.
6. **Gaps that were missing:**
   - paint for surfaces revealed by separation or completion;
   - a deformation proxy for meshes with thin bridges;
   - E's time against the 3-minute target;
   - AniGen as an available one-pass comparison;
   - the licence path from non-commercial checkpoints to our own commercial weights.
7. **Order.** Data preparation starts in Phase 1, because training needs the lead time. T1 is trained before T2,
   because anatomy, not motion, is what broke the warrior.

#### Implementation status, 3 December

The owner asked for everything to be implemented, then to stop using the GPU. All code below runs on the CPU except
the model training and the GPU-sized providers, which are built but were not run beyond smoke tests. Local data is in
`t2mf-native/any-motion-20261202/` (renders, GLBs, reports) and `t2mf-native/data/` (downloads, licences recorded in
each `FORGE_SOURCE.json`).

**Built, in `src/text2model_forge/articulation/`:**

| Plan item | Module | What it does |
| --- | --- | --- |
| F1 Behaviour Sheet | `behaviour.py`, `contracts.py` | Nine typed behaviours with bounded properties and material presets. `Part.behaviour` replaces free-form part kinds. Geometry confirms a part or marks it unknown, checking cloth thinness, rod slenderness, a rigid part's single piece, the grip on the hand's surface and the pin on the body's surface. |
| F2 Named skeletons | `skeletons.py`, `blend_import.py` | Templates at L1–L3 for humanoid, quadruped, dragon, bird, serpent, arthropod and mechanical. Rig-name normalisation covers Mixamo, Unreal, Rigify, Unity, CMU and joint-named rigs. `required_level` reads the request's words. `finger_support` counts separable fingers. |
| F3 Temporal metrics | `metrics.py`, `predicates.py`, `capsules.py` | Every signal in the F3 table, per frame and per part, with thresholds that stay hypotheses until `calibrate` fits them. Action predicates: gait, flight, strike, reach, fingers, jaw, fall, moves, still, loop. |
| F4 9B roles | `roles.py` | Motion compiler (the 9B classifies; code writes predicates on real joint IDs), Typer, Labeller, Judge and Director, all with strict schemas and rule fallbacks. |
| J Physics | `physics.py`, `bake.py`, `export.py` | Small-step XPBD cloth and rods with edge-coloured Gauss–Seidel, long-range tethers, skin-following pins and rest-aware capsule collision. Spring chains and jiggle. Cloth is baked to bones for any engine. |
| K Director | `director.py`, `ik.py` | Fifteen typed operations, keep-best, escalation after two ineffective edits, and hard checks the proposer cannot reach. IK covers hinge-limited foot planting, two-bone reach and finger curls. |
| G Detect anatomy | `joint_fit.py`, `detection.py`, `voxel_binding.py` | Joint centring with consensus global-offset correction. DLT+RANSAC triangulation with whole-body and hand keypoint maps. A Reeb-graph curve skeleton with component bridging. Geodesic voxel binding (Dionne & de Lasa 2013). |
| F Take apart | `segmentation.py` | Multi-view mask voting with visibility, then Potts smoothing over face adjacency. |
| E Generate apart | `assembly.py` | Qwen-Image-Edit-2511 requests for an A-pose body, isolated props and flat garments. Procedural cloth panels, prop placement on sockets, grip closing and part merging. |
| I Video prior | `video_fit.py` | Levenberg–Marquardt fit of rig rotations to 2D tracks from one or more views, with temporal and rest priors. |
| Retargeting | `retarget.py` | Semantic, rest-pose-aligned retargeting (T-pose to A-pose is exact). |
| Runner and CLI | `typed_run.py`, `cli.py` | A config-driven typed run: baseline, typed and director variants, metrics, renders and figures. `forge-amms typed-run`, `voxel-weights`, `centre-joints`, `retarget`, `compile`. |

**Built, in `src/text2model_forge/learn/` and `resources/`:** a source registry with the most-restrictive licence for
any weights (`sources.py`). UniML3D and Articulation-XL2.0 readers, with a data-only unpickler for downloaded pickles
(`records.py`, `anatomy_data.py`). Behaviour auto-labels from animation (`autolabel.py`). T3 corruptions
(`corruptions.py`). The fused-statue benchmark (`benchmark.py`, `statue.py`, `adapters/articulation_fuse.py`). The
T1/T2/T3 PyTorch models and trainer, with token-budget batching and a free-GPU-memory guard
(`resources/training/forge_motion`). Blender adapters for rig export, import and GLB export with a reimport check
(`articulation_blend_export.py`, `articulation_export_glb.py`, `articulation_render_frames.py`). Provider adapters
for UniMate, HY-Motion and AniGen.

**Measured on the frozen warrior (2–3 December, CPU):**

- **Rig defect found.** The 1 December rig sat about 0.09–0.12 body heights in front of the body: its joints were
  placed in the bounding box, which the sword and cape widen. Joint centring brought 17 of 21 bones inside the
  volume. It is the cause behind much of the earlier deformation.
- **Sword and cape.** Typed binding keeps the sword exactly rigid in every frame of every clip: rigidity residual
  0, socket drift 0. The untyped rig gave 0.17–0.33. On the walk, cape stretch outside the cloth band fell from 21%
  to 0.2%, against the 2 December rig with untyped weights. Figures:
  `any-motion-20261202/phase1-figures/{walk_left,attack_back,attack_front}.png`.
- **F3 scores** (lower is better). Each row reads 2 December rig → typed → typed with the director:

  | Clip | 2 December rig | Typed | Typed with director |
  | --- | ---: | ---: | ---: |
  | Walk | 192 | 12.9 | 3.6 |
  | Attack | 306 | 36.9 | 26.1 |

  The donor clips' own defects remain: foot skate, joint-limit excess, and a missing wind-up in the attack.
- **UniMate on our rig.** A text-generated attack scored 3.5 (2.9 after the director) and satisfied the strike
  predicate; the donor attack did not. The UniMate walk satisfied the gait predicate; the donor walk did not. Both
  ran on the CPU, and our conversion matches UniMate's own FK to 9e-16. Research lineage only (CC BY-NC
  checkpoint).
- **Exports.** Walk, attack, idle and death export as GLBs with 33 bones (21 body and 12 baked cape bones). Each
  reimports within 0.09% of height. Files: `any-motion-20261202/glb/`.
- **Fused-statue benchmark.** On the welded warrior statue, both untyped rigs recall neither the sword nor the cape
  (recall 0, part IoU 0.33). Proximity weights give a motion error of 0.020 heights against the typed truth, and
  voxel weights 0.016.

**Not run (no GPU, by the owner's instruction on 3 December):**

- T1, T2 and T3 training. Only a 300-step T2 smoke test ran. It took 130 minutes beside the Strata server, which held
  29 GB; the trainer now waits for free memory instead.
- HY-Motion generation (about 26 GB). The SMPL-H conversion matches SMPL FK to 1e-16.
- AniGen. Its weights (about 22 GB) are not downloaded, and its setup script is written but not run.
- Image edits for E, video generation and tracking for I, and the 2D segmenters for F.

**Earlier proof-of-concept runs are retired** (owner, 5 December). The 3 December T1, T2 and T3 runs and the caches and candidate sets they used are not starting points, baselines or evidence, and nothing derived from them ships. Training restarts from rights-checked datasets: D1.1 onward (`docs/data-curation-plan.md`).

The warrior's sword mask was found to cover only the blade, so the guard and grip bent at the hand. The whole
sword is now rigid (`any-motion-20261202/sword_full_mask.py`), and every clip shows zero rigidity residual.

#### Characters from words: archetypes, held items and new body plans (7 December)

**The goal.** The owner describes a character in words, for example "an ice ogre with a club", "a female elf
archer", "a djinn" or "a kaiju". Forge builds the asset and then animates it, and the motion fits the character:

- an ogre lumbers;
- an elf moves lightly;
- a knight walks with the sword held and the shield up;
- a djinn floats;
- a kaiju stomps and swings its tail.

A word the motion data never used, such as "yeti" or "minotaur", should still give a sensible motion, because the
language model knows what a yeti is. This section adds that to the work above. It changes no milestone's order. The
data side is `docs/data-curation-plan.md` section 11B (D7).

**What exists and what is missing.** T2 v2 already conditions on text, the named skeleton and a family token. The
data teaches it families and actions, but not characters:

- every humanoid caption says "A person";
- nothing records what a hand holds;
- every body is a human mocap body or one of 22 Forge fixtures.

So today "an ogre walks" and "an elf walks" give the same motion on the same skeleton.

**Three layers.**

1. **The Character Card says what the character is.** Before any stage runs, the 9B turns the brief (or a reference
   image) into a typed card:
   - the body plan: a family (humanoid, kaiju, floating humanoid, quadruped and so on), with legs, arms, tail and
     wings counted;
   - size: standing height in metres, and build (slight, average, heavy, hulking);
   - how it gets around: walks, hovers, flies, swims or slithers;
   - movement qualities from a fixed list: heavy or light, slow or quick, smooth or jerky, upright or hunched, wide
     or narrow stance, swagger, stiff (a construct), shambling (undead), graceful;
   - held and worn items, each with its hand or socket, its grip (one hand, two hands, on the shoulder, at the hip),
     and a rough length and mass;
   - looks that do not change motion (ice, fire, colours), listed so that nothing downstream acts on them;
   - a canonical motion caption in the training vocabulary (below, "Text the model has never seen").

   The card extends F1's Behaviour Sheet; it is not a new contract. It feeds:
   - the concept and mesh prompts (D0–D2);
   - the skeleton the rig stage must find (T1 and F2);
   - the motion request.

   At the end the 9B judges every card field as a requirement, from measured numbers and chosen frames: the sword
   stays in the right hand and rigid in every frame, and the ogre's measured gait is heavy. A failure changes an
   input (seed, guidance, the canonical caption, the grip, the retime), as for every other requirement.

2. **The motion model learns characters** (T2 training data, the main work here).
   - **Persona captions.** Each training row keeps its plain caption ("A person walks heavily forward.") and gains
     persona captions ("An ogre lumbers forward."). A persona comes from an archetype lexicon and is given only to
     rows whose measured movement qualities fit it. The lexicon covers about 80 archetypes, each with its allowed
     qualities and builds.
     - D2.1 already holds 4,921 100STYLE rows over 100 styles, 40–60 each.
     - The styles map to archetypes:
       - Heavyset, BigSteps and BeatChest: ogre, troll, giant, brute;
       - Dinosaur: lizardfolk, kaiju-like;
       - Zombie, DragLeftLeg and LimpLeft: zombie, ghoul;
       - Old and WalkingStick: old wizard, elder;
       - Proud and March: king, soldier;
       - Robot and Stiff: golem, robot;
       - FairySteps, Tiptoe and GracefulArms: fairy, elf, sprite;
       - Crouched and OnToesCrouched: goblin, thief.
   - **Bodies.** Each row is retargeted onto bodies that fit its persona, from a body bank:
     - parametric proportions: an ogre is wide, long-armed and short-necked, an elf tall and slender, a dwarf or a
       goblin short-legged;
     - Mesh2Motion's 29 human variants, including female, monster and zombie bodies.

     The retargeter and the per-copy gate (travel, ankle height, slide) already exist from M1's Forge copies.
   - **Held items.** Each held item becomes a prop token in T2 v2's Behaviour Sheet tokens: socket joint, category,
     length, mass, and one hand or two.
     - Rows that hold something carry their tokens.
     - Prop dropout (tokens removed, caption kept) also teaches the text route.
     - At run time T1 or the sheet supplies the tokens, so the motion follows what the asset really holds, even
       when the brief did not mention it.
   - **Size and weight.** Giants take longer in seconds. At equal Froude number, stride rate scales with
     1/√height:
     - a 3 m ogre steps 0.76 times as often as a 1.75 m person;
     - a 50 m kaiju steps 0.19 times as often.

     First, `forge_motion.deliver` retimes the clip from the card's height. The model learns size itself only if
     the exam shows that retiming is not enough.
   - **Animation style.** Game animation is keyframed, snappy and exaggerated; mocap is realistic. A source-style
     token (mocap, keyframed, synthetic) keeps the model from averaging the two, and the card can ask for either.

3. **New body plans.** Each is a family with a template, a rig generator, a taxonomy row and reference motion, as
   marine was built in D6 v3.
   - **Kaiju** (approved 7 December): a two-legged body with a heavy tail, covering kaiju, lizardfolk, dragonborn and
     raptor-like monsters.
     - Mesh2Motion's CC0 kaiju has 10 clips: walk (in place and with root motion), idle, roar, attack, tail attack,
       hit, death, swim and a rest pose.
     - 100STYLE's Dinosaur and Heavyset walks are retargeted onto kaiju rigs, with the tail driven by method J's
       spring chain.
     - The anatomy rule: two legs and a tail of three or more joints make a kaiju, not a humanoid.
   - **Floating humanoid** (djinn, genie, ghost, wraith, lich): a humanoid upper body with no legs, or with a smoke
     tail.
     - Sources: Mesh2Motion's levitate and spell clips, and humanoid upper-body motion with the legs removed.
     - The root hovers, and the tail is a spring chain.
   - **Later, composites:** centaur (quadruped body, humanoid torso), naga (serpent body, humanoid torso), harpy
     (humanoid with wings), four arms. These graft two families' motion with the gait phase coupled. They come after
     the single families pass.

**Data found today: Mesh2Motion's human library.** The local copy is `t2mf-native/data/mesh2motion` (assets CC0;
the app's README and `LICENSE-CC0.MD`). It holds:

- 250 humanoid clips: 85 combat, 24 ranged, 24 idles, 55 locomotion, 11 reactions, 9 zombie; 87 come from
  Quaternius;
- the held items they use: sword, shield, bow, staff, spear, polearm, dagger, dual wield, two-handed swings, pistol,
  rifle, torch and lantern;
- character clips: `walk-large`, `walk-female`, `run-female`, `walk-stealth`, `drunk-walk`, levitate and spell
  clips;
- 29 body variants;
- a props library: 13 categories, each prop with its size;
- KayKit and Quaternius CC0 character packs (knight, barbarian, mage, rogue, skeletons, imp).

This fills 8A's emptiest humanoid cells (weapon attacks, block, hit reactions, deaths), which the plan had left to
our own capture. It is keyframed game animation at 24 fps, so it enters with the source-style token and is never
mixed in unmarked. It also feeds T1's D4: separate props on rigged bodies are exactly the input of the fused-prop
augmentation.

**Text the model has never seen.** Two routes, and both are built.

- **The 9B rewrites the brief,** which works from the first day. The card carries a canonical motion caption in the
  training vocabulary. For example, "a djinn drifts toward the door" becomes "A floating humanoid drifts forward,
  arms crossed." T2 gets both the user's words and the canonical caption, and the 9B's world knowledge answers
  "what is a djinn".
- **The model generalises** from persona captions. M4 adds an ablation: CLIP ViT-B/32 token states (current)
  against a stronger, permissively licensed text encoder. The archetype exam picks the winner.

**Movement qualities, measured.** One code module (`learn/motion_qualities.py`) measures every clip:

- cadence, also in Froude-normalised time;
- stride length and speed in h;
- vertical bob, and foot-strike impact (vertical deceleration at contact);
- stance width, trunk lean and posture height;
- arm-swing amplitude;
- smoothness (jerk).

The same numbers gate persona captions, fill the card's checks, score the exam and go to the 9B judge. The lexicon
gives each archetype's ranges in these units, measured from the data rather than guessed.

**The archetype exam** (added to D5 and frozen). It measures wherever it can, rather than judging by eye.

| Check | What | Pass |
| --- | --- | --- |
| Held-out words | 30 archetypes in no training caption (cyclops, yeti, minotaur, nymph, ghoul, mummy, paladin and others), each with a quality range from the lexicon | ≥ 70% inside the range on 2 of 3 seeds |
| Contrast pairs | ogre against elf, zombie against knight, giant against goblin | the measured quality moves the right way in ≥ 90% of pairs |
| Invariance pairs | ice ogre against fire ogre, red dragon against blue dragon | qualities within the seed-to-seed spread |
| Held items | the prop in its hand and rigid in every frame; blade through the body; two-handed grips | 100%; ≤ 2% of frames; both hands on |
| New families | each family's ruled actions on the template rigs | as M4's exam |
| Owner board | 40 open character prompts, end to end (asset, rig, motion) | ≥ 80% named right from the GIFs |

**Phases.**

| Phase | Work | Runs on | Time (estimate) | Gate |
| --- | --- | --- | --- | --- |
| C1 | Kaiju family in D6 v3. Mesh2Motion human library converted (D7) with its props labelled. `motion_qualities`. Lexicon v1, measured on 100STYLE and Mesh2Motion. Body bank. | CPU, now | 2–3 days | verify passes; kaiju board; lexicon page; reviewer pass |
| C2 | Persona captions on D2.1 and D7. Held-item locomotion synthesis (11B). Floating humanoid family. Character Card schema, and the 9B card writer with its canonical caption. | CPU; the 9B needs the owner's GPU go | about 3 days | card writer gets 50 briefs' fields right ≥ 90% (owner checks 20) |
| C3 | T2 v2 with prop tokens, persona captions and the new families. Archetype exam. Text-encoder ablation. Froude retime at delivery. | GPU, after the owner's go | 1–2 GPU days | the archetype exam, with M4's gate |
| C4 | End to end on an exam cast: KayKit knight, barbarian, mage and rogue; Mesh2Motion kaiju and T-rex; Quaternius imp; plus 40 open prompts. The 9B judges every card field. Then composites. | GPU | about 2 days | the owner's board: ≥ 80% named right |

C1 and C2 run on the CPU now, beside the Afterimage campaign. C3 is M4 with these additions; M4 waits for the
owner's boards in any case.

**C1 and C2 progress (7 December, evening).** Everything below is built, tested and run on the CPU. Nothing used the
GPU.

| Piece | State | Where |
| --- | --- | --- |
| Kaiju family | 480 D6 v3 rows, eight actions; verify passes; board built; `ready_for_owner_review` | `d6-v3/kaiju`, `d6-v3/REVIEWER.md` |
| Anatomy rule for kaiju | two legs and a tail at least 0.7 of the height; relabels 16 D2.1 rows (5 raptor-like rigs) at D2.1's next window run | `learn/curation/anatomy.py` |
| Floating humanoid family | template (humanoid above the hips, a 6-joint smoke tail below), rig, taxonomy, anatomy rule (no legs, two arms, a head), 289 rows; idle, drift, cast, gesture, shriek | `d7-characters/floating` |
| D7.1 human library | 250 clips exported; 82 recipes with held items, lead-in idles, verbs, personas and allowed bodies; 2,747 rows on 39 rigs (13 bodies), 154 of them layered held-item walks; verify passes | `learn/synth/v3.py` (`HUMAN_RECIPES`), `d7-characters/human` |
| D7.2 movement qualities | 14 qualities per clip; signs measured per 100STYLE style against its neutral style (96 styles); a style's own windows fit its signs 60–100% of the time, neutral windows 10–45% | `learn/motion_qualities.py`, `learn/curation/archetypes.py`, `resources/registry/archetype_signs.json` |
| Archetype lexicon | 17 archetypes with words, gendered words kept apart, held-out exam words, verbs, bodies and seeds | `resources/registry/archetypes.json` |
| D7.3 body bank | ogre, troll, orc, dwarf, goblin and elf presets beside the earlier ones; 13 bodies, each with a build and, for a woman's body, its sex | `learn/synth/rigs.py` |
| D7.4 persona captions | D2.1: 933 100STYLE rows ("An old man shuffles forward." only where the window measures as its style); human set: 501 rows, given by the rig's body; floating: every row | the D2.1 window profile, `v3.persona_captions` |
| D7.8 contract | held items, source style, body, persona captions; the verifier refuses held-out words in any caption and malformed fields | `profile_d21.character_errors` |
| Training data path | persona captions replace the caption half the time in training (0 for the ablation); held items become prop tokens, hidden 30% of the time; the source style travels with each clip | `forge_motion/data.py`, `manifest.py` |
| T2 v2 prop tokens | each held item's kind and hand are summed into the conditioning (index 0 adds nothing); `generate(..., props=)` | `forge_motion/model.py`, `families.py`, `train.py` |
| Size retime | `deliver_clip(..., height_m=)` plays a giant slower by the square root of its height | `forge_motion/deliver.py` |
| D7.5 held-item locomotion | layering (arms from the item's idle, torso steadied); seven recipes; validated against four native clips | `v3.layer_hold`, `d7-characters/layering/` |
| Character Card | typed card, the 9B's prompt (lexicon included, so an unknown creature takes the nearest archetype), a strict parser, a keyword fallback, the motion request and the measured checks for the judge | `character_card.py` |
| Archetype exam | 20 held-out words, 8 contrast pairs, 5 look-only pairs, 3 two-handed grips, with their scoring | `forge_motion/exam_archetypes.py` |

**Builder pass, 8 December** (data plan 11C): procedural turn, flinch and death fills for the creature families (780
clips) and a lizard and crocodile set from the iguana (240); 32 T1 anatomy records; a combined coverage page; M4's
ablation options and the character exam in the exam page; the Character Card at Studio's D0. All awaiting the
reviewer.

**Reviewer pass, 8 December** (data plan 11D). Every set below is `ready_for_owner_review`; the boards are listed on
`t2mf-native/train/REVIEW.html`.
- **Fills and lizard set: 815 rows.** Legged turns walk their turn. The spider and lizard turns are dropped. Weak
  flinches and long arcs are refused by two new exam rules, `creature-turn-v1` and `hit-v1`, measured on hand-made
  clips.
- **D6 v3 quadruped turn: rebuilt.** The horse turn clips leave the turning to the game engine, so they never rotated.
- **D7 human and floating: regenerated without benchmark rig 2's clips.** 42 of Mesh2Motion's human clips are those
  performances, and rule 1.3 keeps them for evaluation. Verify now refuses a row made from one. See the D7 note for
  the new counts.
- **T1 Source C: 32 records accepted,** and the 9 refusals stand.
- **Designed for the builder:** winged humanoid, digitigrade humanoid, blob, tentacled; the kaiju's 100STYLE mapping.

**Characters by style lookup (11 December).** `forge_motion.characters`: the prompt's character word (the lexicon's
words, gendered words and held-out words; the longest wins) gives the archetype; walks and idles come from its 100STYLE
seed styles (`learn.synth.style_library`, moved out of the persona-style build), other actions from Mesh2Motion recipes
it is a persona of; each clip is accepted by the generator, aligned and planted as delivered, and must pass the
action's rule and, for a walk, differ from a plain walk on the same rig the archetype's way. `animate` tries it first
for a humanoid prompt that names a character. On the character exam's plain body (`m4-queue/poc_characters.py`):
unseen words 50-67% (the model: 31%; the bar 70%), character pairs 2-3 of 7 by the exam's rule (the model: 25%; the bar
90%). Pictures: the zombie holds its arms out and shambles, the knight marches, the goblin crouches, the ogre holds its
arms out, the elf steps lightly, the plain person walks; they read as six different characters. The pair rule (the
first character's signs against the second's, two thirds of 8-11 qualities) is blunt for two styled walks; it is
reported as it stands.

**The command (11 December).** `python -m forge_motion.make_motion --rig RIG --prompt "..." --out OUT [--run RUN]
[--glb]`: a frozen exam rig, a spec JSON or a Blender file; the action read from the sentence (keywords, "in place", a
character's own verb such as "lumbers"); every clip through `animate`. Live with run 9 on the GPU, 2-10 s each: "An
ogre walks forward." on the warrior (character, big steps), "The warrior swings a sword." (character, strike, textured
GLB exported and reimported cleanly), "A person walks forward." on the mannequin (model, path aligned; one leg kicks
far back in the last frames: it passes the rule, its quality is marginal), "A person walks in place." on forge-l1-01
(library), "A dragon dives through the air." (model, nose down), "A cyclops lumbers forward." (the ogre's walk).

**D7 in the Studio (11 December).** `[stages.D7] motion_source = "checked"` (base.toml, the default): the D7 chain first
runs `forge_motion.studio_motion`, which reads the D5 rig from its Blender file (`reference.export_blend`,
`deform_only`, `load_export`) and hands idle, walk, attack and death over through `animate` (the character the spec
names, the trained model when `motion_model_run` is set and `[workers.motion]` names the motion environment, then the
library); `retarget_humanoid_motion.py --checked-clips` bakes them onto the same armature; everything after the four
actions (grip, equipment, renders, review, surface, sprites, Unity) is unchanged. `"donor"` keeps the old retarget. The
hand-over never mirrors (`make_variant(allow_mirror=False)`; the random draw is kept, so data builds do not change),
and `animate(accept=...)` takes the asset's own check: the attack must swing in the weapon's hand, measured against the
chest. Live (`train/m4-queue/live-d7`): the Mesh2Motion human, remeshed and posed as D3 hands a character over, rigged
by the app's own `blender.propose_short_biped_rig`; the checked worker gave the warrior's idle, walk and strike and the
library's death; the bake ran in Blender and its renders show the skinned body standing, walking, striking and falling.
The chain then stopped at the existing weapon-grip step in both modes ("no geometry past the weapon hand bone": the
rigger runs the hand bone to the fingertips), a limit of the grip step on this body, not of the motion. First caught
live: a mirrored variant put the sword in the left hand (fixed as above).

The grip step then gained a fallback (`socket_grip_v1`): with no finger branches past the hand bone it attaches the
weapon to a grip socket on the hand bone, blade forward and a little up in the rest pose, fingers not curled, and says
so; the equipment binding gate still checks the weapon follows the socket in every action. With it the live D7 chain
completes in checked mode (exit 0): checked clips, Blender bake (hand positions equal the clip's to the millimetre),
weapon, key-pose boards, and the Qwen mediator ("uncertain": idle, walk and strike acceptable; the library death's
mesh compression flagged; digit wrapping cannot be judged). Visual: the strike swings from behind the body across it;
the sword sits a little past the visible hand on this body, where the rigger's hand bone overshoots the fingertips.
Fixed on the way: the checked report's licence (100STYLE CC BY 4.0, Mesh2Motion CC0, model output) and per-clip
provenance, and the review's source-weapon field.

The run then went on through texture (SDXL surface master, Qwen "ready_for_final_render") and sprite render, and
stopped at sprite packaging: two walk directions under the luminance gate (26.95 and 27.89 < 28). The pictures gave two
causes, neither the gate's. (1) The checked walk kept its travel, so the camera framed the whole path and the body came
out small and off-centre; the donor clips the sprites were built on are in place. `studio_motion` now hands the idle
and the walk over as loops (`deliver.best_loop`), the walk in place (`deliver.in_place`) with its ground speed recorded
(`ground_speed_m_s`, for the game to move the sprite), and checks each loop, played twice, by the rule of what it is
now (`walk_in_place` for the walk); a loop that fails is not handed over. (2) The sword floated beside the hand
because the hand bone was 30-37 cm outside the mesh. **D4's rig is a fixed template** (`bounded_short_biped_proportions_v1`,
box fractions for the "stylized chunky heroic figure in a neutral A-pose" the D1 prompt asks for): on a realistic
human its shoulders sit at 0.70 of the height instead of 0.79 and its wrists at hip height, so the hand and wrist
bones got no skin at all. For the live run the arms were fitted through D4's own bounded correction channel
(`landmark_adjustments`, |value| <= 0.20 of the box; measured from the mesh by `live-d7/fit_arm_adjustments.py`):
every arm joint then lies within 2 cm of the surface and the hand and wrist carry skin. Open, for realistic bodies
(elves, tall humans): D4 should measure the arms from the mesh rather than the box, with held equipment kept out of
the measurement (an arm's farthest vertex can be a sword tip), or ask the 9B for the same correction it can already
make. Also note: the adjustment bound is checked in Blender's float32, so 0.20 itself is refused (use 0.199).

With both, the live chain (`live-d7/chain5`) runs through every stage up to Unity: checked clips (the walk a 1.5 s
in-place loop at 0.55 m/s that passes `walk_in_place`, the idle a 2.9 s loop), Blender bake with the sword in the right
fist in every key pose, SDXL surface (Qwen "uncertain": 2.35% of the body's vertices got no paint), sprite render and
packaging (every direction passes; the walk's darkest frame 30.9, was 26.95) and the Qwen sprite review
("ready_for_unity_candidate"); the Unity smoke bundle is built. Unity's batch check stops on the editor's licence
("No valid Unity Editor license found"): the owner activates Unity once in Unity Hub, then the chain is rerun or the
bundle's result is handed back (`--unity-result`). Visual: the strike reads in one of the ten sprite frames (the
clip's lead-in and recovery fill the rest); the library death falls backwards with its legs thrown up, and Qwen flags
its mesh strain (edge ratio 6.6).

Order: 2 and 3 are caption and recipe changes; 1 and 4 regenerate D6 cells; 5 is a reader change with its own test;
they go into run 9 together with run 8's outcome. Each is proven on frozen inputs first, as above.

The persona set is data plan 11E, "Persona styles": 1,258 clips, board passed (2 rejected), `ready_for_training`,
in M4's recipe. Queued (`train/m4-queue/next_run8.py`): run 7 re-scored with the
corrected exam, then run 8 = run 7's recipe with the persona set and the regenerated kaiju styles, once both are
`ready_for_training`.

**Ready (9 December, evening).** The boards are decided (data plan 11E, "Board review") and every source is
`ready_for_training`. The selection `train/releases/t2-any` is built and checked from 20 datasets (the intake and the
kaiju's 100STYLE walking styles joined): 18,992 train, 3,277 val and 3,033 test windows. M4 waits only for the owner's GPU go. The owner chose keyframed motion as the default style for game
characters, and UAL1 stays benchmark-only.

| Run | Command | What it answers |
| --- | --- | --- |
| 1. base | `go t2-any --release` | M4's gate |
| 2. sampling | `go t2-any --release --balanced-sampling` | Do performance weights (1/sqrt(n), data plan 11E) help the thin cells? The better of 1 and 2 is the recipe for the rest. |
| 3. without D6 | add `--skip-datasets d6-v3` (the fills too) | M4's rule that D6 must win on its target cells (≥ 60% blind) and lose nowhere |
| 4. no personas | add `--no-personas` | Do persona captions help the archetype exam? |
| 5. no props | add `--no-props` (masks training, validation and sampling) | Do prop inputs improve held items? |
| 6. paired props | add `--paired-props` | Does an item-and-hand token fix swapped hands (sword left, shield right)? |

- **Gates:** M4's row in the roadmap. Add the archetype exam: held-out words ≥ 70% inside their range on 2 of 3
  sampling seeds, contrast pairs ≥ 90%, held items 100%. Add `creature-turn-v1` and `hit-v1` for the creature
  families' turns and hits.
- **Order:** 1 and 2, then 3 (the gate needs it), then 4 to 6. The 120M run follows only if 31M passes.
- **GPU:** about 6 hours for the six runs after the performance pass (measured step; about 18 hours before).
  - Before each run, check the GPU: WSL (Afterimage) idle, and Strata's 29 GB released.
  - Every run is capped at 400 W through `for fun/gpu-safety`.
- **Data first.** `go t2-any --release` is one command (`--skip-datasets` works with it). It builds the release selection of the
  chosen datasets itself, into `train/releases/`, from [data plan 11E](../data-curation-plan.md#11e-release-corpus-and-contact-data-9-december),
  and rebuilds it when a source changes. There is no second approval: it refuses while any source board is not
  `ready_for_training`, so the owner's board decisions are the only gate. It keeps the native rigs for the first release comparison
  (to keep fixture copies out of the rig holdout) and records the selection, audit and build settings in the cache.
- Release checkpoints use the D5 family rules on the frozen rigs and on one native window per family, action and
  holdout type. The report records checks by seed and sends unruled cases to visual review. The training checkpoints
  use the first seed to limit the cost of the comparison, and the best checkpoint uses all requested seeds. A CPU
  replay scored 169 native references and ten saved outputs on the frozen rigs. Of the 169 native captions, 155
  match training captions exactly, so the approved open prompts remain necessary for testing new instructions.
**Not yet built.**
- The kaiju's 100STYLE styles: trialled on 9 December (data plan 11E). The retarget runs; the walks need straight 4 s crops,
  the tail needs handling, and the rows need 100STYLE's CC BY rights.
- Winged humanoid, digitigrade legs, blob, tentacled (designed in data plan 11D).
- The card's measured motion checks, until a motion model runs in D7; composites.
- Floating punches came back on 9 December with the pelvis twist damped (`Recipe.damp`).

**Fixes found on the way.** Each has a test that fails without it.
- A floating row had no body id, so the verifier refused all 289 rows.
- A held item the verb already names is not said twice: "slashes with two swords", not "..., holding a sword in the
  right hand and a sword in the left hand".
- A "like ..." phrase follows the direction: "walks forward like a zombie".
- A persona never repeats its own style: "A zombie rises from the ground", not "... like a zombie".
- Gendered words ("queen", "old woman") go only on a body that records the sex. The 100STYLE performer's sex is not
  recorded.

**Women and men.** A female character's motion comes from her body's proportions (the asset) and from sources that
record the performer: Mesh2Motion's `walk-female` and `run-female`, ACCAD's Female1, and 100STYLE's performer. A
caption says "a woman" only where the source records it. No gait rule is invented from gender.

**Owner decisions.**

1. The default animation style for game characters: decided 9 December, keyframed game style; mocap when the brief
   says "realistic".
2. The GPU go for C2's 9B work and for C3, when the Afterimage campaign allows.

#### Props and timed contacts (9 December; parked until after M4)

**Built:**
- `--paired-props` adds a token for each item-and-hand pair. Summed category and hand embeddings gave the same input when
  a sword and shield swapped hands. It is M4 run 6.
- The landing exam measures feet against the world floor (`land-v2`). The rest pose's floor was wrong once the cache moved
  the bind pose, and all 120 saved bird and dragon landings pass on replay.

**Evidence from the paired trial** (`build/forge-motion-pairs-20261209-v1/`):
- Shields on both arms and two staff clips exported to GLB and kept rigid attachments through Blender reimport.
- A staff plant held its tip within 1 mm from frame 45 to 59, then lifted.

**Parked design**, for after M4 shows whether prop tokens help at all. The path from brief to timed motion goes through the
Character Card (intent), the Behaviour Sheet (parts bound to the rig: owner joint, grip, attachment) and the MotionProgram
(phases and timed contacts with their target frame). T2 would get a token per bound item and optional phase inputs, and the
existing IK would solve plants and grips before export. The first trial must pass a reference clip and fail four faults:
- a wrong hand;
- a sliding tip;
- a late release;
- a broken transition.

Only then compare current tokens, per-item tokens and timed contacts on the same rigs and seeds.

### General-purpose joints, deformation and motion: 1 December priority addendum

**Goal.** Preserve the approved asset while producing a useful, editable, anatomically or mechanically appropriate
rig, including fingers where the source geometry supports them. Start with reliable joints and deformation; then
add compatible existing motions, motion editing and a bounded AI-guided improvement loop. Support non-humanoid
creatures and rigid articulated objects as distinct families, without forcing a human skeleton onto them. A single
image can hide joints and fingers; infer only candidates, mark uncertainty, and provide a correction or an explicit
unavailable result rather than claiming to recover invisible detail perfectly.

**Implementation checkpoint, 1 December.** D4 now writes typed joint-proposal evidence and sends its limitations to
the reviewer, including normalized surface-proposal distances, unverified fingers and possible equipment-in-bounds.
These are diagnostic observations, not a qualified joint detector or deformation gate. The biped worker refuses
unsupported deformable anatomy instead of silently applying its skeleton. Motion and sprite review use the configured
reviewer endpoint, and the motion catalog supports action/family search, optional metadata and SHA-256 validation.
Detailed finger placement, compatible non-biped rigging, dual-weapon motion, motion import UI, the repair loop and
the sorceress end-to-end result remain open below; do not describe this checkpoint as their completion.

**Articulation kernel checkpoint.** The first version now has typed joint hierarchy and motion-contact contracts,
CPU forward kinematics for fixed, revolute and prismatic joints, and edge-strain measurements. Blender's rig probes
record those measurements and the retarget adapter scans every integer frame and renders the worst measured frame.
A replay on the saved diagnostic
warrior found 14,605 edges beyond twice their rest length at attack frame 15, matching the independent audit. These
metrics are diagnostic and their acceptance thresholds remain uncalibrated. Joint fitting, region-aware binding,
ball-joint solving, actual motion optimization, nonhuman workers, and a successful end-to-end run remain open.

**Warrior weight-smoothing probe.** A copy of the diagnostic nearest-bone rig was smoothed for 20 iterations and
compared with the original at the same shoulder/elbow pose. Edges stretched beyond twice their rest length increased
from 7,199 to 8,649, while their share of total rest edge length increased from 2.43% to 2.50%. The 99th percentile
of absolute edge-length change fell from 5.20 to 2.21 and compressed faces fell from 20 to 6. Both images still show
large sheets of visibly stretched geometry. Smoothing is not a qualified fix. The two diagnostic checkpoints,
`rig-comparison.json` and `rig-weight-comparison.png` remain in the warrior test workspace. The saved Studio run
remains failed at D4. A region-aware binding or qualified learned rig proposal remains necessary.

**Warrior part and joint fitting probe.** The next controlled replay marked the blade, back panel, hand grip and
shoulder attachment on calibrated front and side renders. The blade and panel share a connected surface with the
torso on the raw and cleaned mesh. With the annotated attachment areas excluded, neither part seed had a mesh path
to the protected torso seed. This local test supports independent ownership for those two region cores. It leaves
the accuracy of the attachment boundaries and other possible bridges open. The binding code expands the seeds up to
the attachment and rejects a region that reaches protected body. It holds the resulting 2,740 blade vertices to the
hand and 3,798 back-panel vertices to the chest while blending the remaining weights along mesh edges. A second
variant also refits the skeleton using manually marked joint centers. All variants use the same source mesh and
linear skinning. The relinked diagnostic matched the saved rest coordinates within `1e-7` mesh units.

| Test | Original fallback | Region binding, same joints | Refitted joints and region binding |
| --- | ---: | ---: | ---: |
| Shoulder and elbow | 2.430% | 2.226% | 1.225% |
| Hip and knee | 0.719% | 0.386% | 0.067% |
| Idle, worst frame | 0.584% | — | 0.003% |
| Walk, worst frame | 2.257% | — | 0.345% |
| Attack, worst frame | 5.077% | — | 2.863% |
| Fall, worst frame | 4.773% | — | 1.927% |

Values are the share of measured rest edge length stretched beyond twice rest length in the worst evaluated frame.
At attack frame 15 no edge wholly inside either locked region doubled, and each region's maximum edge ratio was
below `1.00005`. Grip and torso transitions still distort in the motion preview. This is a one-mesh diagnostic using
manual marks, provisional joint locations, and the existing donor. It omits the production grip check. The combined
variant changed the initial body weights as well as joint positions, so the improvement cannot be assigned to joint
placement alone. See `rig-part-probe/warrior-comparison.png`, `bind-comparison.json`, `ownership-check.json` and
`motion/diagnostic_report.json` in the saved warrior workspace.

**Production decision.** Carry a hash-bound part and attachment map from D2 through D7. For animation-ready briefs
keep identifiable equipment and rigid parts separate where generation permits. When a source arrives fused, locate
the intended attachments on calibrated views, expand trusted surface seeds, and flag paths beyond those attachments.
Repair a real bridge locally or ask for a corrected boundary, then preserve part boundaries during weld and remesh.
Fit the skeleton from independent joint observations on those parts and solve weights subject to ownership and allowed
influences. Run shoulder, wrist/grip and leg probes before retargeting. A failed pose produces a located request for
reconstruction, joint fitting, binding, or contact repair according to the evidence. Keep learned riggers and the
reviewer as proposal sources. Use measured rest shape, rigid-part integrity, contact, and deformation checks to select
the result. Automatic part and joint observations, boundary repair, and grip/foot-contact solving are still required
before replacing the live D4 worker.

**Warrior live attempt, 1 December.** The text-generated reference was inspected and reused in a guided run after
brief/requirement bugs caused spurious retries. InstantMesh produced a fragmented, incorrectly oriented mesh;
the same reference with TRELLIS.2 produced a recognizable body and sword with an extra back panel. Blender cleanup
iteration 2 passed the topology gate, but D4 failed: bone-heat weighting assigned no usable weights. An isolated
nearest-bone diagnostic produced normalized weights and passed the current numerical stress checks, yet the shoulder
stress visibly stretched geometry into sheets. The normal D7 grip check then failed because it found no geometry past
the weapon-hand bone. A separate unqualified motion probe, with no approved export and without grip validation,
rendered idle, walk, attack and death samples; attack and death visibly deform badly even though the weak retarget
numeric check reported true. Fix joint fitting, segmentation, skinning and independent deformation evidence before
claiming end-to-end animation. Evidence and local logs are in `t2mf-native/warrior-motion-test-20261201`, including
`rig-diagnostic`, `motion-diagnostic.log` and `motion-probe/UNQUALIFIED_motion_keyposes.png`.

**Why this is a priority.** The saved sorceress `asset-20261201-174759-61a03` contains a staff and a sword in its
saved D3 and selected D4 previews. D7 is blocked by the existing one-right-hand-weapon contract. In diagnostic
replays made before this plan, simply allowing two weapons led the grip heuristic to interpret large mesh branches
as fingers; another candidate passed numerical checks but produced visibly twisted attack and collapsed death
poses. The 9B visual review and mediator also rated the visibly bad poses favourably. Reducing motion amplitude
made them less extreme but did not establish a correct rig. The selected rig's approximate 1.96 m height and
reported palm/toe proposal distances of about 0.23/0.44 m merit investigation; the reports do not by themselves
prove the corresponding joint locations are wrong. Equipment influencing overall bounds, uncertain landmarks,
rest-frame/retarget mismatch and skin ownership are plausible interacting causes to isolate, not yet individually
proven causes. Preserve the D3–D6 assets and decisions; do not turn off the existing D7 restriction until a
replacement is qualified. An unvalidated experimental relaxation was removed.

A separate fresh humanoid trial did not reach rigging: after a D2 review routed it back, its latest concept
candidates were all unselectable because of cutout failures, and it stopped awaiting review. This is an independent
end-to-end blocker: bounded retries must change the relevant cause or stop with a useful recovery action, rather
than consume attempts and then present no selectable result. The existing motion-review client also needs to use
the configured endpoint; do not assume a 9B model is reachable at a hard-coded server address.

#### Adaptive mechanical synthesis: implementation status and remaining work

The supplied universal articulation proposal is a research roadmap, not a completed feature. Keep the existing
`text2model_forge.articulation` package as the shared kernel instead of introducing a duplicate AMMS representation.
Learned, component-first and adaptive approaches must remain separately benchmarkable providers; their code and
weights need independent availability and license checks. None is qualified by the work below.

##### Four methodologies and the comparisons we owe

*2 December: the results below are evidence. The plan of record for motion is now
[Any asset, any motion](#any-asset-any-motion-2-december), which reframes A–D.*

The goal is an editable, animation-ready asset from a brief, image or existing mesh, with optional reference
motion. This work must produce **actual artifacts and visual results**, not mock renders, model-shaped placeholders,
or a success report based only on installation or inference completing. Treat hidden anatomy, fused surfaces,
joint limits, contacts and ambiguous motion as explicit hypotheses. The three main construction strategies below
are distinct; video-guided reconstruction is a fourth, optional motion provider that can be paired with any of them.

| Method | What it must actually do | Current status and evidence |
| --- | --- | --- |
| **A. Learned geometry and articulation** | Run Rigel3D from an image to a mesh, skeleton and skin weights; convert and inspect its graph, render joints/weights and test motion. If unavailable, report the existing geometry plus UniRig skeleton/skin as a separately labelled fallback, not joint geometry generation. Check model and asset terms. | Real UniRig fallback inference produced a 34-bone skeleton and skin weights on the unchanged-topology frozen warrior, then an unqualified single-joint GLB reimported with moving vertices. It did not generate the geometry, identify fingers individually, validate grip or demonstrate a full action. The earlier 28-bone simplified-mesh trial damaged topology and remains diagnostic only. Rigel3D has not yet been run. |
| **B. Component-first construction** | Generate or segment separately controlled body/equipment/membrane components; establish semantic correspondence, register their coordinate frames, fit and bind the deformable body, attach rigid parts, and test representative motion. PartCrafter is an experimental geometry provider, not a complete rigging solution. | Real PartCrafter inference ran twice on the same saved warrior concept: three parts in **34.9 s** and four parts in **59.4 s**, excluding setup and rendering. Both are unqualified static geometry. The first has a very small, detached head; the second has separated body/leg pieces and unclear weapon fidelity. Four-view renders and original outputs are in `C:/Users/oneye/t2mf-native/amms-three-methods/`. |
| **C. Adaptive mechanical synthesis** | Infer and refine a semantic mechanical graph, constraints and skinning; compile a bounded motion program, run controlled probes and optimize candidates using numerical evidence and a structured local VLM. Revisit the graph or source component when the failure is structural; keep hard checks authoritative. | The shared kernel, sampled contact/target search, reviewer-guided restart and deformation diagnostics exist. A single-shoulder diagnostic generated renders and an **unqualified** animated GLB, reimported with 21 bones and moving vertices. The rig was manually fitted, its axis is unverified, and this is not a full action or automatic character rig. |
| **D. Video-guided inverse motion** | Given a separately sourced motion video and a qualified or explicitly experimental rig, track time-aligned landmarks with confidence, handle camera/occlusion ambiguity, fit constrained 3D trajectories, and retarget/verify. Compare it as a motion provider with C and donor clips on the same rig. | Planned; no video tracking, fitted animation or video-guided local test has been completed. Do not present generated reference video as ground truth or infer unique 3D movement from a single view. |

**Source-quality blocker observed in this comparison.** The saved warrior concept itself contains large missing
regions around the legs and a green background patch before the new PartCrafter attempts. That can propagate into
geometry and motion. Preserve the original image and its mask; investigate source/cutout quality separately, repair
or regenerate it as a new version when supported, and repeat with both the unchanged original and corrected input.
Do not attribute every bad body part to the downstream provider without this control. A single concept and one seed
cannot establish the comparative quality of either provider.

**9B review failure.** A five-image local `qwen3.5:9b` comparison recommended rejecting both component candidates,
but also claimed that the source image lacked a head and sword, both plainly visible in the input. Its diagnosis
therefore cannot establish which observed defects belong to which image. Preserve `component-review-9b.json`, test
single-image grounding and labelled multiview ordering, and fix or route uncertain evidence before letting this
review trigger automatic changes. Its proposed regeneration is a hypothesis, not validated improvement.

**Learned-provider preprocessing failure.** Reducing the frozen warrior from 203,568 to 50,000 faces using the
UniRig-style simplification produced 203 duplicate triangles and 271 connected components from a single watertight
source; Blender warned about the exported mesh. The original 100,925-vertex mesh remains unchanged. The experiment
now records source/result topology and rejects new duplicate faces, lost watertightness or increased component count.
The subsequent original-topology UniRig trial retained one watertight component and no duplicate faces; its 31-frame
single-joint probe had a worst-frame `0.313%` measured rest-edge-length share above 2×. The reimported GLB contained
34 bones and moving vertices. A separate, manually authored six-joint walk-like diagnostic on the same rig reimported
with moving vertices; it is not a learned or verified walk. Across its 31 samples, a manually marked blade core had
a worst rigid-fit RMS residual of `0.025%` of its bounding-box diagonal, while the marked back panel reached `0.86%`.
The blade is not exactly rigid and the panel is visibly more deformable by this measure; these masks and thresholds
are not independently qualified. These measurements do not qualify motion, fingers, contact or appearance. Do not
compare the 50k-face result or this original-mesh trial numerically against the manually fitted adaptive rig as
though their joint axes and pose programs were identical.

**Experimental protocol and deliverables**

1. Freeze the source image, source mesh, reference video or motion, concept/requirements, provider and model revisions,
   seed, settings, hardware, and licenses. Store input and output hashes, exact commands, timings, peak VRAM, logs,
   all candidate reports and reasons for rejection. Do not overwrite the user's existing run or approved assets.
2. **Controlled rig/motion track:** use the same frozen mesh and a known-good rig where a method supports them;
   separately compare geometry-to-rig fallback, component repair and adaptive probes. Rigel3D generates its own
   geometry, so it cannot be represented as a same-mesh test; label that distinction explicitly. Video tests use
   the same target rig and a pinned, legally usable reference clip.
3. **Image-to-asset track:** provide the same image and brief to A, B and C where supported, and retain every
   regenerated geometry. Use the video provider on compatible resulting rigs rather than pretending it is an
   independent image-to-mesh generator. Include the incumbent as a separately labelled baseline.
4. Start with the frozen warrior plus a known-good controllable rig and one nonhuman or mechanical control; then
   expand to warrior, rat, dragon, spider and an unseen creature, three seeds and three requested motions per
   family. That is 45 cases per applicable strategy, or 180 for four applicable strategies before the additional
   baseline and ablations. Record unsupported cases instead of replacing them with fabricated outputs.
5. For each real output, provide the reference image, comparable front/side/back views, skeleton and influence
   overlays, hand/prop close-ups, a frame strip and playable motion where motion exists, the editable asset and a
   reimported GLB, plus a compact scorecard. Render every strategy with documented cameras, time samples and
   normalization; do not imply independently generated shapes have vertex correspondence.
6. Measure actual skeleton and landmark errors where labelled truth exists, coverage and uncertainty, rigid-part
   residual, edge/triangle distortion, weight leakage, grip, joint limits, self-intersection, contact/foot slip,
   action adherence, texture and identity preservation, runtime, memory and reviewer calls. Calibrate thresholds
   on positive and negative controls; report unmeasured checks as **unknown**. Evaluate actual exported frames,
   including intermediate poses, and independently inspect video, hands and attachments.
7. Supply the 9B reviewer with synchronized views, target/action, camera and coordinate context, localized metrics,
   concise attempt history, accepted constraints and available typed operations. Require it to propose a bounded
   causal change or a structural escalation; preserve its diagnosis, rejected/accepted attempts and evidence.
   Run deterministic checks on each candidate, never let the model relax hard limits, and compare reviewer on/off
   against the same budgets. An independently evaluated improvement, not a model's own approval, is the result.
8. Report baseline and ablations separately: known rig versus inferred rig, original versus corrected source,
   fixed versus region-constrained binding, donor versus adaptive versus video motion, and reviewer on versus off.
   Use independent visual labels and held-out assets; do not claim universal movement, finger accuracy, physical
   plausibility or faster accepted results until measured. Preserve static assets as linked animated revisions.

**Built 1 December:** a typed, bounded cross-entropy search over explicitly supplied revolute/prismatic joints,
smooth single-transition trajectories, sampled world-position contacts and numerical position goals. Every
candidate, constraint residual, input digest and seed is recorded. A structured reviewer can suggest a restart
center; it cannot change the rig, joint bounds, target, contact tolerances or budget, and its candidate is selected
only if it improves the deterministic comparison. Reference linear-blend skinning and rigid-transform residuals
help measure known geometry and weights; single-joint probes report stretch and supplied rigid-region residuals
without inventing pass thresholds. The Blender adapter can extract rest-bone transforms, with joint types,
axes and limits fixed or explicitly provided; it does not infer or certify anatomy. The command-line control and
optimizer are experimental and do not qualify GLB or motion appearance or change Studio's D4–D7 gates. A separate
diagnostic renderer can export an explicitly unqualified single-joint GLB and render a frame strip for inspection.

**Quick evidence:** an artificial one-hinge control reached its target; an impossible contact was rejected. On
the existing manually refitted warrior, the Blender adapter exported 21 bones and, for one diagnostic shoulder
rotation, joint positions agreed with Blender within `3.1e-7` scene units. A target generated from that same graph
was reached within `7e-6` units, and the local `qwen3.5:9b` returned a valid restart that did not improve the
numeric result. Reference skinning agreed with Blender for all 100,925 vertices in that pose within `1.5e-7`
scene units. The same shoulder probe recorded `0.244%` of measured rest-edge length above twice its rest length;
the manually marked blade and panel cores remained rigid. These are consistency controls on an unqualified rig,
not independent proof of joint locations, skinning, physical contacts, visual quality, or a successful end-to-end
animation. The raw evidence is under `C:/Users/oneye/t2mf-native/warrior-motion-test-20261201/rig-part-probe/amms-kernel-check-20261201/`;
the saved source asset remains unchanged.

**Remaining milestones**, in dependency order:

1. Freeze real inputs, establish repeatable per-region deformation, grip, collision, performance and independent
   visual baselines; create known-good rigid, biped and non-biped controls. Keep negative and ambiguous examples.
2. Complete the mechanical contract: explicit frames and scale, bounded ball joints, semantic parts, attachments,
   graph/weight hashes, uncertainty, collision proxies, motion phases and contact semantics.
3. Build calibrated multiview anatomical/part evidence, candidate graph fitting and active individual-joint probes.
   Fit body and equipment jointly; do not treat manually annotated diagnostic masks as automatic perception.
4. Connect region-constrained binding, actual Blender weights and rigid attachment transforms to a frozen mesh;
   test rest preservation, forbidden influence leakage, grip and multi-view stress poses, including fingers.
5. Integrate one licensed and locally runnable learned geometry/rig provider and a separately measured fallback;
   implement component-first assembly as another real provider, checking correspondence and fused components.
6. Extend motion programs beyond one transition: phase/spline/oscillator primitives, compatible motion retrieval,
   retargeting, contacts and IK. Diagnose structural versus trajectory failures, preserve all evidence, and compare
   bounded reviewer edits against independent measurements rather than the optimizing reviewer alone.
7. Add optional physics and video-reference providers after the kinematic path works; verify geometry, collision,
   contact, reimported GLB and engine compatibility independently. Dynamic simulation cannot itself prove them.
8. Only after reliable baseline optimization, evaluate morphology-conditioned learned control and reinforcement
   learning as research, with held-out morphologies and explicit training budgets; do not imply a trained policy exists.
9. Wire qualified providers and evidence into Studio, preserve lineage and static-to-animated revisions, then
   compare baseline, learned, component-first and adaptive approaches on controlled and end-to-end tracks. Deliver
   and inspect the saved two-prop sorceress and a fresh asset before claiming a working animation workflow.

#### Decision: build a shared articulation and motion kernel

**Root cause.** D3 qualifies topology and appearance in one pose. It does not establish that the mesh has usable
limb boundaries, joint centers or freedom of movement. The warrior's best reconstruction is recognizable and its
cleaned export has one watertight component. It also has rough local geometry and an invented back panel. Earlier
InstantMesh attempts were sideways and fragmented, so reconstruction is a separate failure mode. The first confirmed
blocker on the selected warrior is D4, where Blender's bone-heat solver yielded zero influences. The diagnostic rig
substituted proximity weights and stretched visibly under a shoulder-only probe **before any donor motion**. That
isolates a rig/deformation failure upstream of retargeting. The normal donor adapter separately failed its grip check.
The evidence does not isolate the relative contributions of incorrect joint placement, fused surfaces, weight leakage
and source/target axis mapping. We can isolate them by freezing the mesh and changing one of those factors at a time.

The architectural gap is the missing shared representation of **what moves, how it can move, and which geometry
follows it**. The D4 proposal places a symmetric, proportion-based biped from whole-mesh bounds. D5 and D6 adopt
the same worker's results. D7 adds grip-related anatomy using distal mesh branches, and imports a fixed donor set
with no shared per-joint degrees of freedom, contact schedule or validated body/prop ownership. The deformation
probe checks for collapse and the retarget gate checks finite joint transforms and clip names. A stretched triangle
can have positive area and valid transforms. Adding fingers in D7, changing clip amplitude, or passing a different
model's opinion through the same gate cannot resolve that missing contract.

**Quick measurement on the saved warrior.** In Blender 4.5.17, evaluated all 189 integer frames of the four saved
diagnostic clips against the same rest mesh. Used 305,026 edges, excluding 326 whose rest length was below 10% of
the median nonzero length. A pure rigid rotation and translation control changed no edge beyond floating-point
noise. The bind-pose vertex delta was about `4.5e-8` mesh units, so rest accuracy alone also would have missed the
failure. Each clip row reports the frame with the largest **rest edge-length share** that stretched beyond twice
rest length. This ratio is a diagnostic here. Calibrate release bounds by region, motion and asset family.

| Saved diagnostic clip | Frames | Worst frame by affected length | Edges over 2× at that frame | Affected rest edge length |
| --- | ---: | ---: | ---: | ---: |
| Idle | 61 | 47 | 2,011 | 0.58% |
| Walk | 33 | 18 | 6,538 | 2.26% |
| Attack | 37 | 15 | 14,605 | 5.08% |
| Death | 58 | 23 | 14,560 | 4.77% |

The attack's worst frame was between the prior rendered samples. The old retarget check returned true on this
diagnostic even though the grip check had failed separately. The audit took 2.81 seconds including the saved Blender
file load, excluding Blender process startup. Treat it as evidence for inexpensive geometry checks on this mesh,
not a runtime promise or proof that an edge metric alone can qualify a rig. Local files are `motion-probe/edge_strain_audit.py`,
`motion-probe/edge_strain_audit.json` and `motion-probe/UNQUALIFIED_pose_comparison.png` in the warrior workspace.

**What to reuse.** The closest published architecture is [3AGameFactory-Motion](https://arxiv.org/html/2611.30013v1).
It derives a rig hierarchy from calibrated views, constrains skinning by part, probes deformation, and compiles a
motion program into trajectories and IK targets. Its reference comparison uses stronger agents and its own data.
Inspect the [project repository](https://github.com/OpenDCAI/GameFactory-3A) for a reusable executor and verify
which version, code and model assets are actually available and licensed before committing to an integration.
Reuse the interface and evidence pattern even if the executor cannot be integrated. The table records what each
alternative would be responsible for in Forge.

| Published approach | Adoption decision |
| --- | --- |
| [UniRig](https://arxiv.org/abs/2504.12451) and [SkinTokens](https://arxiv.org/abs/2602.04805) | Compare these as skeleton/weight proposal backends. Start with one locally usable pinned worker and the incumbent. Check original vertex correspondence, fingers, rigid equipment and pose quality on frozen inputs before selecting a default. |
| [OpenPose](https://arxiv.org/abs/1812.08008), [multiview hand landmarks](https://arxiv.org/abs/1704.07809) and [SMPL-X](https://smpl-x.is.tue.mpg.de/) | Use human body/hand keypoints as observations on calibrated renders and actual reference images. A fitted human template is an optional prior for stylized bipeds. Check the specific model artifact's terms. |
| [Geodesic voxel binding](https://diglib.eg.org/items/3d3458d9-bdf2-41c7-8b84-5da16b5cd637) and [bounded biharmonic weights](https://doi.org/10.1145/2010324.1964973) | Use length-through-shape distances and constrained smooth weights within an allowed region. Compare on a working proxy and transfer to the master with material and topology correspondence. Disallow diffusion across identified body/prop and finger boundaries. |
| [Articulate-Anything](https://articulate-anything.github.io/), [Ditto](https://openaccess.thecvf.com/content/CVPR2022/html/Jiang_Ditto_Building_Digital_Twins_of_Articulated_Objects_From_Interaction_CVPR_2022_paper.html) and [MuJoCo](https://mujoco.readthedocs.io/en/stable/computation/) | Use rigid links, joint frames and constraint residuals for boxes, hinges and sliders. A true before/after observation helps identify an axis. Use MuJoCo as an optional mechanical validator where dynamics matter. The first version can use forward kinematics and geometry checks. |
| [Gleicher's constrained retargeting](https://graphics.cs.wisc.edu/Papers/1998/Gle98/), [Motion2Motion](https://lhchen.top/Motion2Motion/) and [MoCapAnything](https://arxiv.org/abs/2512.10881) | Start with same-family donor motion plus target-specific constraints. Compare cross-topology transfer and video-driven motion after rig qualification. Motion2Motion uses sparse correspondence and target examples. MoCapAnything expects a rigged target. |
| [AnimaX](https://arxiv.org/abs/2506.19851) and [Animate3D](https://arxiv.org/abs/2407.11398) | Try same-asset, multiview pose/video evidence as an optional source of motion intent. AnimaX is a close precedent for pose triangulation and IK. A generated moving image can still hide contacts or change geometry. |
| [Rigel3D](https://arxiv.org/abs/2605.13129) and [Kinematify](https://arxiv.org/abs/2511.01294) | Research alternatives for briefs known to require motion: generate with a rig-aware shape prior or search over part and joint hypotheses. Compare support and source fidelity before using either as an upstream backend. |

**Package boundary.** Build `text2model_forge.articulation` in the existing repository. Keep it independently
testable on the CPU and callable through the current worker protocol. Reuse numerical libraries, rig proposal models,
Blender I/O, the motion catalog, settings and the existing optimizer. Keep Blender, learned workers and any optional
rigid-body simulator behind adapters. The original implementation we need to own is the common contract, bounded
solver, evidence and repair loop for the *same* asset. Start with four responsibilities and split modules only as needed.

| Responsibility | Inputs and durable outputs |
| --- | --- |
| Contracts | `ArticulationSpec` stores source hashes, scale/axes, rest and bind transforms, stable part/joint IDs, parent links, types, axis frames, limits, attachments, mesh ownership, optional collision proxies and evidence/confidence. Dense weights and masks go in hash-bound binary sidecars. `MotionProgram` stores the rig hash, clip provenance, time units, event phases, root policy, effectors, contact intervals and allowed joints. |
| Fitting and binding | `fit` consumes real rendered views with camera transforms, mesh topology/regions, optional model proposals and user corrections. It returns candidate graphs, allowed weight sets and unresolved evidence. `bind` keeps rigid regions one-owner, solves deformable weights only within allowed regions, and records any local geometry repair as a new revision. |
| Motion | `solve` maps a compatible donor or explicit targets into the target's local joint coordinates, solves limits and contacts over time, and records unsatisfied constraints. Keep the source clip and original rig independently recoverable. |
| Evaluation | `evaluate` checks controlled bends, rigid parts, contacts and interpolation on the evaluated mesh. It returns localized residuals and evidence that Studio and the 9B can both use, including worst frames and affected joint/part IDs. |

**One mathematical representation, several asset families.** Each link has a local bind transform `B_i`, and a
joint transform `J_i(q_i)` parameterized by its allowed degrees of freedom. In a consistent mesh coordinate frame
with column vectors, `T_i(q) = T_parent(q) B_i J_i(q_i)`. A vertex with homogeneous rest position `v` moves by
`v(q) = Σ_i w_vi T_i(q) T_i(0)^−1 v`. Implement revolute, prismatic, fixed and bounded ball joints first.
Represent ball-joint limits as swing/twist bounds in explicit local frames, with a separate calibrated root and
optional coupled axes. Use metres, radians and seconds internally. Rigid armor and props get one owning link and a
constant local transform. Deformable regions require nonnegative normalized weights, limited support and
smoothness inside the region. A foot can move relative to the pelvis and be stationary relative to the world during
stance. Represent both rules explicitly. When two hands hold one prop, close the loop through a contact constraint
on the second hand and keep one authoritative prop transform. Standard GLB carries the baked skin and clips.
Preserve richer authoring constraints in the companion contract and verify the reimported result. [glTF specification](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html)

| Family | First useful articulation and proof |
| --- | --- |
| Humanoid | Pelvis/spine, clavicles and limb joints, feet/toes, wrists and individual digit chains where supported. Fit thumb opposition and finger flexion separately, with local ownership and hand/prop contact tests. With fused or hidden fingers, expose a coarse hand and a precise reason. A bind-pose grip can be retained without silently claiming independent finger movement. |
| Duck or other bird | Torso, neck, legs, foot/toe contacts, wings and optional bill pivot. Validate a waddle with ground contacts and a separate wing probe. A walking motion does not automatically flap the wings. |
| Snake | Segmented centerline with region-specific bend/twist limits and weights along surface/volume distance. Verify a traveling bend, length preservation and self-clearance. A chain resolution setting controls smoothness and runtime cost. |
| Box with an arm | Fixed base, arm link chain, hinge/slider axes and limits, sweep-clearance checks. For unknown mechanisms, prefer a second observed state, a user anchor or explicit alternatives over a confident guessed pivot. |

**Fit, bind and solve as a coupled problem.** At D2–D3, add a motion-readiness preflight alongside mesh checks.
Register observed joints and candidate part boundaries to the actual surface using calibrated projections, depth and
visibility. Use a robust reprojection term plus soft anatomical priors and local geometry constraints. Record which
observations disagree. Evaluate a probe grid of allowed bends after skinning. If the same region stretches in a
single-joint probe, revisit joint placement, ownership or weights before selecting a clip. For compatible geometry,
test one region-aware bind with locked props and compare against the incumbent under the exact same joint poses.
Allow an intentional garment influence band near an attachment. A welded sword/body junction or missing finger
surface can be an upstream geometry constraint, even with a watertight mesh. Route that defect by location and
preserve the approved mesh, UVs and materials in history. Use a segmented remesh proxy only where it improves
deformation and verified transfer back to the original master is possible.

For a clip, initialize from the donor or key poses, then solve over a short time window for pose and root trajectory.
Minimize style/pose deviation, end-effector residuals and temporal acceleration while enforcing joint ranges, active
contacts, fixed-part transforms and collision bounds. Return residuals for unreachable targets. Use phase/contact
events to distinguish request semantics from shape quality. A walk needs alternating stance and swing, plausible
foot travel and loop closure. A stylized action needs the requested phases, pose contrast and held props staying
rigid in hand. A mechanical opening needs a stationary base, its named axis/range and clear swept volume. A clip
with no meaningful movement cannot pass simply because it avoids deformation. Check per-frame kinematics, use
vectorized mesh probes throughout short clips, and render the worst frame plus relevant adjacent frames and close-ups.

**Retain the same character when using two concepts.** A standing and a walking image can constrain pose targets.
Generate motion references from the approved asset's actual camera views and part IDs or accept user references.
Track matching landmarks, identity, scale and prop ownership. Then fit contact and pose targets to the existing rig.
Two independent renders do not determine foot contact timing, back-side geometry or hidden fingers. Use a short
calibrated sequence or donor/contact prior when those matter. Compare the resulting 3D motion across views. Route
to D1/D2 only if geometry genuinely prevents the requested motion. Favor a localized fix or part-level reconstruction
with preservation checks. Avoid a fresh concept on every motion failure.

For new animated briefs, request the intended appendages and props with visible separation, articulated-friendly
silhouette and a usable pose before D2. Where geometry is generated as independent parts, record their bind
transforms and relationship to the approved concept. Compare this with the imported-static-asset route. Static
projects can keep the existing geometry-first path and opt into articulation as a linked revision.

**The 9B optimizer chooses the repair.** Use existing typed optimizer operations and the run record. The observer
gets original intent, candidate hash, annotated joint/region crops, before/after poses and numerical failure cards.
The planner returns one operation, target joint/region IDs, a bounded parameter change, supporting evidence IDs
and expected measurable deltas. Initial operations: refit a joint against cited observations, change a region's
allowed influences, rigid-bind a confirmed separate prop, fix a rest-frame mapping, switch to a compatible clip,
adjust contact timing/target, or route a fused region to geometry. Code rejects absent evidence, unknown IDs,
duplicate repairs, invalid parameters and any request to relax checks. Re-run the relevant probe and compare with
the prior best. Accept only measured improvement with no preservation or required-motion regression. Give the 9B
a compact history of failed actions. Cap automated corrections at two per localized cause in the first trial, then
report the unresolved finding. Compare against a deterministic same-budget repair preset before enabling autonomy.

**Implementation order and first exit.** This sequence owns M5's rig acceptance. The following sections retain
stage integration, equipment, Studio and delivery details.

1. **Turn the quick audit into a reusable regression probe.** Reproduce the saved warrior's false pass and run a
   rigid positive control and a deliberately leaking bind. Use per-region strain percentiles and length-weighted
   affected shares, rigid edge error, collisions and contact drift. Check mode, topology, preserved rest geometry,
   actual joint excursion, and measured presence of fingers/props where required. Record thresholds against labeled
   controls. Keep the current warrior failure visible until the repaired candidate passes the probe.
2. **Implement the contract, FK and bind oracle.** Start with a box/hinge, a known hand with separate fingers and a
   held rigid prop, and a simple multi-segment chain. Require reproducible local axes, rest identity within a
   scale-normalized tolerance, zero cross-part influences on rigid parts, and expected motion under a known angle.
   Exercise incorrect axes, locked fingers, a missing prop contact and a fused digit as explicit negative controls.
3. **Replay the frozen warrior in a copy of the run.** Add 2D/3D evidence for wrists, hips, knees and ankles. Use
   hand crops and visible grip segmentation. Compare three counterfactuals separately: fitter alone on a controlled
   pose, region-aware binding with fixed joints, and retargeting with fixed verified weights. Produce one neutral,
   one shoulder/hand and one leg probe before testing idle/walk. Attempt the held-prop action only after grip and
   clearance qualify. If the mesh cannot deform, return the exact places requiring localized geometry repair. Then
   test the sorceress and both props on the same contract. Keep last valid geometry and decision history.
4. **Prove breadth and the optimizer.** Qualify the box arm and either a duck waddle or a snake bend as separate
   family checks, then add the other family. Compare deterministic repair with the local 9B on a known deforming
   defect and a wrong contact. Measure verified fixes, false passes, unknowns, calls and elapsed time. A target of
   seconds for CPU probes is reasonable to evaluate from the audit, while model loading/rig inference and full
   generation get separate measurements. Use one fresh end-to-end humanoid run after the frozen target qualifies.
   Deliver a reimportable animated GLB, actual playback and labeled comparisons. Report support by family and clip.

#### One connected contract from intent to delivery

1. At D0, record asset family, desired range of motion, required detail, moving parts and their relationships,
   requested clips, equipment and confidence. Classify as deformable, rigid articulated, mixed, or static;
   retain an unknown/other path and allow corrections. A dragon, spider, bird or robot is not a biped just because
   it has limbs. Check source topology and policy before promising a rig or a motion. Save the original prompt and
   selected image/asset hashes as the invariant intent.
2. At D2–D3, retain the source master, materials, textures and transforms. Identify the body, accessories, connected
   or fused parts, clothing and probable moving regions; distinguish what was detected from what was inferred.
   Use visible source views, actual rendered views, mesh structure and the brief together. Mark occlusions and
   fused, missing or too-coarse fingers; do not invent geometry or delete a prop in order to satisfy a skeleton.
   Feed intended animation requirements back before expensive paint, since a static-looking mesh may be impossible
   to deform well. Route a confirmed geometry defect upstream with a proposed localized change and a preservation
   comparison; request attention when that change cannot be made safely.
3. At D4 propose an editable joint graph, coordinate frames, rest pose and attachments with confidence and evidence
   per joint. D5 creates the appropriate armature, rigid hinges or a combination; D6 binds deformable regions and
   validates ownership. D7 selects, retargets and validates motions on that *same* qualified asset. D8–D10 preserve
   texture, rig, attachments, requested motion and lineage through delivery. Use the existing Studio stages and
   worker contracts; serialized `AssetStage` IDs remain unchanged.
4. Keep a versioned typed run context linking original intent, selected artifacts and hashes, asset family,
   reference cameras, joint graph and confidences, mesh/part ownership, rest transforms, weights, attachments,
   motion constraints, failures, attempted actions and outcomes. Give the 9B concise role-specific slices plus
   selected image crops and numerical summaries. Code enforces invariant hooks; typed skills describe real,
   bounded operations. Never let a model invent an unsupported operation, approve a hard-gate failure, or turn
   an unknown observation into a pass.

#### Find and place the actual joints, including fingers

- **Gather evidence before fitting.** Use the original concept or photo, calibrated renders of the selected mesh
  from several real viewpoints, part masks, depth and occlusion. Record camera transforms, object scale, handedness
  and axis conventions. A 2D pose detector such as OpenPose is one candidate for visible keypoints, not a 3D rig:
  it cannot reliably establish depth or hidden joints from one view. Evaluate a suitable whole-body and hand
  detector locally alongside mesh/3D-aware proposals and existing learned riggers; compare their licenses, model
  availability, hardware, supported families and failures before choosing defaults. Do not assume OpenPose or a
  particular 3D rigger is installed or works well on stylized/non-human geometry. Generated views are hypotheses,
  not independent ground truth.
- **Fit a family-specific graph.** For a human-like character propose pelvis, multiple spine joints, neck/head,
  clavicles, upper and lower arms, wrists and hands, hips, knees, ankles, feet and toes. When supported, represent
  each finger separately with joints for its segments, including the thumb and appropriate palm/metacarpal options;
  higher-detail face and toe rigs are optional. For quadrupeds, wings, tails, tentacles, extra limbs, claws and
  mechanical pivots use appropriate graph templates or a constrained discovered hierarchy, not a human template.
  Expose semantic labels, parentage and local axes; classify a low-confidence extra limb as unknown until resolved.
- **Make the geometry drive placement.** Combine 2D reprojection, 3D surface and topology evidence, plausible
  segment lengths and orientations, contact, family-specific constraints and soft symmetry. Fit a small number of
  candidates; use symmetry only as a weak prior, never as proof. Exclude separate or identified equipment from
  body bounds, while retaining its original placement. Infer joints inside the body where possible; attach
  uncertainty to each position and to the camera or mesh observations supporting it. Support arbitrary starting
  poses, nonuniform scaling and transformed assets, and explicitly resolve bind/rest axes instead of silently
  assuming a T-pose. A fitted skeleton must not alter the source mesh at rest.
- **Handle fine detail honestly.** Finger-level joints require identifiable separate fingers or other usable
  geometry. Detect fused fingers, mittens, hand-held props fused to hands, self-intersections and missing/occluded
  digits. Offer a coarse hand rig or a user-approved localized geometry repair where fine deformation is unsupported;
  preserve the textured master and report the distinction. More bones alone do not create usable digits. Provide
  per-joint confidence, an overlay and editable joint markers in Studio, with front/side/3D views and undo.

#### Bind without deforming the original asset

- Separate semantic ownership of deformable body, fingers, clothing, rigid armour and props before assigning
  weights. Identify genuinely separate mesh components; for fused geometry, use reviewed segmentation and
  spatial/topological evidence rather than assuming every branch belongs to a hand. Preserve visible shape and
  materials at rest. Never silently detach, remesh or replace the user's sword, staff or other equipment.
- Compare a qualified learned rigger and bounded heat/distance or other existing weighting methods on frozen inputs;
  choose by evidence and keep the fallback visible. Normalize finite weights, cap influences to the export target,
  ensure every deforming vertex has an owner and validate bone hierarchy and transforms. Use appropriate deformation
  methods for the mesh and format; investigate dual-quaternion versus linear skinning where supported rather than
  promising either eliminates artifacts. Rigid accessories attach via sockets or bounded rigid weights with their
  original bind transforms. Where segmentation is ambiguous, surface the uncertainty.
- Verify rest-pose image and geometry preservation, finger bends/spreads, wrist and shoulder movement, limbs, spine,
  floor contact, tail/wing or hinge motions as applicable, including occluded views. Measure local volume loss,
  surface displacement/stretch, extreme weights, intersections, detached pieces, self-collision and movement of
  rigid equipment. Per-family and scale-normalized thresholds start as calibration hypotheses, not validated
  guarantees. Pair these with independent visual review and explicit unknowns; finite matrices and clip names are
  necessary but insufficient. Never bypass existing topology, visual-change, lineage or approval gates.

#### Equipment and motion as constraints, not special cases

The [props and timed contacts trial](#props-and-timed-contacts-9-december-parked-until-after-m4) extends these constraints through
the motion data, T2 conditioning, D7 solver and engine-import checks.

- Represent zero, one or many props, sockets, grip sides, handedness, stowed state and optional two-hand contacts
  explicitly. The saved sorceress requires independent staff and sword ownership and transforms; avoid automatically
  reshaping her hands or substituting a different weapon. Support compatible unarmed, single-, dual- and two-handed
  actions incrementally. A clip that needs another grip is incompatible until adapted; report the mismatch and offer
  a compatible clip or a deliberate edit instead of silently switching equipment or weakening a gate.
- Build a searchable local motion catalog that can also import user-provided and separately downloaded free motions.
  Each entry records provenance, license and attribution/redistribution terms, checksum, skeleton family, joint
  mapping, pose and axes, frame rate, length, root-motion convention, contacts, required props, and action tags.
  Preview before selection. Check rights and compatibility before download, import or export; not every free motion
  is redistributable. Reuse the existing motion-library catalog and lineage policy. Search and source integrations
  are future work; no online discovery or license verification was performed for this addendum.
- Retarget with explicit source/target rest frames, semantic bone maps and scale, then use constrained IK/contact
  correction for hand grips, foot planting, floor, joint limits and prop paths. Preserve intentional root motion and
  timing; keep original and adapted clips as separate artifacts. Account for a character's family and number of
  limbs: only offer a cross-family conversion when a mapping and validation exist. Provide editable clip trim,
  speed, keyframes, hand/foot targets, blending and equipment timing; never present a generic four-clip donor set
  as proof it matches the requested action.

#### The 9B as an optimizer, with independent checks

Use the local vision-capable 9B by default when available, with the existing configurable provider rather than a
model-specific hard dependency. Its job is to diagnose and propose the next *bounded* adjustment, not just reject
or assert that motion looks good. A larger model is optional and must earn its cost through evaluation.

For each unsuccessful attempt, produce a compact, typed failure card containing the intended action and required
equipment; family, rest pose and mapped joints; relevant contact/weight/geometry metrics and confidence; a short
history of attempted changes and outcomes; and synchronized front/side/close-up keyframes plus a short motion
preview. A planner proposes an operation from a stage's validated catalog, affected joints or frames, bounded
parameters, expected effect and measurable success criterion. Examples: adjust a wrist landmark from supported
evidence; change the hand-to-prop attachment; correct source/target rest axes; select a grip-compatible donor;
constrain a foot contact; or route an irreparable fused hand back to geometry. Require a real implementation and
reader for each override. Do not retry the same configuration as if it were an informed repair.

After applying one change, run deterministic constraints and compare against both the prior candidate and the
approved source. Independently assess action semantics, requested props and visual preservation with relevant views
and frame sampling across the *whole* clip, not just a thumbnail or a few favourable frames. Measure whether
the requested motion is recognizable and whether the change introduced new defects. Keep the best valid candidate,
record regressions and stop after bounded ineffective attempts or resource limits with a specific next action.
When evidence conflicts or visibility is inadequate, report unknown and ask for correction according to the
configured autonomy level. The reviewer and planner need independently qualified prompts/evidence; the 9B's prior
false approval demonstrates why its verdict alone cannot override measurements or establish accuracy.

#### Studio, recovery and practical performance

- Show a simple progression: **Prepare asset → Find joints → Check movement → Choose motion → Export**. Preview
  the textured asset with an optional joint/weight overlay, side labels and low-confidence markers. Provide hand
  close-ups, pose scrubbing, saved source-versus-posed views, individual joint adjustments and clear undo. Basic
  mode should make a sensible choice; advanced mode exposes model, mapping, constraints, prompts/skills/hooks,
  iterations and validated configuration. Show actual work and progress, not invented accuracy or time estimates.
- A static asset can become animated through a linked revision from its approved geometry and surface; preserve
  the original, lineage and approvals, then evaluate whether its topology is rig-ready. Support continuing the
  saved sorceress from its approved upstream artifacts after the new D4–D7 contracts and gates are qualified;
  do not regenerate or overwrite the existing run just to bypass D7.
- Cache source renders, segmentation, joint evidence and compatible motion metadata by input/model/config hashes.
  Recompute only affected joints, frames or stages after a change. Prefer lightweight deterministic screens before
  expensive model calls, batch views where supported, and use the GPU for models or geometry operations only after
  profiling and memory checks. Schedule competing GPU work to avoid out-of-memory failures. Track per-stage and
  per-attempt wall time, GPU/CPU utilization, cache hits, retries and quality alongside total time to an accepted
  asset. Profile native-code opportunities before proposing C/Rust; quality and whole-run correctness take priority.

#### Stage integration and delivery checks

1. **Evidence and safeguards.** Freeze the saved sorceress artifacts and distorted replays; document endpoint routing,
   anatomy/equipment uncertainty and the fresh-run concept/cutout blocker. Add typed joint/part/motion evidence and
   a rest-pose preservation check. Keep current restrictions until replacement checks work.
2. **General joint proposal.** Integrate and compare candidate local detectors/riggers on frozen assets, including
   hands. Add family-specific graph and confidence contracts, rig overlays and manual correction. Unknown family or
   invisible fingers must remain unknown; prove that source appearance is unchanged at rest.
3. **Binding and attachments.** Validate body/prop ownership and granular weights with an unarmed character and the
   saved two-prop sorceress, then generalize to at least one non-humanoid and one rigid or mixed articulated case.
   Check both hands and representative appendages in stress poses and from multiple views; fail safely on fused or
   insufficient geometry. A working skeleton without deformation tests does not complete this milestone.
4. **Motion and repair.** Qualify one compatible clip on each supported family before expanding coverage. Add catalog
   import, retargeting and typed AI-guided edits with independent per-frame checks, comparison and bounded retries.
   Demonstrate that a deliberately damaged grip or rest-axis mapping is diagnosed and corrected without losing
   the approved asset. Route unsupported motions or semantic uncertainty to a clear recovery path.
5. **Complete flow.** Resume a copy or linked revision of the actual sorceress, producing an animated reimportable
   GLB retaining both weapons, textures, intended action and approval history. Then run one fresh humanoid brief
   end to end and record any concept, geometry, rig, motion or delivery failures; a stopped attempt is not success.
   Independently inspect resulting motion, including continuous playback and hand close-ups. Track supported
   non-human families separately and do not claim universal animal or object motion from a single example.

Follow `AGENTS.md`: implement a complete planned step, then verify once with its relevant contracts, suite/demo,
one frozen-input replay and one live trial. Extend only where a named unresolved decision warrants it. Maintain
held-out labelled examples and blind human/agent visual labels for critical defects, report unknown and false-pass
rates and timings including failures, and calibrate targets before advertising them. The saved-warrior audit above
qualifies the observed failure on that diagnostic rig. The shared articulation prototype exists; qualified
replacements for the live rig and motion workers remain to be built and tested.

### Directional character sprites

Render every requested direction and clip from the same rigged, textured master with the same equipment sockets,
camera scale, pivot and animation time. Sheet QA compares visible pixels at matched frames across directions and
reports copied footage; east/west get an advisory facing check. The 27 November spot check of 24 sheets flagged idle
and walk on both characters and up to 10 px alpha drift in 256 px cells
([renderer and QA](../sprite-renderer.md#directional-consistency)). Next proof: one asymmetric biped with a one-sided
feature in four directions, saving camera, frame time, master hash and projected sockets, qualified on a clean
control, a swapped label, a copied view, a wrong-side attachment and a one-frame equipment slip.
