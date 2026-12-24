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

## Reference-driven character

On 20 December 2026, a separate CPU experiment turned a new mage concept into an editable character with its own reconstructed surface, rig, equipment, cape and authored performance. Evidence is in `outputs/forge-completion` beside the checkout. `reference-build-final` holds the first engine-verified version, its intermediate GLBs, measured pose and surface, original and edited programs, and Unity reports. `reference-build-smoothed-v2` contains the second binding experiment, original and edited GLBs, independent playback measurements and three passing Unity reports. The selected experimental path is opt-in. Existing Studio defaults and the T1/T2/T3 training checkout are independent.

The original drawing specifies a realistic gray-haired mage, embroidered slate robes, a burgundy cape and a staff. A corresponding empty-handed construction image preserves the face and robe while removing the cape. TripoSR reconstructs the body. The language supplies stable part identities, physical behavior and timed movement. It does not prescribe every triangle or keyframe. The current reference compiler supports a humanoid with up to one separately held staff or mace, one pinned cape, and the actions supplied by the checked motion worker. It requires an isolated aligned front view, its reconstruction and observed landmarks. Other families and placements need verified new bindings or an executor that implements their behavior.

| Boundary | Measured result | Consequence |
| --- | --- | --- |
| D2 geometry detail | [TripoSR](https://huggingface.co/stabilityai/TripoSR) CPU extraction at grids 128, 192 and 256 gave 21,258, 50,848 and 89,900 triangles for the equipped concept. Encode took 5.59 s. Extraction took 1.19, 3.64 and 8.45 s. All three were watertight, but had multiple connected components. The cape-free 256 result had 43,836 triangles. | Grid resolution controls tessellation, and the generated geometry itself controls anatomical and feature fidelity. Increasing resolution cannot recover an unseen surface. Use this as a fast CPU comparator for TRELLIS.2 and Hunyuan, whose held-out quality remains to be tested. |
| D8 visible detail | [MediaPipe pose](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker) and [face](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker) detected 33 and 478 landmarks on the source. The initial reconstruction's face was too blurry to detect. At 0.864 front silhouette IoU, direct visible-triangle projection restored the two observed iris samples from RGB (124,62,53) and (99,55,53) to (126,141,142) and (40,41,45), close to the source (126,141,142) and (39,40,44). | Preserve native appearance for hidden surfaces. Use visibility, occlusion and pixel correspondence to preserve visible eyes, mouth and ornament. The atlas is sharper at the front, and back and side appearance remains inferred and blurry. A triangle-count increase alone cannot solve paint registration. |
| D4–D6 skin | Registered image landmarks and interior ray intersections fitted 20 joints. Geodesic weights seeded 20 of 20 bones, had no unweighted vertices and preserved the atlas surface. An independent Blender playback still measured a worst-frame p99 absolute edge length change of 2.758 (276%). | The voxel-cell weighting has discontinuities and the robe needs better garment-aware deformation. The candidate `volume-smooth` diffuses weights over welded topology, including UV seams. On 55 sampled poses of the same rig it reduced p99 from 2.740 to 1.319 and the worst fraction of edges stretching or shrinking by more than their rest length from 4.98% to 1.54%. Proximity weights gave 1.747 and 2.30%. The independent 433-pose Blender reimport measured 1.412 on the smoothed build, a 49% improvement; 514 poses on the edited build measured 1.414. Deformation remains excessive. |
| D7 authored movement | A typed walk (2 s) and jump (1.6 s) select and adapt cleared Mesh2Motion library actions. The initial delivered feet penetrated by 0.231 m. Correcting actual skinned clearance while preserving horizontal root travel eliminated penetration at the 217 authored samples. Independent 120 Hz playback found about 12 mm of between-key penetration. | Solve stance and terrain at the delivered mesh, preserve phase boundaries, and check subframes after export. Ground clearance alone cannot establish plausible gait. |
| D6/D9 rigid equipment | A hand-landmark fit estimated a 69.1 mm palm offset. A fixed grip orientation minimized staff tilt through the walk to 0.869° mean and 1.498° maximum. A prepared mace donor swaps its mesh using the same socket; the skin and pose tracks are preserved. | Rigid props use one transform relative to the joint. Detailed finger closure, prop shape fidelity and body/prop collision remain to be checked. |
| Cloth | The pinned cape has 143 vertices and 109 baked morph targets. Capsule-based motion reported maximum stretch 8.83%, p99 1.20%, zero pin gap and negligible capsule penetration. | This is a portable cloth preview. Verify collision against the reconstructed surface, handle arbitrary cape shapes, and resimulate after timing changes. Retiming baked morph tracks is approximate. |
| G1/G5 edits | The bound project accepted `make cape blue and rate crossing 0.75` and a socket-ready mace replacement. The walk became 2.667 s, the jump remained 1.6 s. Selecting earlier and later revisions recovered the exact prior bytes. A CPU Qwen3.5:9B vision observation identified a red cape while the goal was blue and proposed the `#244dc2` repair. The material objective error fell from 0.53282 to 0. | Scope and numeric validation work for supported edits. Arbitrary visual observations, geometry changes or new motion requests require specific metrics, binding discovery and a supported worker. |
| G6 Unity | Unity 6000.5.3f1 imported the original, in-place and edited GLBs with 20 joints and 109 cape morph targets. The runtime played both actions on one body with 2.837247 m of horizontal travel in both root modes. Maximum bone gap across the walk–jump boundary was 0.54 µm, grip drift below 0.54 µm and relative grip angle zero. | These are engine playback checks. The separate Blender deformation report and visual review still block a game-quality verdict. Native Unreal verification remains open. |
| G2 arbitrary rig diagnostic | An imported 99-joint Mesh2Motion dragon with an extra root, rotated bind, branched wings and toes accepted the program without a hand-authored joint map. Rig-space rest error was 0.025 mm. Airborne correction gave 10 mm cruise clearance; grounded walk still penetrates 8.83 mm with a minimum of one support, and front paw slip reached 4.94 mm. | Preserve its skin and existing clip and reject the newly transferred walk/flight combination until the actual stance and wing behavior pass. |

`resources/adapters/triposr_cpu.py` is a local experiment with TripoSR source revision `107cefdc244c39106fa830359024f6a2f1c78871` and the official model checkpoint SHA-256 `429e2c6b22a0923967459de24d67f05962b235f79cde6b032aa7ed2ffcd970ee`. The accompanying compatibility patch replaces CPU-incompatible parts of that checkout. The source and model card are MIT; all model assets, motion and training inputs must still pass Forge's existing source and distribution checks before release. The MediaPipe pose and face models used have SHA-256 `5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1` and `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`, respectively. Existing weights remain independent of these experiments.

### Contact and garment follow-up

The next CPU experiment used the same body, texture, joints and walk/jump clock. It held the original reference and source mesh fixed and improved three distinct boundaries. Artifacts are in `outputs/forge-completion/reference-build-taper-planted`, `reference-build-taper512` and `reference-build-contact-surface`. The 256-iteration binding is the stance control, the 512-iteration binding is the additional deformation candidate and the contact-surface package uses the improved 512 binding and checked cape correction. Preserve all three parents for later evaluation.

| Check | Earlier build | Follow-up |
| --- | --- | --- |
| Independent body edge deformation, worst-frame p99 absolute change | 2.758 volume, 1.412 smoothed | 1.094 tapered/anchored at 256 iterations with planted walk, 1.022 at 512. The value 1.0 represents a doubling or complete collapse of rest edge length. The new value still misses the development garment target. |
| Distal hand skin deviation relative to rigid hand joint, worst-frame mean on observed hand region | 47.7–54.0 mm for volume weights | 3.7–4.35 mm on the 256-iteration anchored candidate in the paired software study. Fingers remain unarticulated. |
| Walk stance, same authored root trajectory | 254.75 mm maximum sole-centroid slip before the contact solve | 0.659 mm on the independent Blender 120 Hz read and 0.703 mm after retiming; stance clearance error 2.140 mm and 0.943 mm, respectively. The pelvis reach adjustment peaked around 58 mm. Both action rules still passed after delivery. |
| Between-key body floor | 12.35 mm penetration after 60 Hz key-only correction | No observed body penetration in independent Blender playback, 433 samples on original and 514 on edited. The compiler verifies 865 samples at 240 Hz and preserves horizontal root travel. |
| Natural language | Color and speed edits plus a separate prepared donor for the weapon | `make cape blue and replace staff with mace and rate crossing 0.75` publishes one atomic revision. A generated rigid donor inherits the existing measured socket transform, using the body height for sizing. Undo and redo recover the actual bytes. A separate procedural biped test replaces a sword with a flamberge. |
| Unity 6000.5.3f1 | 3 passing imports on the previous volume-smoothed body | The planted 256-iteration and final contact-surface 512-iteration original, edited and in-place sequence imports all passed. A package resolution failure on two initial clean projects required a fresh process-local package cache. The retry used `UPM_CACHE_ROOT` and the same pinned package manifest ([Unity configuration](https://docs.unity.com/en-us/engine/6000.3/manual/packages-list/package-manager-caches/upm-config-cache)). |
| Cape/actual triangles | Capsule test reported no penetration | The independent surface BVH found 121 of 433 frames with intersecting triangles and 16 with interior cape vertices, maximum depth 34.1 mm. A conservative 30 Hz rear-plane projection reduced depth to 10.8 mm. The 120 Hz body-surface projection with distributed corrections reduced original depth to 2.63 mm, overlap frames to 84, and peak overlapping triangle pairs from 76 to 7. The retimed, edited asset measured 2.52 mm depth, 86 of 514 overlapping frames and peak 8 pairs. Cloth edge stretch peaked at 17.17%, p99 2.42%. These are measurable improvements with residual intersections and stretching. |

The new `volume-taper` method smooths the welded surface then subtracts the fifth-largest influence from the four retained influences before normalization. The contribution of a bone approaches zero when it crosses the export limit. The distal anchor uses the observed wrist/ankle position, its segment direction and existing local weight confidence to favor rigid hand and foot ends while blending through joints. `--skin-smoothing-iterations` lets the worker compare 1–512 iterations. The stronger 512 setting approaches the robe target but changes more of the original weights, and should stay experimental until tested on another body.

The walk solver identifies low sole regions from the actual skin, uses their relative heights to select sustained support, then sets a fixed horizontal patch target during each observed stance. It solves each two-link leg subject to its hinge limits and lowers the pelvis only when needed for reach. Corrections blend into the adjacent swing and transition, so the source upper-body motion and horizontal root travel survive. The final floor solver resamples the motion and lifts between-key defects conservatively. The contact receipt lists all source windows and measured delivery subframes. A different body with ambiguous supports or a missing two-link chain requires further evidence. The dragon still needs its own contact solve and acceptance.

For the cape, the optional surface projection casts rays in the rear direction through the actual skinned triangles at 120 Hz, samples cloth vertices, edges and face centers, and spreads required posterior changes in space and time with fixed shoulder pins. The first setting produced 25.8% edge stretch and was declined for preview. The second compared four spatial smoothing slopes, selected the least stretching correction and passed the 20% development preview limit. Independent BVH overlap and odd-ray crossing checks still find residual intersections. A skin-relative seam and physical surface solver are the next improvement where the rear-direction approximation fails. Retiming the cloth track preserves the authored timing but changes its simulated dynamics. A physically approved timed edit must rerun the cloth solver and check the delivered collision results.

### Visual regressions and local replay

**Disposition.** Reject the earlier three humanoids as visual samples. Their externally supplied construction images do not demonstrate the local generation product. Keep the earlier files unchanged for regression tests. The fox is an existing low-poly Mesh2Motion rig and exercises only motion. No model training or GPU inference was needed to diagnose these failures.

| Failure | Evidence from the actual bytes | Change and remaining limit |
| --- | --- | --- |
| Lost identity and blurred back | The experiment used vertex-colored TripoSR instead of the configured textured character worker. Only about 35% of surface area was visible from the front. The painted back retained 26%, 25% and 19% of the reference's internal luminance gradient for orc, surveyor and mage. | Reject vertex-only character builds before UV generation. Retain native maps. Supply a registered back for rear repair. A gradient ratio cannot validate an unseen design. |
| Washed-out colors | TripoSR's display values had been stored as linear glTF colors. Correct conversion cut orc unlit mean absolute RGB error from 70.1 to 28.0 on 0–255 with the same positions and triangles. | Use the corrected adapter for future drafts. Do not reinterpret existing GLBs silently. |
| Sword near waist | A prop locked to the wrist could have zero drift while the wrist folded over 75 degrees. The three draft hands each had one fused distal group. | Measure palm direction and handle contact, correct the wrist and recheck replacement props. Stop before grounding when separated fingers or a bounded grasp are unavailable. Fixed curl is not independent finger animation. |
| Leaning and stretched plate armor | The depth fit snapped the hips to the rear shell and shoulders to the front shell. The first knight's maximum sampled p99 absolute edge strain was 48.8%. | Center joints inside thin paired walls. Use the nearest solid interval for substantial layers. The adjusted knight measured 38.5% at 4 Hz and 41.8% at 240 Hz. Residual deformation and small elbow fragments still need review. |
| Fox leg collapse | The old gait drove the root down to reach long strides. One hind-knee edge retained 6.4% of its length. | Involve the shoulder and available hock, fit cadence to leg reach and keep loaded soles planted. Three cycles replace two over 0.994 m in 2 s. Blender at 240 Hz measured peak p99 strain 53.0% to 18.1% and floor penetration 3.42 to 0.086 mm. The source art is unchanged. |

**Reproduction.** See [the command reference](../asset-language.md#build-a-reconstructed-reference-character). Local artifacts sit beside this checkout under `outputs/forge-visual`. The five current local Z-Image Turbo and TRELLIS.2 pairs gave four early holds. Three had poor view registration and one had low contrast and high color error. These were cached development attempts, neither an independent benchmark nor a comparison against Hunyuan. Studio now supplies actual base-color views at D2 when it would keep a textured character for nonsprite delivery. Suspect appearance holds an otherwise passing candidate for inspection before cleanup. The existing geometry and release gates still apply.

The surviving knight used a D2 candidate with SHA-256 `7d1a30063c034dbccd9cda7b6647651e6e34b5ddee76a30b54d747c41a18bdbe`. The optional registered front repair reduced unlit RGB error from 46.1 to 34.7. The opposite 640-pixel review render stayed identical. This does not establish back or visor accuracy. The motion came from the local Mesh2Motion `Walk_Relaxed` clip, mapped onto a fitted 20-joint rig with a new independent sword. Check `walk-review/review.png`, `walk-review/swaps.json` and `walk-dense/playback.json`. At 481 samples, Blender measured zero floor penetration, 0.65 mm maximum stance slip and under 0.001 mm socket drift. The grasp test measured 4 finger branches, all 12 handle sectors, maximum wrist bend 6.75 degrees versus 84.4 degrees before correction. Mace, staff and flamberge replacements preserved the authored tracks. Body clearance uses sampled geometry and conservative prop boxes. These results cover one two-second walk.

**Iteration budget.** Screen a cached candidate first (about 1–2 s on this machine). Inspect the body, hands, eyes and back against the drawing. Fix the first stage with a visible error. Reuse an unchanged skin binding for motion or equipment trials. The timed knight replay took 14.9 s including optional front repair and 10.1 s for independent sparse playback. These times exclude generation, landmark detection, initial binding, dense checks and engine import. On the same 255,491-vertex mesh, the 32-pass smoothing benchmark with synthetic weights took 9.51 s before, 3.95 s with grouped NumPy and 1.39 s with optional SciPy. Measuring the actual skin floor for 241 poses took 5.77 s before and 0.19 s after grouping identical bone indices.

**Before promotion.** Compare matched local construction images with real rear observations on new subjects. Record hand separation, face and costume agreement, view coverage, stage times, refusals and manual fixes. Check the rendered result after equipment swaps, body corrections, cloth and engine import. A sparse screen can reject obvious defects. It cannot approve appearance or prove all-frame clearance. Keep the separate training queue unchanged.

### Weapon path and grip

The previous carry check rejected a sword pointing down even when the handle was secure in the hand. The [editable score](../asset-language.md#edit-a-sword-swing) specifies the grip position and blade direction independently so the same hand position can give a high guard or a low guard.

Let $C$ be the chest position, $a$ the arm length and $L$ the distance from the grip to the tip. In the aligned rig, $B = \operatorname{diag}(s,-1,1)$ maps the weapon side, forward and up into world axes. $s$ is $-1$ for the right hand and $+1$ for the left hand. For the interpolated grip $g$ and aim $d$ the requested grip $G$, direction $D$ and tip $P$ are

$$
G=C+aBg,\qquad D=Bd/\lVert d\rVert,\qquad P=G+LD.
$$

The compiler uses cubic Hermite interpolation with slope limits and zero slope at phase boundaries. It normalizes the aim at each beat and again after interpolation. An intermediate beat resolves a near reversal. During the cut, the pelvis and spine turn together, the lead knee bends and the free arm draws back. The original movement library still supplies the walk, jump and timing.

For a wrist position $w$ and rotation $R$, the actual grip and direction are $w+Ro$ and $Ru$. Both the offset $o$ and shaft axis $u$ come from the same closed hand and stay fixed. The arm solver adjusts three shoulder rotations, elbow flexion and three wrist rotations by damped least squares. For a joint axis $v$ through $p$, the grip derivative is $v\times(G-p)$ and the direction derivative is $v\times D$, evaluated at the current pose. The solver projects the step along active joint limits. A single blade roll fits the cutting edge to the transverse tip velocity near the cut. No separate animation track can move the sword off the hand.

The exported pose error uses grip distance in arm lengths $e_g$ and angular error in degrees $e_d$. The per-key loss is $(e_g/0.05)^2+(e_d/5)^2$. The build stops above 0.08 arm lengths or 6° root mean square error, or 0.18 arm lengths or 12° at any key. The grip, foot, mesh and playback checks run separately. A low loss only indicates how closely the arm followed the requested path.

The development case used the [same body and motion sources](#four-action-replay) for both takes. The two columns come from the delivered joint tracks and the rigid weapon transforms.

| Measurement | Previous motion | Weapon score |
| --- | ---: | ---: |
| Blade elevation at the start of the walk | +70.7° | −18.3° |
| Angle between the most widely separated sampled blade directions | 80.3° | 129.0° |
| Maximum forward reach of the grip from the chest | 50.0 cm | 62.6 cm |
| Elbow range during the attack | 51.0° | 93.4° |
| Peak tip speed relative to the pelvis | 7.85 m/s | 10.27 m/s |

The new stride keeps the point below the hand. During the cut the lead boot is 33.2 cm ahead of the other boot and the pelvis moves 14.7 cm forward. The angle and distance measurements cannot establish whether a cut looks natural. Review the side view for stance and reach, then the oblique view for the cross-body motion.

The exported grip and direction had root mean square errors of 1.48 cm and 1.34°. The largest grip error was 5.03 cm. In a separate edit, the first rehearsal predicted the angle on the source clock and missed the requested 40° by 1.11° after export. Sampling the delivery clock during fitting gave 40.06° in the rebuilt GLB. The edit changed only the vertical aim at the cut from 0.49 to 0.697187.

The arm also pulled vertices below the armpit and on the thigh. On aligned humanoids with descending arms the compiler reduces mixed arm weights on the torso side and smooths the transition over connected edges. A recessed lining covers the opening behind the moving side panel on closed armor. Blender measured 40.9% peak p99 edge strain, 0.16 mm maximum foot slip and less than 0.001 mm of grip drift over 1,362 poses. Both Unity packages were tested on the main take and the 40° edit was checked through GLB export only.

Keep the old clip as a negative control against this score. A requested grip beyond arm reach must fail before export. In the working case, the surface check measured 2.16 cm minimum separation between sampled body vertices and conservative weapon boxes across 673 keys. Intersections between keys, rough detail on the reconstructed gauntlets and the inferred back still require visual inspection. The left and right unit tests use synthetic arms. Repeat on independent characters and weapons before drawing conclusions about other rigs.

### Physical controls and verification

Use the phase, part and channel together to [address a control](../asset-language.md#edit-a-physical-track). The [channel registry](../../src/text2model_forge/asset_language/channels.toml) declares the units, bounds, actions, targets and join rules. The weapon library contains [sword](../../src/text2model_forge/asset_language/sword.forge), [staff](../../src/text2model_forge/asset_language/staff.forge) and [mace](../../src/text2model_forge/asset_language/mace.forge) poses. The bundled [base profile](../../src/text2model_forge/profiles/base.toml) records coordination, handle angles, stance, leap and flight defaults. Per-asset changes belong in the source.

For a segment of width h, let u run from 0 to 1 inside that segment. Let y₀ and y₁ denote the endpoint values of the cubic `a + bu + cu² + du³`. With slopes m₀ and m₁ in phase time, the coefficients are `a = y₀`, `b = hm₀`, `c = 3(y₁ − y₀) − 2b − hm₁` and `d = 2(y₀ − y₁) + b + hm₁`. At an interior key the two segments share a weighted harmonic slope to preserve monotonicity, with zero slope at endpoints and reversals. For additive grip and torso edits, merge the knots of both curves and evaluate all interior derivative roots to catch violations between keys. Apply pitch and then yaw about fixed actor axes and normalize the aim. Solve for the shoulder, elbow and wrist with the measured grip. The blade remains a rigid child of the hand.

To compute a physical total, multiply the segment integral `h(a + b/2 + c/3 + d/4)` by the phase duration in the indicated clock. Flight integrates wing frequency to obtain phase and speed to obtain distance. To find the heading at each instant, integrate the turn rate `g tan(bank) / speed` and project each increment of travel along the resulting direction. The jump uses `sqrt(2 × rise / g)` from takeoff to apex, then a symmetric descent. The amount of tuck can change without affecting the pelvis trajectory. For a cape the track specifies acceleration, while the displacement depends on the pins and the collision surface.

For a proposed edit the local model selects a legal address, then supplies only the keys. Forge supplies units, revision and file paths and validates the entire program after each proposed edit. Changing a phase invalidates the motion of that phase and subsequent contact work, while a force edit invalidates the corresponding cloth simulation, export and inspection. Since hinge and flight edits can affect later phases, invalidate the sequence of poses for both. Verify the authored clip, revision, tracks and animated outputs before accepting an import. An intermediate body carrying a cape request without any cape morphs fails this check.

#### Development results

| Test | Observed result | What to inspect next |
| --- | --- | --- |
| Same measured knight, original weapon score and physical tracks | RMS grip error fell from 14.77 to 9.97 mm. RMS aim error fell from 1.34° to 1.11°. Worst sampled 99th percentile edge stretch went from 40.91% to 40.43%. | These errors compare each path to its own target. The largest grip miss was still 50.32 mm during landing recovery. Inspect the gauntlet, fingers and shoulder plates. |
| Dense replay and engine | Blender evaluated 1,362 samples in 5.6 s of animation at 240 Hz including extra event times. No sampled floor penetration. Maximum rigid socket drift was 0.00077 mm. Unity 6000.5.3f1 played four moving and four in-place actions. | Socket drift measures attachment. It does not establish finger quality. Recheck after changing the arm or hand. |
| Cached motion edit | A complete CPU rebuild took 42.6 s with the saved skin. Short arm rehearsals took about 0.1 to 0.2 s each in one warm process. The candidate with 7° at 73% and 82% of the swing had the lowest tracking loss among the tested release angles. | Keep failed trials and use a new dense replay after selection. Rendering and Unity time are separate. |
| Winged quadruped | Both clips had 601 evaluated frames and the same rest surface. The turn ended 52.01° left and the root rose 5.76 m. | Test another rig family before extending the flight contract. |
| Pinned mage cape | Changing the wind moved the hem by up to 22.72 cm with zero pin shift and unchanged body motion. | This comparison used capsules. Repeat with full surface contact and independent collision inspection. |
| Articulated case | The lid opened to 38°, paused, continued to 108° and closed. All four clips could be extracted. | Test multiple joints with distinct axes and a latch that must release first. |

Keep the construction and rig assumptions visible. The flight kit still expects its own body and wing layout. The humanoid path assumes joint semantics, a usable grip and a separate prop. Unscored movement, procedural body construction, reach limits, collision margins and solver tolerances still live in their respective implementations. The Studio checked worker currently compiles base actions. Reject physical tracks on that route until it can reproduce the same motion and receipts. Never count a successful parse or engine import as visual approval.

### A left-handed traveler and a ranger with a cape

The [two-actor test](../asset-language.md#one-score-on-several-actors) uses the same four phases, 13 tracks and sword profile as the knight. The 5.6 seconds of animation were compiled from the movement with hash `628914b8ca4e69c9d0606535964d5a6bec6887a06fd7f178dfde8d156c86ac95`. The walk, strike and jump start from Mesh2Motion's Walk_Relaxed, One_Hand_Slash_Combo and Jump_2. The score and the measured skeleton determine the weapon arm. The last phase holds the landing.

| Measurement | Wayfarer | Sentinel |
| --- | ---: | ---: |
| Sword hand | Left | Right |
| Skin vertices | 13,233 | 29,338 |
| Arm length | 491.5 mm | 489.6 mm |
| Grip path error, RMS | 7.51 mm | 8.98 mm |
| Largest grip path error | 28.40 mm | 49.32 mm |
| Blade angle error, RMS | 1.19° | 1.14° |
| Largest change in grip attachment | 0.00088 mm | 0.00101 mm |
| Largest planted-foot slip across both engines | 0.916 mm | 0.202 mm |
| Blender samples | 1,364 | 1,362 |
| CPU build after import selection | 15.9 s | 75.3 s |

The generic action producer rejected every right-handed strike for the left socket. Reflecting the reference and the corresponding idle before retargeting kept the original hand check. The ranger's chest joint placed the old grip target too low. Measuring the sternum from the shoulders and pelvis reduced the arm rehearsal's RMS error from about 50 mm to 9 mm. The final hand aperture also needs its own finger lengths after the shaft turns. The thumb is turned towards the handle and the free fingers are bent from the measured knuckles. The shape of each hand is then fixed for the duration of the clip.

The first surface pass left 49.1% peak strain in the cape. After correction the decoded mesh measured 14.34%. The 2,011 samples include every key and the 240 Hz clock. No sample showed a cape crossing the body or a nonadjacent part of the cape. Blender found no sword intersections with the cape or the body outside the holding hand. Unity 6000.5.3f1 played the sequence with root motion and in place for each character. When the cast was recompiled, the same GLBs were obtained. The check rejected the ranger's Unity receipt when it was supplied for the traveler. The traveler alone failed when the slip limit was reduced to 0.3 mm.

The bodies were assembled from Quaternius Universal Base Characters and Modular Character Outfits Fantasy, Standard editions. The traveler wears the male peasant outfit and the ranger wears the female ranger outfit. The original 65 joints were reduced to 20 in each case. The two input SHA-256 values are `d82588ef5fedd26918a88a4c277c51ce61c4168b4eecf105d81deb50d296e1b2` and `d05d896c1d59c4bd25799a896190fae28f22ece43742b94b1ac4d6f6c376485a`, respectively. Supply the original assembled GLBs separately.

The bodies share a skeleton family and have almost equal arm lengths. A separate arm rehearsal tried upper and lower limb multipliers of (1, 1), (.8, .8), (1.2, 1.2), (.8, 1.2), (1.2, .8), (.5, .5) and (1.6, 1.6). The arm paths passed in all 14 cases, but the mesh and engine checks were run only on the unscaled bodies. The source reconstruction, rear texture fidelity and unseen rig tests remain open. The free arm still looks stiff during recovery and the cape has few folds.

### Four-action replay

The [plate sequence](../../examples/asset-language/armour/plate-sequence.forge) reuses the verified local Z-Image Turbo and TRELLIS.2 pair above. The local Mesh2Motion library supplies `Walk_Relaxed`, `One_Hand_Slash_Combo` and `Jump_2`. The last phase holds the recovery pose. The performance lasts 5.6 s on one fitted 20-joint humanoid. The [commands](../asset-language.md#repeat-the-armed-humanoid-test) replay it without another generation job.

All four original motion exams passed despite a frozen sword elbow, 0.813 m cumulative left boot movement during the strike and 53.8% peak p99 strain during the jump. Quarter-second samples reported only 45.3%. Keep the original action exams and measure the delivered body independently.

| Failure | Correction and evidence on this development case |
| --- | --- |
| Torso motion passed as an attack | Check the interior of each swing, solve frozen arm motion in the measured grip plane and compare the two hands relative to the chest. The corrected sword swept 80.3°, the elbow moved through 51° and the grip reached 0.500 m ahead of the chest. Check 163 strike keys against the body and review the side at full reach. |
| Sliding into the strike, snap at takeoff | Preserve the loaded foot through transitions, solve leg support and both boot paths together, filter jumps without blending across seams. Dense Blender playback found 0.175 mm maximum stance slip and zero floor penetration. Both boots cleared 10 mm for 0.354 s in the solver. Unity measured 0.32 s on its coarser clock and 0.229 m peak clearance. |
| Hidden armor openings | The unposed source had two rear helmet slits and a right flank cavity. The closed armor directives add a rear band and side plate. Fully local side weights failed at 47.4% p99. Blend the mounting rim with local weights and check every edge on every key. The finished sequence measured 36.0%, 41.4%, 42.6% and 31.9% per phase. |
| Silent delivery failures | Studio D9 checks original equipment intent, component tags, exported bone weights, proximity and bending before rendering. D10 verifies the measurement and sees four views alongside the actions. Four of five archived cases failed the new equipment check. The remaining mechanically valid case still had weak visuals. Keep appearance review independent. |

The fresh CPU build took 33 s from the local D1/D2 pair and saved landmarks. A separate cached replay took 35.5 s plus 34.6 s for the quick board under concurrent load. Both produced GLB SHA-256 `6dfcca0e02e192c3547d3d2ff9ade4f8ab5d9acf8452759262f31c6a58e922b8`. The independent dense review measured 1,362 poses, including event times, at nominal 240 Hz. Both Unity 6000.5.3f1 packages traveled 2.942 m in sequence. A frozen elbow and a landing 12 cm above the floor failed independently. The fox skipped the humanoid-specific checks.

The strike is a short one-handed cut with an upright stance. The hand uses a fixed curl. Small marks remain at the armpit and the original curved soles leave the heels several millimeters above the contact plane. The front reference cannot establish the actual rear design. Keep running attacks, simultaneous jumps and swings, unsupported shells, arbitrary cloth and two-hand retargeting outside this claim. The older garment targets below are historical. The reference build now enforces 45% p99, with 3 mm maximum measured stance drift and clearance error.

### Character generalization

The 20 December application experiment uses the preserved mage, two independently generated construction views (an armored green orc and a slim science-fiction surveyor), and an existing 53-joint Mesh2Motion fox. The evidence folder is `outputs/forge-generalization` beside the checkout. All reconstruction, correction and playback measurements ran on CPU. These are development cases because their outputs informed the solver changes. Reserve different subjects for G7.

Reconstruct both humanoids with the same TripoSR 256-grid settings, locate the face and body, project the visible source into a UV atlas, fit the measured rig and use `volume-taper` with 512 smoothing iterations and `--plant-walk`. The orc has 84,240 triangles and 0.912 front silhouette IoU. The surveyor has 39,252 triangles and 0.894 IoU. Each detected 33 body and 478 face landmarks. Both have separate rigid equipment and a separate cape. Visual review rejected the back, hands and source fidelity. See the regression analysis above. The fox uses an already bound public rig and therefore measures motion transfer independently of reconstruction.

| Experiment | Control | Result and remaining defect |
| --- | --- | --- |
| Mage edge strain | Worst-frame p99 1.022 on the 512-iteration binding | Independent 240 Hz read 0.7085 after corrective morphs. Still far above a desirable production deformation budget. |
| Mage cape | 84 of 433 overlapping frames, 2.63 mm deepest interior vertex | Zero overlap and zero interior depth on 865 independent samples. Max cloth edge strain 5.35%. The seam moves up to 23.4 mm to maintain clearance. |
| Surveyor edge strain | Worst-frame p99 0.7481 | 0.4627 after correction, no sampled body-floor penetration. |
| Surveyor cape | 153 of 385 overlapping frames, 38.31 mm deepest interior vertex | Zero overlap and depth on 769 independent samples with the hanging-drape constraint. Max edge strain 16.53%, p99 2.82%. Earlier collision-free candidate flipped upward, so it was rejected visually and retained for comparison. |
| Orc edge strain | Worst-frame p99 1.1088 | Independent body-only 240 Hz p99 improved to 0.7726, with no sampled body-floor penetration. |
| Orc cape | All 457 samples overlapped, 128.79 mm deepest interior vertex | Flexible surface simulation cleared the internal triangle check but had 32.96% peak strain. Local edge relaxation reduced peak strain to 14.00%. Independent Blender playback observed zero overlap and depth over 913 samples. The neckline shifts up to 77.8 mm from its initial joint-relative position and requires improved garment anchors. |
| Fox walk | Unweighted bone tip initially selected, then a 118.6° knee reversal between stored keys caused 75.86 mm floor penetration | Use anatomical ankle and weighted descendants for the sole, and disallow crossing the measured straight-leg hinge plane. At 240 Hz the independent reader measures 0.994 m travel, at least two soles within 1 mm throughout, 0.141 mm maximum stance slip and 1.41 mm maximum floor penetration. The latter remains above the 1 mm development target. |

The body repair solves a bounded edge-length problem on the welded posed mesh. It protects the head, distal hands and feet, restrains displacement to a fraction of height, and maps the delta back through the skin affine transform. A rank-24 basis uses up to 48 signed-pair glTF position morphs with nonnegative animated weights. The receipt compares the interpolated decoded candidate against its parent and refuses an increase in maximum p99 strain or failed floor clearance. Preserve weights, topology and reference texture. The positional correction is specific to the sampled motion and retains the original normals. It does not establish skin quality for arbitrary runtime blending.

The garment check projects each cloth and body triangle into the root-local lateral and vertical plane. Overlapping polygons supply barycentric clearance inequalities, including edge crossings missed by a vertex-only test. Fit the actual body with its corrective morphs at 240 Hz. Distribute the correction across the cloth and bound the seam adjustment. For large initial penetration, retry the particle solver against a moving rear-surface field, carrying a congruent neckline and limiting upward and backward swings according to garment length. Local garment edge relaxation is an alternate for isolated buckling, followed by another triangle check. A direct blend toward a stiff chest-driven drape failed on the orc and was discarded. Require residual clearance below 0.01 mm and maximum sampled cloth edge strain at most 20%. A rejected candidate stays unqualified. Export and independently inspect the actual triangles because the internal grid is only a collision proxy. Use a multi-direction ray parity check for interior vertices, retain direction disagreements as uncertainty and keep the triangle intersection count separately. One retimed orc sample reported a 204.8 mm interior depth with one ray. Five additional directions found the point outside and the nearest observed body normal pointed toward it, indicating an unreliable individual ray on this reconstruction.

The mage, orc and surveyor color, rigid equipment and walking-rate edits were saved as atomic revisions and byte-checked through undo and redo. All six original and edited Unity 6000.5.3f1 action packages passed, with 48 body corrective targets and animated body and cloak weights per character. The retimed continuous GLBs had zero cape triangle overlap over 1,026 mage, 1,007 orc and 877 surveyor samples. The five-ray recheck of all six assets totaled 5,457 samples, zero triangle overlaps and zero majority-interior vertices. The rays disagreed in 105 frames (mage 25 original and 25 edited, orc 22 and 25, surveyor 5 and 3). Retain that uncertainty as an unresolved mesh topology or numerical quality issue. A new cloth simulation is still needed to validate physical response at the changed speed. The fox's one-action Unity import passed with the existing 53 bones and 0.994 m root travel.

The next worker should execute the following in sequence using the same source hashes and `--correct-strain --cape-surface-collision` flags on held-out inputs.

1. Save original, corrected and failed variants separately. Run `scripts/check_reference_playback.py` at 240 Hz, including the original and corrected cape. Report worst body strain, corrective displacement, actual overlap count and depth, seam movement, self-intersections, stretch, sole slip and floor clearance. Inspect front, side and rear views at the worst times. A zero capsule-only result cannot qualify a cape.
2. Segment the reconstructed fused robe, skin and rigid armor into separately bound regions. Test a local kinematic skin correction and a deformation-aware or learned garment model on the same input. Compare body p99, normals and seam continuity, time, morph count and memory. Assign a new correction only if independent measurements improve with no new visual defect. For general motion, store reusable pose-space or learned correctives keyed by joint pose and add round-trip checks on unseen motions rather than baking every clip into a different basis.
3. Retiming the authored action changes joint and morph curves together. Regenerate cloth at the updated physical time and recheck against the altered body. Verify grip and collision after replacing equipment. Keep the source program, original and edited receipts, and the native Unity reports. Check body corrective target counts and animated weights as well as bones, root travel, cloth and grip. Test in-place and a native Unreal import on the same revision.
4. For the grounded quadruped, carry the named ankle and weighted sole patch contract to a second independent rig. Compare 60 Hz and 240 Hz playback, include joint-angle continuity and complete skinned floor checks, and enforce a non-reversing hinge from observed anatomy. Repeat on the dragon's walk and landing. Escalate an unresolved role or measurable contact defect instead of guessing a new skeleton.
5. Collect these receipts for T1/T2/T3 evaluation under the existing data rules. T1 can learn observable joint and garment boundaries, T2 can learn surface- and garment-aware weights or corrections, and T3 can rank contact and joint continuity on candidate movement. Keep the deterministic measured physical checks as acceptance criteria and freeze a held-out comparison before GPU investment. Training schedules remain in their separate worktree.

### Next worker assignments

Complete these in order within the application checkout. Each isolated attempt uses a fresh output directory and the prior good revision as an immutable parent. Record the exact commands, body and program digest, before/after GLBs and objective traces. Keep failed results for diagnosis. Training workers can continue their own P5/P6 assignments simultaneously.

1. **Skin and contacts (G2, P4).** Start from `reference-build-taper512/surface.glb`, `rig.json`, `motion.npz` and `program.json`. The 256-iteration reference meets the 5 mm development stance and floor targets, but both taper trials still narrowly exceed p99 of 1.0. Hold the successful contact constraints fixed. Compare finer weight refinement with a separately reconstructed garment, using the original surface and same motion. Report worst-frame p99 absolute edge length change, fraction of edges above 100% change, body penetration, per-foot stance slip, grip position and surface-preserving imports. Render the worst frames. Require p99 below 1.0 and at most 5 mm between-frame floor penetration and stance drift before claiming the development target, subject to the existing acceptance limits. Separate the fused garment where indicated, fit anchors and collision-test its deformation. Then repeat on a distinct biped and the 99-joint dragon. Reuse measured binding and contact evidence for T1 evaluation, subject to the data rules.
2. **Construction and appearance (G3, S0/S2–S7/S9–S12).** Freeze the full approved concept, empty-handed construction view, expected part graph, source camera and protected face regions before D2. Request additional views from D1 only when identity, proportion and part inventory match. Compare TripoSR, Hunyuan and TRELLIS.2 with the same images and delivery budget. Preserve native textures and test projection only on sufficiently aligned visible regions. Track UV correspondence, visible eye error, multi-view consistency, disconnected components, pose observability, native vs delivered quality and peak resource use. Verify the detected mask and grip for each item. Reject a fused ambiguous weapon and request another construction view. Use the existing D2 paired trials and GPU budget in [model comparisons](model-comparison.md) for any GPU runs. A standalone generator training run requires paired evidence of a recurring generator defect and a licensed data budget.
3. **Production binding (G0/G1/G3).** Carry the immutable program revision and expected part IDs from D0 through D1/D2 and retain the render-native artifact before remesh. Have D3–D6 emit explicit surface, joint, socket and UV-region bindings tied to hashes. Use `program project import-auto --studio-run` only with verified matching D9/D10 bytes. Feed `make --motion-program` through the ordinary D7 request to check the worker's rig hash, phase intent and actual selected source. A failed or unavailable action fails the requested performance. Repeat on both a fresh text run and an image run with actual production workers. Existing serialized contracts and approval checks remain authoritative.
4. **Motion and independent parts (G4/G6).** Use the mage original and edited programs and the 99-joint transfer as development fixtures. Add transition-specific pose, contact and velocity checks, then a text request for independently timed concurrent motions. Expand static and hinged objects, humanoid, quadruped and winged families through normalized rigs and physical solvers. Implement cloth/chain collision and joint limits before accepting a new cape or flail edit. Test each supported behavior with an unrelated body, including unsupported-request controls. Clean Unity import of both root modes and native Unreal skeletal import must compare against the same GLB and program hashes. Changing equipment during gameplay must retain the clip time and body instance while measuring its contact and collision.
5. **Planner (G5).** Use the same saved parent and permitted operations for three repair arms. Start with the measured cape color, speed, a missing eye projection, a falsely attached prop and a failed contact. Give each arm the same render views and three-attempt budget. Require the specified objective to improve and all protected requirements to survive. The model may propose a typed patch or abstain. Persist proposed and applied settings, objective deltas, refusals and elapsed time. If a fixed rule ties or wins, use it. T3 can rank physically valid motion candidates. It cannot override failed contact evidence.
6. **Coverage and default decision (G7).** Lock the 24 independent designs from the [reserved groups](#deciding-what-generalizes), the two formulations of each edit and the acceptance measures before any more tuning on those designs. Execute every route with equal budgets and record unsuccessful rows. Only promote a capability after the stated comparison and release criteria. The mage, dragon, orc, surveyor and fox development fixtures are excluded from the exam.

## First assignment

G0 began with a two-second grounded walk from the saved flight program. This isolates a language and motion failure without changing the body, model weights or Studio settings. The grounded preview now passes. The typed worker adapter accepts a checked, rig-bound program and reports the authored action source and timings. The full Studio integration needs its fresh production run. Reserve the [evaluation cases](#deciding-what-generalizes) independently.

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

Use four independently sourced designs per group, two from text and two from a supplied image or model. That gives 24 designs. For each, lock an initial instruction and two successive edits, each with a separate paraphrase. Run the same edit chain with each wording from a clean parent. Keep grouped results by design. Rewording, seeds, repeated frames and alternate views do not increase the number of independent designs. Exclude every inspected rig, source image, derivative and related movement used to tune this implementation from the blind set. An unavailable evaluator or missing input leaves a test open.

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
