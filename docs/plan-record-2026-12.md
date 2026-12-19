# Text2Model Forge plan: the record of December 2026

Moved out of [plan.md](plan.md) on 19 December 2026 so the plan stays short. Nothing here is a current order: it is how
we got to the plan. The text is unchanged.

## 19 December, morning: what was done before the third exam pass

**19 December, morning (resumed 11:26).** Done, each tested and checked with a mutation:

| Change | Evidence |
| --- | --- |
| A character is delivered as its measured GLB; sprites only with `--sprites` (f709bc3) | run live on a robot: delivery took 6 seconds (sprites took 46 s to 6 min); measurement and action board recorded |
| The action board frames each action on its own motion (ea35e61) | the robot's walk-and-jump stayed in the picture |
| **A character whose parts float apart is generated again** (b4fb66a) | the live robot came from image-to-3D in 13 floating pieces (head and feet 5 to 12% of its height away) and the board showed it; the gap measure fails it (60% of the mesh floating) and the skeleton warrior with loose legs (40%), passes every one-piece mesh and a knight with a 2.4% gap. Rule: fail when more than 2% of a character's mesh is over 3% of its height from the body |
| A walk whose loop fails is handed over as made, and said so (ab64bda) | the barbarian's stop |
| The judge is not asked again when it repeats its complaint word for word (f655c72) | 11 of 20 retries in nine makes repeated it exactly (all six at D7, four of six at D4) |

## Exam passes one and two (18 and 19 December)

**Progress (18 December, 20:30):**

| Phase | Done | Open |
| --- | --- | --- |
| P0 | The delivered file is measured in motion (`articulation/delivered.py`, 47b59a8): posed with numpy at 24 times of every action, equal to Blender's frames to three decimals; reports the worst share of stretched edges and the worst bend of anything an arm carries (limit 0.004). The baseline pass runs since 20:14 (`m4-queue/w6e_queue.py`; table `w6-rigging/ten-brief-exam-v0.md`, sheets beside it). First rows: dwarf whole chain, 3 carried pieces, bend 0.0, 1.35% stretched; knight (InstantMesh) whole chain, bend 0.0047, 5.05% stretched; both shipped with unmet checks | the other ten rows; a prop the rig does not find is not measured until parts come from the sheet |
| P1 | A prop made alone knows where it is held and how big it is (`articulation/props.py`, 8103c37, d3ab781). **Six props made alone (longsword, axe, shield, staff, dagger, bow; 2 to 8 minutes each): all six read right** after two fixes the real meshes forced (a stray fragment, a dagger's guard a third of the way along); `w6-rigging/props-grip-20261218.png`. **The route proven outside the chain: the empty-handed robot of the baseline with the made longsword joined as one piece on its hand: bend 0.0 in all five actions** (`p1-robot-with-made-sword-20261218.png`, `m4-queue/p1_attach_proof.py`) | units 1 to 6 below, inside `make` |
| First rule fix | A character may come in up to eight real pieces (d2e5961); the mage, elf and skeleton are being resumed from cleanup (`w6g_resume.py`) | the unrequested clip; sprites optional; the retry rule |

**The baseline (P0, first pass, 18 December 20:14 to 21:54; `w6-rigging/ten-brief-exam-v0.md`, sheets beside it):**
**5 of 10 two-legged briefs delivered an animated character; none with every check met; neither creature could be made.**

| Brief | Result | In motion |
| --- | --- | --- |
| Dwarf, axe | delivered, 13 min; unmet checks shipped at 5 stages | 3 carried pieces solid (0.0); 1.35% of edges stretched at the worst frame |
| Knight, sword and shield | delivered, 15 min; unmet at 4 | sword solid; the shield reads 0.0047 at its border (limit 0.004); 5.05% stretched |
| Wizard, staff | delivered, 12 min; unmet at 4 | **the staff bends 10.8% of its length: two hands hold one object and each hand got part of it** |
| Farmer, empty hands | delivered, 12 min; unmet at 6 | solid; 3.27% stretched |
| Robot, empty hands | delivered, 6 min; unmet at 4 | solid; 0.39% stretched |
| Mage, elf (bow), skeleton (sword, shield) | **stopped at cleanup: the generator made separate real pieces, a character is allowed one** | |
| Goblin, dagger | reached the final review, was sent back to the concept, and the new mesh failed cleanup's visual-change budget | |
| Barbarian, empty hands | the punch and the kick were made; **stopped because the unrequested "death" clip could not be made** | |
| Wolf, dragon | stopped: "does not yet support anatomy family 'quadruped'" | |

**Second pass (19 December, 23:16 to 00:43; `ten-brief-exam-pass2.md`): 7 of 10 two-legged briefs delivered** (baseline 5), none clean,
no creature. The seven that stopped were made again on the cleanup fixes (real pieces kept, d2e5961, ff60ba6, d39b639).

| Brief | Second pass | What it needs |
| --- | --- | --- |
| Mage | **delivered** (2.47% stretched at the worst frame) | her sleeves are cloth (P3) |
| Goblin, dagger | **delivered** (dagger solid, 0.60% stretched) | |
| Elf, bow | cleanup and rig pass; stops at motion: "only a weapon in the right hand" | P1 |
| Barbarian | stops at motion: **his walk loop fails its check** (0.6 s loop, 5.7 degrees at the seam). Corrects the baseline note: it was the walk he was asked for, not an unrequested clip; "death" was only unchecked | a clip that fails is left out and said so, the rest delivered; why the loop fails on this body |
| Skeleton | cleanup: 24 pieces this time (10 in the baseline), limit 12 | limit is 64 since da39e5c; remade 00:48 |
| Wolf, dragon | not supported | P4 |

What it changes: four of the five stops are rules that stop the wrong thing (one piece only; a budget locked on an earlier mesh; a clip nobody
asked for). They are a day's work and come first, before P1's larger units: **(a)** a character's real separate parts go through D3, D4 and D7
(this is P2's first half), **(b)** a standard clip that fails is left out and said so, the requested action decides. Then P1, whose proof now
includes the wizard: one staff, one owner, the second hand follows it.

## P1 in units (built 19 December)

**P1 in units.** D0 already writes each weapon and shield with its side, socket, grip and "rigid" (`StudioEquipment`); the motion step already
hangs a procedural sword and shield on a grip socket when the body is empty-handed (`retarget_humanoid_motion._create_club`). So:

1. a run setting, equipment "apart" (the default once proven) or "drawn" (today);
2. the concept prompt asks for empty hands and arms clear of the body, and stops demanding the equipment in the picture (`studio_qwen.py`);
3. an equipment requirement is judged on the prop's own make and on the final file, not on the body's D1 to D3 (`requirements.py`);
4. each weapon and shield is made as a static asset from its description, inside the character's run;
5. the motion step takes the made prop, fitted by `props.fitted`, in place of the procedural one;
6. the exam's knight, dwarf and goblin run with equipment apart.

No edit to the live chain's files while a baseline pass is running on them.

## Plan revision, 18 December: solid things stay solid (record)

**The owner's question:** in the stress poses a weapon still bends. Is it the data, the network, or the plan?

**The answer, measured:** none of the three. The motion model moves bones, and bones do not bend a sword. The fault is between D2 and D4.
Image-to-3D draws everything that touches as **one surface** (a hand on the belt, an axe handle against the hip, a shield rim on the thigh, a
sleeve on the robe), and skin weights then blend that surface between parts that move apart. On four characters, **93 to 100% of the edges a
D4 stress pose stretched past twice their length lay on such blends** (a vertex holding 0.33 hand and 0.33 hip). The code that keeps a part
rigid (`articulation/binding.py`) was never connected to the Studio rig, and T1, which was to find the parts, fails on generated meshes.

| Order | What | State |
| --- | --- | --- |
| **E7** | **The bundle delivers the painted, rigged, animated GLB** (D9 exports the surface master with `--animated`, D10 promotes it). The elf: 9.4 MB, paint, 21 joints, five actions. | **Done**, 2fe830e |
| **E8** | **D4: what an arm carries moves as one piece; welds are cut; a surface with holes still gets weights** (`articulation/welds.py`, `articulation/volume_weights.py`, `blender_worker._cut_welds`). A piece is what sticks out of the body's envelope and is weighted to a forearm or hand: it goes whole to the palm (held) or the forearm (mounted). A forearm or upper arm joined to the body anywhere but its own joint is torn there and the holes are capped. Legs stay whole (cloth between the knees moves better blended than slit). When bone heat finds no solution, weights come from distances through the body's volume. Numbers below. | **Done**, 298d980; 16 tests, 10 mutations caught |
| **E9** | **An exclusive GPU worker gets the card**: ComfyUI and the 9B unload before TRELLIS.2 when it would not fit (it was refused three times in a second each with 21.6 GB held). | **Done**, c83b5d3 |
| **E10** | **Props made on their own and attached to a socket.** The concept draws the character empty-handed with the arms clear of the body; each weapon or shield in the brief is made as a static asset (that path takes under a minute) and parented to the palm or forearm bone with a grip point. Rigid by construction, swappable, and the body has no welds from what it holds. E8 stays as the net for what is still fused. **Why:** a shield pressed against the thigh cannot be told from the thigh by distance alone; E8 leaves a strip of it on the leg. **Proof wanted:** knight, goblin and dwarf with prop residual 0 in every action, and the picture. | Next; about a day, GPU only for the makes |
| **E11** | **TRELLIS.2 cleanup leaves a shell with holes** (the knight: 33,904 components from D2, D3's voxel remesh of an open shell). Make the solid from the volume (the voxel fill `volume_weights.voxelize` already builds) before remeshing. | Next, CPU |
| **E12** | **Cloth.** A cape or robe follows the trunk and the legs by blend today, which does not tear but does not swing. Two or three follow-through bones baked into each action (no physics in a GLB). | After E10 |
| **E13** | **A rigidity gate in D4.** The judge said "held equipment; ownership is not established" on every rig. The weld report now says what is carried by which bone: give it to the judge, and fail a rig whose carried piece bends or whose arm pose stretches more than a set length. | After E10 |

**E8, measured (the D4 arm pose: shoulders 50 degrees, elbows 55; edges past twice their rest length):**

| Character | Before | After | What was wrong |
| --- | --- | --- | --- |
| Dwarf, two-handed axe (InstantMesh, bone heat) | 3,453 (Blender's report 2,977) | 482 (480) | both hands welded to the belt by bars; webs when the arms lift |
| Mage, robe (InstantMesh) | 1,541 | 371 | sleeves fused to the robe |
| Elf, cloak (InstantMesh) | 323 | 108 | upper arms against the cloak |
| Knight, sword and shield (TRELLIS.2, volume weights) | 16,110 (15,307) | 1,910 (2,192) | **could not be rigged at all** (bone heat: no solution); with volume weights the shield bent by **24% of body height**, now 0; the sword 0 |

**In motion, on the delivered file (knight, `w6c-knight`, 18 December 19:26):** D4 to D8 passed with the new rig; D9's `character.glb` holds the paint, 21 joints and six
actions; in "Swing the sword twice, then raise the shield and block" the sword is straight and the shield whole in every frame.
Two faults on the way, both fixed: the motion step folded the sword and its cross-guard as two fingers and failed its grip gate (abcc8f5:
a Studio body's grip is modeled whatever the branch count), and "human knight" became the requirement "made of human" (77ed002).

Pictures: `t2mf-native/train/w6-rigging/arm-pose-before-after-20261218.png`, `knight-sword-shield-action-20261218.png`,
`weld-leak-map-20261218.png`.

**What the motion model still owes (unchanged from E1, not the cause of bending):** new wording on the model alone 53% (72% read by the 9B
first, which is how the product reads; gate 60%), root motion collapses on a skeleton it never saw (the mannequin's jump), turns slide.
More steps on the same recipe will not move these; the exam was flat from step 40,000.

**Fresh makes on this code (`w6d-*`, 18 December, 19:39-19:57):**

| Make | Result |
| --- | --- |
| Dwarf | **Whole chain in 13 minutes, no stage failure.** The bundle's `asset.glb` is the painted, rigged, animated character (21 joints, 5 actions). In "Swing the axe twice" the axe is solid and no web joins hand and belt (`w6-rigging/dwarf-axe-action-20261218.png`). Not a clean pass: the judge shipped "best available" at D4, D7, D8 and D10 (braided beard unmet). |
| Mage | **Failed at D3 in two minutes.** InstantMesh made the robe and the two shoes as separate pieces (5 components, the robe 97.2% of faces). Cleanup demands exactly one piece for a character: dropping the shoes fails the visual budget, keeping them fails the count. **E14:** a character's real parts stay as their own pieces through D3, D4 and D7, each bound to the bone it sits on. |
| Knight (resume) | Rig, motion and paint passed; **D9 failed: sprites near black** (brightness 23 to 27.9, limit 28). The check is right. Raising exposure lifted the number and not the picture, so it was reverted. Cause open. |

The stage-by-stage review of the method, with the three gaps and the options, is in [method review](method-review-2026-12-18.md). Its first
recommendation: a ten-brief exam of the whole chain with measured checks, before more single fixes.

**Also seen 18 December:** the mage's resume failed on a requirement stored before its fix ("has a proportion": a fresh make does not have
it), and its regenerated mesh then failed D3's locked visual-change budget; W7 (T1 finds parts) stays parked, E8 does its job by shape.

## Plan revision, 17 December, evening: finish the model, then deliver a character

**Goal unchanged:** describe a character, say what it should do, get it delivered moving. The request side works (34 of 40 everyday
requests, 9B reading). What stops a new character is the make chain after D2, not the motion model.

**What the long run showed.** Loss never rose, but the gain per 10,000 steps fell from 0.030 to 0.002-0.003 (validation), training loss was
flat from step 50,000, and the frozen exam did not rise from step 40,000 to 80,000 (43 and 40 of 52 on one seed; people 32 and 30 of 36
against W2's 18-21; animals stuck at 10-12 of 16). The schedule held the full rate until step 204,000. The trainer is power-limited (23% of
a step is the 450 W throttle), not code-limited; the power limit stays.

| Order | What | State | GPU |
| --- | --- | --- | --- |
| **E1** | **Long run shortened to 130,000 steps** (`gpu_queue_long4.sh`). **Done, 17 December 22:10: 44 of 52 known on three seeds (W2 31 and 36, best before 40; gate 46) and 53% of new sentences on the model alone (W2 38-40%; gate 60%).** Read by the 9B first, as the product does, new sentences pass 72% strictly and 81% with the action held. Eight known misses remain: four on the held-out mannequin (strike, fall, jump, wave), the warrior's fall, two turns, the dragon's landing. It can be extended with `--steps` and `--resume`, but the score was flat from step 40,000: these misses are not a matter of more steps | **done** | 1 h |
| **E2** | **The model as the director's third source**, the forty requests again (`w6c_queue.py`, `train/director-trial/everyday-2`). **Done, 17 December 22:32: 38 of 40 pass** (warrior 16/17, person 17/18, animal 5/5; the first run 34). The 9B read 39 right, all 40 were made, 39 are clean; 11.7 s a request. The model made 3 of 80 steps (a wave, a kick, a proud walk) and those turned two requests from fail to pass; the reader and gait fixes turned two more. Left: "turn around, and walk back" read as walking backwards (fixed in the reader after this run: 39 expected), a captured crawl that dips through the floor | **done, gate 32 met** | 0.3 h |
| **E3** | **A character's paint starts from the generated mesh's own colours** (`--source-colors`). InstantMesh writes the concept's colours on its vertices, cleanup dropped them, and the concept image does not register on such a mesh (overlap 0.68-0.69, needs 0.80). An unseen vertex keeps its colour; only a vertex with no colour at all counts against the 8% gate. Addresses the mage's purple robe and dark sprites and the elf's and dwarf's coverage stop | built, checked in Blender on the elf; live in E4 | 0 |
| **E4** | **Four fresh makes with every fix** (`w6c-*`, `--rig skintokens`, the knight on `--geometry trellis2.4b`), then `after_w6c.py` resumes the ones that stopped. **Mage, 22:36-22:46: brief to D8 in nine minutes, concept accepted on the first try, the robe painted red** (the reviewer: "the color palette is identical"); stopped at D9 on the sprite brightness measure (fixed, her real sprites now package). The live makes found five more faults, fixed while the queue ran (table below) | running | ~1.5 h |
| **E5** | **The rig's joints measured on the body** (`make --rig skintokens`, D4 setting `landmarks = "skintokens"`). Forge keeps its own bone names; `articulation.biped_landmarks` reads SkinTokens' unnamed skeleton by shape and gives the 26 landmarks, where D4 used fixed fractions of the bounding box. Rebuilt in Blender from saved requests: **4 of 5 characters pass the gate** (goblin 20/21, knight, elf and mage 21/21; the old rig 0 of 5), and all 5 have every counted joint enclosed by the surface (the dwarf fails the surrounded test on a torso thicker than its 0.15-height radius; `compare_rigs` now reports both). A rigger that fails falls back to the proportions with the reason recorded | **built, gate met on rebuilt rigs**; live in E4 | 0 |
| **E6** | **The trained model in the product**: `make --motion-model RUN` (and `[workers.motion]` in this machine's `config.local.toml`). Checked on CPU on the elf: idle, walk and punch came from the model on the first try, each passing its rule. Not yet used in a live make. Open: two-handed weapons (one hand moves, the axe is welded to two); a captured crawl that dips through the floor; D10 judge rollbacks that eat the time budget | built; live next | 0.3 h |

**Paused 17 December, 23:05 (owner).** The elf (`w6c-elf`) ran the whole chain: concept, InstantMesh geometry upright, the first live rig on
**measured joints** (SkinTokens), unarmed motion with the request "Sneak forward, then jump", paint from the mesh's own colours, sprites, D10.
**Start here next:** the bundle's `asset.glb` is the D3 geometry (manifest `quality: geometry_only`, no rig, no animation). The run holds the rigged
GLB with all five actions (`D7_D10_chain/retarget/quaternius_retargeted_candidate.glb`, unpainted) and the painted master
(`surface/text2model_surface_master.blend`) separately; nothing assembles one painted, rigged, animated GLB for the bundle. That is the
next order, before more makes. Not run: the dwarf and the knight (TRELLIS.2) makes, the resumes (`w6c_queue.py`, `after_w6c.py`;
`m4-queue/PAUSE` is in place).

**Faults the w6c makes found (17 December, night), each fixed and checked on the live files:**

| Fault | Seen | Fix |
| --- | --- | --- |
| **Every animated character was painted with its head out of frame** | mage: in all six side views the figure touched the top edge (object box rows 0-263 of 512). The views aimed at height zero, sized from the brief; since D7 bakes checked motion (11 December) the idle stands a metre higher. Heads were never painted, and the concept could not register on a headless front view (overlap 0.68) | `bake_texture_master.py` frames an animated asset from its posed bounds (rows 36-479 on that mage) |
| A dark red robe failed as a black sprite | mage at D9: back view (37, 16, 20) scored 24 of the 28 needed by the mean of three channels | `package_motion_sprites.py`: brightness is each pixel's strongest channel; an unlit frame (8, 10, 12) still fails |
| A robed body's skeleton was refused | mage at D4: SkinTokens gave one-bone legs from the pelvis centre, a root at the hem, collars at the chest's centre; D4 fell back to proportions as designed | `biped_landmarks.py` reads it (knee halfway, hips toward the ankles, pelvis where the legs attach, a centre-plane collar is not the shoulder): 21 of 21 joints inside on that mage |
| Clothing was judged on the bare grey shape | mage: "has a red robe" failed at D3 (the judge saw "head, torso, arms, hands, legs") and sent a good mesh back to D1; elf: "leather armour" the same, three times | `requirements.py`: garments, hair, beards, armour, boots, gloves and belts wait for a surface (D1, D8, D10), as stripes and logos do; a helmet, a staff or a shield stays with the shape |
| "Realistic proportions" became the part "has a proportion" | mage | a quality of the whole is not a part |

**Parked, with the reason:** T1 anatomy training (SkinTokens rigs; T1 fails on the case it was built for), T3 as its own product (nothing in the
working chain uses it), fitting the template rig to each mesh (only if E5 fails), more T2 training before E1's three-seed exam is read.

## Plan change, 16 December: make a spoken request work, then make the model good

**The goal this serves:** say "swing the sword twice, then raise the shield and block", and the character does that, in order.

W2's result sent us back to the causes. Measured that night (CPU; numbers in the [training log](training-log.md#runs-since-15-december)):

| Cause | Evidence | Fix |
| --- | --- | --- |
| **1. The model is undertrained** | A whole run shows 246,000 clips: each people clip about 4 times, half of them about once, **a quarter of all clips never**. Its error on clips seen 100+ times (0.114) is close to clips barely seen (0.127) and unseen ones (0.16): it is not memorising, it has not finished learning. The exam score was still rising when every recent run ended | Train about 15 times longer (D2) |
| **2. The reader is a keyword list** | It finds the action in 29 of 75 everyday sentences; the local 9B in 65 of 75 (seven of its ten misses hold the right action plus an extra step). In a sentence the model knows, people cases pass within 3 tries 86% of the time; in free words about 50% | The 9B reads, the model is asked in its own sentences (D1) |
| **3. One action per request** | Nothing joined two actions; the library alone already makes 18 of 23 everyday actions | The director (D1) |
| **4. We tuned a laboratory exam** | 52 cases weigh a snake's slither like a sword swing, and none asks what a user would | Forty real requests, judged by eye (D3) |

**Not the cause:** uneven data or a mismatched test. Real training clips pass the exam's rules 92-100% in nearly every action, from every source.

| Order | What | Who | GPU | Gate |
| --- | --- | --- | --- | --- |
| **D1** | **The director** (`forge_motion/direct.py`): request → ordered steps → a checked clip per step → one animation. **In Forge** (`make --motion "..."`, MCP `motions`): each request becomes an action in the delivered GLB. Checked live on the armed goblin: "swing the sword twice, then raise the shield and block" and "jump up, land, and slash" read right, made, baked with one sword and one shield. Left: toe tips of captured clips dip under the floor on the mannequin (6 of 18 person requests), the shield bends with the arm (blended weights), the run on chunky bodies is the library's ninja run | Opus | 0 | D3 |
| **D2** | **The long run** (`m4-queue/gpu_queue_long3.sh`, run `m4-t2-any-long1`): W2's data, 240,000 steps of about 15 clips, cells drawn by variety, 65% people. An exam every 40,000 steps | queued, starts after `after_w6b.py` | ~7-8 h | table below |
| **D3** | **Forty everyday requests** (`forge_motion.everyday`) end to end, on a warrior with sword and shield (the armed goblin), a person (the mannequin) and five on an animal: right actions, right order, made, clean. The owner watches ten. With the expected readings: all 40 made, **33 pass** (warrior 17/17, person 12/18, animal 4/5). **With the 9B reading (17 December, 00:01): 34 pass, gate met** (warrior 16/17, person 14/18, animal 4/5; the 9B read 38 of 40 right, 1.8 s a request). The six misses: "walk back" after "turn around" read as walk backward (ambiguous), "punch twice" as two steps and "stand up" as an action no source named (both fixed: about 36 expected, not rerun), a captured crawl through the floor, and glitches at the walk-to-wave and trot-to-gallop joins | Opus writes, owner watches | ~0.3 h | **32 of 40** |
| **D4** | Rig a generated character (was W6). **The first W6 found eight product faults, all fixed** (below). **W6b result, 16 December 23:49: the template rig has joints inside the body on 0 of 5 characters, SkinTokens on 3 of 5** (knight 22/22, elf 28/28, mage 17/17; goblin 20/23 and dwarf 23/28 miss at the shoulders and spine). Both miss the gate. Decision below | done; makes resuming | ~1.5 h | joints inside on 4 of 5 |
| **D5** | Publish: dataset and exam (ready but for the cards), then the model once D2 passes | Sonnet, owner uploads | 0 | owner |

**Faults the first W6 found (16 December, night), each fixed and checked:**

| Fault | Seen | Fix |
| --- | --- | --- |
| InstantMesh bodies reached Blender lying on their back | elf, dwarf, knight: D4 refused all three (D2 is InstantMesh on this machine) | `instantmesh_worker.py` hands on glTF's frame; elf and dwarf checked against their concepts, sides kept |
| An unarmed character got "none" equipment | mage: 48 concepts rejected for not showing "none" in her hand | `chunked_spec.py` drops entries that state absence |
| Bone heat left every weight zero on a dense mesh | knight (84k vertices) at D4 | `blender_worker.py` weights a decimated copy and carries the weights over; the knight's D4 passes on CPU |
| A Studio body got a second sword and shield | goblin bake: the sculpted pair plus a generated pair | `retarget_humanoid_motion.py`: a Studio body keeps its modeled equipment |
| SkinTokens stopped on flash-attention | every SkinTokens run | the shim also patches `from_config` |
| A character with no weapon got no motion at all | elf at D7: "exactly one weapon in its right hand (this one has 0)" | D0's warning, D7's guard, the bake (no grip, no weapon hand), the review (no grip pictures, an unarmed prompt) and the standard attack (a punch) take no weapon or one; two are still refused |
| An unarmed character's review was unsure of its hands | elf: the judge's confidence was 0.45 (needs 0.65) because no hand close-up existed; twice rejected, then shipped | the bake finds the hand that strikes and renders its close-ups; the close-up is centred on the template rig's hand joint, which sits outside the body (see D4), so it shows cloak more than fist until the rig fits |
| D8 stops when the four cameras leave more than 8% of the vertices unseen | elf 8.2% (hooded cloak) and dwarf 8.4% (beard, horned helmet), both just over the 8.0% gate; the mage, 6.7%, passes. The gate counts before any fill, by design | **open, owner**: raise the gate to about 10% after looking at one painted result, or add painting views (top, back three-quarter) so coverage rises. Not loosened tonight |
| A two-handed weapon cannot be swung with one hand | dwarf, D7: "the weapon-hand grip fails in the attack sequence", shipped on the third try; the axe is modelled welded to both fists and the attack moves only the right hand | **open**: bind the second hand's fist to the shaft and move both hands in the attack (needs a two-hand strike recipe), or refuse two-handed weapons at D0 in words |
| The checklist sent a finished character back to its concept | dwarf at D10: "only one axe is present" (a *two-handed* axe read as two axes), "the asset is static, not an animation" (the clip list read as a visual style), and "relaxed A-pose" judged on a character that walks | `requirements.py`: a number joined to another word describes, it does not count; animation words belong to the motion contract; how the figure is posed is about the picture |
| A light paint over a good base failed as "the paint did nothing" | would have hit every character once the base coat is the mesh's own colours | `bake_surface.py`: that gate applies to a guessed base only |
| The retarget gate failed whenever the user asked for a motion | goblin: `retarget_gate_passed` false, and D7 passes only on true | the gate wants the four standard clips present, not the action set equal to them |

**Where each W6b character stopped (live, 16-17 December, after the fixes).** None reached delivery; each got further than before and stopped on a different limit.

| Character | Reached | Stopped on | What it is |
| --- | --- | --- | --- |
| Knight (longsword, shield) | D1-D10 once, with both requested motions | the D10 judge found the longsword detached on the ground; the regenerated mesh failed D3's visual-change budget | geometry: InstantMesh does not keep a thin sword in the hand |
| Elf (no weapon) | D1-D7 (unarmed motion approved) | D8 coverage 8.2% of vertices unseen, gate 8.0% | gate near miss on a hooded cloak |
| Dwarf (two-handed axe) | D1-D7 on a fresh chain | D8 coverage 8.4%; D7 judge: grip fails in the attack | gate near miss; one-handed attack on a two-handed weapon |
| Mage (no weapon) | D1-D8 (paint retried at 0.8, then 0.9) | D9: sprites too dark (20-26 against 28); the judge saw a purple dress for a red robe | paint drift darker than the concept |

**D4 decision (owner).** Pictures agree with the counts (`train/w6-rigging/compare-w6b/`): the template's wrists and feet fall outside every
body it was given (a fixed slim A-pose against a stocky dwarf: 8 of 21 inside), and SkinTokens fits all five shapes much better. Its bones are
anonymous (`bone_0`..`bone_27`), so neither the retarget nor the director can use it until they carry names. Two ways forward:

| Option | What | Cost | Gain |
| --- | --- | --- | --- |
| A | Name SkinTokens' bones (hips, spine, arms, legs, hands) from its hierarchy and positions, then feed the retarget as today | 1 day, CPU for the naming | joints inside on 3 of 5 now, shoulders on wide bodies still to fix |
| B | Fit the template's landmarks to each mesh (arm length, hip width, stance) before skinning | 1-2 days | keeps one skeleton for everything, including T2's training rigs |

Recommended: **A first**. It uses a model that already fits, and the naming also serves T1's rigs later.

**Reading D2.** Compare its exams with W2 (31 and 36 known, 38-40% new).

| At 80,000 steps and after | Do |
| --- | --- |
| Still rising | Let it finish |
| Flat, and error on seen clips falls while unseen stays | Now data is the limit: more captured people with weapons first |
| Flat, and neither error falls | The model is too small: 60M parameters, same data |
| Known ≥ 46 of 52 | Release candidate: the reserved sentences once, then the owner's blind pairs |

**Dropped:** the wordings-only run (it asked a smaller question than undertraining answers), W7 unless D4 shows bent swords, and
tuning single exam cells such as trot and slither. The orders below are the record; D1 to D5 replace what is open in them.

## Work orders of 16 December, morning (record)

Each order can be handed to one agent as it stands. **Opus** takes what needs judgement (reading results, rules, a new
provider). **Sonnet** takes what is fully specified. Stop at each gate and look at pictures. A missed gate means fixing the
cause, never a blind rerun. One agent per file, one GPU job at a time, one cache build at a time (memory).

| Order | What | Who | GPU | Waits for |
| --- | --- | --- | --- | --- |
| **W1** | Tests for the new data code | Sonnet | 0 | — |
| **W2** | Train T2 on the new cache, two seeds | Sonnet runs it | ~2 h | **owner's GPU go** |
| **W3** | Read W2, decide, pick the release model | Opus | ~0.3 h | W2 |
| **W4** | The exam: tighten the swing rule, fair UniMate row | Opus | ~0.5 h | — (rule), GPU go (row) |
| **W5** | Package the creature dataset and the exam | Sonnet builds, Opus reviews | 0 | W1; W4 for the exam |
| **W6** | Rig a generated character | Opus | 1–2 h | GPU go |
| **W7** | T1, parts only | Opus | ≤ 4 h | W6 showing bent swords |
| **W8** | Publish T2; Kimodo as an optional provider for people | Sonnet, Opus reviews | 0 | W3's gate, owner |

W1 and the rule half of W4 can start now, side by side. **W6 matters most for the product**; W2 to W5 matter most for publishing.
GPU budget: about 9 of 25 hours used since 11 December; these orders need about 4, or 8 with W7.

### W1. Tests for the new data code (Sonnet, CPU) — done 16 December: 1,562 pass, 135 torch tests pass

50 tests in `tests/test_{creature_packs,synth_packs,synth_trails,cmu_styles,release_data,motion_cache_build,package_dataset}.py`, each seen
to fail with its line broken. They found two faults, both fixed: **different animations counted as one** (the average over all joints hid a
limb) and a cache cut short while packing counted as finished. The list they cover:

| File | Assert |
| --- | --- |
| `learn/creature_packs.py` | `read_glb` refuses Mixamo names; an IK foot at the root is hung under its shin; a person whose bind pose lies on its side comes out upright, facing −y, pelvis where the clip starts; a one-bone leg is refused |
| `learn/synth/packs.py` | `one_cycle` cuts two cycles to one; a one-shot returns to the clip named `Armature\|Idle`; `onto_the_floor` never pushes a joint under 0.04 h; `hangs` refuses a body whose hips end 0.3 h up; `mark_repeats` gives two copies one performance name; `person_clip("Duck")` is crouch and weapon idles are unused |
| `learn/synth/trails.py` | a slither's joints follow the head's own track; a landing ends with the feet on the ground; same seed, same clip |
| `learn/curation/cmu_styles.py` | "jump up to grab, reach for, tiptoe" is a reach, not "sneakily"; two-person takes leave; other sources pass through unchanged |
| `forge_motion/release.py` | `unducked`, `renamed`; `examine_rows` with one and with several workers gives the same rows |
| `forge_motion/manifest.py`, `go.py` | parallel and serial caches are byte-identical; `--wordings` refuses exam sentences; a cache cut short is rebuilt, not taken as finished |

Done when the full suite passes (`.venv/Scripts/python.exe -m pytest tests -q`; torch tests also in `t2mf-native/envs/motion`).

### W2. The training run (Sonnet, GPU, owner's go) — running since 16 December, 18:56

**Result, 16 December: both seeds miss both gates.** Known 31 and 36 of 52 (R4″ 39), new sentences 38% and 40% (gate 60%). Full
table in the [training log](training-log.md#runs-since-15-december); `m4-queue/w3_report.py` rebuilds it. Training took 38-39 min a seed.
Next (W3's table, "known under 37 on both seeds"): separate data from sentences with P2a's cache, queued after W6.

The code is frozen in `m4-queue/p2-code`; a 12-step CPU trial ran from cache to checkpoint. The merge fix of 16 December changed the data,
so the selection and cache are built again: the script does that itself (a few minutes), or run `forge_motion.go … --cache-only` first.

1. Check the card: `nvidia-smi` under 3 GB used, and Afterimage idle in WSL. On 16 December it held 23 GB.
2. Start `m4-queue/gpu_queue_p2.sh`, detached. It trains seeds 0 and 1, sits the known and the new-sentence exams, and gives
   R4' and R4'' the same new sentences to compare with. To pause, create `m4-queue/PAUSE`; to resume, remove it and start again.
3. About an hour a seed, estimated from the last run's timings. The faster trainer is unmeasured on the GPU: **record its step time.**
4. Make the GIFs after the run and look at them. Log it in the [training log](training-log.md); report in the owner's format.

This replaces P2a, the run that changed only the sentences. We need a better model, not a separate answer for each cause. Its cache
(`t2-any-words1-3dd5a92086f6`) stays on disk for the one case below that needs it.

### W3. What to do with the result (Opus)

**Gate: new sentences ≥ 60%, known ≥ 37 of 52, on both seeds.**

| Result | Do this |
| --- | --- |
| Passes | Take the seed with more new sentences right. Score it **once** on the 50 reserved ones (`exam_wording --split confirm`). Build the owner's blind pairs against UniMate. Then W8 |
| New 40–60% | List failures by action. A few bad actions: fix their data. Spread evenly: double the wordings (`recaption` common 24, creature 60; CPU) and train one seed |
| New under 40% | The text encoder is the suspect. Pilot a sentence encoder in place of CLIP for 10,000 steps against this run's checkpoint at 10,000 |
| Known under 37, both seeds | The new animals may have diluted people. One seed with `--skip-datasets packs-v1`, and compare cell by cell |
| Known fine, new not better than R4'' | Run P2a's cache once: it shows whether wordings help at all |
| Seeds differ by 5 cases or more | A third seed before any decision |

Never quote the better seed as the score. The 120M model stays off: 27,165 windows is still under its 30,000.

### W4. The exam (Opus)

- **Swing and bite rules. Done 16 December** (`strike-v1`, `bite-v1`, measured on 80–100 windows per action). A downward-only
  swing rule was tried and dropped: real swings are often sideways, and it kept 26–33% of them. Rescored: R4′ 43 → 40, R4″ 39,
  UniMate 27. Other cases still judged by D2.1's any-end rule: four-legged and spider walks, bird and dragon flaps and take-offs
  (those check the wings, not speed); the walks pass on travel, which is their point.
  W2's own exam runs on the frozen code with the old rules: rescore it (`m4-queue/rescore_saved.py`) before W3 compares.
- **UniMate, fairly.** `train/exam-wording-v1/unimate_fair.py` gives it "An object …", as its card asks. It is CPU-only and
  never finished a rig: let it use the GPU, then replace 27 of 52 with the result. No comparison is published before that.

### W5. Dataset and exam packages (Sonnet, then Opus)

**State, 16 December.** `forge_motion.package_dataset` is written and tried on two real clips of each of the 33 creature datasets: rights gate,
GLB, BVH and npz, parquet and JSONL index, attribution, card (`dataset_card.md`), sheets and `verify.py`. **Left:** install `pyarrow`, export
all (~8,000 clips, ~2 GB) after W2's selection is rebuilt, look at the sheets, the owner reads the card, then the exam package after W4.
On the current selection: 7,966 clips from **272 animated or captured movements and 683 procedural variations**, on 1,456 skeletons.

- Creature rows only, from the selection `t2-any-relabel` (`be969232395c`): GLB, BVH, npz and a parquet index. Leave out any row whose
  `rights` forbid sharing it; write `ATTRIBUTION.md` from the rows, not by hand. CC BY authors (Sketchfab, poly.pizza) must be named.
- Say plainly how many **source movements** there are, not only clips. One contact sheet per action. `verify.py` recomputes counts and hashes.
- The exam: rigs, known and new sentences, rules, scorer, baselines. Keep the 50 `confirm` sentences out of the package.
- Both cards are public writing under the owner's name: use his writing skill. Scan for private paths. **The owner uploads.**

### W6. Rig a generated character (Opus) — set up 16 December, queued after W2

SkinTokens installed and hooked into the GPU safety guard (`resources/adapters/skintokens_shim/SETUP.md`). Only **one** earlier
character mesh is usable: the second "goblin" run made a sword. `m4-queue/w6_queue.py` makes four more (knight, elf, dwarf, mage;
realistic proportions), rigs all five with SkinTokens and compares with the template (`resources/adapters/compare_rigs.py`, the training
data's 90%-inside test, with pictures). The template on the armed goblin: 16 of 21 joints inside (left arm and head outside), a fail.

The biggest gap to the vision: 0 described characters delivered.

1. Add [SkinTokens](https://huggingface.co/VAST-AI/SkinTokens) (MIT weights) as a D4 provider, the way the other workers are added. Check the licence
   of its code and of anything it downloads before the first run.
2. Five described characters, SkinTokens against today's template. **Gate: joints inside the mesh on 4 of 5.**
3. Take one described warrior through D0–D10. **Gate: delivered, walking, sword stiff.**
4. If SkinTokens misses, fit the template to the mesh's own landmarks before trying a third model.

### W7. T1, parts only (Opus, only if W6's swords bend)

The rigger now gives the skeleton, so T1 only finds sword, shield and cape. Train on statues rebuilt by the real 3D generator, which v1 and v2
never saw. **Gate on our warrior: sword ≥ 50%, body called rigid ≤ 10%.**

### W8. Publish T2 (Sonnet, Opus reviews)

Package as run 9's was, with T3 inside only if it helps rank T2's tries. The card states the typical score of two seeds, the new-sentence score and the
failures, with GIFs of both. **The owner's go, then he uploads.**

**Stopped, with the reason:**

- A second DPO round on R4′: the first moved one case of 52 and won 46% of comparisons. Sentences are the larger fault.
- The 120M model: it needs 30,000 training windows and we have 27,165. A bigger model would memorise.
- Heading-frame features and the style token: both scored below their control.
- T3 as its own product: see the table above.
