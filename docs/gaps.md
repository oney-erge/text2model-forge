# Gaps found while producing a full game set

On 21 December 2026 the language was used for a complete job for the first time: fifteen animated fighters, a battlefield, a gatehouse in three states, icons and page paintings for a mobile strategy game, on one 8 GB laptop card. This page lists everything that was missing or wrong, what was changed in this repository, and what still needs work. It is written for the next person or agent who picks one up.

Rules for working on this list:

- Fix the shared cause in the engine or the language. Do not add a script, a prompt exception or a branch for one asset.
- A gap closes with a test that fails without the fix, and with rendered pictures when it is about shape or motion.
- Keep the number when a gap is solved, so other pages can link to it. Order of work belongs in the [plan](plan.md).

Status is **Closed**, **Partly closed** or **Open**. "Seen" is what was observed, not a guess.

## What to do next

| Order | Gap | Why first |
| --- | --- | --- |
| 1 | [G9](#g9-bodies-have-no-hands-that-open-or-hold) Hands that point | Hands that hold are there, see [G73](#g73-a-weapon-was-set-into-a-lump-and-nothing-said-which-way-round). A thrown weapon leaves an open hand |
| 2 | [G68](#g68-a-weapon-came-with-a-head-at-both-ends) Weapons with two heads | A fault of drawings that no measurement notices |
| 3 | [G72](#g72-a-hand-that-touches-the-clothes-coarsens-the-whole-figure) Hands grown together with clothes | Solved for long clothes with a `drape` line, not for a short coat |

## From words to shape

### G1. The geometry step used a file with a territory limit

**Status: Closed.**

- **Seen:** the registry called TripoSG 1.5B plain MIT and cleared it for release. Its weights and most of its code are MIT. The file every run used, `triposg/models/transformers/triposg_transformer.py`, carries the Tencent Hunyuan Community License. That territory excludes the European Union, and section 5(c) covers outputs. The autoencoder is MIT but takes its blocks from the same file, and it also loads code of the FlashVDM decoder, which has similar terms.
- **Not a way out:** the other open models with permissive code and weights that were looked at need more than 8 GB.
- **Done:** `resources/adapters/triposg_network.py` holds both networks, written from the paper, the names and shapes of the MIT weights and the MIT files. The Tencent file was run to compare results and its source was not read. The worker loads the weights and nothing else of TripoSG, so nine packages, the checkout of its repository and the stand-in for DiSo are gone from the setup.
- **Checked:** in full precision on the CPU the output of both networks equals the original's in every value. On the card two drawings with the same seeds gave the same mesh files, byte for byte, in the same time. The prepared picture was the same for 60 drawings. Tests: `test_triposg_contract.py`; the ones that need torch are skipped where it is missing.
- **Decided:** the owner of the repository cleared candidate and worker for release on 22 December 2026. The licence of a mesh now follows its candidate in the lineage. Models made before that day used the old file.

### G2. No route from words to a fighter that looks drawn

**Status: Closed.**

- **Seen:** the armour kit builds every shape from code. The results were clean but looked like toys, and more code per creature did not change that. The reference route (`construct`, `reconstruct`, `build-reference`) needs about 24 GB, gated weights and many manual steps.
- **Done:** the language has `style`, `sculpt` and `landmark`. `program sculpt` draws and models each part with local models and `program preview --art` compiles them with the same slots, strikes and timing as before. Code: `sculpting.py`, `embody.py`, `projected_paint.py`. Tests: `test_sculpted_fighter.py`.

### G3. Generated parts had no size, grip or shared look

**Status: Closed.**

- **Seen:** a picture has no scale. Swords came out as long as their owner, hands held blades, and each part had its own painting style.
- **Done:** `sculpt` takes metres, `grip` and `roll`. `style` is one line for the whole program.
- **Watch for:** `style` reaches weapons and trees too. With "big hands and feet" in it, every shield was drawn with a person behind it. With "dirty cloth" in it, a sword came in a cloth sheath. Words about bodies belong in the body's own line or in `dress` ([G29](#g29-figures-of-one-game-did-not-look-like-one-game)). The docs say so, but nothing checks it.
- **Found later and fixed:** a style that named steel and leather put pieces of armour on a drawing of grass, leather straps on a gravestone and paint on a stone statue. `setting` is a second line for scenery and flat materials.

### G4. The style line could not be shared between programs

**Status: Closed.**

- **Seen:** seven fighters and a set need the same `style` text, copied into every file. One edit means eight edits and eight chances to drift.
- **Done:** `include "FILE"` puts the lines of another file in place. The revision covers the lines themselves, so moving them to a shared file changes nothing and needs no new drawings. Pasted source in Studio cannot include files.

### G5. Surfaces neither drawing shows

**Status: Partly closed.**

- **Seen:** TripoSG returns shape without colour. Painting each vertex gave soft, blurry results on large objects: 60,000 faces on a 7 m building leave about 5 cm between samples. It also needed a special shader in every engine.
- **Done:** the front and back drawings are now the texture itself, and what they do not show is stored in small cells of the same picture. The GLB is ordinary and needs no custom shader.
- **Done later:** the sides of a body only repeated the colours around them, and coloured light on the rim of a drawing turned half a steel helmet blue. A side drawn from words would not fit the model, so `sculpt` starts it from a picture of the model itself (`look` in `projected_paint.py`, `finish` in `sculpting.py`). The painter takes any number of drawings, each with its angle.
- **Done for equipment:** where a model has the same outline from the side as from the front, as a mace, a maul or a lamp has, its front drawing is also used there. The sides of flat blades still take the colours around them.
- **Done after that:** a set piece is painted from the height of the camera in the same way ([G35](#g35-set-pieces-had-no-paint-where-the-camera-looks)).
- **Still open:** undersides, and what neither the camera nor a drawing sees. There is no clean UV layout in what `preview` writes, so that texture is hard to edit by hand. The lighter files of a `model` line have one ([G8](#g8-meshes-are-heavy-and-have-no-lower-levels-of-detail)).

### G6. A single picture can disagree with the shape

**Status: Partly closed.**

- **Seen:** the back view is sometimes drawn as a mirror image of the front, and the outline of the drawn back never matches the model exactly.
- **Done:** the painter compares both directions with the body's outline and reports `front_overlap`, `back_overlap` and `back_mirrored`.
- **Found later and fixed:** a model that was older than its drawing was painted with the new one without a word, and its fists and shoulders hung out of the paint. That is now refused, and `sculpt` has to run again.
- **Still open:** no local correction of misaligned paint. `multiview_fit.fit_multiview` already moves pictures onto shapes for the reference route and could be reused.

### G7. Specks of backdrop become objects

**Status: Closed.**

- **Seen:** a gap of a few pixels inside a closed fist kept its green backdrop. The geometry model turned it into a dagger. The old test only looked for strong backdrop colour and missed washed-out pink.
- **Done:** `close_gaps` compares hue and ignores strength. Dark cloth of a similar hue stays. A test covers both.
- **Found later and fixed:** a flame or a gem lights the backdrop around it, and that glow stayed as a green halo. The same step now cuts it away, unless the subject itself has the colour of the backdrop.
- **Found later and fixed:** a tree on a magenta screen came back with magenta leaves deep inside its crown. `without_spill` lowers the backdrop's own colour channels to the level of the others everywhere on the subject, and opens the places where the backdrop itself shows, such as between the spokes of a wheel.

### G36. Crumbs of the reconstruction moved what a hand holds

**Status: Closed.**

- **Seen:** a crumb ten centimetres long floated in front of a pike. It counted as part of the outline that the grip is measured from, so the pike hung 25 cm beside both hands in every frame.
- **Done:** a loose piece that is further from the rest than it is long is dropped. Separate pieces that belong together, such as the plates of a shield or two gravestones, lie closer than that. Code: `_belonging` in `embody.py`. Test: `test_sculpted_fighter.py`.
- **Found later and fixed:** a bent rod hung in the air behind a shield. It was longer than its distance to the board, so the first rule kept it. A loose piece now also has to touch the thing or be seen in one of its drawings. Test: `test_a_hook_in_the_air_behind_a_shield_is_not_part_of_it`.

### G37. Dust beside a drawing squeezed its paint

**Status: Closed.**

- **Seen:** the glow of a lantern left faint specks on the backdrop. They survived the cut-out and made it half as wide again. Paint is fitted to the model by this outline, so all of the lantern's paint landed in its middle.
- **Done:** loose specks that are further from the drawing than they are long are removed, the same rule as for crumbs of a mesh ([G36](#g36-crumbs-of-the-reconstruction-moved-what-a-hand-holds)). Code: `without_dust` in `sculpting.py`. Test: `test_sculpted_fighter.py`.

### G8. Meshes are heavy and have no lower levels of detail

**Status: Closed for figures and set pieces. Open for clean edge loops.**

- **Seen:** the extractor returns about 1.2 million faces for a body. They are reduced to 120,000 (`[sculpt].body_faces`). That is right for baking sprites and far too much for hundreds of real-time characters.
- **Done:** a program with `model 20000 levels 3 texture 2048` leaves as GLB files that an engine can draw many times. Each level has fewer triangles, a new UV layout, the paint of the full model baked onto it and a normal map for what the triangles no longer show. A figure keeps its skeleton, the skin weights follow the new surface, and every phase is a clip of its own. Code: `models.py` and `resources/blender/build_program_models.py`. Tests: `test_real_time_models.py`. Why it is built this way is in [the design](design/real-time-models.md).
- **Checked:** every level is compared with the full model from four sides, at the size on the screen that it is meant for. A level whose outline or paint differs too much stops the build. `compare.png` shows full model and levels side by side.

  | Measured on the processor of an RTX 3080 Laptop, 23 December 2026 | Full | Level 0 | Level 1 | Level 2 | Time |
  | --- | --- | --- | --- | --- | --- |
  | An archer with his bow and seven clips, triangles | 149,760 | 19,862 | 6,864 | 2,312 | 45 s |
  | A scanned boulder, triangles | 66,122 | 8,000 | 2,800 | 980 | 21 s with a second stone and the downloads kept |

- **Tried and changed:** unwrapping by angles gave the front of a body much more texture than its back and left an arm black. Blender's newer method broke on parts shaped like a ring. The surface is now cut by the six directions it faces, rings are opened first, and a piece that still comes out folded is laid flat by projection. An average over the whole picture passed the black arm, so the paint is judged by its worst area.
- **Found on a guardian with a cape:** 659 edges of his model belong to more than two triangles, and the reduction cannot collapse those. His first level is right, the lighter ones are refused. Taking the mesh apart at these edges first made the second level right and tore the hood of the first, so that was left out.
- **Still open:** the triangles come from a reduction and follow no edge loops. That is fine to draw and hard to edit by hand. The retopology workers are still not connected.

## Rig and motion

### G9. Bodies have no hands that open or hold

**Status: Partly closed.**

- **Seen:** the drawing asks for closed fists, because open hands came out with fused or missing fingers. The weapon's grip passes through the fist instead of being wrapped by it. No sculpted body can point, throw or let go.
- **Suggested first:** replace the generated hand with the editable hand of the character route (`anatomical_hand.py`, `grasp.py`), scaled to the measured wrist and painted from the drawing. That hand was tried: closed around a shaft its palm is as thin as paper and its thumb stands away, it takes shafts of a few sizes only and it has no posture for a string.
- **Done:** `hands with fingers` builds hands that hold, see [G73](#g73-a-weapon-was-set-into-a-lump-and-nothing-said-which-way-round).
- **Done for what is thrown:** the hand has a shape `open`, which it has from the contact of a `throw` or a `hurl` until it holds the next one.
- **Still open:** pointing, and letting go of anything else. A hand has the shapes `grip`, `hook`, `rest` and `open` and changes from one to the other within one picture.

### G10. Joint finding was trained on ordinary people

**Status: Closed for upright bodies with two arms and two legs, and for bodies that stand on four legs with a neck, a head and possibly a tail. Open for wings, more legs and riders.**

- **Seen:** the pose detector failed on closed helmets and goblins.
- **Done:** `embody.measure` reads joints from cross-sections of the A-pose. It has no training data and works on helmets, goblins and ogres. `landmark` lines correct it. A body whose arms touch it is refused with a reason.
- **Found later and fixed:** the body's middle line came from the median vertex. Generated meshes put more vertices on the detailed side, so whole skeletons sat 6 to 11 cm off centre and the weight solver treated a hand as part of the hip. The middle now comes from cross-sections, which do not depend on mesh density.
- **Found later and fixed:** the shoulder was placed just above the point where the arm leaves the trunk. Shoulder plates hide that point, so on every armoured body the joint sat at the elbow, at 61 to 66 % of the height instead of about 79 %. Arms were half as long as drawn, only bent below the elbow, and two-handed weapons could not be reached. The joint now comes from the top and the width of the shoulders. On goblins a leg could also be taken for a hand. A test body with plates, a skirt and spikes covers this.
- **Seen later:** `anatomy.py` could describe four legs and a tail, but nothing measured them from a generated mesh, so no animal went from words to sheets.
- **Done later:** `stands on four legs`. `bodies.py` holds the description for both kinds of body: a trunk with a main axis, limbs that stand under it and carry it, one end with the head and the other possibly with a tail. A level rises from the floor, and what stands apart under it are the legs. The same rule finds the two legs of an upright fighter. The end with more of the trunk beyond its legs holds the head, and the model's own front has to say the same. If they disagree, the body is refused and the message writes out a `landmark body head` line for either end. The neck and the tail are followed through the body with the distances of the weight solver, and the skin is bound by `segment_weights`, which takes any bones. No kind of animal is named and nothing is learned from examples. Legs that touch, a tail or a muzzle on the ground and a leg far shorter than the others are refused with what to draw differently. The numbers are in `[bodies]` of `profiles/base.toml`.
- **Done later:** one rule for steps. `footfall.py` holds what the stride of a fighter did: a leg stands while the body passes over it, then lifts and reaches forward, and each further pair of legs steps a set share of a cycle after the pair behind it. A quarter gives a walk and a half a trot. The fighter's stride now calls it for its one pair and gives the same numbers to the last bit. An attack is a strike with the head, written with the words of a blow ([G13](#g13-attacks-come-from-hand-written-curves)) and timed by the same rhythm.
- **Kept apart:** the measuring and the poses of an upright fighter were not moved onto the general description. Their output had to stay the same to the byte, and arms, hands, weapons and stances have no counterpart on four legs. The two kinds of body share the step rule, the rhythm of a blow, the recording of a clip, the skinning, the paint and the weight solver. Each has its own measuring and its own poses. A centaur or a body with six legs needs the general description to take over both.
- **Done later:** `portrait` for any body. It was refused on four legs because it was cut from the drawing the model is made from, which shows a flank. It is now cut from the drawing that looks the body in the face, whichever that is, and reaches below a muzzle that hangs in front of the chest. The wolf, the boar and the horse each show their whole head. `test_its_portrait_is_cut_from_the_drawing_that_shows_its_face` and `test_a_portrait_shows_the_head_down_to_the_measured_chest` cover it.
- **Tried and changed:** a sheet with two sides, as for a fighter, came back with the same three-quarter view twice on three seeds. An animal is now drawn once. Its other flank is the mirror image, and the views from ahead and from behind are worked out on the model as in [G5](#g5-surfaces-neither-drawing-shows). The first rule for legs took the last level at which four pieces stood, and counted a tail on the ground as a leg once two legs had met. There now have to be four from the floor up. The first walk lifted standing feet off the ground at both ends of a step, because a leg is only so long. Each end of the trunk now comes down as far as its legs need, which also keeps a lunge from dropping the body flat.
- **Checked** on a wolf (seed 12), a boar (seed 23) and a horse (seed 42), each from one drawing by Z-Image Turbo and one model by TripoSG, at the first attempt and with no landmark line. All three seeds drawn for each had four legs apart. The wolf came out facing its front, the boar and the horse lying across, where the shape alone found the head. All three read as their animal in all eight directions and are painted on every side. Walk and trot plant their feet, the attack sits back and lunges with the head first, and all die on their side. Measuring takes half a second and compiling six. Faults: the jaws do not open. The hind legs fold flat under the body while it gathers for a lunge, so a horse sits back like a dog. The legs stay stiff in death. At a trot the skin of the horse's flank is pulled along where the hind leg swings forward. The wolf's tail bends only in its lower half, because the upper half lies against the rump and is taken for body. The horse's tail came long although the words asked for a short one.
- **Found later and fixed:** an animal is often drawn looking at whoever sees it. The joints of its neck and its head were put in the middle of the body, but the skin stayed turned, so a wolf ran and bit with its face to one side and could not be told for a wolf from the front. The neck, the head and the nose are now measured where the model has them, the skin is bound to them there, and then the neck and the head are turned about their joints to where the body goes. The report says how far they looked aside (`looked_aside`). The wolf had turned its neck by 18 and its head by 40 degrees, the boar by 17 and 25 the other way. Nothing is drawn or modelled again for it.
- **Tests:** `tests/test_four_legs.py`, on bodies made of capsules with fur, a lowered head, a head turned aside, a thick tail, no tail, joined legs and a tail on the ground, turned every way. `test_an_upright_figure_keeps_its_program_its_joints_and_its_moves` holds an upright fighter to the numbers it had before.
- **Still open:** wings and more than four legs. A tail end heavier than the head end needs a line from the program. A rider or a saddle bag, since the kit's equipment needs hands. `march`, `block`, `temper` and `trail`. `sprites.json` has no `tip_m` for a bite, because the renderer takes it from a held weapon. Gaits other than walk and trot, such as a gallop. A head that turns to where it bites.

### G11. No check looks at a generated picture or fighter

**Status: Partly closed.**

- **Seen:** the command reports `needs_review` for everything. A wrong drawing (a person behind a shield, red skin, a string on a bare bow) is only caught when someone looks.
- **Done:** three faults that can be measured are handled without a person: weapons drawn upside down are turned, ground under the feet is cut away, and a blade with its crossguard in the middle is refused and drawn again from another seed (`[sculpt].redraws`). `program compare` measures whether finished figures belong together.
- **Done later:** faults of meaning. `must PART "FACT"` says what a drawing has to show, `sculpt --review` asks the local vision model and draws again after a clear no. Code: `reviewing.py`, on top of the existing `asset_judge.py`. On 64 facts about our own drawings the 4B model was right 61 times, at 2.8 s each. Skin colour, a missing hood or a stray flame are caught. A sword with a blade at both ends is not, so that stays a measurement on the outline.
- **Done later:** `program build` runs `program compare` on the figures of a pack and names the ones that do not belong ([G50](#g50-a-game-needed-scripts-of-its-own-between-the-forge-and-its-engine)).
- **Done later:** the lighter files of a `model` line are compared with the full model, and a level that lost too much of its outline or paint is refused ([G8](#g8-meshes-are-heavy-and-have-no-lower-levels-of-detail)). That compares a model with itself. It does not say that the model is good.
- **Done later:** the finished sheets are looked at for pieces that touch the figure nowhere and for a single frame that does not belong ([G65](#g65-nothing-looked-at-the-finished-figure-for-lost-pieces-and-single-wrong-frames)).
- **Still open:** stretched skin and a hand inside the body are not found, because they do not change the outline.

### G12. The weight solver was slow and leaked across gaps

**Status: Closed.**

- **Seen:** binding one body took 280 s on the CPU. 240 s went into `geodesic_field`, which swept the whole voxel box about ninety times for each of twenty joints. A first separate solver written for sculpted bodies was faster, but pulled the skirt and belt pouch along with the hands.
- **Done:** distances come from Dijkstra's method on the solid cells only, equal to the old ones bit for bit. A whole fighter now compiles in about 15 s. The separate solver was deleted: `solve_weights` was taken out of `bind_skin`, and sculpted bodies use it with `volume-local`. The leaks went away. Blender's Python has no SciPy and keeps the slow path.

### G13. Attacks come from hand-written curves

**Status: Partly closed.**

- **Seen:** the weapon chose one of five attacks and a program could not ask for another. There was no way to show a fighter losing balance, and the old walk took small stiff steps.
- **Done:** `strike PHASE NAME` offers eleven attacks. `stagger` and `march` are new actions. Sculpted bodies have a waist, and the hips lead the shoulders. All of it is solved from targets for hands and feet, so one attack fits a goblin and an ogre.
- **Done later:** a program writes its own attacks with `attack` and `key` lines, and `program attack NAME` prints a built-in one as a start. Six more are built in for polearms, two-handed blades and magic. `stance` keeps both hands on a weapon between attacks, or stands a staff beside the body.
- **Done since:** nobody has to choose numbers any more. `attack NAME from high to ground both step weight 0.9` describes an attack by its path, and `blows.py` finds the poses. `temper` gives a figure its own way of moving through every action. `program ask` turns plain words into these two lines with the local model. Tests: `test_armour_combat.py`.
- **Still open:** the paths are single blows. Combinations, spins and kicks still need key lines. The learned models described in the plan do not make armed attacks yet. Authored `motion` and `beat` lines also do not drive this kit.

### G14. No cloth on sculpted bodies

**Status: Partly closed.**

- **Seen:** capes are refused. Skirts and tabards are part of the body's surface and bend with the thighs like rubber.
- **Seen later:** a robe, a coat or hide that touches the arms in the drawing is one surface with them. When a figure raises both arms, it stretches like the skin of a bat between arm and trunk. A priest in a wide robe shows it in `invoke`, and a creature whose arms hang against its back plate shows it in `leap`. The figures in fitted plate and leather that were looked at do not.
- **Cause:** the method and not the model that makes the shape. A robe comes out as a thin shell around whole, round legs with air between them. It was bound to the legs because nothing else was there to carry it.
- **Done:** `drape body` cuts the shell off the legs and the hands off the shell, hangs it on 12 chains of joints and works out once how it swings. Without the line nothing changes. Code: `drape.py`. Tests: `test_drape.py`.
- **Checked:** four figures of a game, with a long robe, a skirt that is open in front, a robe with a cape and a torn one, walking, striking, standing and falling, each from two sides beside the old version. None needed a number of its own. Six figures without the line came out the same to the byte. In a wide run of the test figure 1.2 in a hundred points of the robe's outer side are inside a leg for a moment.
- **Not the solver of `articulation/physics.py`:** it moves loose sheets such as a cape and records every point. It knows no shape that the cloth returns to, and its result cannot be played as turns of joints. Both use the same `push_out` for the legs.
- **Still open:** a cape above the waist moves with the back. A cape as a part of its own is still refused on a sculpted body.
- **Still open:** cloth does not touch what is held, so a wide robe can go through a shield that hangs low.
- **Still open:** from one phase that repeats straight into another, such as from `idle` into `walk`, the cloth changes at once. Every other pair goes over in a fifth of a second.

### G15. Fighters do not react to each other

**Status: Open.**

- **Seen:** a strike ends where its curve ends, whether or not something is there. Contact time is reported (`contact_s`), so a game can line up effects, but shields do not move on impact.

### G25. Skin over a wrist was twisted like a rigid part

**Status: Closed.**

- **Seen:** the armour kit's hands are rigid pieces, so its attacks turn them by as much as 170 degrees. On a sculpted body the skin between hand and forearm collapsed into a thin strand.
- **Done:** a sculpted fist stops at what a wrist can do, and the weapon turns inside the fist for the rest. Aim and contact stay the same. Tests cover both.
- **Still open:** the handle can slide a little inside the fist at the extremes. G9 would hide that.

### G26. A shield sat at a guessed distance from the arm

**Status: Closed.**

- **Seen:** fists went through the shield on wide bodies, and it floated on thin ones.
- **Done:** the compiler measures the forearm and fist and moves the shield out until its inner side is clear.
- **Still open:** seen from the side a shield stands up to a hand's breadth before the fist. It leans against the forearm at one fixed slope and hangs at one fixed place (`MOUNT` and `_equip`), so it touches the arm at one point and leaves it everywhere else.
- **Measured:** a round shield as deep as a bowl touches the fist with its rim and could sit 12 centimetres closer if the fist were behind its middle. For three shields that are nearly flat, moving them along their face gains 1 centimetre at most. There the slope has to follow the arm.

## Sets and pictures

### G16. A set could only hold shapes from code

**Status: Closed.**

- **Seen:** the diorama kit had one kind of forest and one camp.
- **Done:** any static part can be sculpted and then placed with `place` or `scatter`. Copies share one mesh. `picture ... surface` paints the ground, and the road is blended into it. Code: `scenery.py`. Tests: `test_scenery.py`.

### G17. A set is always one straight road

**Status: Closed for drawn sets.**

- **Seen:** the ground is a fixed 12 by 38 m strip and the road's path is a formula in `diorama.py`.
- **Done:** `size WIDTH LENGTH` gives a drawn set its ground, and `path WIDTH X Z X Z ...` its road through any number of points. The road is painted along the path, and `scatter` measures from its edge wherever it goes. A copy that would stand inside a bend, nearer to the next stretch than asked, or off the ground, is tried again somewhere else. A program without these lines keeps its bytes. Code: `Road` in `scenery.py`. Tests: `test_the_ground_has_a_size_and_the_road_a_way_of_its_own`.
- **Rendered:** a valley of 18 by 26 m whose road runs through five points, with 89 placed and scattered things, built by `program build` from one program.
- **Still open:** one road for each set, with corners and no curves. The kit's own meadow from code keeps its strip.

### G18. No way to make a damaged version of the same building

**Status: Closed.**

- **Seen:** intact, damaged and destroyed gatehouses are three drawings from similar words and the same seed. They resemble each other, but towers and doors do not line up exactly.
- **Done:** `base PART from "FILE" keep F` starts a drawing from the part of another program. With 0.2, stones, towers and banners of a gate line up while its roofs burst and its door burns. With 0.12 the towers lose their roofs and the door is gone, and it is still the same gate. Above 0.4 too little changes. The model of a ruin keeps the scale of the whole building. Below about 0.11 nothing of the base is left, because the drawing model runs eight steps and cannot skip less than one.

### G27. Things are drawn with what usually comes with them

**Status: Closed for bows. Open in general.**

- **Seen:** a bow always came with a string and an arrow, whatever the words said. Asking for "a bare stave" or "a crescent of wood" gave horns and scythes. A "tower shield" came with a tower, and some shields came with a warrior behind them. The drawing model takes no negative prompt.
- **Done:** a `recurve` part is drawn as an ordinary bow. `without_lines` then removes everything thinner than a stave, and the kit adds its own string and arrow, which move.
- **Found later and fixed:** the geometry of a side view curved the limbs up to 9 cm out of their plane, so the string hung in the air beside both tips and the grip lay next to the fist. A bow lies in one plane, so the fit now takes this bend out. A test holds both tips and the grip to the string and the fist.
- **Done later:** one line in a shared file, `must all "FACT"`, asks the local reviewer about every drawing of a set. A cart track through a graveyard had come out as asphalt with yellow lines. Asked whether everything in it could exist in the Middle Ages or in a fantasy tale, a 4B model refused that drawing and passed ten good ones. Asked whether a drawing "belongs to dark medieval fantasy" it was unsure about seven of the ten, and "free of anything modern" refused four good ones. So the fact has to name what is allowed. Test: `test_set_consistency.py`.
- **Tried and left out:** choosing one object out of a drawing by its name with local models. Grounding DINO base finds a name such as "a shield" and SAM 2.1 small draws its outline. What stood outside was painted over with the backdrop and the drawing was cut out again. Both are Apache-2.0 for code and weights ([Grounding DINO](https://github.com/IDEA-Research/GroundingDINO/blob/main/LICENSE), [SAM 2](https://github.com/facebookresearch/sam2/blob/main/LICENSE)), need no account, take 1.1 GB and ran on the CPU in ComfyUI's own Python in about 13 seconds for each drawing. An `only PART "NAME"` line asked for it. It worked from end to end, but it damaged good drawings, so none of it is in the engine.

  | Real drawings | First set, the rules were made on it | Second set, new words, rules fixed before |
  | --- | --- | --- |
  | Came with company | 15 | 11 |
  | Only the thing was left, and whole | 6 | 4 |
  | Something wrong was left | 2 (an axe with a second head, a banner without its pole) | 2 (a hammer with a hand on it, a helmet without its horns) |
  | Refused, to be drawn again | 2 | 1 |
  | Stayed as it was, company and all | 5 | 4 |
  | Were good | 23 | 5 |
  | Good ones damaged | 0 | 1 (a hay wagon lost its hay) |

- **Why it fails:** the outline of the named thing was mostly right. What fails is the decision about the rest. A plume, a pole and a load are left out of the outline just as a warrior is, and neither their size nor how well the name fits tells them apart. Leaving everything whole when less than a quarter of the drawing is outside saved the plume and the pole in the first set. The hay was 29%, and boots behind a shield are 14%. A larger limit would save the hay and lose a lantern in a hand (29%). It would also be fitted to these drawings.
- **Also tried:** the words of the program in place of a plain name cut the hilt off the sentinel's sword and left only the painted wolf of a banner. Naming the parts as well ("a banner", "a pole") lost the crossbar, sacks from a cart and the handle of a flail. LLMDet with SAM 2.1 took a whole figure for the shield. Grounding DINO tiny with the first SAM drew worse outlines. Florence-2 large took over two minutes for a picture on a busy CPU. SAM 3 was not tried: its licence forbids some uses, can be changed later and needs an approved download.
- **Still open:** something has to say whether the rest is a stranger or a part. One lead: asked whether a drawing shows "a shield and nothing else", held by nobody and standing on nothing, the 4B reviewer refused all 15 drawings of the first set that came with company, but also 11 of the 23 good ones. As a check in front of the outline it would still have let a banner lose its pole. The other way round, naming what has to go ("a warrior"), was not tried. Until then, describe the look and avoid names that carry a scene with them, and let `--review` refuse the drawing.

### G28. A repeating surface has marks that show the repeat

**Status: Closed for ground.**

- **Seen:** `picture ... surface` is asked for an even spread, but the drawings came with cart tracks, a corner of grass or one large rock. Any such mark shows up at every repeat.
- **Done first:** the ground was mixed from two turned and mirrored copies. That hid the edges, but every pebble stood beside its own reflection, and half of them were lit from the wrong side.
- **Done:** the ground is joined from patches of random places in the drawing, each cut along the line where it differs least from its neighbours (image quilting, Efros and Freeman 2001). Nothing is turned or mirrored. Code: `_quilted` in `scenery.py`. Test: `test_scenery.py`.
- **Done later:** interface frames are cut from the evenest part of a drawing (`calm` in `framing.py`). A plate of iron had come with scrollwork in its corners, which showed on every button.
- **Still open:** one large mark in the drawing still comes back, now at irregular places. Someone has to look at a few seeds and choose. Measuring how much one part of the drawing differs from the rest would allow an automatic choice.

### G29. Figures of one game did not look like one game

**Status: Partly closed.**

- **Seen:** one shared `style` line kept the way of painting together, but not the figures. Each body was described alone, so two soldiers of one garrison wore different metal and different blues, and one drawing came out much lighter than the next.
- **Done:** `dress` holds what a group has in common and reaches bodies only. `tone` holds light, contrast and colour strength of every drawing to one range before it is painted on. `light` puts figures and scenery under the same lamps. `glow` gives one ember colour to all. `program compare` measures the finished set and names the odd one out, by its paint and by the size of its head and shoulders. Code: `toning.py`. Tests: `test_set_consistency.py`.
- **Still open:** proportions are measured but not corrected. Height is exact, while head size and shoulder width come from the drawing. The measured joints would allow a `build` line that scales a head or a trunk.
- **Done later:** a shared motif, such as one crest on every shield, came out a little differently each time. With a shared `base`, every shield starts from the same drawing.
- **Done later:** a pack names the programs of one game, so `program build` knows the set and compares its figures on every build.
- **Found later and fixed:** the comparison took the first sheet of every set. For a figure with a large view for a menu that is a picture at three times the scale, so the seven figures without such a view were named as too detailed, and the picture showed them as dwarfs. A set is now measured on a sheet that shares the camera of the others, and `one_scale` is false when it has none. Over 27 figures none is named now. Test: `test_comparison_names_the_set_that_does_not_belong`.

### G30. A long description loses its beginning

**Status: Closed.**

- **Seen:** in long body descriptions the general words win. "Heroic broad proportions" and a group's `dress` turned a small goblin with green skin into a large pink-skinned brute, although both were in the text. Putting the creature, its size and its skin first and naming the skin's colour for each body part helped.
- **Done:** a program marks the few facts that matter, for example `must body "The skin is green"`, and `sculpt --review` checks them on the drawing ([G11](#g11-no-check-looks-at-a-generated-picture-or-fighter)).

### G31. Nothing in the language could make an interface

**Status: Closed for frames and page paintings. Open for lettering.**

- **Seen:** panels, buttons and bars were drawn by code in the game and looked like another game than the figures. A drawing model does not help directly: its frames are never straight, and their corners differ, so they cannot be stretched.
- **Done:** a `frame` line cuts exact frames out of two drawn materials, with one light for the whole interface. `picture ... scene` paints a tall page. Code: `framing.py`. Tests: `test_framing.py`.
- **Done later:** `frames.json` is a list of frames with their names, so a strict reader loads it ([G51](#g51-a-game-engine-could-not-read-the-manifests-as-they-were)).
- **Still open:** titles are set in an ordinary font. Drawn lettering would need a check that the words are spelled right.

### G32. One figure could not differ from its group

**Status: Closed.**

- **Seen:** a shared file said how a war band moves. When its goblin should be lighter on its feet, a second `temper` line was refused.
- **Done:** what a program says about itself wins over what it includes. This holds for every line that is said once, such as `style`, `dress`, `tone`, `light`, `glow`, `stance`, `temper`, `trail` and `camera`.

### G33. A blow left nothing in the air

**Status: Closed for blades and for effects that move as one picture. Open for matter that is replaced.**

- **Seen:** on small sprites a fast blow is over in two frames. The game laid one fixed arc over every heavy attack, whatever the blade did.
- **Done:** `trail #RRGGBB` draws the streak from the weapon's own path, for all directions, and keeps it apart from the figure's outline. Code: `Trail` in `render_program_sprites.py`. Test: `test_program_sprites.py`.
- **Found later and fixed:** the streak of one thrust swept over the fighter's head. A rotation can be written with two signs, and the exporter changed the sign between two keys. Blender blends the numbers, so any frame that fell between those keys could show a wild pose. Tracks now keep their sign (`animate` in `kit_mesh.py`).
- **Found later and fixed:** for days no figure had a streak at all, and nothing said so. A sheet got a camera of its own, and since then the way of the blade was measured before the figure stood in the scene, where Blender does not move it. The figure stands in the scene while it is measured, a sheet counts the frames that show its streak, and none is a fault. A streak also ends with the last pose of its blow now, because a heavy weapon came back almost as fast as it struck. Tests: `test_a_streak_that_no_frame_shows_is_told`, `test_a_blade_leaves_a_streak_without_an_outline`.
- **Done later:** a game colors its effects itself, and one flame has to point along its flight. `finish PART ... tint LIGHT` writes an effect as shade, share of light, heat and shape, filled up to a clear rim, and `turn` now also leans an effect. Before, a script in the game did both with a number for each effect. Tests: `test_an_effect_leans_and_leaves_its_color_to_the_game`.
- **Seen later:** `picture PART effect` gave one still picture for each effect. The game moved it with code of its own: it scaled, faded and slid the picture, with its own numbers for each effect.
- **Done later:** a `life PART SECONDS FPS [loop]` line says how long an effect lives and what it does in that time: `flow`, `drift`, `grow`, `spin`, `fade` and `flicker`, in metres, seconds and directions. The motions add up and none of them knows what the picture shows. A flame is a flow with a flicker, a blast grows, streams outwards and fades, and a whirling gate or a healing glow are other combinations of the same six. A flow leaves the shape where it is and lets whirls travel along it, which bend it more the further they are from its source. What grows or drifts starts fast and comes to rest. The frames are worked out from the still on the CPU: seven effects of nine to twelve frames at 256 pixels took 21 to 27 seconds together. `program build` delivers one sheet for each effect in a `sprites.json` like a figure's, so the Unity reader plays it without a second format. The manifest got no new field: a sheet of an effect has no `direction`, and the reader names its state after the effect. `finish ... tint` and `turn` hold for every frame. A loop closes: its whirls pass a whole number of times, and what grows or drifts in it returns. Code: `effect_motion.py`, `Life` in `program.py`, settings in `[effects]`. Tests: `test_effect_motion.py`. Example: [things.forge](../examples/asset-language/pack/things.forge).
- **Looked at:** seven drawn effects as contact sheets on a dark and a light ground. The flame burns: its foot stands and its tongues lick and change. The blast, the sparks and the shock wave spread and die away. Smoke rises, swells and thins out. Lightning flashes and goes out. A ring of runes breathes, and turns if asked. From the same drawings a whirl of dust became a turning gate and the shock wave a ring that runs outwards.
- **Found on the way and fixed:** a flow around the middle or to it bent a ring into a triangle and drew a star into a filled middle, because a whirl was as large in the middle as at the rim. A whirl now moves the matter by a share of the room it has there.
- **Tried and left out:** whirls of half the size tore the soft edge of smoke into points, and bent a flame like a ribbon in the wind, so `effects.detail` is 1 and `effects.bend` is small. Thin places that travel with a flow could not be seen at 256 pixels and are gone.
- **Still open:** the matter of the picture is all there is. A flame bends but no tongue tears off and rises, and snow that falls or water that runs is not possible, because new matter would have to come in. That needs a picture that repeats along the flow, or particles. Moving the picture itself along the flow, with a second copy fading in behind it, was thought through and not built: at 12 frames a second a copy has to travel far before it is replaced, so every tongue would show twice.
- **Still open:** the backdrop of a drawing is not quite black. An effect that starts small shows the square of its drawing faintly on a very dark ground. The drawing now ends softly at its edge (`effects.edge`), which hides most of it. The cut of an effect (`by_its_light` in `sculpting.py`) would have to leave that haze out.
- **Still open:** an effect has one life. A fire that catches, burns and dies down would need lives with names. This repository does not start Unity, so the reader's name for a state without a direction is not compiled here.

### G34. A finished set did not say where its lamps are

**Status: Closed.**

- **Seen:** the program placed seven fire baskets, and the game needed the same seven spots to light them. They were typed in a second time by hand, and were wrong as soon as a basket moved.
- **Done:** the manifest of a set lists the foot and the top of every `place` and `scatter` copy in pixels of the finished picture, for each direction (`placed`). Code: `_placed` in `spriting.py`. Test: `test_scenery.py`.
- **Done later:** a set that leaves at another size than it was rendered had these spots scaled by a script in the game. `program build` writes `still.json` beside the finished picture, with the spots, the ground point and the pixels for a metre at the size it has now.

### G44. A later rank had to repeat the whole program

**Status: Closed.**

- **Seen:** soldiers of a strategy game change their look when they rise in rank. A second look of one fighter needed a copy of all of its lines, about forty, to change three. Drawn on its own it came back as another person: other proportions, another face of the shield.
- **Done:** `like "FILE"` takes everything a program does not say from another one. A part with new words starts from the drawing it had there, asked for in exactly the same words, so the first drawing is found and not made again. Facts and corrected joints of the old drawing are left behind. Twelve ranks for six classes were made with three to five lines each. Tests: `test_a_program_can_say_only_what_differs_from_another`. Example: [captain](../examples/asset-language/sculpt/captain.forge).
- **Learned:** for a rank with much less armour than the drawing it starts from, `keep` has to go down to about 0.12. At 0.25 a shoulder plate stayed as a ghost on a poor man's coat.
- **Still open:** a rank of a rank is refused, because its drawing would start from one that has a start of its own. Every rank names the first program.

### G45. Pictures of things needed work after they were cut out

**Status: Closed.**

- **Seen:** 39 items for an inventory were drawn as `picture ... object`. Swords pointed down or came back as thin needles, a dark patch of their shadow hung on the tip, and a burning staff stood in front of an olive disc: the light of the fire on the green screen, too far from green for the key. Everything stood upright and left most of a square tile empty. Each game would have needed a script of its own for this.
- **Done:** an object gets the checks a held weapon always had when its part names a shape. Its cutout leaves the painted shadow behind. Light and shade on the backdrop are found by what they have in common and not by their color: they fade in without an edge, and a painted object has one. The first version of this also ate a dark sleeve and a cloak, whose even cloth touched the cut in one pixel. Now a patch only counts as backdrop if most of it was cut away already. `turn DEGREES` leans the finished object. Tests: `test_an_object_is_cut_out_ready_to_show`, `test_firelight_on_the_backdrop_does_not_become_a_disc`.
- **Done later:** the cut-out was still not the picture a game shows. Its size, the dark rim that the sprites have, the shadow under a gate and the round corners of a spell tile came from a script in the game. A `finish` line says them in the program, and the rim is the one rule that sprites use ([G50](#g50-a-game-needed-scripts-of-its-own-between-the-forge-and-its-engine)).
- **Still open:** glow seen through a closed frame, such as the bars of a lantern, stays. Drawings of bodies and held things still use the older test for a glow by its hue. A wide row of painted flames over a puddle came out with bright green rims in most tries. The cut removes the glow behind a flame but not the narrow gaps between two. Fire that shows what is behind it belongs in a `picture ... effect`.

### G48. A thing that lies on the ground was asked to stand

**Status: Closed.**

- **Seen:** four field works for a road were drawn as `picture ... object`. Spikes and a pit kept coming back with a tall pole in the middle, however the words were changed. The engine added "straight front view, standing perfectly vertical" to every object. A flat thing cannot do that, so the model drew something that can.
- **Done:** `picture PART object ... view above` asks for a thing that lies flat, seen from in front and a little above. The words do not name the ground, because then the model paints some around it. Everything else is drawn as before. Test: `test_what_lies_on_the_ground_is_not_asked_to_stand`.
- **Checked** by eye: no pole in the drawings of planks with spikes, a pit and spilled oil, each with one to several seeds.

### G49. A game could not show what a figure wears

**Status: Closed for color. Open for shape.**

- **Seen:** in a game with loot, a better sword or helmet should show on its owner. A sheet is one flat picture, so the only way was to render every fighter again for every piece of equipment.
- **Done:** `mask red weapon`, `mask green head` and `mask blue body shield` write a second, smaller sheet with the same layout that says how much of each pixel belongs to those parts. A game multiplies its own color or glow with it. The mask is rendered from the same pose, so it is exact in every frame and direction, also where a shield covers half a sword. A region of a sculpted body, such as its head, follows the weights of the skin. Code: `Marks` in `render_program_sprites.py`, `_masks` and `_pack_mask` in `spriting.py`. Test: `test_masks_lie_where_their_frames_do`.
- **Done as well:** `view SHEET ELEVATION PIXELS` gives one sheet a camera of its own, so the page where a player dresses a soldier shows the same armed figure large and from the front, with its masks. Test: `test_one_sheet_can_have_a_camera_of_its_own`.
- **Still open:** another shape of a sword still needs a sheet of its own. Rendering what is held apart from its owner, with the depth of both, would let a game combine any weapon with any body.

### G46. A cast shadow became a hook beside the foot of a weapon

**Status: Closed for held things.**

- **Seen:** things that are drawn standing cast a shadow on the backdrop. Right under them it is almost black, so the key does not find it. On 6 of 35 weapons and shields this rest stayed in the cutout and was modelled with the weapon. A spear became so much wider by it that its paint no longer fitted, and the figure was refused.
- **Done:** a shadow is the backdrop times something less than one. How closely the backdrop of a drawing follows this rule is measured on that drawing, so no color is named. A patch of black steel follows it too, but it borders the object more than the backdrop, and a black band around a haft holds two larger pieces together. Both stay. Code: `without_shadow` in `sculpting.py`. Test: `test_the_shadow_of_a_spear_is_not_part_of_it`.
- **Checked** by eye on 35 weapons and shields: every cast shadow goes, and the largest thing lost otherwise is a dark line along the edge of an axe.
- **Still open:** scenery keeps the older rules, because black twigs and arrows in a wall look the same as a shadow to this one. Words such as "floating upright in the air" avoid most shadows from the start.

### G35. Set pieces had no paint where the camera looks

**Status: Closed for paint. Partly closed for depth.**

- **Seen:** a set piece was painted with its front drawing only. Under a camera 30 degrees above the ground the roofs of the gatehouse, the tops of its walls and the ends of turned fences were a blur of the colours around them. The model had also added a second pair of towers behind the drawn one.
- **Done:** `sculpt` paints a set piece from the height of the program's `camera`, once for each way it is placed, on a picture of the model itself. It is the step that already painted the sides of a body ([G5](#g5-surfaces-neither-drawing-shows)), so it needs no new words. That picture has the camera's own view, so it is used for everything it shows, and the front drawing for the rest. `sculpt ... deep METRES` says how far a building goes back. Code: `views` in `sculpting.py`. Tests: `test_scenery.py`.
- **Still open:** `deep` cuts, it does not reshape. A piece that is guessed too shallow stays shallow, and nothing measures the guess.

### G47. Arms and blades turned over in one frame

**Status: Closed for the cases found.**

- **Seen:** two of twelve new fighters struck without a visible streak behind the blade, and one had a jagged one. The cause was not the streak. Its brightness follows the pace of the blade beside the fastest moment of the figure, and that moment was a jerk of a single frame. Measured on 17 fighters, the arm of an archer turned by 176 degrees between two frames and that of a pikeman by 168.
- **Why:** an aim was blended as three plain numbers. Between a blade drawn back and one struck forward they pass close to zero, where the direction means nothing. The elbow hung from one fixed direction, and the arm turned over whenever a hand went down and back past it.
- **Done:** an aim turns over the sphere, with the same cubic and the same keys. The elbow goes along with the shortest turn of the arm. Two aims that are opposite have no shortest way, so a score has to name a point between them, and a test checks that each one does. "Fast" is the mean pace over the time a streak hangs in the air. Code: `_aimed` and `Actor.arm` in `combat.py`, `Trail` in `render_program_sprites.py`. Tests: `test_an_aim_turns_over_the_sphere_at_an_even_pace`, `test_every_blow_says_which_way_round_it_goes`, `test_an_arm_does_not_flip_over_between_two_frames`.
- **Checked** on 17 fighters. The largest turn of the archer's arm between two frames fell from 176 to 50 degrees, of the footman's from 97 to 41 and of the pikeman's from 168 to 42. The streaks were compared by eye before and after on six of them.
- **Still open:** the flat of a weapon that points straight down can still turn over. The arm of a goblin with a very short upper arm turns by 94 degrees in one frame, 24 more than before.

### G40. The drawing of a set piece was not made from the front

**Status: Closed.**

- **Seen:** a cart, a fallen tree and a heap of rubble were drawn from a corner or from above. The geometry model turns every piece upright and to the front, whatever its drawing shows. The paint was still put on from the front, so 61%, 47% and 52% of the outlines agreed and the paint landed beside its place. The cart and the rubble were refused, with a message that blamed the model.
- **Done:** `sculpt` finds the turn and the height from which a set piece looks most like its drawing. The outlines are compared, and the edges inside them, because a round or a square thing has nearly the same outline from many sides. The place is kept as `drawn_from` in `geometry.json` and both the front paint and its mirrored use on the back start there. Bodies and equipment are drawn straight by their own words and are left alone. A drawing is refused when less than half of its outline fits the model. The share of the surface it covers no longer counts. Code: `viewpoint` in `projected_paint.py`. Test: `test_scenery.py`.
- **Checked** on the 21 set pieces of the game. Fourteen stay straight, among them every wall, gate and gravestone. The others:

  | Piece | Turn, height in degrees | Outline that fits, before | After |
  | --- | --- | --- | --- |
  | Cart | -27, 4 | 61% | 89% |
  | Fallen tree | 33, 12 | 47% | 80% |
  | Rubble | 10, 19 | 52% | 71% |
  | Fir | 33, 12 | 61% | 73% |
  | Bush | -30, 45 | 60% | 69% |
  | Brazier | 0, 12 | 78% | 87% |
  | Stump | -4, 12 | 82% | 89% |

- **Still open:** a drawing in strong perspective has no such place. One rough heap of rubble fitted to 71% at best.

### G43. Cutting off the back of a building took its middle too

**Status: Closed.**

- **Seen:** `deep 1` on two states of a gate left two towers with nothing between them. The wall with the door stands back from the towers, further than the cut, and the rest was then painted as if it were the whole gate.
- **Done:** a cut stays behind everything the front view shows. A loss of up to 2% of that view is allowed, for what is only seen between two battlements. Good cuts of six gates lost 0 to 3.4%, the two broken ones 41% and 47%. Tests: `test_scenery.py`.
- **Seen beside it:** `--tries` together with `--review` drew, skipped the model and left the old one in place without a word. It is refused now, with a reason.
- **Still open:** the size on a `sculpt` line is the height, and the width follows from the drawing. Over five seeds one low gate came out between 1.2 and 1.8 times as wide as high. The line could name both, and a drawing that is far off could be drawn again, as for a sword with two ends.

### G41. Scattered trees hid what the program had placed

**Status: Closed.**

- **Seen:** `scatter` knew nothing about `place`. Thirty firs along a road grew in front of a statue, through a cart and over half of the braziers. The only cure was to move things by hand until the picture looked right.
- **Done:** a scattered copy gives way. It looks for another spot when it would grow into a placed piece or, seen from the program's `camera`, cover more than a quarter of one. The sizes come from the models. Copies that hide nothing stay where they were. Code: `copies` in `scenery.py`. Test: `test_scenery.py`.

### G38. Every figure needed a guess about the size of its picture

**Status: Closed.**

- **Seen:** the `camera` line gave the width and height of the view and the height of its middle. Nobody can know them before the figure has swung its weapon. Fifteen fighters needed fifteen guesses. A pike and a siege maul still left the picture after minutes of work, and most other views were far too large. The line could also not be shared by a set, although its angle and scale have to be the same in all of it.
- **Done:** `camera ELEVATION PIXELS` is enough. Every moment is drawn in the smallest picture that holds the figure in all its directions, and the feet are put in one place afterwards. Finished sheets were always cut to what they show, so nothing else changes. `camera` can stand in an included file. A view with a size stays for scenery that has to line up with a layout. Code: `Stage.cell` in `render_program_sprites.py`. Test: `test_program_sprites.py`.
- **Checked:** the siege-breaker that was refused before is drawn whole. A bowman drawn both ways has sheets of the same size. His frames differ by the half pixel that moves his feet to a whole one.

### G39. Half of every sheet was empty

**Status: Closed for single sheets. Open for one atlas over several actions.**

- **Seen:** all frames of a sheet had the size of the widest one. One swing of a long sword made every frame of that attack as large as the swing. The sheets of a boss held 160 million pixels, 71 MB on a phone after compression, and 41% of that was figure.
- **Done:** every frame is cut to what it shows and has a cell and a ground point of its own in `sprites.json`. The pixels are the same.

  | Figure | One size for all frames | A cell for each frame | Largest side of a sheet |
  | --- | --- | --- | --- |
  | Boss with a greatsword | 159.5 Mpx | 73.0 Mpx | 4004 to 2044 |
  | Pikeman | 38.5 Mpx | 19.5 Mpx | 1952 to 1796 |
  | Shield bearer | 53.0 Mpx | 29.7 Mpx | 2048 to 1960 |
  | Bowman | 18.2 Mpx | 10.9 Mpx | 2016 to 1760 |

  All fifteen fighters together take 354 Mpx. The same frames at one size for each sheet are 574 Mpx, before anything is lost between them.

  Code: `pack` in `spriting.py`. Test: `test_program_sprites.py`.
- **Still open:** every action and direction is a texture of its own. One atlas for each figure would save draw calls. Game engines pack atlases themselves, so this waits for a game that needs it.

### G19. Seeds had to be edited by hand to compare drawings

**Status: Closed.**

- **Done:** `program sculpt --tries N` draws N seeds beside the chosen picture without replacing it.

### G63. A hand closed on the air beside what it holds

**Status: Closed.**

- **Seen:** the pole of a lamp stood 37 centimetres from the hand that carried it, and the shaft of a pike with a pennant 18. In small pictures it looked like a weapon held a little oddly, so the pike was in a finished game.
- **Cause:** the hand closed at the middle of the outline of the thing. That is where the shaft is only while its two sides are alike. A pennant on one side, or a lamp whose model came out deeper than it was drawn, moves the middle away from the shaft.
- **Done:** the hand looks for the shaft. The thing is cut across at the height of the grip, and a piece that runs through at least 0.6 of the length of the longest one counts as a shaft, so a second handle or a tassel does not. If the nearest shaft is within half a fist of the middle of the hand, nothing moves. Otherwise the thing is moved until the hand closes on it, and the report says by how much (`moved_into_hand_m`). Where nothing of the thing is at the height of its grip, `faults` says so. Code: `beside` and `painted_prop` in `embody.py`.
- **Checked:** on 148 things that the figures of a game hold. 145 were held already and keep their place. 117 of the figures were compiled with the old and the new code on one computer: 115 models are the same to the byte, and the other two are the pike and the rod. Three were beside the hand: the lamp, the pike and a rod with a bauble, by 2.6, 2.5 and 0.6 fists. Test: `test_a_hand_closes_on_the_shaft_and_not_on_the_middle_of_the_outline`.
- **Still open:** a shaft that is bent far to the side at its grip is held where it is, and the arm does not go to meet it.

### G64. The drawing was told things that nobody wrote for it

**Status: Closed.**

- **Seen:** the pages of [G66](#g66-faults-were-in-plain-sight-and-too-small-to-see) show every word a drawing was asked for with, and some were written for nobody but the player. "The same goblin who mocks the archers" was one. A "deserter with a longbow" had once come back with a second bow for this reason, and a filter for the names of weapons was the answer to that one case.
- **Cause:** the drawing of a body is asked for with more than its `sculpt` line: the title of the program, and the `style` and `dress` its group shares. The title could not be kept from the drawing, and a shared line could be replaced and not be left out.
- **Done:** `called "WORDS"` says what the drawing is told it shows, and the title stays a title. `without NAME ...` leaves shared lines out, also those that `like` takes over. A program without these lines keeps its revision, its words and its drawing. Code: `subject` in `program.py`, `_left_out` in `syntax.py`. Tests: `test_a_drawing_is_told_what_it_shows_and_not_the_title_of_the_figure`, `test_a_program_leaves_out_what_its_set_shares`.
- **Checked:** the jester was drawn with three seeds under his title and with the same three as `called "Goblin jester"`. All six are good jesters without a bow, so for this title the line made no difference that can be seen. What it gives is a way to say it, without a new filter for the next title.
- **Still open:** the kit has one word for each way to strike, and a thing with another outline has to borrow one. A shovel is an `axe` for its blow. The word is not in the prompt of the drawing, but whoever reads the program is misled.

### G65. Nothing looked at the finished figure for lost pieces and single wrong frames

**Status: Closed for what the outline shows.**

- **Seen:** the check that [G11](#g11-no-check-looks-at-a-generated-picture-or-fighter) left open. A game looked through 167 figures by eye and with scripts of its own to find a shield that floats before the arm, a foot in the air and frames that do not go with the ones beside them.
- **Done:** every sheet says for each frame how much of the figure touches the rest of it nowhere (`loose`), and how much of it is elsewhere in this frame only (`alone`). `faults` puts what is over the limits `loose` and `alone` of `[sprites]` into sentences. Code: `sheet_facts.py`. Tests: `test_a_sheet_says_what_is_loose_and_what_is_elsewhere_for_one_frame`, `test_what_fails_is_said_in_sentences`.
- **Checked:** all sheets of the 167 figures from eight directions, 9,596 sheets in 37 seconds. Three figures have a loose piece, and all three are real faults: a shield, a foot and the tip of a staff. Sixteen have a frame that agrees with neither neighbor, in blows, hits and staggers. Fast blows of light weapons come close to that limit, so this sentence asks for a look and is not always a fault. The limits were set on these figures, so another set may need others.
- **Still open:** a fault inside the outline, such as a hand that goes through a chest, is not measured. A leg that a dark cloak hides makes a foot loose for a moment, and that is told as well.

### G66. Faults were in plain sight and too small to see

**Status: Closed.**

- **Seen:** drawings were looked at as thumbnails on a contact sheet, twenty at a time. Sixteen of 167 figures passed that look and had a fault: a salamander with two tails, a bull with ear tags, a spade with two blades, two broken bows, a statue on its pedestal. They were found when all drawings were looked at again at 300 pixels and more, after the models were made and rendered.
- **Cause:** the forge asked for a look at the drawings and left it to everyone how to do that. The words a drawing was made from were in another file.
- **Done:** `program build --stop-after drawings` draws a whole pack and stops before the expensive part. It writes pages that show every drawing 480 pixels high beside all the words it was asked for with, its seed and the seeds that were refused. `--stop-after models`, `program sculpt --stop-after drawing` and `--tries` write the same pages. A build that has `faults` writes pages with the frame before, the frame and the one after it. Code: `look_pages.py`. Tests: `test_look_pages.py`.
- **Checked:** on the drawings and sheets of a game. The first pages showed the words of [G64](#g64-the-drawing-was-told-things-that-nobody-wrote-for-it) and the holes of [G70](#g70-dark-cloth-was-cut-away-with-the-backdrop), which nobody had noticed in 933 drawings.

### G67. A new measure rendered every figure again

**Status: Closed.**

- **Seen:** adding a measure or changing a limit made every figure of a game out of date, about two hours of rendering for the same pictures.
- **Cause:** what makes the pictures and what only reads them were in one file, and a sheet was compared with the whole file.
- **Done:** `sheet_making.py` makes pixels, `sheet_facts.py` measures them. `made_from` covers the first and `measured_from` the second. When only the second differs, a build measures the finished sheets and starts no Blender. Test: `test_a_new_measure_is_asked_of_finished_sheets`.
- **What it costs once:** the pictures of older builds carry the old kind of `made_from`, so the first build after this change renders every figure one more time.

### G68. A weapon came with a head at both ends

**Status: Open.**

- **Seen:** a spade was drawn with a second blade at its lower end, and again after it had got new words, three drawings in all. It became a pick, which came out right. A hammer stood on a foot of stone.
- **Tried:** the width of both ends beside the shaft, on 147 weapons in use and 92 drawings that were replaced. The narrower end of the three spades is 4.5 to 5.5 shafts wide. That of an anchor, which is right, is 5.7 and that of a staff with a bell 4.3. No limit separates them, so there is no such check.
- **Suggested:** let the local reviewer ([G11](#g11-no-check-looks-at-a-generated-picture-or-fighter)) ask whether the lower end is plain, for the kinds of weapon that have one head. It was not tried on these drawings.

### G69. Every figure is rendered from sides that its game never shows

**Status: Closed.**

- **Seen:** the game shows its soldiers from behind and its foes from the front, three of eight sides and a fourth in some actions. All eight were rendered, packed and kept, because `directions` knew only 1, 4 and 8, and the four of them are the straight ones.
- **Done:** `directions` also takes names, such as `south,southeast,southwest,north`. The order they are written in changes nothing. A set piece is painted from the sides that are named. Code: `sides` in `Camera`. Tests: `test_a_camera_can_name_the_sides_a_game_shows`, `test_a_set_piece_is_painted_from_where_the_camera_looks`.
- **Measured:** one sculpted fighter with seven actions on an RTX 3080 Laptop: 42 seconds and 31 MB with eight sides, 31 seconds and 15 MB with four, 28 seconds and 11 MB with three.

### G70. Dark cloth was cut away with the backdrop

**Status: Closed for new drawings.**

- **Seen:** the shaded side of dark figures ended in tatters. A black skirt lost a strip along its whole length, a round hammer head a bite, a fool's cap its tip. It looked like worn cloth in a dark style, so it was taken for the drawing. The drawings were whole.
- **Cause:** the cutter asks for the hue of the backdrop at any brightness, so that a dim corner of the screen goes too. A real screen is pale. The hue of black cloth beside it is mostly the light that falls on it from there, and the flood ran into it.
- **Measured:** on 933 drawings of a game, 142 had lost more than half a part in a hundred, 64 more than one. Among them are 38 and 11 of 168 bodies, 26 and 15 of 133 weapons. The worst weapon had lost eight.
- **Done:** a dark patch that the flood took is given back when it begins at an edge. Paint has the bright screen within a few pixels all along its outer side, and a shadow has its own half-shade there. Of 1,175 larger dark patches in these drawings, 513 have the screen along at least nine tenths of that side and count as paint. The others are spread evenly from none to nine tenths. They were removed before and still are. What is given back loses the light of the screen. Code: `_shaded_side` in `studio_comfy.py`, used by everything that cuts a drawing out, Studio too. Tests: `test_chroma_alpha_keeps_a_side_in_the_shade_and_no_shadow`, with the colors of three real drawings.
- **Checked:** 156 drawings with the old and the new cutter. Where no such patch was found the files are the same to the byte. Three pages of results were looked at before and after, the doubtful ones first: the skirt, the hammer and the cap are whole, and the shadows under a cart, a shield and an anchor are still gone.
- **Drawings that exist** stay as they are cut. A model follows from its cutout, and most cutouts change by at least a few pixels, so a finished set would be modelled, painted and judged all over again. Deleting `front.png` of a part cuts its kept drawing again. Test: `test_drawings_are_reused_until_their_words_change`.
- **Still open:** a dark coat that runs into the shadow at its feet is one patch with it and is judged as one.

### G71. A figure made on another computer counted as another figure

**Status: Partly closed.**

- **Seen:** a game was drawn on one computer and finished on another. After a change to the forge, 65 of 117 models that were put together again on the second computer had other bytes than the first one had written, so all their sheets would have been rendered again.
- **Cause:** the two processors round differently. The numbers of such a model are mostly 0.0000000002 metres apart at most, and the comparison was made on bytes.
- **Done:** `made_from` compares a model to a millionth of a metre, and what Blender is asked in the same way. The model itself and its hash in the manifest are untouched. Code: `_as_seen` in `spriting.py`. Test: `test_the_last_digits_of_another_processor_are_no_change`.
- **Checked:** 18 figures of the other computer, chosen by chance. None had counted as the same before, 14 do now.
- **Still open:** two of the other four differ by millimetres. Whether both computers held the same drawings of these two was not checked, so it may be another step of the fit or simply another drawing.

### G72. A hand that touches the clothes coarsens the whole figure

**Status: Partly closed.**

- **Seen:** in 58 of about 150 figures of a game a sleeve or a robe is pulled up with the raised arm.
- **Cause:** where a hand is grown together with the clothes, the volume solver cannot tell the arm from the trunk, and the whole figure gets the coarser binding `volume-taper`. That was only a line in the report (`arms_not_separated`).
- **Done:** with a `drape` line the arms are followed from the wrist up to the armpit, slice by slice, and cut free. All four figures that were tried went from the coarser to the finer binding or kept the finer one.
- **Still open:** figures without long clothes, such as one in a short coat, keep the coarser binding. The same cut could free their arms too, but it changes finished figures, so it needs a line or a new version of the binding.
- **Still open:** a wide sleeve that is grown together with the coat from the elbow to the hip is not seen as a part of the arm, and the lid that closes the cut joins the two again. When the arm rises, a bright board stands out at the elbow. A trial with a lid for each side and the sleeve counted to the arm took the stretched triangles of one figure from 489 to 8, but a block was left at the elbow. A drawing with the arms clear of the coat avoids it.

### G73. A weapon was set into a lump and nothing said which way round

**Status: Closed for what is held.**

- **Seen:** on the finished figures of a game, swords stood in front of a fist whose back looked the wrong way, the front hand of a pike was beside the shaft, the fist on a bow lay next to the bow, the end of an arrow stuck out below it at rest, and the hand on the string was inside the hood when the bow was drawn. [G63](#g63-a-hand-closed-on-the-air-beside-what-it-holds) had asked whether a weapon is near the hand, not whether fingers hold it.
- **Cause:** a generated fist is one lump. `_equip` set a thing at a fixed distance in the direction of the forearm, which is in front of no palm. Nothing measured which way its edge looks or how thick it is there, so a program had to guess `roll`. The motions were made for the slim body of the kit, so in a thrust the rear hand was inside a breastplate. When a motion asked more of a wrist than a wrist can do, `_wrists` turned the weapon inside the fist to keep its aim, so the two agreed in no pose but one. The second hand was held to the same limit on its own and left the shaft with it.
- **Change:** a Design change, with a home of its own: `holding.py`. It holds the shape of a hand, the measure of a grip and the solution of an arm that keeps a hand on a shaft. `hands with fingers` takes it in place of `_wrists` and of the fixed place in `_equip`. Those two stay for programs without the line, because every finished figure is built with them. They can go once no game needs them.
- **Done:** the drawn fist is cut off at the narrowest place of the arm and a hand is put there, built from the bones of fingers as one surface. The arm gets narrower towards the cut, because drawn wrists are often as thick as the fist. A thing gets its axes from its own shape (`grasp`): the shaft inside the fist, how thick it is, how far it goes on, and the side that strikes. It hangs in the hand without any movement of its own. How far its edge is turned from the knuckles is measured for every blow from the way its head goes, so that the blade lies in the plane of the swing; at rest the broad side looks to the front, and the fist shifts on the shaft while the weapon is raised. The words `roll` that programs had for this are not needed any more. For the whole clip the arms are then solved again (`solve`): the turn of the hand about the shaft and the place of the elbow are chosen together over all moments, so neither jumps, and what a wrist cannot do the weapon gives. A hand that the motion puts inside the trunk moves out of it with what it holds, as far as both arms still reach: the skin of the trunk is measured by height and direction for that. The second hand slides along the shaft to where its arm reaches. While someone stands or walks the fist goes up along the shaft until the wrist can point the weapon as the motion asks. A bow is drawn until the hand meets the body. A shield is held off by its inner side without what is narrower than a hand: a loose strap had kept one shield 25 centimetres away from the arm.
- **Then the paint:** a first version gave the hand the mean colour of the fist. A green creature got brown hands, because half of what is on a fist was never drawn and is a blur, and a steel gauntlet became a cloth glove. Now only what the drawing shows in the light counts. It is laid flat like a skin, what is missing is filled by its mirror image, and the hand takes it over with its fingers stretched. Steel is told by two marks: its highlights have no colour of their own, and they are more than three times as bright as its middle tone. Such a hand gets plates, and the drawing's tones go over them by the way each place faces. On 103 figures this found 20 of the 21 that a person would call armoured, and one with steel over bare fingers.
- **Checked:** a knight with sword and shield, an archer, a pikeman, a small foe with a shield and a stout one with an axe in both hands, each rendered before and after from two sides at rest, walking and striking, whole, with the hands at 420 pixels, and as large as in a game from eight sides. Fingers and thumb go around every shaft in all of them. In the thrust of the pikeman 89 of 100 points of the rear fist were inside the breastplate at the worst moment, and now 4 are. In his heavy blow it is still 44 for a moment, where the hand passes the armpit. A sample of 77 programs without the line, with every kind of body and weapon and ten beasts on four legs, gave the same models as before, byte for byte. Tests: `test_holding.py`.
- **What it costs:** between 5 and 10 seconds more for each figure when it is compiled, measured on one thread. 16 became 23 for a knight, 16 became 25 for an archer, 22 became 27 for a pikeman and 25 became 34 for a small foe with a shield.
- **Still open:** a weapon points away from where a motion asked at the moments in which it asked for a wrist that nobody has: by 36 degrees at most in the usual figure, and by up to 64 in single moments of some blows, mostly with daggers. Some of the poses in `combat.py` were made for a fist that a weapon can turn in, and that is where they have to change. Fingers have no nails and no rings, and what was drawn on a gauntlet, such as a gilded rim or a glowing sign, is lost with it. An axe that is seen broad from the front at rest is a line from the side. Where a wrist is bent as far as it goes, the heel of the hand stands out beside a wide bracer, and seen from the edge of the hand the arm looks like a bent tube. The motion asks for that bend: with less of it the weapon would miss its aim by more. The poses in `combat.py` have to bring the elbow round. One also sees between the cuff and the hand when very close. A hand is a person's hand: claws and bare bones are not built. Between holding and hanging open there is no picture in which the hand opens.

### G74. What a launcher throws stays in it

**Status: Open.**

- **Seen:** a figure with a cup on a stick that holds a round pot slings it with `strike ... sling`. The stick is right in the hand and the pot is still in the cup when the shot has left.
- **Cause:** launcher and load are one drawing and one model, so they are one part, and a release can only hide a whole part (`detach`). An arrow has no such trouble because the bow and the arrow are two parts.
- **Why it matters little so far:** seen from the front, at the size of a figure in a game, the pot covers a few pixels and the shot starts at the same place.
- **Suggested:** let a program name the load as its own part on the launcher, such as `part load rigid_held weapon tip`, drawn or built on its own. `release` then names that part, which leaves at the contact and is back at `back_s`, by the rule a thrown weapon already follows.

### G75. The cloth took the skin of bare legs along

**Status: Closed for what a program says, open for finding it out.**

- **Seen:** on a creature with bare legs and a loincloth the lower leg stood alone below the cloth when it crouched, and one looked into an open knee. Eight of 92 finished figures had such pieces. The list of faults named all of them ("touches the rest of it nowhere"), and the figures were still taken for good because standing and walking they are.
- **Cause:** `drape` takes the outermost surface between waist and hem for cloth. That is the robe where there is one, and the leg where there is none. Wide trousers under a jacket are taken in the same way.
- **Done:** `drape body strips` for what hangs between the legs only, and `without drape` for a body that wears nothing of the kind and gets the line from another program. Code: `cloth` in `drape.py`. Test: `test_strips_leave_the_legs_their_skin`.
- **Tried:** telling the two apart from the surface alone, by how closed the ring around each leg is and how wide. A coat that lies on the thigh gives the same numbers as a bare thigh, so the program has to say it.
- **Still open:** an arm as thin as a bone in front of a cape can come off at the elbow when it is cut free from the cape. The list of faults names it, `without drape` avoids it.
- **Done:** where an arm lies on the body, the other one says how wide it is, and an elbow behind the line is followed. Tests:
  `test_a_sleeve_that_lies_on_the_body_is_marked_as_the_other_one`, `test_an_elbow_behind_the_line_of_the_arm_is_the_arm`,
  `test_a_strip_of_a_cloak_that_is_grown_to_an_arm_is_not_the_arm`.
- **Still open:** the elbow is followed only while nothing hangs close behind it. A cloak that touches the upper arm all the way, and a thick
  arm with a plank on the back, keep a part of the back of the arm on the body. `without drape` avoids it.
- **Still open:** wings beside the shoulders. The joint of the shoulder was found in the wing of one figure, and the cut took both arms off.
  The list of faults names it, `without drape` avoids it.

### G76. A flail is one stiff piece

**Status: Open.**

- **Seen:** eight drawings of a flail were good. Built as a weapon, the chain and the ball stand beside the haft in every frame, also in the middle of a blow.
- **Cause:** a held thing is one rigid part. Joints that swing exist for cloth only ([G75](#g75-the-cloth-took-the-skin-of-bare-legs-along)), and they hang from the waist.
- **Suggested:** a part that hangs from a point of a weapon by a chain of its own length, moved by the same rules as the cloth in `drape.py` and recorded as joint turns.

### G77. The new hands changed every blow and nothing said so

**Status: Closed. Checked on twelve figures beside their older sheets, not yet on a whole game.**

- **Seen:** after a game took `hands with fingers`, its owner found every attack worse than before. Three things had changed at once. The weapon no longer went where the stroke sent it. A blade that came down was a line from the front and from behind, the only sides that game shows, and the head of an axe was gone for six frames. The wind-up stood for two long pictures and the swing ran through many short ones.
- **Cause:** a wrist goes only so far, and what a motion asked beyond that the weapon gave, in a blow as much as at rest (`_held` and `solve` in `holding.py`). Measured on the reports of 269 figures of that game: 202 hold something in fingers, every one of them was more than 20 degrees off the asked line at its worst moment, 38 degrees in the middle and up to 102. The report had the number (`turned_from_the_motion_deg`) and no limit, so nothing was said. `_edge` lays the blade into the plane of the swing, which is right from the side and a line from the front. The frames followed the motion since G62.
- **Done:** in a blow the weapon keeps the line of its stroke and its shaft leans in the fist by what the wrist could not do (`_in_a_blow`, `_leaning`). `hands with fingers firm` leaves the weapon in the fist as the motion turns it (`_as_moved`). `pace even` keeps the sheets of a program at an even pace. Tests: `test_in_a_blow_a_weapon_keeps_the_line_of_its_stroke`, `test_told_so_a_weapon_lies_in_the_fist_as_the_motion_turns_it`, `test_a_program_can_keep_every_sheet_at_an_even_pace`.
- **Checked:** a goblin with a cleaver rendered without the new hands and at an even pace gave the sheets of the day before the hands, frame for frame, so nothing else had changed. With the three changes, five figures match those older sheets in the pose of every frame and keep the new hands: `off_the_stroke_deg` 0.0 to 0.04, `shaft_in_the_fist_deg` 39 to 52, a streak in 4 to 9 frames of each blow, and the axe head is seen through the whole chop.
- **Still open:** a lean of 40 to 50 degrees in the fist is not what a hand does. It cannot be seen at the size of a game sprite and would be at the size of a portrait. No limit turns a large `turned_from_the_motion_deg` between two blows into a sentence.

### G78. A stout figure stood in its own shield

**Status: Partly closed.**

- **Seen:** shields went into the body: into the chest of a guard by up to 21 cm, into the head and the shoulder of a stout man with a tall shield by 12 cm, in most frames of a walk and of a blow. Nothing measured it.
- **Cause:** `solve` in `holding.py` left the arm of a shield as the motion had it. The motions are made for the kit's slim body. A hand was already kept outside a stouter one (`_outside`), a shield was not.
- **Done:** `_clear` carries the shield further out, straight away from the middle of the chest, until it clears the hips, the chest and the head, by ten finger's breadths at most. The forearm keeps its slope, so the shield is not turned. `Watch.sunk` in `render_program_sprites.py` asks the points of every held part whether the body closes around them, and `faults` says where. Tests: `test_a_shield_is_carried_outside_a_body_that_is_stouter_than_the_motion_thinks`, `test_the_arm_of_a_shield_keeps_its_slope`, `test_the_manifest_says_what_was_measured`.
- **Checked:** on four fighters, points of 48 that were in the body, at the worst frame of the walk and of the blow, before and after: 7 and 8 → 0 and 0 (a stout man with a tall shield), 6 and 9 → 1 and 1 (a guard), 1 and 3 → 0 and 0 (a footman), 1 and 0 → 0 and 0 (a goblin). Looked at as strips: the pose is the same and the shield stands beside the chest instead of in it. The search asked every point on the shield, and a shape of many small triangles gave forty thousand of them: four minutes a figure. `spread` keeps one point for every cell of the asked width now, about five hundred, and the answer is the same within a centimetre in four seconds (`test_the_points_on_a_thing_are_as_far_apart_as_asked`).
- **Still open:** the weapon arm can still go through the shield in a heavy blow (a goblin: 5 of 48 points for three frames), and a thigh can touch it in a run. Only the trunk and the head are cleared.

### G79. Nothing asks a sculpted figure what the motion checker asks

**Status: Open.**

- **Seen:** the owner of a game found the walk of some figures more awkward than before. The list of faults of a sheet could not say whether a foot slides, a limb leaps or two shins meet: it reads pictures and points on held things. `forge_motion/check.py` measures these on a clip, against what recorded motion does, and is only asked of clips of the trained motion model.
- **Cause:** the checker reads an `ArticulationSpec` and a `MotionClip`. A sculpted figure (`embody.py`) writes its joints straight into the scene and has neither.
- **Suggested:** hand the joints and the clip of a sculpted figure to `check` when its sheets are made, and put what it names under `faults` like the other measures. It reads joints only, so it does not take the place of the measures on held things ([G78](#g78-a-stout-figure-stood-in-its-own-shield)).

### G80. A march took the weapon out of the hold it rests in

**Status: Closed for the walk and the run of a body on two legs. Checked on the kit's bodies and on ten sculpted figures of one game, not yet on a whole game.**

- **Seen:** the owner of a game found the hand of most walking figures buckled at the wrist, and the walk stiff. Standing, the same figures hold their weapons well.
- **Cause:** `_stride` in `combat.py` sends both hands to one place in front of the belt (`hand` and `aim` of a `Stride`) and pumps them from there, whatever they hold. The weapon leaves the hold it rests in, and the wrist follows as far as it goes. Measured on a sculpted swordsman with hands that hold: twisted 36 degrees and bent 19 through the march, against 4 and 6 standing. The hands were also a quarter of a cycle away from the legs they swing against, the body stayed in the middle, the standing knee was bent 35 degrees and more, and a foot tipped about its ankle, so the toes of the kit's bodies went 3 to 4 cm under the floor.
- **Tried and left out:** wider limits for the wrist between blows (the numbers got better, the pictures did not), carried things held where they rest while the arms pump (a stiff upper body), a weapon that follows the forearm the arm solver finds (the solver rolls the forearm, and a blade crossed the face), and arms that swing from the shoulder but lean with the trunk (a shield lay flat on a body that runs bent forward).
- **Done:** `carriage natural` in a program. `Carriage` and `NATURAL` in `combat.py` say what the body does over the same steps: it goes over the foot that stands, the hips roll against the chest, a foot turns about its heel and then its ball (`_tipped`), and each arm swings from the shoulder as it rests (`Actor.swing`), so the wrist is the one of the standing figure. The arms keep their own line while the trunk leans, turns and rolls. A weapon in a stance and a bow are carried as before. Without the line nothing changes, and a body on four legs is not touched by it. Tests: `test_a_natural_walk_rolls_its_feet_on_the_ground_and_not_through_it`, `test_a_natural_walk_goes_over_the_foot_that_stands_and_swings_each_arm_against_its_leg`, `test_what_a_hand_holds_stays_in_its_hold_on_a_natural_walk`, `test_a_program_says_how_its_body_walks_and_keeps_saying_it`.
- **Checked:** on three of the kit's bodies, march and run.

  | Measured on the kit's knight, ogre and raider | First walk | `carriage natural` |
  | --- | --- | --- |
  | Lowest point of a sole | 27 to 44 mm under the floor | on it |
  | The ball of the foot that carries the body moves, a frame | 18 to 54 mm | 0 to 7 mm |
  | A hand against its own foot, as a correlation | 0.00 | -0.96 on the march, -0.72 in a run |
  | The wrist turned from where it rests | 59 to 95 degrees | 0 |
  | The body to each side of the middle | 0 | 2.6 to 5.1 cm on the march, 1.3 to 2.5 in a run |

  On the sculpted swordsman the wrist of the weapon hand is where it is standing through the whole march. The 18 clips of the kit's bodies without the line come out byte for byte as before.
- **Still open:** the second hand on a pole is turned as far as a wrist goes. A wrist that is bent while the figure stands stays bent on the walk as well. That is G81.

### G81. A wrist was as far bent as it goes while the figure only stands, and a hold jumped where a game cuts

**Status: Closed behind `hands with fingers easy`. Checked on a body made of capsules and on three sculpted fighters, not yet on a whole game.**

- **Seen:** the owner of a game found the hands of standing and walking figures buckled at the wrist. Measured on a sculpted swordsman: bent 31 degrees to the thumb while he stands, which is more than a hand does, and the same in every movement that begins from standing.
- **Cause, the wrist:** the kit holds a haft at 70 degrees to the forearm and a hand with fingers at 105. `_raised` in `holding.py` lets the fist go up its shaft until the wrist can hold the weapon at all, with 5 degrees to spare, and by five finger's breadths at most. So a wrist rests at the end of what it can do.
- **Cause, the jump:** the hold is found over the whole clip, and what is fast is smoothed over time: how calm a moment is, how the hand turns about the shaft, where the elbow goes. So the hold at the first moment of a blow depends on the moments after it, and the hold at the last moment of a walk on the blow that follows it in the program. A game plays each movement by itself. Measured on the same swordsman: the fist is 4 to 6 cm from where it rests at the first moment of his blows.
- **Done:** `easy` on the hands line. The fist goes on until the wrist rests within `ease` of `[hold]`, by ten finger's breadths at most (`EASE`). And `solve` takes the figure to stand still for half a second where each movement begins and where the clip ends (`STILL`), solves that longer clip and gives back the moments that were asked for. So each movement is solved as it is played. Without the word nothing changes. Test: `test_told_so_a_wrist_is_at_ease_and_every_movement_begins_in_the_hold_the_figure_rests_in`.
- **Checked:** on the sculpted swordsman the wrist rests at 12 degrees to the thumb in place of 31, and it is there at the first and the last moment of every movement, where the fist is now no further than the figure breathes. His blows keep their line.
- **Tried and left out:** the fist held where it rests whenever the hand is near that place. It halved the jump and did not end it, because the smoothing of the hand's turn still reached over the cut.
- **The second hand on a pole** was bent 40 degrees to the back of the hand and turned 71 of the 82 degrees a wrist goes, on a figure that only stands. A hand that helps closed on a haft one way round only, with its thumb to the end the first hand's thumb points to. With `easy` it is tried both ways round, and the way that asks less of its wrist is kept for the whole clip. On a sculpted pikeman the bend at rest falls from 40 to 3 degrees and the turn from 71 to 54; on a figure whose second hand was at ease already nothing changes. The report says `second_hand_turned_round`.
- **Still open:** a wrist is still bent as far as it goes in a blow, which is right, and the skin shows a kink there, because a turn of the forearm is not spread along it.

### G82. New sheets for a finished figure could paint the figure anew

**Status: Partly closed.**

- **Seen:** 223 finished figures got a new walk on two computers. The records of three of them no longer matched, and the first of these to be built was painted anew: the record of a drawing names the picture it was started from by its content. That base had been painted again on the other computer from the same words, and two graphics cards do not paint the same bytes. That figure's drawing came back from the other computer.
- **Done:** `program build --kept` takes every drawing and model as it lies in the work folder and makes only what follows from them. What is missing is named before the first program is built.
- **Tests:** `test_kept_drawings_are_taken_as_they_are_and_a_missing_one_is_named_first`, `test_a_kept_model_has_to_be_the_one_its_record_names`.
- **Still open:** a build without the word still paints such a drawing anew. The record would have to name a base by its words, seed and model and not by its content, which makes every record of today out of date once.
- **Seen again on two more of the same 223:** the picture a drawing was started from was no longer kept at all. Asking with `--dry-run` did not show it, because that build stops before it looks for the picture. Running the real step on a copy of the figure's folder with no image server in reach shows it in a fraction of a second.
- **Still open:** a build replaces `pack.json` after every program. On Windows that fails while another program reads the file, and the build of that program ends in an error although its sheets are whole. Copy the file when no build runs.

### G83. A hand that touched the body in the drawing pulls a strip of skin behind it

**Status: Open.**

- **Seen:** a king whose left hand rests at his hip in the drawing. The geometry model makes hand and hip one surface. When he raises the arm, the triangles between them stretch into a pointed strip as long as 44 % of his height. A monk shows the same strip at his belly, and three other figures small streaks under a raised arm.
- **Measured on 221 figures:** how much area the triangles have that are at least four times as long as at rest and longer than 6 % of the figure. The king is third of all. The measure alone does not decide: a robe between two legs scores as high and looks right, so the highest ones have to be looked at.
- **What would close it:** cut the surface where a hand or forearm meets the trunk, before the skin is bound, and close both sides; and say the measure on the figure's report, for the arms only, so that a robe does not count.

## Running it

### G20. Setup of the small geometry model was undocumented

**Status: Partly closed.**

- **Seen:** the TripoSG environment had been removed, its manifest said so, and the listed requirements had never been run. No page explained how to build it.
- **Done:** the environment was rebuilt and measured on an 8 GB card ([record](../resources/qualifications/triposg-1.5b_windows_rtx3080_laptop_8gb.json)). The exact versions are in `resources/environments`, and [setup](setup.md#triposg-on-an-8-gb-windows-card) lists every command.
- **Still open:** the launcher does not install it. Studio does not offer `sculpt` at all; it is a command-line feature.

### G21. Two large models share one small card

**Status: Partly closed.**

- **Seen:** the drawing model and the geometry model do not fit in 8 GB together.
- **Done:** `sculpt` makes all drawings first. Before each model it checks the free memory, asks ComfyUI to unload if there is too little, and waits until the memory is really back. Before this, a run that reused its drawings never asked, and a run that did ask was refused two seconds too early.
- **Found later and fixed:** a drawing that ran out of time stayed in ComfyUI's queue, held the card and made the next ones run out of time too. The client now takes back its own job.
- **Found later and fixed:** while ComfyUI loads a model it may not answer for more than 15 seconds. One such pause ended a drawing that was going well. A slow answer now only counts against the job's own time limit.
- **Watch for:** other programs that draw on the same card. A game editor importing textures or one busy browser page made a drawing take 4 to 15 minutes instead of one.
- **Done later:** all parts of one program share one worker process, which loads the weights once.
- **Found later and fixed:** the worker held all three TripoSG models on the card at once. With a desktop and an image server beside it the card ran over, and Windows moved part of the work to main memory without an error. The sign is a card that reports full use but draws about 57 W instead of 97 W. Now one model is on the card at a time.
- **Found later and fixed:** the surface was looked for in far more places than it needs. The search now starts from 128 cells a side and follows the surface. Every cell that shapes the mesh holds the same value as before, so kept meshes stay valid. Tests: `test_triposg_contract.py`.

  | Measured on an RTX 3080 Laptop, 8 GB, 22 December 2026 | Before | After |
  | --- | --- | --- |
  | Surface of a body, card shared with other programs | 122 s and 266 s | 7 s and 10 s |
  | Surface of the first body, card free | 32 s | 7 s |
  | Surface of a bow, card shared | 31 s | 3 s |
  | Peak memory of torch | 5.6 GB | 3.3 GB |
  | Free memory the worker asks for, without its margin | 5.4 GB | 3.5 GB |

- **Still open:** drawings of one size take between 31 and 66 seconds to sample. In the slow ones the card has under 300 MB free and waits in the same way. ComfyUI's `--reserve-vram` does not keep that much free here. `--vram-headroom 0.5` is meant for this and is in use since. There are no clean numbers for it yet, because sprites were rendered beside the drawings. The card still fell under 300 MB in 8 of 19 drawings of mixed sizes. Those took 57 to 151 seconds, the others 31 to 62. So sprites are better rendered while nothing else draws. Changing models between drawings is not the problem: the text encoder takes 1.5 seconds.

- **Tried and left out:** half the diffusion steps for a model, 25 instead of 50, with a second-order solver. It saves about 14 of 29 seconds for a part. On the first body tried, the size, the pose and the hands held, but the mouth disappeared, a strap across the chest became ragged and the rivets moved. So `sculpt.steps` stays at 50. Other parts were not tried.

### G22. The forge ended at a GLB

**Status: Closed for sprites, stills, frames, pictures and models.**

- **Seen:** the older sprite renderer cannot read a program's phases or contact times. The game had its own Blender scripts for eight directions, contact frames, sheets, lights and camera, and they had to be kept in step with this repository by hand.
- **Done:** the language has `camera` and `sheet`, and `program sprites` renders and packs. The consuming project only copies files and writes its own manifest. Code: `spriting.py` and `resources/blender/render_program_sprites.py`. Tests: `test_program_sprites.py`.
- **Done later:** `light` offers four sets of lamps.
- **Found later and fixed:** every direction of every moment was a picture of its own. About 0.22 seconds of each is a fixed cost, even when the picture is empty. Now one picture shows the figure from all its directions, side by side. The copies stand at different depths where a lamp would throw the shadow of one on another. A figure that leaves its place gets a picture of its own, so a view that is too small still stops the command.

  | Measured on an RTX 3080 Laptop, 22 December 2026, other jobs beside it | One picture for each direction | One for all |
  | --- | --- | --- |
  | A bowman's attack, 96 frames, with the start of Blender | 41 s | 14 s |
  | A swordsman's attack with its streak, 168 frames | 87 s | 27 s |
  | A whole bowman, 544 frames, no drawing or geometry job beside it | 150 s | 66 s |
  | Finishing and packing 64 sheets | 10 s | 5 s |

  The sheets have the same cells, pivots and contact points as before. Their colors differ by 0.7 of 255 on average. The old picture differs from one with eight times the samples by as much. `sprites.shadow_steps` went from 6 to 12, because light leaked through thin shadows in the deeper scene. `sprites.picture_pixels` limits the size of a picture. Eight directions of 960 by 960 pixels take about 1.8 GB on the card.
- **Corrected later:** Blender's Vulkan backend was first left out because one picture took 1 to 2 seconds. That missed the time Blender needs to start and stop, see [G42](#g42-trying-a-small-change-took-minutes).
- **Tried and left out:** fewer samples, smaller shadow maps and leaving out the compositor saved little.
- **Done later:** the forge still ended at a folder of its own, and the game carried everything from there. `program build` ends at the files a game loads ([G50](#g50-a-game-needed-scripts-of-its-own-between-the-forge-and-its-engine)).
- **Still open:** Blender starts once for each program. Left and right views of a fighter without a shield could share frames. Sprites have no normal maps and no shared atlas over several actions.
- **Done later:** a game that draws models instead of sprites gets them from the same pack ([G54](#g54-a-pack-could-not-deliver-a-model)).

### G50. A game needed scripts of its own between the forge and its engine

**Status: Closed.**

- **Seen:** the game that found these gaps kept about 350 lines of Python, two PowerShell scripts and two JSON lists between the forge and its engine. The lists named every program a second time, with its kit, its final size, its outline, shadow and round corners, the light of every effect and where each file goes. The scripts scaled pictures, drew rims in a color of their own, packed effects into channels, cut portraits with a guessed share of the figure and copied sheets. A second game would have needed all of it again.
- **Done:** a program says these things itself. `kit NAME` names its kit, so no command has to be told. `finish` gives a picture its size and edges, `portrait PIXELS` cuts the head down to the measured chest. `program build` takes one program or a pack, a file with one `deliver "PROGRAM" to "PLACE"` line for each program or group of programs. It draws, models, renders and finishes, and delivers only finished files. What a program delivers follows from its lines, see [Build a whole game](asset-language.md#build-a-whole-game). `pack.json` records revisions, models and licences, and stays `needs_review`. Code: `packing.py`, `finishing.py`. Tests: `test_program_build.py`. Example: [skirmish.pack](../examples/asset-language/pack/skirmish.pack).
- **Measured:** the game's 67 programs build from one pack file of 31 lines: 27 figures with 2,700 sheets and masks, a battlefield, three gates, an arrow, 34 programs of pictures and the interface frames. With every drawing and model already made, rendering and delivering 63 of them took 53 minutes on an RTX 3080 Laptop. The four paintings that were new took 42 seconds each. A build after which nothing has changed takes 17 seconds and writes no file.
- **Done later:** the programs of a pack are drawn and modelled stage by stage, so each model loads once for all of them, and `--stop-after models` lets a second build render while the card works on the next round.
- **Still open:** inside a stage one step waits for the other. The card stands still while a finished drawing is cut out, and Blender waits while the sheets of the last figure are packed.

### G51. A game engine could not read the manifests as they were

**Status: Closed.**

- **Seen:** `cells` was a list of lists, `contact` was `null` on most sheets and `frames.json` was a map with the names of the frames as keys. The JSON reader of the game's engine reads none of the three, so a script rewrote every manifest.
- **Done:** a cell is an object with `x`, `y`, `width`, `height`, `foot_x` and `foot_y`. A value that does not apply is left out. `frames.json` is a list. `sprites.json` is `schema_version` 3 (4 since [G62](#g62-a-blow-had-one-picture-and-the-pose-after-it-six)) and `frames.json` 2. Test: `test_a_strict_reader_can_load_every_manifest`, which walks a whole manifest and fails on a list in a list or an empty value.

### G52. Every game writes its own reader

**Status: Closed for sprites in Unity. Open for other engines.**

- **Seen:** the game's importer for `sprites.json` was 748 lines for one engine: it sliced sheets, built clips with their contact events and made one object for each unit. Most of it would be the same in the next game.
- **Done:** the forge has a reader for Unity, [ForgeSprites.cs](../resources/readers/unity/ForgeSprites.cs). A pack line `reader unity to "PLACE"` delivers it with the art, so the reader a game has is always the one that fits the manifests it gets. It reads every `sprites.json` under a folder, refuses one it does not know, slices sheets and masks with the feet as pivot, and makes one clip for each sheet and one controller for each figure. What a unit is stays in the game, see [Read it in Unity](asset-language.md#read-it-in-unity). Test: `test_a_pack_brings_the_reader_that_knows_its_files`: every field the reader declares is one the forge writes, and its schema number is the forge's.
- **Measured:** the importer of the game that found these gaps went from 748 to 242 lines. Unity 6 compiled the delivered reader and built 27 figures with their clips, and the game's own checks passed.
- **Still open:** there is no reader for Godot or another engine. `frames.json` and `still.json` are flat and are read with the engine's own JSON reader. This repository does not start Unity, so the reader is compiled by the game that uses it.

### G53. Nothing real could be used

**Status: Closed for ground, things and skies from two libraries.**

- **Seen:** every stone, bark and patch of ground was invented from words by a small image model. For a figure in a painted style that is right. For a place that has to look real it is the hard way: thousands of real ones have been photographed and measured, with their relief and their gloss, and are given away. A drawing has neither, only a color.
- **Done:** `scan PART surface|object|sky|land "LIBRARY:NAME"` gives a part a real thing. [Land](design/measured-land.md) came later, from a survey. `program find` searches. The two libraries it knows, Poly Haven and ambientCG, publish everything under CC0, so no build has to weigh a licence. Every file is checked against the checksum of its library where there is one, its size is known before it is loaded, and it is kept in one folder for all programs. `scans.json` names the makers. Code: `library.py`. Tests: `test_library.py`, which use a stand-in for both sites.
- **Decided:** libraries with a licence for each item stay out, and so do free ones that belong to one engine. The reasons are in [the design](design/real-time-models.md#decisions).
- **Found on the way:** the leaves of a scanned plant are flat cards with a picture, and the library keeps the mask that cuts them out as a separate file its model does not mention. Without it a fern is a bundle of grey sheets. The mask is now joined to the picture.
- **Still open:** a whole tree has up to half a gigabyte and is refused by `library.largest_mb`. Bodies and hands of real people are not among the scans ([G9](#g9-bodies-have-no-hands-that-open-or-hold)).

### G54. A pack could not deliver a model

**Status: Closed for GLB. Open for readers of an engine.**

- **Seen:** the second game that used a pack walks among its things and needs models. A pack delivered sprites, stills, pictures, frames and effects. That game had its own loop around `sculpt` and `preview` and copied each GLB, and its engine got one clip as long as all actions together.
- **Done:** a program with a `model` line delivers its GLB files and `model.json`: triangles, texture and measured likeness of every level, the box of each thing, where a set placed it, and the seconds, contact time and speed of every clip. A program with a `scan` line delivers its ground and sky as files an engine loads directly. Both are kept between builds and rewritten only when they changed. Code: `packing.py`. Tests: `test_real_time_models.py`.
- **Found on the way and fixed:** a program with a `camera` and no `finish still` line stopped with an error after its picture was made, because the picture was handed on as a path. Test: `test_a_still_needs_no_finish_line`.
- **Still open:** no reader puts the levels of one model together in an engine, as `ForgeSprites.cs` does for sprites. The files were loaded and posed in Blender and were not yet loaded in Unity or Unreal.

### G55. Every picture was asked to look painted

**Status: Closed.**

- **Seen:** the prompts said "hand-painted game art" whatever `style` asked for, so a program that wanted a photograph argued with itself. A `scene` was always a tall page for a phone.
- **Done:** `look real` asks for photographs and leaves out what painted figures need, `look painted` is what it was and stays the default. `view wide` lays a scene across a screen. Code: `LOOKS` in `sculpting.py`.
- **Checked:** the prompts and drawing jobs of 205 programs of the first game are the same, letter for letter, as before the change.
- **Still open:** what the image model makes of the new words has not been looked at, because no graphics card was free.

### G56. A better generator lost its own surface

**Status: Closed in tests with a stand-in. Not yet run with the model itself.**

- **Seen:** a card with 24 GB can run TRELLIS.2, which makes about a million triangles together with their color, gloss and metal, all the way round. `sculpt` could name it as its worker and would have got the worst of both. It painted the drawing over that surface, and it took the pieces its texture is cut into for crumbs and threw most of the body away.
- **Done:** a mesh that comes with a picture keeps it. Points are joined by their place, and a piece is a crumb only if there is air around it. Skin weights are worked out on a closed and simple copy of the body, and the detailed surface follows it, so nothing opens where the texture is cut. The sides are not painted again. Gloss and metal go into the GLB and are baked for the lighter levels of a `model` line. A level that may have as many triangles as there are is the model itself. Code: `Own` in `projected_paint.py`, `_made`, `stand_in` and `bound` in `embody.py`. What the worker is asked for is in `[sculpt.surface.trellis2_4b]`. Tests: `test_own_surface.py`.
- **Checked:** two finished figures were cut finer and into loose pieces, with a gloss of their own. An archer with 478,688 triangles in 6,536 pieces kept all of them and compiled in 42 seconds. He was posed and rendered without a gap. The models and drawings of all other programs are the same to the byte.
- **Still open:** no figure has been made with TRELLIS.2 through `sculpt` yet. Its surface may have flaws the stand-in does not have. A card with 8 GB is no longer refused, see [G57](#g57-a-card-smaller-than-the-model-was-refused-before-it-could-try).

### G57. A card smaller than the model was refused before it could try

**Status: Closed. `512` runs on a card with 8 GB. The finer settings are not measured.**

- **Seen:** `sculpt` with TRELLIS.2 ended with "GPU admission denied" on a card with 8 GB. The worker's need is listed as 24 GB.
- **Cause:** that number is an estimate for the whole model at its finest detail, and the admission knew no other. The model is five networks of 2.6 GB and two decoders, and only one has to be on the card at a time. The worker could do that, and `sculpt` never asked for it.
- **Done:** a worker's manifest can name the least it runs in. The admission then admits a job for what is free, tells the worker that bound, and the worker holds one part on the card at a time, limits PyTorch, reports the peak of every stage and confirms the bound. An answer that does not confirm it is refused. The readings of the whole card are added to every answer. Design: [a model larger than the card](design/small-cards.md). Code: `admit_gpu_job` in `gpu.py`, `WorkerManager.run`, `_measured` in `external_worker.py`, `_MemoryBudget` in `trellis2_worker.py`.
- **Checked:** on an RTX 3080 Laptop with 8 GB, one figure at `512` in 320 seconds. The whole card stood at 5.4 GiB at its highest, inside the 6.7 GiB it was admitted for. While another program held the card, the job was refused with the reason. Workers without the new field are admitted exactly as before.
- **Found on the way and fixed:** a job with a bound did not watch its stages, it asked for as much memory of the computer as the whole model, and `nvidia-smi.exe` could not start from a worker, because its environment did not say where Windows keeps its programs. Tests: `test_a_bound_alone_makes_the_worker_watch_its_stages`, `test_a_worker_knows_where_windows_keeps_its_programs`.
- **Still open:** whether `1024` and above fit on 8 GB. If not, they need decoders that work in tiles, which are not built. Under Windows the driver may page into the memory of the computer instead of failing, which shows as a warning and a very long run.

### G58. A creature on two legs could only strike with a weapon

**Status: Closed for the armour kit. No sculpted figure has been rendered with it yet.**

- **Seen:** a beast that stands upright and has claws needed a cleaver in its program, or it had no attack at all. `swing` was refused on a body unless the body stood on four legs.
- **Cause:** a strike was tied to a held part, although every strike is written as a path for the hands.
- **Done:** `swing` may name the body when both hands are empty, and not a head or anything else that hangs on it. The same strikes and described attacks are used. The wrist follows the arm, and where a weapon would be held with both hands, each hand stays on its own side and the trunk stays nearly square. Code: `HELD`, `mirrored` and `score` in `combat.py`, the rule in `program.py`.
- **Checked:** the hand is fastest within a few frames of the contact and ahead of the body, the wrists do not turn, two hands never cross. 75 clips with a weapon, 5 bodies and every example of the kit, are the same to the byte as before. Tests: `test_empty_hands_strike_for_themselves`, `test_two_empty_hands_work_together_and_never_cross`, `test_a_hand_that_holds_something_strikes_with_that`.
- **Still open:** the hand keeps the pose it was sculpted in. Fingers that spread for a blow need [hands that open](#g9-bodies-have-no-hands-that-open-or-hold). `build-reference` refuses a blow without a weapon and says so.

### G59. A figure looked at the ground when it struck

**Status: Closed for upright bodies. Bodies on four legs keep the motion they had.**

- **Seen:** at the size of a game a heavy fighter showed the top of its helmet and a folded back in the frame of the blow. In the attack of a giant in plate the head went from 30 degrees up to 21 down, in its heavy blow from 42 up to 26 down, and 46 to a side. The back bent 46 degrees while the knees were at 98.
- **Cause:** the head stood on the trunk, and every pose undid a part of the turn by a number of its own. The numbers fitted the trunk they were written for. A described attack, a `temper` and a heavy body each bent the trunk further, and nothing gave that back. Nothing said either how far a back bends.
- **Done:** the head is held in one place. `watching` turns it to where the eyes go, from the way ahead, and stops smoothly at what a neck can do. All poses in which the head only undid the trunk have lost their numbers, so `nod` and `look` in a program now mean the foe, too. A hit, a stagger and a fall take the head along. A strike bends the back by at most 26 degrees, and the hips go down and forward for 0.4 of the way the shoulders then miss. Code: `watching`, `within` and the end of `_swept` in `combat.py`.
- **Checked:** ten sculpted figures from a goblin to a giant and four bodies of the kit. In a blow the head stays within 4 degrees of level and moves by at most 4 degrees in a frame, where it moved by up to 17. It also stays within 5 degrees of the way ahead, except where the trunk turns further than a neck can: 12 degrees remain of 46 in a flurry of two daggers, and 11 in the deepest draw of a bow. The back of the giant bends 25 degrees and its knees 109. The frames were looked at side by side with those of before. Tests: `test_whoever_is_in_control_keeps_his_eyes_on_the_foe`, `test_whoever_is_struck_loses_sight_of_the_foe_and_finds_it_again`, `test_the_head_turns_as_far_as_a_neck_goes_and_no_further`, `test_the_force_of_a_blow_is_in_the_hips_and_knees_and_not_in_a_folded_back`.
- **Left as it is:** a wolf holds its head level in every frame of its walk, and lowers it into a bite on purpose.
- **Still open:** in a two-handed swing from overhead the arms still pass in front of the face, seen from the front, because both hands rise over the middle of the head. A sculpted body has one joint for the whole neck, so a long neck would turn at its foot and not along its length. In a heavy blow the feet of a figure of 2.3 metres are 0.4 metres apart, which is narrow from the side.

### G60. A bow could not be seen from the front

**Status: Closed.**

- **Seen:** an archer that faces the camera, or stands with its back to it, held a thin upright line. In the shot that line ran through the middle of its face. At rest and in the run it was the same, and in the run the lower limb went through the thigh: it came within 0.06 metres of the middle of the leg.
- **Cause:** a bow is flat, and every pose kept it upright in the plane of the arrow. Between shots nothing said how a bow is carried. It hung from an arm that swings beside the hip.
- **Done:** a bow leans over by 25 degrees to the side of the string hand in everything an archer does. It leans about the arrow, so the arrow keeps its way, and both fists lean with it. Between shots it is held low before the body and only rides the steps, like a weapon in a `stance`. Code: `CANT` and `READY_BOW` in `combat.py`, used by the poses `shoot` and `power`, by `Actor.hold` and by the strides.
- **Checked:** all eight directions of a sculpted archer at rest, walking and shooting, side by side with those of before. The arrow points exactly ahead from the moment the string is taken until it leaves, the string hand stays on the nock, and the bow keeps 0.38 metres from the legs in the run and 0.23 in the shot. Test: `test_a_bow_leans_over_so_it_is_seen_from_the_front`.
- **What it costs:** of the flat side of the bow a camera 30 degrees above the ground sees 21 of 100 from the front and the back, where it saw nothing. From the side of the string hand it sees 57 where it saw 87, and from the two corners beside that 34 where it saw 61. All other directions see more. At 35 degrees the front gains 8 and those corners lose 13 more.
- **Found later and fixed:** an arrow lay on the string all the time, also at rest, although no hand held it there. With `hands with fingers` it is there only while the string is held. Without that line it stays as it was.

### G61. An effect came with the ground it stands on

**Status: Partly closed. No effect has been drawn with the new words yet.**

- **Seen:** a flame and a pillar of light were drawn on burnt ground, which a game then shows in the air around them. The flame was drawn again after its program said "floating alone in empty darkness" and "no ground", and it came out free. The pillar did not have these words. Every program would have had to repeat them.
- **Cause:** the words of the kind `effect` asked for a black background and named the ground only in a list at their end. The drawing model takes no negative prompt, and fire comes with a floor ([G27](#g27-things-are-drawn-with-what-usually-comes-with-them)). For `look real` they even asked for a dark room.
- **Done:** the kind says it itself, in the words that worked and in the first place: one single effect floating alone in empty darkness. The words of the program follow. The darkness goes on past all four edges, which is how full pictures already ask for no frame. `program sculpt --review` asks the reviewer about it, too. Code: `prompt` in `sculpting.py`, `ALWAYS` in `reviewing.py`. Test: `test_an_effect_is_asked_for_alone_whatever_its_words_are`.
- **Still open:** the evidence is one flame, drawn with these words in its own description. It also got another seed, and lost "standing upright" and "at its foot", which may have asked for a floor as well. The pillar still says "at its foot". How the effects come out has to be looked at when they are drawn again. Every effect counts as out of date now, because its words have changed.

### G62. A blow had one picture and the pose after it six

**Status: Partly closed. The Unity reader was not run in Unity.**

- **Seen:** measured on 60 figures and 3,480 sheets of a game. In an attack the blow itself was often one frame, and the pose after it was held for five or six frames that were alike. A fall stood for four frames, dropped in one and lay for five. Seen from behind, a weapon that goes down in front of the body was fully hidden for two to five frames of a blow, and nothing said so. Only figures with `mask` lines had a map of their parts, so for most of them it could not even be measured from the delivered files.
- **Cause:** `times` in `spriting.py` spread the frames of a wind-up evenly over the time up to the contact, and the others evenly over the recovery. The fast part of a swing is short, so it got one picture, and a hold is long, so it got many. A reader then played all of them at one `fps`.
- **Done:** an action that plays once has its frames where the figure moves. In Blender the surface of the figure is followed through the action, each corner counted by the surface around it, and the frames are put where it has moved equally far from each to the next. The contact frame and both ends stay. `seconds` says how long every frame is shown, the sheet keeps its length and the blow its moment, and `sprites.json` is schema 4. The Unity reader plays each frame for its time. Every sheet also says how far its frames are apart and how much of each held part every frame shows, and `faults` puts that into sentences. Code: `spread` and `Watch` in `render_program_sprites.py`, `spans`, `seconds`, `measured`, `shares` and `faults` in `spriting.py`, limits in `[sprites]`. Tests: `test_frames_go_where_the_figure_moves`, `test_every_frame_says_how_long_it_is_shown`, `test_a_sheet_says_how_far_its_frames_are_apart`, `test_what_fails_is_said_in_sentences`, `test_the_manifest_says_what_was_measured`.
- **Checked:** on two sculpted fighters, a knight with a hammer and an ogre with a maul, rendered from the same drawings and models at the even pace and at the new one, and measured the same way both times. Over the eight directions of each sheet:

  | Figure, sheet | Largest step, in usual steps | Equal frames in a row | Weapon hidden from behind |
  | --- | --- | --- | --- |
  | Knight, attack | 2.41 → 2.68 | 4 → 1 | frames 7 to 10 → frame 7 (0.20 → 0.17 of 0.70 s) |
  | Knight, heavy | 3.27 → 1.53 | 3 → 1 | frames 7 to 10 → 7 and 8 (0.29 → 0.29 of 1.00 s) |
  | Ogre, attack | 2.90 → 2.37 | 4 → 1 | never |
  | Ogre, heavy | 3.27 → 2.35 | 3 → 2 | frames 8 to 12 → 8 and 9 (0.38 → 0.35 of 1.23 s) |
  | Both, death | 2.17 and 2.02 → 1.25 and 1.31 | 2 → 1 | never |

  The sentences under `faults` fell from 8 to 3 for the ogre and from 12 to 5 for the knight. Those that stay are the hidden weapon and shield, and one pair of frames of the ogre that are alike from one direction. Looked at as strips before and after: the ogre's maul went from overhead to the ground between two frames and now has three pictures on the way down, and the six pictures of the pose after the blow are one picture and a recovery that rises from frame to frame. Nothing slides and no frame is out of order. The largest step of an attack stays above two because the wind-up and the recovery are spread each by itself: the knight's wind-up has 5 frames for a wide motion and his recovery 9 for a small one, which the `contact` frame of the program decides. Two runs gave the same moments and the same counts of covered points. Rendered at the even pace, the new code gives the pictures of the old one.
- **What it costs:** following the motion and asking the points took 7 and 12 seconds of the 74 to 96 and 123 to 153 seconds that Blender worked on the two, 7 to 10 in 100. The fast frames of a blow are short: 12 to 18 milliseconds each for the ogre. A screen at 60 pictures a second shows about one of them at a time, a slower one skips some.
- **Seen on the way:** two renders of one model are not the same byte for byte, also before this change. Of the 56 sheets of the ogre, 43 differed between two runs of the old code, by at most 2 of 255 in up to 1,100 pixels. A build that renders a figure again therefore writes its sheets again.
- **Still open:** the weapon is still hidden, since that is the arc of the blow in the program. The forge only says it. Loops keep their even pace and are measured, not changed. A held part that is skinned into the body is not asked about. The measure of a step is taken on the finished pictures, so two directions of one sheet can differ, and a part that moves inside the outline counts only by its change of shade. `ForgeSprites.cs` was changed and not compiled or run in Unity.

### G23. Two tests only passed on one machine

**Status: Closed.**

- **Seen:** `test_direct.py::test_walking_on_the_spot...` reads `~/t2mf-native`, so it failed on other machines.
- **Done:** it still checks how the request is read everywhere, and skips the clip itself with a reason where the exported clips are missing. `test_learn_sources.py` compared a path with one person's home folder and now checks the part after it.

### G42. Trying a small change took minutes

**Status: Partly closed.**

- **Seen:** most of the time between an edit and a look at the result was spent waiting. A set was painted from scratch each time, Blender rendered every action to show one, and the tests ran one after another.
- **Done:** each step was timed and the slowest was changed first. None of this adds a cache, so nothing can be out of date.

  | Measured on an RTX 3080 Laptop with 16 threads, 22 December 2026 | Before | After |
  | --- | --- | --- |
  | Build a battlefield with 40 trees, 6 lamps and drawn ground | 140 s | 28 to 35 s |
  | Render it in Blender | 37 s | 9 s |
  | Render one attack in eight directions | 73 s | 14 s |
  | All tests, one after another and in 8 processes | about 20 min | 4 to 6 min |

  - `program sprites` starts Blender with Vulkan and falls back to OpenGL (`sprites.graphics`). On this machine OpenGL took 45 to 65 seconds to start and stop in some runs, whatever was drawn. The pictures are the same to the eye: 0.1 to 0.3 of 255 apart on average.
  - `--only SHEET` renders one action, writes a contact sheet `look.png` and names the rest under `missing`.
  - Set pieces and ground are painted in threads. The colours of a surface point, the noise of the ground and the hold on a tone use faster arithmetic with the same result.
  - `scripts/run_tests.py` spreads the tests over several processes, and `--changed` runs those a change can reach.
- **Done later:** a second build of a game rendered every figure again and rewrote every file, and the game's engine then imported all of them again. `program build` keeps the sheets of a program while the request to Blender, the model and the code that renders and packs are all the same (`made_from` in `sprites.json`), and it does not write a finished file that has not changed. A different Blender is not noticed: delete the work folder after an upgrade.
- **Found later and fixed:** such a build still put every model together to learn that it was the same one. For 63 programs that took 8 minutes and 39 seconds and wrote nothing. A program whose words, drawings, settings and forge are those of the last build is not modelled again, and the same build takes 17 seconds. After a change to the forge itself every model is made once more, which took 6 minutes, and no sheet is rendered.
- **Found later and fixed:** both rules compared the forge's files byte for byte. Git writes the same file with other line endings on another machine or in a second checkout, so a build from there rendered every sheet again. The line endings of a file of the forge are no longer a change.
- **Found later and fixed:** a fighter whose weapon had a word its kit does not know was drawn, modelled and painted for five minutes before the kit refused it, and the programs after it never started. A build now asks every program first, with the rules its kit builds by, and names all that are refused at once. `--dry-run` and `program sculpt` ask too, and a refusal lists the words that can be used.
- **Found later and fixed:** a build that was stopped while a figure was rendered left it without its manifest, and every later build of the pack ended in an error at the comparison, also one for another program. Such figures are now named under `unfinished`, the comparison goes on without them, and they are rendered when they are built again.
- **Tests:** `test_program_sprites.py`, `test_run_tests.py`, `test_appearance_audit.py`, `test_sheets_that_would_come_out_the_same_are_not_rendered_again`, `test_what_is_made_of_the_same_things_is_not_modelled_again`, `test_the_line_endings_of_a_checkout_are_no_change`, `test_every_program_is_asked_before_the_first_is_drawn`, `test_a_figure_a_stopped_build_left_unfinished_does_not_stop_the_next`.
- **Still open:** Blender does not render the same picture twice to the byte. Of the 130 sheets and masks of one fighter, 56 came out with other bytes in a second run, at most 10 of 255 apart in a few pixels. After a change to the code that renders, a quarter of a game's files are therefore written again although nothing can be seen (672 of 2,838), and its engine imports them again.
- **Still open:** Studio, the sprite baker and the review pictures start Blender on their own and still use OpenGL. A picture in Studio waits the same minute here. They need one shared place that starts Blender. `test_synth.py` alone takes 3 minutes, because it draws with matplotlib.

### G24. The skin importer needs a newer trimesh than the package allows

**Status: Closed.**

- **Seen:** `pyproject.toml` allowed trimesh 4.4, but skin binding relies on behaviour from version 5. It asks for mesh nodes at the root of the scene, and version 4 writes them below a node called `world`.
- **Done:** the lower bound is 5. With 4.4.7, 28 tests failed, all with "mesh nodes must be at scene root". Some of them still failed with 4.11.5. With 5.0.0 the whole suite passes. The locked version stays 5.2.2.
- **Still open:** CI runs only with the locked versions, so a bound that is too low for another package would not be noticed.
