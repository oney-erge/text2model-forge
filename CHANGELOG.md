# Changelog

This project follows semantic versioning after `0.2.0`. During the preview
period, minor versions may change experimental worker and UI contracts.

## [Unreleased]

### Security

- Moved Pillow to 13.0 (`Pillow>=13.0,<14`; 12.3.0 has nine published advisories fixed in 13.0.0) and certifi to
  2026.10.19. The Security workflow's `dependency-audit` job was failing on these. The hash-checked
  `requirements*.lock` exports were regenerated with the pinned uv and now match `uv.lock`; they had fallen behind
  it (numpy 2.5.4, pydantic 2.14.1, trimesh 5.1.1 had been locked but never exported). The 448-test suite passes
  on this lock and `pip-audit` is clean.
  The pinned TripoSG Windows environment baseline (`resources/environments/`) moves to Pillow 13.0.0 as well;
  like the rest of that stack it still needs a live qualification run before the worker is promoted.

### Added

- **`program audit-figure FILE.glb`** looks at every movement of a finished figure and names what cannot be: a weapon or an arm in
  the body, feet under or above the ground, torn skin, a hand that does not touch what it holds. It renders nothing and takes
  seconds, so a whole set can be checked after every change. Depth is asked in the resting body, which open sleeves and thin cloth
  do not fool. The repairs for code that binds figures are in `asset_language/figure_clear.py`.
- **`strew ... shades METRES`** makes one more map of a measured land, `shade`: the ground under what stands there, for a forest floor
  and what grows on it. **`strew ... near METRES`** hands a line on to the engine as a rule, for grass and small stones that are
  too many to be set one by one. Lands without these words come out as before.
- **`scans.json` says which colour a scan is meant to have and which it has on average**, for surfaces and objects, both in linear
  light. A game can bring grounds and plants that were scanned in different light to one meadow. For a height map it says which part
  of the range from 0 to 1 is in use (`heights`).
- **A build of several programs compiles the next model while Blender renders the one before.** The card no longer waits for
  the processor between two figures. On a batch of finished fighters the compile was 17 of 55 to 75 seconds a figure. There is
  still one Blender at a time, and every file comes out the same.
- **`program build --kept`** takes every drawing and model as it lies in the work folder and makes only the sheets that
  follow from them. A new walk for a finished figure can no longer cost it its face: before, a drawing whose record did not
  match was painted anew without a word. A program that lacks something is named before the first one is built.
- **`carriage natural`** lets a body on two legs walk and run out of the way it stands. Each arm swings from the shoulder as it
  rests, so what a hand holds stays in its hold and the wrist is the one of the standing figure. The body goes over the foot
  that stands, the standing knee is nearly straight, and a foot rolls from its heel to its ball on the ground and not through
  it. Without the line a figure walks exactly as it did.
- **`hands with fingers easy`** puts a wrist at ease while the figure stands or walks. The fist goes along its shaft until
  the wrist is bent no further than a resting hand's (`ease` under `[hold]`), and every movement begins and ends in the
  hold the figure rests in, so a sheet that is cut where a movement begins does not jump. A second hand on a haft takes
  it the way round that asks less of its wrist. Without the word a figure is drawn exactly as it was.
- **`hands with fingers firm`** leaves a weapon in the fist as the motion turns it, as a figure without these hands holds it.
  The edge that goes ahead in a blow made a blade a line from the front and from behind, and the head of an axe was gone.
- **`pace even`** keeps every sheet of a program at an even pace. Frames that follow the motion gave a wind-up one or two long
  pictures and a swing many short ones, and a small figure seemed to wait and to twitch.
- **A sheet says when a held thing is in the body.** The points that are asked whether they are seen are also asked whether the
  body closes around them (`inside` under `seen`, limits `sprites.inside` and `sprites.sunk`), and `faults` says it in a sentence.

### Fixed

- **Masks were pictures of the figure in Blender 4.5.** The render program showed its marks with the material override of the
  view layer, which does not reach the copies of a figure there, so every mask was the figure in its own paint. It now puts the
  marks on the shapes themselves. In Blender 5.1 all 57 masks of a fighter come out pixel for pixel as before; 4.5 has not been
  run with it yet. Each sheet with a mask also says how much of it is no mark (`painted`), and from 20 in 100 on that is a
  sentence under `faults` (`sprites.painted`): right masks reach 7 in 100, the wrong ones had 55 and more.
- **Hands with fingers turned every weapon away from its stroke.** What a wrist could not do, the weapon gave, in a blow as much
  as at rest: on 202 figures of a game the weapon was more than 20 degrees off the line its stroke asked for at the worst moment,
  38 degrees in the middle. In a blow the weapon keeps the line of its stroke now and its shaft leans in the fist instead
  (`off_the_stroke_deg`, `shaft_in_the_fist_deg` in the report). Between two blows nothing changes.
- **A stout figure stood in its own shield.** The arm of a shield was left as the motion had it, which is made for a slim body.
  The forearm keeps its slope and the upper arm carries the shield further out until it clears the hips, the chest and the head
  (`shield_carried_out_m`).
- **No blade left its streak.** Since a sheet can have a camera of its own, the way of the blade was measured before the figure stood in
  the scene. Blender does not move what is not in the scene, so every blade counted as still and `trail` drew nothing. The figure stands
  there now while its way is measured. `sprites.json` says in how many frames a sheet shows its streak (`streak`), and none at all is a
  sentence under `faults`.
- **The way back after a blow no longer leaves a streak.** A streak ends with the last pose of the blow (`goes_back_s` in the report), and
  its light falls off faster with the pace of the blade.
- **The front of a skirt hung behind the legs of someone who stands with bent knees.** The cloth began on a body that had bent its knees
  already, so its front started inside the thighs and was pushed out at the wrong side. It begins as it was drawn now, and the body takes
  its first pose in it.
- **A cloak was pulled along by the arm in front of it.** Where the volume solver gave a point of the cloak to the forearm alone, taking the
  arm away left nothing, and the old weights stayed. Such a point moves with the cloak beside it now. On one figure of 131 that was 23 of 100
  points, and the area of torn triangles in its blow fell from 1.58 to 0.23 of its height squared. A spot on the edge of a cloak that only
  lay near an arm is no longer cut out of it as a piece of the arm.
- **A sleeve tore where the arm lay on the body, and the back of an elbow stayed with the coat.** Where an arm is not alone at some height,
  `drape` went straight from the last height below to the shoulder. It takes the width and the place from the other arm where that one lies
  clear, and follows an elbow that bends behind the line. A strip of a cloak that has grown to an arm no longer counts as the arm.
- **The tip of a drawn fist floated beside the new hand.** The drawn fist is looked for down to nine finger's breadths below the wrist,
  and a long narrow one reaches further. What hung on the body by the fist alone goes with it now.
- **A knee guard hung on the hem of a coat, and scraps of the hem floated beside a leg.** `drape` tells cloth from leg by how far a point
  lies from the bone. What sticks out between the tails of a coat went to the cloth, and folds that touch the leg stayed on it as
  loose crumbs. Each side now gives up what it cannot hold: cloth comes down from the waist, and what the body shows below the waist
  belongs to a foot, a hand or the trunk.
- **A thumb and the tip of a wing floated beside a figure in long clothes.** Where an arm is cut free of the robe, a small piece could
  lose the arm as well. What the cut would leave without any other hold is counted to the arm now.
- **A weapon floated beside a figure that stretched out an arm.** Both arms are taken to hang alike, so one that points sideways, or a
  scabbard taken for an arm, put both hands into the air. A body that is to hold something is now refused when its hands are not
  where its arms should end. Of 143 fighters with something in their hands this found the five whose weapons floated and no other.
- **A candlestick was carried by its candle.** The forge turns a weapon so that its heavy end is up, and a candlestick, shears and a
  hooked pole have their heavy end below. `sculpt ... way drawn` leaves a weapon the way up it was drawn.
- **A shield hung beside its carrier.** It is now pushed out until its inner side touches the arm over the same spot. Before, the
  deepest point of the shield was held against the nearest point of the fist, and on a curved shield the two lie far apart: on three
  fighters it stood off 24 to 42 cm and now 16 to 20.
- **A figure made on another computer counted as another figure.** Two processors differ in the last digits of a number, and that
  alone had every sheet rendered again. Models are compared to a millionth of a metre now.
- **A piece that nobody placed stood in the middle of the road.** A set that takes its pieces from a shared file now shows only
  those it places or scatters. A piece on its own still stands in the middle.
- **Dark cloth was cut away with the backdrop.** The shaded side of a dark skirt, a trunk or a hammer has nearly the hue of a pale
  screen, and the cutter took it, so good drawings became figures in tatters. A dark patch that begins at an edge now stays, and a
  shadow, which fades in, still goes. Of 933 drawings of a game 142 had lost more than half a part in a hundred, the worst one
  eight. Drawings that were cut before stay as they are, so finished figures do not change. Delete `front.png` of a part to have
  its kept drawing cut again.
- **A hand closed on the air beside what it holds.** It closed at the middle of the outline of a weapon, and a pennant on one side
  or a lamp that came out deeper than it was drawn moves that away from the shaft. The hand now looks for the shaft. Of 148 things
  that the figures of a game hold, 145 keep their place and three moved into the hand, one of them by 18 centimetres.
  A grip where nothing of the thing is gets a sentence under `faults`.

### Added

- **A throw reads as a throw.** `strike ... throw` now loads behind the shoulder with the free hand on the target, lets go with the arm
  at full length and swings out. A hand with fingers opens as the weapon leaves it. Before, a closed fist went on without a weapon
  and the weapon was back in it the moment the figure stood still. Now the hand takes the next one from the belt first (`back_s`).
- **A loincloth hangs and the legs stay whole.** `drape body strips` lets only what hangs between the legs swing. `drape body` took the skin of
  bare legs along, which left an open knee in a crouch. `without drape` leaves out a line that a program shares or takes from another.
- **A spear is thrown as a spear.** `strike ... hurl` keeps the point on the target from beside the ear until the spear leaves the hand
  at full reach. `throw` turns its weapon back over the shoulder first, which suits a knife or an axe and not a long shaft.
- **Hands that hold.** `hands with fingers` gives a sculpted figure hands with four fingers and a thumb in place of the fists it was
  drawn with, in the same size and with the skin or glove that was drawn, closed around the shaft of what it holds. A fist drawn in steel becomes a
  gauntlet of plates. A weapon finds its own shaft, thickness and edge and lies in the fist the right way round. Every blow lands with
  the edge in the plane of its swing, and who stands holds a sword upright. Hands stay outside a stout body and a wrist bends as far as
  a wrist does. The second hand closes on a haft, an archer's
  fingers take the string and stop at the body, an arrow is there only while the string is held, and a shield lies against the arm.
  A figure that carries nothing keeps its hands, claws or paws as they were drawn.
  Programs without the line come out the same to the byte.
- **Long clothes hang and swing.** `drape body` cuts a robe, a skirt or the tails of a coat off the legs of a sculpted body and hangs
  them from its waist. They keep the shape they were drawn in, follow late, are pushed out by the legs, stop at the ground, and lie on
  someone who falls. A hand that was grown together with the robe is cut free, so a raised arm no longer pulls it up. All of it is
  recorded as turns of joints, so a game needs no cloth of its own. Programs without the line come out the same to the byte.
- **Drawings are shown as large as judging them takes.** `program build ... --stop-after drawings` draws a whole pack and stops.
  It leaves pages with every drawing 480 pixels high beside all the words it was asked for with, its seed and the refused seeds.
  `--stop-after models`, `program sculpt --stop-after drawing` and `--tries` leave the same pages, and a build with `faults` leaves
  pages with the frames that they are about.
- **Lost pieces and single wrong frames are found.** Every sheet says for each frame how much of the figure touches the rest of it
  nowhere (`loose`) and how much is elsewhere in this frame only (`alone`). `faults` names what is over the limits of the same
  names in `[sprites]`. On 167 figures of a game it found a floating shield, a foot in the air and the loose tip of a staff.
- **`called "WORDS"` says what a drawing is told it shows.** Before, that was always the title of the program, and an image model
  reads every word of a title. `without NAME ...` leaves lines out that a program shares with its set or takes over with `like`.
  Programs without these lines keep their revision and their drawings.
- **A camera names the sides that a game shows**, such as `directions south,southeast,southwest`. A figure rendered from four
  sides instead of eight took 31 seconds instead of 42 and half the space.
- **A new measure renders nothing.** The code that makes the pixels of a sheet and the code that measures them are two files now,
  and `measured_from` in `sprites.json` covers the second. When only a measure or a limit changed, a build measures the finished
  sheets again. The first build after this change still renders every figure once, because older sheets do not have the two marks.
- **A bow drawn from its edge is drawn again.** It looks like a stick, and its model was a board as wide as the archer.
- **The programs of a pack are modelled in one session.** `program build` draws and models everything it was asked for stage by
  stage, so each model loads once for all programs instead of once for each. `--stop-after models` does only that part, and the
  rendering can follow while the card works on the next round. Loading alone took 45 of the 164 seconds of a figure on an RTX 5090.
- **More than one surface on the ground.** `lay PART X Z WIDTH LENGTH [TURN] [straight]` lays a frozen pool, a field of ash or a
  floor of planks into a drawn set, over the road where it lies on it. Without `straight` its shore is ragged.
- **A road of laid stone.** `path ... straight` ends the road in a clean line with a dark joint. Before, every road frayed into the
  grass, also the marble avenue of a palace. A program without the word keeps its bytes and its revision.
- **A piece is made once for all programs of a pack.** When another program of the same work folder has a piece with the same
  words and seed, its drawing, model and paint are copied. Thirteen sets that share twenty of their pieces need those twenty once.
- **`placed` says what a thing is.** Every placed copy names the `shape` and the `paint` of its part, so a game knows which one
  is a fire and what color it burns without a list of its own.
- **No frame of a blow is too short to be seen.** Since the frames stand where the figure moves, the fast ones lasted 14 to 23
  thousandths of a second, and a phone at 30 pictures a second left them out. `sprites.shortest` (0.034 seconds) is the least now;
  the held poses give the time, and the blow still lands when it did.
- **A thing stands on the bottom of its picture.** `finish ... foot SHARE` moves what is painted down (or up) until its lowest
  point is that share of the height above the bottom edge. A game puts a picture down by its bottom edge, and a low thing drawn
  in the middle of a square page hung above the ground.
- **A work folder moves with its game.** `pack.json` remembers where it delivered as the way from the work folder, not as a
  whole path. A game and its work folder that were made on one computer can be copied to another, under another path, and built
  further there. Before, the second computer was refused with "use another work folder". What an older forge wrote down is still
  read.
- **Sheets are measured.** Every sheet in `sprites.json` says how far its frames are apart (`steps`, `largest_step`,
  `equal_frames`) and, for each thing the figure holds or wears on an arm, how much of it every frame shows (`seen`), with or
  without `mask` lines. `faults` says what a person should look at in sentences, such as "attack, north: the weapon is hidden
  in frame 7, for 0.17 of 0.70 seconds". A build goes on and counts them, and `pack.json` keeps them. The limits are
  `hidden`, `jump` and `same` in `[sprites]`. Measuring took 7 to 10 seconds in 100 of the time in Blender on two fighters.
- **A body without the weapon that its name mentions.** The name of a program ("Deserter with a longbow") is part of what its body is
  drawn from. What a held part is called is now left out there, because the figure came back with two bows. Bodies whose name says
  such a word are drawn anew at their next build.
- **Real things from open libraries.** `scan PART surface|object|sky "LIBRARY:NAME"` gives a part scanned ground, a scanned
  thing or a measured sky from Poly Haven or ambientCG, both public domain. `program find` searches them.
- **Measured land.** `scan PART land "swisstopo:46.4449,7.7264" size 8064` makes a height map with 16 bits from the laser survey
  of Switzerland, and maps of rock, loose stones, wet ground, water, hollows and ridges beside it, with every river and lake as a line. `squares 8` adds
  the land and its water as GLB models that fit together. `program find land` looks up a
  place. A valley of 8 by 8 km took 98 MB, 12 seconds to load and 40 to work out on a processor.
- **Woods and boulders on a land.** `strew valley fir on ground each 60 groups 250 below 1950.0` sets many of one thing where a map of
  the land says that they belong, and writes the place, height, turn and size of each into `strewn.json` for the engine.
- **Models for real-time engines.** `model TRIANGLES levels N texture PIXELS` with `program model` makes light GLB files with
  their own UV layout, baked paint, a normal map, lighter levels and one clip for each phase. Each level is compared with the
  full model. `program build` delivers models and scans beside sprites and pictures.
- **Generators that make their own surface.** With `sculpt.geometry = "trellis2.4b"`, `sculpt` keeps the
  million triangles, the color, the gloss and the metal of the model, gives it a skeleton and paints nothing over it.
- **A card smaller than the model.** A worker's manifest can name the least memory it runs in (`least_bound_gb`). The admission
  then admits a job for what is free and tells the worker that bound. TRELLIS.2 keeps one of its parts on the card at a time,
  reports the peak of every stage and confirms the bound, so a card with 8 GB is no longer refused. One figure at
  `pipeline_type` 512 took 320 seconds on an RTX 3080 Laptop. The finer ones are not measured there yet.
- **A worker in WSL with a user of its own.** `wsl_launch.py --user NAME` runs the worker as that Linux user and not as the
  distro's default one, which is often root. `build_smoke_request.py --text KEY=VALUE` and `--parameter KEY=VALUE` set what a
  test request asks for, such as `pipeline_type`. Workers are also told where Windows keeps its programs, without which
  `nvidia-smi.exe` does not start.
- **Blows without a weapon.** In the armour kit `swing` may name the body of a figure whose hands are empty. Claws, fists and paws then use
  the same strikes and described attacks as a weapon does. Clips with a weapon do not change.
- **Photographs instead of paintings.** `look real` changes what drawings are asked for, and `picture ... scene view wide` fills
  a screen. Programs without these lines keep their prompts, revisions and files.
- **Fighters and sets from words.** The asset language has `style`, `sculpt`, `landmark`, `picture`, `place`,
  `scatter` and `include`. `program sculpt` draws each part with the local image model and models it with TripoSG 1.5B on an 8 GB
  card. `program preview --armour|--diorama PROGRAM --art FOLDER` measures the body's joints, paints it with its own
  drawings, binds it and animates it. The GLB uses an ordinary texture.
- **Armed combat for the armour kit.** Lighter and larger bodies, bows and off-hand weapons, eleven named strikes
  (`strike PHASE NAME`), `march`, `stagger`, block, hit, shoot and fall, with the contact time of every attack in the
  report. New `--diorama` and `--emblem` kits build a set or an icon from code.
- **Game sprites from a program.** `camera` and `sheet` lines with `program sprites` render one, four or eight
  directions in Blender and pack sheets with pivots, contact frames and launch points.
  A set's manifest lists where every placed part is in the picture. The paint of a set piece starts from the side its
  drawing shows, which is found by comparing the model with it. Drawn ground is joined from patches along the least
  visible seam, without mirrored repeats, and scattered trees keep clear of what was placed. Set pieces are painted from the height of the
  camera, and `deep` on a `sculpt` line says how far a building goes back.
- **Sets that belong together.** `setting`, `dress`, `tone`, `light` and `glow` lines shared through `include`, and
  `program compare` to measure a finished set and name the odd one out. `picture ... scene` paints a full page.
- **Ranks and variants.** `like "FILE"` fills in everything a program leaves out from another one, and starts new drawings
  from the ones made there.
- **Models that match their drawing.** A model is compared with its drawing as soon as it is made. One that shows something else is
  made again from the next seed, up to `sculpt.redraws` times. A bow or a blade that is right but came back edge on is turned. The cutter takes the
  strength of the backdrop from the drawing itself, so a backdrop that was washed out by a second drawing leaves no patches.
- **Things ready to show.** A `picture ... object` loses the shadow and the glow painted on its backdrop, is checked like a
  held weapon when its part names a shape, and can lean with `turn DEGREES`.
- **Interface frames.** `frame` lines and `program frames` cut panels, buttons and bars out of drawn materials.
- **Stances, magic and attacks written in the program.** `stance ready|spear|staff`, six new strikes, and `attack` with
  `key` lines for motions of your own. `program attack NAME` prints a built-in one to start from.
- **Attacks and ways of moving in words.** `attack NAME from high-right to low-left lunge weight 0.8` describes an attack
  by its path and the compiler finds the poses. `temper weight W fury F crouch C` changes how a figure does everything.
  `program ask` turns a plain sentence into either line with the local model.
- **Effects.** `picture PART effect METRES "WORDS"` draws fire, lightning or smoke that shows what is behind it.
- **Effects that move.** `life PART SECONDS FPS [loop]` gives an effect a life out of `flow`, `drift`, `grow`, `spin`, `fade`
  and `flicker`. The frames are worked out from its one picture on the CPU. `program build` delivers them as a sheet in
  `sprites.json`, and the Unity reader plays it like an action of a figure.
- **Blade streaks.** `trail #RRGGBB` lets every swing leave a streak on the sprites, drawn from the weapon's real path.
- What a program says itself wins over a line it includes, so one figure can move or be lit unlike its group.
- **Drawings that start from another drawing.** `base` keeps soldiers of one army or the states of one building alike.
- **Drawings are looked at.** `must PART "FACT"` and `program sculpt --review` ask the local vision model and draw again.
- **Painted sides.** After a body is modelled, its sides are painted over a picture of the model itself.
- All parts of a program share one load of the geometry model.
- **Shoulders are measured at the shoulder.** Armour used to hide the armpit and put the joint at the elbow, which
  halved the reach of every sculpted fighter.
- **Unusable drawings are caught.** Upside-down weapons are turned, ground under the feet is cut away and swords with
  two ends are drawn again from another seed. Light of the backdrop is taken off the subject.
- **[Gaps](docs/gaps.md)** lists everything one full production run was missing, what was changed and what is open.
- **Faster models on a small card.** The TripoSG worker keeps one model on the card at a time and follows the surface
  instead of searching around it. Finding the surface of a body takes 7 to 10 seconds instead of 32 to 266, the worker
  needs 3.5 GB of free memory instead of 5.4, and the meshes are the same.
- `deep` on a `sculpt` line cuts off only what the front view does not show. It used to take the wall between two towers
  with it. `program sculpt --tries N --review` is refused with a reason, because tries are only drawn.
- **The picture fits the figure.** `camera ELEVATION PIXELS` needs no size any more, and a set can share the line.
- **Sheets of half the size.** Every frame has a cell and a ground point of its own, so a wide swing costs no memory in the
  frames beside it. `sprites.json` lists them under `cells` and has `schema_version` 2.
- **Faster sprites.** One picture now shows a figure from all its directions at once, so a fighter renders in about a
  third of the time. Sheets are packed in threads and only where a frame shows something. The sheets look the same.
- **Shorter waits while working.** Sprites are rendered with Vulkan where the card has it (`sprites.graphics`), which
  saves up to a minute of start time. `program sprites --only SHEET` renders one action and a contact sheet of it. Sets
  build four times faster. `scripts/run_tests.py` runs the tests in several processes, or with `--changed` only those a
  change can reach.
- Binding with volume weights takes seconds instead of minutes on the CPU (Dijkstra on the solid cells, equal results).
- **No Tencent code in the geometry step.** TripoSG's network source carries the Tencent Hunyuan Community License, so its
  two networks were written again and give the same meshes. The worker now needs only TripoSG's MIT weights: no checkout
  of its repository and nine packages fewer. `TEXT2MODEL_FORGE_TRIPOSG_SOURCE` and `_COMPAT` are no longer read, and the
  candidate and worker are cleared for release.

- **The run checklist now steers the whole run.** Requirements keep positions ("on the front", "around the middle"),
  your words correct the model's list, and two system rows (one object, nothing floating) are added. The judge no longer
  sees the whole brief, counts by locating parts, judges small colors and materials on a crop, and keeps verdicts per
  candidate. Reviews are written from those verdicts instead of broad model reviews. Every applied repair is recorded,
  verified, and stopped after two ineffective tries; `[optimizer].chooser` runs the model, preset or retry arm.
  Studio, the report and MCP list the repairs; `scripts/scorecard.py` scores the judge on a labelled set.
- **Faster painting and diagnostics.** Painting skips the atlas bake whose output the vertex colors replaced; vertex
  projection runs in NumPy (4.1 s to 0.8 s on a 180k-vertex chest, same colors); the geometry diagnostic renders shared
  views once (6.5 s to 4.8 s, same pictures); ComfyUI is polled every 0.25 s.
- From the first live runs of the checklist: part questions quote your words for that part (parts of crates were not
  recognised without them); painted features such as stripes are no longer judged on bare 3D shape; "no back panel" no
  longer also asks for a panel at the back; objects are placed from boxes alone (the head question left them empty);
  "middle" means the middle; a part named with a material is checked for it; a floating piece fails only the item on
  its side.
- A stripe whose requested color covers under 8% of the object now fails (faint scratches had passed), a stopper that
  is not tan or brown is not cork, and "at one end" is asked as where, with a look from above.
- **Motion limits are said at intake**: an animated asset without exactly one right-hand weapon is warned at D0.
- Fixed: a correction applied at an AI-decided gate was recorded on a discarded copy of the run, so it was never
  verified. Concurrent model calls no longer overwrite each other's records.

- **Faster 3D step.** The launchers install a vectorized surface-net node into ComfyUI; the same Hunyuan3D mesh
  comes out and the shape job takes about half as long.
- **Your requirements are judged one by one.** D0 lists what the brief asks for (parts, counts, materials, colors,
  which hand, shapes, states, absences), each quoting your words. D1, D2, D3, D8 and D10 judge every requirement they
  can show with the brief, measured numbers and chosen pictures; a failure rejects the attempt, and the optimizer
  words the repair, repaints (`surface.repaint`) or routes the defect from the final check back to the concept, 3D or
  paint. Verdicts per stage appear in Studio, the run report, `make`, campaigns and MCP status. A green asset is now
  drawn on a magenta or blue backdrop instead of being keyed away with a green one, and painting starts from the
  requested color.
- **Autonomy levels 1 to 3** (`[autonomy]`): who signs off at each gate. AI-judge decisions use the same append-only,
  hash-bound record, tagged `actor = "ai_judge"`; an AI-approved final asset is not releasable until a person runs
  `confirm-release`. See `docs/autonomy-and-optimizer.md`.
- **Judge-and-optimizer loop** (`[optimizer]`, on by default): a failed D2 or D3 attempt, or an AI-rejected D1 gate,
  gets one typed, bounded correction from the vision model; blinded two-order A/B comparison keeps the best attempt;
  every episode is logged. D3 hard-gate failures are corrected instead of ending the stage.
- `text2model-forge make`, `export`, `report`, `confirm-release`, `judge-agreement`, `experiment` and
  `score-preferences`; a portable export bundle with a hash manifest; a per-run HTML report.
- `text2model-forge mcp`: a stdio Model Context Protocol server with typed tools.
- **Image-first projects**: a reference image (CLI, Studio upload or MCP) is cut out deterministically and used as the
  concept candidate; no learned matting model is involved.
- Studio **Set up** page: model catalog with sizes, licences and pinned SHA-256, resumable verified downloads with
  per-file progress, reviewer-model pull, and a header indicator while a download runs.
- Pinned, checksum-verified portable Blender 4.5.17 LTS in the Linux and Windows installers; `--concept-model`
  (Z-Image Turbo by default, about 12 GB, instead of Qwen Image 2512 at about 30 GB).
- Output budgets by intended use, checked at D9; judge-versus-human agreement report.
- `scripts/fresh-machine-check.sh` and a CI workflow that runs it on four distributions.
- **Brief checks**: D1 checks every concept against what the brief counts (legs, wheels, drawers, one object, round
  seat), adds prompt words that make the image model draw them, and keeps generating until one passes.
- **Measured gates**: D2, D3 and D10 reject on measured geometry (supports, seat, sheets, strands, floating pieces,
  holes, budget). Static D10 defaults to a checklist verdict when measured and visual results are available. `shadow` retains the broad review for comparison.
- Directional sprite QA compares whole clips across directions, ignores fully transparent RGB and flags side views that may face the same way. [Directional consistency](docs/sprite-renderer.md#directional-consistency)
- `judge-bench`, `profile` and `campaign` commands; run tracing (`trace.jsonl`, model calls, `env.json`);
  `docs/pipeline.md` and `docs/run-data.md`.
- `hands-off` profile: never asks and releases AI-approved assets.

### Changed

- **The Unity reader makes all controllers in one go.** Each new controller cost Unity a refresh of the whole project, about a
  second in a project with 28,000 files. `Animate` now creates their files together, fills them and saves once.
  `ForgeSprites.Together` is public, so a game can put its own prefabs of the figures into one go as well. Built that way in
  Unity 6000.5, 223 figures play as before.
- **A blow gets its pictures.** An action that plays once (a blow, a flinch, a fall) is no longer drawn at an even pace, where
  a fast blow had one frame and the pose after it five or six that were alike. Its frames stand where the figure has moved
  equally far from each to the next, the `contact` frame stays on the moment the blow lands, and the wind-up and the recovery
  are spread each by itself. `seconds` in `sprites.json` says how long every frame is shown. The sum is `frames / fps` and the
  contact comes after `contact / fps` as before, so `fps` still holds for a reader that ignores the field. Loops are unchanged.
  `sprites.json` is schema 4 now. Every figure is rendered again at its next build. Drawings and models are kept.
  `[sprites].moments_between = 0` brings the even pace back.
- **The Unity reader plays each frame for its own time.** `ForgeSprites.cs` reads `seconds`, and `ContactSeconds` follows it.
  A file of schema 3 is still read and plays every frame for `1 / fps`. The reader was not compiled or run in Unity here.
- **Fighters look at their foe.** The head of an upright figure stays on the way ahead while its trunk turns and bends, as far
  as a neck goes, and only a hit, a stagger and a fall take it along. `nod` and `look` in an attack written in numbers are
  measured from the foe and no longer from the trunk: leave them out unless the figure is to look somewhere else. A strike
  bends the back by at most 26 degrees, and the hips and knees take a part of the rest. Every upright figure moves differently, so
  its sheets are rendered again at the next build. Drawings and models are kept.
- **A bow that can be seen.** A bow leans over by 25 degrees to the side of the string hand and is no longer a line from the
  front and from behind. The arrow still points at the target. Between shots an archer holds it low before the body, where it
  does not go through the legs.
- **An effect is asked for alone.** `picture PART effect` now says itself that the thing floats in empty darkness, without
  ground, wall or frame, and `--review` checks it. No program has to say so. The next `program sculpt` draws every effect again.
- `qwen3.5:9b` is the default reviewer (installer, launchers and profiles, through Ollama). Hidden reasoning is off for
  structured calls unless a caller asks for it.

### Fixed

- **A picture that fills its frame can start from another one.** `base` on a `picture` of the kind scene, icon, surface or
  effect ended every build with `program: 'none'`: the forge looked up the backdrop of the base drawing, and such a picture has
  none. One face at three ages, or one town by day and by night, can now be three programs with one base.
- Paint cameras were framed from the spec's size in metres while the mesh is in the generator's units, so the seat
  and feet were never painted (28% of vertices on a 0.45 m stool, failing D8).
- Backdrop seen through the subject (between a stool's legs) stayed in the cutout and became solid walls.
- Every model call spent its token budget on hidden reasoning before retrying; AI approvals were all marked
  "needs attention"; the D2/D3 reviewer rejected untextured meshes for missing wood grain.
- A small hole could lose a measured leg, and a thin seat read as separate regions.

- D2 is decided by its measured checks and one "same parts as the concept" question. The broad review it replaces
  vetoed 28 of 54 failed mesh attempts in the 27 November campaigns although every measured check passed.
- The optimizer repairs instead of guessing: a failed check produces a labelled failure card (where the stage sits,
  the failed check and its value, what is normal there, what earlier attempts changed and did) and a short list of
  changes from a versioned repair playbook. The model names the check it targets and the episode records whether it
  was fixed. Seeds are drawn by code. A defect the concept caused (a hidden leg rebuilt as an extra one) can be routed
  back to D1, with the playbook wording what the new drawing must show (never for a supplied picture). Software errors
  and reviewer outages no longer reach the optimizer.
- The thin-sheet and strand measurements no longer count the corners of solid parts (a plain cube reported four to
  ten "ambiguous strands"). Measuring a cleaned mesh takes 0.5 s instead of 2.4 s.
- The repair shortlist shows what each change actually did in saved runs, with plain retry as the baseline.
- The surface mediator runs only when the surface review raises a problem.
- Generated characters are checked for franchise likeness at D1 (the reviewer names the copied character or writes
  none). An unsure final visual answer gets one second look with the renders cropped to the asset. After a
  rollback, a correction no longer builds on settings from discarded attempts.
- Painting caps its sampler steps at 10 (`stages.D8.steps`): on a stool, crate and chair the bake took 19.5 s instead
  of 28 s with no visible difference. The cap never raises a Turbo checkpoint's own count.
- Native Windows: painting looked for its models in the Linux ComfyUI folder, so D8 always failed and **Set up**
  downloaded where ComfyUI does not read. The installer now unpacks ComfyUI with Windows' own `tar` (no 7-Zip, no
  administrator prompt), resumes interrupted downloads and no longer prints internal JSON and worker lists.
- Three-legged briefs: concepts now draw the single leg at the back (a front leg hid a fourth one from the image-to-3D
  model), the leg count no longer drops that farther leg, and an unreliable "every leg reaches the floor" check is gone.
- Props were prompted with character instructions (a standalone sword was drawn held by a person), and characters
  carrying nothing were given a sword and shield.
- Long thin subjects (swords, spears) failed the D1 framing gate; a concept whose subject was keyed away with the green
  backdrop passed it.
- The D1 reviewer counted the green cut-out backdrop as a defect; a reviewer pick of an unoffered base failed the run;
  a veto that named no defect kept regenerating concepts that met the brief.
- D8 measured the paint change over the whole frame (failing thin objects), started "oak" gray and "weathered"
  materials red. Clean motion and surface verdicts no longer mark a result "needs attention".
- Animation: the motion stage, `doctor` and `make --animate` name the CC0 donor download; an unarmed character stops
  at motion with a plain reason instead of a Blender traceback. The completion page says which check failed.

- A stock Ubuntu or Debian install failed on its first command (`python3` without `python3-venv`; the `uv` fallback
  made an environment without pip, and an environment that cannot install packages was treated as healthy), and
  `repair` could not recover it.
- The Ollama installer step failed without `zstd` and reported the wrong cause.
- `StudioCoordinator.submit()` silently dropped a decision that arrived while the drive thread was finishing, leaving
  the run `running` with nothing driving it.
- `concept_review_limit` defaulted to 3 while the qualified reviewer accepts one or two images, so the first live D1
  review of a three-candidate run failed with "accepts one or two concept images". It is now capped at 2; the extra
  candidates are still generated and selectable.
- A fresh install could not complete stage D8: neither launcher nor the Studio installer fetched the depth ControlNet
  (`controlnet_depth_sdxl_xinsir.safetensors`, 2.5 GB, Apache-2.0) that the surface pass loads, so ComfyUI refused the
  workflow with an HTTP 400 after D1-D3 had already run. Found by the clean-container autopilot run. Both launchers and
  the **Set up** page now install it, and Doctor has a check that names the missing file and the fix.
- No install could pass stage D8: its lineage gate requires the painting weights' hashes in a model registry that
  nothing wrote. Studio now records a file whose SHA-256 matches the pinned catalog value; any other is registered by
  a person (`register-model`). D8 checks this before painting.
- A static prop failed D8's coverage gate because every view looked down at it; static assets are now also painted
  from below (on a three-legged stool, unseen vertices fell from 8.2% to 1.4%). The 8% gate is unchanged.
- `make --image` and the MCP `create_asset` tool with `image_path` always failed ("studio run already exists"):
  the picture was written into the run folder before the run was created.
- The Set up page's **Remove** buttons were nested forms, so once any model was installed, **Download selected
  models** did nothing and **Remove** started a download.
- MCP decisions were recorded as a person's, and an agent could confirm its own release. They are now recorded as
  an agent's, and `confirm_release` is no longer an MCP tool.
- The retry after "start your AI services" dropped the reference image and the autonomy and correction choices. A
  picture alone now starts a project in Studio and MCP, as it did on the command line.
- The run time budget counted time spent waiting at gates, and `make --resume` ignored `--max-minutes`. The unused
  `max_stage_minutes` setting is removed.
- Reports said "within budget" for runs that never delivered a model, and repeated experiment trials overwrote
  each other in the paired comparison.
- Painted surfaces came out pale and washed out: sRGB pixels were written into Blender's linear vertex colour, which
  encoded them twice. Vertices no camera saw now take the mean painted colour instead of an olive marker.
- D8 painted SDXL base with Turbo-model settings (7 steps, CFG 2.5), flattening every surface; the settings now follow
  the checkpoint. Its built-in style asked for dark-fantasy blackened metal on any asset; it is now neutral, and an
  asset's look comes from its own brief.
- A game asset shipped at three times its triangle budget: cleanup now decimates to fit the budget.
- D10's AI "review" was written by code with a fixed confidence, so autopilot approved the final asset without looking
  at it. The reviewer model now compares the delivery board with the approved concept.
- The optimizer's corrections did not accumulate: each retry applied only the newest one, so a mesh needing both a
  remesh and a fragment filter never got both. Corrections now build on the best (or last) attempt's settings.
- A failed cleanup said only "failed the topology gates"; it now says which checks failed and by how much, which is
  also what the optimizer sees.
- The proposal schema cache was keyed by operation names, so a run could be offered a 3D backend only available to
  an earlier one.
- Exported run reports no longer carry local paths from worker errors, and Studio no longer calls an AI-approved,
  unconfirmed asset "ready".
- A reviewer answering `"confidence": 100` had its whole review discarded as unavailable.
- The surface pass's ComfyUI client threw away the explanation ComfyUI sends with a 400 (which file or node it
  rejected), leaving "Bad Request". The explanation is now part of the error.
- The AI judge no longer treats its own failed review (a timeout or error placeholder) as a rejection of the work: it
  goes straight to the stuck policy, and picks by deterministic quality score when it has to ship blind.
- The optimizer only offers an image-to-3D backend that can run here, and a correction that crashes is rolled back
  (recorded as `failed_to_run`, never proposed again) instead of failing the stage. Both were found on the first
  live autopilot run, where the judge correctly caught a four-legged stool but proposed a backend that was not installed.
- On Linux and macOS the model install script (`install_qwen_image_edit_models.py`) linked Hugging Face's symlinked
  cache entry and left a dangling link, so a full local install failed on a clean Ubuntu at the first model. It now
  resolves the link and names files from the requested filename. Found by the fresh-machine run, reproduced on the old
  script on real Linux, regression-tested.
- A freshly cloned ComfyUI refused to start from the launchers (`main.py: error: unrecognized arguments: --normalvram`),
  because current ComfyUI removed the flag. Both launchers now pass only the flags `main.py --help` advertises. Found
  by the fresh-machine run after the model install succeeded.
- A correction that fails for any reason, memory included, is rolled back before the generic out-of-memory retry (which
  used to replace it with settings the backend ignores), and a crash past the stage's attempt limit opens the gate on the
  best attempt instead of failing the run. The crashed attempt gets its own review record, so an autopilot gate decides.
- `make --out` writes a partial bundle (best geometry, report, hash manifest, marked `geometry_only`) when a run fails.
- Launchers no longer say "Asset Forge", and a core install no longer announces that it is starting AI services.

### Added (earlier in this release)


- Public-release security, contribution, support, licensing, and release
  infrastructure.
- Static-prop golden-corpus specification and evidence contract.
- Cross-platform PowerShell and Bash setup/start/repair/doctor launchers.
- Docker Compose control-plane deployment.
- Hardware preflight, 8 GB experimental profile, headless Studio decisions,
  model/backend options, progress reporting, cancellation, and run controls.
- Expanded deterministic tests for configuration, Studio, launchers, hardware,
  and state transitions.
- Typed GPU-memory envelopes, live admission/peak telemetry, fail-closed device
  policies, sequential concept search, deterministic D1 quality gates, and
  tiled VAE decoding.

### Changed

- The public identity now makes the text-to-model scope explicit and avoids
  established product and Python-distribution collisions.
- Product claims now distinguish deterministic orchestration tests from live
  model qualification.
- The small-model D0 classifier now defines the complete asset-kind taxonomy,
  including the standalone-prop versus multi-object-environment boundary.
- Rigid-articulated stages now require motion explicitly requested by the
  brief; removable real-world parts no longer invent an unwanted rig.
- The managed NVIDIA ComfyUI launch reserves VRAM while keeping learned
  compute on GPU; the 8 GB profile uses SDXL by default and spends additional
  time on six sequential candidates rather than increasing peak residency.

## [0.1.0] - 2026-07-13

- Initial extracted D0–D10 compiler, worker protocol, lineage enforcement,
  qualification records, legacy sprite renderer, and deterministic demo.
