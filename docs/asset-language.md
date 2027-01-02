# The Forge asset language

When the color of a shield changes, the part keeps its name and the same attachment to the forearm. The compiler records which property changed and lists the operations that depend on that property. The previous program and GLB can be used to undo the edit.

This is an experimental interface to the existing [part and motion contracts](../src/text2model_forge/articulation/contracts.py). Its commands produce proposals and local previews. They have no access to Studio approvals or release confirmation.

The [work queue](plan.md#work-queue) links each assignment to its [execution design](design/editable-assets.md), including the proposed Studio connection, reusable actions and engine tests.

## Persistent editor

Run Studio from this checkout and open **Editable assets**. Create a chest, armoured character or dragon from the example buttons. Use the Forge patch field for exact changes, or request an edit from the configured local model. Saved revisions can be opened with Undo, Redo and the revision selector after returning to the application.

For a command-line example, open PowerShell at the checkout root with the development environment active.

```powershell
$workspace = Join-Path ([IO.Path]::GetTempPath()) (New-Guid)
python -m text2model_forge program project --workspace $workspace --id drake create examples/asset-language/flight/dragon.forge --backend flight
python -m text2model_forge program project --workspace $workspace --id drake edit examples/asset-language/flight/walk-only.edit --generation 0
python -m text2model_forge program project --workspace $workspace --id drake undo --generation 1
python -m text2model_forge program project --workspace $workspace --id drake redo --generation 2
python -m text2model_forge program project --workspace $workspace --id drake export --generation 3 --out "$workspace/walk.glb"
python -m text2model_forge studio --workspace $workspace --open-browser
```

Each revision has its own program, GLB hash and build evidence. The generation counter detects edits from an old browser tab. The editor stores its preview projects separately from the production run's review and release records.

An assembled GLB can also be imported with a [verified binding](design/editable-assets.md#bound-imports). The editor supports the bound operation, such as retiming a named interval. The command-line rigid replacement accepts a donor asset already attached at the same socket. Automatic discovery of a donor from an arbitrary image remains open.

For game export, select an action and download the clip package. The package includes the GLB, original animation, named action clips and their durations and root motion. The in-place option removes horizontal travel while retaining vertical motion. It still needs a game controller to apply horizontal travel. The [Unity action player](design/editable-assets.md#engine-playback) loads the clips by their names.

## Dragon flight

The [dragon program](../examples/asset-language/flight/dragon.forge) declares a body, a pair of wings and five actions. The program supplies the order, durations, rates and material colors. The [body](../src/text2model_forge/asset_language/drake_form.py), [wings](../src/text2model_forge/asset_language/flight_wing.py) and [motion](../src/text2model_forge/asset_language/flight_motion.py) each have their own implementation. This is an original procedural model. There is no image input, learned motion or borrowed animation clip in this example.

The solver reads the action, time and rate while the words in quotes record the request. The [grounded walk](design/editable-assets.md#first-assignment) now builds on its own. Extract callable clips from the full performance with `program clips`. The Studio editor provides a preview and export for each action.

With the development environment active, use a new directory for every run. The simplest preview is

```powershell
$out = Join-Path $env:TEMP (New-Guid)
New-Item -ItemType Directory -Path $out | Out-Null
$program = 'examples/asset-language/flight/dragon.forge'
python -m text2model_forge program preview --flight $program --out "$out/direct.glb"
```

To develop movement and appearance independently, make a body once and freeze it. These commands use PowerShell 7. In this preview the reference is the SHA-256 of the stored rest GLB.

```powershell
$lines = Get-Content $program
$lines | Where-Object { $_ -notmatch '^phase ' } | Set-Content "$out/rest.forge" -Encoding utf8
python -m text2model_forge program preview --flight "$out/rest.forge" --out "$out/rest.glb" > "$out/rest.json"
if ($LASTEXITCODE) { throw 'Check the body first' }
$hash = (Get-FileHash "$out/rest.glb" -Algorithm SHA256).Hash.ToLowerInvariant()
@($lines[0], "reference $hash") + $lines[1..($lines.Count-1)] | Set-Content "$out/flight.forge" -Encoding utf8
python -m text2model_forge program preview --flight-base "$out/rest.glb" "$out/flight.forge" --out "$out/flight.glb" > "$out/flight.json"
if ($LASTEXITCODE) { throw 'Check the rest file and the phase order' }
$revision = (Get-Content "$out/flight.json" -Raw | ConvertFrom-Json).revision
@("from $revision", "rate cruise 0.75") | Set-Content "$out/slower.patch" -Encoding utf8
python -m text2model_forge program edit "$out/flight.forge" "$out/slower.patch" --out "$out/slower.intent.json"
python -m text2model_forge program preview --flight-base "$out/rest.glb" "$out/slower.intent.json" --out "$out/slower.glb" > "$out/slower.json"
if ($LASTEXITCODE) { throw 'Inspect the edited program' }
blender --background --factory-startup --offline-mode --python-exit-code 12 --python scripts/check_flight_glb.py -- "$out/flight.glb" "$out/slower.glb"
```

Use Blender 4.5 on PATH for playback. Keep the JSON receipts beside their GLBs. The checker creates new `*.playback.json` files. Use `--dry-run` after the file arguments to repeat without writing. A change to a body part needs a fresh rest export and reference. The loader accepts matching `flight-v1` rest files only.

Takeoff, flight and landing must occur in that order with an optional walk at either end. The nominal durations in seconds are 0.8 to 12 for a walk, 1.1 to 3 for takeoff or landing and 1 to 20 for flight. Each duration is divided by its rate, between 0.5 and 1.5. Transitions ease into the new rate. The solver calculates planted foot targets and leg angles, offsets strokes along the wings and progressively tucks or extends the feet. The trajectory is prescribed. The solver does not calculate lift or simulate air pressure.

## Textured equipment experiment

The [hybrid programs](../examples/asset-language/hybrid) bind to two unmodified TRELLIS.2 GLBs by hash. The experiment cuts the weapon away from the hand, keeps the original texture coordinates and images and moves the weapon with a rigid hand joint. The experiment supplies its own walk and hand locations. The [earlier demo](#warrior-and-mage) stays available separately.

Set `$sources` to the old comparison's `old` directory with `warrior-raw.glb`, `mage-raw.glb` and the two animated exports. Set `$out` to a fresh directory as above. Run these from the repository root.

```powershell
python -m scripts.hybrid_equipment.build --sources "$sources" --out "$out/manual"
python -m scripts.hybrid_equipment.build --sources "$sources" --out "$out/inferred" --infer-grip
foreach ($trial in 'manual','inferred') {
    $folder = Join-Path $out $trial
    blender --background --factory-startup --offline-mode --python-exit-code 12 --python scripts/hybrid_equipment/stills.py -- $folder warrior mage warrior-staff mage-axe
    if ($LASTEXITCODE) { throw 'Check import, skin and grip' }
    python -m scripts.hybrid_equipment.audit --sources "$sources" --out $folder
    if ($LASTEXITCODE) { throw 'Inspect the body, attachments and original texture hashes' }
}
python -m scripts.hybrid_equipment.propose "$sources/mage-raw.glb" --side right
python -m pytest tests/test_flight_motion.py tests/test_flight_preview.py tests/test_hybrid_equipment.py -q
```

The inferred version estimates only the grip point, shaft radius and split from the mesh. Both versions use the other measured landmarks and equipment scale in `bindings.json`. The standalone proposal command assumes a single upright textured TRELLIS primitive, Y up, forward along positive Z. An abstention needs review. The output cannot approve a Studio asset. See the [results and next tests](design/character-integration.md#separate-experiments).

## Warrior and mage

The [warrior](../examples/asset-language/armour/warrior.forge) and [mage](../examples/asset-language/robed/mage.forge) are hand-written programs for two sets of parts. The brief in quotes records the intended design. The parts and phases below it determine the preview. Editing the quoted words alone will leave the geometry unchanged. Neither command reads a concept image.

Run these commands from the repository in an active development environment. The preparation script downloads two pinned CC0 data files from MakeHuman and checks their hashes. The mage uses the head and an age adjustment. The hood, beard, robe, cape, staff and walk come from code in this repository.

```powershell
$work = Join-Path $env:TEMP (New-Guid)
python scripts/prepare_robed_head.py "$work/head"
python -m text2model_forge program preview --armour examples/asset-language/armour/warrior.forge --out "$work/warrior.glb"
python -m text2model_forge program preview --robed "$work/head" examples/asset-language/robed/mage.forge --out "$work/mage.glb"
python -m pytest tests/test_armour_warrior.py tests/test_robed.py tests/test_delivered.py -q
```

Try changing the last color on the mage's `part cape` line to `#B31935` in a copy. Preview it under a new filename. The staff must stay attached to the right hand. The robed preview supports walk and wait, requires the body, head and hood and accepts an optional beard, cape and staff. Its cape moves on animated joints. See the [comparison](design/character-integration.md#warrior-and-mage) for what Blender playback established.

## Fighters and still sets

The armoured biped kit also builds lighter and larger bodies and gives them combat actions. The [ranger](../examples/asset-language/armour/ranger.forge) draws a bow and the [raider](../examples/asset-language/armour/raider.forge) fights with two daggers. Everything comes from code in this repository, so no model licence applies to the result.

```powershell
python -m text2model_forge program preview --armour examples/asset-language/armour/ranger.forge --out "$work/ranger.glb"
python -m text2model_forge program preview --armour examples/asset-language/armour/raider.forge --out "$work/raider.glb"
python -m pytest tests/test_armour_combat.py -q
```

| Slot | Shapes for fighters |
| --- | --- |
| Body | `leather`, `scrap` (short and hunched), `hide` and `siege` (ogres), besides `plate` and `bulwark` |
| Head | `hood`, `goblin`, `ogre`. A hood takes no helmet. |
| Helmet | `mohawk` |
| Weapon | `dagger`, `club`, `maul` |
| Left arm | One of a `shield` (`tower`, `plank`), an `offhand` dagger or a `recurve` bow. A `quiver` needs the bow. |
| Cape | `half` ends at the waist |

| Action | Target | Seconds | Motion |
| --- | --- | --- | --- |
| `idle` | body | 0.8 to 12 | Breathes on guard and loops |
| `run` | body | 0.8 to 12 | Moves forward in whole cycles. The report gives the number of `cycles`. |
| `march` | body | 0.8 to 16 | A heavy advance on guard with one foot always down, also in whole `cycles` |
| `swing` | weapon, or body with empty hands | 0.35 to 3 | A slash, chop, two-handed smash or pair of cuts, chosen by the weapon. Empty hands strike one after the other |
| `shoot` | bow | 0.5 to 4 | Draws, looses and lowers the bow |
| `block` | shield or weapon | 0.35 to 3 | Takes a blow on the guard |
| `hit` | body | 0.25 to 2 | Flinches and recovers |
| `stagger` | body | 0.6 to 4 | Loses the guard, steps back twice, sways and recovers |
| `fall` | body | 0.6 to 4 | Collapses. It must be the last phase. |

The weapon chooses the attack unless the program names one after its phase, as in `strike heavy slam`.

| Strike | Needs | Motion |
| --- | --- | --- |
| `slash`, `chop`, `smash`, `flurry` | a weapon, and an `offhand` for `flurry`. Or empty hands | The attacks a weapon chooses by itself |
| `thrust` | weapon | Coils behind the hip and lunges with the point |
| `sweep` | weapon | A wide low cut with the whole body, for hitting several |
| `slam` | weapon | Rises with the weapon overhead, hangs there and drops it into the ground |
| `leap` | weapon | Crouches, springs and comes down behind the blade |
| `bash` | `shield` | Drives the shoulder and shield through the opponent |
| `shoot`, `power` | `bow` | A quick shot, or a deeper draw held before it goes |
| `cleave` | weapon | A diagonal cut from over the right shoulder with the whole body behind it |
| `skewer`, `impale` | weapon | A long lunge behind the point, or a raised point driven down through the target |
| `throw`, `hurl` | weapon | Something short from behind the shoulder, or a spear beside the ear with its point ahead all the way. It leaves the hand at the contact |
| `sling` | weapon | A launcher that stays in the hand and sends its load from the far end |
| `cast`, `invoke` | weapon | Sends something forward along a staff, or raises both arms to the sky |
| `roar` | weapon | Throws chest and arms open. Nothing is hit |

The eyes of an upright figure stay on its foe in everything it does by itself. The head turns back against the trunk, as far as a neck goes: 80 degrees to a side and 55 up or down. Only a hit, a stagger and a fall take the head along with the body. The back bends forward by at most 26 degrees in a strike, whatever its numbers and the `temper` ask for. The hips and the knees go down and forward for a part of the rest, so the force of a blow is seen in the legs and the figure does not fold in half.

A bow always leans over by 25 degrees to the side of the string hand. Held upright it would be a line to whoever stands before or behind the archer. It leans about the arrow, so the arrow still points at the target, and both fists lean with it. Between shots the archer holds it low before the body and does not swing it while walking, so its tips stay clear of the legs.

A figure without a weapon strikes with its hands: claws, fists or paws. It is written `phase claw swing body 0.9 1 "rakes"`, and `flurry` is what it does by itself. All strikes of the table work, and described attacks too. Where a weapon would be held with both hands, each hand strikes on its own side. The wrist follows the arm, so `aim` has no meaning there. With a `shield` the free hand strikes alone. A figure that holds something strikes with that.

A `stance` line changes how the weapon rests between actions: `ready` holds it across the body with both hands, `spear` levels a long shaft past the hip and `staff` stands it upright beside the body. `ready` and `spear` need both hands free, so they do not go with a shield, a bow or an off-hand weapon.

### Describe an attack

An attack can be described by its path. The compiler finds the poses for the body that carries it out.

```text
attack hew from high to ground both step weight 0.9
phase heavy swing weapon 1.4 1 "splits a shield"
strike heavy hew
```

| Word | Choices |
| --- | --- |
| `from PLACE to PLACE` | `high`, `high-right`, `high-left`, `right`, `middle`, `left`, `low`, `low-right`, `low-left` and, for the end, `ground`. Right and left are the figure's own. |
| `both` | The second hand is on the weapon too |
| `edge` or `point` | Cuts or smashes, or stabs. An edge is assumed. |
| `planted`, `step`, `lunge`, `leap` | What the feet do. A step is assumed. |
| `weight 0` to `1` | A quick flick, up to everything behind one slow blow. It changes how long the figure gathers, how deep the body goes and how long it takes to recover. |

`temper` says how a figure moves in everything it does, so two fighters with the same attacks still feel different. Put it in the file a group shares.

```text
temper weight 0.8 fury 0.5 crouch 0.2
```

`weight` goes from -1, light on its feet, to 1, massive. `fury` goes from -1, measured, to 1, wild. `crouch` goes from 0, upright, to 1, low and bent forward. The moment a blow lands does not move.

Plain words work through the local model. It only chooses the words of these two lines, and the result is a patch you can read:

```powershell
python -m text2model_forge program ask knight.forge "make the heavy attack a slow two-handed chop from overhead into the ground" --out heavier.json
```

### Write an attack in numbers

A program can also write every pose. `program attack cleave` prints a built-in one in this form, which is the quickest start.

```text
attack poke 0.45
key poke 0.25 right -0.5 -0.3 -0.3 aim 0 0.1 1 turn -35 sink 0.15
key poke 0.45 right -0.1 -0.1 0.9 aim 0 0 1 turn 20 lean 15 ahead 0.4 lf 0.1 0.6 0
key poke 0.75 right -0.4 -0.4 0.2 turn -10 ahead 0.2
phase attack swing weapon 0.9 1 "a quick poke"
strike attack poke
```

`attack NAME CONTACT [both]` says when the blow lands, from 0 to 1, and whether the second hand stays on the weapon. Each `key` names only what changes at that moment. Everything starts and ends in the resting pose.

| Channel | Numbers | Meaning |
| --- | --- | --- |
| `right`, `left` | across, up, forward | Where a hand is, in arm lengths from the middle of the chest. Across is negative on the figure's right. |
| `aim`, `left_aim` | across, up, forward | Where that hand's weapon points |
| `turn`, `lean`, `roll` | degrees | Trunk |
| `nod`, `look` | degrees | Where the head looks, measured from the way to the foe and not from the trunk. Left out, the eyes stay on him while the trunk turns and bends. A nod is down. |
| `sink`, `ahead` | leg lengths | How far the hips drop and move forward |
| `rf`, `lf` | out, forward, up | Right and left foot, in leg lengths |
| `guard` | 0 to 1 | How closed the shield arm is |

The report gives `contact_s` for the actions that land a blow or loose an arrow, so a game can show the impact on that frame. The poses are authored curves solved with two-segment limbs. They are not physics, and a strike does not react to what it hits.

A diorama program describes a set that does not move. The [war road](../examples/asset-language/diorama/war-road.forge) has a meadow, a road, a forest border and a raider camp. The [gatehouse](../examples/asset-language/diorama/gatehouse.forge) is `intact`, `damaged` or `destroyed` on one footprint. Scenery is placed at random from a seed made of the asset name, so a program always gives the same set.

```powershell
python -m text2model_forge program preview --diorama examples/asset-language/diorama/war-road.forge --out "$work/road.glb"
```

An emblem program describes one object for an icon, a pickup or a projectile. The [bolt](../examples/asset-language/emblem/bolt.forge) is one of `ember`, `fireball`, `meteor`, `bolt`, `arrow`, `volley`, `gear`, `swords` and `shield`. Each shape faces the camera, is centred and is about a metre across, so one camera setup frames them all.

```powershell
python -m text2model_forge program preview --emblem examples/asset-language/emblem/bolt.forge --out "$work/bolt.glb"
```

## Sculpt a fighter or a set from words

The kits above build every shape from code, which is quick and free of model licences but looks simple. A `sculpt` line gives the same slot a body or an object drawn and modelled from words by local models. The slots, strikes, timing and motion of the program stay the same. The [sentinel](../examples/asset-language/sculpt/sentinel.forge) is a fighter and the [forest road](../examples/asset-language/sculpt/forest-road.forge) is a set.

```powershell
$art = "$work/sentinel"
python -m text2model_forge program sculpt examples/asset-language/sculpt/sentinel.forge --out $art --dry-run
python -m text2model_forge program sculpt examples/asset-language/sculpt/sentinel.forge --out $art
python -m text2model_forge program preview --armour examples/asset-language/sculpt/sentinel.forge --art $art --out "$work/sentinel.glb"
```

`sculpt` needs a running ComfyUI with Z-Image Turbo and a configured [TripoSG worker](setup.md#triposg-on-an-8-gb-windows-card). On an 8 GB laptop card a drawing takes 40 to 75 seconds and a model 35 to 50. Every part is kept with its words, seed and settings, so a second run only redoes what changed. `preview` runs on the CPU in about 15 seconds.

| Line | Meaning |
| --- | --- |
| `style "WORDS"` | How everything is drawn and painted. It also applies to weapons and trees, so leave words about bodies out of it. |
| `setting "WORDS"` | The same for scenery, `surface` and `effect` pictures, in place of `style`. A style that names steel and leather puts armour on the grass and straps on a gravestone. |
| `look real` or `look painted` | Whether drawings are asked for as photographs or as painted game art, which is what it is without this line. `style` still says the rest. |
| `include "FILE"` | Puts the lines of another file here, for example one `style` for a whole set. The path starts at this file. What a program says itself about its `kit`, `look`, `style`, `setting`, `dress`, `stance`, `stands`, `tone`, `light`, `glow`, `temper`, `trail`, `portrait`, `size`, `path` or `camera` wins over the shared line, and so does its own `finish` of a picture. |
| `like "FILE" [keep F]` | Everything this program does not say is as in that one: a captain needs three lines on top of his soldier. A part with new words is drawn again, starting from the drawing it had, and `keep` is how much of that stays (0.25 if left out). The [captain](../examples/asset-language/sculpt/captain.forge) is a later rank of the sentinel. The other program has to describe its parts itself, so name the first one of a line and not a rank of a rank. |
| `without NAME ...` | Leaves shared lines out of this program, such as `without dress` for the one figure of a group that wears something else, or `without glow trail`. It works for the lines that a program may say itself in place of a shared one, and for what `like` takes over. |
| `called "WORDS"` | What the drawing of the body is told it shows. Without this line that is the title of the program. A title is written for people, and the image model reads every word in it. With `called "goblin jester"` the "goblin who mocks the archers" keeps his title, and the drawing hears nothing of archers. |
| `dress "WORDS"` | What everyone of one group wears. It is added to the words of bodies only, never to weapons or scenery. |
| `tone light L contrast C color S [within FRACTION]` | The range drawn paint is held to. Paint inside it is left alone, paint outside is moved to its edge. |
| `glow #RRGGBB [strength N] [reach N]` | Paint of this colour gives light of its own, such as embers and eyes |
| `trail #RRGGBB [seconds S] [strength N]` | The streak a blade leaves in the air on the sprites of an attack. It follows the weapon's own path in every direction and shows only while the blade is fast, until the last pose of the blow. |
| `sculpt PART METRES "WORDS" [seed N] [grip FRACTION] [roll DEGREES] [deep METRES] [back "WORDS"] [way drawn]` | The look of a part and its real height, or its length if it is held. `grip` is where the hand holds it, from its lower end. `roll` turns it about its length. `deep` cuts off what lies further behind its front. `back` says what something held looks like from behind, and it is painted there. Without it a thing shows its front on both sides, as a sword does. A shield always has an inner side with straps. `way drawn` leaves a weapon the way up it was drawn. |
| `base PART "WORDS" [seed N] [keep F]` | The part's drawing starts from this one instead of from nothing, and `keep` is how much of it stays (0.25 if left out). Soldiers of one army get the same build, their shields the same crest. `METRES` is then the size of the base, so what is drawn lower is lower. |
| `base PART from "FILE" [keep F]` | The same, with the words and seed of that part in another program. A gate and its ruin stay one building. |
| `must PART "FACT"` | What a drawing of this part has to show, in one plain sentence that can be answered with yes or no. `sculpt --review` asks. |
| `must all "FACT"` | The same for every drawing of the program. In an included file it holds for the whole set, for example that nothing modern is in it. |
| `landmark PART NAME OUT UP FORWARD` | Corrects a measured joint, as fractions of the height: `shoulder`, `wrist`, `ankle`, `neck`, `hip` or `chest`. [A body on four legs](#a-body-on-four-legs) has `hip`, `shoulder`, `neck`, `head` and `tail`. |
| `drape PART [strips] [waist UP] [hem UP]` | The long clothes of a sculpted body, such as a robe, a skirt or the tails of a coat, hang from its waist and swing, instead of bending with the legs. With `strips` only what hangs between the legs does, such as a loincloth. See [Long clothes](#long-clothes). |
| `hands with fingers [wide SHARE] [firm] [easy]` | A sculpted figure gets hands with fingers that close around what it holds, in place of the fists it was drawn with. See [Hands that hold](#hands-that-hold). |
| `carriage natural` | A body on two legs walks and runs out of the way it stands: weight over the foot that stands, feet that roll, arms that swing from the shoulder, and what a hand holds left in the hold it rests in. See [A walk out of the way it stands](#a-walk-out-of-the-way-it-stands). |
| `pace even` | Every sheet shows its frames at an even pace. Without the line an action that plays once has its frames where the figure moves, see [Draw a program as game sprites](#draw-a-program-as-game-sprites). |
| `stands on four legs` | The body is carried by four legs under a level trunk, see [A body on four legs](#a-body-on-four-legs). Every other program stands on two. |
| `picture PART surface METRES "WORDS" [seed N]` | One material seen straight on, for ground or frames, that covers that many metres |
| `picture PART icon METRES "WORDS"`, `scene [view wide]`, `object [turn DEGREES] [view above]` | A square painting, a tall painting that fills a phone's page, or one thing cut out. `view wide` lays the scene across a screen. All stop at the drawing. An `object` leaves the shadow and the glow behind that were painted on its backdrop. A shape name on its part, such as `sword` or `bow`, gets it the same checks as a weapon in a hand. `turn DEGREES` lets it lean to the right, so that a long thing fills a square. `view above` is for what lies on the ground, such as a trap or a puddle. Everything else is drawn upright and from the front. |
| `picture PART effect METRES "WORDS" [turn DEGREES]` | Fire, lightning, smoke or a shock wave. Describe only the thing itself: the forge asks for it alone, floating in empty darkness, without ground, wall or frame. It is drawn on black and its brightness becomes its opacity, so it glows over whatever is behind it. The middle of the picture is the middle of the effect. `turn 90` lays an upright flame on its side, so that a game can point it along its flight. |
| `finish PART [WIDTH HEIGHT] [outline PIXELS] [shadow DARKNESS] [round FRACTION] [foot SHARE]` | How a picture leaves the forge: its size in pixels, a dark rim around its outline, a soft shadow on the ground under it, round corners. `foot` stands what is painted that share of the height above the bottom edge, so a game can put a thing down by the bottom of its picture. `finish all` holds for every picture but the materials, `finish still` for the one picture of a set. See [Build a whole game](#build-a-whole-game). |
| `finish PART [WIDTH HEIGHT] tint LIGHT` | For an effect whose color the game chooses. Red is its shade, green how much of it is light (1 for lightning, 0 for smoke), blue how white-hot a place is, alpha its shape. It fills the picture up to a clear rim. |
| `life PART SECONDS FPS [loop] MOTIONS` | How an effect moves and how long it lives. It then leaves as a sheet of frames in place of its one picture. See [Give an effect a life](#give-an-effect-a-life). |
| `size WIDTH LENGTH` | Metres of ground of a drawn set, 12 by 38 if left out |
| `path WIDTH X Z X Z ... [straight]` | The road of a drawn set: its width and the points its middle runs through, from the far end to the near one. Straight down the middle if left out. Grass creeps over its edge; with `straight` at the end it is laid stone that ends in a clean line. |
| `place PART X Z [TURN] [SCALE]` | One copy of a set piece at that spot |
| `scatter PART COUNT NEAR FAR [SCALE]` | Copies along both sides of the road, between two distances from its edge, wherever its `path` goes. They keep clear of everything that was placed and do not hide it from the `camera`. In a set with `place` or `scatter` lines, a piece without one is left out. |
| `lay PART X Z WIDTH LENGTH [TURN] [straight]` | Lays a third surface into the ground of a drawn set, over the road where it lies on it: a frozen pool, ash, a floor of planks. It has a ragged shore; `straight` is for built work, such as planks or a carpet: it has four corners and a dark joint around them, and the drawing lies along its sides, whole and turned with it. Later lines lie on earlier ones. |

Look at the drawings before you spend time on models. `--stop-after drawing` stops there, `--part weapon` limits the run and `--tries 4` draws four seeds into `<part>/tries/<seed>` so you can pick one and write its number into the program. Both write pages into the folder `look` and name them in their report. They show every drawing large, with all the words it was asked for with and its seed. A third hand, a second blade or a bow on the back is not seen on a contact sheet of thumbnails, and the words beside the picture say where it came from. For a whole pack, `program build ... --stop-after drawings` does the same for every figure.

Some words help a body to become a model. It needs its arms free of its trunk and its hands closed around nothing: "both arms hanging down with a wide open gap to the body, big closed fists". Leave out what the figure does, whom it meets and what it carries, and say in `sculpt weapon` what it carries.

Some faults are found without a person. A weapon drawn upside down is turned: the heavy end of a sword, an axe or a club goes up, or the end that is far from its crossguard. A candlestick has a heavy foot and shears have a heavy grip, so look at the drawing and write `way drawn` when it was right. Ground painted under the feet is cut away. A sword with its crossguard in the middle is drawn again with other seeds. A pole with a head at both ends is not noticed, because an anchor or a staff with a bell looks the same to a measurement. The receipt lists every refused drawing and why.

The backdrop is cut away by its color. A dark side of the subject has nearly that color too, and it is told from a shadow by its edge: paint begins at once, a shadow fades in. Drawings that were cut by an older forge stay as they are, so no finished figure changes. To cut one again, delete `front.png` in the folder of its part and run `program sculpt`. It takes the drawing that is kept and makes the model anew.

Faults of meaning need someone who looks. `--review` shows every drawing to the local vision model from your Studio settings and asks about each `must` line for that part or for `all`, and about a few things that hold for every drawing of a kind. A clear no draws the part again from the next seed. If the reviewer cannot tell, the drawing stays and the receipt says so.

Two drawings do not show the sides of a body. After the model is made, `sculpt` takes a picture of it from the left and the right with the paint it has, and the image model works out what is missing there. The outline stays, because the picture is the model itself. The back of something held is made in the same way where the program gives it words, but from a picture of its shape in one plain colour, so the emblem of a shield does not show through; `back_keep` is its share. `side_keep` in `[sculpt]` of `profiles/base.toml` sets how much of it stays, and 0 leaves this step out.

A set piece gets the same treatment from the height of the program's `camera`, once for each way it is turned. A drawing from the front leaves out roofs, wall tops and the ends of a fence, which a camera that looks down sees first. Programs without a `camera` line keep the front drawing only.

The words of a set piece ask for no side, so some come drawn from a corner or from a little above. The model stands straight anyway. `sculpt` looks for the turn and height from which the model looks most like its drawing, notes them as `drawn_from` in `geometry.json` with the share of the outline that fits, and the paint is put on from there.

A drawing from the front does not say how far a building goes back either, and the model guesses. A gate drawn between two towers came back as a whole castle with four. `deep 1.5` keeps a metre and a half, or more where the front shows something further back, such as a wall between two towers.

Two lines in `config.local.toml` take [TRELLIS.2](worker-guide.md) in place of TripoSG: `[asset_defaults.sculpt]` and below it `geometry = "trellis2.4b"`. It makes the surface together with the shape: up to a million triangles with their own color, gloss and metal, all the way round. That surface stays as it is, and the steps below that paint a model with its drawings are left out. This route has been tested with stand-ins and not yet with the model itself, see [the gap](gaps.md#g56-a-better-generator-lost-its-own-surface).

A card with 24 GB runs it at its finest. A smaller card is admitted for what it has free, and the model then keeps one of its parts on the card at a time. The result is the same, and the finest `detail` may not fit: set `detail = "512"` under `[asset_defaults.sculpt.surface.trellis2_4b]` and go up from there. A stage that does not fit ends the job and says so. On 8 GB, `512` took five minutes for a figure, and the finer settings are not measured yet, see [a model larger than the card](design/small-cards.md).

A body is drawn from the front and the back in one picture. The front view becomes geometry. Its joints are measured from cross-sections of the A-pose, which also works for goblins, ogres and closed helmets, and the volume solver binds it to the kit's skeleton. The drawings themselves are the texture. Sides that neither drawing shows take the colours around them.

Describe a bow as an ordinary bow: its drawn string and arrow are taken off before modelling, because the kit adds its own that move.

#### Long clothes

A body and what it wears come as one surface, and a robe that is bound to the legs bends at the knee like a trouser leg. With `drape body` the forge cuts it off the legs and hangs it from the waist:

```text
sculpt body 1.84 "An old priest in a long wool robe"
drape body
```

- Waist, hem and the width of the legs are measured. `waist` and `hem` correct them, as fractions of the height.
- Without another word the outermost surface between waist and hem is cloth. That is right for what goes around the legs. Beside a loincloth or the strip of an apron the outermost surface is the leg itself, and its skin would hang from the waist with an open knee below it. `drape body strips` takes only what hangs between the legs.
- `without drape` leaves out a line that comes from an included file or from the program after `like`.
- The cloth keeps the shape it was drawn in, follows the body late, is pushed out by the legs and stops at the ground. It lies on the legs of someone who falls or sits.
- Hands that touch the robe in the drawing are grown together with it. They are cut free, and the hole is closed.
- All of this is worked out once and recorded as turns of up to 48 more joints named `drape_COLUMN_LINK`, so a game plays the clip like any other. It takes about 10 seconds for each figure.
- A cape on the back swings from the waist down. Above it, it stays with the back.
- A body with nothing between its legs below the hips, such as one in trousers and a short jacket, has nothing that could hang. The forge refuses it and says so.
- How stiff and how heavy cloth is stands in `[drape]` of `profiles/base.toml`.

#### Hands that hold

A drawing gives closed fists, and a model of them is one lump each. A weapon can only be set into such a lump. One line takes them off and builds hands:

```text
hands with fingers
```

- It holds for the whole program, so one line in a file that a set includes gives hands to all of it. `without hands` leaves them out for one figure.
- A palm, four fingers and a thumb are built where the drawn fist began. They are as wide as that fist was and closed around a shaft as thick as the one of this weapon. `wide` sets the width as a fraction of the height, for a body whose fists were drawn too large or too small (0.04 to 0.14).
- The skin of the new hand is the one of the drawn fist: what the drawing shows of it is laid flat and put on again, with its spots, its contrast and its shine, and what it does not show is a mirror image of what is beside it. A fist whose lights are white and far brighter than the rest of it was drawn in steel and becomes a gauntlet, with plates over the back, the fingers and the wrist.
- A wide sleeve that hangs around a fist stays where it is.
- A weapon tells how it is held. Its shaft is measured where `grip` puts the hand: its middle, its direction, how thick it is, and where it ends in a pommel, a guard or a head. The hand moves by up to a finger and a half from there to a place where the shaft is even. The edge is the side to which the head of an axe sticks out, or the way in which a blade is widest. This takes the place of `roll`, which has no effect on a weapon in such a hand.
- Wrists bend as far as `[hold]` of `profiles/base.toml` says, to one side or to the back, not both at once. What a motion asks for beyond that, the weapon gives with the hand around it while the figure stands or walks. In a blow the weapon keeps the line of its stroke, from early in the wind-up until late on the way back, because that line is what is seen of a blow from afar. Its shaft then leans in the fist by what the wrist could not do, as a hand lets a sword go forward in a cut. The report says how far: `off_the_stroke_deg` is the angle that is left between the weapon and its stroke, and `shaft_in_the_fist_deg` the largest lean.
- Every blow lands with the edge in the plane of its swing, so a blade is seen broad from the side. The plane is measured from the way the head of the weapon goes. A thrust has none and keeps the turn of the stance, in which the broad side looks to the front. The weapon turns in the fist while it is raised and after the blow, never during the swing.
- `firm` is for figures that are seen from the front and from behind. From there a blade that comes down edge first is a line, and the head of an axe is gone. With `firm` nothing turns in the fist: the weapon lies there as the motion turns it, in a blow and on the march, which is how a figure without these hands holds it.
- Who stands or walks holds a weapon as upright as the stance asks. Where a wrist cannot do that, the fist goes higher.
- `easy` is for a wrist that looks buckled while the figure only stands. Without it the fist goes up until the wrist can hold the weapon at all, which leaves the wrist as far bent as it goes. With it the wrist rests within `ease` of `[hold]`, and the fist goes on along the shaft until it does, by ten finger's breadths at most. The weapon stays on its line. In a blow the wrist goes as far as before.
- With `easy` each movement is solved as a game plays it, which is by itself and after any other one: the figure stands still for half a second where a movement begins. So every movement begins and ends in the hold the figure rests in. Without `easy` that hold depends on the movement that follows in the program, by some centimetres, and a figure jumps a little where a game cuts from standing to a blow.
- With `easy` a hand that only helps on a haft takes it the way round that asks less of its wrist, with its thumb to either end, and keeps that way for the whole clip. The report says so as `second_hand_turned_round`.
- A hand stays outside the body. The motions were made for a slim one, so on a stout figure or one in thick armour the hand and what it holds move away from the trunk as far as needed, as long as both arms still reach.
- The second hand closes on the shaft whenever a stance or a strike brings it there, and hangs open at other times. `spriting` puts a sentence under `faults` when it stays away.
- An archer's hand takes the string with bent fingers, draws it until it meets the body, and the other arm stretches. The arrow lies on the fist beside the bow and is there only while the string is held.
- A shield lies against the arm that carries it. What is narrower than a hand on its inner side, such as a strap, is something the arm goes under.
- A shield stays outside the body as well. The forearm keeps its slope, so the shield looks where it looked, and the upper arm carries it further out, away from the middle of the chest, until it clears the hips, the chest and the head, by ten finger's breadths at most. `shield_carried_out_m` in the report says how far it went.
- A figure that carries nothing keeps its hands, paws or wings as they were drawn, so beasts can share the line with everyone else.
- It takes about 5 to 10 seconds more for each figure. The model keeps its joints, and a hand that opens and closes has one more for each of its two shapes, such as `grip_left` and `rest_left`.
- The hands are those of a person. Claws and bare bones around a weapon become fingers with skin on them. Where that looks wrong, `without hands` keeps the drawn fists.

A sculpted fighter has no cape, separate head or helmet, since the body is one surface. Without the line above its fists stay closed. What is still missing is in [the list of gaps](gaps.md). Check the result from several sides before you use it: the status stays `needs_review` whatever the command prints.

#### A walk out of the way it stands

The kit's first `march` and `run` were made for its own plate bodies. They take both hands to a place of their own in front of the belt and pump them from there, keep the knees bent, hold the body in the middle and tip each foot about its ankle. On a sculpted body with hands that hold this shows: the wrist bends to follow a weapon that left its hold, and the toes go under the floor. One line asks for the other walk:

```text
carriage natural
```

- It holds for the whole program, so one line in a file that a set includes gives it to all of it. `without carriage` leaves it out for one figure. Without the line a figure walks exactly as it did, and so does a body on four legs with it.
- An arm swings from the shoulder as it hangs when the body stands, and its wrist stays as it is there. So a sword that is held upright is held upright on the march and tips a little with each step, and nothing is asked of a wrist that it does not do standing. An arm with a weapon swings less than an empty one, an arm with a shield hardly at all. Who runs holds his weapon still.
- The arms keep their own line while the trunk leans, turns and rolls. So a shield stays upright on a body that runs bent forward, and a blade does not rock with the hips.
- A hand is furthest back when its own foot lands, and its shoulder with it. In the first walk it was a quarter of a cycle away from that.
- The body goes over the foot that stands, by a quarter of the way to it. The hip of the leg that swings drops, and the chest leans the other way.
- The knee of the leg that stands is nearly straight. The first march sat 13 hundredths of a leg under its standing height, this one 6.
- A foot lands on its heel, lies flat, and leaves over its ball. The ankle rises while the heel comes up, so the sole stays on the ground and not under it.
- Steps are as long and as fast as before, so a game that moves a figure by its sheets needs no new speed.
- A weapon in a `stance`, a pole in two hands and a bow are carried as that stance holds them, as before.
- Blows, standing, being hit and falling are not changed.

### Real things from open libraries

A drawing has a color and nothing else. Real ground also has relief and gloss, and thousands of real materials, stones, plants and skies have been scanned and given away. A `scan` line takes one of them for a part, in place of `sculpt` or `picture`. Whole valleys have been measured from the air as well. The [glade](../examples/asset-language/real/glade.forge) is made only of them and needs neither a graphics card nor a model.

```powershell
python -m text2model_forge program find surface mossy rock
python -m text2model_forge program find object boulder --limit 5
python -m text2model_forge program find land Gasterntal
python -m text2model_forge program build examples/asset-language/real/glade.pack --work "$work/glade" --out "$game/Assets"
```

| Line | Meaning |
| --- | --- |
| `scan PART surface "LIBRARY:NAME" [size METRES]` | One material that repeats: its color, relief, gloss and height. `size` is how many metres it covers, and is needed where the library does not say. |
| `scan PART object "LIBRARY:NAME" [size METRES] [piece N]` | A thing with its own model and paint. `size` is its height, or as it was scanned if left out. `piece` says which one, where a library keeps several in one file. |
| `scan PART sky "LIBRARY:NAME"` | The light and the sight all around, as an HDR picture |
| `scan PART land "LIBRARY:LATITUDE,LONGITUDE" size METRES [squares N]` | A square of measured ground around that place, as a height map. `size` is its side, from 500 to 20000. With `squares` it also comes as GLB models, cut N times N |
| `strew LAND THING on MAP each SQUARE_METRES [smallest TIMES] [largest TIMES] [sunk SHARE] [leans SHARE] [groups METRES] [above METRES] [below METRES] [shades METRES] [near METRES]` | Many of one thing on that land, after its `scan` line. `MAP` is one of its maps, or `ground` for what no map covers. `each` is the ground for one of them where the map is full |

- `find` prints the name to write into the program, with its size and its maker. The program names the scan, so a later build takes the same one.
- The libraries are [Poly Haven](https://polyhaven.com/license) and [ambientCG](https://docs.ambientcg.com/license/). Both publish everything under CC0. The build writes `scans.json` with the makers all the same. For a surface or an object it also says which colour the part is meant to have (`meant`) and which the scan has on average (`average`), both in linear light. A game can then draw a ground in the meant colour from afar, and bring plants that were scanned in different light to one meadow. The average of a plant is that of its leaves. A surface with a height map also has `heights`: the value that nearly all of that map lies above, its mean, and the value that nearly all of it lies below. Every maker fills another part of the range from 0 to 1, so spread it by these before using it as a relief.
- Land comes from [swisstopo](https://www.swisstopo.admin.ch/en/height-model-swissalti3d), so it is a place in Switzerland. Every use is free, and the source ©swisstopo [has to be named](https://www.swisstopo.admin.ch/en/terms-of-use-free-geodata-and-geoservices).
- A land is `height.png` with 16 bits, black at `lowest` and white at `highest`, which `scans.json` gives in metres. Beside it lie `rock`, `loose`, `wet`, `water`, `hollow` and `ridge`: how much of each is at a place, for the mixing of the grounds. `waters` is a JSON file with every river as a line and every lake with its shore, since an engine draws water on its own. With `squares` there are `square_ROW_COLUMN`, `river` and `lake` as models too. They have one origin, so they fit together when all are put at the same place. The picture on `river` is laid in metres, how far from its middle and how far along, and its normals say how steeply it falls. `look.jpg` in the work folder shows it from above. `[library.land]` has the distance between two heights and where each map begins. [The design](design/measured-land.md) says how they are made.
- `strew` writes `strewn.json`: for each line the `thing`, the map it is `on`, how much of its height is `sunk`, and in `at` a row for each one with metres to the east and to the north of the middle, height of the ground, degrees around and times its size. Things with `leans` have two more numbers: how far the top goes to the east and to the north for each metre up. `THING` is only a name, and the engine finds the model for it. `strew valley fir on ground each 60 groups 250 below 1950.0` is a forest with open places up to the line of the trees. Trees and boulders are set that way.
- `shades 4.0` on such a line says how many metres from its foot the ground lies under it. All lines with it make one more map, `shade`, for the scan of a forest floor. Lines after them may be `on shade`, such as ferns and dead wood, or `on open`, which is `ground` outside of it.
- `near 40` is for grass and small stones, which are too many for a list. Nothing is set then. The line itself goes into `strewn.json`, with its numbers and without `at`, and the engine grows the thing within that many metres of the eye. Only such a line may ask for less than a square metre `each` or for `groups` under ten metres.
- `sculpt`, `preview` and `sprites` work with scanned parts as with drawn ones. Scans keep their own paint, so `style`, `tone` and `glow` do not touch them.
- A set uses a scanned `surface` for its ground and its road. It has no place for a sky, for a land or for a second ground. With a `model` line they are delivered for the engine to use.
- Downloads are kept in one folder for all programs and compared with the checksum of the library where it publishes one. `[library]` in `src/text2model_forge/profiles/base.toml` has the resolution, the largest download and the folder. `[asset_defaults.library]` in `config.local.toml` changes them on one machine.

### A body on four legs

`stands on four legs` makes the body of a program an animal such as a wolf, a boar or a horse. Everything else stays: the same `sculpt`, `phase`, `sheet` and `camera` lines and the same commands. The [wolf](../examples/asset-language/sculpt/wolf.forge) is one.

```text
kit armour
stands on four legs
part body skin - - plate #6F6A62
sculpt body 0.95 "A large grey wolf with thick fur, a pale muzzle and belly, pointed ears and yellow eyes" seed 12
part head skin body neck visor #6F6A62
attack snap from high-left to low point planted weight 0.3
phase move walk body 3 1 "walk"
phase trot run body 2 1 "trot"
phase attack swing head 0.8 1 "lunge and bite"
phase snap swing head 0.7 1 "snap at the legs"
strike snap snap
phase death fall body 1.4 1 "collapse on its side"
```

```powershell
$art = "$work/wolf"
python -m text2model_forge program sculpt examples/asset-language/sculpt/wolf.forge --out $art
python -m text2model_forge program sprites examples/asset-language/sculpt/wolf.forge --art $art --out "$work/wolf-sprites"
```

Say what the animal is and how it looks. The pose is asked for you: standing square, seen from its side and a little from the front, with all four legs apart. `METRES` is its height from the ground to the top of its head or ears. Only one drawing is made, because the image model draws an animal the same way twice when it is asked for two sides. The other flank is painted as the mirror image of the drawn one. The views from straight ahead and from behind are worked out on the model, as the sides of a fighter are. With a `camera` the one from behind is seen from its height, so the back that a player looks down on is painted too.

The joints are measured from the shape. Nothing is learned from examples and no kind of animal is named, so a wolf, a boar and a horse go the same way. A level rises from the ground, and what stands apart under it are the legs. There have to be four from the start. A tail that hangs or a lowered head does not reach the ground, so it is not a leg. The end with more of the trunk beyond its legs holds the head. A model that came out facing along its own trunk has to face the same way, and one that lies across is settled by its shape alone. The neck and the tail are then followed through the body, however they bend. The report of `program preview` lists what was found under `joints`.

| Line | Meaning |
| --- | --- |
| `phase NAME walk body SECONDS RATE "WORDS"` | A walk. Every foot lands on its own, each hind foot before the fore foot of its side. |
| `phase NAME run body ...` | A trot. The legs that lie across from each other move together and all four leave the ground. |
| `phase NAME swing head ...` | A strike with the head. Without a `strike` line it is `bite`: the head is drawn back and the jaws go forward on a lunge. |
| `attack NAME from PLACE to PLACE [point] [planted, step, lunge or leap] weight W` | A strike of its own, in the words of [Describe an attack](#describe-an-attack). `from` is where the head gathers and `to` is where the jaws go. The feet and the weight mean what they mean for a blade. |
| `idle`, `hit`, `stagger`, `fall` | As for a fighter. It dies on its side. |
| `landmark body NAME OUT UP FORWARD` | Corrects `hip`, `shoulder`, `neck`, `head` or `tail`, as fractions of the height. `OUT` is from the middle of the body to its left, `UP` from the ground and `FORWARD` from the middle between the fore and the hind legs towards the head. A negative `FORWARD` for `head` says that the head is at the other end. |

It walks by the rule that moves a fighter's legs. Every leg stands while the body passes over it, then lifts and reaches forward, and each further pair of legs steps a set share of a cycle after the pair behind it. Each end of the trunk comes down as far as its legs need to reach their feet, so a foot on the ground stays there.

A body that cannot be measured is refused, and the message says what to draw differently: legs that touch each other, a tail or a muzzle on the ground, a leg far shorter than the others. A tail end that is heavier than the head end cannot be told from it. The message then writes out a `landmark body head` line for each end, with the head where it was measured, and you copy the right one into the program.

What such a body cannot have is refused as well: a weapon, a shield or a cape, `drape`, `march`, `block`, `stance`, `temper`, `trail` and attacks written in numbers, which place hands. Its jaws do not open, since the head is part of one surface. `sprites.json` gives no `tip_m` for a bite. The gaits and the shares that place the joints are in `[bodies]` of `profiles/base.toml`.

### Give an effect a life

A `picture ... effect` is one still picture. A `life` line says how long the effect lives and what it does in that time. The forge works out the frames from the still picture alone, on the CPU, and packs them into one sheet. A game plays that sheet the way it plays the action of a figure, and no longer scales, fades and slides a picture with code of its own.

```text
part flame static - - ember #F08A2C
picture flame effect 1 "One tall tongue of fire standing upright, white-hot at its foot" turn 90
part burst static flame scenery ember #F08A2C
picture burst effect 2 "An explosion seen from the front, a ragged ball of fire"
part smoke static flame scenery ember #A8A39A
picture smoke effect 1.5 "One round billowing puff of pale grey smoke"
finish flame 128 128 tint 0.85
finish burst 256 256
finish smoke 192 192 tint 0
life flame 1 12 loop flow up 1 flicker 0.2
life burst 0.5 24 grow 0.3 1 flow out 1.5 fade out 0.3
life smoke 1.5 8 grow 0.6 1.15 drift up 0.3 flow up 0.4 fade in 0.15 fade out 0.8
```

The two numbers after the part are the seconds it lives and its frames a second. `loop` is for what goes on, such as a flame. Without it the effect happens once, such as a blast. Then come its motions, as many as it needs, in any order. They add up.

| Motion | Meaning |
| --- | --- |
| `flow DIRECTION SPEED` | Its matter streams that way at so many metres a second, and its shape stays where it is. Whirls travel along it and bend it, more the further they are from where the flow begins: the foot of a flame stands still and its tips lick. The middle of a flow around it or to it stays as well. |
| `drift DIRECTION METRES` | The whole of it travels that far over its life, as smoke rises. `drift out` lets a ring run outwards at its own thickness and leaves the middle empty. |
| `grow FROM TO` | Its size at the start and at the end of its life, as shares of the size it was drawn at |
| `spin DEGREES` | It turns about its middle by so many degrees a second, to the right if the number is positive |
| `fade in SECONDS`, `fade out SECONDS` | It comes out of nothing at the start, or goes back to nothing at the end |
| `flicker SHARE` | Its light wavers and loses up to this share |

A direction is `up`, `down`, `left`, `right`, `out` of the middle or `in` to it. A flow can also go `clockwise` or `counterclockwise`.

- No motion knows what the picture shows, so an effect is a combination of them. A flame is a flow with a flicker. A whirling gate is `loop spin 180 flow clockwise 1`, a healing glow `loop grow 0.9 1.05 flicker 0.3`, a ring of dust `drift out 0.4 fade out 0.3`, a bolt of lightning `flicker 0.7 fade out 0.2`.
- Directions are those of the effect as it was described. The flame above was laid on its side with `turn 90`, so it streams to the right, from its foot to its tip.
- What grows or drifts starts fast and comes to rest, like everything that is thrown.
- A loop comes back to its first frame. What grows or drifts in it goes and returns, so a glow breathes. Its whirls pass a whole number of times. It has to spin by whole turns and to fade in again if it fades out, and the line says so if it does not.
- `finish` holds for every frame. Its size is that of a picture that holds the whole life: the widest moment fills it up to a clear rim, and an effect without motion is as large as its still picture. `tint` leaves the color to the game. Give a moving effect a size: without one its frames keep the pixels of the drawing.
- The seed of the picture also chooses the whirls. The same program gives the same frames.
- An effect has one life. The matter of the picture is all there is, so snow that falls or water that runs, where new matter keeps coming, is not possible yet.

`program build` delivers the effects of a program that move as one `sprites.json` with a sheet for each, such as `sheets/flame.png`. It is the file a figure has: `frames`, `fps`, `loop`, `seconds`, `size` and `cells` for every sheet, and `pixels_per_metre` for each effect, since each fills its own picture. The point of a cell, `foot_x` and `foot_y`, is the middle of the effect. An effect faces nowhere, so its sheet has no `direction`. `model_sha256` is the hash of the drawings. The numbers behind the motions, such as the size of a whirl, are in `[effects]` of `profiles/base.toml`.

### Cut interface frames from drawn materials

A `frame` line cuts a panel, a button or a bar out of two `surface` pictures, one for the rim and one for the face. Corners inside the border keep their size when a game stretches the picture as nine slices.

```text
part iron static - - plate #5A6068
picture iron surface 0.5 "One plate of dark blackened wrought iron, soft hammer marks, very even"
part leather static iron ground plate #3A2A20
picture leather surface 1 "Very dark brown worn leather, fine grain, very even"
frame panel 512 512 64 rim iron 15 face leather paint #30241C cut 22 rivet 11
frame button 320 120 38 rim iron 8 face iron paint #33456A cut 16 bulge 0.5
```

```powershell
python -m text2model_forge program frames skin.forge --art $art --out "$work/skin"
```

The three numbers after the name are width, height and border in pixels. The number after the rim's part is its width. `paint` and `metal` move the face and the rim to a colour and keep the drawn marks. `cut` or `round` shape the corners, `rivet` adds four round heads, `bulge` raises the face or presses it in, `light` brightens it and `alpha` makes the frame see-through. `frames.json` lists every frame with its `name`, `file`, `size` and `border`.

## Draw a program as game sprites

A `camera` line fixes the view and `sheet` lines say which phases to draw. `program sprites` compiles the program, renders it with the Blender from your [worker configuration](setup.md) and packs the frames.

```text
camera 30 128 directions 8 outline 2
sheet idle idle 8 6 loop
sheet walk move 8 12 loop
sheet attack attack 12 20 contact 4
sheet death death 10 14
```

```powershell
python -m text2model_forge program sprites examples/asset-language/sculpt/sentinel.forge --armour --art $art --out "$work/sprites"
```

A program that says `kit armour`, `kit diorama` or `kit emblem` needs no flag here or for `preview`. A flag still wins.

| Line | Meaning |
| --- | --- |
| `camera ELEVATION PIXELS` | Degrees above the horizon and pixels for one metre. The picture fits the figure, whatever it does and however long its weapon is. Put this line in the file a game's programs `include`, so sizes stay true. |
| `camera ELEVATION PIXELS WIDTH HEIGHT` | A view of a fixed size in metres, for scenery that has to line up with a game's layout |
| `directions 1`, `4`, `8` or names, at the end of a `camera` line | The sides that are drawn. `directions south,southeast,southwest` draws only those a game shows, and each side that is left out saves time and files. A figure that faces `south` looks at the camera. |
| `up METRES` | Height of the point in the middle of such a view |
| `directions 1`, `4` or `8` | South faces the camera, north shows the back. The figure turns and the light stays, so every direction is lit alike. |
| `outline PIXELS` | A dark rim around the silhouette |
| `mask red PART ...`, `green`, `blue` | Marks these parts in one color of a second sheet. A game can then color the sword, the helmet or the armour of a figure by what it wears. A piece of skin, such as `head`, is a part here too, and what is not named stays black. Lines of one color add up, so a shared file can mark every `body` and a program its own `shield`. |
| `sheet NAME PHASE FRAMES FPS [loop]` | One action. A walk is drawn as one closed cycle from its middle. An action without `loop` plays once and has its frames where the figure moves, as described below the table. |
| `contact FRAME` | The frame, counted from 0, on which the blow lands or the arrow leaves. It is drawn at exactly that moment. |
| `view SHEET ELEVATION PIXELS [directions N]` | A camera of its own for one sheet, for example a large breathing figure for the page where a player dresses it |
| `portrait PIXELS` | A square picture of the head and shoulders for a card or a shop, cut from the drawing that looks the body in the face, down to its measured chest or below its muzzle if that hangs lower. For a body on four legs that is the view from ahead, `ahead.png`. The picture is `portrait.png` beside the sheets. |

An action that plays once, such as a blow, a flinch or a fall, is not drawn at an even pace. A blow is over in a moment and the pose after it is held. At an even pace the blow had one picture and the pose after it five or six that were alike. So the surface of the figure is followed through the action, six times between two frames (`sprites.moments_between`; 0 leaves every sheet at an even pace), and the frames stand where it has moved equally far from each one to the next. The first frame, the last one and the `contact` frame stay where they are, so the wind-up and the recovery are spread each by itself. `seconds` in `sprites.json` says how long every frame is shown: for as long as the figure is nearer to it than to the frames beside it. No frame is shorter than `sprites.shortest` (0.034 seconds; the longer ones give the time), because a screen with 30 pictures a second leaves out what is shorter, and that would be the blow. The frames before the contact still take `contact / fps` seconds together and the whole sheet `frames / fps`. A reader that plays every frame for `1 / fps` therefore still lands the blow at the right moment and ends in time. Only the pace in between is then not the figure's. A `loop` keeps its even pace.

Frames that follow the motion give the wind-up one or two long pictures and the swing many short ones. A small figure in a game then seems to wait and to twitch. `pace even` in a program, or in a file that a set includes, keeps every sheet of it at an even pace, whatever the profile says.

While you work on one motion, add `--only attack` (it can be repeated). Only that action is rendered, and `look.png` shows it with one row for each direction and one column for each frame. `sprites.json` then names the other actions under `missing`, so a half-finished set is not mistaken for a whole one.

A `light` line chooses the lamps: `day`, `overcast`, `dusk` or `night`, with an optional `strength`. Put it in the shared file, so figures and scenery stand in the same hour. The lamps are in `[sprites.light]` of `profiles/base.toml`.

When a set of figures is done, compare them:

```powershell
python -m text2model_forge program compare "$work/sprites/knight" "$work/sprites/archer" "$work/sprites/goblin" --out "$work/compare"
```

`compare.png` shows them side by side at their true sizes on the same ground. `compare.json` gives lightness, contrast, colour strength, fine detail and the share of head and shoulders for each, and names those that fall outside the rest.

The folder holds the compiled model, one PNG for each action and direction in `sheets/` and `sprites.json` with rates, contact frames and, for a shot, where the arrow leaves (`launch_m`), or for a blow where the far end of the weapon is as it lands (`tip_m`) and in how many frames the blade leaves its streak (`streak`). `cells` lists every frame of a sheet with its `x`, `y`, `width` and `height` in the sheet and the point on the ground under the figure, `foot_x` and `foot_y`, all in pixels. The first two are from the corner of the sheet, the point is from the corner of the cell. The file holds no list inside a list and no empty value, and a sheet without a blow has no `contact`, so the strict JSON reader of a game engine can load it as it is. Every frame is cut to what it shows, so draw it at its own point. A program without `sheet` lines, such as a set, gives one still picture. For a set, `placed` lists where each `place` and `scatter` copy is in that picture, foot and top in pixels, with the `shape` and the `paint` of its part, so a game can light the lamps you drew in their own color. A figure that leaves a view of a fixed size stops the command with a message, so nothing is cut off without notice.

From schema 4 on every sheet says what was measured on it, for every figure and without a `mask` line:

| Field | Meaning |
| --- | --- |
| `seconds` | How long each frame is shown. Their sum is `frames / fps`. |
| `steps` | The share of the figure that changes from each frame to the next, and in a loop from the last to the first. A pixel that the figure enters or leaves counts whole, a change of shade by its size. |
| `largest_step`, `largest_step_at` | The largest step as a multiple of the usual one, and the frame it leads into. The usual step is the middle one of those in which anything moves. |
| `equal_frames` | How many frames in a row are equal. Two frames are equal when the step between them is at most a quarter of the usual one (`sprites.same`). It is 1 when none repeats. |
| `loose` | For each frame, the share of the figure that touches the rest of it nowhere. A shield that floats before the arm is such a part, and so is a foot whose leg is hidden. |
| `alone` | For each frame, the share of the figure that is elsewhere in this frame only, while the frames before and after it agree. A limb that turns over for one frame shows here and not in `largest_step`. |
| `painted` | Only with a `mask` line: the share of the figure whose mask is no mark. The three shares of a mark add up to one or to nothing. |
| `seen` | One entry for each part that is held or mounted (`rigid_held`, `rigid_mounted`), with `part`, `share`, `most` and `inside`. `share` has a number for each frame: how much of the part the rest of the figure leaves uncovered, beside the frame of this sheet and direction that shows most of it. `most` is what that best frame shows, as a share of the points that were asked. `inside` has a number for each frame as well: the share of the points that lie in the body. It is the same from every direction. |

`faults`, at the top of the file, says in sentences what a person should look at. A sentence names every direction that shows the same fault of a sheet:

```text
attack, north: the weapon is hidden in frame 7, for 0.17 of 0.70 seconds
heavy, south and southeast: the figure jumps into frame 8, up to 3.27 times its usual step
death, all directions: frames 6 to 9 are equal
idle, north and northeast: the shield is never seen
walk, west: a part of the figure touches the rest of it nowhere in frame 3, up to 2 of 100 pixels
attack, all directions: the shield is in the body in frames 2 to 9, up to 19 of 100 of its points
all sheets: the hand closes on nothing, no part of the weapon is where it is held; give its sculpt line another grip
idle, all directions: the mask shows paint and no marks
```

A part is hidden in a frame that shows less than a tenth of its best frame (`sprites.hidden`), and a step is a jump when it is more than three usual ones (`sprites.jump`). A loose part is named from 1.2 in 100 pixels on (`sprites.loose`), a frame of its own from 16 in 100 (`sprites.alone`). A mask is none when more than 20 in 100 of it is no mark (`sprites.painted`). These sentences stop nothing. The status stays `needs_review`, `pack.json` keeps the sentences of every figure and the summary of a build counts them. A weapon that goes down in front of a body seen from behind is hidden by that body. The forge says so, and the cure is the arc of the blow in the program. A build shows the frames that these sentences are about on the pages `faults_1.jpg` and so on in the folder `look` of its work folder: the frame before, the frame and the one after it, from the direction where it is worst.

Measuring needs the finished sheets and not Blender. When a limit or a measure of the forge changes, a build measures the sheets it has (`measured_from`) and renders none of them again.

How much of a part is seen is asked of 48 points spread evenly over its surface (`sprites.seen_points`; 0 asks nothing). From each one a ray goes to the camera of every direction, and the point is covered when the ray meets another part of the figure. That needs no extra picture. On two sculpted fighters of 220,000 and 310,000 corners, following the motion took 5 and 9 seconds and the rays 2 and 3, of 74 to 96 and 123 to 153 seconds that Blender worked: 7 to 10 in 100. A held part that is not an object of its own in the model is not asked about.

The same points are asked whether they lie in the body. A point is in the body when another part of the figure closes around it on every side, along the three axes and the eight diagonals, and the nearest skin is further away than 1.2 in 100 of the figure's height (`sprites.inside`; 0 asks nothing). A part is in the body in a frame in which more than 5 in 100 of its points are (`sprites.sunk`), since a shield always has a point or two in the arm it hangs on. On four fighters this took under a second each.

With `mask` lines every sheet has a mask in `masks/`, named under `mask`. It is laid out like its sheet at half the size (`sprites.mask_scale`), so the same texture coordinates find a frame and its mask. Red, green and blue are shares of a pixel from 0 to 1, not colors: read the file as linear data.

## Models for a real-time engine

What `preview` writes is made to be rendered once. A `model` line makes files that an engine can draw many times in every picture:

```text
model 20000 levels 3 texture 2048
```

That is 20,000 triangles up close, two lighter versions for further away and a texture of 2048 pixels. Each level has about a third of the triangles of the one before and half its texture.

```powershell
python -m text2model_forge program model archer.forge --art "$work/archer" --out "$work/archer/model"
```

| It writes | With |
| --- | --- |
| `archer.glb`, `archer_LOD1.glb`, `archer_LOD2.glb` | The figure with its skeleton, a normal map and one clip for each phase. A `march` or a `run` stays on the spot, and `model.json` says how fast it goes. |
| `boulder.glb` and its levels, for each piece of a set | The thing by itself, standing on the ground. `stands` in `model.json` lists where the set placed it. |
| `model.json` | Triangles, texture and size of every file, how closely it agrees with the full model, and the seconds, contact time and speed of every clip |
| `compare.png` | The full model and its levels side by side, for you to look at |

A level that lost too much of its outline or its paint stops the command with the numbers. Give it more triangles or fewer levels then. Leaves of scanned plants stay cut out, and things that glow keep their glow. The ground of a set is not among the models, because a game lays its own; its material is delivered instead if it is a scan.

It needs Blender and runs on the processor, about 45 seconds for a figure with three levels. `[models]` in `src/text2model_forge/profiles/base.toml` holds the limits. The reasons are in [the design](design/real-time-models.md).

## Build a whole game

`program build` goes from words to the files a game loads in one command. It draws and models what is new, renders, finishes every picture and puts the results into the game's folders. What a program delivers follows from what it says:

| The program has | It delivers |
| --- | --- |
| `sheet` lines | `sprites.json` with its sheets, masks and `portrait.png` |
| a `kit`, a `camera` and no sheets | One still picture, and `still.json` with its size, its pixels for a metre, the ground point and where every placed thing stands in it |
| a `model` line | The GLB files of [its figure or its set pieces](#models-for-a-real-time-engine) and `model.json` |
| `scan` lines | Its scanned grounds and skies as files, and `scans.json` with the makers. A scanned thing goes with the `model` line. |
| `frame` lines | The frames and `frames.json` |
| `finish` lines | The pictures they name, one PNG for each part |
| `life` lines | `sprites.json` with one sheet for each effect that moves, in place of its picture |

A pack lists the programs of a game and where their work goes. The [example](../examples/asset-language/pack/skirmish.pack) has a figure, a projectile and a few things and effects:

```text
pack 1 skirmish
reader unity to "Editor/Forge"
deliver "squire.forge" to "Units/*"
deliver "bolt.forge" to "Projectiles/bolt.png" facts "Data/bolt.json"
deliver "things.forge" to "Pictures"
```

```powershell
python -m text2model_forge program build examples/asset-language/pack/skirmish.pack --work "$work/skirmish" --out "$game/Assets/Art"
python -m text2model_forge program build examples/asset-language/pack/skirmish.pack --work "$work/skirmish" --out "$game/Assets/Art" --only squire
```

- `deliver "units/*.forge"` takes every program that matches, and a `*` in a place stands for the name of each.
- A place that ends in `.png` or `.jpg` is one picture under that name, for a program that delivers one. A JPEG has no see-through pixels. Every other place is a folder.
- `facts "PLACE"` and `portrait "PLACE"` send `still.json` and `portrait.png` somewhere else than the rest, for example into the folder a game loads at run time. A still under a picture's name leaves its `still.json` behind unless `facts` says where it goes.
- `reader unity to "PLACE"` brings the forge's reader for that engine into the game and replaces it when it changes, so the reader in a game is always the one that knows the files beside it. See [Read it in Unity](#read-it-in-unity).
- Places start at `--out` and cannot leave it. `--dry-run` says what every program delivers and where, without making anything.
- `estimate` counts local drawing requests, sculpted parts and directional sheets through the requested stop. Each member lists reasons for cache misses. `new` counts local misses before sharing work between programs. `reuse` counts hits on the current inputs. `unknown` covers dependencies and sheets that need a second cache check after compilation. A cut, a shared base, another view or a retry can change the actual job count.
- A drawing page lists the applicable `must` lines. For an upright weapon held by a sculpted figure, cyan marks the requested grip height and gold brackets estimate the fist width. Only the review copy has marks. `program sculpt --review` can redraw a rejected image. The drawing checkpoint alone never invokes that reviewer.
- Every program is asked before the first one is drawn. If a kit refuses some of them, the build stops there and gives the reason for each.
- A single program can be built the same way: `program build squire.forge --work W --out DIR`.
- Several programs are drawn and modelled together: all drawings, then all models, then all sides, so that each model loads once for all of them. `--stop-after drawings` ends after the drawings and shows them, `--stop-after models` ends after the sides. A later build finds what is there, renders it and delivers it, and may already do so while the graphics card works on the next programs. Repeat `--only` for the programs that belong to one round. One that fails is named under `failed` and holds up no other.
- `--kept` takes every drawing and model as it lies in the work folder and makes only what follows from them: the compiled figure, its sheets, its delivery. Use it when a pose, a walk or a setting has changed and the figures are to stay who they are. Without it a drawing is made anew when its record no longer matches, which also happens when the picture it was started from was painted again on another computer. A program that lacks a drawing, a model or its sides is named before the first one is built.

`--work` keeps the drawings, the models and the sheets. A part whose words, seed and settings are the same is not drawn again. A program whose words, drawings, settings and forge are those of the last build is not modelled again, and sheets are not rendered again while the program, its model and the code that renders and packs them are the same. Code that only measures them does not count. A finished file that would be the same as the one in the game is not written, so the engine does not import it again. The build replaces each changed file individually. It removes obsolete recorded files and their exact `.meta` companions after writing replacements for that member. Other suffixes such as `.notes` are preserved.

Compare the saved work with a delivery without running a worker.

```powershell
python -m text2model_forge program audit-sprites examples/asset-language/pack/skirmish.pack --work "$work/skirmish" --out "$game/Assets/Art" --only squire --contacts "$work/contact-review" --direction south --direction southeast --body-pixels 76
```

The exit code is 1 for a mismatch. `categories` counts affected members and can overlap. `pixels` means the decoded images differ. `encoding` means only the file bytes differ. `measurements_only` allows an accompanying build fingerprint change when the images and layout agree. `--grips` adds the six largest excursions beyond the estimated fist radius to `review`. Inspect those poses before changing the drawing or attachment.

The optional `--contacts` folder must be new and outside the work and delivery folders. It shows saved work before, at and after each contact in the requested direction order. The center panel is highlighted. The default nominal body height is 76 pixels. A sheet without a known body height stays at native scale. Visibility is a sampled fraction. A low fraction can also mean the body obscures the prop.

`pack.json` in the work folder lists every program with its revision, what it delivered, the models that drew and shaped it and their licences, and for a figure the `faults` that were measured on its sheets. Its status is always `needs_review`: a build never clears a licence or approves a picture. It remembers where it delivered as the way from the work folder, so a work folder and its game can be copied to another computer together and built further there; for any other place a work folder is refused. With three or more figures in the pack the build also runs `program compare` on them and names the ones that do not belong under `outside`.

The manifests carry no names of an engine and no units but pixels and metres. What a unit or a button is in a game stays in the game.

### Production profiles and revision history

`program build --production PROFILE.json` resolves the [version 1 profile](../examples/asset-language/pack/production.json) into the same programs before validation, estimation and delivery. The profile is optional. Start with three separate directories. Each machine needs its own work and output directories. Only the cache may be shared.

```powershell
$pack = "examples/asset-language/pack/skirmish.pack"
$profile = "examples/asset-language/pack/production.json"
python -m text2model_forge program build $pack --production $profile --work W --out Review --cache Shared --dry-run
python -m text2model_forge program build $pack --production $profile --work W --out Review --cache Shared --only squire
python -m text2model_forge program audit-sprites $pack --production $profile --work W --out Review --only squire --grips
python -m text2model_forge program history squire --work W
python -m text2model_forge program restore REVISION_DIGEST --work W --out Earlier
```

Use the digest from `history`. Restore verifies the bytes and writes a fresh review folder. It leaves the selected revision and delivery unchanged. The namespace and member name identify the asset in this work folder. A saved revision covers its resolved program, recorded provenance and exact delivered files. A scene revision covers the composition, reference digests and final PNG. Keep the source files and masks under version control for later edits.

- `production.assets` in the report lists changed inputs and matching cache entries. The estimate counts local work before any shared cache lookup restores files. After delivery, `differences` lists changed files and the changed pixel bounds for equal-sized PNGs. All saved results need review.
- With no `--cache`, work history also stores intermediate results. A trusted shared directory can reuse drawings, geometry, compiled clips, sheets, models and edit results. Use matching code, settings and model installations. A cache verifies hashes but cannot authenticate its writers. Keep it private. A miss can invoke a worker. Plan with `--dry-run` first.
- `--only` accepts members and scenes. Selecting a member includes scenes that use it. Selecting a scene includes its source members. A scene using only external images can be composed without rebuilding any member. The builder records progress after each completed delivery. Continue using the same profile with this work directory.

#### Targets and motion

A target names default `directions`, optional `pixels_per_metre`, per-sheet direction lists in `views` and mandatory lists in `required`. A dedicated camera stays intact unless named in `views`. Missing required directions fail before generation. A `visibility` threshold from 0 to 1 adds review notes for measured parts at contact, or on the last held frame before a throw.

An asset can set `target`, `style`, `free_arms`, `fit_grips` and `strikes`. The following example assumes a sculpted biped with a held weapon and a swing phase called `cast`.

```json
{"free_arms": true, "fit_grips": ["weapon"], "strikes": {"cast": "throw"}}
```

The same fitting and motion choices work in a program as `free_arms body`, `fit_grip weapon` and `strike cast throw`. Use `free_arms` for a body without a drape. Inspect the shoulder, cuff and torso at full reach even if the binding now succeeds. Fitting requires a shaft through the fist with room on both sides. Check the taper, texture and grip after fitting a weapon or offhand.

All of `throw`, `hurl` and `sling` require a weapon and a contact frame on each associated sheet. `throw` and `hurl` hide the weapon from contact onward and launch from the grip. At `back_s` the hand has taken the next one from the belt or the back, so nothing appears in the hand of a figure at rest. A hand with fingers is open in between. A sling keeps the launcher and launches from its tip. Sprites expose `release` and `launch_m`. The game supplies the projectile. For 3D playback read `release` from the model clip or GLB animation extras. At clip-relative `time_s`, launch from `origin` and hide the part until `back_s` if `detach` is true. Restore its visibility when replaying.

#### Illustration references

Define `identities` once per profile. Use `{"asset":"squire"}` for a program that delivers a portrait, `{"asset":"things","part":"shield"}` for a front drawing, or `{"image":"refs/guard.png"}` for a local reference. An optional `sha256` pins the bytes. Optional `traits` describe the subject for edits. Record the source in `licence`. A shared style supplies a background colour and optional words. Applying a style with words to a member replaces its program style.

Give each scene a PNG destination outside member and reader folders, a pixel size, and a cast in drawing order. Each box gives left, top, right and bottom as fractions of the canvas. Figures keep their proportions and align to the bottom. Set `mirror` to flip a figure. An optional background identity fills the canvas. Plain composition uses the original references locally.

For a local ComfyUI edit add `"edits": [{"instruction":"Add snow to the boots","mask":"masks/boots.png","seed":12}]` to a scene. Paths are relative to the profile. Each edit passes the current composition through the Studio Qwen Image Edit 2511 workflow. A grayscale mask of the same dimensions limits the final change. White accepts the result, black preserves the original and gray blends them. Review the edited area for identity changes. A changed pin or an externally modified scene file stops the build.

### Read it in Unity

`ForgeSprites.cs` is an editor script. It reads every `sprites.json` under a folder, of figures and of effects, and refuses a set of sheets that is not whole. It cuts the sheets into sprites whose pivot is the ground under the figure, gives each sheet its mask as a secondary texture, and writes one clip for each state and one controller for each figure. A second run leaves a sheet alone whose settings already match.

```csharp
var figures = ForgeSprites.ReadAll("Assets/Art/Units");
ForgeSprites.Slice(figures, new ForgeSprites.Settings { pixelsPerUnit = 100f });
ForgeSprites.Animate(figures, figure => "Assets/Animations/" + figure.asset);
```

- A state is named after its sheet and direction, such as `attack_north`. Between reading and `Animate`, a game can take states out of `figure.states`, or add one that plays the sheet of another, and name the state to start in with `figure.first`.
- `figure.controller` is the controller of a figure. Put the Animator on the object that holds the SpriteRenderer.
- `figure.BodyHeight`, `sheet.ContactSeconds` and `figure.Launch` give the height of the head, the moment a blow lands and the place an arrow leaves, in seconds and world units.
- A clip shows every frame for the time that `seconds` gives it, and `sheet.StartOf(frame)` is the moment a frame appears. A file of schema 3 has no `seconds`. It is still read, and every frame plays for `1 / fps` as before. A game that shows frames by a count of its own, without the clip, has to use `seconds` or `StartOf` itself.
- `figure.faults` holds the sentences of the forge about a figure, for the log of an importer.
- `Settings` holds the pixels for a world unit, the largest texture, the name a shader finds the mask under and a texture format for each build target.
- The effects of a program that move are read the same way: `ForgeSprites.Read("Assets/Art/Effects")` gives one sheet and one state for each, named after the effect, such as `burst`. The pivot is the middle of the effect, and `figure.Metre(sheet, settings)` is its size in world units for a metre.
- `still.json` and `frames.json` are flat. Unity's `JsonUtility` reads each into a class of a few fields.

There is no reader for another engine yet.

## The editable character

The [program](../examples/asset-language/armour/start.forge) describes an armoured dwarf with a sword, shield and blue cape. The [requests](../examples/asset-language/armour/requests.json) change one property or action at a time. The source and all five edits are included. The examples use PowerShell 7 from a checkout with the development environment active.

```powershell
$work = Join-Path $env:TEMP (New-Guid)
$kit = Join-Path $work 'guardian'
python scripts/armour_demo.py --out $kit
python -m pytest tests/test_armour.py -q
```

The command writes numbered programs, GLBs, receipts, patches and `history.json`. Revision 0 is the original. Revision 1 has a red cape, 2 has a mace, 3 walks more slowly, 4 jumps after the walk and 5 has a spiked helmet. Selecting an earlier GLB and its program undoes all later changes. The demo rebuilds each parent and compares its bytes to check that undo works.

### Change the character

With the configured local model available, run the full text regression or issue an independent request. The first command runs the exact example and stops to save any different answer for inspection. The other commands create a new branch of the history.

```powershell
python scripts/armour_demo.py --live --out "$work/live"
python -m text2model_forge program ask --armour "$kit/0.json" "Trade his sword for a flamberge." --out "$work/blade.json"
python -m text2model_forge program edit "$kit/0.json" "$work/blade.json" --out "$work/new.json"
python -m text2model_forge program preview --armour "$work/new.json" --out "$work/new.glb"
```

To start over, use `program draft --armour "An armoured guard with a copper beard and a sword. Walk forward." --out guard.json` and read the resulting program before previewing it. To work offline, copy `start.forge`, edit the text directly and run the same preview command. A patch requires the exact parent revision on its first line.

The [sentry](../examples/asset-language/armour/sentry.forge) is a second program written by hand for a character with a flamberge and visor and no shield or cape. The sentry jumps first, stands still for half a second and walks forward. Use this example to check that changing the order of the actions changes the motion.

```powershell
python -m text2model_forge program preview --armour examples/asset-language/armour/sentry.forge --out "$work/sentry.glb"
```

| Slot | Supported changes |
| --- | --- |
| Body and head | One armoured biped with a beard or visor. Eye nodes have their own geometry. |
| Helmet | Horned, plain, spiked or absent |
| Weapon and shield | Sword, flamberge or mace in the right hand. Optional round shield on the left forearm. Both can be omitted. |
| Cape | Optional pleated cloth. Seven joints produce a baked motion. |
| Color | Hex sRGB on the main finish of each part. Trim has its own material. |
| Movement | Walk, wait and jump. Effective duration must be 0.4 to 12 seconds and 0.72 to 1.25 seconds for a jump. A rate of 0.75 stretches a two second walk to 2.667 seconds. |

The [compiler](../src/text2model_forge/asset_language/biped.py) generates the mesh and motion from the parameters. Most plates move as rigid objects on a joint hierarchy. During stance, a two segment leg reaches the fixed foot position. The jump uses 9.81 m/s² during flight. The cape joints follow the action without a cloth collision solver. It does not fit an arbitrary image, infer an arbitrary skeleton or generate a flail simulation.

### Inspect the files independently

Use Blender 4.5 with the following check. It samples the imported clips at 60 Hz and checks foot support, grip, scale, eye location, cape stretch and ten pairs of equipment and body surfaces. It compares the shared poses between revisions using fixed expectations for this example.

```powershell
$blender = "$HOME/Text2ModelForgeRuns/tools/blender-4.5.17-windows-x64/blender.exe"
& $blender -b --factory-startup --offline-mode --python-exit-code 1 --python scripts/check_armour_blender.py -- $kit "$work/blender.json"
if ($LASTEXITCODE) { throw 'Check the Blender report' }
```

The optional HTML viewer embeds the actual files, source and animation tracks. Build it with Node and open the result locally. Drag to rotate, use the slider to pause at takeoff and select a revision to compare earlier changes. The viewer follows the character while the GLB retains forward travel.

```powershell
npm install --prefix "$work/web" --no-audit --no-fund three@0.180.0 esbuild
$env:NODE_PATH = "$work/web/node_modules"
node examples/asset-language/review/build.cjs $kit "$work/Vanguard.html"
```

### Edit in the browser

To build new versions, start the [local editor](../scripts/armour_editor.py) with the HTML file from the previous step. Open [the editor](http://127.0.0.1:8767/) on this computer to make changes, or open the file directly to play the recorded versions.

```powershell
python scripts/armour_editor.py "$work/Vanguard.html"
```

Select **Original sword**, open **Edit character** and choose **Flamberge**, **Visor** and **+ Jump** before clicking **Build revision**. This produces a new branch with 18,852 triangles and three seconds of motion. Undo returns to the original, and Redo selects the new branch. To change other parts or actions, edit the program in the same window. Try replacing its contents with the [sentry](../examples/asset-language/armour/sentry.forge). The lines after the brief define the parts and motion.

The default editor runs the CPU compiler. To enable one natural language instruction per build, stop the server with Ctrl+C and restart it with `--live` when the local model is available. The preview reads the supplied program and keeps up to 20 additional versions in the tab. Since the editor writes nothing to Studio, save the GLB and the program before reloading.

### Import in Unity

Use the [isolated project](../examples/asset-language/unity/) for animated GLBs and the older Unity smoke project for sprite sheets. The following command requires a licensed Editor and package access for glTFast. It stages files in a new folder, verifies the source hashes and runs the Editor with graphics enabled for the six captures.

```powershell
$editor = 'C:/Program Files/Unity/Hub/Editor/6000.5.3f1/Editor/Unity.exe'
$project = "$work/UnityGuardian"
& ./examples/asset-language/unity/Stage-ForgePreview.ps1 -Kit $kit -Destination $project
$arguments = '-batchmode -quit -projectPath "' + $project + '" -executeMethod ForgePreview.Import -logFile "' + $work + '/editor.log"'
$process = Start-Process -FilePath $editor -ArgumentList $arguments -PassThru -Wait -WindowStyle Hidden
if ($process.ExitCode) { throw "Editor exited with $($process.ExitCode). See $work/editor.log" }
$report = Get-Content "$project/Evidence/report.json" -Raw | ConvertFrom-Json
if (!$report.passed -or $report.revisions.Count -ne 6) { throw 'Import checks failed' }
```

Open `Assets/ForgePreview.unity` and press Play, then use the arrow keys to select versions and Space to pause playback. Inspect the six screenshots in `Evidence` and check camera angle, shadow, hue and grip visually. If the Editor stops before import with a licence error, playback remains unverified even when the C# scripts compile.

## The hinged chest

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

The supported behaviors are `skin`, `static`, `rigid_held`, `rigid_mounted`, `rigid_jointed`, `cloth` and `rod`. Actions include walk, run, stop, jump, raise, swing, open, close and wait. The compiler checks the assembly tree and the available targets for each action, including repeated actions with different phase IDs. A program can have up to 256 parts, so that a catalogue of pictures fits into one, and up to 16 phases, with up to 32 edits per patch. A drafted program has at most 64 parts. The rate range is 0.5 to 1.5.

An edit starts with `from` and the revision printed by `compile`. A change can set `paint`, `shape` or `socket` on a part, or `rate` on a phase. Use `put` with the part arguments to insert or replace a complete part. Use `remove ID` to delete one. The optional final `sequence` starts a replacement list of phases. Inspect the [flail](../examples/asset-language/flail.edit) and [walk, stop and jump](../examples/asset-language/sequence.edit) examples.

```powershell
python -m text2model_forge program schema
python -m text2model_forge program compile "$e/traveller.forge"
python -m text2model_forge program edit "$e/traveller.forge" "$e/flail.edit" --out flail.json
python -m text2model_forge program edit "$e/traveller.forge" "$e/red-cape.edit"
```

The red cape changes three recipes, its paint, export and inspection. The flail changes the grip assembly and the contacts, and requires a chain simulation. Recipe hashes describe what can be reused. An executor must also match the worker revision, source evidence and actual output hashes. The flail simulation and arbitrary shape generation are pending.

## Studio and motion

- `make --motion-program design.forge` carries the typed phase sequence through the normal Studio run. At D7 it writes the program and the target-rig-bound performance with the declared timing. The checked worker selects and adapts motion sources for the typed actions and refuses a failed requested performance. An existing run resumes with its original program.
- `program from-spec asset_spec.json --out draft.json` reads a complete D0 spec. It imports the body and rigid equipment. Keep the original spec for components, appearance constraints and animation requests. A list of clip names has no timing information.
- `program compile draft.json --rig rig.json` checks the joint names against an ArticulationSpec. It emits the MotionProgram when phases exist. Semantic sockets need mapping to the actual rig. The unbound parts have zero measured confidence.
- `program check wizard.forge motion.json --request request_1` compares the intended phases with the D7 reader and director output. Use the [wizard program](../examples/asset-language/wizard.forge). A mismatch or missing evidence returns exit code 1. A matching record still needs geometric evaluation. Invalid input returns 2.
- `program execute` can change one named material or retime a bound interval in an existing clip. The timing operation appends clocks and checks every pose track. A nonconstant linear track needs keys at the edit boundaries. The experimental optimizer tries three rates for the mean velocity of one joint along +Z. If none improves the target, it returns the original revision and writes no GLB.

```powershell
$robot = "$HOME/Text2ModelForgeRuns/studio/runs/w6p4-robot/D9_delivery/iteration-01/character.glb"
python -m text2model_forge program execute "$e/robot.forge" $robot "$e/robot.interval.json" --speed 0.55 --out slower.glb
```

The [binding](../examples/asset-language/robot.interval.json) refers to a specific archived file and a manually identified interval. Supply new bindings for other assets. The output includes the child program and updated binding for that operation. After changing the timing, remeasure the other intervals and keep the parent program, binding and GLB in case the change needs to be reversed.

## Build a reconstructed reference character

Use a straight-on, isolated construction view. Keep hands visible, separate from the torso and empty. Give held equipment and independently simulated cloth their own parts. Keep the full design for comparison. The commands below operate in fresh folders and never approve a Studio stage.

### Local inputs

For a new image use an installed local ComfyUI with the repository's Z-Image Turbo workflow and its local text encoder, diffusion weights and VAE. The command submits one job to a loopback address only. It records the prompt, seed, workflow, output hashes and deferred parts in `construction.json`. It does not call a hosted image service, load a supplied reference or create the 3D model. Inspect a dry run before spending GPU time. Remove `--dry-run` and change the destination to generate an image.

```powershell
python -m text2model_forge program construct mage.forge --dry-run --out request
python -m text2model_forge program construct mage.forge --out drawing
```

Use the unarmed image as a Studio input with the local textured D2 worker. For example, run `python -m text2model_forge make "A human mage in embroidered robes with empty hands" --image drawing/construction.png --geometry trellis2.4b --autonomy 1` on a configured machine. Use the exact D2 `geometry_seed_rgba.png` and static GLB with `--image` and `--source`. The file path accepts other compatible local models and reports that file origin is unverified. Check model licenses separately.

For a Studio run that generated D1 itself, `--studio-run $run` replaces both file flags. It verifies the local Z-Image workflow, approved D1 bytes, exact D1 cutout and D2 seed, and TRELLIS.2 candidate against retained evidence. Set `$run` to the run folder containing `run.json`. Use `--iteration N` to examine a retained D2 attempt. Replaying an earlier candidate confers no approval. No image or geometry worker starts during replay.

### Build two people from local prompts

The [local cast](../examples/asset-language/local-transfer/duet.cast) starts from text. The [import test](../examples/asset-language/transfer/duet.cast) starts from two existing skins. Keep their inputs and receipts in separate directories. Both compile the same walk, sword cut, jump and hold. The body image excludes the sword and cape. The compiler attaches them after binding.

Use the source checkout, local ComfyUI with Z-Image Turbo, the pose and face tasks, the configured TRELLIS.2 worker and the local motion library. Set `$posePython`, `$poseModel`, `$faceModel`, `$blender` and `$editor` to the installed tools and model files. The example uses PowerShell and a fresh output directory.

```powershell
$env:PYTHONPATH = "$PWD/src;$PWD/resources/training"
$cast = "examples/asset-language/local-transfer/duet.cast"
$score = "examples/asset-language/armour/plate-tracks.forge"
python -m text2model_forge program cast $cast --score $score --out local-programs
if ($LASTEXITCODE) { throw "Check the cast" }
$id = "wayfarer"  # repeat separately with sentinel
$program = "local-programs/$id.forge"
python -m text2model_forge program construct $program --seed 42 --out "$id-drawing"
if ($LASTEXITCODE) { throw "Inspect the construction receipt" }
& $posePython resources/adapters/pose_landmarks.py "$id-drawing/construction.png" --pose-model $poseModel --face-model $faceModel --out "$id-pose.json"
if ($LASTEXITCODE) { throw "Check both task files and the cutout" }
python -m text2model_forge program inspect-pose "$id-drawing" --landmarks "$id-pose.json" --program $program --out "$id-screen.json"
if ($LASTEXITCODE) { throw "Inspect the pose before spending GPU time" }
$request = @("program", "reconstruct", $program, "--construction", "$id-drawing", "--landmarks", "$id-pose.json",
    "--pipeline-type", "1024_cascade", "--faces", "180000", "--texture-size", "2048", "--cap-gib", "7", "--reserve-gib", "8")
python -m text2model_forge @request --dry-run --out "$id-request"
```

Inspect the cutout for missing fingers, eyes, boots and holes in clothing. A wrist can have high detection confidence while the hand touches the hip. Silhouette strips cannot establish finger separation in depth. Use another seed for an occluded arm. Never transplant pose observations from a different image.

Release the image model before reconstruction. Schedule one GPU job at a time. On a WSL system with a systemd user manager, add `"--memory-high-gib", "14", "--memory-max-gib", "19"` to the TRELLIS launcher command prefix to bound that worker's RAM and file cache. The two values are an example for this workload. The allocator cap controls PyTorch VRAM only. Leave the configured watchdog active. A safety stop requires human review.

```powershell
python -m text2model_forge @request --out "$id-geometry"
if ($LASTEXITCODE) { throw "Check reconstruction.json and the worker log" }
python -m text2model_forge program build-reference $program --reconstruction "$id-geometry" --cast $cast --refine front --correct-strain --out "$id-build"
if ($LASTEXITCODE) { throw "Inspect checkpoint.json and review/comparison.png" }
python -m text2model_forge program review-build "$id-build" --dense --blender $blender --out "$id-review"
if ($LASTEXITCODE) { throw "Inspect the playback evidence" }
& ./examples/asset-language/unity/Test-ForgeActions.ps1 -Build "$id-build" -Destination "$id-unity" -Editor $editor
```

`--reconstruction` checks the saved image, pose, construction receipt and static GLB. Use `--stop-after skin` for a first binding, then `--reuse-skin` on that folder with the same paint and body settings for subsequent builds. Changes to the body prompt require a new construction. Changes to motion can reuse the original snapshot. A dry run cannot supply a mesh. The commands create review artifacts and cannot approve a release.

With `--cast`, the builder checks the planned grip and blade errors against the actor's limits before it spends time on cloth and strain. Inspect `score-preview.json` if it refuses the motion. After both runs, use the two `--take` arguments from the transfer example with the local cast path. This checks the exported motion and Unity receipts. Check the face, back, gripping fingers, blade path, feet and cape in playback. A passing movement check says nothing about the accuracy of an unseen back.

The seed 42 baseline used the staged TRELLIS.2 worker. The integrated reconstruction command was checked with a dry run on these inputs. The left-handed traveler and right-handed ranger used the same 13 tracks. Grip path RMS error was 13.2 mm and 25.6 mm respectively. Blade direction RMS error was 1.25° and 1.18°. The socket stayed attached while the original fingers folded or missed the grip. Preserve those exports for comparison.

### Fit the body, face and hands from saved inputs

Start with the unarmed construction cutout, its pose observations and the native textured body. Use the original +Z front and +Y up orientation. Keep the same program, score and cast limits. The new options are explicit on the experimental reference path. Studio defaults stay unchanged.

For an existing set of proposals skip generation. Otherwise review a dry run for each camera. Set `$comfy` to a numeric loopback ComfyUI URL serving the local Qwen Image Edit 2511 workflow. Run the live requests only in an authorized, guarded GPU session. Keep the safety stop in force outside that session. The commands submit to the named local server. They do not acquire a GPU reservation.

```powershell
foreach ($view in "right", "back") {
    $proposal = @("program", "propose-view", "$id-drawing", "--view", $view,
        "--seed", "42", "--steps", "25", "--comfy-url", $comfy)
    python -m text2model_forge @proposal --dry-run --out "$id-requests/$view"
    if ($LASTEXITCODE) { throw "Inspect the construction receipt and endpoint" }
    # In the reserved session, submit the reviewed request to a fresh directory.
    # python -m text2model_forge @proposal --out "$id-views/$view"
}
```

Check pose, handedness, outfit and missing body parts before fitting. Keep each `view.json` beside its `view.png`. A generated profile can face the opposite direction. The fitter compares both cameras against the native mesh, records the observed direction and rejects ambiguous or duplicate sides. The traveler request for a right view produced a left profile. Keep its original filename and receipt. For measured RGBA views use `--fit-views reference` with the actual camera names.

Run the following from the checkout with `$kit` set to the extracted comparison folder. Use a fresh output name for each experiment. For new bodies substitute the matching program, cast, mesh, landmarks and cutouts. The same options also work with `--reconstruction` in place of `--source`, `--image` and `--landmarks` for a validated integrated reconstruction.

```powershell
foreach ($id in "sentinel", "wayfarer") {
    $body = "$kit/inputs/$id"
    $build = @("program", "build-reference", "$kit/compiled/$id.forge",
        "--source", "$body/body.glb", "--image", "$body/construction.png",
        "--landmarks", "$body/pose/landmarks.json", "--cast", "$kit/score/duet.cast",
        "--right-image", "$body/views/right/view.png", "--back-image", "$body/views/back/view.png",
        "--fit-views", "generated", "--refine", "both", "--face-detail", "--fit-fingers", "--correct-strain")
    python -m text2model_forge @build --stop-after hands --out "$id-hands"
    if ($LASTEXITCODE) { throw "Inspect checkpoint.json, review/comparison.png and hand-contact.json" }
    # Inspect hands-preview.glb. Run the following only for a candidate worth baking.
    python -m text2model_forge @build --reuse-skin "$id-hands" --out "$id-fitted"
    if ($LASTEXITCODE) { throw "Check the stage and blockers in checkpoint.json" }
    python -m text2model_forge program review-build "$id-fitted" --dense --blender $blender --out "$id-fitted-review"
    if ($LASTEXITCODE) { throw "Inspect the exported playback report" }
    & ./examples/asset-language/unity/Test-ForgeActions.ps1 -Build "$id-fitted" -Destination "$id-fitted-unity" -Editor $editor
    if ($LASTEXITCODE) { throw "Inspect both Unity imports" }
}
$measure = @("program", "cast", "$kit/score/duet.cast", "--score", "$kit/score/plate-tracks.forge",
    "--take", "sentinel", "sentinel-fitted", "sentinel-fitted-review", "sentinel-fitted-unity",
    "--take", "wayfarer", "wayfarer-fitted", "wayfarer-fitted-review", "wayfarer-fitted-unity")
python -m text2model_forge @measure --out measured-fitted
```

The fit deforms the existing mesh with a bounded smooth field. Side outlines constrain depth. Registered front and rear views supply paint. Eye landmarks locate the face, and a visibility-aware texture solve preserves unobserved texels. Inspect the static surface and camera assignments in `review/review.json` before judging the moving export. Generated views supply plausible designs for hidden surfaces. They cannot establish the true back of the subject.

The hand fit replaces the distal surface at the wrist and transfers skin weights and color from the donor. The thumb opposes the fingers around the handle. The free hand has a relaxed curve. Both poses stay fixed relative to the hand bones. The hands checkpoint tests moving hand surfaces before strain correction and cloth. Starting with the packaged inputs and rebuilding the skin on CPU took 34 seconds for the ranger and 30 seconds for the traveler. Both preview GLBs and contact reports matched the earlier runs byte for byte. These timings exclude image and mesh generation. Inspect `hand-contact.json`, then compare the post-bake `hand_contact` in the playback review. The check tests nonadjacent triangles within each hand at animation keys. Inspect contact against the handle, clothing and body separately.

| Local replay | Front outline IoU | Side IoU | Rear IoU | Face RGB error | Grip path RMS / arm length | Blade RMS |
| --- | --- | --- | --- | --- | --- | --- |
| Ranger, right hand | .903 → .927 | .811 → .889 | .914 → .945 | 20.7 → 11.8 | 4.95% | 1.40° |
| Traveler, left hand | .911 → .938 | .863 → .903 | .901 → .934 | 23.2 → 10.3 | 2.79% | 1.25° |

Outlines compare raw and fitted bodies with the supplied views before rigging. Facial error compares the baseline and fitted front textures against the original at matching cameras, in absolute channel levels from 0 to 255. All four hands passed 673 samples each on the exported clips. Socket drift stayed below 0.002 mm. The ranger cape reached 14.45% edge stretch and 36 mm pin offset over 2,011 collision samples. Both Unity playback modes passed headlessly. Inspect the wrist material transitions, glove, hair, rear straps, boots and cape seam before approval.

### Describe an arbitrary skeleton

Start `python -m scripts.handling_studio --port 8765` at the repository root and open [the joint inspector](http://127.0.0.1:8765/anatomy/). An optional actor manifest also enables Unity playback at the server root. The inspector shows the actual joint graph, local axes, used range and endpoint trace. Select a pose and a control, move the slider and press Update. Or enter `set grasp in close to 55%` on the three-digit claw and repeat the edit on the sliding gripper. Save keeps editable source. Save GLB exports the animated link model. Keep any observations JSON alongside the source.

[The claw](../examples/asset-language/anatomy/claw.forge) and [the gripper](../examples/asset-language/anatomy/gripper.forge) use identical poses. The former has eight hinges. The latter has one hinge and two sliders. Each exposes two independent controls. A pose sets an endpoint, in seconds from the preceding pose. A control omitted from a pose holds its previous value. The first pose starts at zero. For example, this is the complete gripper program.

```text
asset 1 gripper "Opposed sliding jaws on a rotating pedestal"
part body static - - "Rotary gripper" nickel
skeleton body mm
point base - 0,0,-52
point hub base 0,0,0
hinge hub roll normal(hub,jaw_r,base) -90 90 75
point jaw_l hub -55,0,0
point jaw_r hub 55,0,0
slide jaw_l grasp along(jaw_l,jaw_r) 0 48 42
slide jaw_r grasp along(jaw_r,jaw_l) 0 48 42
point pad_l jaw_l -55,77,0
point pad_r jaw_r 55,77,0
clearance 20 jaw_l jaw_r
pose close 1.2 grasp 0.75
pose turn 0.8 roll 1
pose release 0.9 grasp 0
pose return 0.8 roll 0
```

| Form | Meaning |
| --- | --- |
| `point ID PARENT XYZ` | Absolute neutral position, Z up in mm. Declare one root with parent `-` and put parents first. Use `@marker` to read the position from frame zero or a matching bone. |
| `chain PARENT NAME XYZ XYZ ...` | Creates `NAME.1`, `NAME.2` and so on, ending at `NAME.tip`. Reference all moving pivots as `NAME.*`. |
| `hinge POINT CONTROL AXIS LOW HIGH GAIN` | Rotation in degrees. `slide` uses mm. Give a chain one common gain or a gain per pivot. Each independent axis at the same pivot acts in declaration order, in its preceding local frame. |
| `along(A,B)`, `normal(A,B,C)` | Derive a unit vector from B−A or from (B−A) × (C−A) at rest. Swapping the endpoints or the last two plane points reverses the sign. Degenerate frames fail. Explicit `x`, `-y` and comma-separated vectors are also valid. |
| `reach POSE TIP XYZ TOLERANCE` | Solve for an endpoint in mm, leaving explicitly set controls fixed. See [planar reach](../examples/asset-language/anatomy/reach.forge). |
| `touch POSE CENTER RADIUS TOLERANCE TIP ...` | Solve all listed tips on one sphere. Test each upstream link against that sphere throughout the approach at the selected sample rate. See [three-way contact](../examples/asset-language/anatomy/sphere.forge). |
| `clearance MM FIRST SECOND ...` | Require the first branch to stay at least MM from each listed branch, starting at the named pivots. Compare the closest points on every pair of straight links at every sample. To represent two capsules use the sum of their radii. |
| `fit POINT CHILD ANCHOR ANCHOR ANCHOR ...` | Use observed pivots and child markers to estimate one hinge. Anchors are the names of tracked points fixed to the upstream segment. |
| `follow POSE CONTROL forward` | Replay the measured timing of a fitted driver. Use `reverse` for the return. See [index motion](../examples/asset-language/anatomy/finger.forge). |

For coordinate i the command is `q_i = gain_i × u_driver`. The driver range is the intersection of [−1,1] and every linked interval divided by its signed gain. The solver rejects impossible commands. At normalized phase time t the default blend is `10t³ − 15t⁴ + 6t⁵`. The target solver accumulates a Jacobian column per free driver across its ancestor axes. Rotation contributes axis × lever arm times gain in radians, translation contributes axis times gain in mm. A sphere constrains only the contact normal. The solver checks the actual sampled result after bounded damped least squares. An unreachable goal fails the build.

#### Compile, edit and inspect

```powershell
$examples = "examples/asset-language/anatomy"
python -m text2model_forge program ask "$examples/claw.forge" "set grasp in close to 55%" --out change.json
python -m text2model_forge program edit "$examples/claw.forge" change.json --out edited.json
python -m text2model_forge program anatomy edited.json --out claw-run
python -m text2model_forge program audit-dof claw-run/rig.json claw-run/motion.npz
python -m text2model_forge program anatomy "$examples/finger.forge" --observations "$examples/finger.json" --out recorded
python -m text2model_forge program anatomy "$examples/scan.forge" --skin skinned.glb --out head-turn
```

Use new output paths. Exact requests and `rate close 0.8` work offline. A free-form request through `program ask` can use the configured model to propose one typed control edit. A patch starts with `from REVISION` followed by e.g. `drive close grasp 0.55`. A stale revision fails. Later poses depend on earlier endpoints. A clearance-only change reuses motion and invalidates contact checks.

Each build writes `program.json`, `rig.json`, `motion.npz`, `asset.glb` and `anatomy.json` with digests, axes, control intervals, calibration and achieved targets. Inspect `passed` and `issues` from the independent joint audit. The visual status remains unreviewed. `program preview` also exports a quick GLB for programs with literal positions.

For weighted mesh playback, supply one unanimated GLB skin with unique matching joint names, an unscaled TRS hierarchy and matching inverse binds. Use `@bone` at every point. A connected subtree is sufficient. [The head turn](../examples/asset-language/anatomy/scan.forge) uses only chest, neck and head. The compiler combines axes at coincident pivots into each original bone's local frame, preserves mesh, weights and materials, then decodes the GLB to compare world transforms. It rejects missing or ambiguous bones, skipped parents and changed bind frames. The resulting animation starts at bind. This path assumes the weights already exist.

#### Check every movement of a finished figure

```powershell
python -m text2model_forge program audit-figure knight.glb --both sweep --from-ground rise --flies fall rise --lets-go fall
```

`audit-figure` reads any GLB with a skin, clips and things that hang under its hands, from this program or another one. It looks at
twelve moments of every clip (`--frames`) and names each place where something is that cannot be there:

| Fault | Meaning |
| --- | --- |
| a weapon in the body | more than 3 % of a weapon or shield is under the skin, a closed hand not counted |
| an arm in the body | more than 10 % of a forearm and its hand is in the trunk or a leg |
| under the ground, above the ground | a foot sinks, or none stands |
| torn skin | an edge is pulled to more than five times its length |
| a hand beside the weapon | a hand does not touch what it holds |

Joints are found by their names: `hand`, `lowerarm` or `forearm`, `upperarm`, `clavicle`, and `cloth` for what hangs. Name the clips
that are meant to do such a thing: `--both` for two hands on the first thing, `--from-ground`, `--flies` and `--lets-go`. A name that
the file does not have is an error. The answer is `blocked` with a list, worst first, or `unreviewed`: the numbers are right, and
somebody still has to look. `asset_language/figure_clear.py` holds the repairs, for code that binds figures itself: an arm that opens, an
elbow that swings out while the hand stays, a wrist that turns a weapon out of the body, and where a weapon falls that was let go.

#### Capture an open hand or another joint family

For a neutral, extended human hand, use the inspector's **Use landmark measurements** or run the following commands.

```powershell
python -m text2model_forge program landmark-hand capture.json --out hand.forge
python -m text2model_forge program anatomy hand.forge --observations capture.json --fps 120 --out hand-run
```

The preset takes a side and 21 named 3D points. It estimates the palm basis and finger directions, adds a virtual forearm and two palm pivots, and exposes 24 axes through 11 controls. Gains, limits and the thumb path are editable assumptions. Regenerate the source if the reference frame or side changes. The source pins their digest. The inspector reads JSON supplied locally. It does not run a detector on photos.

| JSON envelope | Frames |
| --- | --- |
| `format="named3d"` | `frames` is a list of objects mapping marker names to XYZ in metres or null for missing markers. Arbitrary creature names work directly. The hand preset also needs `side` and the names in `joint_observations.HAND_POINTS`. |
| `format="openpose"` | Supply `side` as `left` or `right`, positive `meters_per_unit`, and a consistent `person` index for multiple people. Use [OpenPose 3D output](https://github.com/CMU-Perceptual-Computing-Lab/openpose/blob/master/doc/02_output.md) in each frame's `people` array. Each hand has 21 XYZ and reconstruction-flag groups. |
| `format="mediapipe"` | Supply `side` plus [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/python) `hand_world_landmarks` and `handedness` in each frame. Use arrays of landmark objects and category arrays with `category_name` and `score`. World points are in metres. |

Use consistent axes and units across the recording. A single image cannot determine hinge axes, axial twist or mechanical limits. For a measured hinge supply a complete rest frame, at least three more usable frames, three non-collinear upstream anchors and a marker moving rigidly with the downstream link. The solver registers the upstream points, fits an orbit plane, resolves the sign with the authored axis and checks withheld frames. A degenerate sweep or moving pivot fails. Observed travel is separate from permitted travel. For timing, use one monotonic sweep and optional increasing `times_s`. Project measured angles onto the gain vector and reject a shared timing curve if any hinge misses by over 5% of its gain.

The [seven-frame calibration](../examples/asset-language/anatomy/calibration.json) is synthetic. [The recorded finger](../examples/asset-language/anatomy/finger.json) comes from exported animation, including virtual upstream markers. Use `python -m scripts.observe_joint_motion --help` to record a named GLB channel or surface point. Replay measures representation error. Independent captures are still needed to validate anatomical accuracy.

The inspector handles one declared skeleton at a time. Generated humanoid handling supports independent finger timing along five fitted paths. Arbitrary measured axes from the inspector still require binding to the weighted hand. The general joint language does not automatically infer a creature's bone tree from an image, skin a fused hand, simulate grasp forces or certify continuous mesh collision freedom.

### Write one continuous performance

Use **Motion studio** to write a direction, transfer it to another equipped humanoid, inspect it in Unity and save it. Start with [directions.txt](../examples/asset-language/performance/directions.txt). **Check** expands the whole sentence without loading a model. **Show Forge** exposes every parameter. **Build in Unity** solves the motion and imports it into an isolated project. **Try on** copies the directions and keeps the receiving actor's fitted grip. **Reset** restores that actor's original. Save each wanted draft before refreshing.

**Save motion score** writes the portable sequence. **Save grip score** writes the hand mechanics and exit direction. **Open score** accepts either. A shared sequence needs a compatible bound character on the recipient's machine. **Save GLB** exports the actual animated body, articulated hand, equipment and rack at the current settings. Motion transfer recompiles the sequence on a new binding. It does not swap a skin on an old skeleton.

The following [editable score](../examples/asset-language/performance/right.forge) turns right, looks to the side and uses the authored jump. Change the sign of the turn to go left. Change `height` to set the rise above takeoff as a fraction of body height.

```text
performance 1
prefer measured 0.8
prefer authored 1 on vault
require sole.slip 1 mm
grip
walk enter 1.6 steps 4
track enter body head.yaw deg 0 0 0.5 -6 1 0
turn pivot 2.4 -60 steps 6
strike cut 1.35
jump vault 1.6 height 0.12
wait rest 0.5
release
```

#### How the compiler resolves priorities

1. The binding owns the skeleton, joint axes, measured limb lengths, weapon socket, grasp and rigid transform. Directions cannot change these. The support clock owns the step count and heading. The free hand counter-swings. The occupied hand follows a grip position and blade direction in a moving shoulder frame. The arm solver chooses a continuous elbow position. The contact solve plants the measured soles after the torso and weapon solve.
2. **Prefer** chooses a soft timing target. Global weights are normalized by their sum. A single value supplies the complement. `prefer authored 1 on vault` sets the captured contribution to zero in that phase only. Phase overrides apply to walk, turn or jump. The default mix uses 0.8 measured and 0.2 authored. The [CPU capture fit](training-log.md) uses normalized stride and jump curves. A pivot reuses stride timing. A cut uses the weapon score. Captured jump channels that reverse the intended gesture revert to the authored drive. The measured hand, legs and tool never inherit donor joint angles.
3. **Require** sets a hard maximum. Missing limits inherit the table below. A score may tighten each limit once. The compiler also checks joint bounds, ground support, grip and release contacts. A failed delivery writes evidence with status `blocked` and withholds the playable asset. A successful build remains `unreviewed` until visual inspection. An invalid source can fail earlier without creating an output folder.

| Metric | Default ceiling | Measurement |
| --- | --- | --- |
| `sole.slip` | 3 mm | Largest horizontal displacement of the weighted sole centre from each planted anchor on the exported GLB, including midpoints |
| `mount.drift` | 1 mm | Largest carried origin error against the fitted wrist transform |
| `blade.rms` | 3 deg | Root mean square angular error from the requested blade direction in the solved carry |
| `grip.rms` | 0.05 arm | Root mean square grip error divided by the actor's arm length |

For a step clock `k`, the analytic counter-swing and weight transfer follow `−side cos(πk)` and `−side sin(πk)` with a smooth start and stop. Forward distance integrates the speed envelope. The path uses a circular arc with the straight and stationary pivot limits. Subsequent stances keep the final position and yaw. In a strike the rear boot supports the body while the lead boot advances and returns. Negative `stagger` selects the opposite side. A jump uses `g = 9.81 m/s²`, flight duration `D = sqrt(8H/g)` and root rise `g t (D − t)/2`. Each half of the sole trajectory uses `B s²(3 − 2s)`, with `B = H + tuck` in metres and `s` progressing from contact to apex. The solve reserves the maximum difference between these two curves as knee travel. The sole leaves and returns at zero speed.

In a performance the release duration controls finger travel. The solver tests when the simulated rigid object can first leave without crossing the decoded moving hand. It tries candidate times at 120 Hz and checks the overlap at 240 Hz. Simulation continues through the drop interval. See `drop.detach_s` for clip time and `drop.first_contact_s` for elapsed flight time. A release-duration edit recomputes the fall. The simulated environment is a horizontal floor. The rack and release are part of this demonstration.

#### Edit a whole-body gesture

Open [drive.forge](../examples/asset-language/performance/drive.forge). Compare it with [right.forge](../examples/asset-language/performance/right.forge). Both use the same pivot, flight and measured limb geometry. This line changes the coordinated jump gesture.

```text
track vault body jump.drive ratio 0 0 0.24 0.75 0.48 -0.9 0.6 -0.7 0.8 0.5 1 0
```

Pairs are phase fraction and drive in [−1, 1]. Positive drive loads the torso and draws the free arm back. Negative drive extends it. Start and finish at zero. The compiler gives an explicit drive priority over captured timing and rejects a conflicting override. Change height and tuck separately to alter the ballistic rise and the feet.

The [coordination table](../src/text2model_forge/asset_language/coordination.toml) maps a shared vector of phase signals to joint roles. Each row sums coefficient times signal to produce one anatomical angle. For example, free shoulder pitch in degrees is `8 + swing + 27 × drive`. The compiler mirrors signed terms, distributes torso twist over the available links, uses measured rest splay and applies joint bounds. These are tunable humanoid defaults. A new skeleton family needs its own role map, support model and tests.

When editing a jump after a strike, the end of guard recovery also adjusts to match the new starting arm velocity. Compare this transition separately from the interior of the strike. Select **Let go** in the finger controls to inspect the first clear exit. Play forward from that time to see the object fall while the fingers continue opening.

#### Authoring and replay

Run the [local pair setup](#replay-the-local-pair) with `-Performance examples/asset-language/performance/duel.forge` on the PowerShell build command to enable this editor. Omit that option to reproduce the older handling test. For a saved build the following commands skip image generation, reconstruction and binding.

```powershell
$p = 'examples/asset-language/performance'
python -m text2model_forge program perform "$p/directions.txt" --check
python -m text2model_forge program perform "$p/duel.forge" --build replay/ember-body --out take-left
python -m text2model_forge program perform "$p/right.forge" --build replay/tide-body --out take-right
python -m scripts.check_handle_contact take-right --output take-right/carry.json
python -m scripts.check_carried_body take-right --fps 60 --output take-right/body-contact.json
```

The last command is a slower offline check of the actual prop against all skinned body and hand triangles, plus floor clearance. Run it before handing off a take. Interactive builds use the faster support, finger, rigid mount and clearance checks. A sampled pass can miss contact between two samples.

The text reader accepts ordered walk, turn, strike, jump and wait clauses with optional grip and release. It rejects an unknown clause as a whole. In Forge, name each action, provide seconds, and set step counts explicitly for turns. The body sequence may contain 1 to 16 actions with up to 20 seconds total. There must be at least 0.25 seconds per step, with at most 20° per transfer after the first. One turn may span up to 180°. Use `track ID body|weapon CHANNEL UNIT t value ...` after a phase and `beat` on a strike for finer control. Keep `perform 1` in the handling file for ballistic jumps. Pass `--handling` to supply a custom grip. Edit the score and recompile into a fresh directory.

For an optional model draft, `python -m text2model_forge program perform request.txt --check --propose` sends text to the configured loopback planner. The command returns a draft or a validation error. It cannot build, select files or approve an animation. Compare the proposed actions, timing and constraints with the request before using the score. A valid draft can still misunderstand intent. The browser and ordinary CLI path work without a language model.

Each take records `request.txt`, `performance.forge`, `handling.forge`, `program.json` and `handling.json`. Inspect `performance.route.prior` for training provenance and per-phase timing, `route.actions` for contact decisions, and `performance.constraints` for the measured values. The portable path currently requires one skinned humanoid with one verified rigid prop and a fitted hand. The joint inspector, drake route, flight, cloth and hinge solvers have separate entry points.

### Bind one performance to different tools and clothing

[Reproduction files](../examples/asset-language/performance/equipped) include the literal request, expanded performance and two declarations. Sentinel uses a right-hand axe and red cape. Wayfarer uses a left-hand mace. The examples reuse the original Z-Image construction, generated Qwen back and side views, MediaPipe landmarks and unrigged TRELLIS.2 body for each person. The rig, skin, surface transfer, grip, separate equipment, garment, action and engine import are recomputed. The two files under `pending` are unbuilt character proposals.

Install the handling extra with `python -m pip install -e ".[handling]"` before running the examples. The recorded 21 December 2026 delivery used one 9.2-second body score in both 13.55-second takes. Unity 6 imported 1,627 samples per actor. Peak free wrist bend fell from 38.08° to 2.17° on Sentinel and from 29.96° to 2.19° on Wayfarer. The axe impact edge error was below 0.01°. The cape had no intersections in 815 sampled poses and its peak edge stretch was 14.2%. The live editor also compiled and imported a wind edit. The actual imported models, media and verification reports stay in the run output directories. These development measurements cover the saved pair. Fresh character reconstruction and visual release review are still pending.

The local planner can be run without an existing server. Supply a GGUF file and a local llama.cpp executable. The worker binds to loopback with a temporary key, disables GPU offload and closes after returning a draft.

```powershell
$case = 'examples/asset-language/performance/equipped'
$proposal = python -m text2model_forge program perform "$case/request.txt" --check --propose --cpu-gguf $weights --llama-server $server | ConvertFrom-Json
if ($LASTEXITCODE -or $proposal.request_check -ne 'matched') { throw 'Review the exact wording and draft' }
$proposal.score
```

Qwen3 4B Instruct 2507 Q4_K_M reproduced the saved score in 23.5 s on CPU in one replay. The 0.6B motion proposals failed. The parser checks ordered actions and explicit quantities where it can recover them from the request. A changed turn duration from 2.4 to 2.0 s failed after a retry. `needs_review` means the full instruction could not be verified. Compare the score to the request before authorizing a build. The model has no right to approve a take.

For a replay from the local duet input tree, point `$inputs` at the directory containing the actor folders. Use a fresh `$run` and a shell with the project and motion dependencies. The same script accepts any matching saved input layout.

```powershell
$id = 'sentinel'
$actor = "$case/$id.forge"
$body = "$inputs/$id"
$score = "$case/performance.forge"
python -m text2model_forge program perform $score --check --actor $actor
if ($LASTEXITCODE) { throw 'Invalid score or incompatible equipment' }
python -m text2model_forge program perform $actor --prepare "$run-bind.forge"
if ($LASTEXITCODE) { throw 'Check the actor declaration and destination' }
python -m text2model_forge program build-reference "$run-bind.forge" --source "$body/body.glb" --image "$body/construction.png" --landmarks "$body/pose/landmarks.json" --back-image "$body/views/back/view.png" --right-image "$body/views/right/view.png" --fit-views generated --refine both --face-detail --blend-seams --fit-fingers --weights volume-layers --auto-strain --out "$run-body"
if ($LASTEXITCODE) { throw 'Inspect the fit and deformation evidence' }
python -m text2model_forge program perform $score --actor $actor --build "$run-body" --out "$run-take"
if ($LASTEXITCODE -or !(Test-Path "$run-take/asset.glb")) { throw 'Read handling.json and preserve the last good take' }
python -m scripts.check_handle_contact "$run-take" --output "$run-take/carry.json"
if ($LASTEXITCODE) { throw 'Failed wrist or finger contact' }
python -m scripts.check_carried_body "$run-take" --fps 60 --output "$run-take/body-contact.json"
if ($LASTEXITCODE) { throw 'Failed held tool clearance' }
```

For batch Unity replay, add an `actor` field to every row in the [handling pair](../examples/asset-language/handling/Build-HandlingPair.ps1) input manifest. Supply the relative path to the actor declaration alongside `id`, `label`, `front`, `profile`, `back`, `source` and `landmarks`. Pass `-Performance` and omit `-Cast` and `-Motion`. The script verifies IDs and attachments before binding, calls the CPU Blender review, imports the resulting GLBs in Unity and produces `studio.json`. Launch `python -m scripts.handling_studio PATH/TO/studio.json --editor PATH/TO/Unity.exe --workspace FRESH_EDIT_FOLDER`. The live editor reopens the actor declaration by hash. A new hand, weapon or body requires a new binding. A wind, timing or cape paint change reuses the binding and solves the garment on the new clock.

#### Physical quantities and their scope

A performance can refer to `body`, `weapon` and `cape` even when the actor gives those parts different IDs. The neutral binding owns the body and one handheld tool. A cape is a cloth part attached to that body at `chest` with an RGB hex paint. Body motion, release physics and garment contact use the delivered handling timeline. The shoulder pins move in the chest frame. Wind is a local acceleration in m/s². Timed edits with a cape require another simulation.

| Quantity | Meaning and verification |
| --- | --- |
| Tool load | Use the same convex pieces and uniform density for the canonical load estimate and the mesh-derived release. For a shaft of reference length L, the effective mass is m + (Ixx + Izz)/(2 L²) about the grip. Carry excursion scales by min(1, √(reference load / tool load)). This is a game proxy. A real steel head and wooden handle have different densities. |
| `edge.max` in deg | For shaft unit vector a and wrist rotation R, compute v = (I − aaᵀ) Rᵀ d(tip − root)/dt. Each named impact contributes a normalized row. The leading right singular vector gives one fixed double-edge direction in the wrist frame. Choose its sign closest to the existing mount. Measure the largest arccos of the absolute dot product at impact. This optimizes mean squared alignment across cuts. A conflicting set can fail the maximum. A mace has no cutting edge. |
| `wrist.free` in deg | Infer the open palm direction from unique skin points. Apply the shortest swing to the forearm in local bind coordinates, retain authored rotation deltas and project to joint limits. Measure the peak angle between these two axes on the exported body interval. This quantity excludes finger curl. |
| `cloth.stretch` in pct | Bound peak edge stretch of the decoded garment. Separately verify collar movement, reconstruction error, floor clearance, and sampled intersections with body, tool, rack and other fabric triangles. A missing cape cannot satisfy a garment requirement. |
| `sole.height` in mm | Maximum planted sole height error relative to the floor clearance. Lateral slip and elevation are separate limits. |

For an equipped axe actor, insert `require edge.max 2 deg`, `require wrist.free 12 deg`, `require cloth.stretch 19 pct` and `require sole.height 3 mm` before `grip`. To add a gust, put `track forward cape cloth.back m/s2 0 0 .5 2 1 0` after the walk named `forward`. Unsupported requirements fail during binding. Missing measurements fail delivery. The common example omits the equipment-specific requirements so the exact same file also works on the mace.

#### Relationship to other motion systems

| Existing work | Overlap and practical difference |
| --- | --- |
| [Behavior Markup Language](https://projects.cs.ru.is/attachments/download/843/bml-standard-1.pdf) and [ProgMoGen](https://openaccess.thecvf.com/content/CVPR2024/papers/Liu_Programmable_Motion_Generation_for_Open-Set_Motion_Control_Tasks_CVPR_2024_paper.pdf) | Named synchronization events and programmable motion constraints have precedents. ProgMoGen optimizes a generative model using constraint programs. Forge compiles a bounded score against a concrete rig and measures the delivered geometry. |
| [Kimodo](https://research.nvidia.com/labs/sil/projects/kimodo/docs/key_concepts/model.html) and [CHOIS](https://arxiv.org/abs/2312.03913) | Learned motion with kinematic constraints and joint human-object generation are relevant sources of candidate trajectories. A comparison should hold the scene, score, evaluator and cameras fixed. Neither system was benchmarked in this run. |
| [ArtiMo](https://arxiv.org/abs/2608.20699) and [ArtLang](https://arxiv.org/abs/2608.15419) | These projects address agent-driven animation or language grounding for articulated objects. Forge still needs a shared capability description for arbitrary hinges, limbs and contact roles. |
| [Meshy Animate](https://docs.meshy.ai/en/webapp/guides/animate) and [Unreal Full-Body IK](https://dev.epicgames.com/documentation/unreal-engine/control-rig-full-body-ik-in-unreal-engine) | Text to humanoid animation is available commercially. Engine solvers already support full-body goals. Forge's useful property here is access to the local declaration, score, measured grip, simulated garment, export hashes and replay errors in one editable run. |

The comparison establishes overlapping methods. It gives no evidence of novelty, a visual lead, or generalization beyond the tested actors.

### Walk and turn with the whole body

Start the [local pair](#replay-the-local-pair) and choose **Walk & turn**. Start with `Walk, turn left, then walk again.` Select a different body, leave the text unchanged and choose **Build motion**. For people, **Carry the fitted weapon** reuses the measured hand and rigid mount. Clear it for the free-arm solve. The page serves an orbitable, downloadable GLB. The Unity player on the main page shows the longer handling sequence. The two previews use separate clips.

The same directions can be compiled offline. Use a new output path for each run. Here `replay/ember-body` is one complete reference build.

```powershell
$routes = "examples/asset-language/locomotion"
$words = "Walk forward 6 steps in 2.4 seconds, turn left 90 degrees in 8 steps over 3.2 seconds, then walk 6 steps in 2.4 seconds."
python -m text2model_forge program draft "$words" --route "$routes/person.forge" --out walk.json
python -m text2model_forge program preview walk.json --body replay/ember-body --carry --out pilot.glb
python -m text2model_forge program preview walk.json --body replay/tide-body --carry --out fighter.glb
python -m text2model_forge program draft "$words" --route "$routes/dragon.forge" --out drake.json
python -m text2model_forge program preview drake.json --flight --out drake.glb
python -m text2model_forge program ask walk.json "turn right 60 degrees in turn2" --out change.json
python -m text2model_forge program edit walk.json change.json --out right.json
python -m text2model_forge program preview right.json --body replay/ember-body --out free.glb
```

The scope of `draft --route` is a new ground sequence for a body template. Exact directions work without a model. With incomplete or more varied wording the CLI can ask the configured loopback model for ordered segments containing action, count, duration and angle. Unsupported instructions must return an unresolved reason. The browser takes exact instructions or these three Forge lines. It has no generation endpoint.

```text
walk enter body 2.4 steps 6 stride 0.54 lift 0.09 swing 18
turn pivot body 3.2 90 steps 8 lift 0.08 swing 12
walk exit body 2.4 steps 6 stride 0.54 lift 0.09 swing 18
```

The first three arguments name the phase, root skin and duration in seconds. A turn adds a signed angle in degrees and sets stride to zero. A moving arc uses `walk enter body 3 steps 8 turn -60`. To coordinate an existing reference walk, add `gait approach steps 5 stride 0.63 swing 19 lift 0.092` after its phase. Declare a gait on every walk in that score. Legacy phases without any gait retain the original donor walk. Use `set swing in approach to 14` or `set lead in approach to left` for a scoped edit. Rebuild from the saved skin after a gait edit.

| Field | Meaning and bounds |
| --- | --- |
| `steps` | Load transfers, 3–32 and at most four per second. The drake requires an even count of at least four. |
| `stride`, `lift` | Fractions of reach. Stride is 0–0.78 and peak lift is 0.04–0.18. A stationary pivot requires a nonzero heading change. |
| `turn` | Signed heading change within ±180°. Left is positive. Allow at most 20° per transfer after the first. For a new pivot without a count, Forge chooses an even count that satisfies the limit. For example, `turn pivot body 3 90` uses six transfers. An explicit count or duration that is infeasible fails validation. |
| `swing` | 0–36°. Free upper-arm amplitude around the resting posture. Scales neck and tail motion on the drake. |
| `lead` | `left`, `right` or `auto`. Automatic selection accounts for the occupied side and step parity. |

#### Motion contract and checks

For phase fraction `u` and count `N`, use the same clock `k = N u` for every chain. Ramp the speed through the first and last steps. The integrated path length is `(N−1) × stride × reach`. The heading follows this clock through straight, circular and in-place travel. World yaw lives above the root joint so steering consumes no anatomical twist. During stance each foot keeps its world anchor. Over the unloaded fraction `v` the solver interpolates anchors by `10v³−15v⁴+6v⁵` and raises the foot by `16v²(1−v)² × lift × reach`. The vertical motion starts before substantial horizontal travel.

On a biped, the enveloped cosine of `πk` drives reciprocal arm motion and opposing pelvis and chest yaw. Its quadrature controls load shift. The solve measures rest splay, bends the elbow about its hinge and stabilizes the head. A held hand follows a smaller path solved against the measured wrist, preserving the rigid grip. The dragon uses staggered rear and front contacts, folded wings, a head lead and a trailing tail. The two families share intent and contact math. New body plans still require explicit limb roles, joint limits and a validated solver.

#### Preserve the tool path while moving the elbow

For a coordinated score, first solve the grip and aim. Let `S, E, W` be the shoulder, elbow and wrist positions. For any rotation `R` around the unit vector `(W−S)/‖W−S‖`, a second solution is `E′ = S + R(E−S)`. Both limb lengths, the elbow angle and the position of W stay fixed. Turn the shoulder by R and apply the inverse at the wrist, each in its local frame. This also preserves the world orientation of the hand, so the sword and fingers keep their targets. A degenerate axis leaves the pose unchanged.

The compiler chooses the angle from the measured shoulder and wrist rotations. It favors a smaller departure from neutral, penalizes changes from the scored pose, smooths over the shortest beat timescale and fades to zero at clip endpoints. It bounds the angle against both joints and the measured palm axis, reserving 0.25° below the 45° bend limit for resampling. The constraint holds at solved keys. Check interpolated transforms again in the delivered file. This solve has no knowledge of the garment surface.

For two saved reference builds, run the following comparisons on an unchanged rig and score.

```powershell
python -m text2model_forge.asset_language.arm_sections before after --phase strike
python -m text2model_forge.asset_language.arm_sections before after --phase strike --paired-motion
```

The first compares weights on exactly the same motion. The second measures the combined change in pose and binding and reports the maximum elbow and wrist differences. It requires matching phase boundaries, joint order and frame clock. Both select arm material from the original bind pose, require unchanged positions at every measured vertex, and report changes elsewhere in the body. Width error averages the absolute fractional change from rest over both transverse axes, sampled sections and selected frames. Inspect a close side view even when this number improves.

* Inspect `locomotion.json` and `walk-contacts.json` for a coordinated reference build. The first catches a frozen free arm or missing opposition on a straight stride. The second checks actual planted soles between delivery keys.
* For `preview --body`, compare `route.decoded_sole_centres` with `route`. The export check converts solved sole centers through the decoded navigation frame and compares them with planned anchors. Inspect `route.carry` for hand, angular error, body clearance, floor clearance and mount drift at keys and midpoints. The drake reports solved joint contacts. Neither measure certifies every mesh vertex.
* `--carry` requires a verified single-prop reference build with one skin, a saved fitted grip and no motion-dependent mesh corrections. It reuses the closed grasp. Opening and release belong to the handling sequence. The ground route excludes attacks, cloth, mixed flight and ground phases and independent physical tracks. Use the [armed score](../examples/asset-language/locomotion/armed.forge) for straight travel, attack and jump.
* Inspect `weapon-weights.json` for the pose and volume comparisons. With SciPy the solver compares transverse arm sections and oriented surface area. Without SciPy it records the fallback to harmonic weights. Check the actual raised sleeve at full reach. A low average error can hide a local fold.
* Use `protect body closed_torso` only on a garment intended to cover the torso. The rear detector looks for an enclosed gap through which the opposite wall is visible. A matched skin ring follows the surrounding fabric. The solver recesses the return edge under the lining and records moved vertices and changed weight support in `shell.json` under `recessed_lips`. Compare the side and back views while moving. Intentional cutouts require a different coverage declaration.
* Inspect `surface_fits` in the same file. For an anchored rear opening the compiler searches connected pieces of the surrounding texture atlas. It projects the liner onto each candidate, tests the footprint against the chart boundary and compares color at the rim with the visible garment just outside the opening. A candidate must improve both mean and 90th percentile linear RGB distance over the single-color fill, with variation consistent with the surrounding swatch. If the search lacks evidence, the report records a flat fill and a reason. Review the material in motion under side light. A low color error cannot establish continuity of a printed pattern or embroidery.

### Drive an articulated grasp

The [handling cast](../examples/asset-language/handling/duel.cast) pairs a left-handed pilot in gloves with a right-handed martial artist. The default pair replay uses [independent digit timing](../examples/asset-language/handling/digits.forge) and [the coordinated body score](../examples/asset-language/locomotion/armed.forge). The fitted wrist and grip determine the frame, scale and handedness. The solver emits editable bone channels, short skin corrections, a retracting support and a separate rigid sword in one continuous GLB. Keep [the surface-only score](../examples/asset-language/handling/draw.forge) and [version 2](../examples/asset-language/handling/power.forge) for comparison.

Version 3 adds optional per-digit windows after `exit grip` and before `open`. For example, `digit index grip 0 0.55` and `digit thumb grip 0.55 1` close the index before the thumb. Reverse their order with `digit thumb release 0 0.45` and `digit index release 0.45 1`. Window bounds are phase fractions. Unspecified digits retain the coupled path. The player compares all 15 imported joints and the five opening controls against the delivered GLB. The version 2 reference below gives the shared parameters.

```text
handling 2
links 0.45 0.32 0.23
curl deg 7 12 17 22
fan deg 4.5 1.5 -1.5 -4.5
oppose deg 113 76 27
couple 0.20 0.50
exit grip 0 2 1
open weapon 0.45
grip weapon 0.85
retract rack 0.45
perform 1
release weapon 0.80
drop weapon 1.8
```

Each line is required, in order. Time is in seconds except for the dimensionless playback rate on `perform`. This example runs for 9.95 s with the 5.6 s body clip. The rack holds the sword while the hand is open. The hand closes before the rack lowers. A two-link leg solve plants a raised boot until the first step. The hand opens again before the free fall. Altering the release gesture changes the grip, while changing the drop length changes the simulation.

| Control | Meaning |
| --- | --- |
| `links` | Three fractions of each digit's measured centerline arc length. The sum must equal 1. The four sampled points set the three rigid link vectors at bind. |
| `curl`, `fan` | Open-hand resting flexion and spread along the handle, in degrees, in index, middle, ring, little order. The closed shape comes from the fitted handle. |
| `oppose` | Thumb base direction, final direction and lateral spread in degrees in the measured grip frame. |
| `couple` | Aperture when the four fingers start extending and aperture when the opposing thumb finishes. During closure this reverses. The first value must be strictly smaller than the second. |
| `exit grip` | Desired separation vector in hand, shaft and outward coordinates. Shaft points toward the tip. The last component must be positive. Magnitude is normalized. |

The aperture `a` runs from closed (0) to open (1). For phase fraction `u`, the smooth transition is `s(u) = 10u³ − 15u⁴ + 6u⁵`. Grip uses `1 − s` and release uses `s`. For coupling parameters `b,c`, drive the fingers with `clamp((a−b)/(1−b))` and the thumb with `clamp(a/c)`. This is a compact coordinated control inspired by [hand synergies](https://www.centropiaggio.unipi.it/pisaiit-softhand).

For each link, fit the shortest rotation from the bind vector to the target direction. Compose rotations relative to the parent. Propagate fixed lengths by forward kinematics. For a vertex with blended skin transform `A x + t`, the corrective target at an aperture is `A⁻¹(x_target − t) − x_bind`. Each finger has three weighted joints under the wrist. The first ring keeps its wrist attachment. Adjacent correctives interpolate across eight intervals. Check the resulting mesh after glTF sampling, including self-contact. `hand_rig` records the joint excursions and the surface error that bone motion alone would leave.

While held, the sword transform is `T_wrist(t) T_grip`. The compiler subdivides world-space motion until it follows that frame at intervening samples. On release, the preferred world velocity is the normalized exit vector scaled by `2 sqrt(g r)`, with grip radius `r`. Candidates are ordered by angular error. The solver rejects paths through the body or fingers, then records the chosen velocity and angle error. MuJoCo simulates the rigid mesh's convex components against a horizontal floor. The body provides collision rejection on the baked trajectory. A held mount is a kinematic constraint. These checks do not establish frictional [force closure](https://modernrobotics.northwestern.edu/nu-gm-book-resource/12-2-3-force-closure/) or resistance to a blow.

#### Replay the local pair

Use the local generation instructions above with `examples/asset-language/handling/duel.cast`, the same body score, and the two compiled programs. The staged run used Z-Image Turbo seeds 137 and 42 respectively, local Qwen views and a remeshed TRELLIS.2 1024 cascade with 180,000 requested faces and a 2048 texture. Keep the original front, landmarks, matching unanimated GLB, and accepted rear and right cutouts. The CPU replay expects an input manifest next to the saved files. Replace the relative paths with the actual paths under that directory.

```json
{"actors":[
  {"id":"ember","label":"Ember","front":"ember/construction.png","profile":"ember/right.png","back":"ember/back.png","landmarks":"ember/landmarks.json","source":"ember/trellis2_candidate.glb"},
  {"id":"tide","label":"Tide","front":"tide/construction.png","profile":"tide/right.png","back":"tide/back.png","landmarks":"tide/landmarks.json","source":"tide/trellis2_candidate.glb"}
]}
```

Run from the checkout in PowerShell 7 with the local motion library, Blender and licensed Unity Editor with WebGL installed. Supply a new output folder. For a different group pass `-Cast path/to/group.cast` and supply one row per compiled actor id. For repeat motion tests add `"reuseSkin":"ember/binding"` to the corresponding row when a matching skin is available. Paths are relative to the input manifest. The builder checks the binding before reuse. A hand edit only needs the saved body directory.

```powershell
python -m pip install -e ".[handling]"
$env:PYTHONPATH = "$PWD/src;$PWD/resources/training"
$handling = "examples/asset-language/handling"
& "$handling/Build-HandlingPair.ps1" -Inputs inputs.json -Destination replay -Editor $editor -Blender $blender
python -m scripts.handling_studio replay/studio.json --editor $editor --port 8764
```

Open `http://127.0.0.1:8764/`. Select **Palm**, expand the finger table and step through the chapters. **Apply & play** previews a time change on the loaded Unity clip. Try changing `grip weapon 0.85` to `grip weapon 1.45`. **Build in Unity** compiles changed mechanics and imports them in a separate Editor project. Try `curl deg 10 14 18 24`. On failure the loaded model stays available. **Save GLB** exports a baked take. **Reset** restores the original. Omitting `--editor` keeps timing preview and GLB export available. This viewer starts from generated assets and has no GPU generation endpoint.

```powershell
python -m text2model_forge program handle "$handling/power.forge" --build replay/ember-body --out trial
python -m scripts.check_handle_contact trial --output trial/carry.json
& ./examples/asset-language/unity/Export-ForgeDesktop.ps1 -Editor $editor -Viewer replay/unity -Name ember,tide -Destination inspected
```

`--blend-seams` fits bilinear samples on matching smooth UV edges. `--weights volume-layers` identifies the lower body and forearms by surface connectivity, assigns loose islands to a branch, and fits a shared cubic B-spline weight field across thin sheets before limiting the number of influences. A descending A-pose with actual air gaps is required. `--auto-strain` screens the original animation before solving any corrective shapes. A failed correction or failed deformation screen stops the build. Inspect the static comparison, the dense body replay, the handled GLB and Unity separately. Hash checks tie a take to the original build, score and Unity bundle.

Current coverage is a single fitted cylindrical grip, a supported start and one terminal drop. The free hand stays relaxed. The renderer can still reveal overlapping inner clothing inherited from reconstruction. Record local intersections and wrist gaps separately. A clean wrist check says nothing about the entire sleeve.

### Reject early and reuse the binding

Run from the source checkout. The pose adapter needs an environment with MediaPipe, NumPy, Pillow and local pose and face task files. Set `$posePython`, `$poseModel` and `$faceModel` accordingly. Full motion builds use the repository's motion package and local clip library. SciPy is optional for sparse weight smoothing.

```powershell
$env:PYTHONPATH = "$PWD/src;$PWD/resources/training"
python -m text2model_forge program inspect-reference --studio-run $run --out screen
if ($LASTEXITCODE -ne 0) { throw "See screen/review.json and comparison.png" }
$image = (Get-Content screen/review.json -Raw | ConvertFrom-Json).provenance.image_path
& $posePython resources/adapters/pose_landmarks.py $image --pose-model $poseModel --face-model $faceModel --out landmarks.json
python -m text2model_forge program build-reference mage.forge --studio-run $run --landmarks landmarks.json --stop-after skin --out binding
if ($LASTEXITCODE -ne 0) { throw "Inspect binding/checkpoint.json" }
python -m text2model_forge program build-reference mage.forge --studio-run $run --landmarks landmarks.json --reuse-skin binding --out trial
if ($LASTEXITCODE -ne 0) { throw "Inspect trial/checkpoint.json" }
python -m text2model_forge program review-build trial --blender $blender --out playback
```

Use `--stop-after fit`, `skin` or `motion` to isolate a failure. `--reuse-skin` rechecks surface, rig, method, requested iterations and skin hashes. Change the program's action or prop and use another output folder. A changed rest surface, pose fit or bind recipe needs a fresh binding. Each checkpoint records cumulative wall seconds. Exit 1 means a measured blocker, exit 2 means an invalid request or execution failure. Exit 0 still requires visual review.

`inspect-reference` renders actual GLB base colors on CPU at up to 640 pixels. Review the face, hand silhouettes and back in `comparison.png`. Add `--landmarks` for registered facial crops. `--projected` compares a previous static Y-up painted export. `--back-image` compares a distinct, registered rear image. Without it the back remains inferred. Native PBR defaults to +Z front and +Y up. Other axes must be supplied explicitly, for example `--front-axis=-z`. The native path retains texture, UV, normal and metallic/roughness data.

Optional `--refine front`, `back` or `both` on inspection or build applies a bounded color and local detail adjustment on a single-material +Z-front native mesh. Use the same option when binding and reusing. Rear repair needs a separate rear observation. Reject overlapping texels, grazing angles and occluded points. Verify the rendered opposite view stays unchanged and registered color error falls. Compare the variant to the original, especially around eyes and across seams. A lower error cannot prove identity. The input stays untouched.

For cheap geometry experiments use [the TripoSR adapter](../resources/adapters/triposr_cpu.py) with its pinned source, CPU dependencies and `triposr_cpu_compat.patch`. The adapter converts display values to linear float glTF colors. Use `program project-reference` on vertex-color drafts only for inspection. A front-only projection cannot repair the back. The character builder rejects these drafts before pose fitting, UV unwrapping or animation.

An example of the program that controls the resulting build follows. It uses the normalized humanoid `hand_r` and `chest` IDs. The cape color is explicit. The body paint comes from the reference image. A new action or different part behavior must be supported by the typed worker and assembly executor.

```text
asset 1 arcane_mage "A realistic gray-haired mage in slate robes with cape and staff"
part body skin - - "slate embroidered mage robes" reference
protect body left_eye
protect body right_eye
part cape cloth body chest "long shoulder-pinned pleated cape" #781f37
part weapon rigid_held body hand_r staff "dark wood brass and turquoise"
phase crossing walk body 2 1 "Walk forward"
phase leap jump body 1.6 1 "Jump"
```

The default binder uses `volume-taper`, surface weight smoothing, distal anchors and observed walk planting. Set `--skin-smoothing-iterations` from 1 to 512. `--no-plant-walk` and `--no-cape-surface-collision` are ablations. Held props require at least three distinct distal branches and a bounded static curl. The solver measures contact around the actual handle and samples the prop against the posed body. A fused hand needs a different mesh. The skin checkpoint stays open-handed for future edits.

A complete build writes the continuous `asset.glb`, callable `actions.glb` and `in-place.glb`, plus stage receipts. Supply `--workspace $workspace --id mage` together for an editable preview. In `build-reference`, an optional `reference` hash pins the original reconstruction. Direct motion transfer pins the supplied skin. Each deformation report covers every motion key and lists each phase's worst frame. The build stops if the 99th percentile of absolute edge length change exceeds 45% in any frame.

### Edit a physical track

A track changes a quantity such as the pitch of the blade during a particular phase. In [plate-tracks.forge](../examples/asset-language/armour/plate-tracks.forge) the knight starts with the visor raised, carries the sword low and transfers weight onto the lead foot. The shape of the sword, the grip, the motion of the feet and the jump can change independently.

```text
track PHASE PART CHANNEL UNIT FRACTION VALUE FRACTION VALUE ...
track approach weapon aim.pitch deg 0 0 0.2 -6 0.8 -6 1 0
track strike body drive.forward leg 0 0 0.30 -0.05 0.56 0.09 0.72 0.06 1 0
track leap body jump.height height 0 0.14 1 0.14
```

The first line gives the grammar and the next three come from the example. From 20% to 80% of the walk the blade pitches down 6° relative to its underlying pose. During the swing the pelvis moves back 5% of a leg length, then forward 9%. For an actor who stands 1.8 m tall, the requested rise is 25.2 cm above takeoff and the time in the air follows from gravity.

| What to edit | Channels | Where to run |
| --- | --- | --- |
| Grip position and blade orientation | `grip.out`, `grip.forward`, `grip.up` in arm lengths and `aim.pitch`, `aim.yaw` in degrees | `build-reference` with `motion PART auto` |
| Shoulders, stance and free arm | `body.turn`, `body.lean`, `guard.flex`, `guard.retract` in degrees and `body.drop`, `stance.stagger`, `drive.side`, `drive.forward` in leg lengths | Same measured humanoid. Negative stagger leads with the opposite foot. |
| Head and jump | `head.pitch`, `head.yaw` in degrees and `jump.height`, `jump.tuck` in actor heights | `build-reference` with or without a weapon |
| Cape acceleration | `cloth.back`, `cloth.left` in m/s², spelled `m/s2` | [Mage](../examples/asset-language/controls/wind-mage.forge) with a separate pinned cape |
| Winged flight | `flight.speed` in m/s, `flight.altitude` in m, `flight.bank` in degrees and `wing.flap` in Hz | [Dragon](../examples/asset-language/flight/dragon-turn.forge) with `preview --flight` |
| Lid and attached latch | `hinge.angle` in degrees | [Case](../examples/asset-language/controls/hinged-case.forge) with `preview` |

Use `program schema` for bounds and `program curves` for the choices on a specific asset. Each track has 2 to 64 keys, begins at 0 and ends at 1. Adjacent keys must be at least one 60 Hz frame apart in playback time. A constant control such as jump height repeats its value. A matching control continues through the next phase at the same value, or returns to zero at a missing neighbor. When a wait follows a hinge motion, the lid stays at the last angle until the next action.

```powershell
$p = "examples/asset-language/armour/plate-tracks.forge"
python -m text2model_forge program curves $p --samples 17
python -m text2model_forge program build-reference $p --studio-run $run --landmarks landmarks.json --refine front --reuse-skin binding --out measured
python -m text2model_forge program score-motion $p --rehearse measured --sweep strike aim.pitch 0.73,0.82 -7 0 3 7
python -m text2model_forge program score-motion $p --against measured/asset.glb
python -m text2model_forge program review-build measured --blender $blender --dense --out inspected

$f = "examples/asset-language/flight/dragon-turn.forge"
python -m text2model_forge program curves $f --total cruise body flight.speed 20 --emit twenty.forge
python -m text2model_forge program preview twenty.forge --flight --out twenty.glb
python -m text2model_forge program preview examples/asset-language/controls/hinged-case.forge --out case.glb
```

Use fresh output paths and the local inputs from the [four-action test](#repeat-the-armed-humanoid-test). If the character has no saved skin, omit `--reuse-skin binding` for the first build.

Flight speed and flap frequency use authored seconds, so changing the playback rate preserves the distance traveled in cruise and the number of wing cycles. In the 20 m example the command integrates the speed during cruise, excluding launch, landing and ground travel. If meeting the requested distance would push any key beyond its speed range, Forge rejects the edit.

For a local model, try `program ask $p "Raise the jump in leap to 16 percent of body height" --out leap.json`. After checking the selected phase, part and height, apply the proposal with `program edit $p leap.json --out changed.json`. An exact edit file begins with `from REVISION` followed by a complete track line. Use `untrack leap body jump.height` to restore the inferred height. Rebuild from the saved skin after a support, head, timing or cloth change. A bound GLB only admits paint edits while it carries physical tracks.

The sweep tries 1 to 32 allowed values at the listed interior fractions of an existing grip or aim track. It keeps the original if no valid candidate scores better. Its score measures how closely the arm follows each candidate's own target. Only offer alternatives that still express the intended gesture. Inspect `tuning.trials` for errors and `tuning.patch` for the replayable change. The arm rehearsal omits cloth, collision, strain and leg support. Rebuild and inspect the chosen result. `--emit` expands weapon defaults into explicit beats, which can change the source revision. Keep the original and its patch when revision identity matters.

### Edit a sword swing

Use [plate-vector.forge](../examples/asset-language/armour/plate-vector.forge) for a measured humanoid with a separate weapon. The original [plate-sequence.forge](../examples/asset-language/armour/plate-sequence.forge) reproduces the previous arm motion on the same body. The new file adds one motion declaration and a series of poses (beats). Each beat places the grip and points the blade at a particular time.

```text
motion weapon auto
beat strike load 0.29 grip 0.93 0.37 0.18 aim 0.30 -0.36 0.91 turn -22 sink 0.05 lean 4
beat strike cut 0.51 grip 0.29 1.17 -0.15 aim 0.12 0.86 0.49 turn 18 sink 0.10 lean 13
beat strike follow 0.65 grip -0.14 0.87 -0.66 aim -0.90 0.41 -0.04 turn 29 sink 0.105 lean 14
```

At 51% of the strike the grip is 1.17 arm lengths forward of the chest. The positive first coordinate puts it on the weapon side. At 65% the hand has crossed the body. The sword remains rigid in the hand as the elbow extends.

| Field | Meaning |
| --- | --- |
| `motion PART auto` | Select the profile from the declared shape. Sword and flamberge share a cut. Mace and staff have separate defaults. Forge needs a rigid part on `hand_l` or `hand_r`. It cannot identify a weapon fused to the character. |
| `beat PHASE NAME T` | Override a named pose or insert a new one in time order. Time runs from 0 to 1 within this phase. A phase lasts `seconds / rate`. Adjacent phases must agree where they meet. |
| `grip OUT FORWARD UP` | Position from the chest in arm lengths (shoulder to elbow plus elbow to wrist). Positive OUT changes sides with the weapon hand. |
| `aim OUT FORWARD UP` | Direction from handle to tip. Components range from -1 to 1. Forge normalizes the vector. A negative UP lowers the point. |
| `turn` and `lean` | Torso rotation and forward lean in degrees. A positive turn drives the weapon shoulder forward. |
| `sink` | Requested drop in leg lengths. Floor contact and leg reach constrain the result. |

The declaration alone supplies defaults. Use `--emit` to write all of them into a new editable source. To try a different weapon profile, start with the declaration and the new shape. Explicit beats take precedence over the defaults.

```powershell
$p = "examples/asset-language/armour/plate-vector.forge"
python -m text2model_forge program score-motion $p
python -m text2model_forge program build-reference $p --studio-run $run --landmarks landmarks.json --refine front --reuse-skin binding --out scored
python -m text2model_forge program score-motion $p --against scored/asset.glb
python -m text2model_forge program score-motion $p --rehearse scored --fit-pitch strike cut 40 --emit higher.forge
python -m text2model_forge program build-reference higher.forge --studio-run $run --landmarks landmarks.json --refine front --reuse-skin scored --out higher
python -m text2model_forge program score-motion higher.forge --against higher/asset.glb
```

Use the same local inputs as the [four-action test](#repeat-the-armed-humanoid-test) and omit `--reuse-skin binding` if the character has no previous binding. `--rehearse` takes a completed scored build and accepts beat edits and upper-body curves for the same actor and clock. It solves the arm on the CPU, without generating an image, reconstructing a body or rendering frames. `--fit-pitch` varies only `aim.up` at the selected interior beat and returns the trials with a revision-bound patch. The fit must meet the path limits and approach the requested elevation within one degree.

A local model can also propose an edit using `program ask $p "Lower the tip at the cut in strike" --out edit.json`. Inspect the patch, then run `program edit $p edit.json --out changed.json` and `program score-motion changed.json --rehearse scored`. After a pose or weapon change, rebuild from the original skin and recheck support, clearance, deformation and engine import.

`score-preview.json` records the early arm check. `weapon-path.json` records the requested poses and the measured grip, direction, tip and speed on the exported clock. Inspect `reasons` and `worst` if the comparison fails with exit code 1. The [solver and measurements](design/editable-assets.md#weapon-path-and-grip) explain which defects still need inspection.

To inspect a single scored build, run `python -m scripts.inspect_motion_tracks scored scored-frames motion.html --ffmpeg $ffmpeg` after capturing the frames. Open the resulting file locally and select an action. Step through the motion or click a point on the graph to see the source line, the requested grip and blade vectors and the nearest measured GLB sample. For the physical track example, substitute the `measured` folder and its corresponding frame directory.

#### Compare two exported performances

Render the previous build in `trial` and the scored build in `scored` with the same camera. The overlay projects the tip of the rigid weapon from Blender into each frame. It reads the beat names from the scored build and checks both asset hashes, camera scales and action schedules.

```powershell
foreach ($folder in "trial", "scored") {
    & $blender -b --factory-startup -t 4 --python-exit-code 12 -P scripts/check_reference_playback.py -- "$folder/asset.glb" --clip plate_knight --duration 5.6 --sample-fps 25 --prop weapon --socket hand_r --render-frames 140 --view oblique --movie --lock-camera --camera-height 1.085 --camera-scale 3.35 --out "$folder-frames"
    if ($LASTEXITCODE -ne 0) { throw "Playback failed for $folder" }
}
python -m scripts.compare_weapon_paths trial-frames scored-frames trial scored comparison.mp4 --ffmpeg $ffmpeg --view oblique
python -m scripts.compare_weapon_paths trial-frames scored-frames trial scored cut.mp4 --ffmpeg $ffmpeg --phase strike --slow 2
```

### Repeat the armed humanoid test

Use the [plate sequence](../examples/asset-language/armour/plate-sequence.forge) with the matching empty-hand construction image, local D2 result and pose receipt. Supply fresh output paths. The first command also works without `--reuse-skin binding`. Add the same `--refine front` flag when creating that binding. The second and third commands are independent of each other.

```powershell
$program = "examples/asset-language/armour/plate-sequence.forge"
python -m text2model_forge program build-reference $program --studio-run $run --landmarks landmarks.json --refine front --reuse-skin binding --review-blender $blender --out trial
if ($LASTEXITCODE -ne 0) { throw "Inspect trial/checkpoint.json and trial/playback/review.json" }
python -m text2model_forge program review-build trial --dense --blender $blender --out verified
if ($LASTEXITCODE -ne 0) { throw "Inspect verified/review.json" }
& ./examples/asset-language/unity/Test-ForgeActions.ps1 -Build trial -Destination engines -Editor $editor
```

The first command checks the imported GLB on CPU at 16 Hz plus action boundaries, contact endpoints, peak strain times and full weapon reach. Inspect `trial/playback/review.png` before the dense run. Look at front, side and back, the grip, windup, peak tip speed, full reach, recovery, takeoff, apex and landing. The dense command repeats the import at 240 Hz. Compare the GLB hash in `verified/review.json` with `engines/imports.json`. The Windows test script runs the licensed Unity Editor on two fresh projects. Each uses one body to play the ordered actions. Neither test grants visual or release approval.

`protect body closed_helmet` requests a curved band over small enclosed openings in the rear head surface. `protect body closed_torso` requests a side plate over an enclosed lateral opening in the breastplate. Use these only for closed armor. They add fitted surfaces after the original skin checkpoint, sample the adjacent material and record their extent in `shell.json`. Check the repaired geometry under motion. The surface behind it is inferred. Inspect exposed limbs, fine edges and any intentional vents separately. Cloth needs its own collision playback check even with `--dense`.

For edits, change the program and repeat with the same binding and a new output folder. Keep the approved source immutable. A new action does not require another image or reconstruction.

To make a portable review for this 5.6 s example, use the following commands after the dense and Unity checks. The report packages the local movie, event stills and construction comparison in one HTML file. Use a fresh frames folder. The report checks the build, review, render and engine receipts against the same asset hash. The data is for inspection, without any release decision.

```powershell
& $blender -b --factory-startup -t 4 --python-exit-code 12 -P scripts/check_reference_playback.py -- trial/asset.glb --clip plate_knight --duration 5.6 --sample-fps 25 --prop weapon --socket hand_r --render-frames 140 --view oblique --movie --out frames
if ($LASTEXITCODE -ne 0) { throw "Inspect the Blender render log" }
python -m scripts.playback_report trial verified frames engines review.html --ffmpeg $ffmpeg
```

The bound project supports multiple material and motion bindings, and can be imported from an existing GLB using `program project import-auto`. An explicit `Region` binding selects UV triangles and names protected regions; it is appropriate only when the UV correspondence and overlap checks are satisfied. Named plain materials can be changed without repainting the rest of the surface. A texture region edit clones the image and material and checks protected texels. Use `show` to inspect the selected program, bindings and generation before applying a change.

```powershell
python -m text2model_forge program project --workspace $workspace --id mage show
python -m text2model_forge program project --workspace $workspace --id mage ask "make cape blue and replace staff with mace and rate crossing 0.75" --generation 0
python -m text2model_forge program project --workspace $workspace --id mage export --generation 1 --out edited.glb
python -m text2model_forge program project --workspace $workspace --id mage undo --generation 1
python -m text2model_forge program project --workspace $workspace --id mage redo --generation 2
```

For a prepared rigid prop, `program attach` mounts a static donor at the program socket, with an optional measured offset and an upright-phase adjustment based on the rig and motion. `program project replace` takes a patch, donor GLB, donor program and part ID, and checks that the donor's grip frame matches the receiving asset. For separately mounted held equipment with a measured body, an ordinary `shape` edit or direct text request can construct a staff, mace, sword or flamberge in the existing socket frame. The scope check preserves unrelated skin and animation bytes. `program correct-strain` and `build-reference --correct-strain` optionally append bounded body morph corrections for the authored performance. Run this on the animated skin before adding cloth. `program bake-cape --surface-collision` projects an actual triangle-surface clearance constraint, resimulates against the moving body if necessary and checks the result against a stretch limit. Inspect `accepted_for_preview` in both receipts and independently sample the exported GLB at 240 Hz. A timing edit can retime the baked morphs and joints. A physically validated edited cape requires a new simulation at the changed motion speed.

```powershell
python -m text2model_forge program correct-strain program.json --source attached.glb --rig rig.json --motion motion.npz --out corrected-body.glb
python -m text2model_forge program bake-cape program.json --source corrected-body.glb --rig rig.json --motion motion.npz --part cape --surface-collision --out corrected-asset.glb
```

The correction morphs are specific to the authored skin, motion and clock. Independent `scripts/check_reference_playback.py --sample-fps 240 --cloth-collision` measures actual surface overlap, strain, floor and contact. See [the generalization results](design/editable-assets.md#character-generalization) for scope and remaining work.

The local vision repair command receives a supplied render and an explicit color goal, and only commits an improving bound material edit. Supply a render of the selected revision. The receipt records both the render and asset digests; automatic rendering and binding those two digests is a remaining integration task. The `--endpoint` must be loopback when provided.

```powershell
python -m text2model_forge program project --workspace $workspace --id mage repair-color cape '#244dc2' --render mage-render.png --endpoint http://127.0.0.1:11434 --model qwen3.5:9b --generation 3
```

For Unity, stage each of the action packages with `examples/asset-language/unity/Stage-ForgeActions.ps1`. Run `ForgeActions.Import` as described in the [engine playback design](design/editable-assets.md#engine-playback). The generated scene provides an action selector and an authored ordered sequence on a single body, including root-motion or controller-supplied travel. The importer verifies duration, bones, actual skin movement, rigid socket transform, cloth morph movement, root displacement and the phase boundary. Keep the independent Blender 120 Hz surface check alongside the native report. An active Editor licence and its pinned glTFast package are required.

## One score on several actors

The [cast](../examples/asset-language/transfer/duet.cast) is a short program for compiling and checking a movement on more than one character. The score supplies the phases, timing, rates, weapon beats and physical tracks. Each actor file supplies the body, equipment, sockets and materials. Use a separate file for each of the three.

```text
cast 1
perform wayfarer
perform sentinel
limit all grip.rms 0.05 arm
limit all blade.rms 3 deg
limit all mount.drift 1 mm
limit all sole.slip 3 mm
limit sentinel cloth.strain 15 percent
```

`perform x` reads `x.forge` beside the cast. The asset ID must be `x`. Give it a single skin, one rigid weapon on either hand and at most one chest cape. Omit the phases. The actor and score must agree on the weapon profile. Changing the actor's socket changes the striking arm, the guarding arm and the stance. A cape without a track responds to the simulated motion. A score that addresses a missing garment fails.

In `limit WHO METRIC MAX UNIT`, WHO is an earlier actor or `all`. Every applicable limit must pass. All values are upper bounds. A missing measurement fails. The physical checks in the builder, Blender and Unity still apply if a cast specifies a more generous bound.

| Metric | Quantity |
| --- | --- |
| `grip.rms` | Root mean square distance from the scored grip path divided by shoulder-to-elbow plus elbow-to-wrist length |
| `blade.rms` | Root mean square angular error of the shaft in degrees |
| `mount.drift` | Largest change of the weapon position relative to its socket during Blender replay, in mm |
| `sole.slip` | Largest planted-foot displacement in either Unity delivery or Blender, in mm |
| `cloth.strain` | Worst absolute change of an edge length as a percentage of its rest length, including compression inside a morph interval |

### Coordinate system

Measure the shoulder midpoint S, pelvis P and arm length L at bind. Set C = S − 0.10(S − P) using the anatomical profile in `base.toml`. Carry C in the chest's local frame during animation. In Forge coordinates, +X points to the character's left, −Y points forward and +Z points up. For left and right hands use h = +1 and h = −1 respectively. Let D = diag(h, −1, 1).

At time t the grip target is C(t) + L D g(t) and the blade direction is D a(t). The solver fits a ball shoulder, hinged elbow and ball wrist. The blade tip follows the rigid grip plus the measured distance along the shaft. The verifier reads the actual transforms in the exported GLB, subtracts C(t), divides translation by L and applies D again. This gives the observed grip and direction in the units of the original score. The measurements distinguish a sword that stays attached from a sword that follows the intended path.

The source retains the donor's exact words. Only `bound-program.json` resolves an explicit hand in a swing instruction to the actual socket. Use that file for the action compiler and for an agent explaining which arm acts. The SHA-256 movement fingerprint covers role-relative phases, expanded beats, authored keys and sampled values, including midpoints. It identifies the movement prescription. Each output file has its own hash.

### Run the transfer

Use the source checkout with the local motion library, Blender and the configured Unity editor. Supply one unanimated GLB per actor in `$inputs`. Each input must have one skin, named humanoid joints in the original palms-down T pose, metres, Y up, +Z forward, identity mesh transforms and up to four weights per vertex. The review renderer needs opaque embedded materials. Omit the weapon and cape from the body. The builder adds both separately.

```powershell
$cast = "examples/asset-language/transfer/duet.cast"
$score = "examples/asset-language/armour/plate-tracks.forge"
python -m text2model_forge program cast $cast --score $score --out compiled
if ($LASTEXITCODE) { throw "Cast did not compile" }
foreach ($id in "wayfarer", "sentinel") {
    python -m text2model_forge program build-rigged "compiled/$id.forge" --source "$inputs/$id.glb" --out "$id-build"
    if ($LASTEXITCODE) { throw "Inspect $id-build/checkpoint.json" }
    python -m text2model_forge program review-build "$id-build" --dense --blender $blender --out "$id-review"
    if ($LASTEXITCODE) { throw "Inspect $id-review/review.json" }
    & ./examples/asset-language/unity/Test-ForgeActions.ps1 -Build "$id-build" -Destination "$id-unity" -Editor $editor
}
python -m text2model_forge program cast $cast --score $score --out checked `
    --take wayfarer wayfarer-build wayfarer-review wayfarer-unity `
    --take sentinel sentinel-build sentinel-review sentinel-unity
```

Use fresh output directories. With no takes the cast only compiles. With takes, provide exactly one build, dense review and Unity directory per actor. The command checks the source revisions, GLB hashes and both engine packages. It writes the editable actor programs and `cast.json`. Exit 1 means a measured limit failed. Exit 2 means an invalid input or missing evidence. A passing measurement leaves visual approval open. Inspect the grip, both boots at landing and the cape from behind.

For one actor, use `program retarget SCORE ACTOR --out NEW.forge`. For a body reconstructed from a registered image, run `program build-reference` on the compiled file and keep its original appearance checks. Imported GLBs receive a front and rear bind comparison. They supply no evidence of fidelity to a 2D concept.

### Fast iteration

For cheap checks, stop the build with `--stop-after motion`. For later upper-body edits use `program score-motion compiled/wayfarer.forge --rehearse wayfarer-build`. Test proportions with `python -m scripts.rehearse_reach wayfarer-build --ratio 1 1 --ratio 0.8 1.2`. Each pair scales upper arm and forearm. This tests the arm solver on a frozen base performance. Rebuild to check foot support, skinning, equipment and cloth.

For an optimizer, read each actor's `checks`, `excess` and `worst` in `cast.json`. Use `weapon-path.json` for errors by beat and `grip-hand.json` for hand contact. Change one shared track in the score and rerun the whole cast. Preserve the current score if a different actor or a previously clean check regresses. A low grip error cannot clear a missing hand, a bad source surface or an unverified delivery.

To compare two recorded takes, run `python -m scripts.compare_retargets BUILD_A FRAMES_A BUILD_B FRAMES_B pair.mp4 --labels Ranger Wayfarer --ffmpeg PATH`. Both movie directories must contain continuous frames and playback records from the same camera view, rate and movement. The movie replays the strike at half speed. Use `python -m scripts.inspect_motion_tracks BUILD FRAMES inspection.html --ffmpeg PATH` for frame stepping and path plots.

## Limits

The box preview supports rigid geometry with X hinges and is intended for checking proportions and motion. The reference builder currently requires a registered humanoid construction view and has limited prop and cloth constructors. Arbitrary fused-part segmentation, reconstruction from uncalibrated views, finger articulation, complete cloth collision, further physical behaviors and native Unreal playback require more work. Plain material and explicit UV triangle edits are supported. Ambiguous, overlapping or unbound regions require correspondence evidence before editing. The timing code accepts embedded GLBs with dense floating point pose and supported morph tracks. It cannot prove ground contact or grip quality from a description. The normal evidence, lineage and human review rules still apply.
