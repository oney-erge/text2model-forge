# Text2Model Forge plan

Updated 19 December 2026 · **the only plan for this repository.** Builder: your orders are under "Work orders, 19 December". It says what we want, where we are and what comes next.
It stays short: evidence, designs and run logs live in the files below, and this file links to them. Change this file
instead of starting another plan, date every number, and move what is finished to the log.

| To find | Open |
| --- | --- |
| Every training run, its numbers and its decision | [training log](training-log.md) |
| The whole method reviewed stage by stage, what is proven, what is missing, options (18 December) | [method review](method-review-2026-12-18.md) |
| How we got here: exam passes one and two, the revisions of 16 to 18 December, work orders W1 to W8 | [record of December](plan-record-2026-12.md) |
| How characters, rigs and motion are designed (old §4) | [characters and motion](design/characters-and-motion.md) |
| How props, paint, the judge and the repair loop are designed (old §N.0–N.7, §1–3, §5–8) | [static pipeline](design/static-pipeline.md) |
| Training data: sources, rights, rulings, runbooks | [data plan](data-curation-plan.md) |
| Which datasets we may train on | [dataset survey](dataset-survey.md) |

Code comments that cite "plan §…" mean these files; section numbers and titles did not change when the text moved on
15 December.

## What we want

Type a description ("an armoured warrior with a sword and a shield") or give a picture, and get a finished game asset
with no manual step: meshed, painted, rigged, animated, checked.

1. Brief → typed spec (D0)
2. Concept image, or the user's own (D1)
3. Image → 3D (D2)
4. Clean mesh (D3)
5. Skeleton and skin (D4–D6)
6. Paint (D8)
7. Animation, optional (D7)
8. Check and deliver (D9–D10)

A local vision model (`qwen3.5:9b`) judges every requirement at every step and changes the inputs to fix what failed.
The person chooses how often to be asked (autonomy 1–3). Everything runs on the user's machine, and the first run needs
one command.

**Our three trained models serve steps 5 and 7. They are parts of this product, not the product.**

| Model | Job | Product step it serves |
| --- | --- | --- |
| **T1** anatomy | a mesh → which points are body, sword, shield, cape | D4–D6: a sword that stays stiff, a cape that moves like cloth |
| **T2** motion | a sentence and any skeleton → a 4 s animation | D7 |
| **T3** critic | an animation → does it look right? | the judge for D7, and the teacher for T2's fine-tuning |

## Where it stands

### The product

| Step | State on 15 December |
| --- | --- |
| Brief, concept, 3D, clean mesh (D0–D3) | Works for single props on one RTX 5090: 28 of 32 runs passed the measured checks. No person has graded them. |
| Paint (D8) | Works. Colours of small parts can be wrong (a cork stopper painted like its bottle). |
| **Skeleton for a generated character (D4–D6)** | **Does not work yet, and this is the biggest gap to the vision.** The rig is one fixed template for chunky figures. On a realistic body the wrists landed 30 cm outside the mesh. |
| Animation (D7) | Works once the rig is right: the model's clip if it passes its rule, else a library clip. Run live once, on a library human body, not on a described character. |
| Deliver (D9–D10) | Props yes. The one character run passed 9 of 10 stages; Unity's check waits for a licence sign-in. |
| Judge, repair loop, autonomy, MCP, one-command install | Built. The repair loop's benefit is unproven: 8 of 9 assets passed with it and 8 of 9 without. |
| **A described character, end to end** | **0 delivered.** |

### The models

| Model | Best version | Score | Bar | Use it for | Do not trust it for |
| --- | --- | --- | --- | --- | --- |
| **T2** | R4′ | 43 of 52 exam cases; the same recipe scored 37, 39 and 43 in three runs, so **about 40** | 46 | Creatures: walk, fly, glide, dive, take off, bite. People: idle, walk, run, jump, strike, wave, fall | **Sentences it has not seen: about 1 in 4 works.** Walking in place, turning, landing (dragon), slither |
| **T3** | R6b | ranks damaged above clean 94% of the time; 9% false alarms | 95%, 5% | Spotting jitter, foot slide, pops, crushed motion | Frozen limbs (72%), reversed time (86%), matching a clip to its sentence (56%, a coin toss is 50%) |
| **T1** | v2 | finds 91% of held-out weapon points; on our warrior statue 0% of the sword, and it calls the whole body rigid | 50% / 10% | Nothing yet | Generated statues |

How to read the T2 exam: 9 skeletons × their actions = 52 cases, 3 tries each, 2 must pass a measured rule. Two limits,
both found by checking our own work. The rules are ours and some were loose. The weapon-swing rule passed 75% of walks and
66% of waves, and the four-legged bite rule 98% of walks and 100% of gallops. Since 16 December (`strike-v1`, `bite-v1`) they
pass 0–3% of walks; R4′ rescores **40**, not 43 (R4″ stays 39, UniMate 27). They still cannot tell a swing from a punch, or a bite
from eating.
And 46 of the 52 sentences are word for word training captions.

**The test that matters most for a public model** (15 December, R4′, one person skeleton, one try, raw output):

| Sentences | Passed | Example |
| --- | ---: | --- |
| The exam's own, seen in training | 8 of 9 | "A person walks forward." works |
| New, for the same nine actions | **7 of 27** | "A man is walking along a path." does not |

An earlier check on run 9 agrees: 8 of 8 known, 2 of 8 new. Creatures and three tries per sentence are still to run
(`python -m forge_motion.exam_wording`).

**We said T2 was limited by data, not GPU time. That was half right** (see the plan change below): the three data faults of 15
December are fixed, and the model then turned out to be undertrained:

| Fault | Before | Now (`caches/t2-any-rt0-be969232395c-words`) |
| --- | --- | --- |
| Template sentences | 5,308 sentences, 392 words | 29,940 sentences, 792 words; every exam sentence refused |
| One source movement per action | 75 of 110 cells | 55 of 112. Four-legged animals: 17 sources → about 160 |
| RoboMoCap mostly unused | 2,654 of its 10,267 windows trained | 8,211 of 10,267 |
| **Training windows (4 s)** | 18,721 | **27,165** |

Still thin, and not a blocker: people's `fall` (2 sources) and `crawl` (3); a spider's walk trains on one source.
How it was made and what was refused: [data plan 15](data-curation-plan.md#15-packs-v1-the-animals-and-characters-that-never-trained-16-december).

### The field, checked 15 December

| Model | Bodies | Size and training | Licence | Downloads a month |
| --- | --- | --- | --- | --- |
| [UniMate](https://huggingface.co/Linzhan/UniMate) (SIGGRAPH Asia 2026) | any skeleton | 74M, 8 × H100 for 35 h, 2 s clips | **non-commercial**; trained on Mixamo and Truebones | 611 |
| [TopX](https://huggingface.co/Tevior/TopX-OOD) (October 2026) | any skeleton | 73M, 139,102 clips, up to 8 s | **non-commercial**; Truebones and HumanML3D | new |
| [Kimodo](https://huggingface.co/nvidia/Kimodo-SOMA-RP-v1) (NVIDIA) | people and one robot | 282M, 700 h of studio capture, 10 s | commercial use allowed | 2,387 |
| [HY-Motion 1.0](https://huggingface.co/tencent/HY-Motion-1.0) (Tencent) | people | 1B | community licence with excluded regions | 675 |
| **Forge T2** | any skeleton | 30M, 1 × RTX 5090 for 45 min, 4 s | **Apache-2.0, every source credited** | — |

What follows from it:

- **For people, do not compete.** Kimodo learned from 700 hours; our training set is 21 hours. It also allows commercial
  use. Add it as an optional D7 provider instead.
- **For creatures, there is a real gap.** We found no any-skeleton motion model whose weights may be used commercially.
  The creature-motion datasets we found on the Hub (AniMo4D, Truebones) carry unclear or restricted terms.
- **Datasets are downloaded far more than models here.** A CMU capture pack in GLB form gets 15,755 downloads a month and
  UniMate's own dataset 27,390, against 611 for UniMate's weights.
- **Neither UniMate nor TopX reports whether the requested action happened.** Our exam measures that, imperfectly.

**We cannot yet say we beat UniMate.** On our exam it passed 27 of 52 (people 24 of 36, creatures 3 of 16). But we gave it
our sentences ("A person waves.") and its card says every training caption starts with "An object". Its clips are also
2 s long against our 4 s. The fair rerun is built (`train/exam-wording-v1/unimate_fair.py`) and must finish before any
comparison is published.

## What we publish, and when

| # | Release | Worth publishing? | Ready when | GPU |
| --- | --- | --- | --- | --- |
| 1 | **Creature motion dataset**: about 8,000 clips, 8 body types, as GLB, BVH and npz. About 270 are animated or captured movements and 680 procedural variations, carried onto about 1,450 skeletons; the card says so | **Yes.** The clean licence, the captions and the checks are the point. The package counts itself | W5 | 0 |
| 2 | **Motion exam**: rigs, sentences (known and new), rules, scorer, baselines | **Yes, with 1.** It needs the fair UniMate row and the swing rule fixed | W4, W5 | 0 |
| 3 | **T2 motion model**, called a research preview | **Yes, after W3.** Today it would disappoint anyone who types their own sentence | W3's gate | ~2–3 h |
| 4 | Human motion we curated | Later. Its sources are already on the Hub; ours adds checks and captions | after 3 | 0 |
| 5 | T3 critic | **Not alone.** It misses its bar twice and no one can use it without T2. Ship it inside 3's folder if it helps there | with 3 or never | 0 |
| 6 | T1 anatomy | **Not yet.** It fails on the case it was built for | W7's gate | ≤ 4 h |

W3 to W7 are the work orders of 16 December, kept in the [record of December](plan-record-2026-12.md).

Expect a modest audience: hundreds to a few thousand downloads a month, mostly game and tool developers who need animals,
dragons or a licence they can ship. It is useful, and it is not a state-of-the-art claim.

## Work orders, 19 December: appearance, props made apart, what each animation is

**Builder (Sonnet): start here.** Your orders are the S rows at the end of this section; the R rows are the reviewer's (Opus). The text
above the table is the reason for each. Pictures: `t2mf-native/train/w6-rigging/detail-20261219/` and the artifact "Forge exam pictures".

**The root cause of the look, found 19 December (evening): the chain throws the good surface away.** The installed TRELLIS.2 was run
on four of today's concepts with the chain's own settings (`w6-rigging/trellis-check-20261219/`). Its raw files are close to the
concept: the dwarf keeps eyes, mustache, helm and belt; the wizard keeps face, beard, hat and staff; the empty-handed knight keeps its
plate and helm (the mail between the plates comes out as lace). About 150 s a character, 3 to 6 GiB of GPU memory in torch (not the
24 GiB assumed). The chain never showed this: it used InstantMesh (320-pixel views, a 128 grid), and when TRELLIS.2 was used
once (18 December) cleanup dropped the texture and D8 repainted the copy from words into blotches. So paint tuning on the repaint is
the wrong place to spend.

**Done the same evening, on the earlier TRELLIS.2 knight's real files** (`ad91575`, `64a85e1`): the delivered body is now the
generator's own textured mesh, unedited, moved by the skeleton and weights of the cleaned copy (fit 0.1% of height; another
character's file is refused; 0.8 to 3.5% of edges stretch in motion, like the chain's deliveries); joined props keep their own
colour; the final review judges the delivered file, and a prop's failure never goes back to the body. **Not yet run end to end
through `make`.**

| Order | Who | What | Done when |
| --- | --- | --- | --- |
| S0a | Sonnet | `make --geometry trellis2.4b` end to end on the dwarf, the wizard and the knight | three delivered files, by the picture and by the exam's numbers |
| S0b | owner | TRELLIS.2 as the default generator for characters. Evidence above; its image encoder (DINOv3) is under Meta's own licence, not MIT, and its qualification record says "partial" | decided |
| S0c | done 19 December | The D8 repaint is skipped when the generator's surface ships. It had stopped the first TRELLIS.2 wizard: 8.3% of its carrier's points unseen by the paint cameras (limit 8%) | built and tested; not yet run on the GPU |
| S0d | Sonnet | A game triangle budget: the generator mesh is 287,000 triangles and 29 MB. Ask TRELLIS.2 for a smaller `decimation_target` for delivery | the budget in the setting is met, pictures unchanged |
| S0g | Opus | **A drawn-in weapon on a TRELLIS.2 body breaks at the rig.** On the dwarf's watertight remesh, D4 cut 374 arm edges and recognised no carried piece (4 on InstantMesh meshes), so the freed axe parts got blended weights: a shredded arm and a lost axe head, in the carrier and so in the delivery. Either the piece finder works on this mesh or TRELLIS.2 characters are made with props apart | the dwarf's arm and axe whole, by the picture |
| S0h | Opus | Cleanup on TRELLIS.2 meshes is unreliable: 32,000 loose pieces fail the hard gate; a voxel remesh repairs it on a later attempt, or the run stops (the dwarf's second shape) | three characters pass cleanup first try |
| S0e | Opus | Thin things: the longsword's post-processing ran 8 minutes, took 24 GB of system RAM and was stopped. A time and memory limit on the worker, and whether thin props should use InstantMesh or a procedural shape | a prop either finishes in bounds or falls back, said in the record |
| S0f | Opus | Holes in thin parts (chain mail) | by the picture |

**S2, S4, S5 and S6 below improve only the repaint of the InstantMesh route: do them after S0b, or not at all.** S1, S3, S7 to S12
stand.

**Built 19 December, evening, each with a test that fails without it** (not yet run on the GPU): **S1** every animation says what it is (board,
delivery record, bundle report with moving pictures); **S2** the animation words no longer reach the concept or paint prompt; **S9**
figures are checked for a head; **S10** (above, with the final review); **S11** a prop takes its owner's hard material, "alone" is not a
style, a subject 30% or more the backdrop's colour is refused (the green shield was 59%, all others 0.0%), props use the default
generator; **S12** a prop plainly not its kind is made once more (limits from the meshes made so far, a first proposal for review);
**S8** in part: the bundle records unconfirmed requirements. Open in S8: planted-foot pinning, parallel judge calls, warm rigger.

**The owner's review of the pictures (19 December).** The detail drops badly from the concept to the 3D shape to the paint. The paint
has no eyes. The page did not say what each animation was. Props made on their own look better.

**Measured on the nine delivered characters of the third pass** (front view, the head; the concept is 100; median and range):

| Step | Fine detail (edges) | Colour strength | What the step works with |
| --- | --- | --- | --- |
| Concept | 100 | 100 | 768 × 1024; the head is 215 to 311 pixels tall |
| 3D shape, the generator's own colour | 31 (18 to 108) | 74 (48 to 86) | InstantMesh sees six views of 320 × 320 pixels and builds the surface on a 128-cell grid: 39,000 to 57,000 triangles |
| The painter's view | 78 (38 to 155), much of it invented | 80 (60 to 105) | SDXL, 512 pixels a view, the head 123 to 148 pixels, repaint strength 0.44 |
| On the delivered mesh | 41 (18 to 112) | 60 (39 to 75) | eight views blended onto 19,600 to 28,700 mesh points; half of what the painter drew is lost |

**Causes, by what they cost:**

1. **The painter never sees the concept.** Its prompt is the user's sentence, the animation words ("Animation clips required: idle,
   walk") and, on a retry, the reviewer's complaint as prose ("dark, muddy, non-metallic material" went into a positive prompt). The
   concept reaches it only as colour names. Its pixels cannot be projected: it is drawn three-quarter view, its outline overlaps the
   mesh's front by 0.62 to 0.65, and every run reports 0 points coloured from it. A cartoon wizard came out as a realistic old man.
2. **The paint stage removes faces the 3D step had.** Three characters, the same words, two strengths (`w6-rigging/paint-arms/`, 12 to
   17 s a bake): at 0.44 the dwarf's face is redrawn; at 0.15 the generator's eyes and nose stay, in the painter's view and on the mesh.
3. **Views are painted one by one and blended; colour is stored on mesh points.** Nothing smaller than about 1% of the body survives.
4. **The 3D generator is the low-detail one**, and none of its settings adds detail.
5. **Nothing measures appearance.** The barbarian's concept has no head, and the judge approved it and delivered him. The edge
   measure above counts invented texture as detail (0.44 scores above 0.15): it shows the loss and cannot steer.

**What can be set today, and what more detail costs:**

| Setting | Today | Other value | Effect | Cost |
| --- | --- | --- | --- | --- |
| `make --geometry` | InstantMesh | `trellis2.4b` | 196,000 triangles; real fingers and faces | 160 s a try against 42 s (measured, knight), 24 GiB; characters then stop at cleanup or the rig (holes, P2) |
| D8 repaint strength | 0.44 for characters (the bake's default; `stages.D8.denoise` is read for props only) | 0.15 | keeps the generator's face; less surface texture | none |
| D8 `backend` | `views` | `trellis2`: a 1024 to 4096 texture made from the concept | sees the concept, one consistent surface | static assets only today; time unmeasured |
| D8 `reference_flatten` | `palette` | `none`: the concept's own pixels on the front | none until the concept registers (cause 1) | |
| InstantMesh `diffusion_steps`, `export_texmap` | 75, off | 1 to 200, on | steps add no detail; its 1024 texture is not carried to delivery | |
| Not settable | paint view 512 pixels; colour on mesh points; the 128 grid | | | |

**The approach: the concept is the one source of appearance, each part gets a model's whole budget, and the result is measured.**

| | Step | Answers | Proof wanted |
| --- | --- | --- | --- |
| A | Measure likeness to the concept, not edges | cause 5 | on today's paint arms it ranks "generator's colour" and "0.15" above "0.44" for the dwarf, as the eye does |
| B | The paint prompt is written by code from the requirements, as the concept prompt already is | cause 1 | no animation words or reviewer prose in any prompt |
| C | Characters are painted at the strength the measure picks | cause 2 | faces kept on the nine, by A |
| D | The painter sees the concept: TRELLIS.2 texturing on the rigged mesh first (its worker is written), else an image-conditioned multi-view painter; or a front-view concept whose pixels register | cause 1 | A on the nine; licence checked before any download |
| E | Colour in a 2048 texture in the delivered file | cause 3 | "on the mesh" keeps 0.9 of the painter's view (today 0.47) |
| F | The head painted on its own close view | cause 3 | A on the nine heads |
| G | TRELLIS.2 makes the body | cause 4 | after P2 (no holes); with props apart the body is the simpler case |

**Props made apart become the default once the armed briefs pass with them.** Why they look better: a prop made alone is as large in
the generator's frame as the whole character was, so a longsword gets 1.6 times the cells and pixels along each side, a shield 2.6, a
dagger 4.5 (their share of the owner's height: 0.62, 0.38, 0.22); it is painted alone; and it rides one bone, so it cannot bend.
First live run (19 December, 13:57): the knight in 5.8 minutes plus 2.5 minutes a prop, both props joined. The picture showed four
faults, each fixed in ff06073 with a test that fails without it: the body was drawn holding a sword (the picture's prompt was the
user's sentence); the body's paint turned white at the join; the props sat inside the bundle's folder; the elf's left-hand bow was
checked against the right hand.

**Second live run (14:40, on those fixes): the knight's body is right and his props are not.** The concept has empty open hands and
passed the two new checks; the body keeps its paint; the bundle was written; 17 minutes in all (the sword 4.3, the shield 1.9, the
body 10.9 because it was made twice). By the picture (`detail-20261219/props-apart-second-live-knight.png`) it still fails, for three
new reasons: **(1)** the final review judges the paint stage's pictures of the bare body, never the delivered file, so it failed "has a
sword" and "has a shield" and sent him back to be redrawn with them (S10); **(2)** the shield was drawn green on its green backdrop: a
prop's own brief is only "a round shield", with none of the character's materials or style (S11); **(3)** the longsword's concept is
good, but the final review sent its first mesh back and the second 3D attempt, a flat plate, is what shipped (S12). The elf was not run
again: she would have hit (1). So the principle holds and the route is not ready: S10 to S12 come before S7.

| Order | Who | What | Done when | GPU |
| --- | --- | --- | --- | --- |
| S1 | Sonnet | **Every animation says what it is.** D9 writes for each action, in `delivery_manifest.json` and beside its row of the action board: its name, "standard clip" or the user's sentence, how the sentence was read, the source clip, its seconds (all in `D7_D10_chain/checked_motion/motion.json`). The bundle's report shows one moving picture an action with that label | a test on the manifest; one bundle's report | 0 |
| S2 | Sonnet | **Paint prompt by code** (B): what to paint comes from the requirements that apply at D8 and the body's description; a failed requirement adds its `emphasis()` and nothing else. The concept prompt loses its animation words too ("Must have: Animation clips required: idle, walk" is still in it) | a retried run's prompt holds none of "Animation clips", "Requested surface correction", "Issues:"; mutation check | 0 |
| S3 | Sonnet | **`appearance.py`** (A), to R1's definition: head and whole-body likeness of the delivered front view to the concept, and colour strength, in the exam table and the bundle | R1's ranking test passes | 0 |
| S4 | Sonnet | **Character repaint strength as a setting** (C): `stages.D8.denoise_character` in `base.toml`, read by D8; default 0.44 until R2 | settings test | 0 |
| S5 | Sonnet | **Texture in the file** (E): bake the paint to 2048 on the existing `Text2ModelSurfaceUV`, deliver the GLB with it, keep the point colours as fallback; props too | the GLB holds one image; E's proof; file size and seconds reported | 10 min |
| S6 | Sonnet | **Head close-up** (F): one more paint camera on the head at 1024, projected first | A on the nine heads; seconds reported | 15 min |
| S7 | Sonnet | **Props apart in the exam** (after S10 to S12): the armed briefs with `--props apart`; the delivered measurement lists each joined prop with its bone and bend; a shield's size and seat fitted to the forearm (the first live shield sat high and large) | table, sheets, props listed | 2.5 h |
| S8 | Sonnet | Carried over: pin the planted foot after retargeting; "delivered with N unmet checks" in the bundle; the 9B's small calls in parallel; the rigger kept warm | each with its number in the exam table | part of S7 |
| S9 | Sonnet | **A figure has a head with a face**: a system requirement (as `single` and `attached` are) for every anatomy family with a head, judged at D1 and D10 | the headless barbarian concept of the third pass fails D1; mutation check | 0 |
| S10 | Sonnet | **The final review judges the delivered file.** D9 calls the action renderer with `--views-directory` (written and run live on the knight, 19 December) and records front, quarter, right and back as `judge_view_*`; with props apart D10 reads the full spec from D0's file and is told the concept shows the body only; a failed check on something made apart never routes back to D1 to D8 | the second live knight's file passes "has a sword" and "has a shield" at D10; tests with a fake renderer; mutation checks | 10 min |
| S11 | Sonnet | **A prop is made in its owner's words.** Its brief carries the character's materials and style and the item's own colour words; "the object alone" and "whole object visible" are presentation, not a style ("alone style" reached a prompt); a concept whose subject has the backdrop's colour is refused by code | the knight's shield is not green; prompt test | 10 min |
| S12 | Sonnet | **A made prop is measured against its kind** (`articulation/props.py`): a blade is long, narrow and thin, a shield flat and round. The best measured attempt is kept, never the last; when none fits, the motion step's procedural prop is used and the bundle says so | the knight's sword is a sword by the measure and by the picture | 15 min |
| R1 | Opus | Define and validate the likeness measure (A): candidates are image-embedding similarity of the head crops and the 9B asked on the two crops side by side | S3 can start | 0 |
| R2 | Opus | Pick the character repaint strength from S3 on the nine; say what surface texture it costs | S4's default | 20 min |
| R3 | Opus | Choose D's painter; front-view concept against three-quarter on three characters | D's proof | 2 h |
| R4 | Opus | P2, then G | P2's proof | with P2 |
| R5 | Opus | A left-handed attack is found by trying library clips (5 tries for the elf); mirror a clip when none fits | elf's attack by picture | 0 |

## The plan, revised 18 December (night): one chain, built on the parts

**Third exam pass (19 December, 11:41 to 13:55; `w6-rigging/ten-brief-exam-pass3.md`; pictures in the artifact "Forge exam pictures"):
9 of 10 two-legged characters delivered** (baseline 5, second pass 7), none with every check met.

| Result | Characters |
| --- | --- |
| Delivered, carried things solid in motion | dwarf, knight (6.1 min, was 15), goblin, barbarian |
| Delivered, a measured fault | wizard (staff 0.0074), skeleton warrior (shield 0.0103); limit 0.004 |
| Delivered, something wrongly taken for a carried piece and torn | farmer (dress, 0.39), mage (sleeve, 0.21), robot (0.048) |
| Stopped | elf: bow in the left hand, at motion |

Found during the pass and fixed (the props branch, merged as 70e9a8c): carried pieces are looked for only on a body that holds something
drawn; one weapon in either hand reaches motion; "empty hands" is the pose and "bare arms" are uncovered, not missing (they cost the
barbarian two trips back to his concept). Cleanup's before and after views now use one camera (792aad7; an unchanged dwarf read 16% changed).

**P1, props made apart: built, merged and run live on 19 December** (`make --props apart`). The brief is compiled once; each weapon
and shield is made as a static asset from its own words; the run's spec becomes the empty-handed body after D0 (the full spec stays
in D0's file, which motion reads); checks on carried items move to D10; delivery joins each prop wholly to its hand or forearm bone
before the character is measured and shown. The live runs, their faults and what is left are under "Work orders, 19 December".
Every queue must call `keep_awake.hold()`.

This section is the plan from here on. How we got here is in the [record of December](plan-record-2026-12.md).

**What the owner asked (16 to 18 December), and where this plan answers it:**

| Asked | Answered by |
| --- | --- |
| Describe a character, say what it does, get it moving, also with sword and shield, attacks, jumps | The whole chain, measured by P0 |
| A solid thing stays solid; a weapon cannot bend | P1: a prop is its own piece on one bone |
| Materials behave like materials (a cape is cloth) | P3 |
| Humans like humans, animals like animals, dragons like dragons | P4 |
| Look at it as a whole; a root cause, not patchwork | The finding and the one-chain decision below |
| Prove every change | P0 is the yardstick for every later phase |
| What is missing, what is redundant | "What stops" below; [method review](method-review-2026-12-18.md) |
| Models that work, published on Hugging Face, shown to people | P5, P6 |
| The 9B judges and fixes every step; use the GPU, do not hurt it | Kept: the judge loop stays; the guard stays at 450 W |

**The finding.** This repository holds two chains, and the product runs the weaker one.

| | The chain `make` runs (the statue chain) | The chain built on 2 and 3 December ([characters and motion](design/characters-and-motion.md), "any asset, any motion") |
| --- | --- | --- |
| A character is | one image, one fused mesh | a body plus declared parts (`articulation/behaviour.py`, the Part Behaviour Sheet) |
| Weapons, shields | drawn into the body, guessed back later | made apart and placed on a socket (`assembly.py`); follow exactly one joint (`compose.py`) |
| Cloth, hair, chains | skin like everything else | cloth, rod, spring chain, jiggle: simulated |
| Bodies | one two-legged skeleton | families: humanoid, quadruped, dragon, bird and more (`skeletons.py`) |
| Is it right? | the 9B looks at pictures and ships after three tries | measured on the frames: rigidity, stretch, area, penetration (`metrics.py`, F3) |
| State | runs live every day | 24 tests; shown on one warrior on 3 December (sword rigid); **never called by `make`** |

**Every fault of this week sits in the statue chain, and they have four causes:**

| Cause | Faults it produced |
| --- | --- |
| **1. The parts are lost.** The brief lists them (D0 already writes weapon, shield, sockets, "rigid"); one concept image and one mesh throw that away, and every later stage guesses it back | bent weapons and shields, webs from hand to belt, sleeves fused to a robe, a shield strip on the thigh, a sword folded as two fingers, a second sword beside the modeled one, a two-handed axe moved by one hand, the one-piece rule that stopped the mage's shoes, T1 itself |
| **2. Nothing measures the result.** | the bent weapon was found by eye; the judge shipped the dwarf with unmet checks at four stages; a clean exit can be a fail; an exposure patch could have hidden black sprites; stray requirements ("made of human", "has a proportion") cost retries |
| **3. One fixed body.** | no animal or dragon can be made; a robed skeleton had to be special-cased |
| **4. The motion model is trained and examined for a job the product does not give it.** It is examined on library skeletons with training captions; the product needs free wording on made rigs, where the library has no clip | 53% on new wording alone; no jump on an unseen skeleton; 3 of 80 product steps came from it. Causes of the first two are still guesses |

**The decision: one chain.** `make` keeps what works (the reader, the concept and its judge, the generators, paint from the mesh's own colours,
the GLB delivery, the autonomy loop) and takes its middle from the other chain. The Part Behaviour Sheet, written at D0, is the spine every
stage reads. Today's D4 work (carried pieces, weld cut, volume weights) becomes the net for a piece that still arrives fused, not the road.

| Phase | What | Proof wanted | Size (estimate) |
| --- | --- | --- | --- |
| **P0** | **The yardstick.** Ten briefs through `make`, F3 run on each delivered file, one picture sheet a run. First pass on today's chain as the baseline | a table and ten sheets; rerun after every phase | 1 day, 3 h GPU a pass |
| **P1** | **Armed people through the spine.** D0 writes the sheet; the concept is empty-handed with arms clear; each prop is made apart and placed on its socket; typed binding replaces guessing | knight, dwarf, goblin: every prop's rigid error 0 in every action, and the sheets | 3 to 4 days. Open: the edit model's quality on "same character, empty hands" |
| **PE** | **Editing: change one thing, keep the rest** (the block below the progress tables). Paint, equipment and grip edits land with P1; the picture edit with the edit model; motion reshaping after foot pinning | "same elf, blonde" in 2 minutes with the mesh's hash unchanged; a shield swapped with the body's hash unchanged; a swing measurably larger with feet and prop still passing | about 4 days on top of P1. Open: the edit model on this machine; the reshaped swing |
| **P2** | **One kind of geometry.** Every piece made solid the same way; real separate parts stay (the mage's shoes); the TRELLIS.2 holes | mage and TRELLIS.2 knight finish; no holes | 1 to 2 days |
| **P3** | **Cloth, hair, beards.** Declared as cloth or chains, simulated, baked to bones a GLB can carry | a cape and a robe that swing and do not tear, measured | 2 to 3 days. Open: the bake route into a GLB |
| **P4** | **Families.** Quadruped, dragon and bird skeletons fitted to a generated mesh | one wolf and one dragon made, rigged and moving | about a week; unproven |
| **P5** | **The motion model for its job.** Examine it on made rigs through the reader; then the cheapest fix first (train on paraphrases), and an architecture change only after an experiment isolates the cause | new wording past 60% alone; a jump on a made rig | sized after P0 |
| **P6** | **Publish.** The model card with honest numbers can go up now; the claim "text to an animated character" when P0 passes 8 of 10 clean | the exam table on the card | owner's call |

**P4, first evidence (19 December, 00:45):** the rigger (SkinTokens) was run on the generated wolf and dragon meshes, 53 seconds each on the
GPU. Wolf: 35 joints, a spine from the pelvis to the chest, neck and head, four legs that reach the ground, a tail; every vertex weighted.
Dragon (made sitting upright, not on four legs as asked): 39 joints, spine, neck and head, two wing chains that reach half the wing, four
limbs, a tail; every vertex weighted. So a skeleton and weights exist for a generated creature. Open: naming the chains by family, the
pose the concept is drawn in, and motion on that skeleton. Pictures: `w6-rigging/p4-wolf-skeleton-20261219.png`, `p4-dragon-skeleton-20261219.png`.

**Editing: change one thing, keep the rest (owner, 19 December).** Asked: keep the elf exactly and make her blonde; add or change a shield;
change how a weapon is held; make an attack heavier or a swing larger. **What exists today is redo, not edit:**

| Edit | Today | Why it is not an edit |
| --- | --- | --- |
| The picture ("same elf, blonde") | at a gate you reject or "edit" with a comment and the concept is drawn again from text with new seeds | a new elf, similar by prompt. The image-edit workflow (`studio_comfy.qwen_image_edit_2511_workflow`) and the mode "revise the existing image" are written and **called nowhere**; the edit model is not installed on this machine |
| Equipment (add, swap, remove) | redo the whole character | the equipment is part of the body's mesh |
| How it is held | not possible | the same |
| Motion ("heavier", "larger swing") | ask again in other words; steps carry an action, a count, what is held and a style | no measure of size, weight or speed, and nothing reruns motion alone on a finished character |

**The design: one request, routed to the smallest stage that can do it, everything else kept by its hash.** `make --edit RUN "make her blonde"`
(and the same box in the Studio): the 9B reads the request against the part list and picks the row.

| Edit | Done by | Kept | Time | Comes with |
| --- | --- | --- | --- | --- |
| Colour, material, hair colour | paint again on the same mesh (D8 paints from text) | mesh, rig, every action | 1 to 2 min | first; needs only the edit command |
| Equipment: add, swap, remove | make that prop alone, attach it | the body untouched | 2 to 8 min | P1 |
| How it is held: which hand, where on the handle, the angle, one hand or two | the attach numbers, from words | everything | seconds | P1 |
| The body's shape (a hood, a longer beard) | the edit model changes the approved picture; the judge checks the change is there **and the rest is the same**; geometry, rig again; the same actions reapplied | identity as far as the edit model holds it | about 10 min | the edit model, which P1 also needs for "same character, empty hands" |
| Motion: another action | the director | the character | about a minute | the edit command |
| Motion: the same action, heavier, larger, slower | a heavier clip from the library when there is one; else the clip reshaped: turn of the swinging joints scaled about their middle pose, time stretched, a hold before the strike; then the measured checks (feet, prop, no pass-through) | the character | under a minute | after foot pinning |

Every edit is a new version that names its parent; going back is choosing the parent. **Honest limits:** a shape edit makes a new mesh, and
image-to-3D does not promise the unedited parts come out identical; the reshaped swing is unproven. Size: about four days on top of P1.
Needs: the edit model (about 20 GB; licence to confirm before the download).

**Why the motion does not look smooth (owner's question, 18 December, measured on the five delivered files):**

| Finding | Number | Cause | Where it goes |
| --- | --- | --- | --- |
| **Feet slide while they should be planted** | 0.4 to 1.0 body heights of slide per clip (the knight slides a whole body height during a sword swing in which his hips travel 0.01) | a clip made for another body is copied onto ours joint by joint; legs of another length do not land where the source's did, and nothing pins the feet afterwards (the retarget has no foot lock) | **new, with P1: pin the planted foot after retargeting; the exam prints the slide** |
| The surface tears or stretches while the bones move well | 1.4 to 7% of edges stretched at the worst frame; the mage's sleeves | fused pieces, cloth skinned as flesh | P1, P3 |
| Walk clips stay on the spot | hips travel 0.00 | made in place for a game engine; in a viewer it reads as a treadmill | say so in the bundle; offer the travelling version |
| The trained model's motion: slides in turns, no jump on a new skeleton, 53% on new wording | E1 | about 30 hours of motion spread over nine kinds of body with machine-written captions, where a human-only model uses that much for one skeleton; no notion of ground contact in what it predicts; a text encoder made for pictures. **Which of these weighs most is not proven.** The data's faults were fixed; its coverage is still a limit (corrects "the data is not the problem") | P5 |

Also seen in the resumes: the elf passed cleanup and the rig, and stopped at motion: "only implemented for a character with no weapon or one
weapon in its right hand" (her bow is in the left). With props apart (P1) the side is the socket's, not the motion step's.

**Speed (owner, 18 December: fast, mostly on the GPU, fix bottlenecks alongside the planned work).** Where the five delivered baseline makes
spent their 57.8 minutes, from each run's `trace.jsonl`:

| Share | What | Why it is slow | What to do | Belongs to |
| --- | --- | --- | --- | --- |
| largest | **Stages run 3 to 4 times and are shipped anyway**: 18 rig proposals for 5 characters, D7 and D8 the same | the judge repeats a comment no retry can fix | retry only when a measured check failed and an input changed | the judge work (cause 2) |
| 31% | the motion and delivery script (retarget, evidence, sprites) | sprites: 46 s to 6 minutes a character, required for all | sprites optional for a GLB; then profile the rest | P0/P6 |
| 13% | geometry, 42 s a try, 11 tries | retried by the loop above | same as the first row | |
| 12% | SkinTokens, 54 s a call, 8 calls | started cold in WSL every time | once per mesh, or kept warm | P4 (it becomes the rigger for every family) |
| 32% | the 9B: 139 inventory answers and 300 more small calls, one after another | sequential | ask them in parallel on the GPU | the judge work |
| small | volume weights (30 s, numpy, when bone heat fails); weld cut (2 to 3 s) | CPU | the volume field is a stencil: move it to the GPU when it is used often | P2 |

Rule from here: every pass of the exam also prints this table, so a phase that makes the chain slower is seen.

**What stops:** single fixes to the statue chain unless they block P0; more training steps on the current recipe; T1 (the parts are known
by construction) and T3 stay parked; sprites become optional for a GLB delivery.

**Honest limits of this plan:** the second chain has run on one warrior from prepared files, not inside `make`; P1's edit step, P3's bake
and all of P4 are unproven and may change the sizes. P0 comes first so that each of them is judged by a number and a picture.

## Waiting for the owner

1. **Delete `C:\frames48`**: 240 picture frames a render wrote to the drive's root on 19 December (a relative path, fixed). A safety
   check stopped the agent from removing a folder there.
2. Publish the model card now, or after the exam passes 8 of 10 clean (P6).
3. Names and licence on Hugging Face: `oneyerge/…`, Apache-2.0 for weights, CC BY 4.0 for the dataset. Recommended: yes. The owner uploads.
4. The image-edit model for PE (about 20 GB; licence to confirm before the download).
5. Pushing the branch: its commits are local only.

## What done means

| Goal | Target | Measured |
| --- | --- | --- |
| Text or picture in, usable asset out | A GLB that reimports and matches the brief; rig and clip optional | Props 28 of 32. Characters 0. |
| Fast | Prop under 60 s, then 30 s. Textured, rigged character with one clip under 3 min | Prop 77.7 s warm (29 November) |
| Accurate | 0 critical defects approved; at most 10% good assets rejected | 3 of 7 critical defects passed (29 November, AI labels) |
| A 9B that repairs | Better acceptance than a fixed rule | No measured benefit yet |
| Motion that fits | T2's release bar: ≥ 46 of 52 known, ≥ 60% of new sentences, ≥ 85% unseen rigs, owner prefers or ties ≥ 50% against UniMate | ~40; 26% (one skeleton); 80%; not voted |
| First run without friction | One command; a sample opens before any download | Windows 43 min / 40 GB |

## Release gates for the code (old §9)

Every gate is pass or fail; the [release checklist](../.github/RELEASE_CHECKLIST.md) is the step list. The code is public
for review; claiming a qualified text-to-3D release is not allowed before these pass.

| Gate | Pass condition |
|---|---|
| Live usefulness | Static props: human-accepted, valid textured GLBs for 8 of 10 prompts per supported GPU |
| Accuracy | [static pipeline §5](design/static-pipeline.md#5-the-judge-and-the-measurements-accuracy-contract) |
| Clean installs | Windows, Ubuntu and macOS core from a hash-locked install; the wheel installs outside the checkout |
| Container | Compose validates; the pinned non-root image builds and becomes healthy |
| Evidence | Every published sample carries timings, peak VRAM, hashes, backend revisions, decisions and licence lineage |
| Licences | No blocked model reaches a release; territory limits carried by lineage |
| Privacy | Secret scan clean; the owner accepts historical author email exposure; no private paths |
| Integrity, security | Tag matches version; checksums, SBOMs, attestations; dependency audit and CodeQL green |
| Identity | Neutral product name; trademark review if commercial use is planned |

## Working rules (old §10)

- **No edit to the live chain's files while a make or an exam pass is running on them.** Use the second checkout, or wait
  for the gap between two makes.

- **One writer per file.** Check `git status` and file times first. Commit finished work the same day: on 15 December, 23
  files had been uncommitted for four days and two fix branches waited behind them.
- **Build the whole step, then verify it once** (the owner, 30 November). No campaigns unless the owner asks or a decision
  here needs one.
- **Compare like with like.** Same recipe, same length, two seeds. A single run moves by 3–4 cases of 52 by chance, so
  never quote the best of several runs as the score.
- **Test with sentences, rigs and performers the model never saw**, and give a rival its own prompt format.
- No detector, prompt or model change passes by weakening a check.
- One GPU job at a time; never force-stop one. Never commit `config.local.toml`.
- Progress reports follow the owner's format in `AGENTS.md`.

## Non-goals and risks

**Non-goals:** production-ready claims without a person's look; hosting Studio unauthenticated; hiding model or territory
restrictions; training an image-to-3D generator; beating NVIDIA on human motion.

**Risks:** our rules decide what "pass" means, so a loose rule flatters the model; one person's labels are biased; a
bigger lab may release a commercial any-skeleton model, which would remove T2's reason to exist but not the dataset's or
the exam's.
