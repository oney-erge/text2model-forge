# Making T1, T2 and T3 useful for people

Plan of 20 December 2026, revised by the interim check of 21 December (section 2A) and by the reach check of that night (section 2B: what a person can ask, section 3A: how it is tested, section 8: the timetable). Read 2A and 2B first. It replaces the "next experiment" column of the training table in [the plan](../plan.md) and
keeps the commands of [the P5 and P6 instructions](training-experiments.md). Runs and their numbers go to
[the training log](../training-log.md). Every number below without a date was measured on 19 or 20 December.

The owner's line: a model that is not useful in practice is not worth keeping, and no long run starts before a short
one has shown that the change helps.

## 1. Where the three models stand

| Model | What a person gets from it | Today | Useful when |
| --- | --- | --- | --- |
| **T2**, text to motion | "Say what the character does and get a clip that does it", on any skeleton | Through the reader 146 of 156 new sentences give a passing clip within three tries. On the coverage exam 236 of 267 judged sentences (88%), **but 207 of those are people's, a creature cell is one sentence on one rig, and 57 of 113 cells have no rule**. Hit reactions fail on almost every body. Creatures were trained on one example an action. After settling 94% of tries move like real clips (54% before) | Every action the reader offers passes its check within three tries in 90% of requests, for people and for creatures apart, no action under 70%, 85% of delivered clips move like real ones, confirmed once on reserved sentences and on rigs never trained on |
| **T3**, motion judge | "Give it a clip: is the motion sound, and which action does it show?" Given several tries it picks the right one | Finds synthetic damage (AUROC 0.94). Its pick agrees with the exam rule in about 73% of the cases where tries differ (chance 53%). **That test asks what the rule already knows**: where no rule exists it names the asked action on 7 to 10% of tries | Its pick is right on 75% of 300 pairs from cells without a rule, judged by a person or a checked picture judge; names the action of a real clip 90% of the time; physical AUROC 0.95 at 5% false alarms |
| **T1**, held-object finder | "Give it a fused character: which part is the weapon?" so the weapon stays rigid when the character moves | On 11 old characters with corrected labels (21 December), every held item counted, at 90% found and at most 3% of the body: T1 alone 7, picture masks 10, T1 with masks two views agree on 10 and never over 1.6% of the body. The 11 were used to choose the rule, so the 40 new ones decide | On 40 real fused characters it never saw: 36 with at least 90% of every held item found and at most 3% of the body taken, "nothing held" said for the empty-handed ones, "not sure" on the rest, and the item stays rigid through a strike |

**Standing on 21 December, 22:40** (the table above keeps the numbers the plan started from):

| Model | Used as | What is shown | Open | Decided |
| --- | --- | --- | --- | --- |
| **T1** | The picture teacher inside the product (`held_items = "finder"`, off until the test passes) | 11 of 11 old characters, the first two new ones, and no bending of a held item where the old guess bent 48% of a shield and 92% of a staff | The test on 40 new characters (36 must pass) | 22 December, morning |
| **T2** | Behind the reader, beside the stored clips, three tries and a pick | People 241 of 276 judged sentences (87%). Creatures 465 of 696 tries (67%), 45 of 58 cells delivering. New wording through the reader 87 to 94% within three tries. Speed words obeyed | Two things at once, "not known", everyday gestures (section 2B). Eleven creature cells that never pass. The shake in its samples | Short runs on 22 December, the long run that night if earned |
| **T3** | The pick among tries where no rule exists | Finds damaged motion (AUROC 0.94). Beats a random try by 5 to 7 points where a rule exists, and the rule beats it | Whether it judges where no rule exists (section 5) | 22 December, afternoon |

## 2. Why they fall short

The causes are three, and they are the same kind of mistake: each model was trained and examined on something other
than what a person hands it.

**T2: the data is thin where games need it, and the exam does not judge there.**

- 27,185 training windows, but 55 of 112 body-and-action cells hold one performance and 67 hold fewer than five. For
  people: thrust 5, block 6, cast 8, dodge 9, hit reaction 10, die 13, shoot 3, get up 4. A model with one example of an
  action can only repeat it.
- The model reads the sentence through CLIP's sentence vector. A classifier trained on that vector names the action of
  a new sentence 60% of the time (the local 9B reader: 93%). The weak link for new wording is the text vector, not the
  motion model. This is why the raw score on new sentences stays near 50% while the score through the reader is 94%.
- The loss is the flow's velocity error plus a foot-contact term. Nothing ties the joint rotations to the joint
  positions, and no exam measures foot slide or jitter, so a clip can pass its action rule and still slide.
- **Its samples shake** (measured 21 December): jerk is 1.9 times a real clip's limit for people and over 100 times for
  spiders. Settled in delivery (section 4.5).
- Validation loss still falls (0.167 at 10,000 steps, 0.113 at 40,000, 0.087 at 130,000). From 40,000 to 130,000 steps
  the gain was 11 raw sentences and 5 through the reader. Longer training helps a little. It is not the lever.

**T3: trained on one kind of error, used on another.** It learned to tell real clips from damaged copies of them
(pops, frozen joints, swapped captions). T2's failures are different: a smooth clip of the wrong or a weak action. Its
caption check also goes through the same CLIP vector that fails T2. 27,000 training windows carry an action label, and
T3 never learned from one of them.

**T1: trained on clean statues, used on generated meshes, and blind to what decides.** Its training bodies are artist
meshes holding pack weapons. A generated character has a merged, thinner, rougher surface. The model is also not told
where the hands are or what the brief says the character holds, although the product knows both. (What adding the
rig and the brief by rule gained was measured on the wrong labels and is withdrawn, section 2A.)

## 2A. Interim check, 21 December: what was wrong or missing

Every exam, data count and call site was read again, and the open literature was searched. The findings changed the
order of work. Pictures and numbers are in [the training log](../training-log.md), 21 December.

**T1**

| Finding | Evidence | What changes |
| --- | --- | --- |
| **The test's weapon labels were wrong at the grip** on five of eleven characters: hand, sleeve and forearm points were labelled weapon, so right answers read as misses. (First written here as "shields are left as body": that was wrong, shields were labelled held; the picture did not draw them) | `t2mf-p5/unseen/labels-corrected.png`; re-cut by the weapon's own axis, without reading any method's answer (`relabel.py`) | Corrected and rescored on 21 December (`teacher/lift2.py`, `lift3.py`). Truth for the 40 is made the same way, from geometry, and never from the masks it will judge |
| **The pass bar was half a weapon** (50% found, 10% of the body taken) | `steady.py`, `region.py` | 90% found, 3% taken, and an end-use check: through a strike no vertex of the item leaves its rigid pose by more than 2% of the item's length |
| **The test set is one weapon in one hand.** No shield, no second item, no bow, no cape, nobody empty-handed | The 30 briefs of `p5_t1_make.py` | Ten briefs added (40). A release call needs 60 to 100: 24 of 30 only says 63 to 90% |
| **The easy route works.** The picture model's saved boxes, turned into pixel masks by SAM 2.1 (Apache-2.0, not gated) and carried to the surface by the views that see each vertex | 92 masks in 6 minutes on the CPU. By eye right on 9 of 10: every sword, staff, axe, dagger and both shields whole, also on the four characters T1 scores lowest on. The tenth is a broken mesh where rib fragments were taken too | The masks are the product's answer and the teacher. T1 becomes their fast student (section 6) |
| **The product does not call T1.** `welds.carried_pieces` decides by rule | no import of T1 under `src/` | The combined answer is wired in at stage C, or T1 has no use in the product |
| The strongest 3D part segmenters cannot be shipped | PartField, PartSAM and PartPacker are NVIDIA non-commercial; P3-SAM and X-Part exclude the EU, UK and South Korea; SAMesh and COPS have no licence | Not used. GeoSAM2 (Apache-2.0) is the one learned upgrade to try; HoloPart (MIT) can close the hand after the cut |

**T2**

| Finding | Evidence | What changes |
| --- | --- | --- |
| **Creatures were trained on one example of each action.** Bird: 9 real performances, dragon 11, serpent 5, arthropod 10, the rest procedural. Almost every creature action has exactly one source animation, carried onto 16 to 56 generated skeletons (31 to 247 a family) | counted in `cache-falls/index.json` | Data first (section 4.2). No recipe or sampler setting can stand in for it |
| **Withdrawn on 21 December, 17:00: "417 cleared creature clips were never converted".** The CC BY label on those 129 objects is the uploader's. Many are Digimon, Pokémon, Dota 2, League of Legends, Metroid and Transformers models that an uploader cannot license. The review of 16 December read them one by one, tried 29 and left out franchise characters, converted game files and unclear origins | [data plan](../data-curation-plan.md), section 15; `packs-v1/scripts/build.py`; `learn/sources.py`, `sketchfab-creatures` | Nothing is converted. Creature actions need new sources (section 4.2) |
| **The coverage score is a score of people.** 207 of 267 judged sentences are people's. A creature cell is one sentence on one rig, three tries | `exam/coverage.json` | At least 12 tries a cell, three rigs a creature family (held-out rigs from the new clips), people and creatures reported apart |
| **Half the offer had no rule, and many of those are easy.** 57 of 113 cells. Now 33 | the same file; `forge_motion.exam_posture` | **Done on 21 December for 24 cells** (idle and death of creatures; people's sit, crouch, lie, get up, jog, strafe, die; a quadruped's sleep, eat, gallop, stand up; walking in place). T2's reference gives a passing clip for 316 of 366 requests: people 241 of 276, creatures 75 of 90. The rest waits for the picture judge (section 5) |
| **In the product T2 is hardly used.** Of 80 steps in the 40 everyday requests T2 supplied 3; stored clips did 77 | `director-trial/everyday-2/report.json` (17 December, before settling) | T2 is measured where stored clips cannot go: bodies without a library, styles, variety. One table says for every cell who serves it: T2, a stored clip, or nobody (4.4) |
| **Direction and speed were lost**, and 1,060 training captions name the wrong side of a turn past 180 degrees | `direct.Step`; `forge_motion.turn_sides`; training log, 21 December 17:45 | **Done on 21 December.** The step keeps both, a clip that goes the wrong way is mirrored, and `cache-sides` holds the corrected captions. The long run trains on it |
| **Sampling weights are not the lever.** Two 8,000-step fine-tunes moved nothing: 237 and 233 of 267 against 236, the same weak cells | `t2-ft-ctl0`, `t2-ft-cp1` | No more pilots of weights. Mirroring and the second control still run, to close the line with numbers |
| **The shake has a known cause.** Predicting the flow's velocity in raw joint space leaves high-frequency error; predicting the clean motion removes most of it without a filter | [Less Noise, More Motion](https://www.alphaxiv.org/abs/2611.38246.md) reports jerk 120 for velocity, 63 to 83 for clean motion, 49 for real clips, and a bell-curve time draw that helps only then. [TopX](https://arxiv.org/html/2610.34321v2) and [UniMate](https://arxiv.org/html/2609.05415v1) add acceleration and rotation-to-position losses. Read by the search, not reproduced here | One run from scratch at the reference's length (4.3). The long run waits for its answer |
| No any-skeleton model with text can be shipped by others either | TopX and UniMate weights are CC BY-NC; AnyTop has no text input and is trained on Truebones | T2 has a place if it works |

**T3**

| Finding | Evidence | What changes |
| --- | --- | --- |
| **The pick test asks what the product already knows.** Its truth is the exam rule. Where a rule exists the product applies it: a random try passes 75%, T3's pick 80 to 82%, the rule itself 88% | `pick-coverage.json` | T3 is judged where no rule exists: 300 pairs of tries that differ, judged by a person or by the picture judge once it agrees with the rules (section 5) |
| Where no rule exists T3 names the asked action on 7 to 10% of tries | the judge of the coverage tries | Until the new truth exists T3 does not judge unruled cells |
| T3 cannot name a trot | its action list (49 of the 50 offered) | Added with the next cache |
| Published use of a judge among tries | [TEXEDO](https://arxiv.org/html/2606.22998): the physical check as a gate, the text check as the goal, 32 tries lift success from 0.87 to 0.98. [MotionCritic](https://arxiv.org/html/2407.02272v2): tuning the generator on the judge's score games the judge | More tries where time allows. T2 is never trained on T3's score |

**Checked and sound:** delivery's smoothing is applied at every call site, and the rules and T3 score smoothed tries as
they score raw ones. Mirrored copies are made from training rows only. The frozen exam rigs are kept out of training by
skeleton. The reader names three actions nobody offers (masked at use). **Stale in this plan and corrected below:** the
first data row of 4.2 (those sets were already in the cache), BONES-SEED (its licence bars generative motion models),
and the Universal Animation Library (its clips are the library's own).

## 2B. Reach check, 21 December night: can T2 take what people say?

The owner's question: a person says things the model was never taught word for word ("slowly walk"), and it should
still work. **Yes for wording, speed, side, count and mood, and that is measured. Not yet for two things at once, and
not for an action nobody showed it.** Both have a route below, and neither needs a different kind of model.

How a sentence is understood today: the reader (the local 9B, or the small reader that ships with T2) turns it into an
action from the list with a count, a mood, a side and a speed. T2 is then asked in a sentence it was taught, and a side
or speed it does not honour is applied to the finished clip (mirror, retime). The released text-to-motion systems read
on 21 December do the same: a language model rewrites the request before the motion model sees it.

| Asked | Measured on 21 December |
| --- | --- |
| A taught action in new words (156 sentences never trained on) | T2 alone: 72 pass two of three tries (46%), 95 within three. With the reader in front: 114 to 125, and 136 to 146 within three tries (87 to 94%) |
| Speed words | T2 itself obeys them. A walk covers 0.29 body heights a second asked "slowly", 0.49 plain, 0.90 "quickly". The quick clip is the faster one in 98 to 100% of pairs (walk, jog, side step) |
| **67 open requests**, written without looking at the action list or any exam (`t2mf-p5/open-requests`; small reader on the CPU, the 9B's reading and the clips are queued) | A taught action in everyday words: 18 of 23 read right. With a speed, side, count or mood: 13 of 15. **Two things at once: 0 of 10. An action nobody taught: 0 of 19 answered "not known"** |

What the two zeros mean:

- **Two at once** ("wave while walking"). The reader's step holds one action. It returns one of the two, or makes them
  follow each other.
- **Not taught.** The reader must choose from a closed list, so "bow politely" becomes shooting a bow, "do push-ups"
  getting up, and "do a backflip" walking backward. How sure the reader is does not separate them: refusing below 0.6
  catches 6 of the 19 and refuses 2 of 38 taught requests.
- **The data decides, not the architecture.** People's training windows carry 27,061 different sentences. They hold
  "slowly" 7,779 times, "quickly" 7,089, sneaking 953, carrying a box 1,033, holding a phone 454, a limp 262, drunk 255,
  sweeping 240. They hold clap, salute and nod once each, and point, bow, kneel, drink, shrug, cartwheel, flip and
  push-up never. No published model makes a motion nobody showed it (with retrieval added, rare prompts gain about a
  tenth). Everyday gestures are a data gap, as [the data plan](../data-curation-plan.md) already says for `gesture`.
- **The product's plain sentence drops what T2 knows.** T2 was taught "carrying a box" and "holding a phone", and the
  reader has no field for them. Picking the nearest taught sentence by a sentence encoder alone is no answer (it names
  the action on 81 of 156, the reader on 132). Inside the action the reader names, it can be.

| Line | What | First short step | Go when |
| --- | --- | --- | --- |
| **R1 "Not known"** | The reader may answer "none of these" and names the nearest taught action. The product says so and offers it. It never swaps silently | L0, CPU: the 9B gets the answer in its list; the small reader gets an "other" class from sentences of about 300 untaught actions the 9B writes | 15 of the 19 untaught refused, at most 2 of 38 taught refused. Then once on a fresh set. **Small reader, first cut (21 December, `open-requests/not_known.py`): 14 of 19 refused, 4 of 38 taught wrongly refused; on its own development split 77 of 86 and 0 of 75, action named as before (67 of 75). Close, not passed.** The 9B with the answer offered is read in tonight's `open-requests-9b` job |
| **R2 Two at once** | A step gets a second action for the arms and upper body. In delivery the legs and the path come from the moving action's clip, the spine and arms from the other (the splice 4.2 already plans as a data variant). Spliced clips with "while" sentences then go into T2's data | L0, CPU and 15 GPU minutes: the ten requests, each part judged by its own rule and looked at | 7 of 10 with both parts passing. For T2 to learn them: L1 over both controls. **First cut (21 December, `open-requests/splice.py`, arms only): 7 of the 10 can be served by an arm splice, by rule 2 pass both parts, by eye 5 or 6 show what was asked** (wave, block, punch, throw while walking or running, wave while sitting; a sword swing while jumping does not, it needs the trunk). The arm rules fail a clip that travels although the wave is plainly there, so the arm action is judged on a still body carrying only the spliced arms. Crouch and walk, and kick while turning, are not arm splices: T2's own taught sentence ("in a slight squat") or one after the other. **Built into the director the same night** (`forge_motion/splice.py`, a step's `meanwhile`, read by the 9B and by the small reader at "while"): through the director 7 of the 10 are made at once on the mannequin from library and stored clips, every check clean; the sword swing is now a two-handed strike whose arms show it. Block, throw and gesture have no rule, so their arm part is taken on the generator's checks |
| **R3 Keep what T2 was taught** | Inside the reader's action, ask T2 with the taught sentence nearest the person's words when it is close, else with the plain one. Start with the styles: T2 was taught 118 style tokens for people, the reader can pass on 14 and a character's main one | L0, GPU 15 minutes: the 156 sentences and the open requests by both routes | Not lower on the 156, and the detail (a box, a limp, a phone) seen on the picture sheets |
| **R4 Everyday gestures** (clap, salute, bow, point, nod, shrug, kneel, drink, stretch, and nine more) | Data. Recipes through the library's generate-and-judge loop (data plan 11A), single-action CMU takes, the owner's own capture if he wishes | L0: twelve gestures as recipes on the mannequin, sheets looked at. L1: T2 with them beside two controls | Each passes its rule in 70% of requests within three tries. Then it joins the action list |
| **R5 T2 hears new wording by itself** (for people who use T2 without a reader) | The small reader ships inside T2's release as its front door (built, 120 of 156). And an L1: the request sentences the 9B wrote for the small reader become captions of their actions' windows, with the exam sentences held out | L1, 8,000 steps beside two controls, raw wording score | Beats both controls by more than they differ |
| **R6 A text encoder that reads sentences** (T5 tokens and a sentence vector with a free licence in place of CLIP) | CLIP's sentence vector names the action of a new sentence 60% of the time. No fine-tune can test a new encoder | One run from scratch, 40,000 steps, 2.5 hours with its exams, in the time the stand-alone T1 student no longer needs | Raw score on the 156 from 72 to 95 or more, coverage not lower |

After R1 to R4 an action that was never taught "kind of works" in the one honest way: the product says it does not
have it, offers the nearest it has, and the list grows by data. A recipe written on request by the 9B is the same loop
run live, tried only after R4's recipes are good enough to look at.

## 3. How every change is tried: short first

No run over two hours starts unless the change has passed the two shorter steps before it.

| Step | Length | What it is | It passes when |
| --- | --- | --- | --- |
| **L0** | minutes, no training | A replay on saved tries, a sampler setting, a count on the data, a published tool on the test characters | The number named for it before the run |
| **L1** | 30 minutes or less | A short run of the new recipe beside a control of the same length that differs in one thing. For T2: 8,000 steps from the reference checkpoint (20 minutes) and the fast exam (6 to 11 minutes). For T3: 8,000 steps (19 minutes) and the pick test (1 minute). For T1: 8,000 steps (15 minutes) and the bench (6 minutes) | Its own target measure moves by more than the chance band, and the guard measure does not drop by more than the band |
| **L2** | 2 hours or less | The recipe from scratch at 40,000 steps (T2) or 30,000 (T3), two seeds | Both seeds beat the reference at the same length |
| **L3** | one night | The one long run, on the recipe that passed L1 and L2. Its 40,000 and 80,000 step checkpoints are examined while it runs | It stops early if a checkpoint is below the reference at the same step |

Rules that make a short run tell the truth:

1. **The target and the guard are written before the run.** The target is the cell or the characters the change is for
   (block and dodge for a block-and-dodge data arm). The guard is everything else.
2. **The chance band is measured, not assumed.** Two controls of the same recipe and length give it. Known today: the
   same recipe moves by 3 to 4 of 52 known cases, and two runs differ on about 34 of 156 new sentences. A pilot is
   therefore judged on its target cells with many tries, never on the total alone.
3. **Same seeds, same sentences, same rigs** for the pilot and its control, so the comparison is paired.
4. **The night belongs to one long run that earned it.** If nothing has earned it by 22:00, the night runs the
   reference recipe, which every later pilot starts from.
5. **A line that fails twice at L1 is closed** with its numbers in the training log. It is not tuned further.

## 3A. Testing: what each test can tell, and the order they run

Written on 21 December after the tests themselves were found wrong six times in two days. Each fault had changed a
decision: T1's truth labels (5 of 11 characters), 1,063 of 4,899 turn captions naming the wrong side, an exam that asked
in words the model was never taught (a side step passed 9 of 36 asked one way and 25 of 36 asked the taught way), T3
tested on what the rules already know, creatures judged on three draws, and 57 of 113 cells with no rule (33 today).

| Level | Test | It tells | It cannot tell | When |
| --- | --- | --- | --- | --- |
| **0 Code** | The unit tests (1,908), every new one shown to fail without its fix, and the demo | The code does what it says | Anything about quality | Every change |
| **1 The test itself** | Before a test is used: its labels looked at as pictures, its rules checked on real clips (accept 85% of their own action, at most 10% of the others), its questions asked in the product's words | That a number means what its name says | | Once a test, again when the product's wording changes. The exam's version is in its file name (`coverage-v2`), and numbers from two versions are never compared |
| **2 Development exams**, 6 to 30 GPU minutes each | Coverage (366 judged sentences, three tries each), creatures (696 tries, three bodies a family, two never trained on), new wording (156 sentences), movement band, sides (256 asks), open requests (67, built 21 December). To build: **ways** (slow under plain under fast, left against right, the count asked) and **same request, five wordings** (the action must not change) | Which change helps | How it looks. They are used for choosing, so their scores flatter | Every candidate, beside two controls |
| **3 Confirmation**, once | The 50 reserved sentences. Two creature body seeds not used so far. A fresh open set of 60 written after the code is frozen. T1's 40 characters, whose rule was fixed before they existed | The score a stranger gets | | Once for a release candidate. A set that has been looked at is spent |
| **4 Use** | The 40 everyday requests end to end. One character made live with the finder on, struck, and looked at. The bend of a held item under both riggings. The picture judge on every delivered clip. **The owner looks at about 40 clips on the phone page (20 to 30 minutes)** | Whether a person would keep the result | | Before a release. The owner's look is the last gate |

Rules for reading a result:

1. **Totals, not cells.** A single creature cell swings by half between a model and its own control. A cell is a place
   to look, never evidence.
2. **Two controls.** A change counts when it beats both controls by more than they differ from each other and from the
   reference. Known spreads with no real difference: coverage 307 to 317 of 366, creatures 459 to 469 of 696.
3. **Paired.** Same sentences, bodies and seeds, so the report also gives the sentences won and lost with a sign test.
4. **Target and guard written before the run** (section 3).
5. **Every score says what was new to the model:** the wording, the body, the performer.
6. **The typical score, never the best, and a failed try is kept.**
7. **A person's eyes outrank a rule.** A rule says the body did the action. It does not say the clip is good. Where the
   picture judge and the rule disagree, the sheet is looked at and the wrong one is fixed.

## 4. T2: text to motion

### 4.1 Measure what people ask (first, because everything else is judged by it)

| Work | Kind | Result |
| --- | --- | --- |
| **Coverage exam** (`forge_motion.exam_coverage`, built 20 December). Every action the reader offers on the nine frozen rigs: 113 cells, 559 sentences (the product's sentence and the cell's commonest captions), three tries, 1,677 clips, all kept. Where the exam has a rule, the rule judges. Where it has none, T3's action output judges once it agrees with the rules on the ruled actions (section 5) | builder, then GPU minutes | A pass rate for every action, with its own interval. The headline score of T2 from now on |
| **Movement band.** Foot slide while a foot is planted, jerk, ground contact and drift of in-place actions, measured on the real training clips. A delivered clip is "inside the band" when it is under the real clips' 95th percentile | builder, CPU | One number an exam: the share of delivered clips inside the band |
| **Chance band.** The control recipe twice | GPU 40 minutes | The band every pilot is read against |
| **Learning curve.** The 40,000, 80,000 and 130,000 step checkpoints of the long run on both exams | GPU 35 minutes | Whether more steps still pay, with numbers |
| **An exam that can tell creatures apart from luck** (built 21 December, `exam_coverage --creatures`): three bodies a family, two never trained on, twelve tries an action, 10.5 minutes. Reference: 45 of 58 judged cells deliver at 70% or more; new bodies do as well as the frozen ones | builder, GPU 11 minutes a run | A creature score that is not three draws |
| **Rules for the cells joint paths decide** (21 December, built: `exam_posture.py`, 24 cells). A rule stays only if it accepts 85% of real clips of its action and at most 10% of the family's other actions. Dropped for missing that or for want of clips: crawl, a person's standing up, a quadruped's jump, a dragon's gallop. Saved exams are judged again with `exam_coverage --rescore`, no GPU | reviewer, CPU | 80 of 113 cells judged |
| **Who serves which cell** (21 December). For every body and action: T2 passes, a stored clip exists, or neither. Cells only T2 can serve are reported as their own score | builder, CPU and the coverage tries | The honest size of T2's job in the product |

### 4.2 Data (the main lever)

Target: **no cell of people under 20 distinct performances, no creature cell under 5.** In order of cost:

| Source | What it adds | Kind | First short run |
| --- | --- | --- | --- |
| **Creature animations under a licence the author can give**: Sketchfab's CC BY and CC0 animals by their own makers (hundreds of wolves, horses, dragons), without NoAI tags or Mixamo rigs, each read by a person or the reviewer as on 16 December | The one route to a second and third source animation for a creature's action | the owner's Sketchfab API token, then data worker and reviewer | L0: 50 animals through the filters; count what survives and which actions it fills. L1 on those cells |
| Variants of the one source animation: tempo, reach, strength, side, head carriage, start pose. (Skeleton variants are already in: every creature action is on 16 or more skeletons) | More than one way to do an action | builder | L1 on the thin creature cells |
| Distinct variants of real performances: mirror left and right (captions and prop hands corrected), tempo 85% to 115%, upper body of one clip on the legs of another (block while walking), curved paths | Two to six times the performances in every cell without a new source | builder | L1: one arm each, judged on the thin cells |
| Authored recipes for combat (block, dodge, thrust, cast, hit, die), judged by rule and by T3 | The cells no cleared set holds | reviewer for recipes | L1, with their share of a cell's draws capped at one half |
| T2's own tries that pass the rule, the movement band and T3, for cells still under five performances | A way out of single-performance cells | builder | L1, capped at 30% of a cell's draws, watched for copies |

Creatures, said plainly: almost every creature action has one source animation, so the model can only repeat it. The
published any-skeleton models get their range from Truebones and Mixamo, which are closed to us, and the Objaverse
animals on disk have been read and used as far as their rights allow. So the reader's offer for creatures shrinks to
what passes (4.4), the model card says so, and the ways up are makers' own CC BY animals, variants and authored recipes.

Combat is the weak spot, said plainly: no cleared motion-capture set holds sword and shield fighting. The owner's own
capture is the one open way to change that (section 9).

### 4.3 The model

| Change | Why | First short run | Go when |
| --- | --- | --- | --- |
| **Predict the clean motion, not the flow's velocity** (21 December), with the velocity-space weighting kept, the flow's time drawn from a bell curve, and losses on acceleration and on positions computed from the rotations | The shake is in the model, and settling only hides it. Published runs halve the jerk this way | Built on 21 December (`go t2-any --predict clean`, with `--uniform-time`, `--time-mean`, `--time-sd`, `--accel-loss`). No fine-tune can test it. Two runs from scratch at 40,000 steps beside `t2-falls-0` (same data, same length, about 1.9 hours each: the reference took 111 minutes): the clean motion alone, then with the bell-curve time draw and the acceleration term | Without settling 85% of tries move like real clips (54% today), and coverage is not lower. Then the long run uses it |
| **Tell the model the action, the style, the direction and the speed as tokens beside the sentence.** The action is built (`--action-tokens`, 21 December). **Its L1 failed its bar** (creatures 451 of 696 tries, controls 465 and 459), so it waits; a run from scratch could still try it. The reader already produces them; today they are flattened back into a sentence for CLIP | A closed list cannot be misread. It also gives people controls: slower, to the left, sneaky | L1 from the reference with the new inputs starting at zero | Coverage through tokens beats coverage through known sentences by more than the band |
| **Tie rotations to positions**: a loss on the joint positions computed from the predicted rotations, and on the speed of planted feet | Sliding turns, feet that drift | Inside the run above | Share inside the movement band rises, action pass rate holds |
| **Practise the start of the flow** (21 December). The sentence decides the action in the first fifth of the flow, yet half of training is spent past half way | Read from the model's error, a real weakness of the recipe | L1 done, 8,000 steps: creatures 469 of 696 tries, controls 465 and 459. **No effect shown.** | Only the run from scratch (`t2-cleanbell-0`) can still speak for it |
| **Mix versions and guidance over the tries** (21 December). Two versions of one model fail on different cells | Computed from saved exams: 8 tries from three versions, a quarter with guidance 6 early, deliver 86% of creature requests (50 of 58 cells at 70%), 8 from one version 81% (47) | L0 done | Taken up after the long run, from its own late checkpoints, if the gain holds there |
| **Flow settings**, measured: guidance 3 stays (4.5 is inside the band), 40 steps stay (80 too). A second-order step is not tried | Cheap, standard | done | Closed |
| **Size** (384 wide, 6 deep today) | Only if the curve says so | Read the gap between training and validation loss at 130,000 steps. A small gap with a rising curve means a larger model and more steps. A wide gap means data | L2, two sizes, same steps |

A new text encoder inside T2 was "not planned" on 20 December, because the reader is where language is understood.
That holds for the product. It does not hold for a person who downloads T2 alone, so one run from scratch tries it
(section 2B, R6). The recipe's basics were checked on 21 December and are the usual ones: averaged weights, warm-up,
cosine decay, weight decay, text dropped at random for guidance.

### 4.4 The reader (the front end)

- **Product**: the local 9B stays. Its remaining misreads (a jog for a run, a thrust for a downward strike, a flap for a
  dive) get examples in its instruction, checked on the development sentences. L0, minutes.
- **Stand-alone, for people who download T2**: a small reader that needs no 9B. L0: a classifier on a sentence encoder
  with a free licence instead of CLIP (CPU minutes; go at 85% of new sentences). L1: a model under one billion
  parameters tuned on sentences the 9B has read, which also splits a request into steps (go at 88%, the 9B reads 93%).
- One action list is shared by the reader, T2's tokens, T3's action output and the exam's rules.
- **The reader offers a body only what the model can do for it.** Today the offer comes from the taxonomy, and it
  holds actions with no training performance at all: a dragon's claw, trot, sit and tail swing, a bird's bite and run,
  a serpent's bite, a quadruped's claw and tail swing (counted on 20 December: 113 cells offered on the exam rigs, 27 of
  them with no performance, 37 with one and 41 with five or more). A cell that fails the coverage exam goes to the library's recipe or is
  declined with a reason, until data lifts it.
- **What the reader cannot say yet** (section 2B, measured on 67 open requests): "not known" for an action outside the
  list (R1), a second action at the same time (R2), and the taught detail its fields do not hold (R3).

### 4.5 Delivery

Three tries, T3 picks one (section 5). Planted feet are held with the existing IK solver, then the clip is smoothed over
time no more than it needs (`movement.settle`, in the product since 21 December). Measured on the coverage tries: T2's
samples shake, only 54% move like real clips (jerk, not foot slide); after settling 94% do and the rules pass as before
(74.9% to 75.2%). Left for the model: a smoothness term in training, only if settling is ever not enough.

### 4.6 The long run and the confirmation

One night run of the recipe that passed L2, 130,000 steps or as many as the learning curve supports. Then, once: the
50 reserved sentences and the coverage exam on rigs never used in any pilot.

## 5. T3: the motion judge

T3 becomes one model with three outputs, trained on what it will be handed.

| Output | Trained on | Used for |
| --- | --- | --- |
| **Action**: which of the listed actions the motion shows | The 27,000 labelled training windows, split by performance, and T2's tries that pass their rule | "Does the clip show what was asked" as recognition, with no text vector in the way. Judges the coverage exam where no rule exists. Labels new motion data for T2 |
| **Sound movement**, for every joint and frame and for the clip | Damaged copies of real clips (as today) and T2's tries outside the movement band | Rejecting pops, frozen limbs, slides |
| **Sentence agreement** | Swapped captions and T2's tries judged by rule (built on 20 December: about 2,900 sentences, three tries each) | Actions outside the list |

| Short run | Length | Go when |
| --- | --- | --- |
| Two outputs on swaps alone, and on swaps plus T2's tries | 8,000 steps each, 19 minutes, pick test 1 minute | The arm with tries picks a passing clip in 65% of the disagreeing cases |
| The action output added | the same | Pick at 75%, action named on 85% of real validation windows of unseen performances |
| Held-out actions (turn, wave, land, trot have no tries in training) | read from the same pick test | Pick above 65% on them |
| Agreement with the exam's rules on the ruled actions | the same | 90%. Then it may judge unruled actions in the coverage exam |

**A truth that is not the rules (21 December).** The pick test above is judged by the exam rules, which the product
applies anyway. T3 earns its place where no rule exists, so it is tested there:

| Work | Kind | Go when |
| --- | --- | --- |
| **Picture judge.** Four drawings of a clip, and the local picture model answers "does this show a creature eating?". Checked first on the ruled cells, where the answer is known | builder, GPU minutes | Agreement with the rules of kappa 0.6 in every family. It then labels the unruled cells |
| **300 pairs of tries that differ**, from cells without a rule, judged by the picture judge and, for 100 of them, by a person on the phone review page (20 minutes) | builder, the owner if he wishes | T3's pick agrees on 75% of the pairs |
| **More tries.** Eight in place of three where a request can wait, the sound-movement output as a gate and the action output as the goal | L0 on saved tries | Delivered pass rate rises beyond its interval |

Then L2: 30,000 steps, two seeds, all four lines of section 1. New tries are made from each new T2, so the judge
follows the generator.

T3 also gets a use of its own for people: score any clip on any skeleton and name its action, with a command and
calibration data in the release.

**Where T3 stands, said plainly (21 December night).** It is the weakest of the three. Where an exam rule exists, a
random try passes 75% of the time, T3's pick 80 to 82% and the rule's own pick 88%, so the rule is the better judge
there. T3 has a job in the product only where no rule exists (33 of 113 cells, every action that joins the list, every
request in free words), and it has not been shown to work there. Three tests decide it on 22 December, after the three
trainings in the queue:

| Test | Kind | T3 stays the product's judge when |
| --- | --- | --- |
| Pick on the 24 cells that got a rule on 21 December, which no critic had tries of (`t3-use/pick_new.py`, 1,485 tries) | L0, GPU minutes (stopped on the CPU on 21 December after 170 CPU minutes without a result) | Its pick passes at least 5 points more often than a random try |
| The 300 pairs from cells without a rule, judged by the picture judge and 100 of them by a person | GPU minutes, the owner's 20 minutes if he wishes | It agrees on 75% |
| Name the right sentence of a real clip of an unseen performance among 32 | L0, CPU | Top three in 80% |

If it fails two of the three, the product judges by rule, by the picture judge and by the movement band, and T3 is
released as what it does well: a finder of damaged motion on any skeleton (AUROC 0.94) that also names the action.

## 6. T1: the held-object finder

Rewritten on 21 December (section 2A). The job is easy for a picture model and was made hard by asking a point network
to learn it from clean statues, then testing it on wrong labels.

**The answer in the product is the picture teacher.** The fused character is drawn from several sides, the picture
model boxes each item the brief names, SAM 2.1 turns each box into a pixel mask, and a vertex is the item when it lies
in the mask in at least half of the views that see it. By eye this is right on 9 of the 10 characters tried. On the GPU it
should take 20 to 30 seconds a character (an estimate; the first try ran on the CPU). **T1 is its student**: the same answer in under a second, from geometry
alone, for people who have no picture model, and a second opinion inside the product.

| Line | What | First short run | Go when |
| --- | --- | --- | --- |
| **A test that can be trusted** | 40 new fused characters (swords, staffs, daggers, spears, axes, hammers, shields, two items, bows, capes, empty hands). Truth from geometry and by hand, never from the masks it judges, every character looked at. The bar of section 1 | Generated tonight | Sheets of all 40 checked |
| **A better teacher** | Built on 21 December: eight views, boxes, SAM 2.1 masks, two views must agree, then a second look from twelve new angles whose masks vote too (`teacher/lift4.py`, `new.py`). Open: drawing from the mesh with a face-id buffer, a second box source, GeoSAM2, and only if the 40 ask for them | L0 on eleven old characters: 11 of 11 | The teacher passes 36 of the 40 |
| **Never guess** | "Nothing held" when no view has a box. "Not sure" when fewer than half of the views agree, the vote is close, or T1 and the teacher disagree. The product then makes the item apart | L0 on the 40 (ten of them hold nothing or wear a cape) | No wrong answer delivered |
| **The student** | T1 trained on generated characters labelled by the teacher (the 40 stay out), beside the statues with exact labels. The rig's hand and forearm distances and the brief's item kind as inputs | L1: 8,000 steps on the first 100 teacher-labelled characters, with and without the inputs | T1 alone passes 30 of 40; with the teacher 36 |
| **Wired in** | Built on 21 December: `held_item_finder.py`, D4's `held_items = "finder"`, off by default. On two bench characters rigged both ways the guess bends 48% of a shield's points and 92% of a staff's in a strike, the finder's none | the 40, then one live run | On by default when the 40 pass and a live run's sword does not bend |

Not planned: any 3D part segmenter with a non-commercial or territory-limited licence (section 2A). Optional, the
owner's call: SAM 3, which takes the word "sword" directly and returns a presence score. Its weights are gated and its
licence is Meta's own (not Apache or MIT; it travels with any redistribution).

## 7. How the three work together

- The **reader** turns a request into listed actions. **T2** makes three tries for each. **T3** drops tries that do not
  move soundly and picks the one that shows the action. The exam rule, where there is one, has the last word.
- **T3** labels new motion for T2's data and judges T2's own tries before they are used for a thin cell.
- **T1** keeps a held weapon in one piece, so T2's strikes and blocks are seen on a sword that does not bend.
- One action list, one set of exam rigs and one set of reserved sentences serve all of it.

## 8. Order, GPU time and dates

**Timetable of 21 December 22:40** (after the reach check, section 2B). It replaces the table below it, which is kept
as the record. The GPU runs back to back. Times are estimates from measured runs.

| When | GPU | GPU hours | Without the GPU (same time) | Section |
| --- | --- | --- | --- | --- |
| **Night 21 to 22**, to about 02:30 | T1's test characters 11 to 40 (7 to 8 minutes each) | 3.9 | Done: this plan, the open requests, the exam that asks as the product does | 6 |
| to about 05:30 | The teacher on the 40 (0.7). The open requests through the 9B and the product (0.3). Reference, a control and the older 130,000-step run asked correctly on both exams (1.4). The picture judge twice (0.7) | 3.1 | | 6, 2B, 4.1, 5 |
| to about 10:30 | T2 predicting the clean motion, two runs with coverage, movement and creatures | 5 | Morning: truth marks for the 40 characters, T1's score against 36 of 40 | 4.3, 6 |
| **22 Dec**, to about 16:30 | T3: new tries, three trainings, pick tests. Its three deciding tests | 6 | "Not known" (R1), a second action with the splice (R2), nearest taught sentence (R3), the ways exam and the five-wordings exam, twelve gesture recipes (R4) | 5, 2B, 3A |
| to about 19:00 | Short runs of what was built: R2 and R3 (0.5), wording band and R5 (1), gestures (1) | 2.5 | The finder on by default if the 40 pass, one live character. 300 pairs for T3 | 2B, 6 |
| **Night 22 to 23** | The long T2 run **if it earned the night**: the older 130,000-step run beats the 40,000-step reference by more than the controls' spread on the correctly asked exams. If not: the text encoder from scratch (R6, 2.5) and 40,000-step runs of what passed its short run | 7 | | 4.6, 2B |
| **23 Dec** | Confirmation once (reserved sentences, new creature bodies, a fresh open set) and the use tests | 2 | The owner's look at about 40 clips. Release folders and model cards | 3A |
| | **Still to run** | **about 29** | | |

Used by 21 December 22:40: 20.2 hours in all, about 13 of them since this plan. With 29 more that is about 42 of the
45 to 50 planned. Dropped to pay for the reach work: the stand-alone T1 student (6 hours), because the picture teacher
is the product's answer. It returns only if the owner wants a T1 that runs without a picture model.

Earlier timetable (21 December 16:40), for the record. Times come
from measured runs (T2 40,000 steps 111 minutes, a coverage exam 17, a fine-tune 15, T3 30,000 steps 70 to 100, a
character 8 to 16) and are estimates. The gates are fixed, the dates move with the results.

| When | GPU | GPU hours | Without the GPU (same time) | Section |
| --- | --- | --- | --- | --- |
| **21 Dec**, to about 19:00 | The last T2 short runs. The corrected captions beside their control, with a left and right test | 2.5 | Done: rules for 24 cells, creatures' exam, direction and speed, T1's labels | 4.1, 4.3 |
| **Night 1**, to about 05:30 | T1's 40 test characters | 5 to 11 | Eleven creature cells that never pass: recipes and variants for hit, turn, sit, trot, eat. The stored dragon walk in place remade | 6, 4.2 |
| then to about 10:00 | T2 predicting the clean motion, two runs, with coverage, movement and the creatures' exam | 5 | Truth labels and sheets for T1's characters as they arrive | 4.3, 6 |
| **22 Dec**, to about 15:00 | T3 at 30,000 steps, two seeds and a control | 4 to 5 | The better teacher, step by step (more views, hand close-ups, second box source, graph cut, GeoSAM2), with "nothing held" and "not sure" | 5, 6 |
| **22 Dec**, afternoon | T2 with the creature variants (short run). Picture judge checked on the ruled cells. Eight tries in place of three | 3 | Table of who serves which cell. Action, style, direction and speed tokens. 300 pairs for T3 | 4.2, 4.1, 5 |
| **Night 2** | The long T2 run, on the prediction target and the data that passed. If neither passed, the reference recipe | 7 | Teacher labels for the student's training characters | 4.6, 6 |
| **23 Dec** | Student T1, with and without rig and brief inputs. New T2 tries for T3. Confirmation once: reserved sentences, rigs never trained on, the 40 characters | 6 | The combined T1 answer wired into `welds.carried_pieces`, one live strike checked | 6, 5, 4.6 |
| | **Still to run** (from 17:45) | **about 32 to 40** | | |

Used by 21 December 16:36: 14.4 hours in all, 7.3 of them since this plan. With what is left that is 39 to 46 of the 45 to 50
planned. More T1 training characters than the student's first 100 would not fit and need the owner's word.

No single run is longer than one night. The two clean-motion runs are the one exception to "short first": no short
fine-tune can test a change of what the network predicts.

## 9. What could stop a line, and what waits for the owner

- **Combat data.** If authored recipes and variants do not lift block, dodge, thrust, cast, hit and die to 70%, the
  model will be honest about it in its card. What is left is the owner's own capture from phone video. The Universal
  Animation Library's clips are the library's own (39 of 43 are already in), and the BONES-SEED licence bars
  generative motion models and redistribution (read on 21 December).
- **T3's pick stays near chance after tries and the action output.** Then the product keeps the exam rules as the only
  judge, and T3 is released as a damage detector and action namer only.
- **T1's teacher fails on thin swords too.** Then a fused character with a thin weapon is always sent to "make the
  weapon apart", and T1 is released for the cases it passes, with the misses named.
- **Power.** Every job that samples now waits at the guard's pause and paces itself to 425 W. Until 20 December only
  the trainers did.

## 10. Who does what

| Work | Who |
| --- | --- |
| Targets, bands, go rules, label and action-list decisions, recipes for combat, reading each short run | reviewer |
| Coverage exam, movement band, variants, tokens, losses, T3's action output, teacher lift, T1 inputs, queue jobs | builder, to this plan |
| Converting the cleared sets by the runbooks of [the data plan](../data-curation-plan.md) | data worker, reviewer pass after |
