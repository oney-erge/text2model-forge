# Making T1, T2 and T3 useful for people

Plan of 20 December 2026, revised by the interim check of 21 December (section 2A), by the reach check of that night (section 2B: what a person can ask, section 3A: how it is tested) and by the **full re-evaluation of 22 December (section 2C: what each model is for and whether its numbers can be trusted; section 8: the timetable)**. Read 2C first, then 2A and 2B. It replaces the "next experiment" column of the training table in [the plan](../plan.md) and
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

**Standing on 23 December, 14:00, after the end-to-end pass** (section 2D; [the training log](../training-log.md) has the numbers):

| Model | What it is for | Shown | Not shown | Next |
| --- | --- | --- | --- | --- |
| **T1** | A held item stays rigid when the character is rigged. On Hugging Face: the finder as a tool | 35 of the 37 characters already seen, never over 0.6% of a body | The same on characters nobody has looked at | Twelve fresh characters (10 must pass), then on by default and one live strike |
| **T2** | Text to motion on a person's own skeleton, and typed requests in the product | `t2-core-0`: people 253 of 280 requests within three tries, 632 of 840 single tries; creatures 199 of 264 tries. 84% of delivered people's clips have no measured fault (73% before the planting was repaired). A request gets a passing clip without a fault in 232 of 280 cases | Game actions: a hit reaction 5 of 36 tries, death 20 of 72 in the product's exam, block, dodge, cast and shoot never judged, each learned from 4 to 14 hand-made clips. Dance: a joint thrown in one frame in 42 of 48 clips. 14 of people's 36 actions have no rule | Release checks of `t2-core-0`, then the release. More data for game actions is the next lever, not more steps |
| **T2, 24 December** | The same, with 601 recordings for details | People 266 of 280 requests and creatures 174 of 202 without a fault, the model alone; 1,191 of 1,212 recordings whole on new bodies | Creatures have no recordings; birds 37 of 51; 193 of 268 requests get exactly the asked detail | Release. No more training on this recipe |
| **T3** | Nothing as a trained model | The measured checker (`forge-motion check`) finds a limb that stops (90%), shaking (58%), leaps, a body under the floor; it now picks among T2's tries | A trained critic that finds real faults (31% at best) | No training. The checker is released with T2 |

**Standing on 22 December, 15:30, after the full re-evaluation** (section 2C; the tables under it are the record):

| Model | What it is for | Shown | Not shown | Next |
| --- | --- | --- | --- | --- |
| **T1** | In the product: a held item stays rigid when the character is rigged. On Hugging Face: the finder as a tool, there is no trained T1 to upload | 31 of 37 new characters, never over 0.6% of a body taken. Every sword, staff, axe and bow | Its line of 36 of 40: missed. Shields (half found on two of three), a lance and a mace refused, a broken club | A graph cut after the vote, twelve characters made fresh for the kinds that failed, then on by default and one live strike |
| **T2** | In the product: four base clips and typed requests on the one 21-bone skeleton, where no stored clip fits. On Hugging Face: text to motion on a person's own skeleton | By eye 16 of 16 passing clips show the action. Old exam, rules not yet repaired: 96% of requests within three tries on the product's skeleton, 84% of single tries. A stranger's skeleton 70%, and 91% when the sampler leaves fingers and floor bone out | The score under repaired rules. 14 of people's 36 actions, never judged. Creatures beyond about four real draws a cell. The product's own four clips | Rules repaired and every saved exam judged again (no GPU). The sampler on the core body. Skeleton copies in the data. One release run |
| **T3** | Nothing in the product today. On Hugging Face: a checker of motion | Finds damaged copies of real clips (AUROC 0.94). Names the action of 81% of real clips | That it picks a better try than chance. That it finds real faults | No training. Two short tests, then released as a checker with a command |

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

## 2C. Full re-evaluation, 22 December: what each model is for, and whether its numbers can be trusted

The owner's question before more GPU hours go in: read the results, the models, the inputs and the tests again, from
what the product and a person on Hugging Face need. Three checks were made. The product's code was read for where the
three models are called. Every exam was read by a reviewer who had not built it, and its main claims were then
reproduced. The reviewer looked at 62 exam clips of the reference T2 and at every T1 answer. Evidence:
`t2mf-p5/skeleton-size`, `t2mf-p5/teacher/truth`, and [the training log](../training-log.md), 22 December.

**The short answer.** T1 is close and its test is sound. T2 works, but its headline numbers are too kind and say
nothing about the skeleton a stranger brings; its two largest gaps are in the data and in the exam rules, not in the
recipe. T3 has no user and no test that shows it picks better than chance. About 21 GPU hours of queued long runs had
not earned their place and were taken out.

### What the product needs, read from the code

| Fact | Where | What follows |
| --- | --- | --- |
| **The product rigs people only, on one fixed skeleton of 21 bones.** Any other anatomy is refused at rigging | `studio_pipeline._run_d4`; `blender_worker.SHORT_BIPED_BONES` | Creatures, and skeletons with fingers, matter only to people who use T2 by itself. Inside the product T2 is judged on the 21-bone skeleton |
| The motion stage makes four clips (idle, walk, attack, death, with the held item) and the requests a person types. T2 is tried only when `motion_model_run` is set, and it is empty by default. A stored clip wins a tie, and T2 is offered only for an action that has an exam rule | `studio_motion.py`, `animate.py`, `direct.py`; `base.toml`, stage D7 | T2's place in the product is small: the four base clips, styles, and typed requests where no stored clip fits. 14 of people's 36 actions have no rule, so T2 never serves them (block, dodge, cast, shoot, throw are among them) |
| **T3 is called nowhere in the product** | no call under `src/`; `studio_motion.directed` passes no critic | T3 has no user today |
| The held-item finder runs at rigging when `held_items = "finder"`. The default is the old guess. The trained point network T1 is called nowhere | `resources/adapters/held_item_finder.py`; `base.toml`, stage D4 | In the product "T1" is the picture pipeline (the local picture model, then SAM 2.1) |
| No exam asks what the product asks. The motion stage says "A warrior swings a weapon down." with the held item; the exams say "A person ..." with empty hands | `studio_motion.VERBS`, `subject_of` | A product exam: the four base clips for every character type and held item, on the 21-bone skeleton |

### T2: what was found

| Finding | Evidence | What changes |
| --- | --- | --- |
| **The skeleton decides more than any recipe change did.** On people's judged actions the reference passes 84% of tries on the product's 21-bone skeleton, 81% and 71% on the two 20-to-22-bone bodies, and **60% on the 65-bone mannequin with fingers**. Requests answered within three tries: 96%, 94%, 90% and **70%**. Both controls say the same (57 and 58% on the mannequin). Every change tried at 8,000 steps moved the total by less than 3 points | `t2-falls-0/exam/coverage-rescored.json` by rig | Every score is reported by skeleton. The mannequin is what a stranger brings, so it is the stand-alone score |
| **In the training data the skeleton tells the action.** Of people's 21,020 windows, 3,303 are on skeletons of 56 bones or more, and 2,285 of those are standing or turning. On those skeletons there is no backward walk, side step, jog or pick-up at all, one jump performance, 14 windows of kicks, 7 of punches, 1 of a wave. Jog exists only on the 26-to-55-bone skeletons of one source. Every cache of this study holds each clip on its own skeleton only (`retarget_per_window` 0) | counted in `cache-falls/index.json`; `go.py`, `--release` | The model learned "a skeleton with fingers stands". By eye the mannequin's failures are standing still (jump, kick, dodge, swim). **The cure is in the data: every performance also on other kinds of skeleton** (with and without fingers, with and without a floor bone), which the cache builder could do before the release recipe turned it off |
| The same question on the mannequin with its fingers taken off, and without its floor bone | `t2mf-p5/skeleton-size/result.json` (L0, 8 GPU minutes, same sentences, seeds and rules). As it is: 124 of 207 tries (60%), 48 of 69 requests. Without fingers: 142 (69%), 55. **Without fingers and without the floor bone: 155 (75%), 63 of 69 requests (91%).** Floor bone gone, fingers kept: 139 (67%), 55. Jump goes from 1 to 11 of 12 and a kick from 2 to 11 when the fingers go; the side step from 0 to 12 of 12 when the floor bone goes. Sit and crouch lose the passes the faulty rule gave them (12 to 8, 6 to 3) | **The sampler works on the body without fingers and floor bone and hands the motion back to the whole skeleton, fingers at rest. No training.** A stranger's skeleton then stands with the others (90 to 96%). The data cure still goes into the release run, so that the model does not lean on the trick. Still weak on that body: a downward strike 3 of 12, a hit reaction 0 of 9, a jog 5 of 12 |
| **14 of people's 36 actions have never been judged**, and they hold what a game needs: block, dodge, cast, shoot, shoot a bow, throw, pick up, climb, crawl, dance, gesture, roar, stand up, swim. One try of each, looked at: ten show the action, dodge and swim stand still, block and climb do not show it | the reviewer's sheets, `scratchpad/look` | The 87% is a score of 22 actions. Rules or the picture judge for the 14, and the model card names what was never judged |
| **Exam rules can be passed by a clip that shows nothing.** A body that never moves passes a creature's walk forward (four of five families) and, on the mannequin, sit and crouch (the rule reads the height of a bone that sits on the floor). One degree of noise a frame on a still body passes thrust, punch, kick and claw on all four people's skeletons; four degrees add strike, run and walking on the spot. T2's samples shake | `scratchpad/verify_b.py`, `verify_c.py` | Each rule must fail five empty clips (still, shaking a little, shaking more, sliding, spinning) before it is used. Heights are read from the body's own standing pose, not from a ground at zero. All saved exams are judged again; no GPU |
| The rules err the other way too. Of 12 failing people's clips looked at, four show the action (a walk, a sit, a jog, a wave). All 16 passing clips looked at show it | the same sheets | The picture judge is checked first on real clips, then used as the second opinion on a sample of every exam |
| **Twelve creature tries are about four.** The sampler's noise depends on the seed and the bone count, and a family's three bodies share the count: the same seed on another body agrees in 93% of the mixed cases, another seed in 47%. Between the reference and its control 44 tries were gained and 50 lost | `coverage-creatures.json` of both | The creature score's chance band is about 40 tries wide, not 10. The action token (451) and early guidance (482) were inside it. No creature claim rests on "new bodies do as well" |
| **"Pass" meant three things.** People's 241 of 276 (87%) is "any of three tries". Two of three is 215 (78%). A single try passes 613 of 828 (74%). The "146 of 156" for new wording is any of three; that exam's own count is 125, and its 156 sentences are 75 different ones on four skeletons | recomputed from the exam files | One definition everywhere: **a request is answered when one of three tries passes, and the share of single tries is given beside it** |
| The exam judges the raw sample; the product judges the clip after its feet are planted and it is settled | `exam_coverage.py`; `animate.py` | The exam judges what is delivered |
| The two runs that predict the clean motion (5 hours) train on the captions with the wrong turn sides, so neither could be released, and what they would cure (shake) is already cured in delivery. The 130,000-step run (7 hours) is known to add 5 of 156 sentences through the reader | queue of 22 December; section 2A | Taken out of the queue. Clean prediction gets a 10,000-step try beside the reference's own 10,000-step checkpoint (30 minutes), and is used in the release run only if the shake halves there |

### T3: what was found

- The product never calls it. Its one job would be to judge where no rule exists, which is where T2 is not offered today.
- Its short runs did not meet their lines (pick at 75%, action named on 85% of real clips: 70% and 81%), so by this
  plan's own rule the three 30,000-step runs (6 hours) had not earned their place. **Taken out of the queue.**
- "63% against 57% on cells it never trained on" (this morning) is not evidence. The 160 cases pool five versions of
  one T2 that agree in 75% of tries, so they are about 32 cases, and the 6 points are under one standard error. Its
  training tries also come from the same T2 and the same sentences as the test. The claim is withdrawn.
- What it does well is unchanged: it finds damaged motion on any skeleton (AUROC 0.94 on damaged copies of real clips)
  and names the action of 81% of real clips. Nobody has yet tried it on real faults: T2's tries outside the movement
  band, and motion carried to a skeleton it does not fit.

**Decision.** No T3 training until it has a job it is shown to do. Two short tests decide: the picture judge on real
clips (queued; if it passes, it judges unruled actions in the product, and T3 does not need to), and T3's
sound-movement output on real faults (GPU minutes). T3 is then released as what it is: a checker that scores a clip,
marks the joint and frame that pops, and names the action, with a command.

### T1: what was found

- **31 of the 37 characters scored pass. The line was 36 of 40 and at most 34 can still pass, so the line is missed.** It never took more than 0.6% of a body, and at least 84% of what it took was the item, so it does no harm where it is wrong. The six: two shields half found (69 and 67% of the character's items), a club the generator made in three pieces (59%), a dagger at 88%, and a lance and a long mace answered "not sure" (safe: the product keeps its old guess). Passed: 7 of 7 swords, 6 of 6 staffs, 3 of 4 daggers, 3 of 4 spears and lances, 4 of 4 axes, the hammer, both bows, 1 of 3 sword-and-shield, and all 4 who hold nothing. Three are open: one lost its shins when it was made, and two got no mesh and are being made again (`teacher/score.py`, `truth/marks.json`)**
- Both misses are a shield of which the finder took the half that faces the front. A staff, sword, axe, spear, hammer,
  dagger or bow has not been missed once. The cure to try is a graph cut on the mesh after the vote (section 6 lists it),
  built on the old characters and then confirmed on shield characters made fresh, because the 40 have now been looked at.
- The test itself had three faults this morning, all in the study's script and none in the product: it stopped on
  nine characters whose colours are stored as a texture, it read a broken leftover mesh for one character, and it could
  not pass a character who holds nothing. All were fixed before a score was read. The answer key for characters 15 to
  40 was marked before their answers were opened.
- **There is no trained T1 to upload.** The product's answer is a pipeline of two models that are not ours. The 113
  characters on disk are too few and too alike to teach a student (40 of them are the test). So "T1" on Hugging Face
  is either the finder as a tool (code, a command, the test's result), or a student trained on about 300 newly made
  characters (about 45 GPU hours to make and label). The plan takes the first; the second is the owner's call.

### Release: what a stranger needs before any of this is useful

| Model | Missing | Kind of work |
| --- | --- | --- |
| **T2** | A way in for a person's own skeleton (BVH or GLB; today only the Forge's own JSON), and BVH or a skinned GLB out. The small reader inside the bundle and reachable from the command. The CLIP module in the `motion` extra. `movement_band.json` in the package (without it settling silently does nothing). Fingers given their rest pose when the model was not asked for them. A model card with the score by skeleton and the actions never judged | builder, CPU |
| **T3** | A command that scores a clip. Weights and the statistics it needs as one portable folder. A threshold with its false-alarm rate | builder, CPU |
| **T1** | The finder's command with its two models named and where to get them, the test's result, and what it misses | builder, CPU |

### What is no longer planned, and why

A text encoder from scratch (R6): the reader in front of T2 lifts new wording from 46% to 73 to 80% (two of three
tries), so the reader ships with T2 and the encoder stays. More sampler settings, more weighting pilots, the action
token: four changes in a row inside the band. The long run as a goal: one release run, as long as its own checkpoints
say is worth it, on the data that passed.

## 2D. End-to-end pass, 23 December: what was plainly wrong

The owner's question after the release run: is something obviously wrong, in the engine, the inputs, the data or the tests. The run's
samples, what delivery makes of them, the training data by action and the rules on real clips were read again. Evidence:
`t2mf-p5/rules2` (`pops.py`, `pops_steps.py`, `plant_debug.py`, `sound.py`, `stiff.py`) and the training log of that day.

| Where | What was wrong | Evidence | What changed |
| --- | --- | --- | --- |
| **Engine: foot planting** (`ik.plant_contacts`, every delivered clip goes through it) | It threw a foot across a stride in one frame, and it pulled bent legs dead straight and held them | A limb that leaps: 77 of 1,320 samples, 302 after planting. A knee at its limit for 0.5 to 2 s: 0 samples, 175 delivered clips | Four repairs with tests. Delivered people's clips without a measured fault 964 to 1,109 of 1,320 |
| **Tests** | No rule looked for a leap, and the exam's pass said nothing about faults in a passing clip | 105 delivered clips with a leap passed unseen; of 632 passing people's tries 72 carry a fault | `check.leaps`; every judged exam counts leaps; **a passing try without a fault** is the number given beside the pass |
| **Engine: the pick** | The first passing try was handed over | A fault in the first passing try in about one request in eight, with a clean one among the three | The checker picks among the tries (`check.soundest`) |
| **Data** | Game actions are a handful of hand-made clips | Hit reaction 11 performances, die 14, block 7, shoot 4, cast 9, dodge 10; walks and jumps 400 to 2,100. The rules pass 80 to 98% of real clips of these actions, so the miss is the model's | No step count cures it. Options, cheapest first: more free game-animation packs carried to the training skeletons; falls, knock-backs and deaths made by a rag-doll simulation on our own skeletons (no licence question, any number); the owner's word on the two packs still open |
| **Data: dance** | T2 throws a joint in one frame in 42 of 48 dance clips | The flips of the dance source (1,032 of its 1,247 windows), learned before the repair | The repaired data is in `cache-steady`. 8,000 steps of fine-tuning took 9 of the 42 away and nothing a user gets changed, so the second fine-tune was dropped; a run from the start on the repaired data is the cure, with the next data |
| **Model** | Soft, short actions: kick 46% of tries, jog 48%, turn 48%, with enough data | The rules pass 80 to 90% of real clips | Not solved. Named on the model card. Three tries and the pick answer 12 to 14 of 16 requests |
| **Run safety** | The character maker ran outside the power ceiling and, with ComfyUI, took Windows' memory to 0.9 GiB | Training log | Hook, pacing and the maker repaired; the maker stops after the mesh |
| **Engine: delivery** (found 14:00 to 14:35) | A jog's path was turned round by up to 180 degrees; a joint thrown in one frame went through as it was; the checker asked a flying bird for the floor | Jog 34 of 48 as sampled, 23 delivered. 118 samples with a thrown joint. 17 of 18 dive and flap clips flagged | A path is turned by 25 degrees at most; a thrown joint is eased over six frames; the floor is not asked of flight. People's clips without a fault 1,130 of 1,320, passing tries 644 of 840 |
| **Data: faults in the training windows** | The checker finds a joint thrown in one frame in 756 people's windows and a leap in 413, 192 of them made by our own generator's foot planting | `rules2/datacheck.py` | `cache-clean` leaves 784 training windows out; `t2-clean-0` trains on it from the start, with a gate at 10,000 steps and a bar written first |

**What this means for the hours left** (changed at 14:00, when the owner gave 5 GPU hours): the fine-tune moved nothing a user sees, so
no more fine-tuning. One run from the start on the cleaned data (`t2-clean-0`, 2.2 hours with its gate), T1's twelve fresh characters, and the
release checks of whichever model wins.

## 2E. Making T2 great: the plan of 24 December, night (read this first)

**Result, 26 December.** The model of people of this plan is trained (55 million parameters, 30,000 steps, about 118 hours of lessons on one body) and is in the package. By eye 58 of 60 clips look
right on five characters with the body of a person (38 of 60 before), 47 of 56 for 14 more requests, and 10 of 12 at first look on a new character (12 of 12 after the hips were repaired). The faults found by eye on the way (six at noon, ten at 13:00, the tipped
hips at 15:30) all lay between the model and the character and are repaired in the product. The numbers, the misses and what stays weak are in the [training log](../training-log.md).

The owner's words: T2 "feels a little bit miserable". Seen in rendered clips on free characters he is right: a walk with the hands held in front, a soft punch, an awkward sit.

**What was measured tonight.** Hands of a plain walk, in body heights (`t2mf-p5/recordings/plain_arms.py`, `walk_tries.py`):

| | How far each hand swings (median) | How far out from the hips |
|---|---|---|
| The 668 plain walks T2 was taught with | 0.18 | 0.18 |
| T2 on the body its motion is made on now (a Forge body, arms lowered at rest), 12 tries | **0.04** | 0.03 to 0.31 |
| The same model on three RoboMoCap skeletons (arms straight out at rest), 4 tries each | **0.07, 0.19, 0.16, 0.14** | 0.07 to 0.18 |

So the model did learn the walk, and only on bodies like those of its recordings. 14,292 of the 21,020 clips of people rest with the arms straight out, 4,385 with them lowered by more than half. No rule looks at the arms, so no
exam showed it. Two guesses of mine were wrong: the plain walks are not polluted by styled ones (91% have arms that hang and swing), and guidance is not the cause (1.5 and 3.0 give the same).

| Step | What | How we know it worked | Cost |
|---|---|---|---|
| **A. The right body: done, 22:15** | People's motion is made on a RoboMoCap skeleton, kept in the bundle, and moved over as now; a run on a Forge body, a dance on an AIST++ one | A plain walk swings the hands by 0.12 or more in 3 of 4 tries. Then the rendered clips of the same requests side by side | no GPU |
| **B. A judge of looks** | Arms, trunk and head are compared with what real clips of the action do, and the try nearest to them is taken. Only if that is not enough, the local vision model looks at rendered tries | On the clips marked by eye on 24 December it names the visibly wrong ones and refuses at most one in ten of the right ones | no GPU, or minutes |
| **C. One exam by eye: first pass done, 38 of 72 right** (30 before run and dance had their own bodies; 38 of 60 without the cartoon figure) | Six characters of other makers, twelve requests, one sheet each, marked right or wrong before any rule is read. This is the number that is quoted | It exists, and A and B are measured on it | no GPU |
| **D. Better lessons, then one run** | Every skeleton shown to the model in one common rest pose. Punch, kick and wave split by what the clip shows (186 of 241 punches share one sentence, 190 of 306 kicks, 82 of 87 waves). The 32 drawn walks with still arms left out | Beats A + B on C by five requests or more. Checks at 10 and 30 minutes; stop at the first miss | about 4 GPU hours |
| **E. A strong teacher** | NVIDIA's Kimodo: first 200 clips beside T2's, judged by eye. Then either an option in the Forge for people, or T2 taught with its clips | Clearly better than A + B on C | about 1 GPU hour for the 200 clips; the rest is estimated from them |

**Changed at 22:45: step D becomes "a new model for people, on one body and with all our data" (D2), and it comes before E.** The owner: "get much more data, a larger scale, so it works this time".

- **The data was on the disk.** RoboMoCap holds 194 hours; 11,341 converted takes, **121.6 hours**, 14 performers, went onto one body in 12 seconds (`t2mf-p5/people/pack.py`). T2 was taught with 8,211 four-second windows of it, 9 hours at most. It
  holds minutes of each weak action from each performer: punches, front and side kicks, dodges, sitting on a chair and on the floor, turning on call, jogging, sprinting, lunges, swings of a bat, a club and a racket, free dance.
- **One body.** People's motion is made on one body and moved over (step A), so the model need not know any other. A frame is one token and not one token a joint: 120 for a clip and not 2,640. The same GPU hour shows it many times more clips.
- **Words.** Each window carries what was asked of the performer and what is measured in it (direction, speed, turn). Other sources go onto the same body: AIST++ dances, sword and weapon clips of Mesh2Motion and KayKit, 100STYLE, CMU.
- **Gates.** 10 minutes: the loss falls and a plain walk swings its arms by 0.12 or more. 30 to 40 minutes: eight weak and strong requests in rendered clips beside today's T2. Stop at the first miss. Then the whole run, then the exam by eye with
  one new character. It is kept only if it beats 38 of 60. About 4 GPU hours in all, under the guard, one job at a time.
- Creatures stay with today's T2.

**The run of 25 December, prepared on the 24th at 23:20 (no GPU used tonight, by the owner's word).** Everything is in `t2mf-p5/people/`; it starts with `python go.py --hours 6` (add `--kimodo` for the blend) after the owner has lifted the guard's STOP and `PAUSE` is removed.

| When | What | Goes on only if |
|---|---|---|
| before | Kimodo makes 5,248 clips of 71 actions that our recordings lack (sword fights, hits, falls, spells), about 1 GPU hour, estimated. Each is moved onto the body and kept only without a measured fault | Llama 3 is on the disk |
| 20 min | A checkpoint is asked 26 actions, eight tries each, and measured (`judge.py`, on the processor) | 80 of 208 tries show the action |
| 1 h | the same, and the sheet is looked at | 125 of 208 |
| 2.5 h | the same, and the exam's requests rendered on the ranger and the mannequin beside today's T2 | 150 of 208 and better by eye |
| 6 h | the end: exam by eye, six characters and two that no choice was made on (a paramedic, a wizard) | kept if it beats 38 of 60 |
| up to 10 h | four more hours | only if the last two hours still helped |

- **Why 6 hours.** 54 M parameters, 120 frames a clip: 3 to 5 million clips an hour by calculation, not yet measured on the card. 6 hours show it 18 to 30 million clips; MDM's published recipe, 600,000 steps of 64 clips, is 38 million (from memory, not looked up again). T2's whole training was 0.2 million.
- **First proof, on the processor (a 7 M copy, 30 minutes, 14 kinds of motion):** the motion is natural (a walk's hands swing by 0.18, as in real walks), but the words barely reach it: 24 of 56 tries show what was asked, left and right punches come out
  the same, "stands still" walks. A few huge numbers in CLIP's word vectors drown the rest. Repaired (every number on one scale, and an own table of 362 words); **the proof is repeated before the run, and the run waits for it.**
- **Looked at before the run:** about 100 labelled windows of 50 tasks. Found and mended: kicks and punches named after the wrong side, broken first frames, standing between two tries sold as running, normal walks called slow. The judge was set on real recordings.

**Started on 25 December at 11:00.** The repeated proof reached 48 of 56 after one more repair, the early noise levels (training log, 25 December, 11:00). The compiled model makes 3.1 steps of 512 clips a second at 370 W, 5.7 million clips an hour.
The network, its frames, its training draw and its sampler are in the repository (`forge_motion/people.py`); `python -m forge_motion.people` puts a checkpoint into a bundle, and the bundle then asks it for people whose motion is moved over from the known body.
The training loop is `forge_motion/people_train.py`; its mirror and its learning rate were compared with those of the run and are the same. Still outside the repository: the preparation of the data.

**E, the blend with Kimodo.** The owner has accepted the licences and wants it. Its text encoder is Meta's Llama 3 8B: gated, so the PC needs his Hugging Face login (`hf auth login`). NVIDIA's code, weights and adapters are here and tested; only that download is missing. Its licence also says that an AI model made with "Llama Materials" and then distributed must have a name that begins with
"Llama 3" (1.b.i). That could reach a T2 taught with Kimodo's clips. Its skeleton (SOMA-X) and code are Apache 2.0.

**Kimodo's licence, read on 24 December** (NVIDIA Open Model License, version of 24 October 2025). Commercial use is allowed. "NVIDIA claims no ownership rights in outputs" (2.4), and "an output is not a Derivative Model" (1.1). No clause
forbids teaching another model with outputs; the one clause about it is for Cosmos models. Not settled: whether a student counts as "based on the Model"; the licences of its SOMA skeleton and of its text encoder; the
card of version 1.2. The SMPL-X variant is for research only and is not used. It makes up to 10 s at 30 frames a second for people only.

**Order.** A, B and C on the processor, in this order. D and E wait for the owner's yes to the GPU and for the card to be free. E's 200 clips come before D's run: if the teacher is far better, D is not worth its hours.

**Not covered:** animals of other makers and cartoon figures. Nothing above helps them, because there is no data for them.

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
8. **A rule is tried on empty clips before it judges** (22 December). A body that never moves, one that shakes by one and by four degrees a frame,
   one that slides and one that spins must each fail it (standing idle may pass the first). Heights are read from the body's own standing
   pose, never from a ground at zero or from a bone that sits on the floor.
9. **The exam judges what is delivered**: feet planted and settled, as the product does before it judges.
10. **"Pass" has one meaning.** A request is answered when one of three tries passes, and the share of single tries stands beside it.
11. **Every score is given by skeleton.** The stand-alone score is the one on the skeleton with fingers; the product's score is the one on its 21 bones.
12. **Tries that share their noise count once.** Bodies of one family with the same seed are one draw. The chance band is read from the tries that
    flip between a run and its control (creatures: about 20 tries each way, of 696).
13. **A judge is tested on tries of a model and of sentences it did not train on**, and versions of one model pooled together count once.
14. **The reviewer looks.** Every exam report carries twenty passing and twenty failing clips drawn at random, and says for how many the eye agrees.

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

**What is left, 23 December 22:50.** Nothing is queued: the owner's 5 GPU hours are used, T1 passed, and `t2-core-0` is packaged with its reader, a second reader
for untaught requests, its credits and its card (`t2mf-p5/release-t2/bundle`, `release-t1`). What would make the three better next, with what each needs:

| What | Why | Needs |
| --- | --- | --- |
| A better small reader, or the 9B as the reader by default where Ollama is there | On reserved wording every miss was a misread sentence; read right, T2 answered 76 of 76 | The 9B route exists (`--reader-model`). A stronger small reader: processor only, and new reserved sentences, because these 50 are spent |
| The dance source's limbs turned the right way, then a run on that data | 336 of 341 dance windows store a limb half a turn round; T2's dance clips throw a joint | The turn carried across straight stretches (processor), a cache, one run of 2 GPU hours with a gate |
| Data for game actions | Hit reaction 16% of tries; block, dodge, cast and shoot from 4 to 10 clips each | The owner's word on BONES-SEED and AnimationGPT, or falls and knock-backs from a rag-doll simulation |
| T1: things a brief does not name | The one miss of twelve was a scepter the generator added | Either the concept judge refuses a drawing that holds an unnamed thing, or the finder asks once what else is held; tested on the 49 marked characters (about 0.5 GPU hours) |

**What was left at 18:15** (3.9 of the owner's 5 GPU hours were used at 18:00). It replaces the table of 14:35 under it.

| Order | GPU | GPU hours | Without the GPU (same time) | Section |
| --- | --- | --- | --- | --- |
| 1 | T1's deciding test on the fresh characters; t1t-48 made with the shield repair | 0.3 | The answer key was made by hand before the test ran. The bundle of `t2-core-0` exported, its credits and its model card written | 6 |
| 2 | Open requests through the 9B; confirmation once on the 50 reserved sentences, with the bundle's reader and with the 9B, eight tries | 0.5 | | 3A |
| 3 | One character made live with the finder on, if T1 passes | 0.2 | T1's card | 6 |

`t2-clean-0` did not take the release (four people's requests lost where its bar allowed two). `t2-core-0` is the release.

**What was left at 14:35** (the owner gave 5 GPU hours at 14:00; this replaces the table of 14:00 under it, which is kept as the record):

| Order | GPU | GPU hours | Without the GPU (same time) | Section |
| --- | --- | --- | --- | --- |
| 1 | T1: twelve fresh characters as far as the cleaned mesh (running since 13:56), a second pass for the cleanups | 1.1 | Delivery repairs, `cache-clean` | 6, 2D |
| 2 | `t2-clean-0`: 40,000 steps on `cache-clean`, gate at 10,000 beside `t2-core-0` at 10,000 | 2.2 | Truth marks for the twelve characters, before their answers are opened | 2D |
| 3 | Its exam with eight seeds (the first three are compared with `t2-core-0`; all eight say what more tries are worth) | 0.4 | Both models judged with the same code; the release picked by the bar | 2D, 3A |
| 4 | T1's finder on the twelve; the winner's creatures' exam, open requests through the 9B, walking styles; confirmation once | 1.2 | Model cards | 6, 3A |
| | **Still to run** | **about 4.9 of the 5 given** | | |

**What was left at 14:00** (after the end-to-end pass, section 2D).
Taken out: `t2-steady-ft2` and its exam (0.6 hours), because the first fine-tune changed nothing that is delivered.

| Order | GPU | GPU hours | Without the GPU (same time) | Section |
| --- | --- | --- | --- | --- |
| 1 | T1: twelve fresh characters as far as the cleaned mesh (pictures first, then meshes), and the finder on them | 1.2 | Truth marks for the twelve, before their answers are opened | 6 |
| 2 | `t2-core-0`: creatures' exam, open requests through the 9B, the walking styles sheet, the picture judge on real clips | 0.8 | A repair for a joint thrown in one frame at delivery (dance), tried on the saved clips | 2D, 4.5 |
| 3 | Confirmation once: reserved sentences and a fresh open set. One character made live with the finder on, if T1 passed | 0.4 | Model cards with the score by skeleton, the faults measured and the actions not served | 3A, 6 |
| | **Still to run** | **about 2.4** | | |

Used by 23 December 14:00: 26.7 hours. With 2.4 more that is about 29 of the 45 to 50 planned.

**Timetable of 22 December 15:30** (after the full re-evaluation, section 2C). It replaces the tables below it, which are kept as the
record. Taken out of the queue because nothing had earned them: the two clean-motion runs with their exams (6 hours), T3's new tries and three
30,000-step runs (7), the 130,000-step run with its exams (8.5), and four exams of older runs (1). The entries are kept in
`m4-queue/p5_jobs.removed-20261222-reeval.json`.

| When | GPU | GPU hours | Without the GPU (same time) | Section |
| --- | --- | --- | --- | --- |
| **22 Dec**, to about 18:00 | T1's two remade characters and their answers (0.3). The open requests through the 9B (0.3) and the walking styles sheet (0.1). The reference on the exam that asks as the product does, people and creatures (0.5). The picture judge on real clips, two models (0.7). Two half-hour gaps for the owner's other session | 1.9 | **The exam rules repaired** against the five empty clips, heights from the body's own stand, the exam judging what is delivered; every saved exam judged again and the numbers restated | 2C, 3A |
| evening | T1: twelve characters made fresh for the kinds that failed, and the finder on them (1.9). The product's own four clips on the 21-bone skeleton for each character type and held item (0.2). T3's sound-movement output on real faults (0.2). The 14 unjudged actions, by the picture judge if it passed (0.3) | 2.6 | T1's graph cut, built on the old characters. The sampler on the core body, with fingers handed their rest pose. The drawing that cuts bodies off | 2C, 6 |
| **Night 22 to 23** | The data with every people's performance on other kinds of skeleton: 8,000 steps beside a control, both examined by skeleton (1.2). Clean prediction: 10,000 steps beside the reference's own 10,000-step checkpoint (0.7). **Nothing else: the GPU is idle for the rest of the night on purpose.** No long run has earned it | 1.9 | The cache with skeleton copies (CPU, started in the evening) | 2C, 4.3 |
| **23 Dec** | The release run of T2: corrected captions, the data and the target that passed, 40,000 steps, longer only if its own checkpoints say so (2 to 4), its exams (0.8). Confirmation once: reserved sentences, a fresh open set, new bodies (1). One character made live with the finder on (0.3) | 4 to 6 | Release work (section 2C): a person's own skeleton in, BVH and GLB out, the reader and the movement band in the bundle, T3's command, three model cards. The owner's look at about 40 clips | 4.6, 3A |
| | **Still to run** | **about 10 to 12** | | |

**The queue is held since 15:13 on 22 December** (the owner saw the card at 600 W; the training log of that day has the cause). The times above start when
every job holds a power ceiling at every moment. Used by 22 December 15:10: 22.5 hours. With 10 to 12 more that is 33 to 35 of the 45 to 50 planned; the plan of 21 December would have reached 48.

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
