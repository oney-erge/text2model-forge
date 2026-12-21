# Making T1, T2 and T3 useful for people

Plan of 20 December 2026, revised by the interim check of 21 December (section 2A, read it first). It replaces the "next experiment" column of the training table in [the plan](../plan.md) and
keeps the commands of [the P5 and P6 instructions](training-experiments.md). Runs and their numbers go to
[the training log](../training-log.md). Every number below without a date was measured on 19 or 20 December.

The owner's line: a model that is not useful in practice is not worth keeping, and no long run starts before a short
one has shown that the change helps.

## 1. Where the three models stand

| Model | What a person gets from it | Today | Useful when |
| --- | --- | --- | --- |
| **T2**, text to motion | "Say what the character does and get a clip that does it", on any skeleton | Through the reader 146 of 156 new sentences give a passing clip within three tries. On the coverage exam 236 of 267 judged sentences (88%), **but 207 of those are people's, a creature cell is one sentence on one rig, and 57 of 113 cells have no rule**. Hit reactions fail on almost every body. Creatures were trained on one example an action. After settling 94% of tries move like real clips (54% before) | Every action the reader offers passes its check within three tries in 90% of requests, for people and for creatures apart, no action under 70%, 85% of delivered clips move like real ones, confirmed once on reserved sentences and on rigs never trained on |
| **T3**, motion judge | "Give it a clip: is the motion sound, and which action does it show?" Given several tries it picks the right one | Finds synthetic damage (AUROC 0.94). Its pick agrees with the exam rule in about 73% of the cases where tries differ (chance 53%). **That test asks what the rule already knows**: where no rule exists it names the asked action on 7 to 10% of tries | Its pick is right on 75% of 300 pairs from cells without a rule, judged by a person or a checked picture judge; names the action of a real clip 90% of the time; physical AUROC 0.95 at 5% false alarms |
| **T1**, held-object finder | "Give it a fused character: which part is the weapon?" so the weapon stays rigid when the character moves | **Not known.** The test's hand-made labels were wrong (21 December, section 2A), so "11 of 14" and "6 of 9" do not stand. Marking the item in pictures and carrying the marks to the surface looks right on 9 of 10 characters | On 40 real fused characters it never saw: 36 with at least 90% of every held item found and at most 3% of the body taken, "nothing held" said for the empty-handed ones, "not sure" on the rest, and the item stays rigid through a strike |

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
| **The test's truth labels are wrong.** They were drawn by coordinate planes. Shields are left as body although the brief names them, and sleeves and forearms are counted as weapon | Drawn for ten characters (`t2mf-p5/teacher/truth-vs-masks.png`, `truth-masks-t1.png`). T1, boxes and masks all "found" 41 to 53% of the same knight's weapon: the labels, not the three methods, were off | Every earlier T1 score is withdrawn. Truth is relabelled from lifted masks, corrected by hand where a picture shows a miss, and checked on a sheet for every character |
| **The pass bar was half a weapon** (50% found, 10% of the body taken) | `steady.py`, `region.py` | 90% found, 3% taken, and an end-use check: through a strike no vertex of the item leaves its rigid pose by more than 2% of the item's length |
| **The test set is one weapon in one hand.** No shield, no second item, no bow, no cape, nobody empty-handed | The 30 briefs of `p5_t1_make.py` | Ten briefs added (40). A release call needs 60 to 100: 24 of 30 only says 63 to 90% |
| **The easy route works.** The picture model's saved boxes, turned into pixel masks by SAM 2.1 (Apache-2.0, not gated) and carried to the surface by the views that see each vertex | 92 masks in 6 minutes on the CPU. By eye right on 9 of 10: every sword, staff, axe, dagger and both shields whole, also on the four characters T1 scores lowest on. The tenth is a broken mesh where rib fragments were taken too | The masks are the product's answer and the teacher. T1 becomes their fast student (section 6) |
| **The product does not call T1.** `welds.carried_pieces` decides by rule | no import of T1 under `src/` | The combined answer is wired in at stage C, or T1 has no use in the product |
| The strongest 3D part segmenters cannot be shipped | PartField, PartSAM and PartPacker are NVIDIA non-commercial; P3-SAM and X-Part exclude the EU, UK and South Korea; SAMesh and COPS have no licence | Not used. GeoSAM2 (Apache-2.0) is the one learned upgrade to try; HoloPart (MIT) can close the hand after the cut |

**T2**

| Finding | Evidence | What changes |
| --- | --- | --- |
| **Creatures were trained on one example of each action.** Bird: 9 real performances, dragon 11, serpent 5, arthropod 10, each family on one or two skeletons. Almost every creature action has exactly one | counted in `cache-falls/index.json` | Data first (section 4.2). No recipe or sampler setting can stand in for it |
| **417 cleared creature clips were never converted.** The Objaverse part of UniML3D on disk holds 1,064 creature clips; 515 have ids whose licence can be read, and 417 of those are CC BY 4.0 (262 quadruped, 100 bird, 38 insect, 14 marine, 3 serpent, 129 objects, each its own skeleton; 285 are long enough to use). 26 Objaverse performances are in the cache | `t2-objaverse-creatures-v1/creature-rights.json`, which holds nothing but the rights | Converted, gated and reviewed first (section 4.2) |
| **The coverage score is a score of people.** 207 of 267 judged sentences are people's. A creature cell is one sentence on one rig, three tries | `exam/coverage.json` | At least 12 tries a cell, three rigs a creature family (held-out rigs from the new clips), people and creatures reported apart |
| **Half the offer has no rule, and many of those are easy.** 57 of 113 cells, among them every creature's idle and death, and people's sit, lie, crouch, jog, strafe, get up | the same file | Rules for the cells that joint paths decide (about 35), each checked both ways on real clips. A picture judge for the rest (section 5) |
| **In the product T2 is hardly used.** Of 80 steps in the 40 everyday requests T2 supplied 3; stored clips did 77 | `director-trial/everyday-2/report.json` (17 December, before settling) | T2 is measured where stored clips cannot go: bodies without a library, styles, variety. One table says for every cell who serves it: T2, a stored clip, or nobody (4.4) |
| **Direction and speed are lost.** A request step carries action, count, held items and style. "Turn left" may turn right, and no rule looks | `direct.Step`, `exam_rules.py` | Direction and speed join the step, the tokens of 4.3 and the rules |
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

## 4. T2: text to motion

### 4.1 Measure what people ask (first, because everything else is judged by it)

| Work | Kind | Result |
| --- | --- | --- |
| **Coverage exam** (`forge_motion.exam_coverage`, built 20 December). Every action the reader offers on the nine frozen rigs: 113 cells, 559 sentences (the product's sentence and the cell's commonest captions), three tries, 1,677 clips, all kept. Where the exam has a rule, the rule judges. Where it has none, T3's action output judges once it agrees with the rules on the ruled actions (section 5) | builder, then GPU minutes | A pass rate for every action, with its own interval. The headline score of T2 from now on |
| **Movement band.** Foot slide while a foot is planted, jerk, ground contact and drift of in-place actions, measured on the real training clips. A delivered clip is "inside the band" when it is under the real clips' 95th percentile | builder, CPU | One number an exam: the share of delivered clips inside the band |
| **Chance band.** The control recipe twice | GPU 40 minutes | The band every pilot is read against |
| **Learning curve.** The 40,000, 80,000 and 130,000 step checkpoints of the long run on both exams | GPU 35 minutes | Whether more steps still pay, with numbers |
| **An exam that can tell creatures apart from luck** (21 December). At least 12 tries a cell. Three rigs a creature family, the two new ones never trained on. People and creatures scored apart | builder, then GPU 30 minutes | A creature score with an interval |
| **Rules for the cells joint paths decide** (21 December): idle, die, sit, lie, crouch, jog, strafe, get up, stand up, crawl, gallop, sleep, eat, walk in place, dodge, block, pick up, throw. Each rule accepts 95% of real clips of its action and at most 10% of clips of other actions | reviewer, CPU | About 35 of the 57 unjudged cells judged |
| **Who serves which cell** (21 December). For every body and action: T2 passes, a stored clip exists, or neither. Cells only T2 can serve are reported as their own score | builder, CPU and the coverage tries | The honest size of T2's job in the product |

### 4.2 Data (the main lever)

Target: **no cell of people under 20 distinct performances, no creature cell under 5.** In order of cost:

| Source | What it adds | Kind | First short run |
| --- | --- | --- | --- |
| **Cleared creature clips on disk** (21 December): 417 clips of the Objaverse part of UniML3D with CC BY 4.0 objects, each on its own skeleton (262 quadruped, 100 bird, 38 insect, 14 marine, 3 serpent). Then the ids of the other 549 creature clips, if their source can be resolved | Measured before any conversion (`t2mf-p5/creatures/count.py`): 285 clips long enough to use, on 96 new skeletons. Flying on 14 bird skeletons (45 clips; 3 performances today), walking on 7 insect skeletons (11; 1 today), 173 quadruped clips on 46 skeletons (standing up, tail swings, claws and lying down are new). **It widens the skeletons far more than the actions**: nothing for dragons, 3 clips for serpents, and a bird's hit reaction or a spider's turn stay at one or two | data worker to the runbook, reviewer pass and boards as for every source | L0: convert, gate, name each clip's action with the reader, count per cell. L1 on the creature cells with the new exam of 4.1 |
| The rest of KayKit's character animations (CC0; 50 performances are in, the pack lists 161 with hits, deaths, blocks and dodges) | Hit reaction, die, block, dodge of people | data worker | L0: count what is new |
| Skeleton variants of creature clips: bone lengths, an extra or a missing joint in tails, necks and legs, another rest pose | One clip on one skeleton becomes the same motion on twenty | builder | L1 on held-out creature rigs |
| Distinct variants of real performances: mirror left and right (captions and prop hands corrected), tempo 85% to 115%, upper body of one clip on the legs of another (block while walking), curved paths | Two to six times the performances in every cell without a new source | builder | L1: one arm each, judged on the thin cells |
| Authored recipes for combat (block, dodge, thrust, cast, hit, die), judged by rule and by T3 | The cells no cleared set holds | reviewer for recipes | L1, with their share of a cell's draws capped at one half |
| T2's own tries that pass the rule, the movement band and T3, for cells still under five performances | A way out of single-performance cells | builder | L1, capped at 30% of a cell's draws, watched for copies |

Creatures, said plainly: after the cleared clips a creature still has few actions with more than a handful of examples
(walk, fly, idle, turn, stand up, a few attacks). The published any-skeleton models get their range from Truebones and
Mixamo, which are closed to us. So the reader's offer for creatures shrinks to what passes (4.4), the model card says
so, and the remaining ways up are skeleton variants, authored recipes, the public UniML3D release (10,355 clips against
the 7,575 on disk: download again and repeat the rights pass) and the 549 creature clips whose ids are not yet resolved.

Combat is the weak spot, said plainly: no cleared motion-capture set holds sword and shield fighting. The owner's own
capture is the one open way to change that (section 9).

### 4.3 The model

| Change | Why | First short run | Go when |
| --- | --- | --- | --- |
| **Predict the clean motion, not the flow's velocity** (21 December), with the velocity-space weighting kept, the flow's time drawn from a bell curve, and losses on acceleration and on positions computed from the rotations | The shake is in the model, and settling only hides it. Published runs halve the jerk this way | Built on 21 December (`go t2-any --predict clean`, with `--uniform-time`, `--time-mean`, `--time-sd`, `--accel-loss`). No fine-tune can test it. Two runs from scratch at 40,000 steps beside `t2-falls-0` (same data, same length, about 1.9 hours each: the reference took 111 minutes): the clean motion alone, then with the bell-curve time draw and the acceleration term | Without settling 85% of tries move like real clips (54% today), and coverage is not lower. Then the long run uses it |
| **Tell the model the action, the style, the direction and the speed as tokens beside the sentence.** The reader already produces them; today they are flattened back into a sentence for CLIP | A closed list cannot be misread. It also gives people controls: slower, to the left, sneaky | L1 from the reference with the new inputs starting at zero | Coverage through tokens beats coverage through known sentences by more than the band |
| **Tie rotations to positions**: a loss on the joint positions computed from the predicted rotations, and on the speed of planted feet | Sliding turns, feet that drift | Inside the run above | Share inside the movement band rises, action pass rate holds |
| **Flow settings**: guidance 2 to 4.5 (measured: 3 stays), 20 to 80 steps (running), a second-order step. The trainer can draw the flow's time from a bell curve, but T2's recipe draws it evenly (`uniform_timestep_fraction` 1.0). A bell curve centred toward noise is tried together with clean-motion prediction, where the published runs found it helps | Cheap, standard | L0 for the sampler | Any setting that beats today's on both exams |
| **Size** (384 wide, 6 deep today) | Only if the curve says so | Read the gap between training and validation loss at 130,000 steps. A small gap with a rising curve means a larger model and more steps. A wide gap means data | L2, two sizes, same steps |

Not planned: a new text encoder inside T2. The reader is where language is understood, and it works.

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
| **A test that can be trusted** | 40 new fused characters (swords, staffs, daggers, spears, axes, hammers, shields, two items, bows, capes, empty hands). Truth from lifted masks, corrected by hand where a sheet shows a miss, every character looked at. The bar of section 1 | Generated tonight | Sheets of all 40 checked |
| **A better teacher** | 12 to 24 views with zoomed ones on each hand, drawn from the mesh at 1,024 pixels with a face-id buffer. A second box source (Grounding DINO or Florence-2, Apache-2.0 and MIT) whose agreement is the confidence. Votes weighted by seen area. A graph cut over mesh edges, small islands dropped. Then GeoSAM2 from the best view | L0 on the 40, each step on or off | The teacher passes 36 of 40 |
| **Never guess** | "Nothing held" when no view has a box. "Not sure" when fewer than half of the views agree, the vote is close, or T1 and the teacher disagree. The product then makes the item apart | L0 on the 40 (ten of them hold nothing or wear a cape) | No wrong answer delivered |
| **The student** | T1 trained on generated characters labelled by the teacher (the 40 stay out), beside the statues with exact labels. The rig's hand and forearm distances and the brief's item kind as inputs | L1: 8,000 steps on the first 100 teacher-labelled characters, with and without the inputs | T1 alone passes 30 of 40; with the teacher 36 |
| **Wired in** | `welds.carried_pieces` takes the combined answer. The delivered character is checked through a strike: the item stays rigid | one live run | The sword does not bend |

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

One timetable, rewritten on 21 December at 16:40 after the interim check. It replaces the one of 20 December. Times come
from measured runs (T2 40,000 steps 111 minutes, a coverage exam 17, a fine-tune 15, T3 30,000 steps 70 to 100, a
character 8 to 16) and are estimates. The gates are fixed, the dates move with the results.

| When | GPU | GPU hours | Without the GPU (same time) | Section |
| --- | --- | --- | --- | --- |
| **21 Dec**, to about 18:30 | The last T2 short runs: second control, people's share, two sampler settings | 2 | Exam that can tell creatures from luck (12 tries a cell, three rigs a family). Direction and speed in the request step | 4.1, 4.3 |
| **Night 1**, to about 05:00 | T1's 40 test characters | 5 to 11 | Rules for about 35 unjudged cells, each checked both ways on real clips | 6, 4.1 |
| then to about 09:00 | T2 predicting the clean motion, two runs, with coverage and movement | 4.5 | 285 cleared creature clips converted and gated, labels reviewed. KayKit's missing clips counted | 4.3, 4.2 |
| **22 Dec**, to about 14:00 | T3 at 30,000 steps, two seeds and a control | 4 to 5 | Truth labels and sheets of the 40 characters. The better teacher, step by step (more views, hand close-ups, second box source, graph cut, GeoSAM2), with "nothing held" and "not sure" | 5, 6 |
| **22 Dec**, afternoon | T2 with the creature clips, then with skeleton variants (short runs). Picture judge checked on the ruled cells. Eight tries in place of three | 3 | Table of who serves which cell. Action, style, direction and speed tokens. 300 pairs for T3 | 4.2, 4.1, 5 |
| **Night 2** | The long T2 run, on the prediction target and the data that passed. If neither passed, the reference recipe | 7 | Teacher labels for the student's training characters | 4.6, 6 |
| **23 Dec** | Student T1, with and without rig and brief inputs. New T2 tries for T3. Confirmation once: reserved sentences, rigs never trained on, the 40 characters | 6 | The combined T1 answer wired into `welds.carried_pieces`, one live strike checked | 6, 5, 4.6 |
| | **Still to run** | **about 32 to 39** | | |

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
