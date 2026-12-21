# Making T1, T2 and T3 useful for people

Plan of 20 December 2026. It replaces the "next experiment" column of the training table in [the plan](../plan.md) and
keeps the commands of [the P5 and P6 instructions](training-experiments.md). Runs and their numbers go to
[the training log](../training-log.md). Every number below without a date was measured on 19 or 20 December.

The owner's line: a model that is not useful in practice is not worth keeping, and no long run starts before a short
one has shown that the change helps.

## 1. Where the three models stand

| Model | What a person gets from it | Today | Useful when |
| --- | --- | --- | --- |
| **T2**, text to motion | "Say what the character does and get a clip that does it", on any skeleton | Through the reader 146 of 156 new sentences give a passing clip within three tries. **That exam asks for 9 actions of people and the basics of creatures. Block, dodge, cast, die, shoot and some 20 more are sampled in the release exam but have no rule, so nobody has judged them** (55 of 110 cases on new rigs wait for a look). Hit reactions fail on almost every body, kicks fail, turns slide. Smoothness is not measured | Every action the reader offers passes its check within three tries in 90% of requests, no action under 70%, 85% of delivered clips move like real ones, confirmed once on reserved sentences |
| **T3**, motion judge | "Give it a clip: is the motion sound, and which action does it show?" Given several tries it picks the right one | Finds synthetic damage (AUROC 0.94). On T2's own tries its pick passes 51% where a random try passes 53%: **no use yet** | Its pick passes in 75% of the cases where the tries disagree (chance 50%), also for actions it has no tries of; names the action of a real clip 90% of the time; physical AUROC 0.95 at 5% false alarms |
| **T1**, held-object finder | "Give it a fused character: which part is the weapon?" so the weapon stays rigid when the character moves | About 11 of 14 real fused characters. Thin swords and staffs on TRELLIS.2 characters are missed by every recipe | 27 of 30 real fused characters it never saw, and it says "not sure" instead of guessing on the rest |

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
where the hands are or what the brief says the character holds, although the product knows both. Adding the rig and the brief
by rule lifts the eight held-out characters from 5 to 6.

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

### 4.2 Data (the main lever)

Target: **no cell of people under 20 distinct performances, no creature cell under 5.** In order of cost:

| Source | What it adds | Kind | First short run |
| --- | --- | --- | --- |
| Cleared sets not yet in the cache: RoboMoCap (200 hours, 14 subjects, 291 task protocols, partly used), 100STYLE's remaining styles, Adult2Child (973 clips), AIST++ (1,408 dances), EMM (60 clips), SAM gestures, Quaternius animal packs (CC0) | Many performers for walking, running, turning, jumping, everyday and gesture cells, real authored clips for creature cells | data worker to the written runbook, reviewer pass on each | L0: read each set's action list and count what lands in which cell. L1 on the cells it fills |
| Distinct variants of real performances: mirror left and right (captions and prop hands corrected), tempo 85% to 115%, upper body of one clip on the legs of another (block while walking), curved paths | Two to six times the performances in every cell without a new source | builder | L1: one arm each, judged on the thin cells |
| Authored recipes for combat (block, dodge, thrust, cast, hit, die), judged by rule and by T3 | The cells no cleared set holds | reviewer for recipes | L1, with their share of a cell's draws capped at one half |
| T2's own tries that pass the rule, the movement band and T3, for cells still under five performances | A way out of single-performance cells | builder | L1, capped at 30% of a cell's draws, watched for copies |

Combat is the weak spot, said plainly: no cleared motion-capture set holds sword and shield fighting. Three decisions
of the owner's would change that (section 9).

### 4.3 The model

| Change | Why | First short run | Go when |
| --- | --- | --- | --- |
| **Tell the model the action, the style, the direction and the speed as tokens beside the sentence.** The reader already produces them; today they are flattened back into a sentence for CLIP | A closed list cannot be misread. It also gives people controls: slower, to the left, sneaky | L1 from the reference with the new inputs starting at zero | Coverage through tokens beats coverage through known sentences by more than the band |
| **Tie rotations to positions**: a loss on the joint positions computed from the predicted rotations, and on the speed of planted feet | Sliding turns, feet that drift | L1 | Share inside the movement band rises, action pass rate holds |
| **Flow settings**: draw the flow's time from a bell curve instead of evenly, guidance 2 to 4.5, 20 to 80 steps, a second-order step | Cheap, standard, never tried here | L0 for the sampler, L1 for the time draw | Any setting that beats today's on both exams |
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

Then L2: 30,000 steps, two seeds, all four lines of section 1. New tries are made from each new T2, so the judge
follows the generator.

T3 also gets a use of its own for people: score any clip on any skeleton and name its action, with a command and
calibration data in the release.

## 6. T1: the held-object finder

T1 stays the fallback for a character that arrives as one fused mesh. Weapons the product makes apart never need it.

| Line | What | First short run | Go when |
| --- | --- | --- | --- |
| **A teacher from pictures.** Render the fused character from 8 to 12 sides, mark the object named in the brief with a text-prompted image segmenter under a free licence, and carry the marks back to the surface by vote | Image models have seen thin swords in millions of pictures. This is the route of the published tool closest to our problem | L0 on the 14 real characters with the same bench, GPU minutes | 12 of 14. It is then the teacher, and the product's second opinion |
| **Training data from the generator.** Fused characters the product itself made, labelled by the teacher and checked on sheets, beside statues of generated bodies holding the 61 generated weapons (exact labels) | Closes the gap between clean statues and generated meshes | L0: count the fused characters already on disk. L1 on the first 60 | Held-out characters gain two |
| **Tell T1 what the product knows.** For every point its distance to each hand, forearm and the spine from the rig, and the kind of object from the brief | The hand and the word decide which lump is the weapon | L1: the same data with and without these inputs | Thin swords and staffs found on the held-out characters |
| **Never guess.** T1's answer, the rig-and-brief rule and the teacher are combined. When they disagree, or seeds and turns disagree, the answer is "not sure" and the product makes the weapon apart | A wrong answer bends a sword. "Not sure" costs a minute | L0 on saved predictions | No wrong answer on the dev characters |
| **A test that can be trusted.** 30 real fused characters that no rule or recipe was tuned on (today: 8 held out, 6 fresh, and the rules were tuned on the 8) | The line of section 1 is read on it | Generated at night (time for one to be measured on the first ten), labelled and checked by pictures | |

Version 6 (the 61 generated weapons on D4's bodies, 8,000 steps, two seeds) is the first L1 of the data line and runs
today.

## 7. How the three work together

- The **reader** turns a request into listed actions. **T2** makes three tries for each. **T3** drops tries that do not
  move soundly and picks the one that shows the action. The exam rule, where there is one, has the last word.
- **T3** labels new motion for T2's data and judges T2's own tries before they are used for a thin cell.
- **T1** keeps a held weapon in one piece, so T2's strikes and blocks are seen on a sword that does not bend.
- One action list, one set of exam rigs and one set of reserved sentences serve all of it.

## 8. Order, GPU time and dates

Estimates from the measured step times (T2 0.15 s a step, T3 30,000 steps in 69 minutes, T1 8,000 steps in 15 minutes).
The gates are fixed; the dates move with the results.

| Stage | When | T2 | T3 | T1 | GPU hours |
| --- | --- | --- | --- | --- | --- |
| **A. Short runs on what is built** | 20 Dec, evening | Sampler settings (L0) | Tries built. Two arms at 8,000 steps (L1) | Version 6 and its bench (L1) | 2 |
| **Night 1** | 20 to 21 Dec | The reference long run, 130,000 steps, then its learning curve | | | 6 |
| **B. Measure, then the levers** | 21 Dec | Coverage exam, movement band, chance band. Data arms and model arms (L1, 30 minutes each, about ten) | Action output (L1). Agreement with the rules | Teacher on the 14 characters (L0). Rig and brief inputs (L1) | 9 |
| **Night 2** | 21 to 22 Dec | | | Fused characters for training (200 to 300) and the test of 30 | 8 |
| **C. Combine the winners** | 22 Dec | The winning recipe from scratch, 40,000 steps, two seeds (L2) | 30,000 steps, two seeds (L2) | Full run on teacher-labelled data, the combined answer | 9 |
| **Night 3** | 22 to 23 Dec | The long run of the winning recipe (L3) | | | 6 to 9 |
| **D. Confirm once** | 23 Dec | Reserved sentences, coverage on unused rigs | New tries from the final T2, final judge, held-out actions | The 30 test characters | 4 |
| | | | | **Total** | **about 45 to 50** |

No single run is longer than one night, and none over two hours starts without a passed L1 and L2.

## 9. What could stop a line, and what waits for the owner

- **Combat data.** If authored recipes and variants do not lift block, dodge, thrust, cast, hit and die to 70%, the
  model will be honest about it in its card, and one of these is needed: the Quaternius Universal Animation Library's
  animations (CC0; its mannequin is the exam's unseen rig, so only its motion would be used and the rig stays out), the
  BONES-SEED licence request (71,132 motions, gated for startups), or the owner's own capture from phone video.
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
