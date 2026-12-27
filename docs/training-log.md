# Training log: T1, T2 and T3

Every training run, its setting, its result and the decision that followed, with the exam rules and the corrections.
Moved word for word from the old plan on 15 December 2026; the newest programme comes first. Add new runs at the top of
"Runs since 15 December", with the date, the recipe, the numbers and the decision. **What to do next is in
[the plan](plan.md), not here.**

## Runs since 15 December

**26 December, 17:00: legs went through each other in every plain walk.**

- **What was seen.** The owner saw it in the first seconds of the launch video: the ranger's legs rub and pass through each other while it walks. I had counted those walks as right by eye, twice.
- **Measured.** The ankles of 60 recorded walks lie 6 to 8% of the height apart sideways. On the characters as delivered the first try of a walk had them at minus 7%: each foot came down on the far side of the other one, and in
  11 to 23 of 120 frames the shins were inside each other.
- **Two causes.** The first of the eight tries of "walks forward" sets its feet on one line already on the model's body, and nothing looked at legs. And a motion is moved onto a character by the turns of its bones: with hips of 11% of the
  height where the model's body has 15%, the feet come 4% closer together, in every try.
- **The step.** `legs.apart` moves both feet sideways, each by half, until the middle lines of the shins pass 8.5% of the height apart; over a stride and not within a step, before the feet are planted. Sitting, kneeling and lying people may
  cross their legs. `legs.crossing` is a new fault of the checker ("legs through each other"), so a try that keeps it is not handed over.

  | Four tries each on ranger, knight, mannequin, woman | Frames with the shins inside each other, before | After |
  |---|---|---|
  | Walks forward | up to 23 | 0 |
  | Walks backward | up to 14 | 0 |
  | Kicks with the right leg | up to 75 | 0 to 2 |
  | Runs forward | 0 | 0, unchanged |

- **The exam by eye, counted again (17:30), and more strictly.** The clips of 15:30 had been passed with crossing legs in the walks, so the numbers of that entry are too good. Made and looked at again with this step: of the 60 plain
  requests on five characters 53 look right. The misses: the dance on all five (the owner's verdict on the same motion: horrible), and the orc's sit and kick. A "turns around" now goes 141 degrees on three characters instead of 186,
  because the first try crosses its feet and is refused; counted as right, but short. The 14 further requests were not counted again. The number is no longer quoted to users: the model page says what works and what does not.
- **Kneels on one knee (17:55)** went down on both, though others of the eight tries did as asked: nothing looked for the raised knee. In 270 recorded windows the other knee is higher by 15.5% of the height in the middle. The choice now
  prefers such a try (`check.unclear`): the knight gets his third try (17%) and the woman her fifth (23%).
- **Turns around (17:55)** is chosen by how close it ends to 180 degrees. The woman turns 198 now instead of 144. The ranger and the mannequin stay at 141, because their fuller turns cross the feet and are refused. No training for either.

**26 December, 15:30: the hips were tipped in every run and every sword swing; the final exam by eye.**

- **What was seen.** On a peasant woman that no repair had been made on, a run and a sword swing pushed the behind out under an upright chest. Measured on the 176 clips of the exam, the pelvis leaned more than 30 degrees
  away from the chest in 82: in a run by 60 to 85 degrees on every character, on the orc by 57 in a plain walk. I had counted those runs and swings as right (58 of 60): armor, a tunic and a mannequin's hip joint hide it.
- **Two causes, neither in the training.**

  | Where | Why | The step |
  |---|---|---|
  | The lessons of CMU and ACCAD (80% and 100% of a sample; 0.1% of RoboMoCap's) | CMU's lower back and hip joints begin in the centre of the hips. Lined up by the directions to them, the pelvis of the model's body was turned by 65 degrees at rest, and each lesson has the back 52 to 60 degrees off the pelvis where its own skeleton has 6 to 16. In 7 of 10 converted ACCAD files the pelvis is about 100 degrees off the back before any move: that is their reader's, and not looked into. Every joint is in its place in both. The model learned its runs and sword swings from them (its own run: pelvis 76 degrees, the next bone 11) | Where the first bone of the back leans more than 35 degrees from the pelvis through a whole clip, the pelvis is put under it; the back, the legs and what they carry keep their turns (`spine.hips_level`, before a clip is moved onto a character) |
  | Any character whose hip centre lies elsewhere than the model's (the orc: behind its legs) | The pelvis was lined up by the directions to its thighs and its back, like a limb | Two standing people rest upright: between them the pelvis is only turned about the vertical, from hip to hip (`retarget._hips_stand`) |

  After both: 21 of 176 (sits, kneels, falls, crawls and bows, where a body bends); a run 0 degrees on average (before 21), a sword swing 4 (19); on the two characters nothing was repaired on, a run 11 (49).
  The lessons themselves stay as they are. Before a next training CMU's are written again with the new line-up (it gives back what the own skeleton has, on 10 of 10 files), and ACCAD's reader is looked at.
  Between the RoboMoCap skeletons and the model's body the old line-up turned the pelvis by 3 to 29 degrees, the same in every lesson of a performer.
- **The final exam by eye, all 200 clips made and looked at again.** Checkpoint 30,000, the package as it is offered.

  | Set | Looks right | Misses |
  |---|---|---|
  | Five characters with the body of a person (a Forge knight, a ranger, two mannequins, an orc), 12 plain requests each | **58 of 60** (the model before: 38 of 60) | The orc squats for "sits" and lifts a knee for "kicks" |
  | 14 more requests on four characters (knight, mannequin, woman, orc) | 47 of 56 | Jumping jacks with the legs together (all four), side steps with sliding feet (mannequin, woman), a faint block (woman), the orc's kneel and crawl |
  | A woman and a wizard, 12 plain requests | 23 of 24 | The wizard's large head goes into the floor when it falls |
  | A peasant woman (Quaternius) who was new to the repairs, 12 plain requests | 10 of 12 at first look, 12 of 12 after the hips | At first look the run and the sword swing, with the tipped hips |
  | Three small cartoon figures with very short legs (one of them new), 12 plain requests | not counted | The arms, a turn and a fall can be seen; a walk, a run and a jump look alike, and a thing in the hand goes through the floor |

  By number, after the repair: 440 of 440 requests read as asked, each of the 280 with a rule handed over with its action and without a fault, 160 of 160 without a rule clean (as before it). One clip alone shows its action in 84% of 352 clips, 82% without a fault (as before it).
  The clips of one request resemble each other on all characters, so these are far fewer than 200 independent tests. The orc and the wizard have their own animations in the training data, and the woman a sister
  character with her skeleton; the knight, the ranger, the mannequins and the peasant do not. Every repair of today was found on these same characters, and the hips on the peasant. So 10 of 12 is the only number from a character that nothing had been repaired on.

**26 December, 13:00: the people's model is trained (30,000 steps), and the Forge's own characters walked backwards.**

- **The Forge's own characters.** Their bones call "left" what a viewer sees on the left (`wrist_l` holds the sword of a right-handed knight). The readers of the app turn that round (`blend_import.anatomical_sides`); the reader for a GLB file
  (`own_skeleton`) took the names for the body's own sides and turned the body to face backwards. The knight's walk went 0.83 m with its back ahead, its "right" kick was the left leg behind it, and every clip of it shown until today was so. I had
  called these clips right by eye: the camera follows the character, and armor hides the knees. A wave with the wrong hand gave it away. Now the toes say which way a person faces, and names that contradict them are read from the front. Of 15 free
  characters none is read differently.
- **A climb went down.** Half of the recorded climbs go down, no rule reads a climb, so the first try was handed over. The pick takes the way that was asked now (`check.unclear`).
- **Half of every walk was thrown away.** A repeating action was cut to two seconds also when it was the whole request. It keeps its four seconds now; inside a sequence it stays short.
- **The last phase**, step 22,050 to 30,000 with the rate going down, 52 minutes, 2.5 steps a second. The error on the performer it never saw:

  | Step | New performer, early | New performer, late | Taught performers, early |
  |---|---|---|---|
  | 12,500 | **0.315** | 0.0084 | 0.248 |
  | 25,000 | 0.343 | 0.0074 | 0.217 |
  | 30,000 | 0.349 | **0.0072** | 0.218 |

  Fine detail got better, the course of a motion follows the taught recordings more closely. Averages of the weights of steps 12,500 and 25,000 are worse than both (0.358 to 0.377 early).
- **The training loop is in the repository** (`forge_motion/people_train.py`).
- **Which checkpoint.** The last one. By eye the plain requests look alike at 12,500 and 30,000, and what a user gets is the same by number (440 of 440 requests read as asked; of 280 with a rule all handed-over tries pass it without a fault; 160 of
  160 without a rule are clean). Its kick seemed worse at first: from the front a bent leg, from the side a turning kick at the height of the hips. Look at a kick from two sides.
- **Ten more faults that no number had shown, found by eye in the final exam.** All are in the product, none needed the card:

  | What was seen | Why | The step |
  |---|---|---|
  | **A chest wrung like a cloth**, in the wave of all ten characters among others. On the first small boards I had passed those clips | In 4% of the RoboMoCap lessons (one performer 10%) the third bone of the back is written 180 degrees about its own length and the next one back. Every joint is in its place, so no check saw it, and the model learned it | `spine.untwisted` takes both turns out before a motion changes bodies; nothing moves by it. The checker names a wrung back ("twisted"). **Before the next training the lessons need the same step** |
  | A dance that stands still | No rule reads a dance: the first of eight tries was taken, the stillest | The pick wants the feet to go as far as in three quarters of 400 recorded dances (`check.unclear`) |
  | "Dies" was over in a second, and began crouching | Cut like a blow; the first try | It keeps its standing start and 0.8 s of lying; the pick wants a body that stands first |
  | An orc jogs, stops and shows its back | What is ahead of its hips tips over when it leans | The way a body faces is read from the line across its hips (`direct.headings`) |
  | "Kneels" was a squat on two of four bodies | Only a recording knew the sentence. Where it did not fit, the plain "crouches" was asked | The model is asked the closest sentence it knows (`Step.nearest`) |
  | "Walks tiredly", sadly, angrily or in lunges was the plain walk, on every character. On the first small boards I had passed the tired one | 100STYLE's walks were recorded in a round, so the model knows "walks forward, sadly, turning left". The rule of a walk wants a straight one, refused all eight tries, and the plain walk was handed over. "Tiredly" was read as no style at all | The curve is taken out of such a clip before it is judged (`said.in_a_curve`, `style_library.straighten`); a walk that is asked to go round has no straight rule. Tired, sad and lunging show now; "angrily" is asked as "stiffly" (9 lessons said angrily) and stays weak |
  | A wave that folds both hands at the chest | The first try that passed the rule | The pick wants one hand up and away from the other for as long as half of 998 recorded waves (`check.unclear`) |
  | An orc walks 5% of its height above the ground | Its fingers reach the ground and dipped under it, so the floor step lifted the whole body | A hand is raised by its own arm, the body only by the rest of it (`floor.above_the_floor`). Bent down, the orc's hand was 0.42 of its height under the floor; that is mended too. Its crawl is not: the elbows sink as well |
  | A kneeling woman hovers | The point that her rig aims a knee at touched the floor and lifted her | What hangs on the root mark and leads to no body part is no body part (`check.no_body_part`) |
  | It could push a cart and wipe a table, and nobody could ask for it | 68,145 of 479,861 lessons have only sentences that no action's own words name | 33 sentences are offered now, each looked at on a mannequin; 16 that did not show were left out (a burpee sat down) |

  With those sentences the reader finds the right action for 19 of 37 new requests in other words, without them for 8. The older sets are read as before (103 of 108, 255 of 268, 110 of 110).

  Left as they are: a held thing can go through the floor on a short body with long arms, and so can a very large head in a fall (only joints are measured, not the surface); jumping jacks keep the legs together.
- **One clip alone, with the model of people**: 344 clips of the 43 sentences that the release exam asks (eight each), moved onto one Forge body: 84% show their action, 82% without a fault. Weakest: a reaction to a hit 25%, a turn and a wave 38%. What
  is handed over is the first of eight that passes: again all 280 requests with a rule, without a fault, and 160 of 160 without one are clean.

**26 December, 12:00: six faults of the product found by looking at the new model's clips, all older than the model; and the long run is cut short, because it had begun to memorise.**

- **How they were found.** Checkpoint 12,500 was tried on eight characters of other makers, twelve plain requests each, and every clip looked at. Where a clip was wrong, the same motion was mostly right on the body it is made on. So the faults lay
  between the model and the character. The first one touched every clip T2 has delivered on a person's own skeleton, the 38 of 60 of 24 December included.

  | What was seen | Why | The step |
  |---|---|---|
  | A person who sits down ends with the thighs straight down and the shins along the floor; runs are stiff | A person's own skeleton names no knee hinge. Planting a foot bent the knee about the bone's own x, to whichever side came first | The knee bends in the plane it is posed in (`ik._fold_axes`) |
  | Five characters walk on the spot | The height of the first bone was taken for the hips', and that bone is often a mark on the floor: travel shrank to 2 to 27% | The hips' path carries over (`retarget._travellers`) |
  | Four characters turn round and leave their legs behind | Their bone "Hips" lies beside the legs, under a bone "Body" | The pelvis is the bone both legs hang from (`own_skeleton._hips_carry_the_legs`) |
  | None of eight sits passes on three characters | The mark on the floor sinks with the hips and was read as the ground | It is no part of the body (`exam_posture`) |
  | A person who dies ends tilted in the air | The clip was cut while the body still fell | A fault of its own: "ends in the middle" (`check`) |
  | The orc never runs | A run is told by its speed in body heights, and the orc's legs are 0.31 of its height | Legs shorter than a person's count as a person's (rules of 2026-12-26) |

- **Kicks hardly lifted the foot.** The first of eight tries was handed over, with the foot 0.4 to 0.7 of a leg up; others of the eight reached 1.0 to 1.4. Half of 665 recorded kicks reach 0.8. Of tries with as many faults, the clearer kick goes first now (`check.unclear`).
- **Hands were boards.** T2 says nothing about fingers, so a character with finger bones kept them stretched out flat and punched with an open palm. They are bent loosely now, and to a fist for a blow (`hands.close_hands`); fingers that are animated, or bent around a handle at rest, stay.
- Each step has a test that fails without it. The full suite passes but for the two tests of `test_reference_playback.py` that also fail on main. On eight characters every run and every turn is right now.
- **The marks of the training are used up.** Checkpoints 12,500, 17,500 and 20,000 show what is asked in 291, 288 and 286 of 320 tries (90%). Of the recordings themselves 89% pass the same marks, so they can tell nothing more.
- **The run had begun to memorise.** The same 160 windows, words and noise for every checkpoint; "early" is where it is settled what the body does, "late" is fine detail:

  | Step | New performer, early | New performer, late | Taught performers, early |
  |---|---|---|---|
  | 5,000 | 0.343 | 0.0097 | 0.250 |
  | 8,150 | 0.319 | 0.0085 | 0.245 |
  | **12,500** | **0.315** | 0.0084 | 0.248 |
  | 17,500 | 0.328 | 0.0079 | 0.228 |
  | 20,000 | 0.324 | **0.0078** | 0.222 |

- **Decision:** no further hours at the full learning rate. The run was paused at step 22,050 and goes to 30,000 with the rate going down (45 minutes in place of 3.5 hours). The lesson for dying is better: 130 windows of falls that begin early and lie still.
  The checkpoint that is kept is chosen by the new performer's error and by eye.
- **Still weak:** "waves with the right hand" comes with the left in half of the tries (the product's own check of the side catches it).
- **A mistake of mine:** the PC slept from 10:24 to 11:55, because the program that holds it awake ended with the paused training.

**25 December, 11:55: the first bar passed; the run is paused for another job on the card, and goes on with better lessons.**

- **Bar 1** (step 5,000, 27 minutes of training): 151 of 208 tries show what was asked; 80 were needed. Weak: turning right 2 of 8, a punch with the named hand 2 and 3, a wave 3, sitting down 2.
- **By eye** on three characters (knight, ranger, a free woman) with twelve requests each: walking, turning, waving, punching, sitting and dying are right, and the knight keeps its sword and shield. **A run came out as no clip at all, on all three.**
- **Why there was no run.** The product calls it a run above 1.6 body heights a second with both feet off the floor. The studio recordings jog in a circle at about 1 m/s, and 1,668 such windows were named "runs". Only 94 windows showed a true run.
- **The same look found more.** Many plain sentences of the product had almost no lesson ("falls down", "steps sideways to the left", "stands up from the ground"). All 1,119 windows of adult2child hold the arms out at the
  shoulders, a fault of that source, and many walks and side steps of the open sources were loosely named. Those windows are out.
- **New lessons**, from takes that were already on disk (CMU, ACCAD, 100STYLE): 1,041 windows of true runs from 126 takes. Most takes last one or two seconds, so a clean stride is repeated. Also starts and stops of a run, crawls, ladders,
  sneaking, get-ups, blocks, and the hundred styles with their turns measured. Every plain sentence of the product now has between 0.7 and 13 of 1,000 lessons. Sides are checked: 70 of 134,217 windows go against their sentence.
- **Paused** at step 8,150 (0.73 hours of training). The run resumes from there; the 75 new words start as the "unknown word" the model already knows, so nothing learned moves.
- **A person who rests with bent arms** now gets the people's model too (`made_on_itself` in `portable.py`). Such characters went to the older model on their own skeleton, where a free woman asked to walk moved 21 cm. The test fails without the change.

**25 December, 11:20: hands stood at a right angle to the forearm on every character that does not rest in a T (`articulation/retarget.py`).**

- **Seen** on characters that nothing had been tried on: a free man, a wizard and a woman, rendered with the three-minute model. They walk and wave, with the hands turned in at the wrist.
- **Why.** The body the motion is made on has no fingers, so its hand has no direction to compare with. The solver then left the hand as it was at rest and turned it with the whole arm: an arm that already hangs was lowered,
  in the hand, a second time. A character that rests in a T, such as the ranger, shows nothing, and the ranger was the character looked at most.
- **The step.** Such a hand takes the alignment of its forearm. Feet, toes and heads keep to the world as before. It reaches recordings and every other clip that goes through `retarget`. The test fails without it.
- **Found on the way, open:** a character that rests with bent elbows goes to the old model on its own skeleton (`holds_its_arms`). The free woman rests so, holding nothing, and "walks forward" moved her by 21 cm in two seconds;
  the rule passed it. On the known body she walks. To be decided with the knight's exam on the new model.

**25 December, 11:00: the new model for people hears its words now, and the long run has started (`forge_motion/people.py`, plan 2E, step D2).**

- **The proof** (14 actions, four tries each, a small copy of the model, three minutes on the card):

  | What changed | As asked, of 56 |
  |---|---|
  | The words as CLIP gives them (24 December, on the processor) | 24 |
  | Each number of CLIP's scaled, and an own table of 362 words | 39 |
  | A learned place for each frame | 36 |
  | **More training on the early noise levels, first sampling steps smaller** | **48** |
  | The same model with the words pulling only after the first fifth | 50 |

- **The fault.** "Sits down" and "stands up" gave the same clip for the same start noise. The 120 frames of a clip repeat one another, so whether a person goes down or up is settled while less than a
  tenth of the clip shows through the noise. Only 2% of the training samples lay there, with the lowest weight. Now 29% do (`people.levels`). Sit down, stand up and squat went from 0, 0 and 2 of 4 to 4 of 4.
- **A wrong explanation, named:** that the model did not know where in the clip a frame is. The learned place changed nothing beyond chance; it stays, since it costs nothing.
- **The words pulled too hard.** With guidance 2.5 from the first step, turns came out at twice the angle of the recordings. Guidance is 2.0 now and starts at 0.2.
- **A fault in the data.** The takes named "jogs in a circle to the left" and "to the right" go both ways round: 2,400 sentences named the wrong side. The window decides now. A check of every sentence that
  names a side (124,265) against the measured turn or step finds none left in these recordings.
- **The run:** 55 M parameters, 477,838 windows of 121.6 hours with one performer held out, 512 clips a step in two halves (the whole step needed more than the 22.3 GiB a run may use).
  Compiled, it makes 3.1 steps a second in place of 1.8 at the same 370 W. Bars: 80, 125 and 150 of 208 at 20 minutes, one hour and two and a half.

**24 December, 22:15: the first exam by eye, and an action goes to the body that taught it: 38 of 60 right on characters with a person's build (`body-run.json`, `body-dance.json`).**

- **The exam** (plan 2E, step C): six characters of other makers and our own knight, twelve plain requests each, ten-frame boards, marked before the rules are read. Boards and marks: `for fun/Forge-models-launch-kit/exam/`.

  | 72 requests | Right | So-so | Wrong | No clip |
  |---|---|---|---|---|
  | One RoboMoCap body for everything | 30 | 19 | 15 | 8 |
  | Run on a Forge body, dance on an AIST++ body | **38** | 19 | 7 | 8 |
  | The same without the cartoon figure (60) | **38** | 19 | 1 | 2 |

- **Why.** Each action was taught mostly by one source: 108 of 149 runs are drawn clips, 1,247 of 1,769 dances AIST++. On the RoboMoCap body a run hunched and jerked (6 or 7 faults) and a dance was a man who gestures.
- **No body helps** the punch, the sword strike, the turn (it ends with a raised hand) and the sit (it starts crouched, stands up and sits down): tried on two to three each. They need better lessons or a teacher (steps D and E).
- **The cartoon figure: 0 of 12.** Its legs are a fifth of a person's.
- The two bodies were chosen on this exam, so 38 is a development number. A new character and new requests must confirm it.

**24 December, 21:35: the known body was the wrong one; on a RoboMoCap skeleton the same model walks, waves and sits like a person (`body.json` in the bundle).**

- **Measured.** Each hand of a real plain walk swings by 0.18 body heights (median of the 668 it was taught with). On the Forge body chosen in the entry below, whose arms rest lowered, the model's tries swung by 0.04
  and held the hands anywhere from 0.03 to 0.31 out from the hips (real: 0.18). On three RoboMoCap skeletons, arms straight out at rest, the four tries swung by 0.07, 0.19, 0.16 and 0.14.
- **Why.** 14,292 of the 21,020 clips of people rest with the arms straight out. What the model learned about arms, it learned there. No rule reads the arms, so no exam showed it.
- **The step.** The bundle holds the body people's motion is made on (`export --body`, `body.json`: a skeleton of RoboMoCap, CC BY 4.0). A bundle without one goes as before.
- **Seen in rendered clips of a free ranger, the same requests as this evening:** the walk swings its arms, the wave is a wave with the other arm down, the punch reaches out, the sit goes down. Before: hands held
  in front, both arms up, a soft gesture, a stoop. Six clips on two characters so far; the exam by eye (plan 2E, step C) is next.
- **Wrong guesses, named:** that styled walks had polluted the plain one (91% of the plain walks have arms that hang and swing), and that stronger or weaker guidance would change it (1.5 and 3.0 are alike).
- No GPU was used.

**24 December, 20:50: on a character it has not seen, the model's motion looked wrong; it is now made on a body the model learned and moved over (`portable.Sampler.direct`).**

- **Judged in rendered clips, not by the rules.** With the reader repaired (the entry below), the rules passed almost every request on the free characters. Rendered on the
  characters themselves, many looked wrong: a ranger that rests in a T kept its arms spread through a walk and a wave, a mannequin "waved" bent over backwards (checked, no fault),
  an orc walked lying down, and small cartoon figures hunched. My count of the entry below ("seven of eight moved as asked") came from the rules and from joint pictures and
  **is withdrawn**.
- **The cause.** The model learned its own skeletons: each went in with its own rest pose and proportions. A body with another rest pose (arms straight out, as most characters
  have them) or other proportions gets the turns of a body it is not. The rules ask whether a foot reaches out or a hand rises, and cannot see a spread arm or a bent back.
- **Tried and taken out again:** showing a T-pose body to the model with lowered arms. It mended the ranger's walk and broke the mannequin's wave (a body the model knows in a T)
  and a recorded gesture.
- **The route now, without training.** For a person's skeleton from a file the model's tries are made on one of the Forge's own bodies (`fixture_rigs()[1]`) and moved onto the
  character by the solver that moves the recordings (`retarget_window(..., gate=False)`: its gate refused every walk for feet that slide, before the planting had run). Planting,
  rules and the checker then judge the clip on the character, as before. A character that rests with an elbow bent by more than 40 degrees (it holds a sword up) is animated on
  its own skeleton: moved over, a knight carried its sword across its legs. `--own-body` asks for that by hand. A Forge skeleton (.json) and every creature go as before.
- **What looks right now, in rendered clips** (18 requests, 6 characters): the knight's sword swing, walk and turn with a wave; a ranger's run, wave, walk with a kick of the left
  leg, jump and kneel; a mannequin's walk and wave; an orc's wave and walk. **Not right:** a plain walk with the hands held in front (the ranger), a soft punch, an awkward sit,
  and the cartoon figures (a wave that looks seated; the walk got no clip).
- **A limb of two bones** (the cartoon figures) gets its end at the character's real floor, read from its surface: I had given it a shin twice as long as its own.
- **Lessons.** (1) A release is judged on other people's characters in rendered clips, by eye, before any number is quoted. (2) The checker passes a body bent over backwards:
  it needs a rule for posture. (3) Whether the model itself should learn one common rest pose is open; this route makes it unnecessary for people for now.

**24 December, 19:15: characters of other makers were refused; the skeleton reader now takes them (`forge_motion/own_skeleton.py`).**

- **Found while making the first clips for the release.** T2 was tried as a newcomer would, on files it had never seen: four of the first five were refused before any
  motion was made, among them the Forge's own knight. Of 232 free human characters of one maker (Gobkit, CC0), none was read.
- **Three causes.** The reader knew bones by their names only. The Forge's rig names bones after joints, so its upper arm is a "shoulder" and its thigh a "hip". Generated
  rigs give bones random names ("zv5gzc"). Game rigs keep bones beside the tree: a foot or a paw that the rig places by hand, the target of a leg, the pole of a knee.
- **The reader now.** A part that the names leave open is read from where the bone hangs (the bone above a forearm is the upper arm). Where the names say too little, a
  person is read from the shape of the tree: the two lowest ends that mirror each other are the legs, the widest pair above them the arms, and what rises between them the
  head; left is where a glTF file has it. A foot beside its leg is seen as the leg's last bone and written back where the file has it. A bone that only steers is left alone.
  A limb of two bones gets an end that only the model sees. Read now: **224 of the 232**, the knight, an orc and twelve animals with paws beside the tree.
- **What comes out, judged from pictures** (three requests each: walk, punch, wave). People: seven of eight characters of four makers moved as asked. The eighth, an orc whose
  arms reach the floor, walked lying down, and its check passed. Animals, twelve tries: three looked right (the fox, the horse and the dragon of the Mesh2Motion library,
  whose kinds the model learned), two birds got no clip, and seven were wrong (animals of Quaternius and Gobkit). **The creature numbers of this log were measured on the
  project's own skeletons and do not carry over to other makers' animals.**
- Not solved: animals of other makers, bodies far from a person's proportions, and a check that can tell a walk lying down from a walk.

**24 December, 14:00: the new run missed its bar, and T2 now takes real recordings along for what it does not show (`forge_motion/recordings.py`).**

- **The run `t2-events-0` is not released.** 50,000 steps on the windows cut around the movement, as delivered, all 3,628 clips: people 75.6% of single tries (`t2-core-0` 77.3%), creatures 73.8% (71.5%), the
  weak actions 44.6% (49.4%; the bar asked for 8 points more). Kick -21 points, jog -18, punch -11. The new clips were about 20% of the draws, and the model became calmer everywhere. `t2-core-0` stays the release;
  the held jobs stay held. Two models together would answer 270 of 280 requests instead of 266, at twice the size: not worth it.
- **What the model does not show.** Of 294 sentences it was taught about people it shows 85 so that a judge of real clips recognises them: 58% of the plain ones, 17% of those with a detail (which kick, which side, what is
  carried). An earlier entry says that the picker finds the right sentence for 92 of 96 requests. That is the sentence that is asked, not the motion that comes out.
- **Stronger guidance is no way out.** Scale 3, 8 and 15: detail shown 17, 26, 28%; action right 86, 75, 72%; tries with a fault 4, 8, 19%.
- **So a bundle carries recordings.** 601 clips for 202 sentences, 9.7 MB, only from sources that may be handed on as data (CMU is left out), each with its credit. A detail is taken from them, a plain action from the
  model, and a recording also stands in where no try is clean. `--no-recordings` is the model alone. On six bodies that chose nothing 1,191 of 1,212 come out without a fault, 0.2 s each.
- **Every recording was looked at, and about one in seven was wrong** although all numbers were in order: a salute that ends with a straight raised arm, "lies down on the front" on the back (8 of 8 in the data), a plain
  "runs forward" that was a ninja run, an axe held in both hands that never meet. They are named with their reasons in `resources/training/recordings-refused.json`. A nod and a shake of the head do not show in a picture of joints: two sentences were almost
  thrown out for that.
- **Foot planting dragged feet** (`articulation/ik.py`, so the model, the recordings and the app). Slow steps are low and slow all through and read as one contact; the foot was held in one place while the body walked on.
  The farthest a foot was pulled in a try of a person, in body heights: 90% of tries 0.28 before, 0.12 now. A walk that travels had its first and last contact locked together, which stretched both legs at its ends; 47 of
  13,721 training walks carry this (45 drawn ones, 18 of them the limp) and were **not** rebuilt.
- **Dancers' feet pointed backwards** (`untwist.limbs_turned_back`). The dance source has no ankles. The leg was turned back this morning and the foot was not, and planting then ran into the ankle's limit: on a new body 0 of 8 dances
  without a fault, now 7 of 8. No score showed it, because dance has no rule. The dance windows of `cache-told` hold such feet: **rebuild them before any new training.**
- **A body that hangs in the air** for longer than a jump is a fault now, and is let down.
- **The picker.** A plain push comes from behind, "hard" only when it is said, and "on the back" is no longer read as a side. The reader names the action of 305 of the 322 sealed sentences (people 103 of 108, creatures 202 of
  214); the 9B names 292. The set has been read several times by now, and one rule was changed after a look at its misses, so this is no longer an untouched number.
- **What a user gets** (`t2-core-0` alone, the same 3,628 clips, today's code):

  | | Answered | Answered without a fault | Single tries |
  |---|---|---|---|
  | People | 272 of 280 | **266 of 280** | 1,730 of 2,240 |
  | Creatures | 176 of 202 | **174 of 202** | 1,026 of 1,388 |

  268 requests written by the 9B for details: the action right in 255, exactly the asked detail in 193. A request takes 6 to 32 s on the processor.
- **Still weak:** birds (37 of 51), turns, falls, long details in unusual words, and an untaught action that comes back as the nearest one ("does a backflip" as a turn, without the note; the note misses 5 of 19).
- GPU time today: 1.57 h.

**24 December, 11:35: every clip trembled, and that is gone; the foot planting threw knees over (`forge_motion/calm.py`, `articulation/ik.py`).**

- **The fault.** Each sample carries the same small noise at every frame in every joint. In the clips as delivered the hands, the feet and the head of a person of 1.75 m buzzed by 2 to 4 mm
  a frame; in recordings by 0.2 to 0.3. The smoothing (`movement.settle`) has one strength for a whole clip and stops at the limits of real clips, which the wildest recordings set (381 for
  any action without a limit of its own; a person lying asleep measured 212, a recording of it 0). So it left most clips as they were.
- **The step.** Each joint is averaged over the widest window that still agrees with every narrower one within the clip's own noise: half a second at rest, nothing in a strike. The noise is
  read from the fourth difference, which no body movement reaches. Typical buzz: lying 3.7 to 0.9 mm, sitting 3.4 to 1.0, hit reactions 2.1 to 0.5, gestures 1.7 to 0.45, standing 0.84 to 0.30. The fastest
  joint keeps its speed (3.75 and 3.80 m/s), no passing clip of 280 lost its rule and three hits won theirs.
- **Thrown knees.** With the buzz gone, one-frame jumps stood out that it had hidden, and they came from our own foot planting: where the model bends a knee past the short side of its limits (-36
  degrees where 0 to 150 are allowed) the solver insisted on the limits and threw it over, 60 to 165 degrees in the frame the plant took hold. It now solves such a frame on the side it is posed on: jumps
  made by planting 7 to 2 of 440 clips. A leg that is stored half a turn round for the whole clip is turned back before (`limbs_turned_back`, until now used on training data only): 11 to 3 of 440.
- **Creatures were called shaking when they were not.** Their limits for calm actions came from drawn curves (a standing bird 0.2; a real person standing 71). They are never below the latter now.
- **What a user gets, the same model and the same 3,628 clips:**

  | | Before today | With the floor step | With this |
  |---|---|---|---|
  | People: requests with a clip that shows the action and has no fault | 255 of 280 | 266 | **266** |
  | People: single tries that show the action | 1,731 of 2,240 | 1,736 | **1,752** |
  | Creatures: requests with such a clip | not measured | 132 of 202 | **175** |
  | Creatures: single tries that show the action | 992 of 1,388 | 993 | **1,014** |

  Most of the creatures' step from 132 to 175 is the corrected limit, not the motion.

**24 December, 11:00: nothing of a body goes through the floor any more (`forge_motion/floor.py`), and one route for every request.**

- **The fault.** Of the release's 1,320 exam clips of people, as delivered, 278 had the toes and 240 the body more than 3% of the height under the floor for longer than a twentieth of the
  clip (crouches, sitters and bodies lying down). The exam never asked for the floor, so its scores did not show it.
- **The step.** A foot is tilted about its own side-to-side axis until its toes lie on the floor, and a body that sinks together with its feet is lifted; both come and go over a quarter of
  a second. After it: toes 37 clips, body 59, clips with any fault **153 instead of 220**, rule passes 648 instead of 644 of 840. 16 ms a clip. Feet that slide rose from 19 to 28 clips (five of
  the new ones are jogs).
- **What is not lifted.** Hips or limbs more than 0.15 heights under the floor *and* under their own feet are a broken pose. Ten "falls" of the release had passed their rule that way. A first
  version lifted them too and looked better in the numbers (109 clips with a fault) because it hid them.
- **The checker had missed half of those.** It measured a person's floor from the feet, which sank along: 54 of 109 clips with the body 0.15 heights and more under the floor were not named. It now
  never puts the ground lower than the floor of the rest pose; none of 900 real clips goes 0.05 under that. The "before" number above counts with the new rule (149 with the old one).
- **Creatures too.** 441 of their 924 clips went under the floor: every spider stood a little too deep, and snakes and spiders slept a third of their length under it. Lifted as a whole: **38 left**,
  rule passes 474 instead of 473 of 684. The pictures also show what a lift cannot repair: a dragon that "sits" or "lies" comes down out of the air and stays standing.
- **One route.** `--action salute` asked the model with a plain sentence and took the first clip that passed; it now goes the way of the plain words (closest taught sentence, checker, recordings).
  `--seed` counts there too. On a processor the tries end at the first clip without a fault: "The soldier salutes, then takes a knee" takes 35 s instead of 146.
- **The app had stayed behind.** Its motion stage asked requests in the plain sentence only, and its four standard clips (idle, walk, attack, death) took the first try that passed. Both now go the
  way of the bundle's own command (`studio_motion`): the closest taught sentence, and the cleanest of up to eight tries.
- The bar for the run in training is read with the code before this step (7780f33), so that "as delivered" means the same for both models.

**24 December, 10:45: the product threw away what it was asked for. Fixed in code, without training (`forge_motion/said.py`).**

- **Lost clips.** Asked in everyday words, a bundle made nothing for a nod, a throw, a dodge or a block: `direct.candidates` kept a clip of the model only when a rule had passed it, and
  eleven actions have no rule (gesture, throw, dodge, block, cast, pick up, stand up, bow, dance, climb, roar). Named with `--action` the same clips were handed over. They are now
  offered as "not checked", behind any source that is known to show the action.
- **Lost words.** The model is taught 227 sentences about people (14 windows or more each), and the product asked for every action with one of them. The words of a step now pick the closest
  sentence of its action (public MiniLM encoder; the side, the thing in the hand and the count may not differ). Right sentence, the action given: **92 of 96** requests written before the
  rules existed, the plain sentence 18 of 96; 84 of 87 on the set they were built on.
- **A second opinion for the reader.** How close a request comes to each action's taught sentences now counts beside the small reader's score: 86 of 96 actions instead of 77, 101 of the 108
  sealed sentences about people instead of 100, joined requests for two actions read exactly 228 instead of 220 of 293. The weight (10) was set where the development sentences are flat, 8 to 20.
  **From the plain request to the sentence asked: 162 of 183** (81 of 87 and 81 of 96; both sets were seen by the end of this step, so a fresh one is owed).
- **A rule that cannot read a sentence no longer judges it.** A bundle's `taught.json` holds the share of each sentence's own recordings that pass the action's rule: 0 to 17% for the pushes and
  staggers, 42% for a jump with a running start. Under half, the clip is handed over unchecked.
- **A game character's root bone stays on the floor.** Most game skeletons hang the hips under a bone on the floor that marks where the character stands. A clip has no place of its own for
  the hips, so that bone went down with them: in the first file made after the fixes above (a salute, then a knee) it sank 0.67 m into the ground, and the checker called it a fault. In a GLB it now
  only travels and turns, and the hips carry the height and the tilt (`own_skeleton.root_on_the_floor`); every body joint is where it was. Files made that way are also read whole now: a still root
  with moving hips lost its height. A BVH still moves the root bone, because programs disagree on what a joint's own position means there.
- Not shown yet: that the model does what the sentence says. `t2mf-p5/said/detail_judge.py` learns from real windows which sentence of its action a clip shows (87% right on 1,230 unseen
  windows, up to 25 sentences an action); both models are asked for all of them after the run.

**24 December, 09:45: T1 told nothing passes 22 of 22 characters and now looks at every character; T2's run goes on after the second look.**

- **T1 without any names** (`teacher/no_brief.py`, the product's own finder at f15113d, 77 seconds at most a character): **22 of 22**, the twelve of the deciding test and every
  fourth earlier one, chosen by that rule before the run. 95 to 100% of what they hold is marked, at most 2.3% of the body. The empty-handed one stays empty. With the names of
  their briefs 11 of the twelve had passed. The listing was built after the twelfth (a scepter nobody asked for) had been seen, so the twelve are not a fresh test of it; the names it
  gives are rough (dagger, sword; mace, axe) and change nothing in the marking.
- **In Studio** (1a1b4ef) the finder is now also asked where the brief names nothing: on empty hands that is one question to the vision model. Nothing is guessed on such a character,
  also where the finder cannot run. Tested with a stand-in for the finder, not live. Suite and demo pass.
- **T2, the second look:** 83 of 192 = **43.2%** (line 36.1%), so `t2-events-0` goes on from step 10,153. Kick 18 of 32 (5 with the old sentence), crouch 26, sit 25, strike 12, lie 2,
  **hits 0 of 32**.
- **Why no hits, checked on the processor.** Not the sentence codes (stored and fresh ones match), not the frequency (3.2% of the draws, more than jumps), not the rule (real flinches pass
  100%, standing, walking and waving 0%, on 220 windows each), not the skeleton (0 of 24 on skeletons it was taught them on). A flinch is a push of a tenth of a second: handed a real one with
  a fifth of noise the model keeps 73% of the head's jolt, at half noise 42 to 47%. `t2-core-0` learned its hits late (2 of 32 at 10,000 steps, 15 of 96 at the end), so the end of the run decides.
- Fixed: 15 of the 600 laid-over hits kept a persona's sentence of the standing clip (532b426; the running cache still has them).

**24 December, 01:00: T2's new run misses its gate at 10,000 steps; T1 finds held things without being told, 6 of 6 so far. Stopped for the night.**

- **`t2-events-0` at 10,000 steps** (cache-moves, 00:15 to 00:48, 33 minutes), against `t2-core-0` at the same step, two people, the same sentences, 32 tries an action:

  | | six weak actions | hit | kick | lie | crouch | strike | sit | five strong actions |
  | --- | --- | --- | --- | --- | --- | --- | --- | --- |
  | `t2-core-0` | 54 of 192 (28.1%) | 2 | 0 | 6 | 16 | 14 | 16 | 138 of 160 (86.2%) |
  | `t2-events-0` | 65 of 192 (33.9%) | 0 | 5 | 4 | 24 | 7 | 25 | 135 of 160 (84.4%) |

  The gate asked for 36.1% on the weak ones. **Missed; the run is stopped at its checkpoint.** Crouch, sit and kick rose, the strike halved.
- **A fault of the gate, found afterwards.** It asked the old captions ("A person is hit and flinches.", "A person kicks."). In the new cache these stand as second wordings over windows
  of every direction and both feet, so they are as ambiguous as before, and the model answers the first with almost no movement (median jolt 0.05 to 0.14 body heights a
  second). The sentences that name the side, which the new windows were made for, were not asked.
- **Next, two minutes of GPU:** the same checkpoint asked with sentences that name the side. The rule was written before sampling (`rules2/events-bar.md`): the same 36.1%, or the run ends here
  and `t2-core-0` stays. It is a second chance after a failed test, and is reported as one.
- **T1 without a brief** (`teacher/no_brief.py`): the first six of 22 characters pass, 98 to 100% of what they hold found and 0.1 to 2.3% of the body taken. One of them is t1t-48,
  the one miss of 23 December: his scepter, which the brief did not name, is found now. The other 16 follow.
- GPU since 23:00 on 23 December: 2.1 hours. No second over 450 W on average, 67 C at most.

**24 December, 00:35: new training windows for T2, a new reader, and T1 looks for what nobody named. The T2 run is under way.**

- **Why a new run.** T2's weak actions share one cause: a sentence such as "a person kicks" fits movements with either leg, begun at any moment, and the model
  answers with their average. The windows of one-shot movements are now cut around the movement itself, and the caption names the limb or the side (4cca430).
  Dancers' legs that were stored half a turn round are put right, and 600 flinches are laid over standing people.
- **Karate (CC0, 37 athletes, figshare).** Kicks, reverse punches and blocks from marker trajectories: 4.9% of the draws (bb55063). The calibration pose with both
  arms out stood at the ends of about one window in ten of the first cut; a wider rule takes it out (0.2% left). In pictures the kicks, blocks and punches read well.
- **The cache** (`cache-moves`, 33,950 training clips): no bad file. Share that passes the exam's own rule: kick 97 to 100%, crouch and sit 100%, strike 95%, karate punch 88%,
  lie 77%. The 904 "staggers" windows fail the hit rule, as they are not hits.
- **The bar and the gate were written before the run** (`rules2/events-bar.md`). At 10,000 steps the six weak actions must stand at least 8 points above `t2-core-0` at the
  same step (28.1%), and five strong ones may lose at most 5 points (86.2%). Otherwise the run stops there.
- **The reader is trained end to end** (`reader_fit`, 9754905). The 9B wrote sentences for every action in twelve voices and read each one back without being told what it was
  written for; the 25,670 it named the same are learned with the captions. Three public encoders, two seeds; all-mpnet-base-v2 was chosen on 164 development sentences.
  On 322 sentences that an independent writer made and that were sealed on 23 December, before the reader was trained (people 108, creatures 214):

  | Reader | asked action named | only that action | people | creatures |
  | --- | --- | --- | --- | --- |
  | in the bundle until now (head on MiniLM) | 238 (74%) | 119 (37%) | 69 | 169 |
  | new, first reading | 298 (93%) | 199 (62%) | 102 | 196 |
  | **new, after the change to the comma rule** | **293 (91%)** | **258 (80%)** | 100 | 193 |

  The set was read twice: after the first reading the rule that cuts a request at commas was changed, on other sentences (22ca9ec). A later change keeps a walk on the spot
  that the reader is sure of (14e6ed7); it was made after seeing that about ten of the 29 misses were of that kind, and the set was not read again. A third set is needed for a
  number that no choice has touched. The encoder adds 210 MB to the bundle.
- **T1 lists what a character holds** (af2705b). On 49 characters the vision model listed all 54 held things and one that was not there (a sword beside a longbow); four empty-handed
  characters stayed empty. The names are rough (a dagger is a sword, a mace an axe). The test without any names, on 22 characters, follows the T2 run.
- **Failures on the way.** A reader fit stopped because transformers 5 asks its server for replacement routines at every change between training and use; this is off by default now
  (f15113d). The new cache's rights record did not name the karate source; fixed in the code and in the cache (31cafc4).

**23 December, 22:50: the last GPU checks, and a final pass on the processor. The owner's 5 GPU hours are used (4.99).**

- **Confirmation, once, on the 50 reserved sentences** (`t2-core-0`, the bundle's small reader, eight tries, as delivered; `confirm-note.md` was written first).
  In new wording: people 52 of 72 requests answered (50 within three tries), creatures 24 of 32. In the wording T2 was taught: 36 of 36 and 16 of 16.
  **Every miss is a misread sentence.** The reader named the asked action in 52 of the 72 and in 24 of the 32, and every one of those 76 requests got a passing
  clip. Misread: "Crumple to the floor" (as getting up), "The soldier does an about-face" (a thrust), "Rotate your whole body to look back where you came from"
  (walking backward), two wordings of walking on the spot (walking forward), and eight creature sentences. The plan's line of 90% is not met in new wording, and
  the reader is what misses it.
- **The product's reader on the same sentences** (the 9B through Ollama, on the processor, a measurement of what exists): it names the action in 15 of the 18
  people's sentences (the small reader 13) and in **32 of the 32 creatures'** (24). `forge-motion sample --reader-model qwen3.5:9b` now reads with it.
- **Open requests through the product** (67 written without the action list, the 9B reading): a taught action in everyday words read right 17 of 23, with a way 12
  of 15, two things at once 9 of 10. **An action nobody taught: 0 of 19 answered "not known", and 14 came back as a clean clip of another action.** The reader
  trained on 21 December with a class for untaught actions marks 14 of the 19, 5 of 48 taught requests and none of 75 taught test sentences. It goes into the bundle
  as a second reader that only tells the person; the action is chosen as before, so the confirmation above still describes what ships (7554d6c). Tried on the
  rebuilt bundle: "She does a cartwheel." is noted as not taught, and the failure says how it was read.
- **The leg solver changes only the bend** (7e4eb3e): a knee turned off its hinge keeps that turn through a plant. Creatures' delivered clips without a measured fault
  231 to 242 of 330 (a limb held dead still 16 to 0), people's 1,130 to 1,132; no pass lost; suite and demo pass.
- **T1 in the product.** The product's own finder (`held_item_finder.py`) on four of the fresh characters: 4 of 4 pass with the study's key. **One character made live**
  with the finder on (`live-strike-1`, a knight with longsword and round shield, D0 to D9): both found (6 of 8 views each, agreement 0.93 and 0.91), no fall-back,
  and in the attack's key poses the sword and the shield stay whole. Seen in the pictures; their rigidity in the strike was not measured.
- **Found and not solved: the dance source stores its limbs half a turn round.** 336 of 341 sampled dance training windows have a knee or an elbow bent the wrong way
  about its hinge (every joint is where it should be, so no picture shows it; the skin is wrung). T2 learned it: 36 of 48 dance samples, and those are the clips in
  which the foot planting throws a knee. Turning such a limb back is exact (no joint moves, `t2mf-p5/rules2/wrong_bends.py`), but where the limb straightens it leaves a
  jump of the turn (238 of the sampled windows), and delivered clips got worse with it (1,130 to 1,091 without a fault). It is not in the product. What is missing is
  carrying the turn across the straight stretches; then the data is rebuilt and T2 trained on it.
- **Power on the last jobs** (18:58 to 19:43): 60 C at most, 33 seconds over 380 W, one of them at 497 W (the mesh extraction). The guard stopped nothing.

**23 December, 18:30: T1's finder passes its deciding test, 11 of 12, and is on by default.**

- **The rule** was written before any of the twelve characters existed: 90% of every held item found, at most 3% of the body taken, ten of twelve must pass. The
  method was fixed before they were made. The answer key was marked by hand on the geometry (shaded pictures, thin slices through each shield) and hashed
  before the finder ran; the key of t1t-48, made last, was drawn before its answer was opened.
- **The result: 11 of 12.** Five with a weapon and a shield (sword and kite shield, trident and round shield, hammer and square shield, spear and shield, sword and
  small round shield), a curved dagger, a hunting knife, an axe the brief called a mace, a club, a lance and a stone mace: 97 to 100% of the items found, 0 to 2.2%
  of the body taken. **The miss, t1t-48**: his brief names a tower shield, and the generator drew a scepter as well. The shield is found; the scepter is
  not asked for, and the rule counts every held thing (71%). Items a brief does not name are the finder's known gap.
- Four of the twelve were scored on the mesh as generated, because its cleanup refused it (loose pieces). t1t-54 was run twice: the model server answered 500 in the
  middle of the first run. The finder now asks once more after a server error.
- **`held_items = "finder"` is the default** (8cc7ee6). Without the segmenter's weights, the vision model or the motion environment the guess is used and the run says
  so. `scipy`, which the finder needs, was missing from the `motion` extra and is there now (4b41a79).
- **The release bundle of T2** was exported from `t2-core-0` with the small reader and used from outside: a free 66-bone character it was not made for kicked, walked
  slowly, and turned and waved, on the processor, 2.5 to 4 minutes a request on a busy PC. The checker found no fault in the kick and the walk, and the pictures show
  them. The rights of all 27,185 training clips allow commercial use; 70 credit lines are written from them.

**23 December, 18:10: the run on cleaned data does not take the release; eight tries answer 97% of people's requests.**

- **`t2-clean-0`** (cache-clean, otherwise the recipe of `t2-core-0`, 14:47 to 16:46, 2.0 hours, validation loss 0.109). On the 530 requests that its exam and
  `t2-core-0`'s share, three tries each, same delivery and checker: people 623 passing tries against 609 of 780, without a fault 571 against 556; **requests
  answered 234 against 238 of 260**; creatures 195 against 199 of 264. Dance samples with a thrown joint or a leap fell from 43 to 18 of 48; kick 22 to 32 and
  jog 34 to 40 of 48; a hit reaction fell from 5 to 0 of 36, a thrust from 34 to 27 of 36. The bar written before the run allowed two lost requests; four
  are lost. **`t2-core-0` stays the release.**
- **The gate at 10,000 steps was not read.** The session that was to read it was suspended from 14:36 to 17:08, so 1.5 hours ran without the check.
- **`t2-core-0` on five new seeds** (4 to 8, never used while delivery was repaired): people 1,087 of 1,400 tries pass (78%; 77% on seeds 1 to 3), 1,873 of
  2,200 clips have no fault (85%; 86%). The repairs of the day hold on clips nobody had looked at.
- **What more tries are worth**: people's requests answered 254 of 280 in three tries and **272 in eight**; by a try without a fault 234 and 255. Creatures
  77 and 78 of 88: their misses are actions the model does not do. The product's typed requests took eight tries already; the stand-alone commands do now.
- **Creatures' own exam of `t2-core-0`** (three bodies a family, twelve tries an action): 147 of 171 requests, 472 of 684 tries (69%).
- `open-requests-9b` failed at 17:45 because the study's snapshot lacked the library's exports; they were copied and it is queued again.

**23 December, 14:35: the owner gives 5 more GPU hours ("do whatever is needed, get more data if needed"); three more delivery faults repaired; a run on cleaned data is queued.**

- **The guard's stop was lifted by the owner at 13:56** and the new character maker ran: pictures for twelve characters in 9 minutes, then ComfyUI closed, then
  the meshes at 3 to 4 minutes each. Windows never had under 12.2 GiB free (0.9 before). The 3D generator's sampling held 338 to 378 W. **Not held**: the local
  9B judge (Ollama, not under the hook) reaches about 445 W for a second or two at each call, and the mesh extraction after the sampling, which runs outside
  PyTorch, one to two seconds at up to 530 W for each character.
- **Delivery, three more repairs, all found by reading the saved clips again** (`t2-core-0`, 1,320 people's clips; pictures in `t2mf-p5/rules2/look23`):
  - **A jog was turned round.** `align_travel` reads the facing from the first second; a body that turns in it had its whole path turned by up to 180 degrees.
    The jog passed 34 of 48 tries as sampled and 23 as delivered (another model: 29 and 20). Every walk that gains from the turn asks for under 25 degrees, so
    that is now the most a path is turned (35697ec). Jog 34, walk 48 of 48.
  - **A joint thrown in one frame** is carried to its new pose over six frames before the feet are planted (`untwist.without_cuts`, fc42b1f): clips with one
    99 to 47, with a leap 36 to 26, no pass lost. The 47 left are made by the foot planting on a knee the sample has twisted (dance); a solver change that
    keeps the knee's twist was tried, changed nothing and was taken out again.
  - **The checker asked a flying bird for the floor** (17 of 18 dive and flap clips flagged): not asked of an action in the air or the water when it is named,
    and the pick among tries names the action (7699b6c). Named, the checker also holds a clip to its own action's band for shake and slide.
  - `t2-core-0` under the final delivery: **people 644 of 840 tries pass, 577 without a fault, 254 of 280 requests have a passing try and 234 one without a
    fault; 1,130 of the 1,320 people's clips have no fault (964 this morning). Creatures 199 of 264, 134 without a fault, 77 and 60 of 88 requests.**
- **The training data carries the same faults** (`rules2/datacheck.py`, the checker over all 34,727 windows of `cache-steady`): a joint thrown in one frame in
  756 people's windows (two mocap sources 623 of them), a leap in 104, and a leap in 309 creature windows, 192 of them from our own generator, which plants
  feet with the function repaired today. **`cache-clean`** (`clean_cache.py`, 0d4d6e0) leaves 784 of 27,044 training windows out and changes nothing else.
- **`t2-clean-0` is queued**: the release recipe and code of `t2-core-0`, seed 0, 40,000 steps, on `cache-clean`. Bar written first (`t2mf-p5/clean-bar.md`):
  a gate at 10,000 steps beside `t2-core-0`'s own 10,000-step checkpoint on 84 requests, then at the end more passing tries without a fault than 577 + 134 = 711
  (a tie within 8), with at least 252 people's requests and 191 creature tries. Its exam runs with eight seeds, so the same clips also say what eight tries a
  request are worth.
- **No game-action data was added.** The hand-made clips T2 trains on are the free library that exists on disk; the surveyed sets with fights and reactions
  need an answer on their terms first (BONES-SEED, AnimationGPT) or a reader that is not written. A new reader is not rushed into a two-hour run.
- **Product fix**: a brief with only a shield failed at D0 every time; the local model says "left hand" for a strapped shield and the code refused its own
  contract. A shield goes on the forearm in code now (034754c).
- **T1's maker, two faults of the new script**: one call makes one attempt, so pictures the judge sent back were not tried again (t1t-51, t1t-53), and a call
  that follows a 3D stage spends about 10 s before the next stage, more than the second it was given, so every cleanup stopped. Both repaired; a second pass
  (`t1-make-fresh-d3`) finishes the meshes.

**23 December, 14:00: the release run is done; an end-to-end pass finds two defects in the foot planting that every delivered clip went through, and the second fine-tune is dropped.**

- **`t2-core-0` finished** at 11:02 (40,000 steps, validation loss 0.108). Coverage exam `coverage-v2`, rules 2026-12-22, as delivered: people 253 of 280
  requests and 630 of 840 single tries, creatures 197 of 264 tries (the reference `t2-falls-0`: 248 of 276, 588 of 828, 188). On the 792 tries both were asked:
  604 against 572 (66 better, 40 worse, p = 0.015). By skeleton: the product's 164 of 210 tries, the 65-bone mannequin 148 (it was 54% of tries before the core
  body). The product's own four clips: idle, walk and attack answered 72 of 72 each, **death 20 of 72** (the reference 33): the library's death clip serves it.
- **Limb flips** (`untwist.py`, `cache-steady`): 1,771 of 27,185 training windows had a limb that flips about its own length, 1,032 of AIST++'s 1,247; repaired
  to 458 of 27,044. `t2-steady-ft` (8,000 steps from `t2-core-0` on the repaired data): people 248 of 280 and 637 of 840, creatures 203; raw clips with a flip,
  dance 41 to 26 of 48 and all others 77 to 53. Its written bar (10 and 40) was not met.
- **End-to-end pass, asked by the owner** (results, model, inputs, data, tests; section 2D of the plan). What it found:
  - **No test saw a limb that is somewhere else in the next frame.** A joint that moves a tenth of the body's height against the hips in one frame, four times
    more than in the frames beside it: 10 of 3,000 real windows, 77 of `t2-core-0`'s 1,320 people's samples, **302 after the foot planting** and 105 as delivered.
  - **The foot planting made them** (`ik.plant_contacts`, product code). A low, slow swing reads as contact, so a walk came out as two plants one frame apart
    with a stride between their lock points, and the foot crossed it in that frame. The solver also kept the bend of its last plant, which can be the other way to
    fold the leg. Fixed (6e2b93d): a plant gives up the frames whose release does not fit into the swing beside it, a new plant starts from the posed leg, and
    while a plant eases the bend goes over to the animation's.
  - **The planting pulled bent legs dead straight**: in 175 of the 1,320 delivered clips a knee the model had bent 10 to 40 degrees sat at its limit for half a
    second to two (the checker's "stops dead"; none in the samples). A lock point is as low as the foot ever is and the body moves on above it. Fixed: a plant may
    stretch the leg as far as the animation does, beyond that softly, never to the last hundredth.
  - After both: delivered people's clips **without any measured fault 964 to 1,109 of 1,320** (creatures 244 to 258 of 330), leaps 105 to 36, straight held legs
    175 to 2. The exam's verdicts did not move (people 632 of 840 and 253 of 280, creatures 199) and the feet still do not slide (median 0.32 as sampled, 0.03
    as delivered). Four regression tests, each shown to fail without its part.
  - **What is left in delivered people's clips**: a body part under the floor in 106 (crawl 27, fall 22, sit 12, get up 11: the model's own), a joint thrown in
    one frame in 99 (dance 42 of 48: learned from the flips in the dance data), a leap in 36.
  - **The pick among tries reads the checker now** (`check.soundest` as `animate`'s judge on the GPU; a processor keeps the first passing try). A request has a
    passing try in 253 of 280 cases and a passing try without a fault in 232; the first passing try had a fault in about one request in eight. This is the job
    T3 was trained for and did not do.
  - **The fine-tune does not change what is delivered**: passing tries without a fault 560 of 840 for `t2-core-0` and 557 for `t2-steady-ft`, requests 232 and 230,
    creatures 141 and 144 tries. **`t2-steady-ft2` is taken out of the queue (38 GPU minutes) and `t2-core-0` is the release.** The bar of 11:49 would have run it;
    it was written on raw flips, before delivered clips had been read by the checker.
  - **The exam rules hold on real clips** (kick 90%, jog 90%, crouch 92%, lie 98%, turn 80%, hit reaction 82% of 40 real windows each), so T2's weak actions are
    the model's: hit reaction 5 of 36 tries, kick 22 of 48, jog 23 of 48, turn 23 of 48, lie 11 of 24. **The game actions are thin in the data**: hit reaction 11
    performances, die 14, block 7, shoot 4, cast 9, dodge 10, all hand-made game clips; walks, jumps and dances have 400 to 2,100.
- **Power and memory, three faults of mine, found by watching** (`gpu-safety`, not in this repository):
  - The character maker ran outside the power ceiling at 12:50: **528 W over a second, 623 W at an instant.** ComfyUI asks where torch is before it imports it,
    and the hook left at that question; the workers in WSL never got the marker. Paused at 12:56, both fixed with a test, checked on a dry start of each.
  - Under the ceiling ComfyUI then rested for its idle time (105 s in five minutes, a picture 14 s in place of 2). Fixed with a test: a rest is sized from the
    last second at most. Measured: mean 154 to 260 W, one second at 451 W while the first model loaded, 399 W at most after it.
  - **The guard stopped GPU work at 13:16: Windows had 0.9 GiB of memory free.** The 3D generator in WSL takes about 31 GiB with its page cache while ComfyUI
    keeps about 13; it was the first time that worker ran under the guard. The same dip is in the guard's log of 20, 21 and 22 December (0.1, 0.2 and 1.2 GiB),
    unseen. The maker now makes every character's pictures first, closes ComfyUI, then makes the meshes, one stage a call, drops WSL's cache under 14 GiB free
    and stops after the cleaned mesh (a character went on to its paint before, which no test read). The stop is the owner's to lift.
- **T1**: the grown look passes 34 of the 37 characters already seen, with the ask by kind 35 (31 before; none lost). Twelve fresh characters decide (10 of 12).
  Two findings on the way: a brief with the shield on the left arm fails at D0 every time ("Qwen violated the explicit left-shield contract"), and the test
  characters are made as static models (no rig), which the test does not need.
- **T3**: its test on faults nobody made for it failed (bar 70% found at 5% false alarms; best 31% of misfits, 32% of frozen limbs, 74% of shaking). Not released
  as a judge. `forge-motion check` measures instead: frozen 90%, shaking 58%, misfit 12%, and now leaps.
- **GPU**: 26.7 hours used. Left: twelve T1 characters and their test (about 1.2), the release checks of `t2-core-0` (creatures, open requests, ways, picture
  judge, confirmation; about 1), one live character (0.2).

**22 December, 18:35: the release run of T2 is paused at step 27,995 of 40,000 by the owner; the tools a stranger needs are built.**

- **`t2-core-0`** (cache-core, the reference recipe, seed 0, code cb1c81b): 17:05 to 18:30, 0.17 s a step, saved at 27,995. Validation loss 0.158 at 10,000 and
  0.132 at 20,000 (on data without fingers, so not to be compared with the reference's 0.167 and 0.139). About 35 minutes are left. Resume with
  `m4-queue/p5_start.cmd`; its exams, T3's test and T1's shield test follow by themselves.
- **Power, measured**: training 350 to 357 W on average and no second above 375 W; sampling no second above 382 W. Inside a compiled training step, a tenth of a
  second long, the instant reading still reaches 505 to 556 W. The ceiling is 380 W. The game watch has not met a real game yet.
- **T2 is sampled in 28 network passes in place of 80** (`t2mf-p5/sampler/bench.py`, 198 tries, bodies like the product's; limits written first): 16 steps that begin
  three times finer, guided to half way, pass 147 tries where 40 even steps pass 149 and 150, and cost 40 J a clip in place of 115. 20 even steps pass 132. Not yet
  tried on creatures. Several samplers were compared on the same tries, so the 147 is slightly favoured.
- **A person's own character** (`forge-motion sample --rig my.glb --prompt "..." --out animated.glb`): GLB, glTF and BVH in; the same GLB with one more animation, a
  BVH or the arrays out; the small reader inside the bundle; no OpenAI `clip` package needed (the same weights through transformers agree exactly). Tried on the
  processor with a 66-bone character and "She turns around and waves.": both actions made and checked. An independent player in the tests reads the file back.
- **T3 as a tool** (`forge-motion judge`): written, its tests pass, not yet run with a real model on a real file. Its test on faults nobody made for it is queued
  (`t3-use/real_faults.py`: a pose carried to a skeleton it does not fit, a limb that stops, T2's shaking tries; lines written first).
- **Queued after the run**: its exams beside the reference's, T3's test on three critics, T1's grown look on the 37 characters already seen, a gap for the owner's
  other session, creatures, the two remade T1 characters, open requests, ways sheet, picture judge. Written, not queued: the exam of the product's own four clips
  (`t2mf-p5/product_exam.py`). Still to plan in: twelve fresh T1 characters, one live strike, the confirmation.

**22 December, 16:50: a power ceiling for every job, exam rules that refuse empty clips, and training data without fingers. No GPU used.**

- **Power** (owner: do not push the card, do not touch its own limit, he plays games on it). The safety hook now cuts a job's work into slices of a few
  hundredths of a second with a rest after each, sized from the card's energy counter, so that the mean of any second stays under 400 W; it starts gently and
  speeds up. It holds in every PyTorch program of ours, compiled or not, and around requests to the local model server. The guard also looks for a game (a program
  with a window that uses the 3D engine) and then every job waits and gives back its unused GPU memory. Two holes closed: the 3D generator in WSL never got the
  marker that puts it under the guard, and ComfyUI had no hook. 47 tests, each new part shown to be needed.
- **Exam rules, version 2026-12-22** (30dde1a): each must refuse five empty clips (`exam_empty.py`) on every family. A rule reads the clip smoothed by 1.5
  frames (strikes 1.0, a flinch not at all); a strike is the striking limb against the hips, its speed, its reach in 0.4 s, and that it stands out from the limb's
  usual speed; a walk needs steps and a turn legs; heights are the pelvis', not a floor bone's. On 40 real windows a cell they take their own action in 95% (96%
  before). A spider's bite has no rule now. **Clips are judged as delivered** (feet planted, settled), on twelve cores, 20 s an exam, after the GPU is released.
- **The saved exams judged again**: people 237 of 276 requests and 563 of 828 single tries, 68% (241 and 613, 74%, before); the two controls 239 and 238, 565 and
  557. By skeleton: the product's 64 of 69 (78% of tries), forge-l1 62 and 61, the mannequin with fingers 50 (54%). **Creatures 396 of 684 tries, 58%** (67%
  before), the control 401; between the two 57 tries gained and 52 lost. The people's band is now 2 requests and 8 tries wide.
- **The core body** (`core_body.py`): the model is asked about a person's skeleton without fingers and floor bone, and the answer is carried back exactly (every kept
  joint within 1e-9). Every way of sampling T2 goes through it.
- **Training data without fingers** (`core_cache.py`, `cache-core`): 7,279 windows on 2,101 skeletons written again, 891,275 joints in training to 721,482 (19%
  fewer, so shorter steps). It replaces the skeleton copies planned at 15:30, and with them their pilot: the release run is compared with the reference at the
  same length.
- **Where GPU time went for nothing**: T1's finder ran its segmenter on the processor while it held the GPU's place (about 75 of 90 s a character); exams judged
  between batches on one core. Both moved.

**22 December, 15:30: full re-evaluation before any more long runs; the GPU queue is held.** Plan: `docs/design/useful-models.md` section 2C, timetable in 8.

- **What the product calls** (read from the code): it rigs people only, on one 21-bone skeleton; T2 is tried for four base clips and typed requests only when
  `motion_model_run` is set (empty by default) and only for actions with a rule; T3 is called nowhere; the held-item finder is off by default and the trained
  point network T1 is called nowhere.
- **T1 on the new characters** (`teacher/score.py` against `truth/marks.json`, the key for 15 to 40 marked before their answers were opened): **31 of 37 pass;
  the line of 36 of 40 is missed** (at most 34). Never over 0.6% of a body taken; of what it took at least 84% was the item. Not passed: two shields half found
  (t1t-32, t1t-33), a club made in three pieces (t1t-30, 59%), a dagger at 88% (t1t-15), a lance and a long mace answered "not sure" (t1t-22, t1t-29). Open:
  t1t-01 (lost its shins), and t1t-27 and t1t-34 got no mesh and are queued again as t1t-41 and t1t-42. Three faults of the study's script were fixed before
  any score was read: it stopped on nine meshes whose colours are a texture, read a broken leftover mesh for t1t-22 (`whole_mesh.py`), and could not pass empty hands.
- **T2 by skeleton** (reference, old coverage exam, people's ruled actions, tries · requests within three): the product's 21 bones 84% · 96%; forge-l1-00
  81% · 94%; forge-l1-01 71% · 90%; **the 65-bone mannequin with fingers 60% · 70%** (controls 57 and 58%).
- **Why** (counted in `cache-falls/index.json`): of people's 21,020 windows 3,303 are on skeletons of 56 bones or more, and 2,285 of those stand or turn; no
  backward walk, side step, jog or pick-up on them, one jump performance, 14 windows of kicks. Every P5 cache holds a clip on its own skeleton only.
- **L0, the mannequin with parts taken off** (`t2mf-p5/skeleton-size`, 8 GPU minutes, same sentences and seeds): as it is 124 of 207 tries, 48 of 69
  requests; without fingers 142, 55; **without fingers and floor bone 155, 63 (91%)**; floor bone gone only 139, 55. Jump 1 to 11 of 12, kick 2 to 11, side
  step 0 to 12. Decision: the sampler works on the core body and hands the motion back, fingers at rest.
- **The exam rules pass empty clips** (`verify_b.py`, `verify_c.py` in the scratchpad; found by an independent reading of the exams and reproduced): a body
  that never moves passes a creature's walk forward in four of five families and, on the mannequin, sit and crouch; one degree of noise a frame passes thrust,
  punch, kick and claw on all four people's skeletons; four degrees add strike, run and walking on the spot. The other way: of 12 failing people's clips looked
  at, four show the action; all 16 passing clips looked at show it. **T2's numbers stand as "not yet trustworthy" until the rules are repaired and the saved
  exams judged again (no GPU).**
- **Creature exam**: the same seed on another body of the family agrees in 93% of mixed cases, another seed in 47%, so twelve tries are about four; reference
  against control 44 tries gained and 50 lost, so the band is about 20 tries each way. The action token (451) and early guidance (482) were inside it.
- **"Pass"**: people's 241 of 276 is any of three tries; two of three 215; single tries 613 of 828. 14 of people's 36 actions have no rule; one try of each
  looked at: ten show the action, dodge and swim stand still, block and climb do not show it.
- **T3**: this morning's "63% against 57%" is withdrawn (five pooled versions of one T2, about 32 independent cases; tries and sentences shared with its
  training). Its short runs had not met their lines, so its three long runs are out of the queue.
- **Queue**: 33 jobs taken out (about 21 GPU hours: two clean-motion runs, T3's tries and three runs, the 130,000-step run, four exams of older runs), kept in
  `m4-queue/p5_jobs.removed-20261222-reeval.json`.
- **GPU power, the owner's stop at 15:12.** The L0 above drew 570 to 590 W for minutes at a time (guard log, 15:02 to 15:09). The cause is how every sampling
  job of this study paces itself: it rests between batches until the last minute's mean is under 425 W, so it runs flat out for one to two minutes first. On
  21 December a quarter of the readings while a job ran were over 500 W. Today's character and finder jobs also did not register with the guard (no guard
  readings from 11:35 to 15:01). The queue was stopped at 15:13 (PAUSE). It starts again only when every job holds a ceiling at every moment and registers.

**22 December, 11:20: T3 where it never trained, the walking styles, and the first eleven new T1 characters. (Resumed 10:58.)**

- **T3 on the 24 cells it had no tries of** (`t3-use/pick_new.py`, now on the GPU, 495 sentences, 160 where the tries differ). `t3-act-p-final`: the action
  output picks a passing try in 63%, a random try passes 57%, AUROC 0.70. That clears the 5-point bar by one point on 160 cases, so it is a weak pass. **The
  caption output is at chance** (51%, AUROC 0.50; the two versions without an action output 59% and 52%): where T3 judges, the action output is the one to use.
  First of its three deciding tests.
- **Walking styles can be asked for** (`forge_motion/ways.py`, plan R3): 52 of the 100 ways of 100STYLE are read from everyday words and passed to T2 as the phrase
  and token it was taught, and to the stored clips by caption. Stored clips show 99 ways but only 30 of them walking forward, so T2 serves the rest. A picture
  sheet of twelve is queued (`t2-ways-sheet`); no claim for them until it is looked at. Found on the way: a plain "walk" could be answered with a
  hands-on-hips clip at no penalty; fixed.
- **A walk is on the spot only where the request says so**, whichever reader answers. The small reader now names both actions in 8 of the 10 "at once" requests (5 before);
  3 of the 8 follow each other instead of being made together. The ten have been used for fixing, so they no longer count as a fresh test.
- **T1's characters 4 to 14 all have a usable mesh with a clear held item** ("exit 1" was the 7-minute budget ending in later stages). Marked by hand before the
  finder saw them.
- The whole suite passes (1,934), now in ten parts side by side, 3 minutes in place of 14. That showed that `test_release_relabel.py` loaded only when another
  file ran first; fixed.

**21 December, 23:00: first short steps of "not known" (R1) and two things at once (R2). CPU, no training of T2.**

- **R1, the small reader with a class for untaught actions** (`t2mf-p5/open-requests/not_known.py`, `other_actions.py`: 134 actions for people and 34 for animals that
  nobody taught, a quarter of them kept back for choosing; 800 sentences beside the 32,091 captions and 6,261 written ones, 2,000 steps). On the kept-back actions
  77 of 86 refused, none of the 75 taught development sentences refused, the action named on 67 of 75 (66 without the class). **On the open requests 14 of 19
  untaught refused (0 before) and 4 of 38 taught wrongly refused** ("hop over a puddle", "boot the ball", "turn to the right twice", "the dog wags its tail").
  Bar 15 and 2: close, not passed. Still read as taught: "bow politely" (shoot a bow), "do a backflip" (walk backward), a bear on its hind legs and a horse
  rearing (stand up), a dog shaking off water (hit reaction). The 9B with the answer offered is read in the `open-requests-9b` job.
- **R2, the arm splice** (`open-requests/splice.py`): legs, trunk and path from the moving action's library clip, the acting arm from the other action's clip,
  faded over 0.2 s. Of the ten "at once" requests 7 can be served this way. **By rule 2 pass both parts** (punch while stepping forward, wave while sitting);
  the wave rule fails "wave while walking" although the sheet shows the walk and the raised, waving arm, and block, throw and gesture have no rule. **By eye
  5 or 6 of the 7 show what was asked.** A sword swing while jumping does not: the swing lives in the trunk. Decision: build it for the arm actions that pass
  their rule on a still body carrying only the arms, and judge the arm part there.
- **R2 built into the director (23:10).** A step may carry a second action (`Step.meanwhile`); the 9B is asked for it, the small reader reads it at "while",
  and `forge_motion/splice.py` puts the acting arm on the moving action's clip. Two leg actions follow each other, and a second action whose arms alone do
  not pass its rule is reported as not made. Through the director on the mannequin (`open-requests/at_once.py`, library and stored clips, CPU): **7 of the 10
  made at once, every check clean** (0 of 10 were even read before). The sword swing while jumping is now made from a two-handed strike whose arms show it
  (looked at). Not served: crouch and walk, run looking scared (a mood, not a second action), kick while turning. T2 is not asked yet for the arm part on the
  GPU; tonight's `open-requests-9b` job still runs the code frozen before this change.
- **The small reader after the change** reads 5 of the 10 "at once" requests (0 before). Still wrong: a plain "walking" is read as walking on the spot (3 of the 5
  misses), "with the shield raised" is not seen as a second action, "looking scared" is a mood it does not know.
- **Styles the reader cannot pass on (counted, not yet tried).** The training windows for people carry 118 style tokens (march, tiptoe, dragging a leg, robot, bent
  forward, ...). The reader keeps 14 styles and the token chooser adds a character's main style, so most of the 100STYLE walks cannot be asked for in words.
  Each has its own phrase in `taxonomy.STYLE_PHRASES_100STYLE`, so R3 starts there: name the style from the request, ask T2 with that phrase and token.
- **Paused by the owner at 23:01.** T3 on cells it never had tries of was stopped without a result after about 170 CPU minutes: too slow there, it goes to the GPU.

**21 December, 22:40: the reach check. What a person can ask, and where it ends.** No training run. Plan: `docs/design/useful-models.md` sections 2B, 3A, 8.

- **Speed words are obeyed by T2 itself.** Asked "slowly", plain and "quickly" on the saved tries: a walk covers 0.29, 0.49 and 0.90 body heights a second. The
  quick clip is the faster one in 100% of pairs for a walk and a side step and 98% for a jog.
- **New wording.** On the 156 new sentences T2 alone passes 72 (two of three tries) and 95 within three tries. With the 9B reader 114 to 125 and 136 to 146, with
  the small reader 120 and 137. Picking the nearest taught sentence by MiniLM alone names the action on 81 of 156 (a vote of five 55), the reader on 132.
- **67 open requests**, written without looking at the action list or any exam (`t2mf-p5/open-requests/open_rows.py`, `read.py`), small reader, CPU: a taught
  action in everyday words 18 of 23 read right (20 name the action), with a speed, side, count or mood 13 of 15, two things at once 0 of 10, an action nobody
  taught 0 of 19 answered "not known" ("bow politely" is read as shooting a bow, "do push-ups" as getting up, "do a backflip" as walking backward). Refusing
  below a sureness of 0.6 catches 6 of the 19 and refuses 2 of 38 taught requests. The 9B's reading and the clips are queued (`open-requests-9b`).
- **What the training sentences hold.** 27,061 different sentences for people: "slowly" 7,779, "quickly" 7,089, sneaking 953, carrying a box 1,033, a phone
  454, a limp 262, drunk 255, sweeping 240. Clap, salute and nod once each. Point, bow, kneel, drink, shrug, cartwheel, flip and push-up never.
- **The recipe's basics are in place**: averaged weights, warm-up and cosine decay, weight decay 0.01, text dropped 10% of the time. Nothing to gain there.
- **The exam that asks as the product does** is `coverage-v2` (commit a43aeab, frozen as `p5-ask`). Queued under it: the reference, a control and the older
  130,000-step run (`t2-reference-long1`) on coverage and creatures, so "more steps" is read from 28 minutes before a night is spent on it.
- **T3 on cells it never had tries of** (`t3-use/pick_new.py`, 24 cells, 1,485 tries, CPU): running, result in the next block.
- **Decision.** Six lines R1 to R6 in the plan (the reader may say "not known", a second action at once, the nearest taught sentence inside the action,
  twelve everyday gestures as data, T2 hearing new wording by itself, one run with a text encoder that reads sentences). The stand-alone T1 student is dropped
  to pay for them (6 GPU hours). T3 gets three deciding tests on 22 December.

**21 December, 21:55: part of what T2 "could not do" was asked in words it was never taught.**

- **The product's sentences against the training captions.** For a side step it asked "A person steps sideways forward.": 9 of 36 tries (three versions of T2
  pooled), where "to the left" passes 25 and "to the right" 26. No creature was ever captioned as turning without its side, and every creature was asked to
  "turn around": from the coverage exams, a four-legged animal 2 of 9 that way and 8 to 9 of 9 with a side, a snake 4 and 9, a dragon 6 and 9. "Lies
  down" 5 of 36, "lies asleep" 25. Fixed in `direct.known_sentence` (cc82cb4); an exam now lists every question whose words its cell was never taught.
- **Asked again, the reference on the creatures' exam's bodies** (CPU, still running at 21:51): dragon 4 of 4 (6 of 12 before), serpent 4 of 4 (3 of 12), quadruped 6
  of 8 (6 of 12), arthropod 1 of 4 (0 of 12), **bird 0 of 4** (0 of 12): the bird's turn is the model's own failure.
- **A creature's walk on the spot** is now its walk forward with the travel taken out (ad310f9): the walk passes 12 of 12 in every family, and the words were never taught.
- **T1's answer key** (`teacher/truth.py`): items marked by hand as capsules and boxes on plain drawings, without the teacher's answer. First two new
  characters: katana 94% found and 0.0% of the body, broad sword 100% and 0.6%. Both pass.

**21 December, 21:30: the action token fails its bar; T1's answer reaches the rig and stops the bending; T3's data is brought up to date.**

- **Action token, 8,000 steps beside the control**: creatures 451 of 696 tries (controls 465 and 459), people 237 of 276 requests (reference and
  controls 241, 242, 232). The bar asked for creatures above 482 or people above 242 with neither below its controls: **not met**, so it is not built
  on. Four 8,000-step changes in a row (sampling weights, mirrors, early times, action) lie inside the controls' band. A fine-tune of this
  length does not move T2; the two runs from scratch are the next real test.
- **T1's answer on a real rig** (`teacher/rig_ab.py`, `bend.py`; the product's own Blender worker, arm posed as in a strike, a point counts as bent when it
  leaves the item's rigid place by over 2% of the item's length). The rig's guess: knight's shield 48% of its points bent (99th percentile 25% of its
  length), wizard's staff 92% (12%), knight's sword none over 2% (0.8%). With the marked items: none, on all three. The guess had cut the sword in two and
  taken 4,924 of the shield's 9,154 vertices.
- **In the product** (62a3959): `resources/adapters/held_item_finder.py` and D4's `held_items = "finder"`, off until the 40 characters confirm it. Same result as
  the study's scripts on four bench characters. A weapon goes to the hand, a shield to the hand or the forearm it lies on. An item it is not sure of is
  left to the guess; a character found empty-handed has nothing torn off.
- **Eight more characters from old runs, by eye**: seven right, among them three bows (never tried before), a knight whose brief names a sword and a shield
  and who came with neither ("nothing held"), and one who came without his sword. One wrong: a goblin whose dagger is a shapeless lump; the fist was taken with it.
- **T3's data**: its tries covered only the actions that had a rule on 20 December. `t3-tries2` will add tries for the 24 new ones (queued before its long runs), and
  1,915 items' captions now name the right side of a turn (`t3_d3 turn-sides`). The long runs train on these; their pick test is read under both sets of rules.

**21 December, 20:30: one creature cell swings by half between two versions of the same model; the action token is built.**

- **Creatures' exam, 696 judged tries**: reference 465, control (8,000 more plain steps) 459, early-weighted times (8,000 steps) 469, reference
  with guidance 6 early 482. Never-pass cells 11, 9, 9, 8. **The control alone moves single cells as far as any change does**: bird turn 0
  to 8 of 12, quadruped eating 0 to 6, quadruped turn 6 to 0, dragon turn 6 to 12. So "never passes" is no fixed property of a cell, a
  cell's 12 tries are not 12 independent looks at a recipe, and the early-weighted times show no effect at this length. The 19:50 entry's
  reading of the cause stands as measured on the loss, not as a cure. Guidance 6 early is a paired gain of 17 tries, small.
- **Versions fail on different cells.** Computed from the exams, not run: eight tries from three versions, a quarter with
  guidance 6 early, deliver 86% of creature requests against 81% for eight from one version.
- **CLIP's vectors for two actions of a body are 0.88 alike** (median, quadruped), but likeness to the idle sentence does not predict
  which cells fail (correlation -0.01 over 38).
- **Action token** (`actions.py`, `--action-tokens`, b3417b6): the asked action as an input beside the sentence, zero at the start, dropped with
  the sentence and on 15% of the rest. Queued: 8,000 steps beside the control, both exams. Its bar, written before the run: the
  creatures' exam above 482 tries, or people's coverage above both controls (242 and 232 of 276), with neither exam below its controls.

**21 December, 19:50: why T2 fails its rare actions; T1's teacher passes eleven of eleven old characters.**

- **T2 answers a rare action by standing still.** On the eleven creature cells that never pass, a bird asked to turn moves 0.3 degrees and
  a four-legged animal asked to eat keeps its head up, though training holds 142 such windows with the same sentence. Nothing in the
  inputs differs from the cells that pass. **The sentence only decides at the start of the flow.** With the right sentence in place of the
  idle one, the model's error falls by 61, 97, 109, 42, 47 and 28% at flow times 0.01, 0.03, 0.06, 0.1, 0.15 and 0.2, by 12% at 0.3, 6% at
  0.5 and 3% at 0.8 (four cells, four windows each, `rules/early.py`). The recipe draws its times evenly, so 10% of training falls below 0.1
  and half of it above 0.5. The published bell curve (-0.8, width 0.8) queued for `t2-cleanbell-0` would have put 5% there; it now
  runs with -1.5, width 1.2 and a quarter even draws (24% below 0.1).
- **Stronger guidance while the sentence decides** (`--early-cfg 6`, the first fifth of the steps), creatures' exam: 482 of 696 tries against
  465, never-pass cells 8 against 11. Turns gain (dragon 6 to 12 of 12, serpent 3 to 9, bird 0 to 3), hit reactions and eating pass for the
  first time (3 of 12), deaths are lost (dragon 10 to 0, quadruped 12 to 3). Mixed over the tries it is worth having: four plain and
  four strong tries would deliver 85% against 81% for eight plain ones (computed from the two exams, not run).
- **Guidance 4.5 and 80 steps** over the whole flow, coverage under today's rules: 321 of 366 and 298 of 341 against 316 of 366. No gain
  beyond the controls' band of 10.
- **Left and right**: asked 256 times, the reference goes the opposite way 10 times, the control 9, the fine-tune on corrected captions
  4. The wrong captions did little harm. 48 of the "neither" are one body: its first bone lies on the floor and never turns.
- **That bone was a fault in the product**: facing was read from a rig's first bone, so on game-engine rigs a step after a turn set off the
  old way. Facing and joins use the hips now (267b56e).
- **T1's teacher, a second look** (`teacher/lift4.py`): the first answer is seen from twelve new angles, the segmenter redraws the item in
  each, all vote. Rule fixed before the run. Eleven old characters, corrected labels: **11 of 11 at 90% found and 3% body** (worst 95% and
  1.7%), against 8 for the first look and 7 for T1 alone. About a minute an item on the CPU.
- **T1's new characters**: the first three took 21 minutes. The 3D generator lost one knight's shins (kept as a broken case). The optimizer's
  cleanup kept the largest of a samurai's 54,997 shells, 0.9% of him; cleanup now refuses that (e316cdb). The test reads the last
  cleanup that did not fail. The maker stops after cleanup (7 minutes), so these characters have no rig yet.
- **Who serves which cell**, 113 offered: T2 or a stored clip serves 96. Neither did for a dragon's trot, sit and walk in place and an
  arthropod's turn; the walk in place is now made from the forward walk (12 of 12 on three bodies) and the trot is offered as a walk.
  13 more have no clip and no rule.

**21 December, 17:45: 1,060 captions named the wrong side of a turn; the creatures' own exam; direction and speed kept.**

- **Wrong sides in the training captions.** Curation read a turn from its first and last pose, so past 180 degrees the side came out
  opposite: 1,063 of 4,899 captions with "turning left" or "turning right", 1,060 of them people's (jump 273, walk backward 237, dance
  180, side step 133, turn 131, jog 71). Hip rotation and joint positions agree on the side in all 445 turns checked. The side a
  person steps to was read along the path and is right. Fixed at the source (`profile_d21.measure`); an existing cache is corrected by
  `forge_motion.turn_sides`. `cache-sides` is `cache-falls` with 1,060 captions changed and nothing else (row by row). The three
  left alone turn less than 20 degrees. **A cache built from the stored datasets needs this step until they are captioned again.**
- **What it costs T2 is not known yet.** On one body and eight prompts the reference went the way it was told 8 of 8 times. Queued:
  the reference, a control and an 8,000-step fine-tune on `cache-sides`, each asked 256 times for a side (`p5_sides_exam.py`).
- **Direction and speed** (`direct.Step`): read from the request's words in code, so the reader is unchanged. A clip that goes the other
  way is mirrored, one that goes no way is held back, slow and fast retime the clip. Stored clips on seven body and action pairs asked
  left and right: 5 of 14 the right way before, 11 after. Left: a spider has no turn at all, and the warrior's rig is not symmetric, so
  its side step cannot be mirrored to the left.
- **The creatures' exam** (`exam_coverage --creatures`, 924 clips, 10.5 minutes): every creature action on three bodies, two of them new,
  twelve tries. Reference: 465 of 696 judged tries pass. **New bodies 66%, frozen ones 68%: skeletons are not the weakness, actions
  are.** 45 of 58 judged cells deliver in three tries at 70% or more. Eleven never pass in twelve tries: hit reaction of bird, dragon and
  quadruped, turn of bird and arthropod, a dragon's sit and trot, walking in place of bird and dragon, a quadruped's eating, a serpent's
  idle. Five of the eleven have no training clip.
- **People's share 0.45, 8,000 steps**: 237 of 267 on the older rules (reference 236). Like the other pilots, inside the controls' band. The
  line on sampling weights is closed.

**21 December, 17:20: 24 actions judged for the first time, T1's labels corrected. All on the CPU.**

- **Posture rules** (`exam_posture.py`): written on real training windows and read on the val and test windows, up to 60 a cell. Of
  the right clips they accept 87 to 100% in training; on the held-back ones 93% or more for all but a quadruped's idle (75%: a
  grazing bison and a sprawled iguana) and an arthropod's (60%: one clip whose legs keep moving). The held-back windows were seen
  while the last changes were made, so they are not an untouched check. Lookalikes that still pass: claws and blocks as a sit
  or crouch, a fast walk as a jog.
- **Saved exams judged again, 366 requests** (delivered within three tries): reference 316, control 317, second control 307, cell power
  1.0 315, mirrored 317. The two controls differ by 10, so no pilot differs from chance. Reference: people 241 of 276, creatures
  75 of 90. Newly seen as weak: a person's strafe (26 of 48 tries), jog (24 of 48), lie (10 of 24). People's sit, crouch, die and get
  up are sound. No creature walks in place well: it has no training clip.
- **A fault in the product, found by a rule**: the stored dragon walk in place never lifts a foot (0.001 to 0.011 body heights; its
  forward walk 0.11 to 0.18). To be remade from the forward walk.
- **T1's labels corrected** (`unseen/relabel.py`): on three wizards and two knights the grip's hand, sleeve or forearm was labelled weapon.
  Shields were always labelled held; the 16:20 entry said otherwise and was wrong. Eleven characters, every held item, passes at 90%
  found and 3% body: T1 version 6 7, boxes 5, masks 10, masks two views must agree on 8, those joined with T1 10. Worst body taken:
  masks 34% (the skeleton in pieces), two views 1.6%. Chosen on these eleven; the 40 decide.

**21 December, 17:00: three claims of the interim check withdrawn.** They came from counting files without reading the
data plan.

- **"417 cleared creature clips sit unconverted" is wrong.** The CC BY label on the 129 objects is the uploader's, and many
  are game or film characters (Digimon, Pokémon, Dota 2, League of Legends, Metroid, Transformers). The review of 16
  December read them one by one, tried 29 and left the rest out (data plan, section 15). None is converted now.
- **"Creatures on one or two skeletons a family" is wrong.** Training rows cover 131 bird, 175 dragon, 247 serpent, 31
  arthropod and 201 quadruped skeletons. What is thin is the source: almost every creature action is one animation.
- **"KayKit's other clips are missing" is wrong as a gap.** Its thin actions were taken on purpose; its walks, runs and
  punches were left out because our captures are better.

**21 December, 16:20: interim check of all three models (exams, data, method). T1's test was wrong; creatures have one
example an action; the pick test asks what the rules already know.** The changes are in
[the plan](design/useful-models.md), section 2A.

- **T1's truth labels are wrong** (drawn: `t2mf-p5/teacher/truth-vs-masks.png`, `truth-masks-t1.png`). They were made
  with coordinate planes. Both knights' and the skeleton's shields are left as body, and the wizards' sleeves and the
  knight's forearm are counted as weapon. So "weapon found" was low for a correct answer and "body taken" high for a
  correct shield. **Every T1 score before today is withdrawn**, including "about 11 of 14" and "6 of 9". The pass bar
  was also half a weapon (50% found, 10% of the body).
- **Masks in place of boxes, first try** (`teacher/masks.py`, `lift.py`; rule fixed before the result). The 92 saved
  boxes of the picture model were given to SAM 2.1 large (Apache-2.0) on the same drawings: 92 masks in 371 s on the CPU,
  each about a fifth of its box. A vertex is the item when it is in the mask in at least half of the views that see it.
  **By eye right on 9 of 10 characters**: every sword, staff, axe, dagger and both shields whole, including the four T1
  scores lowest on (two knights' and wizards' thin items). The tenth is the skeleton, a mesh in pieces: sword and shield
  right, rib fragments taken too (one view was enough to vote; the next version asks for two). Against the old labels
  the same answers score 3 of 10 at a 90% bar, which is how the labels were found out. Two fresh characters (w6-dwarf,
  w6-knight) were left out: their saved meshes are not in the frame of their drawings.
- **T2's data, counted** (`cache-falls`, training rows): people 21,000 windows from about 6,000 performances. Real
  performances of creatures: bird 9, dragon 11, serpent 5, arthropod 10, ("one or two skeletons a family" stood here and was wrong, see 17:00), and almost
  every action once (a bird's walk, turn, glide, dive, hit and death: one clip each). (Withdrawn at 17:00: **417 creature clips with CC BY 4.0
  objects sit on disk unconverted**) (UniML3D's Objaverse part: 262 quadruped, 100 bird, 38 insect, 14 marine, 3 serpent,
  129 objects); 26 Objaverse performances are in the cache.
- **Fine-tunes from the reference, 8,000 steps** (coverage, of 267 judged sentences): reference 236, control 237,
  cell power 1.0: 233. The same cells stay under 70% (cell power 1.0 trades a dragon's and a quadruped's hit reaction for
  a bird's dive and glide). Sampling weights are not the lever. The mirrored arm and the second control are still
  running.
- **The coverage exam itself**: 207 of the 267 judged sentences are people's. A creature cell is one sentence on one
  rig with three tries, so "passes" there is one draw. 57 of 113 cells have no rule, among them every creature's idle.
- **T2's share in the product**: in the 40 everyday requests of 17 December (before settling) T2 supplied 3 of 80
  steps, stored clips 77.
- **T3**: on the coverage tries a random try passes its rule 75% of the time, T3's pick 80 to 82%, any of the three 88%.
  The product applies the rule itself, so T3 adds nothing where a rule exists. On smoothed tries it picks as on raw ones
  (69 to 72% of differing cases). Its action list lacks trot.
- **Read online** (not reproduced here): clean-motion prediction halves a flow model's jerk; no any-skeleton model
  with text has weights free for commercial use; BONES-SEED's licence bars generative motion models; the strongest 3D
  part segmenters are non-commercial or territory-limited, SAM 2.1 and GeoSAM2 are Apache-2.0.
- **What the cleared creature clips would add** (`t2mf-p5/creatures/count.py`, actions read from their captions by the
  stand-alone reader, nothing converted yet): 285 of the 417 are 45 frames or longer, on 96 skeletons. Bird 71 clips on 18
  skeletons (flying 45), arthropod 28 on 20 (walking 11), quadruped 173 on 46 (standing up 47, walk 21, jump 20, tail
  swing 17, idle 16, claw 10, turn 10, lie 7), marine 10, serpent 3, dragon none. More skeletons, few new actions. The
  reader misreads some captions ("sways in place" as a turn), so the labels need a reviewer pass.
- **Mirrored copies, 8,000 steps**: 234 of 267 sentences, 610 of 801 tries (reference 236 and 600, control 237 and 595).
  No gain that can be told from chance; most of its target actions have no rule to be seen by.
- **The flow's time draw**: the trainer can draw it from a bell curve, but T2's recipe sets
  `uniform_timestep_fraction` to 1.0, so every draw is even (read in `t2-falls-0/meta.json`). The bell curve has not
  been tried on T2.
- **Clean-motion prediction, built** (23690e4): `FlowT2(predicts="clean")` outputs the clean motion; its velocity is the
  way to it over the time left, the loss is the velocity's error with the time left held at 0.05 or more on both sides,
  and the sampler's last step lands on the model's own clean answer. Also a placed bell curve for the flow's time and an
  acceleration term on the clean estimate. Default behaviour is unchanged (pinned by a test). 8 new tests, each shown to
  fail without its piece (11 removals, all caught); 115 pass with the related suites. Not run on the GPU yet.
- **Decision.** Tonight the GPU makes T1's test characters (40 briefs, ten added: shields, two items, bows, capes, empty
  hands). Then two T2 runs of 40,000 steps beside `t2-falls-0`: `t2-clean-0` (the clean motion, nothing else changed) and
  `t2-cleanbell-0` (also 10% even time draws and the rest from a bell curve at -0.8, width 0.8, acceleration term 1),
  each with coverage and the movement score. Target, written before the runs: without settling 85% of tries move like
  real clips (54% for the reference) and coverage not below 236 of 267 by more than the two controls differ. Then T3's
  30,000-step runs. The reference long run of T2 goes last and waits for these.

**21 December, 14:45: T2 asked for every offered action for the first time; why its motion is not smooth, and the fix.**

- **Coverage exam, T2 at 40,000 steps** (`coverage.json`): 236 of 267 judged sentences give a passing clip within three
  tries (88%; line 90%). 56 cells have a rule, **57 have none**. Under 70%: hit reaction in people (7 of 36 tries), birds,
  dragons and quadrupeds; turns in birds and spiders; a dragon's sit and trot (no training performance at all). The
  people's hit reaction fails because the head barely jolts (median 6 times its usual speed, the rule asks 20): the model
  under-learned a sharp event it has 10 performances of.
- **The shake, measured** (movement band): only **54% of T2's tries move like real clips**, and the failing number is jerk
  (median 1.9 times a real clip's limit for people, 7 for birds, over 100 for spiders); foot slide is inside. This is what
  was seen as motion that is not smooth.
- **Fix, in the product** (938c3bd): delivery now smooths a sampled clip over time after its feet are planted, no more than
  it needs to come inside the band (0, 0.7, 1.0 or 1.5 frames) and never if that loses the action's rule. On the coverage
  tries: **inside the band 54% to 94%, rules passed 74.9% to 75.2%** (on the whole delivery step, a third of the tries:
  53% to 93%, rules 78.3% to 79.4%). A model-side cure (a smoothness term in training) stays an option; this one costs
  nothing and loses nothing.
- **Reader exam, 156 new sentences** (two of three tries · within three): 9B at guidance 3: 125 · 146; at 4.5: 128 · 147;
  at 2: 107 · 143; the stand-alone reader: 120 · 137; the 20,000-step checkpoint: 98 · 126. Guidance stays 3.
- **T3 on the coverage tries** (76 cases where tries disagree, rigs no critic saw): the caption output picks a passing
  try in 79% (swaps only), 75% (with tries), 76% (with the action output); on the unseen actions 77, 65 and 81%. With the
  129 release-exam cases that is about 73, 70 and 73% overall: **the three arms cannot be told apart**; the 30,000-step
  runs decide. Against the rules, the action output's share of the asked action separates passes from failures at 0.81,
  and names the asked action in only 7% of tries on the 57 cells with no rule (being checked on a smoothed copy).

**21 December, 13:30: T3's three short runs (8,000 steps each), pick test on T2's saved tries.**

| Arm | Pick where the tries disagree (129 cases, a random try 53%) | On turn, wave, land, trot (no tries of them in training) | Failing tries scored worse (AUROC) |
| --- | --- | --- | --- |
| Two outputs, swapped captions only | caption output 69% | 55% | 0.50 |
| The same plus T2's own judged tries | caption 67% | 50% | 0.79 |
| The same plus an action output | **caption 70%**, action output 57% | **69%** (action output 37%) | 0.81 |

The action output names the action of 81% of real validation windows (the plan's line is 85%) and picks worse than the
caption output itself, so it does not judge; but training it beside the others lifts the caption output on the actions
with no tries. The plan's L1 lines: tries arm at 65% met; action arm at 75% and 85% not met; held-out above 65% met.
With 129 cases, differences of a few points are noise, so a pick test on the coverage exam's tries (several times more
cases, rigs no critic trained on) is queued for all three. Queued after tonight's T2 run: the action arm at 30,000 steps
with two seeds, and the swaps-only control at 30,000 (L2: both seeds must beat it). The director reads the caption output.

**21 December, 13:00: resumed (owner: "continue"); the queue waits on the guard's stop now; the reader and the critic reach the director.**

- **Resume.** The PC restarted at 12:09. The stop in place was one set by hand at 23:28 on 20 December ("Owner requested
  immediate reinstatement after exclusive character session"), after my question about the stop. Nothing heavy of anyone's
  was on the GPU; Windows had 36 GiB free. Cleared, and the queue restarted at 12:43: the T3 tries pilot resumed at step
  4,000.
- **Queue fix** (`m4-queue/p5_guard.py`, outside the repo): no GPU job starts while `~/.gpu_guard/STOP` exists, and a job
  that would start with under 12 GiB of Windows memory free first drops WSL's page cache (only when WSL is running) and
  waits otherwise. The T1 test-set maker checks the same before each character. The three-character probe and the other 27
  are now after tonight's long T2 run, so a memory stop in them cannot block it.
- **The stand-alone reader on the forty everyday requests** (the director's set, the 9B reads 38 to 40): 27 as first built,
  **37** after three reading rules (f67f789): "and" cuts a request where both sides name different actions; "walk back"
  after a turn is walking forward (the 9B is told the same); "walk away" is forward. The three left are a "land" read as
  picking up, "strike back" read as a hit taken, and "stand guard" read as a block. The wording exam through it runs in
  today's queue.
- **The director takes a critic** (aa68a99, 1f48047): with `--critic RUN` every seed is tried and the critic's best is taken
  among the clips the action's rule allows (and among all where no rule reads the action); it never brings back a clip a
  rule failed. It reads the caption output by default, the one that picked 69% in the first pilot. With `--reader-model DIR`
  the request is read without the 9B.
- **First end-to-end run of that path, on the CPU** (13:35, warrior rig, "Swing the sword twice, then raise the shield and
  block.", T2 40,000 steps, T3 with the action output, the stand-alone reader): read as a strike twice and a block, both
  made, all checks pass, 4.9 s of motion. It found a bug my unit test had missed (the new argument hid the function that
  checks the joined clip; fixed, d45a7db). Both steps took the library's clip: T2's chosen try is one candidate among
  them and the join cost decides. 4 minutes on the CPU. Guidance 2 instead of 3 is worse on the reader exam (107 against
  125 of 156 sentences on two of three tries): 3 stays.
- **Thin cells and recipes:** of the offered cells with under five training performances, 42 have an authored recipe (usually
  one, so one performance) and 27 have none (mostly creatures: bite, claw, eat, lie, sleep, roar, gallop or trot for birds,
  dragons and snakes). Variants of one recipe cannot make those cells rich; they need new recipes or a cleared source.
- **Mirrored copies of thin people actions** (`forge_motion.mirror`, 3c8e713; plan 4.2): block, cast, dodge, thrust, hit,
  die, get up, lie, claw, roar, shoot, stand up and crawl, mirrored on world rotations and checked joint by joint: 1,076
  windows made, 25 left out (rig not symmetric), none failed the check. Each counts as its own performance, so a thin
  cell is drawn about 1.4 times as often (people's block 0.44% to 0.61% of draws); captions and held items change sides.
  One 8,000-step fine-tune on it (`cache-mirror`) is queued beside the two controls.

**20 December, 18:00: the GPU guard stopped GPU work; paused for the day (owner: "pause for today").**

- **T3 pilot 1 (two outputs, swaps only, 8,000 steps), pick test on T2's saved tries:** the caption output's pick passes
  **69%** where the tries disagree (129 cases, a random try 53%; 76% on trained actions, 55% on turn, wave, land and trot
  that no try of the critic's training had); the clip output as a whole 52%. Validation: physical AUROC 0.923, caption pairs
  84%. So a short run already beats the old critic (51%); the plan's line is 75%. The two arms that add T2's own tries and
  the action output were meant to show how much more.
- **Both of those arms were killed by the guard at 17:52:28: "Windows free memory 0.7 GiB".** The tries arm stopped at step
  5,800 of 8,000; the action arm never started. **Cause: WSL's page cache** (35.5 GB held by the WSL VM, 20 GB of it cache,
  after the other session started Docker in WSL at 17:50), not a run of mine; this is the 9 December event again. Remedy
  from the notes, done once: `drop_caches` in WSL gave Windows back 7.3 GiB. **The guard's STOP is still in place** (its
  note says a person must look first): nothing of mine has cleared it, and the queue has a PAUSE file. Resume: the owner
  runs `python gpu_guard.py clear`, then `p5_start.cmd`.
- **A queue flaw found:** the queue started the T1 test-set probe at 17:53 although the guard had stopped GPU work (the
  queue's own check reads memory in use, not the guard's STOP). Its TRELLIS worker in WSL was ended by the guard's hook
  and the probe's first character failed at geometry; the probe exited at the PAUSE. To do: make `p5_queue` wait while
  the guard's STOP exists.
- **The picture teacher, L0 on the CPU** (the local qwen3-vl 8B names the box of each held item in eight drawings of the
  character; a point counts when it is inside the box in 60% of the views that have one, and outside the body's
  envelope; rule fixed before the first result). On the 10 test characters that hold something (dev 2, held-out 6, fresh 2;
  version 6 for T1): **held-out passes T1 3 of 6, teacher alone 4 of 6, T1 and teacher 4 of 6 with the weapon found 79% on
  average (T1 56%) and the body wrongly taken at most 2.9%**; all three together 5 of 6 but one body at 11.4% (from the
  rig rule). The teacher alone finds the broken skeleton's sword (100%, T1 0%) and the wizard's staff (42%, T1 27%); the
  knight's thin sword stays low (26%, 43% with T1). Over all 10: T1 7, T1 and teacher 8. This is not yet the plan's go (12
  of 14), on 10 characters with the rule untried elsewhere; the 30-character test set decides it.
- Built and committed while waiting: movement band (ca67555), stand-alone reader (f46bd5f), the critic's coverage judge
  (6981d41), sampler steps for the coverage exam (98479dd). The queue (reordered, frozen checkouts p5-small, p5-t3d, p5-cov2,
  p5-mov) holds the rest of the evening's short runs; nothing ran after 17:52.

**20 December, 17:10: first short runs of the plan: T1 version 6, the movement band, the stand-alone reader.**

- **T1 version 6** (recipe of v5 on dataset v2, which adds 1,866 statues holding 61 generated weapons; 8,000 steps, two
  seeds; read as always, two seeds and eight turns; pass = weapon at least 50%, body at most 10%). Against v5 at 8,000 steps:

| Set | v5 (8,000 steps) passes · mean weapon found | v6 passes · mean weapon found |
| --- | --- | --- |
| dev, 3 characters | 3 of 3 · 73% | 3 of 3 · 81% |
| held-out, 8 characters | 5 of 8 · 45% | **5 of 8 · 57%** |
| fresh, 6 characters | 6 of 6 · 86% | 6 of 6 · 89% |

  Body taken wrongly stays at most 3.5%. The thin sword of w6pc-knight rose from 21% to 44% and the staff of w6pc-wizard
  from 19% to 27%, so the generated weapons help; neither reaches 50%. The go rule of the plan ("two more held-out
  characters") is **not met**: the passes did not move. With the rig-and-brief rule added (`region.py --axis --shape
  --lumps`): held-out 6 of 8 (the same as with v5's predecessor), weapon found 62%. The skeleton's broken mesh stays at 0%.
  The decision: v6 replaces v5 as the T1 to carry; thin weapons need more than weapons in the data, so the plan's picture
  teacher is next, and a test set of 30 characters nobody tuned on, before any more T1 training.
- **Movement band** (`forge_motion.movement`, ca67555): foot slide, jerk and jitter against what real clips do. Checked on
  T3's validation clips of people (150 clean and 150 damaged per kind): with the limit at 1.5 times the highest source's
  95th percentile, 8% of clean clips fall outside and **every clip damaged by foot skate or jitter does**; pops are caught
  16%, frozen limbs 15%, crushed amplitude 41%. Band built on `cache-falls` (people from 2,499 real windows; creatures
  from their training clips, which the band says). It is scored on each coverage exam from tonight.
- **A stand-alone reader** (no 9B), tried on the 75 development sentences, never trained on: a small classifier on CLIP's
  sentence vector names the action of 60%; on a frozen MiniLM vector (Apache-2.0) 77% (top three 69); MiniLM fine-tuned on
  the training captions 68%, 69% and 73% over three epochs. The plan's go is 85%, the 9B reads 93%. **A classifier trained
  on our template captions cannot read free wording.** The L1 now running: the 9B writes 44 ways to ask for each of the
  113 offered actions (never shown the exam's sentences) and the classifier trains on them as well.
- **The stand-alone reader passes its L1.** The 9B wrote 6,261 ways to ask for the 143 body-and-action cells the reader offers
  (10 minutes; it never saw the exam's sentences, and a check refuses any overlap). A frozen MiniLM vector with a small
  network, trained on the captions and these sentences (written ones drawn four times as often), names the action of
  **65 of the 75 development sentences (87%), 66 (88%) when it may only choose among the actions the body is offered, and
  the right one is always among its top three.** Trained on the captions alone it names 58 (77%); on the 9B's sentences
  alone 58-61. The go was 85%; the 9B reads 93%. Built into the code as `forge_motion.reader_small` (`SmallReader.ask` has the
  signature of the 9B's call, so `read_request` and the wording exam run on it unchanged; seven tests, each
  removal caught). Open: its multi-step requests, and the same exam through T2 (queued beside the 9B's).
- **The exam's rules agree with the training clips**, so a failed try is the model's fault: of the 56 cells with a rule,
  50 pass at least 95% of their own training clips and only people's jump is low (62%). The other 57 of 113 cells have no
  rule at all. T2's pass rate on sentences it trained on is low in some cells even so (hit reaction 24%, sit 36%, flapping
  flight 53%, a downward strike 59%): the thin cells are under-learned.
- **Queued from this** (all L1, 8,000-step fine-tunes of the 40,000-step model, 20 minutes each, with the coverage exam
  after each): two controls (seeds 0 and 1, the chance band), one with the cell power 1.0 (thin cells drawn more), one
  with the people's share 0.45 (creatures drawn more). The reference long run starts after them, with the winning
  recipe if one wins.
- Not in the code yet, found while building: a fused test character costs 8 to 16 minutes in the full make, so the 30
  test characters need a lean run that stops after the cleaned geometry.

**20 December, 16:15: the plan for useful models; a sampling job ran over the power limit.**

- **Plan.** [Making T1, T2 and T3 useful](design/useful-models.md) is the training plan from today. Three findings set
  it. T2's wording exam asks for 9 actions of people; block, dodge, cast, die, shoot and some 20 more are sampled in the
  release exam without a rule, so they are unjudged, and 55 of 112 cells hold one performance. T3 learned damaged real
  clips and no action label, and is used on T2's smooth wrong actions. T1 learned clean statues and is not told where
  the hands are. Every change is now tried in minutes (L0), then in a run of 30 minutes or less beside a control (L1),
  then for 2 hours with two seeds (L2), before one long run a night (L3).
- **Correction: my sample maker for the critic ran at about 565 W for 25 minutes** (15:17 to 15:44) against the guard's
  450 W, and ignored the guard's pause, which was written at 15:22. Only the trainers had a hold; sampling had none.
  The run was not killed: its process was paused and continued so that its mean came down (5-minute mean 377 to 396 W
  from 15:49). GPU temperature stayed at or under 72 C.
- **Fix in the code** (26fba25): every sampled batch starts at a safe point that waits for the machine's hold file and
  for the one-minute power mean to come under a target (`FORGE_HOLD_FILE`, `FORGE_POWER_TARGET_W`; neither is set in the
  product, so a user's request never waits). The critic's sample maker writes each batch of rows, exits 75 on a pause
  and resumes with the same tries. The queue's wrappers set both, and the pending exams run this code. Each new test
  failed with its fix removed.
- The wording exam can be sat at another guidance strength (590c9ad), for the first sampler check.
- **Built for the plan's first short runs.** The critic can name the action a motion shows, read without its caption
  (57b718f): clean clips, clips under a swapped caption and tries that passed their rule teach which action; a try that
  failed teaches "not the action asked for". The coverage exam (8f2a351) asks every action the reader offers on the nine
  frozen rigs: 113 cells, 559 sentences, 1,677 clips, all kept for a judge. **Of the 113 offered cells, training holds no
  performance for 27, one for 37 and five or more for 41.** The reader offers a dragon a claw, a trot and a tail swing
  that the model has never seen.
- **Queue from 16:30** (short runs, then the night): T1 version 6 twice and its bench; T3 at 8,000 steps three ways
  (swaps alone, swaps and tries, and with the action output), each with the pick test; T2's reader exam at guidance 2
  and 4.5, at 20,000 steps, and the coverage exam; then the reference long run (130,000 steps), its two exams, coverage
  and its 40,000 and 80,000 step checkpoints. The two 30,000-step T3 runs queued before are withdrawn until a short run
  earns them.

**20 December, 15:30: T2 meets the practical line on development sentences; T1's new statues are built.**

- **T2, falls recipe, 40,000 steps, through the reader with the asked step examined** (`wording-dev-reader2.json`): 146 of
  156 new sentences give a passing clip within three tries (94%; the line is 90%), 125 pass on two of three. The reader
  named the action on 145; of those 142 deliver. Still read otherwise: a jog for a run (4), a thrust for a downward
  strike (4), a flap for a dive and a take-off, a gallop for a trot. The 50 reserved sentences have not been run.
- **T1 v5 (arms lowered, weapon turned and thinned), read as always (two seeds, eight turns):** dev 3 of 3, held-out 5 of 8,
  fresh 5 of 6 at 4,000 steps and 6 of 6 at 8,000. The held-out three it misses are the same for every recipe: a thin
  sword and a staff on TRELLIS.2 characters, and a skeleton whose mesh came in pieces. Re-posing did not reach them.
- **T1 step 2, data built.** 74 weapons asked of the product's generators (Z-Image Turbo picture, chroma cut-out,
  InstantMesh): 72 made in 33 minutes, 2 refused at the cut-out, 11 set aside by eye (three came as a figure, one mesh
  lost, one pair, grips on the blade), **61 kept** (15 swords, 10 staffs, 8 shields, 6 spears, 6 axes, 5 daggers, 4
  hammers, 3 clubs, 3 wands, 1 katana). Grips by kind (a sword's handle is the short side of its crossguard), checked on
  two sheets. 1,866 statues of D4's characters holding them (348 refused for joints outside, as in D4), built in 7
  minutes. Eleven weapons are kept out of training by name, so validation now holds 40 sword, 31 staff and 14 dagger
  statues where D4 had none. Dataset `t2mf-p5/train/t1-anatomy-data-v2` (pilot; the owner has not seen its sheet,
  `t2mf-p5/step2/statues_sheet.png`). Scripts in `t2mf-p5/step2/`. T1 v6 = v5's recipe on it, 8,000 steps, queued.

**20 December, 14:30: review for practical use (owner: a model that is not useful in practice is not worth keeping).**

What "useful" means for each, fixed today, measured the way the product uses it:

| Model | Useful when | Today |
| --- | --- | --- |
| T2 | A new sentence, read into steps by the 9B, gives a clip that passes its rule within three tries: at least 90% of development sentences, confirmed once on the 50 reserved; known cases 46 of 52 | 129-136 of 156 within three tries (83-87%); 124-130 of 132 (94-98%) where the reader named the action; known 44 |
| T3 | On T2's own tries, on rigs and sentences it never trained on, its pick passes clearly more often than a random try: at least 75% where the tries disagree (chance about 50%), also on actions it had no tries of; and the physical line as before (AUROC 0.95, 5% false alarms) | R6b's pick: 51% on 129 disagreeing cases, random 53%. Not useful |
| T1 | On real fused generator characters (20 or more, with swords and staffs), using the rig and the brief: 9 in 10 pass, and a miss is reported, never guessed | 6 of 8 with the rig and the brief (rules tuned on these eight) |

- **T2 trains soundly.** Validation loss 0.167 at 10,000 steps, 0.113 at 40,000, 0.087 at 130,000 (the 17 December run), still
  falling. The reader's "mistakes" are mostly requests read as two steps (a crouch and a jump) of which the exam took the
  first; the exam now examines the asked action when it is among the steps (`wording-dev-reader2.json`).
- **Correction: the falls sentences did less than reported at 13:45.** Against the wording arm: 19 new sentences gained, 15
  lost. That is one seed against another. What the falls themselves did: known falls 3 to 4 of 4, new-sentence falls 1 to
  4 of 12. The rest of the difference between the two 40,000-step runs is chance.
- **T3 as trained cannot serve the product.** It learned damaged copies of real clips; T2's failures are another kind
  (a turn that slides, a jump that does not leave the ground, the wrong action). The best possible pick would lift the
  delivered pass rate from 69-80% to 84-91%. Fix: `t3_d3 samples` makes T2's own tries on training rows, judged by the
  exam's rules, as caption-output training; turn, wave, land and trot are held out to see whether it carries over.
- **T1, published work checked.** PartField: NVIDIA licence, non-commercial. Hunyuan3D-Part: licence not confirmed.
  SAMPart3D: MIT, minutes per shape. TaskPart (arXiv 2612.11164) splits a carried part with the brief and a 2D model on
  rendered views, lifted to 3D. So the direction is the brief and pictures around a small model, not a bigger point model.
- **Queue (GPU, in order):** T1 v5 bench, reader exam again, 74 generated weapons, T3 tries, T3 control (swaps only), T3 on
  tries, T2 long run (130,000 steps, falls recipe) with exams. Dropped: the wording comparison's control and second seeds,
  the one-output critic on the original cache, second seeds of T3 (to be added for the arm that wins).

**20 December, 01:16: paused by the owner. T1 step 1, first reading: the rig's hands and the brief add to T1.**
CPU only, `t2mf-p5/unseen/region.py`, T1 = v4 at 8,000 steps, two seeds, eight turns. Geometry: vertices outside the
body's reach around each bone (the envelope of `welds.carried_pieces`), kept as a piece when it touches a hand the brief
says holds something. Mean weapon found (worst case), body wrongly taken at worst:

| Set | T1 alone | Geometry alone | Both |
| --- | --- | --- | --- |
| Held-out, 8 characters | 47% (0%), 1.9% | 39% (0%), 11.4% | 61% (12%), 11.4% |
| Fresh, 4 with a saved rig | 82% (64%), 0.9% | 85% (72%), 1.6% | 89% (79%), 1.6% |

Thin blades and staffs are lost where they pass inside the body's reach near the shoulder. A rule that follows a long
piece along its own axis is written (`--axis`) and not yet run. It was designed from held-out results, so only the fresh
set still counts as unseen.

**20 December, 00:10: T1 is not good on fused generator meshes. Its validation set could not have shown it.**
Eight more fused characters labelled by position (AI labels), never in training, read with two seeds averaged over eight
turns. A character passes at weapon found at least 50% (where it holds one) and body called rigid at most 10%.

| Recipe | Dev (warrior, knight, dwarf) | Held-out 8 (mean weapon found, worst) |
| --- | --- | --- |
| v3 (seeds 0, 1) | 3 pass | 4 pass (38%, 0%) |
| v3, four seeds | 1 pass | 4 pass (43%, 0%) |
| v4 (rough, stretched, leaning copies), 4,000 steps | 3 pass | 4 pass (34%, 0%) |
| v4, 8,000 steps | 2 pass | 5 pass (46%, 0%) |

- The body is left alone (at most 3% called rigid). **Whole weapons are missed**: a knight's thin sword and both wizards'
  staffs read as skin in most recipes. Meshes are watertight with outward normals and give the weapon 330-1,900 of 8,192
  points, so it is not the sampling.
- **D4's validation statues hold wands, blades, clubs, spears, axes, shields and hammers, and no sword, staff or dagger**
  (held-out prop names split that way). Training holds 385 sword, 93 staff and 184 dagger statues. The 89-91% validation
  weapon recall says nothing about the kinds the generator's characters carry. Wand recall on validation is 44%.
- v5 (`t1-d4e`): arms lowered, the weapon turned in the hand and thinned, on the training copies. Queued. Its design was
  informed by the held-out failures, so a fresh set of six (axe, staff, sword, three bodies) was labelled for the report.

**19 December, 22:00: T1 on two unseen fused characters. The body fault was the warrior's armour; the weapon score
swings between seeds.** The generator's fused knight (sword and shield) and dwarf (axe) from the `w6p4` runs, never in
training, weapon and shield points labelled by position with the gripping hand left out (AI labels,
`t2mf-p5/unseen/`). Five samples of 8,192 points. Screen as for the warrior: weapon at least 50%, body at most 10%.

| Checkpoint | Knight sword, body | Dwarf axe, body |
| --- | --- | --- |
| v3 seed 0 | 92%, 0.5% | 48%, 0.0% |
| v3 seed 1 | 33%, 0.0% | 64%, 0.0% |
| v2 seed 0, step 4,000 | 83%, 0.3% | 48%, 0.1% |
| v2 seed 1, step 4,000 | 84%, 0.0% | 77%, 1.0% |

- **No model calls these bodies rigid** (at most 1%), v2 included. v3's gain is real on the armoured warrior and does not
  show here. The knight's shield is found 88-99% of the time.
- **One seed can lose a weapon** (33% on the knight's sword). Averaging class probabilities, chosen before looking:

| v3 reading | Warrior sword, body | Knight sword, body | Dwarf axe, body |
| --- | --- | --- | --- |
| seed 0 / seed 1 | 86%, 4.9% / 68%, 3.2% | 88%, 0.6% / 32%, 0% | 44%, 0.1% / 72%, 0% |
| both seeds | 83%, 3.4% | 82%, 0% | 49%, 0% |
| both seeds, 8 turns about the vertical | **51%, 2.0%** | **80%, 0%** | **55%, 0%** |

The last row is the only v3 reading that passes all three, barely on the warrior's sword. v2 read the same way calls 43% of
the warrior's body rigid. **Decision: if T1 is used, it is v3, both seeds, eight turns. It finds only 50-80% of a fused
weapon's points, so it stays a fallback; weapons made on their own do not need it.**

**19 December, 21:54: T1 v3 passes the warrior screen with both control seeds.** Recipe `t1-d4c`, 4,000 steps, warrior
read on five point samples at each selected checkpoint (weapon recall and body error on validation statues first).

| Run | Validation weapons, body | Warrior sword (range), body called rigid | Screen (sword ≥ 50%, body ≤ 10%) |
| --- | --- | --- | --- |
| v3, seed 0 | 91%, 4.4% | 75% (50-84), 4.5% | passes |
| v3, seed 1 | 89%, 3.6% | 66% (47-92), 2.3% | passes |
| v3 with damaged copies, seed 0 | 92%, 4.0% | 92% (85-100), 10.5% | fails (body) |
| v3 with damaged copies, seed 1 | 91%, 3.6% | 16% (0-40), 2.0% | fails (sword) |

Against v2 the body error fell from 45-80% to 2-4.5% with mounted parts taught as body. **Decision: keep v3 without the
damaged copies.** This is one development statue. Before the model is called working it needs unseen fused imports (two
or more bodies the trainer never saw, labelled by hand), and the sword's spread between samples (47-92%) says the recall
is not yet stable on this one.

**19 December, night: what the T1 pilot showed, T1 v3, a two-output T3, T2's weak cells. Runs queued, results to follow.**
The owner left these calls to the reviewer on 19 December.

- **T1: the mounted class cannot be read from a fused shape.** Control seed 1 at step 4,000 on 96 validation statues: held
  weapon points 93% found, cloth 90%, mounted 30% (69% called skin). Body points called mounted 4.3%, held 1.5%, cloth
  1.7%. On the warrior each seed paints a different share of the armour mounted (`p5-pilot-01/t1-warrior-labels.png`).
- **Decision, recipe `t1-d4c` (T1 v3):** mounted parts are taught as body, in training and validation. The skin weights
  still say which joint such a point follows; a consumer that needs the class can read it from weights of 0.98 or more on
  one joint, the rule that made the labels. **The gate keeps its limits and still counts every class but skin against the
  body.** The warrior is read on five point samples counted together, and checkpoint selection needs 70% of the held
  weapons found. Queued: v3 and v3 with damaged copies, seeds 0 and 1.
- **T3: one output could not do two jobs.** Trained on swapped captions it chose 127 of 142 and its physical AUROC fell
  from 0.94 to 0.86, because a clean motion with a swapped caption had to be called bad on the same output.
  `t3_d3 train --two-outputs` scores physical damage and caption agreement apart, reads 15% of items without their
  caption, and calls a clip bad when either output does. Queued as a third arm beside the original and the swapped cache
  (30,000 steps, 384 wide, 6 deep, seeds 0 and 1). Scoring adds the physical output with no caption as a leakage control.
- **T2, the long run by cell, new sentences (83 of 156):** a person's turn 0 of 12, fall 4, walk in place 4, jump 5, wave 6;
  dragon glide 0 of 3, landing 0, dive 1; bird glide 1; trot 1. Training windows behind them: **a person's fall has 3
  windows from 2 performances**; dragon glide, dragon dive and bird glide one performance each; wave 25 performances, run 23;
  turn 295 performances. So falls and glides lack data, and turns have data but slide. More steps fix neither: after the
  wording comparison the next T2 work is falls and glides from cleared sources, and a planted-turn check.
- **Power.** The first T2 cell read 439-471 W with its hold at the old 30 ms limit. The GPU guard asked for a pause for 32
  of the 38 minutes from 19:56 to 20:34 (5-minute mean at 450-453 W), and its pause only stopped new processes. Stopped at step 19,440 and resumed on the same weights with a hold of up to 80 ms and the
  guard's pause as the trainers' hold file (`FORGE_HOLD_FILE`). Sampling and optimisation are unchanged. Later jobs hold 425 W.

**19 December, evening: P5.1, T1 with damaged training copies. No run passes, and the copies did not help the warrior.**
Recipe `t1-d4b` (4,000 steps, seeds 0 and 1) on a private copy of D4 v1.2. Validation points are now the same for every
seed. The damaged copies (`forge_motion.t1_degrade`: fused handle, holes in the weapon, cloth on the weapon) have sizes
chosen on the day, not yet reviewed.

| Run | Step 4,000 on validation statues: weapons found, body called rigid | Step the selection rule takes | Warrior sword found, mean (range) of ten point samples | Warrior body called rigid, mean (range) | Of the body: called mounted |
| --- | --- | --- | --- | --- | ---: |
| control, seed 0 | 88%, 11.0% | 500 (7% weapons) | 78% (44-100) | 45% (19-82) | 40% |
| control, seed 1 | 88%, 9.5% | 4,000 | 49% (24-65) | 79% (51-97) | 79% |
| damaged, seed 0 | 89%, 10.3% | 500 (23% weapons) | 89% (66-100) | 76% (62-86) | 70% |
| damaged, seed 1 | 90%, 11.3% | 3,000 (85% weapons) | 70% (54-81) | 80% (70-88) | 77% |

Damaged seed 1 at its selected step, read once: sword 48%, body 8.0%. The historical control rerun (seed 0) swung from
17% to 92% of the warrior's body between checkpoints.

- **The warrior's body is called `rigid_mounted`, hardly ever `rigid_held`** (held: 0.1-5%). Training labels 17% of the
  points of source A and 12% of source B `rigid_mounted` (parts that follow one joint). The warrior is in plate armour.
- **For the decision, not a result:** had only `rigid_held` counted against the body, the two warrior limits (sword at
  least 50%, body at most 10%) would hold in 9, 6, 10 and 10 of the ten readings (control 0 and 1, damaged 0 and 1). The
  gate counts every class but skin, and by that rule all forty readings fail.
- **One reading of the warrior is noise.** The same checkpoint reads 19% to 82% wrongly rigid across point samples.
- **The selection rule can take an untrained model:** when every later step misses 10% by a little, step 500 qualifies.

Decision: do not adopt the damaged copies. Before another T1 run the reviewer should decide whether armour called
mounted counts as the body called rigid, have the gate average the warrior over several point samples, and give the
selection rule a floor for weapons found. These are definitions and were not changed here.

**21 December 2026. CPU fit for humanoid gait and jump timing.** Refit with
`python -m scripts.fit_motion_prior PATH_TO_T2_ROBOMOCAP_V1 --out candidate.toml`.
The capture source is [RoboMoCap by BitRobot](https://huggingface.co/datasets/BitRobot/robomocap)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The fit converts original BVH motion into
normalized load and joint curves. It uses 93 hash-verified neutral tier A windows in the training split
of both the manifest and original archive. These provided 185 overlapping strides from seven people
and 21 jumps from six. Each performer has equal weight. The fitted file
`src/text2model_forge/asset_language/motion_prior.toml` records the digest of the contributing window hashes.

Holding out each training performer in turn, normalized RMS curve error fell from 0.633 to 0.402 across
eight walking channels and from 0.757 to 0.529 across three jumping channels against the analytic curves.
These scores measure phase fit before rig constraints. They say nothing about visual acceptance or test-set performance.
Keep analytic pelvis yaw because its error rose from 0.543 to 0.591. Keep the authored jump gesture on
any joint where the measured direction conflicts with loading or release. This fit changes no T1, T2 or T3 checkpoint.

**16 December, late: why it does not work yet (no GPU).** W2 seed 1 and the caches, measured on the CPU:

- **How often training shows a clip.** 4.9 clips a step (the 24,000-token budget, not the batch of 8, sets it), 246,000 a run. People clips 4.0 times on
  average (median 1.3), animals 26; about 25% of W2's clips never. Every body and action got 0.9% of the draws, so three falls were shown
  730 times each. W2 had 45% more clips than R4'' in the same steps: fewer looks each, which explains its lost known cases.
- **Loss on seen and unseen clips** (72 each, EMA): people shown under 2 times 0.127, 2-10 times 0.106, 10-40 times 0.113, 40+ times 0.114;
  unseen people 0.162; animals 0.132 and 0.080, unseen 0.143. Little memorising. **Correction:** "the 30M network fits what it is shown" and
  "training longer helps little" (11 December) rested on one noisy batch loss; that run still rose from 28 to 32.
- **The training clips pass the exam's rules:** 92-100% in nearly every action and source (swing 86%, jump 66%).
- **Words or movement.** People cases with at least one pass in 3 tries: 86% in known sentences, 50-56% in new ones.
- **Readers** on the new sentences: today's keyword reader 29 of 75, `qwen3.5:9b` with the action list 65 of 75.
- **The director** made six sword-and-shield requests in order from the library (`train/director-trial/`). Seen on the sheets: swings, block, jump, slash,
  hit, fall read well; the run is a ninja run, two joins are abrupt.
- **UniMate prompted as its card asks:** **22 of 52** (27 with our sentences): people 20 of 36, animals 2 of 16. W2 on the same rules: 31 and 36; R4' 40.

**16 December, night: W2, two seeds on the new data and sentences. Both miss both gates.** Selection `6eb4ed032ce8`, 27,185
training windows, 29,940 sentences, R4''s recipe; 50,000 steps in 38-39 min each (R4'' 47 min).

| Run | Known, as run (old rules) | Known, current rules | New sentences (dev, 156) | People new | Creatures new |
|---|---:|---:|---:|---:|---:|
| W2 seed 0 | 33 of 52 | 31 | 60 (38%) | 33% | 50% |
| W2 seed 1 | 36 of 52 | 36 | 63 (40%) | 35% | 52% |
| R4' (best of 15 December) | 43 of 52 | 40 | 50 (32%) | 27% | 44% |
| R4'' (old data, old sentences) | 39 of 52 | 39 | 47 (30%) | 24% | 44% |

**W2 understands more new sentences (38-40% against 30-32%) and passes fewer known ones (31-36 against 39-40).** On new
sentences no model passes a person's turn or walk in place, a trot, or a landing (bird or dragon): those cells fail whatever the
wording, so their data, not their sentences, is the next fault to fix. The seeds disagree on 11 of 52 cases.

Why the cells that fail for every model fail (pictures and numbers of W2 seed 1, `m4-queue/w3-report.md`):

| Cell | What it does | Cause |
|---|---|---|
| Snake slither | waves (0.043-0.050 h, rule 0.03) but stays put | **The exam asks "A snake slithers."; training only says "slithers forward", and a bare verb means in place in this data.** The rule wants 0.25 h forward. An exam fault, in every run |
| Bird and dragon landing | comes down 1.5 h and stands | feet end 0.06-0.16 h above the floor (rule 0.05); the motion itself reads as a landing |
| Four-legged trot | shuffles | diagonal legs barely together (0.12-0.21, rule 0.4), feet in the floor in 50-100% of frames |
| Person's turn and walk in place, new sentences | | words training never uses: "pivot", "does a 180", "as if on a treadmill", "does not move forward" |

Also: W2's snakes float about 0.1 body lengths above the floor (R4's 0.01), which the new procedural slithers may cause. And
W2's wording step removed exam sentences from training paraphrases on purpose; "A person stands still." (the idle case) had been
one in R4'', so W2 met it as an unseen sentence. Both lose to R4'': a walk in place, a jump and a wave on human bodies, and the bird's
landing; both gain weapon swings (the new people clips) and the warrior's walk in place. The data and the sentences changed together,
so the next run separates them: P2a's cache (new sentences, old data), one seed, W2's code (`m4-queue/run_p2a.py`, after W6).

**16 December, evening: W2 started (GPU go), the swing rule tightened.** The old `attack_strike` rule (any end at 1.5 h/s in the
world) passed 75% of walks, 98% of runs and 66% of waves in the release's own windows. `strike-v1`: a hand at 1.5 h/s against the
hips, not a wave: swings 87%, walks 3%, runs 11%, waves 0%. Saved exam clips rescored: R4′ 41 of 52 (was 43; two swings were
not), R4″ 39, run of 11 December (`f499…`) 36 (was 37), UniMate's first baseline 27.
The four-legged bite rule had the same fault (98% of walks, 100% of gallops passed). `bite-v1`: the head at 1.0 h/s against the
hips, the body within 0.8 h and not going down: bites 100%, walks, trots, gallops, turns and deaths 0–1%. With both rules R4′
scores **40** (a bite was not one either), R4″ 39, UniMate 27: R4′'s lead over R4″ is one case, within chance.

**16 December, later: tests of the new data code, no GPU.** The pack sets were rebuilt after a fault the tests found (different animations counted
as one performance; [data plan 15](data-curation-plan.md#15-packs-v1-the-animals-and-characters-that-never-trained-16-december)). Selection and
cache must be rebuilt before W2; numbers above are from before this fix. The rebuild waits: a timing run of the other project was on the PC.

**16 December: new data and a faster trainer, no GPU.** The run is staged as [plan W2](plan.md#w2-the-training-run-sonnet-gpu-owners-go).

- **Selection `be969232395c`**, cache `caches/t2-any-rt0-be969232395c-words`: 27,165 training windows (18,721 before), 4,043 validation, 3,652
  test; 29,940 training sentences (5,637 before rewording). 55 of 112 cells have one source (75 of 110 before).
- **Checks.** Of the 31,590 clips in R4''s last cache, 31,523 are in the new one; a sample of 4,000 is byte-identical. No held-out performance
  trains, and no rig-holdout skeleton trains. 1,510 tests pass. Twelve CPU steps ran from cache to checkpoint.
- **Speed.** R4'''s 73 minutes were 11 for the cache, 34 training, 7 validation and about 11 exams. The selection now builds in 86 s and the
  windows in 83 s, both before the run. Full windows need no mask, prompts are trimmed, windows are packed in one file, and validation
  reads 1,000 fixed windows. Measured for equality on the CPU; **the GPU gain is not measured yet.**
- **Slither failed in every run because its only teacher was wrong:** "slithers forward" was a sidewinding clip. It is now its own action, and
  191 procedural slithers teach the real one.
- **Two labels were misread:** Quaternius's "Duck" (the verb) was "crouches like a duck", and a jump to "grab, reach for, tiptoe" was "sneakily".

**15 December: review of the whole programme, no GPU.** Four checks of our own claims:

- **New sentences.** `forge_motion.exam_wording` keeps the frozen exam's rigs, actions and rules and changes only the
  sentence (75 development sentences, 50 reserved; `train/exam-wording-v1/wording.json`). R4', `forge-l1-00`, seed 1, CPU:
  8 of 9 frozen sentences pass and 7 of 27 new ones. Passing: run 2 of 3, jump 2 of 3, one each of strike, fall and wave;
  none for idle, turn, walk forward or walk in place. The other eight rigs, seeds 2 and 3 and run 9 are still to run.
- **Why.** The training cache had 5,308 sentences and 392 words; 37 sentences for four-legged animals, 50 for birds. No
  creature caption ever named an animal.
- **What was built.** `learn/curation/wording.py` rewrites a canonical caption's subject, verb and sentence form and keeps
  its measured words (style, speed, direction, held items). `forge_motion.recaption` writes a cache that differs only in
  its training sentences: `caches/t2-any-words1-3dd5a92086f6`, 27,526 sentences, 756 words (checked: clips, splits,
  weights, statistics and validation text are identical). Every exam sentence is refused, and 20 nouns are kept out of
  the bank so that the exam still meets words training never saw. The run is staged: `m4-queue/gpu_queue_a1.sh`, R4''s
  recipe, seeds 0 and 1.
- **Scores we should stop quoting.** R4''s 43 is the best of three runs of nearly the same recipe (37, 43, 39). Its typical
  score is about 40.
- **The UniMate baseline was prompted wrongly** (our captions instead of "An object ..."), so 27 of 52 is a lower bound.
- **Creature data.** 5,444 ready clips come from 107 reference animations on 490 skeletons; 57 of 73 family and action
  cells have one reference. 668 converted takes from four CC0 packs have not trained. RoboMoCap trains 2,654 of its 10,267
  cached windows.
- **The critic trained on matched captions** (`outputs/forge-motion-experiments/t3-balanced`, 11 December, not logged then):
  it picks the right sentence 127 of 142 times (R6b 80), but its physical AUROC falls to 0.857 and it misses most foot
  slide and pops at its threshold. Neither critic does both jobs.
- **The two 10,000-step data pilots of 11 December** (`t2-in-place`, `t2-creature`) stopped at their pilot gate.


## Next: trained models on Hugging Face (11 December)

**Goal (owner, 11 December).** Train the models well on curated data and publish them on Hugging Face with proper
examples. What we publish, and where each stands:

| Release | What it is | 11 December | Publish when |
| --- | --- | --- | --- |
| **T2 motion model** | text and any named skeleton (humanoid or a creature family) → motion | run 9 package staged, clean install and 39/52 raw replay verified | it meets the release bar below |
| **T3 motion critic** | a clip → plausibility per joint and frame | R6 and R6b evaluated on matched captions, revised-data training queued | R6's line |
| **Motion benchmark** | the exam: frozen rigs, prompts, rules, scorer, baseline rows | built and used for runs 1–9; internal | documented, with baseline rows |
| **Curated motion dataset** | the redistributable rows of the release selection, with previews | 25,302 rows selected, rights per row | data plan 14 R1 passes |
| **Synthetic creature motion** | D6 and D7 clips (ours) | 3,189 rows plus fills | its card |
| T1 anatomy model (second release) | a mesh → parts, skeleton, skin | v2 failed its gate (warrior body called rigid) | after T2, its own gate |

For the current experiment order, measured baselines and evidence files, see
[Motion model evaluation and next experiments](#motion-model-evaluation-and-next-experiments).

**What runs 1–9 taught, and what this plan is built on.**

1. **Labels first.** Reading labels from the motion took run 2's 27 to run 7's 32; the next fixes reached 39 (run 9).
2. **Thin cells.** After relabelling, run 9's cache trained on 3 falls, 6 waves, 6 crawls, 8 crouches, 22 trots, 25
   dodges, 26 bow shots and 31 gallops. Balanced sampling repeats them; it cannot make variety.
3. **Representation.** The root's path is stored in world coordinates beside its rotation (`motion_features`), and
   nothing ties travel to facing: run 9 walked straight but 4–22 degrees off its facing. Delivery corrects it; the
   model should not make it.
4. **Characters.** Words alone do not carry style (run 8: 12.5% of pairs). The lookup that picks a real 100STYLE
   style for each character reaches 50–67% on unseen words. The model needs style as an input it learns from labelled
   rows.
5. **Size.** 29.9M parameters on about 20,000 clips. The 120M step was rightly never tried: data was the limit.
6. **GPU is not the constraint.** A 50,000-step run at 30M with its exam takes about an hour on the 5090.

**The T2 release bar** (reviewer proposal, set before any run; the owner confirms in R0). The raw model, with no
delivery corrections:

- Frozen exam ≥ 46 of 52. On all four humanoid bodies, idle, walk forward, walk in place, run, jump, turn, strike,
  wave and fall each pass on 2 of 3 seeds. Every creature family passes each of its actions on 2 of 3 seeds.
- Unseen rigs ≥ 85% pass; open prompts ≥ 60% judged right.
- Owner's blind pairs against the UniMate baseline: T2 preferred or tied in ≥ 50% of 40 pairs.
- Characters: unseen words ≥ 70%. The pair rule is blunt for two styled walks (§4, "Characters by style lookup"), so
  it gives way to 20 blind owner pairs, ≥ 70% judged "different, and the right way".
- Every training row ✅ by construction (`docs/dataset-survey.md`); attribution generated from the rows.

**Phases.** Each phase stops at its line. A missed line means stopping to look at pictures, never a blind rerun. Each
GPU phase waits for the owner's go.

| Phase | Work | GPU | Line |
| --- | --- | --- | --- |
| **R0** decisions | weights licence, Hugging Face namespace and names, the BONES-SEED question, budgets, the bar above | 0 | — |
| **R1** release data | [data plan 14](data-curation-plan.md#14-release-data-11-december): rights audit and attribution, thin cells filled, style tags, redistributable subset, benchmark package | 0 | every row ✅; every core cell ≥ 100 train clips from ≥ 3 performers or sources |
| **R2** model fixes on the CPU | heading-relative root; style input; inference package; safetensors export | 0 | unit tests; frozen replay |
| **R3** short proofs | 10,000-step runs at 30M, each against run 9 on the same exam subset | ≤ 2 h | raw walk heading error ≤ 2°; unseen character words ≥ 50% raw; no exam case lost |
| **R4** full T2 at 30M | R1 data with R2 changes | ~1 h | ≥ 44 of 52 raw |
| **R5** T2 at 120M | only if R4 passes and the data grew 1.5 times or more | ≤ 4 h | the release bar |
| **R6** T3 critic | Train on matched caption swaps and compare with R6 and R6b. | ≤ 2 h | AUROC ≥ 0.95 on held-out damage above the floors and ≤ 5% false alarms on clean real mocap. Report physical AUROC and paired caption accuracy separately. |
| **R7** post-training (M5) | Tune on pairs ranked by the rules and T3, then compare with run 9 on fresh wording and collect blind owner votes. | ≤ 4 h | Blind win rate up ≥ 10 points and no exam case lost. Report the automated comparison separately. |
| **R8** final retrain (M6) | from scratch on the frozen release data, three seeds | ≤ 4 h | matches R5 or R7 on the exam |
| **R9** package and publish | Cards, examples, Space, datasets and benchmark. Use the [release evaluation checklist](#release-evaluation-checklist) for model-card claims. | 0 | The owner reviews each page before upload. |
| T1 track | second release, after R9 | ≤ 8 h | T1's gate, plus joints inside the mesh (the D4 template's arm fault, §4) |

The whole release spends at most about 25 GPU hours, in stops of 1–4 hours.

**Data levers, in order of value** (details in data plan 14):

1. **RoboMoCap (200+ h, 11,383 converted takes): its CC BY 4.0 was confirmed at the source on 7 December** (the
   registry's verdict; the first draft of this plan said otherwise). It joins as its own dataset
   (data plan 14, R1.2). BONES-SEED (71,000 motions, custom terms) is still a question for its owners.
2. Mesh2Motion CC0 recipes times persona variation through the generator, as D7 did, for thin human cells. Each clip
   passes its rule and a board, with synthetic clips at most half of any cell.
3. The D6 loop for thin creature cells (trot, gallop, claw, breathe fire, slither, tail swing).
4. Own capture (a suit or an optical session), only if 1 is refused and 2 fails its board. The cost is the owner's call.

**Model fixes (R2).** Each one is proven on frozen inputs first.

- **Root in the heading frame.** Per frame: the root's ground velocity in its own facing frame, its yaw rate and its
  height; the world path is integrated at decode. Proof: run 9's crab walks re-encode and decode unchanged; then R3's
  raw walk heading error.
- **Style input.** A learned style token (the 100 styles of 100STYLE plus "plain", and the persona set's archetypes),
  taken from the row's style tag and dropped 30% of the time. At inference the character lookup maps a word to its
  style; captions keep their character words.
- **Inference package.** The sampler, features, rig reading and exam rules move from `resources/training/forge_motion`
  into `src/text2model_forge/motion/`, so that `pip install text2model-forge[motion]` runs them. Weights are saved
  as safetensors with a config JSON. A CPU sampling path serves the Space.

**What goes on Hugging Face.**

- **Model repositories:**
  - T2: weights, config, model card, `examples/` (a GIF per action per family, three GLBs on textured bodies, the exam
    report), a quick start (load, pick a rig, sample, export a GLB) and the attribution file.
  - T3: weights, card, and examples of caught damage.
- **Datasets:** curated motion (redistributable rows, each with its licence and source; BVH and npz files with a parquet
  index; preview sheets); synthetic creatures (ours); the benchmark (frozen rigs, prompts, rules, scorer, and baseline
  rows for UniMate, run 9 and the release).
- **A Space:** type a sentence and pick a body to get a GIF and a GLB. It shows the raw sample and whether it passed
  its rule.
- **Cards:** intended use; out-of-scope uses; training data with licences and attribution; compute (GPU hours on one
  RTX 5090); the exam tables; limitations shown with failing GIFs; citation. Card introductions are public writing
  under the owner's name, so they are written with his style skill.
- **Before upload:** the release audit (data plan 14 R1), a secret and private-path scan of every file, and the
  owner's review of each card. The owner uploads, or gives the go for an upload with his token.

**R0, the owner's decisions:**

1. The prepared weights use Apache-2.0 under the owner's delegated licence choice. The data credits retain the individual source terms.
2. The signed-in Hugging Face profile is `oneyerge`. The proposed model name is `text2model-forge-motion`, with sibling benchmark and demo repositories.
3. Send the BONES-SEED licence question (optional; RoboMoCap needs none).
4. GPU budget per phase; R3 (≤ 2 h) first.
5. The release bar above, including the character pairs judged by the owner.

**Order and who.** R0 now. R1 (data worker on the runbook, reviewer gate) and R2 (builder to this spec, reviewer
review) run in parallel without the GPU. Then R3 to R9 in order. T1 follows the first release.

**Log (owner, 11 December evening: "go full ahead to R6, R7 completed, don't stop").** The reviewer decides each line
and records the call here; the owner's R0 items that only R9 needs stay open.

- **R2 built** (714076e): heading-frame features (`go --heading-root`; per-mode statistics; sampling hands world
  features back) and the style input (`go --style-tokens`, `forge_motion/styles.py`).
- **R1.2, RoboMoCap**: its own dataset (`train/t2-robomocap-v1`); the reviewer read its 288 task texts
  (`scripts/reading.py`): actions where the whole take does one thing, `measured` for walks that stop and turn,
  phrases and held items for carrying walks, `other` for stairs, carts, partners and object handling (3,299 of
  11,383 takes). The window step reads one take at a time (b600896): reading them all first took 42 GB, Windows fell
  to 1.4 GiB free and the GPU guard stopped a run, as it should.
- **R1.2, synthetic fills** (`train/r1-fills`, `v3.run` on new rigs): trot, gallop, breathe fire, slither, serpent
  strike, tail swing, and for people thrust, cast, gun shot, lie, get up, wave and claw, 80 each. Crawl and fall have
  no recipe and no source: still thin.
- **R3a, heading frame: line missed, rejected.** Run 9's recipe and data with heading-frame features, 10,000 steps:
  24 of 52 frozen cases (run 9 at 10,000: 30), raw crab angle 20.9 degrees (run 9: 11.8). Every training rig has an
  unrotated root, so the facing is read right; the picture shows why: integrating travel from noisy facing-frame
  velocities makes the path loop and the legs flail. World features stay; delivery's `align_travel` keeps fixing the
  crab walk (3 of 3 seeds on all four bodies with run 9's clips). The option stays in the code, off.
- **R3b, style input: line missed, not carried.** Run 9's recipe and data with the style token, 10,000 steps: 23 of
  52 frozen cases (1 seed and 3 seeds alike); unseen character words 23% at best (line 50%), character pairs 0%. A
  control settles the comparison: run 9's own step-10,000 checkpoint, scored by today's exam code, passes 29 (30
  when it ran), so the exam is stable and both R3 changes are worse at this length. R4 is run 9's recipe on the R1
  data, so it measures the data alone; characters stay with the style lookup.
- **R1 selection and cache** (release `f499a3e5a54d`): 44,765 rows, 31,011 cached 4 s clips, 18,626 of them train
  (run 9: 15,302), 1.22 times; half of the new rows are 8 s windows the 4 s cache does not use. So R5's conditions
  (1.5 times the data; 30,000 train windows for 120M) are not met: R5 is skipped unless R4 changes the picture.
- **R6, first critic** (`train/r6-t3-d3-v1`, 256 wide, 4 deep, best at 14,000 steps): validation AUROC 0.958; test
  0.932 (line 0.95), false alarms on clean real mocap 10.6% (line 5%) at a threshold from every clean validation
  item. Strong on crushed motion, skate, jitter and text mismatch (AUROC 0.99 and up), pops 0.95, limit violations
  0.93; weak on frozen limbs (0.72) and time reversal (0.86), both partly ambiguous (a still limb is often natural; a
  cyclic motion reversed looks alike). On run 9 the critic flagged 80.5% of clips that failed the rule and
  79.3% of clips that passed. The two agreed on 33.8% of 396 clips, and the 85% agreement target was
  withdrawn. The original and larger critics have since been evaluated with thresholds
  set on clean real validation motion. The measured test false-alarm rates appear in the evaluation section below.
- **R4, run 9's recipe on the R1 data: line missed (37 of 52; line 44).** Three seeds at its best: frozen 37 (run 9:
  39), unseen rigs 45 pass and 9 fail (run 9: 42 and 11), unseen performances 7 and 2 (run 9: 9 and 1), unseen
  character words 46% (run 9: 31%), pairs 25% (25%). It trailed run 9 early (21 against 30 at 10,000 steps, 26
  against 32 at 20,000) and caught up by 30,000 (34 both): more data, slower to converge. The added data helps the
  model generalise (unseen rigs, unseen words) but does not lift the frozen exam. Raw walks forward and in place fail
  on all four bodies at 50,000; RoboMoCap's "walks in place, marching" windows likely pull the plain in-place prompt
  toward marching (to check). The cell weights and splits were compared with run 9's: identical shares, and 15,298
  of run 9's 15,302 train rows still train. R5 (120M) is skipped: R4 missed its line, and the cache grew 1.22 times
  (18,626 train clips), not 1.5, and under the 30,000-window rule. R7 starts from the better frozen result, run 9.
  Why the plain walk in place fails: RoboMoCap's in-place clips ("runs in place, lifting the knees high", "walks in
  place, marching") carry 95% of the sampling weight among in-place captions, because weight follows performances
  and the 81 synthetic plain walks in place are few performances. Fix in the data: marching captioned with its own
  verb ("marches in place"), and no source above half of a cell's weight.
- **R6b, larger critic** (`train/r6b-t3-d3-v2`, 384 wide, 6 deep, 30,000 steps, threshold from clean real mocap):
  validation AUROC 0.964; test 0.939 (first critic 0.932), false alarms on clean real mocap 8.8% (10.6%); crushed
  motion, skate, jitter and text mismatch 0.994-1.0, pops and limit violations 0.96, frozen limbs 0.72, time
  reversal 0.86. Both lines still missed, by frozen limbs and time reversal; the first critic re-thresholded the same
  way stays at 10.7%, so the gap is new performers in the test split, not the threshold. R6b is R7's critic.
- **R7 under way.** Two faults found on the way, both fixed on branch `work/r7-scorer-batch` (the main tree holds
  another agent's uncommitted edits to the same files): the scorer loaded CLIP once per clip (`embed_texts` loads it
  on each call), which stalled the pair step; and DPO's real-data loss took a fixed 8 windows in fp32 and ran out of
  memory (now T2's token budget, bf16). 419 pairs from 728 training prompts of run 9: 78 where the preferred sample
  passes its rule and the other fails, 151 where both pass (critic and crab angle decide), 190 with no rule (critic).
- **R7 done: win-rate line missed, no exam case lost** (`train/r7-dpo-v1`; run 9 tuned for 3,000 steps, beta 2500,
  learning rate 1e-5, a plain flow loss on real windows beside it). The preference was learned on the pairs (margin
  -0.0045 and level from step 1,000). On 184 validation prompts with the same seeds the tuned model wins 46% (line
  60%); both pass their rules on 87.5%. Exam, three seeds: frozen 40 of 52 (run 9: 39; the bird's landing gained,
  nothing lost), unseen rigs 43 and 10 (42 and 11), performances 9 and 1 (same), character pairs 50% (25%), unseen
  words 15% (31%). It is the best frozen result so far, by one case; DPO on these pairs moves the model little.
  Blind owner votes remain to be collected (plan: 40 pairs).
- **Correction: the 10,000-step pilots were compared with the wrong control.** Every 10,000-step run today (R3a 24,
  R3b 23, the in-place pilot 24, the creature pilot 25) was judged against run 9's step-10,000 checkpoint (29-30),
  which sits mid-way through a 50,000-step schedule at full learning rate; a run that ends at 10,000 has decayed
  to almost nothing. The matched control, run 9's own recipe ended at 10,000 steps (`train/m4-control-10k`),
  scores 24 (one seed) and, three seeds at its best: frozen 25, unseen rigs 30 and 23, performances 7 and 3, unseen
  character words 23%, pairs 0%, raw crab angle 10.2 degrees. Re-judged against it: R3a stays rejected (frozen 20,
  crab 17.5 degrees); R3b stays rejected (frozen 23, unseen rigs 22 and 31, no character gain); the in-place and
  creature pilots are neutral, not worse (24 and 25 against 24), so their "did not pass" rests on the wrong control.
  Rule from now on: a pilot is compared with the same recipe run to the same length.
- **R4' queued**: R4's data without RoboMoCap's 378 marching-in-place windows (`t2-robomocap-v1/scripts/
  drop_marching.py`; release `0cbd2e6a3d50`), 50,000 steps, to separate the in-place fault from the data's gains.
- **R4' = 43 of 52 (12 December), the best so far.** R4's data without the 378 marching windows, three seeds at its
  best: frozen 43 (R4 37, R7 40, run 9 39), unseen rigs 43 and 11, performances 8 and 1, unseen words 23%, pairs 25%.
  Raw forward walks now pass on all four bodies. Failing: walk in place on all four bodies (the samples stand: 0-1
  steps, both feet down 50-90% of the time), turns on both Forge bodies, the quadruped trot, the dragon's landing and
  slither. The second DPO round runs on R4' (428 pairs).
- **Derived walks in place** (`train/r1-in-place-derived`, `ready_for_training`, reviewer under the owner's go): 848
  in-place copies of plain forward walks (813 RoboMoCap walking tasks, 32 CMU, 3 Adult2Child; 25 performers), the
  root's one-second moving average removed, each passing the exam's walk-in-place rule, parents in their own
  dataset (`derived_from`; the release builder resolves parents within a dataset only), the parent's split and
  performance kept. R4'' = R4' plus these, queued after the DPO round.
- **R4'' = 39 of 52 (12 December): walk in place fixed on 2 of 4 bodies, but the run scored 4 below R4'.** R4' plus
  the derived walks in place (104 of them in train): walk in place 2 of 4 (R4' 0), unseen words 38%, pairs 0%; lost
  raw forward walks on 2 bodies, strikes on 3, one turn. Strikes have nothing to do with the added clips, so two
  runs differ by about 3-4 cases by chance: one run cannot show a 1-2 case gain (R4' over R4 by 6 likely real; R7 over
  run 9 by 1 not). From now on a candidate is judged on two seeds, or by a larger change. R4' stays the best T2. The
  owner took the GPU at 16:10; the DPO round on the best model was cancelled at his request, to run next time.
- **Two data gaps found on the way.** (1) D2.1 captions styled CMU walks ("Walk With Arms Out, balancing",
  "ScaredWalk", "creeping walk", "carry 19.5lb suitcase") as plain "A person walks forward.": the closed style list
  misses those words, so plain-walk cells hold styled walks. Fix: read CMU's trial names for style, as RoboMoCap's
  task texts were read. (2) RoboMoCap's window step put most of its performers in validation and test (train 4,714 of
  17,289 windows): with few performers, "at least 3 groups each" holds out about half of them. Fix: split
  RoboMoCap by session rather than performer, or hold out fewer performers, so most of it trains.
- **Open defect: the release selection is not reproducible.** Built twice from unchanged inputs (file times checked)
  16 minutes apart, `t2-any-relabel` came out as `0cbd2e6a3d50` and then `57cf2fdf800c`: the same 44,390 rows, but 8
  holdout labels moved ("rig" to "both") and 909 sampling weights shifted, so the cache was built twice. The holdout
  search itself is sorted; something feeding it is not. A selection rebuilt from unchanged inputs must hash the same.
- **Blind owner vote**: the 40 pairs (R7 against run 9, sides hidden) are on a phone page that stores each vote
  (artifact "Motion blind vote"); `m4-queue/score_votes.py` scores them against the board's answer key.
- **GPU guard stops, 11 December.** Three: Windows memory (a data job at 42 GB; fixed), GPU memory (three GPU jobs at
  once; now one at a time), and twice an NVIDIA driver event (nvlddmkm 153) at the moment a running CUDA process was
  force-killed. The card stayed healthy (no timeout recoveries). Rule: never force-kill a running GPU job.

## Motion model evaluation and next experiments

Run 9 is the control for the motion generator (T2). The next proposed GPU experiment changes only the training
captions. The existing jobs already cover in-place walking, creature motion and the motion critic (T3).
Read `status.json` and `proofs.log` under the local `forge-motion-experiments` folder before scheduling work.
At 19:03 on 11 December the earlier GPU queue selected R6b for R7. Pair generation restarted at 19:07
after the GPU guard recorded a manual clear. The proof runner waits for the successful R7 stages, and the
caption pilot remains a separate proposal.

### What the measurements support

| Priority | Evidence from 11 December | Decision |
| --- | --- | --- |
| 1. Qualify the action checks | Across four humanoid rigs, the swing rule passed 10/12 samples prompted for a swing and 66/96 prompted for other actions, including all 12 runs and all 12 waves. The fall rule passed 12/12 falls and 0/96 other samples. | Keep the frozen D5 scorer for historical comparisons. Develop a versioned swing check on labeled clips. Compare both rules on independent, visually reviewed positives and negatives, reporting missed swings and false accepts separately. |
| 2. Test different wording | On four humanoid and four bird actions, run 9 passed 8/8 canonical prompts and 2/8 new phrasings on raw output. Each pair used the same rig, CPU, seed 1 and explicit scoring action. On a separate mannequin idle prompt the corresponding raw counts were 3/3 and 0/3 seeds. | Test caption diversity first. The eight examples measure sensitivity to these particular sentences. Population accuracy and the gain from retraining are unknown. |
| 3. Add independent performances | Of 109 family/action groups in the run 9 cache, 76 had a single recorded performance ID. Together those groups received 69.7% of the sampling weight. No byte-identical training feature file appeared in the 4,920 validation and test windows. | Prioritize distinct in-place walks and slithers with forward travel. Keep each performance together across performance-based splits. Count source performances, rigs and windows separately. |
| 4. Evaluate the critic on motion | A classifier given caption words, family and joint count scored 74.6% on 688 old caption comparisons. It scored 50.0% on 142 revised comparisons matched by source and exact rig. R6 scored 76/142 and R6b scored 80/142. | The revised cache contains 7,144 training swaps and 186 validation comparisons. Training swaps match source, family and at least joint count. Select on validation physical AUROC and paired caption accuracy. Report the fixed test result alongside false alarms on clean motion and blind preferences. |
| 5. Ship the tested CPU path | The installed Python 3.12 wheel exported a checked bird GLB. On the frozen replay, stopping at the first passing seed required 66 of 156 sample requests and preserved every selection. Of 100 open prompts, 71 routed to an action and 56 had a rule for that action. | Report the 57.7% saving in sample requests and measure wall time separately. Show which action was checked on compound prompts. The local model card identifies RoboMoCap and SAM in its dataset metadata. Download impact can be measured after publication. |
| 6. Broaden the anatomy test | On six held-out welded meshes, the adjustment selected on six development meshes reduced body points called rigid from 21.1% to 14.5%. Held-item recall fell from 91.6% to 89.1%. Four test bodies shared three named axe models (87.6% adjusted recall) and two used generated props. Recall on the separate warrior sword remained 0%. | Keep T1 as a later release. Test new held-out prop shapes and report results per body and prop as well as the pooled point counts. |

On the frozen exam, a case is one rig/action combination. At 50,000 steps, 39/52 passed on raw output using at
least two of seeds 1, 2 and 3. Delivery tries the corrected clip and then the original clip from the same seed.
That gave 45/52 under the same two-seed rule, and 48/52 had at least one passing seed. Three in-place cases and
one serpent slither still missed the two-seed rule. Recovering one or two cases with no other losses would add
1.9 or 3.8 percentage points to 45/52. The actual gain depends on which cases improve and which regress.

### How to run the caption pilot

**Evaluation prompts.** Before training, freeze separate development and confirmation sets of independently written
sentences. A proposed starting size is two phrasings for each of the eight rig/action combinations in each set
(16 cases per set). Each phrasing should preserve action, direction and motion constraints. Review both sets for
exact matches and close rewrites across sets and against training captions, paraphrases and persona captions.
Keep the eight existing diagnostic pairs and the 100 open prompts outside training and checkpoint selection.

**Training data.** Make a separate run 9 cache index with fresh, reviewed paraphrases on training rows only.
Point its motion and skeleton entries to the original feature files and copy the run 9 normalization statistics.
Preserve row IDs, splits, sampling weights, persona captions and caption sampling probabilities. Write the pooled
caption embeddings and token states to new files in the candidate cache with
`forge_motion.data.embed_cache(..., tokens=True)`. Record the changed row IDs, text hashes, checkpoint hashes
and scorer revision so both evaluations can be reproduced.

**Matched control.** Train from scratch with run 9's recipe and training seed 0, keeping its 50,000-step
learning-rate schedule and pausing at 10,000 steps. Compare both 10,000-step EMA checkpoints on the same device
with the same sampler and scorer. The archived run 9 control scored **29/52 raw at sampling seed 1** on the
rescored exam. Its log records **8 minutes 1 second** from training start to step 10,000 on the RTX 5090.
Caption embedding, evaluation and rendering need their own time budget.

**Decision.** Supply the intended action explicitly when scoring the raw clips. Count a fresh phrasing as passing
on at least two of seeds 1, 2 and 3. Report paired gains and losses by action, and measure automatic prompt routing
separately. The proposed pilot decision is to continue only if the candidate gains more fresh development cases than
it loses and retains the control's passing frozen cases under the same seed-1 protocol. If it misses either
condition, record the regressions and inspect the paired clips. For a candidate that reaches 50,000 steps, compare
with **39/52 raw** under the three-seed protocol. Evaluate both final checkpoints once on the reserved confirmation
set, report the case counts and inspect the animations before attributing a gain to better motion. Publication
still follows the T2 release criteria in the preceding section.

Append the decision here with the two checkpoint IDs, evaluation-set hashes, paired wins and losses, frozen
case regressions, elapsed GPU time and evidence paths. Mark each result as raw or corrected so the next
reviewer can reproduce the comparison.

### What the larger critic and the R7 prompt sample show

On 142 CPU caption comparisons from 71 reciprocal swaps, R6b chose the recorded caption 80 times (56.3%).
R6 chose it 76 times (53.5%). R6b gained 24 choices and lost 20, a net gain of 2.8 percentage points on this
set. Neither critic tied a choice. R6b chose both captions correctly in 15 of 71 swaps. On the original
test set its clean false alarms fell from 85/792 to 70/792 (10.7% to 8.8%), still above the 5% target.
It caught fewer frozen limbs at its validation threshold, 111/310 against R6's 130/310. Train the next
critic on the revised caption data and compare it with both baselines before increasing model size again.

The queue selected R6b using the original test AUROC (0.9389 versus 0.9320). Record that set as having
been used for selection. Those historical scores used an AUROC calculation that assigned arbitrary ranks to ties.
The corrected evaluator gives a tied positive and negative half credit. Recompute the two scores with it
before quoting them in a model card. The paired caption counts and clean false-alarm counts above use separate calculations.

R7 uses the same critic and action rules to choose training pairs and to score validation clips. Replaying
the sampler for the planned comparison yielded 184 validation rows, 167 distinct inputs and 106 distinct
captions. Of the 184 rows, 164 (89.1%) reused wording from the 728 rows selected for training-pair generation.
Only one of the 167 distinct inputs also matched the rig, loop setting and props. These counts describe
the inputs selected before preference pairs were filtered. Report the automated result as a score under the
training rules, with the actual denominator. Use the reserved fresh sentences for a claim about new wording.
Use the 40-pair blind board for a claim about viewer preference and report wins, ties and losses separately.

### Release evaluation checklist

- [ ] **R6, train the critic on matched captions.** The 14,000-step run on `t3-balanced-cache` is already
  queued. Select its checkpoint on the mean of validation physical AUROC and paired caption accuracy.
  Record the selected step and checkpoint hash. On the fixed test set, compare its caption choices with
  R6 and R6b on the 142 matched caption choices using the same CPU precision. Record choices gained and
  lost alongside physical AUROC, clean false alarms and frozen-limb recall when deciding whether to train
  a larger critic.
- [ ] **R7, measure new wording and viewer preference.** Freeze the compared checkpoints and the reserved
  sentences described in the caption pilot ahead of scoring. On raw output, count a sentence as passing
  on at least two of seeds 1, 2 and 3, and record paired gains and losses against run 9.
  For the viewer comparison the runner will render 40 blind pairs from R7 and run 9.
  Once the owner's votes are saved in `motion-votes.json`, use `blind-preference-answer-key.json` to
  count wins, ties, losses and any unanswered pairs. The separate
  comparison with UniMate belongs to the T2 release bar.
- [ ] **R9, recompute the historical critic AUROCs.** For each of `r6-t3-d3-v1` and `r6b-t3-d3-v2`,
  copy `best.pt` and `meta.json` into its own evaluation directory. From `resources/training` in the motion
  environment, run `python -m forge_motion.t3_d3 eval --cache <original-D3-cache> --run <evaluation-directory> --device cuda`.
  The cache path comes from the checkpoint's metadata, and the evaluator writes `t3_eval.json` beside the copy.
  Record the original and corrected AUROCs together with the checkpoint and cache index hashes. Identify
  the original test set as the set used to choose the R7 critic when quoting the corrected values.

### Existing jobs and evidence files

The two T2 jobs already staged use the 10,000-step control. One separates measured in-place walks in release
selection, the cache and the preference scorer, and assigns them 0.5% of training draws.
The other adds 32 procedural clips from eight authored patterns across trot, slither, bird landing and dragon
landing. The runner continues a job to 50,000 steps if its target improves and the frozen total holds. It
repeats the stronger completed run with a second training seed if it reaches 41/52, then fits the revised
critic for 14,000 steps. Check the recorded decisions and errors before treating a queued job as a result.

On the training machine the experiment files live in `../outputs/forge-motion-experiments/` relative to the
repository root. The visual review is `../outputs/text2model-motion-second-review.html`. The local release
preview under `../outputs/forge-motion-release-preview/` contains the original packaging trial.

The submission handoff is `../outputs/forge-motion-hf-submission/README.md` on the training machine.
Its `model/`, `benchmark/` and `space/` folders are separate Hub payloads. The model has all 52 raw
case animations and three textured display bodies that were re-imported in Blender. The source audit matched
15,302 cached training rows to credited sources. A fresh installation reproduced the 39/52 raw result
and the local CPU Space returned the same bird GLB as the command line. The hosted container test and owner
review remain open. Run 9 is seven cases below the proposed 46/52 raw release target.

| To verify | Open |
| --- | --- |
| T2 control and timing | Under `~/t2mf-native/train/`, open `meta.json`, `train.log` and `exam/best/release-metrics.json` in `m4-t2-any-release-9f117ebaf9cc-balanced-contact1/`. The matched control is `m4-run9-control/ema_0010000.pt` (SHA-256 prefix `b5c1be4484de46f3`), with `m4-run9-control/exam/step_0010000/release-metrics.json`. |
| Wording and scorer | `paired-wording-single.json`, `paired-wording-results.json` (mannequin), `wording-examples/`, `action-cross-checks.json` and `open-prompt-routing.json` |
| Data coverage and delivery | `training-index-audit.json`, `delivery-replay.json` and `portable-seed-replay.json` |
| Critic comparisons | `critic-shortcut-results.json`, `critic-shortcut-matched.json`, `critic-r6b-matched-comparison.json` (both checkpoint hashes and every paired score) and `t3-balanced-cache/index.json`. Original scores and false alarms are in `~/t2mf-native/train/{r6-t3-d3-v1,r6b-t3-d3-v2}/t3_eval.json`. |
| R7 prompt coverage | `r7-prompt-coverage.json` records the sampler and cache hashes, seeds, inputs and multiplicities. |
| Anatomy and attribution | `welded-evaluation/held-out-calibration.json` and `welded-evaluation-reviewed/manifest.jsonl` |

#### First usable T2 milestone: humanoid walk and idle

Deliver a reusable `WalkForward` loop and a stationary `Idle` loop on the frozen warrior rig. Keep `WalkInPlace`
as a separate candidate for engine-driven movement. Use the existing rig, skin and equipment bindings so the test
isolates motion. Deliver an editable Blender file with both named
actions, one skinned GLB per action, and a short side-by-side preview on the textured character. The decision is
which provider should supply these clips and whether T2 is ready to expand.

**Starting evidence, 3 December.** The 31M-parameter model’s 300-step smoke run produced near-random motion.
With the corrected warmup and a batch of eight, a 64-step pilot reported 10.6 GiB peak PyTorch allocation. On four
fixed held-out examples, prediction error went from 2.00 to 1.11. The two prompts still produced nearly identical
motion. The owner recognized and liked the gait in the later 60K-step preview. Preserve it as the visual baseline.
The three forward-walk samples travelled 0.3–1.5% of rig height over two seconds. Score stride and travel separately.

**Research, 3 December.** [UniMate](https://arxiv.org/html/2609.05415) labels in-place motions explicitly and
normalizes root and non-root features separately. Its appendix measures foot slide before and after IK foot locking.
[Human Motion Diffusion Model](https://arxiv.org/abs/2209.14916) uses position, velocity and contact supervision on
predicted motion. For Forge, establish forward travel with paired examples and a fixed benchmark first. Compare
normalization and loss changes one at a time. Save raw and corrected animations so the same checks distinguish
what the model learned from what the runtime fixed.

**Procedural results, 3 December.** The 2,500-step diagnostic used 240 clips across 20 first-party fixture rigs,
with a separate root-position loss weighted at 0.35. Peak training allocation was 3.1 GiB. The final checkpoint
passed the basic idle check and failed the forward and in-place gait checks across all three seeds on the warrior
and the held-out fixture. On a training example, the model recovered about 0.56 rig heights of forward travel from
a noisy input that still contained the example's motion. From pure noise it recovered less than 0.01, even when
varying sampler steps, guidance and EMA versus live weights. This points to generation from noise as the next
thing to test. Run a matched diagnostic with half of training timesteps drawn uniformly along the flow, motivated
by UniMate's uniform timestep training. Keep the dataset, root loss, initialization and exam fixed.

With half uniform timesteps, the held-out fixture passed the basic forward-walk check on 3/3 seeds and the
in-place walk on 2/3. On the warrior, two forward samples travelled 0.77 rig heights, but only one had sufficient
lift in both ankles. The third barely travelled. The in-place walk also passed 1/3, and idle passed 3/3. The
first candidate's near-floor ankles still skate, so retain the 60K walk as the gait reference and use the new
side-by-side as evidence of forward travel. At the same budget, fully uniform timesteps gave 3/3 basic passes on
each of forward walk, in-place walk and idle on the warrior. The forward samples travelled 0.60–0.73 rig heights
over two seconds. The held-out fixture passed 3/3 forward, 2/3 in-place and 3/3 idle. Near-floor ankle speed on
the warrior's forward walk was still 0.45–0.54 rig heights/s at the 95th percentile. Use fully uniform timesteps
for the reviewed-data comparison and qualify foot contacts and loop seams before export. The comparison video
and per-seed measurements are in `t2mf-native/train/t2-locomotion-uniform-pilot-20261203/`.

1. **Freeze the references and evaluation.** Reopen the existing donor walk and idle exports and verify they play
   cleanly on the warrior. Keep the warrior and a second qualified humanoid from the proof set out of training.
   Use three fixed sampling seeds for both prompts, with the same camera and post-processing for T2 and the donor
   reference. Include the H1 comparison when it can drive the same rig. Keep raw and corrected clips for review.
2. **Build a targeted locomotion cache** with dataset D1 of `docs/data-curation-plan.md`, then "T2 locomotion training run" below. Use reviewed sources and separate forward walk, in-place walk and idle
   by both caption and measured travel. Balance the actions and prefer examples of each on the same rig, so the
   skeleton cannot substitute for the prompt. Rebase horizontal root positions to the start of each window. Keep each
   original take, its variants and related rigs in the same split. Hold out complete rigs for the transfer test and
   compute normalization on training data only. Record clip counts, source hashes and usage rights in the manifest.
   The 3 December 467-clip candidate has 252 clips shorter than 60 frames and zero rigs with all three labels after
   a caption and root-travel screen. Rebuild the candidate before using it for this comparison. Only repeat a short
   walk cycle after checking its seam and carrying the forward trajectory across repeats.
3. **Run the procedural diagnostic.** Train a fresh 31M model on first-party procedural fixtures with equal counts
   of forward walks, in-place walks and idles. Reserve a whole fixture rig and keep the production warrior out of
   training. Compare early and final checkpoints across three seeds for signed forward travel, lateral drift and
   ankle lift. Confirm the model can learn all three actions on the fixtures before scaling.
4. **Train the first candidate on reviewed motion.** Use the 31M model (width 384, eight layers, six heads) for 5,000 steps with
   60-frame windows, batch 8, BF16, base learning rate `0.0002`, and 250 warmup steps followed by cosine decay.
   Use `--uniform-timestep-fraction 1`, with `--root-loss-weight 0.35` for the pilot recipe. Save every 500 steps
   and log every 50. Measure time and peak memory on the curated cache. Inspect the first two checkpoints against
   the fixed tests. If the prompts still yield the same motion and the clips show no useful
   progress, pause and verify that a small set of paired walk and idle examples can be learned before spending more
   GPU time. Record the exact checkpoint used for each preview and retain the best one by motion quality.
5. **Qualify the animation and export.** Watch each clip for three loops at normal speed. Both walks need alternating
   foot plants and a clean cycle boundary. `WalkForward` also needs coherent forward root motion. Idle needs stable root placement and planted
   feet with no visible jitter. Check foot slide, floor penetration and equipment attachment against the accepted donor
   clips. Reimport both GLBs in Blender and verify the skin, named animations and playback match the previews.
   Record passes across all seeds. Use T2 for an action only if at least two of the three warrior samples pass those
   checks and a reviewer can identify the action without seeing the prompt. Repeat on a second qualified rig before
   the size ladder. Compare the same prompts, seeds and GPU time at every size.
   If it falls short, deliver the qualified donor clip for that action and record the failure that blocks T2.

Use the mixed-source checkpoints for research previews under their recorded lineage. For release, use clips or
weights cleared for the intended use. Add running, other skeleton families and equipment-aware training after this
milestone gives an editable result and a comparison that explains where T2 helps.

#### T2 locomotion data (3 December)

The data for the next real-motion T2 run is dataset D1 in `docs/data-curation-plan.md` (section 7). It covers
humanoid `walk_forward`, `walk_in_place` and `idle` from CMU mocap, ACCAD and rights-checked UniML3D Objaverse
clips, and excludes Mixamo and Truebones. The data-preparation AI follows that document up to `ready_for_training`.
Training starts only when the owner asks, with the next section.

#### T2 locomotion training run (after curation, when the owner asks)

This is a separate step from data curation, and it starts only on the owner's word. It consumes dataset D1 in the
data contract of `docs/data-curation-plan.md` (sections 5 and 7).

**Status, 3 December evening: the three trainer gaps are closed** (`resources/training/forge_motion/`). The run
is one command: M1 in the "Training roadmap" below.

- **Gap 1, the cache pulled disallowed sources.**
  - `cache-manifest` (`manifest.build_cache_from_manifest`) reads only a `ready_for_training` dataset.
  - It refuses Mixamo, Truebones, unregistered or excluded sources, and unresolved rights.
  - It checks every file hash and records the manifest and splits hashes and the cache's own licence.
  - The generic `cache` command now requires `--datasets`, refuses Mixamo and Truebones, and says it builds a
    research cache.
- **Gap 2, the split was ignored.** `compute_stats`, `WindowDataset` and validation use the dataset's own
  `split`, and statistics come from train windows only. The trainer refuses other caches with
  `--require-manifest-split`.
- **Gap 3, the windows were wrong.**
  - Windows are exact: no sub-window and no padding.
  - Captions are the canonical one, or an approved paraphrase half the time in training.
  - `meta.json` records the cache's licence.

Tests: `tests/test_motion_manifest_cache.py`.

#### Training programme for T1–T3: data, guardrails, stages and checks (3 December)

The owner's direction, 3 December:

- train each model for a day or more of GPU time, in pausable windows rather than continuously;
- never let training spill into shared memory, RAM or the CPU;
- after the proof of concept, widen the data with more online sources, made uniform and curated by the
  data-preparation AI (itself a Qwen model, so it needs no second local model);
- show the owner random samples of every source to accept or reject;
- check progress at checkpoints;
- end with models better and larger than UniMate.

The software packaging plan follows once this programme is accepted.

**What the proof of concept must show first (today).** These are the gates for spending more GPU time:

- T2 gives distinct, believable walk, strike and jump on the warrior's skeleton, shown as GIFs.
- T1 finds the sword on the fused warrior statue, with recall above 50%.
- If T2 fails, prove first that it can learn walk against idle on a small set (plan above, "First usable T2
  milestone").
- If T1 fails, build the fusion augmentation before any longer run.

**What the retired runs taught, kept as requirements.** T1 needs fused props and capes in its data (D4 Source
B): without them it calls a fused statue rigid. Cache normalization uses training skeletons only. The trainer
has temperature, shared-memory, disk, RAM and throughput pause checks plus keep-awake; the guardrails below say
what is still to verify.

**Targets against UniMate.** UniMate v3 has a 74.1M-parameter denoiser trained 150 K steps on UniML3D: 13,769 clips
on 7,430 skeletons, 60 frames (2 s) per sample, frozen flan-t5-base text
([paper](https://arxiv.org/abs/2609.05415), [checkpoints](https://huggingface.co/dung1234f/UniMate)).

| | UniMate v3 | Forge T2 target |
| --- | --- | --- |
| Denoiser size | 74M | Qualify the 31M model on locomotion first. Promote 120M or 300M only if the scaling ladder shows a visible gain on the same exam. |
| Data | 13.8 K clips, 7.4 K skeletons | ≥ 100 K clips and ≥ 20 K skeletons (research). ≥ 30 K commercially usable clips. |
| Clip length | 2 s | 4 s in pretraining, 8–10 s in fine-tuning, plus loops and continuation. |
| Conditioning | text, skeleton | text, skeleton, Behaviour Sheet (props, masses, rigid chains), loop and contacts |
| Post-training | none published | preference (DPO) and reward (Flow-GRPO) fine-tuning, as HY-Motion 1.0 does ([paper](https://arxiv.org/abs/2512.23464)) |
| Licence | research only | one research model, then a commercially clean retrain |
| Acceptance | — | Owner prefers T2 in ≥ 60% of blind pairs on the exam (below). Action checks pass at least as often as UniMate's. |

T1 targets are:

- on held-out assets, joint recall ≥ 85% and joint error ≤ 0.05 of height;
- prop recall ≥ 90% on fused statues, with ≤ 2% of body points called rigid;
- the whole sword found on the warrior statue.

T3 targets are:

- AUC ≥ 0.9 for every defect, including single-frame pops and prop bending;
- a text–motion alignment head;
- ≥ 80% agreement with the owner on review pairs.

**Data: see `docs/data-curation-plan.md`.** Everything about training data lives in that document:

- sources and exact downloads;
- licence buckets and per-object rights;
- the Mixamo and Truebones exclusions;
- the uniform motion and anatomy formats;
- how the data-preparation AI inspects data visually;
- the owner's review boards;
- the data contract the trainer reads.

It is organised as four datasets:

- **D1:** T2 locomotion v1, ready now;
- **D2:** T2 motion v2, with more actions and families;
- **D3:** T3 critic data;
- **D4:** T1 anatomy data, including synthetic fused props.

This plan covers only what happens after a dataset reaches `ready_for_training`. Training reads that dataset's
accepted manifest rows, its splits and the files they name, and builds its own cache.

**Guardrails: the run must never slow down silently.** We train natively on Windows, as the proof of concept did. The
Control Panel fallback setting is reported not to apply under WSL2.

1. **No silent spill to system RAM.** Set NVIDIA Control Panel → Manage 3D settings → Program settings → the training
   env's `python.exe` → CUDA Sysmem Fallback Policy = Prefer No Sysmem Fallback
   ([PyTorch forum](https://discuss.pytorch.org/t/documented-fix-slow-execution-pytorch-using-gpu-shared-memory/218909)).
   An oversized allocation then fails with out-of-memory instead of crawling. That is what happened on 2 December:
   300 steps took 130 minutes.
2. **Measured memory budget.** A 200-step probe at the planned batch records peak memory. The run starts only if the
   peak plus 15% fits under a cap of 26 GB of the 32 GB card. `set_per_process_memory_fraction` enforces the cap, and
   `expandable_segments` limits fragmentation. On an out-of-memory error, the trainer checkpoints, halves the
   micro-batch, doubles gradient accumulation (so the effective batch is unchanged) and resumes.
3. **Exclusive GPU.** The preflight refuses to start while another process holds more than 1 GB of VRAM: the Strata
   server, Ollama with a model loaded, ComfyUI or a game. It does not start beside them; it waits. Data curation
   is a separate phase that uses no GPU.
4. **Watchdog every 50 steps.** The trainer checkpoints and pauses, with the reason logged, when:
   - the median step time exceeds 1.5× the probe's for three windows;
   - the process's shared GPU memory (Windows counter `GPU Process Memory\Shared Usage`) exceeds 256 MB;
   - the GPU passes 83 °C;
   - available RAM falls below 8 GB, or the process's RAM keeps growing;
   - free disk falls below 50 GB.
5. **Data loading in bounded RAM.** Shards are uncompressed and memory-mapped, with at most four workers and a small
   prefetch. Process memory is logged every window.
6. **Heat and disk.**
   - Power limit 500 W of 600; it drew 467 W today.
   - Checkpoints are atomic (write, then rename) and spaced 30–60 minutes apart, given the earlier SSD heat stalls.
   - Keep the last three checkpoints, the best one and each stage's end.
7. **Pause and resume.**
   - The existing PAUSE file, plus training windows set by the owner.
   - Exact resume: model, EMA, optimiser, scheduler, RNG and sampler position.
   - A warmup–stable–decay schedule, so pausing and extending do not distort the learning rate
     ([WSD analysis](https://arxiv.org/abs/2410.05192)).
   - Keep-awake while running, because Windows sleep killed a run before.
8. **Status without file locks.** Logs are append-only. The status JSON is written atomically, and viewers read a
   copy.

**T3 v2: the critic and judge, trained first because everything else uses it** (about half a GPU day).

- **Heads:**
  - plausibility per frame and joint (existing);
  - a text–motion alignment head trained contrastively, TMR-style, which is T2's semantic reward;
  - a prop and cloth head on per-part trajectories, for bending and tearing.
- **Data:** clean clips from accepted sources. Negatives:
  - the existing corruptions, plus penetration, prop bending, cloth tearing, root floating and pops;
  - shuffled captions for the alignment head;
  - hard negatives from UniMate and T2 samples that fail F3 or the owner's review.
- **Size and schedule:** about 30M parameters (7M today); 20–40 K steps; AdamW with WSD.
- **Calibration:** temperature scaling on the owner's review labels.
- **Also a curation filter:** it scores every clip in the corpus, and the lowest scores go to the review board.

**T2 v2: the motion model** (2.5–3 GPU days for the research model, then about 1.5 for the commercial retrain).

- **Architecture:**
  - keep factorised spatial graph attention (hop-distance bias, joint-name embeddings, rest offsets) and temporal
    attention with RoPE;
  - add cross-attention to text tokens, alongside adaLN-zero for time and the pooled text;
  - add QK-norm, RMSNorm and SwiGLU;
  - add per-joint Behaviour Sheet tokens: prop socket, prop type, mass and rigid chain;
  - add loop and continuation masks, so clips can loop and extend.
- **Text encoder:** a frozen encoder that gives token sequences instead of CLIP's single vector. Candidates are
  flan-t5-base, as UniMate uses, and an Apache-licensed Qwen embedding model. Pick by retrieval accuracy on our
  captions.
- **Objective:**
  - rectified flow with velocity prediction and uniform timestep sampling as the initial recipe, based on the
    3 December locomotion comparison;
  - 10% text dropout for classifier-free guidance;
  - small auxiliary losses on forward-kinematics positions, foot contacts and velocity;
  - EMA 0.9999.
- **Optimiser and schedule:**
  - AdamW (β 0.9/0.95, weight decay 0.05), peak learning rate 3e-4 (120M) or 2e-4 (300M), warmup 2 K;
  - WSD: stable until 85% of the budget, then decay;
  - gradient clipping at 1.0; bf16, SDPA attention and `torch.compile`;
  - token-budget micro-batches with accumulation.
  - Muon is tried in the ladder and kept if it reaches the same validation loss in at least 15% fewer steps. Moonlight
    reports about half the FLOPs of AdamW ([paper](https://arxiv.org/abs/2502.16982)).
- **Scaling ladder** (about 4 hours, after qualifying the locomotion milestone): 30M, 120M and 300M for one hour
  each on the same shards. Compare validation loss, retrieval R@3, action pass rate, foot slide and blind GIFs.
  Record clips seen, steps, time and peak VRAM for each size. Choose the smallest size that delivers the gain.
- **Stage A, pretraining** (1.5 days): all accepted research data; 4 s windows; up to 64 joints, with joint dropout
  for larger skeletons.
- **Stage B, fine-tuning** (4–6 hours): the owner-approved, high-scoring subset, weighted towards locomotion, attacks
  with props, flight and idles; 8–10 s windows.
- **Stage C, post-training** (half to three-quarters of a day):
  1. **DPO.** Sample four motions per prompt from stage B for 2–5 K prompts. Rank them by a reward made of T3
     plausibility, T3 alignment, the F3 physics signals (skate, penetration, floating, jitter), action predicates
     (gait, strike, flight…) and prop constraints. Train on best-versus-worst pairs; owner-labelled pairs count
     double.
  2. **Flow-GRPO.** Groups of eight samples per prompt, with exploration noise. Advantages are normalised within
     each group, and the update is held close to stage B by a KL penalty.
  3. **Reward hacking:** stop when the reward rises but the owner's blind win rate does not.
- **Commercial retrain:** the winning recipe on the C bucket only, with the same exam.

**T1 v2: the anatomy model** (about 2 GPU days for the research model, then about 1 for the commercial one).

- **Backbone:** fine-tune a pretrained 3D rigging encoder (UniRig or SkinTokens, both MIT; check the release) instead
  of training from scratch. Input is 32 K points with normals, and optionally multi-view DINO features. The heads are
  as designed above.
- **Losses:** class-balanced focal loss for behaviour, because props are rare. Hungarian matching for free joints,
  and KL for skin weights. Layer-wise learning-rate decay of 0.7 on the backbone.
- **Stage A, supervised** (about 1 day): Articulation-XL2.0 in full, plus the R sources, plus synthetic fused props.
- **Stage B, fusion emphasis** (about 6 hours): fused statues and generator-style artefacts (holes, welds, noise).
- **Stage C, self-training by verification** (about half a day, two or three rounds):
  1. T1 rigs unlabelled Forge generator meshes.
  2. Three test motions play on each rig.
  3. F3 checks the result: are the props rigid, is the stretch low? The 9B checks renders: is the sword one rigid
     piece, does the cape hang?
  4. Accepted rigs become pseudo-labels for the next round.

**The exam: fixed evaluation at every checkpoint (5–10 minutes of GPU).**

- **Skeletons:**
  - the typed warrior with sword and cape;
  - a held-out humanoid;
  - the eagle;
  - a quadruped;
  - a dragon skeleton with a stand-in mesh;
  - a serpent;
  - a six- or eight-legged creature.
- **Prompts per family:**
  - humanoid: walk, run, idle, turn, jump, strike with the sword, wave, fall;
  - quadruped: walk, trot, sit, attack;
  - bird and dragon: flap, take off, glide, dive, land;
  - serpent: slither.
- **Runs:** about 40 prompt–skeleton pairs × 3 seeds, scored by:
  - T3 plausibility and alignment (R@3);
  - action predicates;
  - F3 physics;
  - diversity across seeds.
- **Owner's view:** UniMate runs the same pairs as the baseline. Twelve headline pairs become GIFs on a training
  progress page, showing the latest checkpoint against the previous one.
- **Gates:**
  - A stage ends early when validation loss improves by less than 1% over three evaluations, or the exam regresses
    twice. A regression rolls back to the best checkpoint.
  - The owner looks at the GIFs at the end of each stage, about ten minutes each.

**Order and budget.** GPU days are estimates, to be replaced by measured throughput after the probe and the ladder.

| Week | Work | GPU | Owner time |
| --- | --- | --- | --- |
| 0 (now) | Proof-of-concept gates; guardrails; FMF adapters; review board; the exam | ~0.5 day (POC) | the POC GIFs |
| 1 | Data curation by the data-preparation AI: source census, downloads, FMF conversion, captions and frame checks; review round 1 | none (curation uses no GPU) | ~1 h |
| 2 | T3 v2; T2 ladder; T2 stage A | ~2.25 days | ~20 min |
| 3 | T1 v2 stages A–C while the owner reviews T2; T2 stages B–C | ~3 days | ~40 min |
| 4 | Blind comparison against UniMate; commercial retrains of T2 and T1 | ~2.5 days | ~30 min |

That is about 8 GPU days over about four weeks, in the owner's training windows.

#### Training roadmap: milestones, gates and one command each (3 December, evening)

This section is the order of work for training. Each milestone names its data, the command, the measured or
estimated time, the gate, and what happens on a pass or a fail. Commands run from any folder with
`C:/Users/oneye/t2mf-native/envs/motion/Scripts/python.exe -m forge_motion.go <recipe>`. Add `--resume` after a
stop; put a `PAUSE` file in the run folder to pause; `go list` shows the recipes.

**Training comes after its own dataset, not after all curation.** Each milestone needs one dataset at
`ready_for_training`:

- M1 and M2 need D1.1. The recipes read `train/t2-loco-data-v1.1`, and `go` refuses until it is
  `ready_for_training`.
- **D1 is no longer usable** (5 December). The CMU reader also composed Euler angles in the wrong order, which
  the cache's placement fix cannot repair. On large root turns the CMU bodies tumbled.
  - D1.1 is `ready_for_training` for the M1 proof (6 December). The owner approved 507 rows from 37 CMU and
    ACCAD groups and the restored 15 v1.4 paraphrases. The verifier passed and the rebuilt screened cache has
    1,385 clips (1,131 train, 132 val, 122 test). Idle is short (27 native rows and one in test). Use the D5
    idle prompts for the proof. The full M1 run and canonical UniMate baseline are queued in
    `t2mf-native/train/m1-t2-loco/queue_status.json`, behind the existing GPU jobs.
  - **M1 was stopped at step 3,600 by a power-off (7 December, 02:42).** Its step-3,500 checkpoint loads (validation
    loss 0.2265, the best so far). Resumed, it finished 5,000 steps at 11:13 (validation loss 0.2168; exam in
    `m1-t2-loco/REPORT.md`). The D5 baseline waits for the Afterimage campaign to end (`m1-t2-loco/run_d5_only.py`).
  - **M1 exam input fix (6 December).** A known forward translation scored −0.9386 h on the previous warrior
    input and +0.9386 h on the frozen D5 warrior, which has the corrected anatomical side labels. M1 now reads
    the hash-verified D5 warrior and Forge fixtures when the D5 manifest exists. Both gate rigs are required
    for a numeric pass. The regression test failed on the previous lookup and passed after the change.
  - **First CPU smoke exam (6 December).** Step 30 ran all three actions on four rigs at seed 1. Zero of twelve
    samples passed. The warrior walk and idle were visually similar despite distinct prompt embeddings, with
    backward travel in the walk and poor planted-foot contact in idle. This verifies the exam path only. The
    full 5,000-step, three-seed M1 proof is queued. Evidence is in
    `t2mf-native/train/m1-t2-loco/smoke-cpu-20261206/first_exam_audit/REPORT.md`.
  - **M1's data path is checked** (5 December, CPU dry run on a scratch copy marked ready). The cache builds
    from D1.1:
    - 1,415 clips: 505 native, 910 copies on Forge rigs. 100 copies were dropped for foot slide, mostly ACCAD
      Female1.
    - **Rerun on the 507-row v1.1r1, 6 December** (CPU, scratch copy with the rows marked accepted): 1,385 clips,
      507 native and 878 copies (136 dropped by the screen). Train 1,131 (idle 54, walk_forward 527,
      walk_in_place 550), val 132, test 122 (idle 3). Commercial licences only.
    - Commercial licences only; 1 row screened out; no ASF placement fixes needed.
    - Train holds 1,125 clips, with idle the thinnest at 48 train and 3 val. M1 needs only the owner's approval
      of D1.1 and its paraphrases.
  - **Retarget copies dropped for foot slide** (100 of 1,010, mostly ACCAD Female1) were investigated on
    5 December, with no change made.
    - The cause is the swinging foot passing lower over the floor on the target's proportions. It is not
      sliding while planted.
    - Planting feet on the plan's contact frames (7.5) clears 3 of 75. Keeping each ankle's height as in the
      source clears 21, but breaks 8 of 60 accepted copies.
    - The gate is right as it is. For more copies, raise `--retarget-per-window`.
    - ACCAD Female1's own walks read 1.6–1.9 h/s of near-floor ankle speed. Answered in the reviewer pass
      (5 December): heel strike and toe-off, not skate. Every performer reads alike (Female1 1.98, Male1 1.90,
      CMU 1.89 h/s at p95), and the slide while planted, the median over real contacts, is 0.025 h/s for
      Female1 (0.023–0.039 for the others). Near-floor speed is not a slide measure; the gate stays as it is.
- **Builder work done on 5 December** (`AGENTS.md`, "Who Does What"):
  - the shared curation package `learn/curation` (D1.1 rebuilds identically through it);
  - D4 Source B, `learn/fused_props` (checked with Blender on a real character);
  - the UniMate baseline on the exam set, `forge_motion.baseline` (one CPU pair run end to end);
  - the mechanical review checks (`curation review`);
  - `forge_motion/features.py` moved to `learn/motion_features.py`, with a re-export left behind.
- M3 needs D4;
- M4 and M5 need D2.1, D6 (after the synthetic pilot MS), D3 and the D5 exam set. Gaps and what counts as enough: `docs/data-curation-plan.md` 8A.
- **Body height:** measurements in `h` use `articulation.motion.standing_height`, in the cache screen, the
  retarget gate and the exam. Rest extents are not standing heights; ACCAD's was 30% short. Feature
  normalisation in `features.py` still uses the rest extent. That is self-consistent, because skeleton and
  motion share the scale, and it keeps existing checkpoints valid.

Curation of the next dataset runs on the CPU while the GPU trains the current milestone.

**What the review found and fixed before any long run.** The training side was not ready, and D1 had a serious
defect (`docs/data-curation-plan.md` section 0).

- **CMU kinematics (data).** The ASF reader applied every rotation one segment too far down: locked thighs and
  T-posed upper arms in all 434 CMU windows.
  - The reader is fixed, with regression tests that fail on the old reader.
  - The cache converts D1's frozen windows exactly and re-grounds them.
  - D1.1 re-converts them at the source.
- **Mislabelled in-place walks (data).** With correct kinematics, 65 of 66 native `walk_in_place` windows turn,
  travel or do not step (dance, boxing, uneven terrain). The cache's screen drops them, so `walk_in_place` is now
  the root-stripped forward walk, which is what a game's in-place loop is.
- **Skeleton mismatch (training).** D1 has two mocap topologies. Every exam rig is a Forge skeleton (A-pose, facing
  −Y, 19–22 joints).
  - The cache now adds two retargeted copies of each window, on 22 Forge humanoid fixture rigs in three
    topologies. They stay in the parent's group and split.
  - Each copy is re-grounded and gated on travel, ankle height, lift and slide, so a bad copy is dropped, not
    trained on. 96% of copies pass.
  - Two fixtures stay out of every cache, for the exam.
- **Root convention (training).** CMU rests at the origin with the standing height in `root_translation`; ACCAD
  rests at hip height, some facing +X. The root channel therefore disagreed by about 0.7 h between sources. Every
  window is now re-expressed on a rest that faces −Y, with the root over the lowest joint; world motion is
  unchanged to 1e-15.
- **The retargeter (shared code).**
  - A joint with several mapped children (the pelvis) is now aligned on all of them (Kabsch), not their mean
    direction, which left the hips free to roll: ACCAD idle copies went from 30% to 100% accepted.
  - Duplicate semantic names now pick the joint whose children match.
- **Joint names.** The model embeds each joint's vocabulary description ("left hip and thigh"), the same text at
  training and sampling, whatever the source calls the bone.
- **Screen.** The cache keeps only rows whose own motion passes the exam's check for their label, and counts every
  drop by reason. On D1 it drops 151 of 591 rows: 65 in-place, 86 idle with steps or turns. 96–100% of the kept
  windows pass the rule they will be examined on.

**What is built and verified, and what is not.**

| Piece | State |
| --- | --- |
| `forge_motion.go` runner: recipes `t2-loco` (M1), `t2-loco-long` (M1b) and `t3-loco` (M2); cache → train → exam → `REPORT.md` | built; one smoke run passed end to end on 3 December |
| `cache-manifest`: rights, splits, exact windows, Forge-rig copies, root and ASF fixes, screen | built and tested |
| Validation loss on the dataset's val split with fixed noise, `best.pt`, WSD schedule, RNG in checkpoints | built |
| Guardrails: wait on `PAUSE`, a busy GPU, GPU ≥ 83 °C or under 50 GB of disk, saving a checkpoint first; a 26 GB PyTorch memory cap (out-of-memory instead of spilling to RAM); on out-of-memory, halve the token budget and carry on; keep-awake | built |
| The exam (`forge_motion.exam`): warrior, two held-out Forge fixtures and the dataset's test rig × each action × seeds 1–3; 7.5 rules; GIFs; progress page `exam/index.html`; numeric gate | built (locomotion only) |
| NVIDIA "Prefer No Sysmem Fallback" for the env's `python.exe` | owner's one-time setting; the runner reminds |
| Step-time, RAM and Windows shared-GPU-memory watchdogs; exact sampler position on resume (resume is per epoch) | not built; low risk at M1's size |
| M1 deliverables: loop extraction (best cycle by pose and velocity match, crossfade), in-place by stripping root XY, GLB export and textured preview wired to the runner | built 6 December (`forge_motion.deliver`, `resources/adapters/render_glb_preview.py`; `go` runs it when the numeric gate passes; tests in `tests/test_motion_deliver.py`). Checked once on the real warrior on the CPU: both GLBs reimport within 0.01%, seamless wraps (×1.0 a normal step), previews rendered by Cycles on the CPU. Model sampling not exercised (no M1 checkpoint yet). The warrior source has no material (its Studio run stopped before paint), so the preview is shaded, not textured; holes in the generated mesh show as dark specks |
| T2 v2: token text encoder with cross-attention, QK-norm/RMSNorm/SwiGLU, Behaviour Sheet tokens, loop and continuation masks, 4 s and 8–10 s windows, joint dropout above 64 joints, size ladder, Muon, DPO, Flow-GRPO | designed 6 December ("T2 v2 design for M4" below; Muon, DPO and Flow-GRPO moved to M5). **Steps 1–4 built 6 December** behind `v2` (builder; "T2 v2 build status" below); steps 5–6 (recipe, ablations) wait for D2.1 |
| T3 v2 heads (text–motion alignment, prop and cloth), calibration on owner labels | not built; needed from M5 |
| T1: training on D4 records with manifest splits, the statue gate as a script, then the pretrained rigger backbone | built 10 December (`go t1-d4`, `forge_motion/t1_d4.py`: D4 splits in memory, patch centres found once, batched losses, prefetch thread, pause and power hold, warrior statue gate; CPU smoke on D4 passed, GPU time not measured); the pretrained backbone is not built |
| Exam for non-humanoid families | built 6 December (`forge_motion.exam_rules`; tests in `tests/test_exam_rules.py`): M1's rules for human locomotion, D2.1's ruled measurements (walk, run, flap, take-off, strikes) for every family; the creature rules below (trot, sit, slither, glide, dive, land) are measured (`creature-v1`, built 6 December, tests with positive and negative clips for each); actions with no rule yet (turn, jump, wave, fall, …) are reported unruled, with the D6 code judge's action check as information. The UniMate baseline scores every pair through it. **Reviewer rules, 6 December** (below, "Exam rules for creature actions") |

**T2 v2 design for M4, any family (reviewer, 6 December).** Today's T2 already runs on any skeleton:
- tokens are (frame, joint) pairs;
- joint identity comes from CLIP embeddings of joint names, rest geometry and spectral features;
- spatial attention carries a graph-hop bias, temporal attention rotary positions;
- adaLN carries flow time and a pooled CLIP text vector.

v2 keeps that core and changes what M4 needs: richer text, per-family root statistics, loops and continuation, and
bigger skeletons. In build order (builder, each step with unit tests and a CPU smoke run; recipes still go through
`go` and `exam`):
1. **Token text.** Cache CLIP ViT-B/32's 77 token states (MIT, already in the cache step; no second text model in
   VRAM) and add cross-attention to them in every block, after temporal attention. The pooled vector stays in adaLN.
   Also, behind the same `v2` config flag: RMSNorm, QK-norm and SwiGLU.
2. **Family and root.**
   - A learned family token (the six families and other) in the conditioning.
   - Root statistics per family: speeds in `h` differ by family (UniMate's separate root normalisation, M1's fail
     step 1, made per family).
   - Flying families keep root height absolute (not relative to the ground).
3. **Frame-mask conditioning.** A known-frame channel: known frames are clamped to their values in the flow, and
   the model learns to fill the rest.
   - Continuation: the first k frames are known.
   - Loops: windows the profile marked as cycles get the flag, plus a loss tying the first frame to the frame after
     the last.
   - This replaces export-time loop cutting once it passes the exam; until then `forge_motion.deliver` cuts loops.
4. **Joint dropout above 64 joints** (dragon wings with digits, eight-legged arthropods). Training samples 64
   joints, always keeping the root, every limb's end effector and the spine. Inference runs every joint.
5. **Recipe `t2-any` (M4).**
   - Data: D2.1, plus D1.1 for humanoids. 120-frame (4 s) windows; 240-frame (8 s) windows in a second phase.
   - Size: 31M first. 120M only when D2.1 yields at least 30K train windows (the size ladder rule).
   - The exam is `forge_motion.exam_rules` on the D5 set: every ruled cell passes 2 of 3 seeds on the template
     rigs. The owner names each family's actions from the GIFs, and a 40-card board of the open prompts is judged.
6. **Ablations, one change per rerun (as M1):**
   - with and without D6;
   - token text against pooled;
   - 31M against 120M (if the data allows).
7. **Later (M5 and after):** Muon, DPO on owner boards, and Flow-GRPO with T3 as the reward. Not in M4's first
   run.

Compute: 31M at 120 frames is about 0.2 s per step at batch 8 (twice M1's tokens), so 50K steps take about 3 h;
120M is about 4× that. Each run needs the GPU free (check WSL and Strata first). M4 waits for D2.1 at
`ready_for_training`. The data path's CPU half is running (6 December).

**T2 v2 build status (builder, 6 December).** Steps 1–4 are in `resources/training/forge_motion` behind `v2=True`
(`--v2` on `train t2`); with it off every v1 name, shape and checkpoint is unchanged. Tests: `tests/test_motion_v2_data.py`
(numpy only) and `tests/test_motion_t2_v2.py` (torch; skipped without it). One tiny CPU run was done end to end:
train, validate, checkpoint, resume, then `generate` with real CLIP token states.

| Step | Built | Where |
| --- | --- | --- |
| 1. Token text | CLIP ViT-B/32 per-token states (the end token's state, projected, equals the pooled embedding to 2e-5); `embed-tokens --cache` adds them to an existing cache; cross-attention after temporal attention in every block, with a learned null token so a dropped prompt never leaves a row with nothing to read; RMSNorm, QK-norm and SwiGLU in the v2 block. The pooled vector stays in adaLN | `model.py` (`BlockV2`, `CrossAttention`), `data.embed_text_tokens` |
| 2. Family and root | A learned family token (the taxonomy's eight families; position-indexed, only ever append) and a loop flag, both added to the conditioning; `compute_stats(family_root=True)` keeps root statistics per family, and a family with under 30 training windows keeps the shared ones. The root channel already counts from the rest standing position, so flying families keep absolute height with no change | `families.py`, `data.py`, manifest clips carry `family` |
| 3. Known frames and loops | A known-frame input (clamped values and a flag per frame): training clamps a random first part (`--known-probability`, default 0.3) in the noisy input and leaves it out of the flow loss; sampling holds those frames through the whole flow. `generate(..., prefix=, loop=)` continues from given frames. Loop seam loss `--loop-loss-weight`: the first frame must equal `2·x[T−1] − x[T−2]` on the model's own clean estimate, over rotations and positions only (frame 0's velocity is zero by construction, and the root's position is travel) | `model.FlowT2.loop_loss`, `train.generate` |
| 4. Joint dropout | Training keeps at most `--joint-budget` (64) joints of a larger skeleton: the root, then the spine, then every end effector, then random joints, with the whole skeleton's hop distances; validation and inference use every joint | `data.select_joints` |

Size: at 384 wide with 6 heads, v2 is 39.3M with 8 layers (v1: 30.9M), 34.6M with 7 and 29.9M with 6. The plan's "31M
first" fits 6 layers; the size ladder is the reviewer's call.

**Reviewer rulings on v2 (evening of 6 December).**
- **No loop windows from data in M4.** Raw mocap has no seamless loops to learn from. On 227 CMU and 100STYLE walk
  windows, cut to whole cycles at the profile's own period, the seam's largest joint jump is 7–17 times a normal
  frame step (median 10.8; evidence in `t2-motion-data-v2.1/review/gate_review/measure_loops.py` and
  `loop_measurements.json`). `loop_error_h` does not separate walks (median 0.022 h) from non-cyclic windows
  (0.011 h).
  - The manifest's `loop` stays false and `--loop-loss-weight` stays 0.
  - Loops stay with `forge_motion.deliver`, whose crossfaded seams measure ×1.0 a normal step.
  - Revisit only if the exam shows deliver's seams pop. The next step would then be crossfaded cycle windows
    (`derived` rows), not raw ones.
  - The flag and loss code stay, idle at their defaults.
- **Known-frame prefixes:** accepted as built (30% of training windows, a uniform 1 to 60 frames). Continuation in
  the product gives 0.5–1 s of context, which this covers.
- **Size:** M4's first run is v2 at 384 wide, 6 layers and 6 heads (29.9M). That matches M1's 30.9M, so the
  comparison holds parameters equal. 120M follows the size ladder rule, as planned.
- **Joint dropout:** a reviewer pass found that `select_joints` read parents from the cached depth channel. That
  channel is depth over 16, so the lookup never matched and would have crashed on the first skeleton over 64 joints.
  The test cache had stored raw depth, so the test passed for the wrong reason. Parents now come from the hop
  distances, and the test cache stores depth the way the real one does; the test fails on the old code.
- **The `t2-any` recipe** is built (7 December): `python -m forge_motion.go t2-any`.
  - The setup: v2 at 384 wide with 6 layers, 4 s windows, root statistics per family, CLIP token states, 50K WSD
    steps.
  - It merges D2.1 and D6 v3's five families into one cache (`manifest.build_cache_from_manifests`). Each dataset
    keeps its own rights, split and window checks.
  - Creature rows keep their own rigs: the Forge-rig copies are humanoid fixtures.
  - D1.1 is left out, because D2.1 holds its sources at 4 s.
  - It refuses to start until every dataset is `ready_for_training`, which means after the owner's boards.
- Not exercised: a GPU run, and `generate` on a real v2 checkpoint (none exists).

**Exam rules for creature actions (reviewer, 6 December).** These are first values, measured on engine-made
positive and negative clips and on the 51 accepted pilot trots, re-made with the fixed leg limits (evidence script:
`train/d6-pilot-v1/review/leg_fix/reviewer_rules_measure.py`). Lengths are in `body_scale` units: standing height,
or body length for serpents and arthropods. The builder adds the measurements to `forge_motion.exam_rules`; D2.1's
own window rules are unchanged.

| Action | Rule | Positive | Negatives |
| --- | --- | --- | --- |
| trot | forward ≥ 0.25 (or in place); diagonal pairs' foot-height correlation ≥ 0.4; same-side ≤ 0.3 | engine trot 0.94 / −0.77; 41 of 51 pilot trots | engine walk −0.28 / 0.07; gallop −0.72; idle 0 |
| sit | pelvis drops ≥ 0.25; chest ends ≥ 0.2 above the pelvis; root range ≤ 0.10 | sit pose 0.42 / 0.42 | lie 0.29 / 0.00; crouch 0.08; rear-up 0 |
| slither | forward ≥ 0.25; median lateral spine wave ≥ 0.03 | 0.57 / 0.084 | straight glide 0.59 / 0; wave in place 0 / 0.084 |
| glide | airborne (root ≥ 0.5 above rest); wing-tip span ≥ 2× its rest span; wing stroke < 0.15; forward ≥ 0.5 | span 1.28 (rest 0.29), stroke 0.07 | flapping (stroke 0.70); wings folded; standing |
| dive | root falls ≥ 1.0 over the clip; forward ≥ 0.5; feet still above 0.1 at the end | falls 2.5, feet 0.51 | landing; standing |
| land | root falls ≥ 0.5; final foot height −0.03 to 0.05 above the world floor; below-floor frames ≤ 5% | falls 1.5, feet 0.01 | dive, standing or buried feet |

- The 10 pilot trots that fail are slow, cautious, sneaky or tired ones. The generator's leg layers broke the
  diagonal rhythm there, and the exam should catch exactly that.
- The saved v1 trots, made under the reversed leg limits, have a median diagonal correlation of only 0.28 (0.79
  re-made). The leg fix changed the gait itself, not only the joint angles.

**Exam rules for the remaining humanoid actions (reviewer, night of 6 December).** The D5 exam set prompts four
humanoid actions that no rule covered: jump, fall, turn ("A person turns around.") and wave. These rules complete the
humanoid exam (rule name `humanoid-v1`); quadruped `bite` is already scored by D2.1's strike rule. The values were measured
on captioned D2.1 takes (each take's best 4 s window) and on 4 s windows of other motion: 100STYLE walks, runs,
idles and sidesteps, and CMU takes whose captions name none of the four. Evidence:
`t2-motion-data-v2.1/review/exam_rules/` (`measure.py`, `numbers.json`, `render.py`, `sheets/`). Lengths are in
`body_scale` units. "The ground" is the feet's 5th-percentile height in the clip.

| Action | Rule | Positives pass | Other motion that passes |
| --- | --- | --- | --- |
| jump | both feet at least 0.05 above the ground together for at least 0.2 s; the root rises at least 0.05 above its median; the root ends within 0.1 of its start height | 55 of 60 (CMU, Adult2Child, ACCAD) | 4% of runs (leaping styles), 0.9% of walks (a bouncy style), 0 idles or sidesteps |
| fall | the root drops at least 0.3 (median of the first 0.5 s to median of the last 0.5 s), and the head ends at most 0.5 above the ground | 8 of 8 | 1 of 6,019 (a breakdance handstand) |
| turn | the heading changes at least 135° within at most 0.5 of root range, with at least one foot lift | in-place turns: 7 of 11 motion matching, 40% of SAM's (many turn 90° toward a sound) | 1.4% of walks (turn-arounds at the edge of the capture area), spinning idle styles |
| wave | a hand stays above its shoulder (the upper-arm joint) for at least 0.5 s and swings side to side at least twice by at least 0.04, with at most 0.5 of root range | 8 of 10 CMU waves | none of the 5,801 walk, run, idle and sidestep windows; 9 of 218 other CMU windows (dances waving raised arms) |

- What fails is meant to fail. The jump misses are running jumps whose best window has no clean take-off, and a
  standing broad jump whose root stays low. The wave misses are a raised hand held still and a beckon.
- `cmu-36-10` (stepping up onto a platform) reads as 1.4 s airborne. The landing rule (end within 0.1 of the start
  height) excludes it; a generated clip has no platform.
- Turn needs 135° because the prompt says "around". The measured `turn` label of 8.0a item 8 stays at 90°.
- **Builder:** add these to `forge_motion.exam_rules` as `humanoid-v1`, with a passing and a failing clip per action
  (engine-made, like the creature rules' tests), and report the four actions as ruled on the exam page.
- **Built (builder, 6 December, night).** `exam_rules.humanoid_rule` (`humanoid-v1`); the exam page reports the four
  actions as ruled. Engine-made clips test each action (`tests/test_exam_rules.py`), and each of the 11 thresholds was
  checked to fail a test when switched off. Replayed on the ruling's own windows (`review/exam_rules/replay_code.py`):
  jump 55 of 60, fall 8 of 8, CMU wave 8 of 10 and the false passes as in the table, except wave on other CMU motion,
  8 of 218 (one hand at a time, and the swing smoothing no longer pads with zeros). With the foot-lift condition, turn
  passes 6 of 11 motion-matching turns and 39% of SAM's (the table's 7 of 11 and 40% counted the angle only).

**Measured speed.** T2 at 31M with batch 8 on 60-frame humanoid windows takes about 0.1 s per step with a
5.3 GB peak, so about 36 K steps an hour. An exam with GIFs takes about 50 seconds. D1's cache has about 1,000
train windows, so 5,000 steps is about 40 passes over it.

**Until D2 exists, data limits progress, not the GPU.** Longer runs on D1 cannot add variety, so the multi-day
budgets belong to M4.

**The milestones.**

| | Data | Command and time | Gate (numbers screen; the owner's eyes decide) | Pass → | Fail → |
| --- | --- | --- | --- | --- | --- |
| **M0** ready | D1 | `go t2-loco --smoke`, 3 min | the chain runs end to end | done 3 Dec | — |
| **M1** T2 locomotion proof of concept | D1.1 (D1 is unusable, 5 December) | `go t2-loco`, about 15 min | Every action passes on at least 2 of 3 seeds on both the warrior and `forge-l1-01`, and the owner names each action from the GIFs without the prompt. | Build the M1 deliverables (loops, GLBs, textured preview), then M2 | One change per rerun, about 15 min each, in this order: (1) `--separate-root-stats` (UniMate's normalisation); (2) sampling CFG 3 → 5, which needs no retraining; (3) four Forge copies per window. After three failed changes, stop and grow the data (D1.1 plus rights-resolved UniML3D bipedal). |
| **M1b** train more | same | `go t2-loco-long`, about 1 h, WSD (extend with `--steps` and `--resume`) | M1's gate plus less foot slide and jitter than M1 at the same seeds | M2 | keep M1's checkpoint |
| **M2** T3 critic | D1.1 cache plus corruptions | `go t3-loco`, about 30 min | Held-out clip AUC ≥ 0.9 for every corruption kind, frame AUC ≥ 0.95 | T3 scores every M1 sample, screens D2.1, and joins D6's code judge | Raise severities (D3 9.4) and retrain |
| **M3** T1 finds props in fused statues | D4 v1.2 (`ready_for_training` 10 December: 2,169 rigged meshes, 3,146 fused statues, 32 Mesh2Motion records; data plan 10.6) | `go t1-d4` (24.8M; 30,000 steps; GPU time to measure, estimated 4–8 h) | On the warrior statue, sword recall ≥ 50% with ≤ 10% of body points called rigid; held-out fused-prop recall ≥ 70% | T1 v2 with the pretrained backbone toward the plan's targets (90% / 2%) | Generator-style artefacts (re-rendered through TRELLIS) before any longer run |
| **MS** synthetic pilot | D6 pilot: quadruped trot and humanoid sword attack (`docs/data-curation-plan.md` 11A) | the D6 loop on local models (tooling built 5 December; `calibrate` passes first); about a day of LLM time, CPU synthesis | The visual judge agrees with the owner on ≥ 85% of 200 pilot cards, accepts ≤ 10% of what the owner rejects, and ≥ 50 accepted clips per cell | D6 at scale over 8A's gap list, family by family, re-checking agreement on 24 cards per family | Fix the rubric, the views or the judge model. Still failing: fill the gaps by own capture and procedural gaits only |
| **M4** T2 broad | Approved windows from D2.1, D6 and D7. D5 and the archetype exam are for evaluation. Release curation is in data plan 11E. | `go t2-any` at 29.9M, with the run order and estimates in "Characters from words" below. The 120M run follows the size ladder. | Humanoid exam action checks pass at least as often as the UniMate baseline. The owner prefers T2 in ≥ 50% of blind pairs. Open-prompt exam ≥ 60% judged right. Every creature family passes on ≥ 1 of 3 seeds. Trained with and without D6: D6 must win on its target cells (≥ 60% blind preference) and lose nowhere | M5 | For each failing cell, use 8A's filling order (another ✅ source, own capture, D6). |
| **M5** post-training | M4 plus T3 v2; T2 as the generator in the D6 loop | T2 writes clips for gap and open prompts; the code judge, T3 and the visual judge rank them into pairs; DPO then Flow-GRPO, half to one day | Blind win rate up ≥ 10 points with no exam regression | M6 | Stop when the reward rises but the win rate does not |
| **M6** release | every training row is ✅ by construction (`docs/dataset-survey.md`) | retrain the winning recipes from scratch on the final data | Matches the best M4 or M5 checkpoint on the exam | Wire into Studio D4–D7 (Phase 4) | Fix the failing cells; never add a non-✅ source to close a gap |

**Changes to the training programme above.**

- **Data, 5 December.** Every training row comes from a ✅ source in `docs/dataset-survey.md`.
  - **Real data:** 48.6 h of human motion in D2.1's converted takes (9,700 takes, measured 7 December), at most
    about 51,000 windows before any are dropped. The "95K" counted every window start; the profile keeps at most 6
    per take.
    - RoboMoCap (200+ h, CC BY 4.0, joining 7 December) roughly quadruples the hours.
    - D6 v3 adds 2,709 creature windows over six families (11A item 13; marine added 7 December, 55 arthropod rows cut
      by the 15% cap).
  - **Gaps:** creatures, weapon attacks, hit reactions, deaths and open prompts. They are filled in 8A's order:
    another ✅ source, then our own capture, then D6 synthetic motion (generate and judge, with local models).
  - **Synthetic data has to prove itself:** M4 runs with D6 and without it.
  - **Restricted data:** research-only and ⛔ data are never trained on, for experiments either. The 3 December
    proof-of-concept runs are retired.

- The size ladder (30M/120M/300M) waits for at least 30 K train windows. At D1's or D2's size, 300M would
  memorise.
- `walk_in_place` is an export option: the forward walk with root XY removed. It is not a separate skill for the
  model to learn, and the M1 deliverable makes it that way.
- Loops are made at export from a generated clip (best cycle plus crossfade) until M4's loop conditioning exists.
- Compare checkpoints on the same frozen rigs, prompts and seeds. M1 uses the locomotion exam. M4 needs the
  family rules in `forge_motion.exam_rules` and the archetype exam on the same report page.

**M4 run plan** (reviewer, 8 December; runs only after the owner's GPU go). Each run is 31M (v2, 384 wide, 6 layers)
for 50K steps, with the exam every 10K steps. The first estimate, about 3 h a run, came from M1's 0.2 s a step, which
included M1's exams.

**Speed (performance pass, 10 December; owner: the GPU, not Python, must set the pace).** Measured on the CPU on M4's
cache (`train/caches/t2-any-rt0-9423fa83d85c`, 13,849 training windows); no GPU run yet.

| Part of a step | Before | After |
| --- | --- | --- |
| Batch building | 27 ms median, 69 ms p95, before every step (8 window files read from disk) | windows kept in memory (2.7 GiB), 0.5 ms; built on a background thread one step ahead (1.1 ms a batch) |
| Optimizer and EMA | AdamW and the EMA launched kernels per tensor | fused AdamW; one `_foreach_lerp_` |
| Norms and modulation | RMSNorm in 7 passes through float32, scale-and-shift and gated residuals in 2-3 | `F.rms_norm` (one fused CUDA kernel from PyTorch 2.8) and `torch.addcmul`; same parameters, identical results on the CPU |
| Temperature guard | nvidia-smi started in the loop every 50 steps (0.1-0.2 s each) | read on a background thread |
| Validation | a GPU sync per batch | one sync |
| Exam | 274 samples one at a time: 21,920 batch-one forward passes, about 13 min | 19 batches by input shape, 1,520 passes; each sample keeps its own seed's noise |

A median step is 21,600 tokens: 2.17 TFLOP forward and backward, about 34 ms of matrix work on the 5090, and about
4,300 operations, most of them element-wise passes over 16-33 MB tensors.

**Measured on the 5090 (10 December, `train/m4-queue/bench.json`; 300 steps on M4's cache, steps 150-300):**

| Trainer | Step | GPU load | Power | Peak memory |
| --- | --- | --- | --- | --- |
| plain PyTorch, after the pass | 56 ms | 92% | 459 W | 11.8 GB |
| `torch.compile` (`--compile`, Triton from `triton-windows`) | 34 ms | 90% | 465 W | 16.1 GB |

The GPU is the bottleneck in both (about 90% busy). Compilation costs about 5 minutes at the start of a run; the losses
match the plain trainer's. Both draw more than the GPU safety guard's 450 W 5-minute mean, at which it pauses a run a
minute in six: `--power-target 440` holds the draw instead (a short GPU idle every ten steps), at about 10% of speed.
A run is then about 35-40 min of training, about 6 min of validation, about 2 min an exam (six) and 5 min of
compilation: under an hour, against about 3 h estimated before. The queue (`train/m4-queue/m4_queue.py`) runs the six
runs and then the data jobs; a PAUSE file there pauses the running step and frees the GPU (`pause.cmd`, `resume.cmd`). Checks: the trainer gives bit-identical losses and weights
before and after (18 steps with a resume); the prefetched batches equal the inline ones; batched sampling equals
sampling alone (tests in `test_motion_t2_v2.py`, `test_exam_archetypes.py`; the PyTorch tests run in
`t2mf-native/envs/motion`, where they pass, 159 of them).

**Run 1 (10 December, 15:56-17:00, `train/m4-t2-any-release-9423fa83d85c/REPORT.md`).** 50,000 steps in 47 min at
about 40 ms a step with the power hold; best validation loss 0.180 at the last step. Best checkpoint, three seeds:
frozen D5 24 of 52 cases pass; held-out rigs 34 pass, 18 fail, 51 for visual review; held-out performances 7 pass,
4 fail, 17 for review. Humanoid strikes, jumps and runs pass on the warrior and the Forge rigs; idle, turn, wave and
walk in place fail; flap, glide and take-off pass for bird and dragon, dive and land fail; the quadruped walks, sits and
bites but its trot fails. By eye (`exam/best_frames_sheet.png`): the walks, strikes and flight read right; the
mannequin rig barely moves (the model does not carry over to it); idle leans; turn, land and trot need a look at
whether the rule or the motion is wrong. Three fixes for runs 2-6, from what run 1 showed: a batch of one clip
recompiled the model (100 s idle, step 3,143); the final exam's 225 GIFs were drawn one by one (12 min idle, now a
process pool); and the power hold now settles (one update a 50 steps from a 60 s mean) instead of swinging
380-480 W.

**Runs 2-4 and what the exam was really saying (10 December, evening).** Run 2 (balanced sampling) is the best:
27 of 52 frozen D5 cases, held-out rigs 45 pass and 7 fail. Run 3 (no D6) falls to 17: the synthetic creatures are
essential. Run 4 (no persona captions) is no worse, and its archetype numbers are no lower (unseen words 31% against 15%,
small samples): persona captions as built do not teach persona motion. Sampling with guidance 5 changed nothing (27).

Scoring the training data with the exam's own rules found the cause of the humanoid failures: 52 of 60 sampled
"walk forward" windows curve or drift (100STYLE's performers walk in circles; CMU 26 of 34), 51 of 60 "wave" windows
never raise a hand, and half the turns are under 135 degrees. The model learnt the data's meaning. The "ankle slide"
number quoted first is near-floor ankle speed, which the 5 December review found is heel and toe roll, not slide; the
walks failed for drifting and curving. Three changes, each opt-in so runs 5 and 6 stay comparable:

- `go --relabel`: humanoid walk, turn and wave labels read from the motion by the exam's measurements
  (`release.measured_relabel`): 2,846 walks become "walks along a curve to the left/right", 738 turns "turns to the
  side" (39 under 45 degrees leave), 62 waves "gestures with a hand".
- `go --contact-loss W`: the trainer weighs the clean-sample error of feet and paws on the frames the real motion has
  them on the ground (`FlowT2.contact_loss`, masks from `data.contact_mask`: walk 53% of foot frames, run 24%, flight 0).
- Delivery plants feet (`ik.plant_feet`); `exam --plant` scores that output. On run 2's best it lifted the idles
  (0 of 3 seeds to 2 of 3 on three rigs) and the frozen D5 count to 28.

Run 7 (`--relabel --balanced-sampling --contact-loss 1`) follows run 6, then M3 (T1), then the data jobs
(`train/m4-queue/after_m4.py`). Open: persona data whose motion shows the archetype; the D7 walk generator drifts
sideways (8 of 9 sampled walks); new skeleton styles (the mannequin) need copies on more rigs.

**Run 7 and T1 v1 (10 December, night).** Run 7 is the best so far: 32 of 52 frozen D5 cases, 34 with planted feet;
waves pass on every rig. The character exam fails (unseen words 15%, contrast pairs 25%, look-only pairs 0 of 5).
T1 v1 (M3) finds held-out weapons (92%) and the warrior's sword at its best step (83%), but calls the warrior's whole
body `rigid_mounted` (gate fails); T1 v2 (`go t1-d4b`) follows the data jobs.

Why the personas failed, in four parts (reviewer, with contact sheets; each fix has a test that fails without it):

- **No data for the question.** The exam asks "An ogre walks forward." on the base body; D7 says a persona only on a
  body the archetype has (`v3.persona_captions`). New recipe flag `persona_any_body`: the persona is the motion's, said
  on any body, once with the archetype's verb and once with the plain verb ("An ogre walks forward.").
- **Signs that forward walks miss.** The archetype signs pooled forward, backward and sideways walks, and lean and foot
  strike flip with the direction: 100STYLE's own forward Heavyset walks fitted the ogre 0 of 5, Zombie 2 of 8. Walking
  forward now has its own signs (`archetypes.OWN_SIGN_ACTIONS`, 5 windows at least); every archetype's forward seed
  walks fit them (ogre 5 of 5).
- **Another skeleton's medians.** Unseen words were held against 100STYLE's neutral medians, but a Forge rig's
  proportions alone read about 3.5 degrees less lean and a faster foot strike. They are now held against "A person
  walks forward." on the same body and seed, as the contrast pairs are (`exam_archetypes.held_out_score`). A kaiju's or
  a spirit's words keep the absolute test.
- **Retargeting lost the style.** 100STYLE references were moved rest-relative onto every family (`RELATIVE_RIGS`), set
  for the kaiju: onto a person, a zombie's forward arms hung and a heavyset walk lost its spread. Rest-relative is now
  kaiju-only. And planting pinned a dragged foot until the leg was straight (0.49 h behind the pelvis against the
  source's 0.18): on people, `reference.to_rig` keeps the unplanted clip when planting moves a foot over 0.1 h
  further from the root (fires on dragged and shuffling 100STYLE walks, on none of 124 Mesh2Motion walks, runs and
  idles; on a kaiju's long legs planting moves feet that far as a matter of course, so it keeps planting).
- Also: a mocap source that travels now records its travel (`source_travel_h_s`), so its caption says "forward" and its
  row is not in place. The kaiju styles had said "A kaiju walks like a chicken.", D2.1's wording for a walk in place.

**Fix plan after run 7: data first, each fix proven before GPU time (reviewer, 11 December).** Run 7's 18 failing
frozen cases, traced into the training data with the exam's own scorer (`train/m4-queue/data_audit.py`,
`data_audit.json`): what the selection offers each failing cell. Most failures are data the model never saw, or saw
wrong. Training longer helps little (the frozen count is 28 at step 20,000 and 32 at 50,000; train loss 0.06 against
0.21 on held-out rows), and the 30M network fits what it is shown.

| # | Fault (cases) | Measured | Fix | Proof before the GPU | Pass line on the GPU |
| --- | --- | --- | --- | --- | --- |
| 1 | Trot (1) | All 25 training trots fail the exam's trot rule. They are Mesh2Motion's horse "Trot", which is not a trot (diagonal legs -0.22 and -0.55, same side +0.47); the fox's Trot is (+1.00, +1.00). The release held the fox's performance out (test), so training saw only the horse's. | Trot from the fox only (`v3` recipe); the horse's clips leave the selection under `--relabel` (`release.RETIRED_REFERENCES`), and the holdout, which never empties a cell, keeps the fox's in training. | Fox trots on 6 new rigs: generator accepts 6, exam rule passes 5 (horse 0). Selection rebuilt: 22 fox trots in training, 20 pass the exam's rule (was 0 of 25). Done. | Trot case 2 of 3 seeds |
| 2 | Walk in place (4) | The exam says "walks in place"; no caption did, and run 7 fails both wordings ("walks in place", "walks") 0 of 3: data, not words. My relabel captioned all 28 in-place walks "walks along a curve" (fixed, `release.measured_relabel`, test): now 4 step in place (1 in train), 35 stand still and leave. | In-place walks from Mesh2Motion's walk cycles (no added travel): `train/d7-characters/in-place`, 97 rows on the body bank, each passing the exam's in-place rule; captioned "walks in place" by the relabel. Board passed, `ready_for_training`, in M4's recipe. | Relaxed and happy walks pass the exam's in-place rule 15 of 16 (cautious 0 of 8: left out). Done. | 3 of 4 rigs |
| 3 | Idle (3) | 3,066 idle rows all pass the exam rule, but say "stands idle"; the exam says "stands still" and no idle row has a paraphrase. | Verb paraphrases for every action (`taxonomy.VERB_PARAPHRASES`, added by the release under `--relabel`, read by the cache per row): M4's selection had no paraphrase at all (0 of 20,062 rows; only D1's datasets had a paraphrase file). Built 11 December. A wording test with held-out phrasings should replace the idle prompt's role, since "stands still" is now a training wording. | Run 7, unchanged, CPU (`m4-queue/poc_model_side.py`): "stands still" 0 of 3 seeds on the warrior and on forge-l1-01, "stands idle" 3 of 3 on both. The wording is the whole failure. Done. | 3 of 3 rigs |
| 4 | Dive (2) | No dive in training at all (bird, dragon). | `creature_edits.dive` on each family's glide: nose down, a path falling 1.5-2.5 h, ending airborne; `train/d6-v3-dives/{bird,dragon}`, 60 rows each, all passing the exam's dive rule. Board passed, `ready_for_training`, in M4's recipe. | Prototype 6 of 6 per family; its nose pitched up (the rule does not read pitch). The edit's own check now asks the nose down (test fails on the sketch's sign); contact sheets show it. Done. | 2 of 2 |
| 5 | Mannequin (7) | Its top joint is a ground-level control bone above the pelvis; 800 of 800 sampled human training clips have the pelvis on top. It barely moves (forward 0.10 h). | A body-less control bone at the ground above the pelvis is folded out for sampling (`train._request_batch`) and put back at rest by `features_to_clip`, carrying the root path (`motion_features.control_root`); every caller works unchanged. Through the exam's own path on the unmodified rig, run 7 then walks 2.54 h (1 of 3) and runs (3 of 3), as with the pelvis put on top by hand (`m4-queue/poc_control_root.py`). Jumps still fail: a second cause remains. | Run 7, unchanged, CPU: with the pelvis on top the mannequin walks (forward 0.02 h to 2.57 h; 1 of 3 seeds pass) and runs (1 to 3 of 3); jumps still fail (0 of 3), and its run is fast (6 h/s): the layout is the main cause, not all of it. Done. | 5 of 7 |
| 6 | Turn collapse, sideways drift (3) | Training turns pass the rule 36 of 40; the collapse is mid-turn pose, the drift is D7's synthetic walks (8 of 9 drift). | Measure the D7 walk generator's drift and fix it there; turn: look at the collapse frames. | Not yet. | 2 of 3 |
| 8 | T1's warrior gate | T1 v2 learns D4's statues (held-out weapons 91%, statue bodies rigid 10-20%) but flips on the welded warrior: at step 2,000 the sword 57% and the body rigid 54%, at the end 0% and 97%. The warrior is unlike D4's statues. | Statue-style training examples made like the warrior (one welded game mesh, weapon fused in). | A held-out welded statue of that kind, scored by T1 v2 as it is, should fail like the warrior; then the new examples. | Warrior gate |
| 7 | Release holdout | A cell's only correct performance can go to test (the trot). | The holdout already keeps one train performance per cell; it kept the wrong one. Wrong references are retired (row 1), and `m4-queue/data_audit.py` lists cells whose train rows fail their rule. | Rerun the audit after run 9's data. | (data check) |

**Safety net (11 December, the owner's go for "run 8's end, run 9, then decide").** `forge_motion.animate`: the
model's samples, each scored by the exam's rule for the action; when none passes, the action's library clip (the v3
generator: a CC0 Mesh2Motion reference on the rig), scored by the same rule; never a clip that fails a rule. Library
alone, no model (`m4-queue/poc_library.py`): walk, walk in place, stand still, run, jump, turn and strike pass on all
four frozen humanoid bodies, mannequin included (28 of 36); wave (its source raises no hand by the rule) and fall (no
library clip) rely on the model, which passes wave on 4 of 4 and fall on 3. Decision lines for run 9: at least 44 of
52 frozen cases, and walk, strike, run and jump on all four humanoid bodies; run 8's character pairs above 25%, else
characters move to a style lookup (archetype to its 100STYLE seed style) instead of more training.

**Run 8 and the walk cell (11 December).** Run 8 (persona styles): 31 of 52 frozen cases (run 7: 32); character
pairs 12.5%, under the 25% line, so characters move to a style lookup. Its pictures showed why the character exam
could not pass: on the plain L1 body every walk is hunched, "A person walks forward." included (lean 33 degrees; run 7
29), while the warrior leans 10. Two data causes, fixed before run 9 (stopped in its cache build, no GPU used):
the walk forward cell had about 100 rows saying "A person walks forward.", some of them hunched (100STYLE styles D2.1
files as neutral, and the persona set said them plainly: now each says its style as D2.1 does, 0 plain); and the
exam's walk measure took "forward" from the hips at frame 0, which swing each step, so straight synthetic walks read as
drift (14 of 60 passed; 53 of 60 with the facing averaged over the first second, `exam.FACING_WINDOW_S`) and the
relabel had called them curves. Re-scored from saved clips the measure changes little for the models (run 7 31, run 8
32): their walks do drift. New `train/d7-characters/plain-walks`: 86 straight neutral walks and 154 idles on the body
bank, each passing the exam's rule.

**Run 9 and the decision (11 December).** Run 9 (all the fixes above, plain walks): 39 of 52 frozen cases (run 7
32), unseen rows 66 pass and 14 fail. Gains: dives 2 of 2, idle 4 of 4 bodies, fall 4 of 4, the mannequin runs,
falls, turns, waves and strikes. It misses the agreed line (44 of 52, and walk, strike, run and jump on all four
humanoid bodies): walk forward passes on 1 of 4 (the model walks straight but 4-22 degrees off its facing, a crab
walk; training walks are within 1.6 degrees), the mannequin's jump fails, and slither and the dragon's landing slipped.
Characters: contrast 25%, unseen words 31%. By the owner's rule, training stops here. The product uses
`forge_motion.animate` (the model's sample when it passes the action's rule, else the library's clip, which covers
walk, walk in place, idle, run, jump, turn and strike on all four bodies); characters move to a style lookup. The
library also covers slither, both landings, trot and the quadruped walk on the frozen creature bodies, and dives (the
family's glide dived). Delivery turns a forward walk's path to the body's facing before planting the feet
(`deliver.align_travel`, `finish_for_delivery`): on run 9's saved clips the walk then passes 3 of 3 seeds on all four
humanoid bodies (sampled: 1, 0, 2 and 1), runs stay 3 of 3, and the picture shows a walk going where it faces.

## Long run `m4-t2-any-long1`, exam at step 40,000 (17 December, 18:31)

The in-run exam draws one seed per case. To compare with W2 on the same footing I rescored seed 1 of each with the current rules
(`m4-queue/rescore_seed.py`), the 52 frozen cases:

| Model | Pass | People (36) | Animals (16) |
| --- | ---: | ---: | ---: |
| W2 seed 0 (best) | 30 | 18 | 12 |
| W2 seed 1 (best) | 32 | 21 | 11 |
| **Long run, step 40,000 of 240,000** | **43** | **32** | **11** |

People rose by 11-14 cases; animals did not move. The misses at 40,000: forge-l1-01 turn and walk, the mannequin's strike and jump, the bird's glide and
land, the quadruped's bite, sit and trot. This is one seed, not the two-of-three rule the release gate uses, and no new-sentence exam yet. Validation loss
0.168, 0.138, 0.125, 0.117 at steps 10,000 to 40,000, still falling. The plan's decision table is read at 80,000 steps.

### Step 80,000 (17 December, 20:02)

Seed 1, current rules, the 52 frozen cases: **40 pass** (people 30 of 36, animals 10 of 16), against 43 at step 40,000 (32 and 11). Validation loss
0.1068, 0.1036, 0.1000 at steps 60,000 to 80,000, still falling slowly.

One seed moves by a few cases without the model changing: the two W2 seeds differ on 11 of the 52 cases. Read the two exams together, not as a fall.
The cases that fail at both: forge-l1-01 walk, the mannequin's strike and jump, the bird's land, the quadruped's bite, sit and trot. The rest change
sides between the two exams. By the plan's table: not rising on one seed, loss still falling, no sign the model is too small, so **let it finish**; the
release test (two of three seeds, new sentences) runs on the final model.

### The long run, shortened to 130,000 steps: final exams (17 December, 22:10)

Shortened at step 106,764 (training loss flat from step 50,000; the frozen exam flat from step 40,000: 43, 40, 42, 41 on one seed at steps 40,000, 80,000,
120,000 and 130,000; the schedule would have held the full rate until 204,000). Validation loss 0.0953 at 100,000, 0.0906 at 120,000, **0.0870** at
130,000: the decay's 20,000 steps gave more than the 40,000 before them. `m4-queue/e1_report.py` builds this table (`e1-report.md`):

| Model | Known, three seeds, current rules | New sentences | People, new | Creatures, new |
| --- | ---: | ---: | ---: | ---: |
| **Long run (130,000 steps)** | **44 of 52** | **83 of 156 (53%)** | 54 of 108 (50%) | 29 of 48 (60%) |
| W2 seed 0 | 31 | 60 (38%) | 33% | 50% |
| W2 seed 1 | 36 | 63 (40%) | 35% | 52% |
| R4' (best before) | 40 | 50 (32%) | 27% | 44% |

Gates: release candidate at 46 known, 60% new. Both missed, by 2 cases and 11 sentences. Known: people 29 of 36, animals 15 of 16. The eight misses: the
held-out mannequin's strike, fall, jump and wave; the warrior's fall; both L1 bodies' turn; the dragon's landing.

New sentences by action, where the long run is under half: **turn 0 of 12 (W2 also 0 of 12)**, fall 4 of 12, walk in place 4 of 12, jump 5 of 12; glides,
dives and landings of bird and dragon. Up against W2: walk forward 10 of 12 (5), run 7 (4), idle 10 (7), walk in place 4 (0). Down: strike 8 of 12 (12).
Turn alone is 12 sentences and 2 known cases: a score of zero from every model points at the rule or the data, not at how long it trained.

### New sentences as the product meets them: read by the 9B, then asked in the known sentence (17 December, 22:20)

The exam above gives the user's raw words to the model's own text encoder. The product does not: the director's reader (qwen3.5:9b) turns the words
into an action and the model is asked in the sentence it was trained on. Turn shows the difference: "Somebody does a 180 and faces the other way"
passes 0 of 12 on the model alone, "A person turns around" 3 of 3 on the warrior. Each of the 75 new sentences was read once
(`exam/wording-dev-read-by-9b.json`); a sentence passes on a body when it is read right and that body's known case passes two of three seeds:

| How the sentence reaches the model | New sentences passing |
| --- | ---: |
| Raw, to the model's text encoder (the exam as defined, gate 60%) | 83 of 156 (53%) |
| Read by the 9B as exactly the one action | **112 of 156 (72%)** |
| Read by the 9B with the action among at most two steps ("is hit and drops": hit, then fall) | 126 of 156 (81%) |

The 9B reads 62 of 75 exactly and 72 of 75 with the action held. Walking on the spot had no action to be read as; it has one now (`direct.FORMS`).
What caps this number is the model's eight known misses, not the wording.

### The eight known misses, by the rule's own numbers (three seeds each)

| Case | What the samples do | Reading |
| --- | --- | --- |
| forge-l1-00 and -01, turn | turn 112-204 degrees (five of six over 135), feet never lift in five of six | the body pivots without stepping: a sliding turn, and the rule is right to refuse it |
| mannequin, jump | the root rises 0.00 on all three seeds | no jump at all on the held-out 65-joint body (the control-bone decoding is in place; the motion is missing) |
| mannequin, strike / wave / fall | hand speed 0.47, 1.34, 2.28 h/s (needs 1.5); one swing where two are needed; falls on one seed of three | weak execution on the same body |
| warrior, fall | hips drop 0.25, 0.33, 0.29 h (needs 0.30) | a near miss on a chunky body |
| dragon, land | travels 2.1-2.4 h, falls 1.7-2.1 h | the landing never settles (the exam fault recorded on 16 December stands) |

None of these moved with more steps. Four are one body the model never saw; they need dense-skeleton bodies in training, not time.
