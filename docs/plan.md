# Text2Model Forge plan

Updated 15 December 2026 · **the only plan for this repository.** It says what we want, where we are and what comes next.
It stays short: evidence, designs and run logs live in the files below, and this file links to them. Change this file
instead of starting another plan, date every number, and move what is finished to the log.

| To find | Open |
| --- | --- |
| Every training run, its numbers and its decision | [training log](training-log.md) |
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
both found by checking our own work. The rules are ours and some are loose: the weapon-swing rule also accepts every wave.
And 46 of the 52 sentences are word for word training captions.

**The test that matters most for a public model** (15 December, R4′, one person skeleton, one try, raw output):

| Sentences | Passed | Example |
| --- | ---: | --- |
| The exam's own, seen in training | 8 of 9 | "A person walks forward." works |
| New, for the same nine actions | **7 of 27** | "A man is walking along a path." does not |

An earlier check on run 9 agrees: 8 of 8 known, 2 of 8 new. Creatures and three tries per sentence are still to run
(`python -m forge_motion.exam_wording`).

**What limits T2 today is data, not GPU time.** Three faults, found by counting on 15 December:

1. **Its sentences were templates.** 392 different words in the whole training set; 37 sentences for every four-legged
   animal. Fixed in a new cache, not yet trained (P2a).
2. **Its creatures have one teacher.** All creature clips come from one free library, and 57 of 73 creature actions have a
   single source movement. Four more CC0 packs (12 animals, monsters, a dog, KayKit; 668 takes) have been converted since
   9 December and, one clip aside, never reached training: most animal legs end without a hoof joint and fail the ground check (P2c).
3. **Most of its best human source is not used.** RoboMoCap has 10,267 windows in the cache and only 2,654 of them train;
   the split keeps 74% for validation and test (P2c).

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
| 1 | **Creature motion dataset**: 5,444 clips, 8 body types, 27 actions, as GLB, BVH and npz. They are **107 original CC0 animations carried onto 490 skeletons**, not 5,444 different movements, and the card must say so | **Yes.** The clean licence, the captions and the checks are the point. Much stronger once P2c adds the animal packs | P1 | 0 |
| 2 | **Motion exam**: rigs, sentences (known and new), rules, scorer, baselines | **Yes, with 1.** It needs the fair UniMate row and the swing rule fixed or marked loose | P1 | 0 |
| 3 | **T2 motion model**, called a research preview | **Yes, after P2.** Today it would disappoint anyone who types their own sentence | P2's gate | ~3–5 h |
| 4 | Human motion we curated | Later. Its sources are already on the Hub; ours adds checks and captions | after 3 | 0 |
| 5 | T3 critic | **Not alone.** It misses its bar twice and no one can use it without T2. Ship it inside 3's folder if it helps there | with 3 or never | 0 |
| 6 | T1 anatomy | **Not yet.** It fails on the case it was built for | P4's gate | ≤ 4 h |

Expect a modest audience: hundreds to a few thousand downloads a month, mostly game and tool developers who need animals,
dragons or a licence they can ship. It is useful, and it is not a state-of-the-art claim.

## Next steps, in order

Stop at each gate and look at pictures. A missed gate means fixing the cause, never a blind rerun.

| # | Step | Needs | Gate |
| --- | --- | --- | --- |
| **P1** | **Package the creature dataset and the exam.** Rights file from the rows, preview sheets, verify script, cards in the owner's style | CPU; agent work | The owner reads both cards and gives the go to upload |
| **P2a** | **Teach T2 to understand sentences.** Training captions were templates: 5,308 sentences, 392 words, every horse and wolf "a four-legged animal". The new cache has 27,526 sentences and changes nothing else | **Built 15 December, waits for the GPU go**: `m4-queue/gpu_queue_a1.sh`, two seeds, **~2.2 GPU h** | New sentences: ≥ 60% pass, and known ones stay ≥ 37 of 52 on both seeds |
| **P2b** | Pick the release model; score it once on the sentences kept back (`confirm`) and on the owner's blind pairs | ~0.3 GPU h; owner, 10 min | New sentences ≥ 60% again; owner prefers or ties ≥ 50% against UniMate |
| **P2c** | **The data on disk that never trained.** Ground the animal rigs that have no hoof joint (a reader ruling), window and label the four packs, split RoboMoCap by session, caption CMU's styled walks as styled | CPU; agent work. Then two seeds, ~2.2 GPU h | As P2a, plus turns, trot, dragon landing and slither |
| **P3** | **Rig a generated character.** Run [SkinTokens](https://huggingface.co/VAST-AI/SkinTokens) (MIT weights) as a D4 provider on five described characters against today's template, then take one described warrior through D0–D10 | ~1–2 GPU h | Joints inside the mesh on 4 of 5; one described character delivered, walking, sword stiff |
| **P4** | **T1, narrowed to parts only** (the rigger gives the skeleton). Train on statues rebuilt by the real 3D generator, which v1 and v2 never saw | ≤ 4 GPU h, only if P3 shows bent swords | Warrior: sword ≥ 50%, body called rigid ≤ 10% |
| **P5** | Publish T2; add Kimodo as an optional provider for people | agent work; owner uploads | Owner's go |

P1, P2a and the CPU half of P2c do not wait for each other. **P3 matters most for the product**; P1 and P2 matter most for publishing.

**GPU budget:** about 9 of 25 hours used since 11 December. P2–P4 need about 6–12. The card is shared with the Afterimage
runs in WSL, so check `vmwp` first.

**Stopped, with the reason:**

- A second DPO round on R4′: the first moved one case of 52 and won 46% of comparisons. Sentences are the larger fault.
- The 120M model: it needs 30,000 training windows and we have 18,721. A bigger model would memorise. P2c may reach it.
- Heading-frame features and the style token: both scored below their control.
- T3 as its own product: see the table above.

## Waiting for the owner

1. **GPU go for P2a** (~2.2 h).
2. **Order of P1 and P3:** publish first, or the rigged character first. Recommended: P1 and P2a now, P3 next.
3. Names and licence on Hugging Face: `oneyerge/…`, Apache-2.0 for weights, CC BY 4.0 for the dataset. Recommended: yes.
4. [40 blind votes](https://claude.ai/artifact/SCRjeB7EbqxXSTAp4P6VRo) (0 cast). They compare two old models; skip them and vote at P2b.
5. Unity sign-in, to finish the character run's last stage.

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
