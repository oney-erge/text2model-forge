# Method review, 18 December 2026

Asked by the owner: step back, look at the whole method, say what is missing, give options, and separate what is proven from
what is guessed. The plan stays in [plan.md](plan.md); this page is its evidence.

**Verdict.** The method works stage by stage for a two-legged character. Three things are missing from the method itself, and they matter
more than any single fault: **nothing measures the whole chain**, **the judge does not stop a bad result**, and **`make` builds bipeds only**.

## Stage by stage

"Proven" means measured on real runs. "Guess" means I have a reason and no experiment.

| Stage | What we do | Evidence | State | Missing |
| --- | --- | --- | --- | --- |
| Request | The 9B reads the sentence into steps | 39 of 40 everyday requests read right (17 Dec) | Works, proven | Nothing urgent |
| Concept (D1) | An image of the character from the brief | The mage's concept was accepted on the first try; elf, dwarf and knight passed D1 | Works, proven | It draws weapons touching the body, which is where every weld starts. Stray requirements still slip in ("made of human", fixed 18 Dec) |
| Geometry (D2, D3) | InstantMesh by default, TRELLIS.2 on request | InstantMesh: closed surface, parts fused. TRELLIS.2: better shape, 33,904 loose pieces, a shell with holes after cleanup | Partly, proven | A cleanup that turns a shell into a solid (E11) |
| Rig (D4) | Joints measured by SkinTokens, weights by bone heat or by volume, carried pieces whole, arm welds cut | Joints pass on 4 of 5 characters. Stretched edges in the arm pose down 3 to 8 times on four characters; shield bend 24% of height to 0 | Works for arms and held things, proven | **Bipeds only.** No rig for a wolf, a dragon or wings in `make`. Cloth does not swing. No fingers |
| Motion (D7) | The director picks from the free library, captured motion and the trained model | 38 of 40 requests pass on library characters | Works, proven | **The trained model made 3 of 80 steps.** The product's motion is almost all library clips. Two-handed weapons move one hand |
| Paint (D8) | From the mesh's own colours, then projected views | Dwarf, elf and mage painted in their colours | Works, proven | The judge misreads details (the dwarf's braided beard) |
| Delivery (D9, D10) | Animated GLB in the bundle, plus sprites | Dwarf bundle: paint, 21 joints, 5 actions | Works, proven on one run | Knight's sprites are near black; cause not found. Sprites take about 9 minutes on a 197,000-triangle mesh |
| Judge | The 9B gates every stage and can send work back | In the fresh dwarf run it shipped "best available" with unmet checks at four stages | **Does not gate**, proven | A run that exits clean can still be a fail. The bundle does not say so |

## The three gaps in the method

**1. Nothing measures the whole chain.** The motion exam runs on library skeletons. The rig is checked in one test pose. No number says
"of ten briefs, this many came out right, in motion". The bent weapon was found by the owner's eye, not by a check. This is also what a
public release needs as proof.

**2. The judge does not stop a bad result.** At autonomy 3 it tries three times and ships. Its rig comment was the same sentence on every
character. A gate that always opens gives no signal.

**3. `make` builds bipeds only.** The vision says animals and dragons. The motion model animates creature skeletons from the library (the
final exam missed one creature case of sixteen), but no generated creature gets such a skeleton.

## The motion model: what is proven, what is a guess

| Miss | Proven | Guess |
| --- | --- | --- |
| New wording: 53% alone, gate 60% | Reading the sentence with the 9B first lifts it to 72%, so 19 points are wording | The frozen CLIP text encoder, trained on image captions, is weak on verbs. Not tested against another encoder |
| A skeleton never seen: the mannequin does not jump | The pelvis moves 0.001 to 0.007 of body height on every seed. Dropping the 40 finger joints fixed the jump and broke the strike | How the skeleton is fed to the network. No experiment isolates it |
| Turns slide | 91% of training turns pass the rule; 5 of 6 samples never lift a foot | Unknown |
| More training | The exam was flat from step 40,000 to 130,000 | None needed: more steps on this recipe will not help |

So "is it the architecture?" is answered only for bending (no). For these three misses it is open.

## Options

| Gap | Option | Cost | What it gives |
| --- | --- | --- | --- |
| Whole chain | **A. Ten-brief exam with measured checks** (rigid pieces, stretch, foot slide, brightness) and one picture sheet a run | About 3 hours of GPU a pass (13 minutes a make), a day to build | The proof for a release, and it shows where to work next. **Recommended first** |
| Judge | B. The bundle says "delivered with N unmet checks"; the rig judge gets the weld report and the stretch number | Half a day, no GPU | A clean exit means what it says |
| Weapons, shields | C. Props made on their own and attached (E10) | A day, makes only | Solid by construction; removes the shield-on-thigh case |
| Creatures | D1. Use the rigger's own skeleton and weights for any shape and let the model drive it. D2. Fit a family template (quadruped, winged) | Unknown; D1 needs a week of trials | Animals and dragons from text. Unproven either way |
| Cloth | E. Two or three follow-through bones baked into each action (E12) | Two days | Capes and robes that swing |
| New wording | F1. Ship "reader + model" as the product and publish 72%. F2. Train on paraphrases the 9B writes. F3. Swap the text encoder | F1 none; F2 one retrain (hours not sized yet); F3 a retrain plus code | F1 is honest today; F2 is the cheapest real gain; F3 is the architecture test |
| Unseen skeletons, turns | G. Small experiments first, sized after A | Not sized | A root cause in place of a guess |

## What looks redundant

- **T1** (part finder) and **T3** (critic) are parked and nothing in the working chain uses them.
- **Sprites** are required for every character and are the slowest delivery step. A GLB user does not need them.
- **More training steps** on the current recipe.

## For Hugging Face

The motion model can be published with an honest card today (44 of 52 known, 53% new wording alone, 72% with the reader). The claim
"text to an animated character" cannot, until option A exists and passes.
