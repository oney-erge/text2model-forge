# Training-data survey: what exists and what we may train on

5 December 2026. This document covers the motion, rigging and 3D-asset data that could train the Forge's learned
models:

- **T1:** anatomy, rigging and parts;
- **T2:** text to motion;
- **T3:** the motion critic.

For each dataset it gives the size, how well known the dataset is, what it is good for, the conversion it needs,
its licence and a verdict. The verdict answers one question: **may weights trained on it ship in the Forge?** The
Forge is Apache-2.0 and public, so any weights we ship can end up in someone's commercial product.

**Where things are.**

- The registry is `resources/registry/datasets.json`, the source of truth. Edit verdicts there, never in the
  tables.
- The script is `python -m text2model_forge.learn.dataset_survey all`. It refreshes citations, downloads and
  stars, scans every licence page and card for training restrictions, searches Hugging Face and GitHub for
  datasets we don't list yet, and rewrites the tables below.
- The script never changes a verdict. It marks an entry `⚠ review` when it finds stricter terms than recorded,
  or a permissive licence we were hoping for.

**This is not legal advice.** It records what the licences say and what courts have decided so far. Before a
commercial release, have a lawyer check the training set.

## The rule we follow

| Verdict | Meaning | What we do |
| --- | --- | --- |
| ✅ Yes | CC0, CC BY, MIT/Apache, ODC-BY or explicit commercial permission; no ML restriction | Train and ship, with attribution where required |
| ✅ Per item | A collection whose items carry their own licences | Train only on items whose own licence is permissive. Drop Mixamo-rigged items (joint names) |
| 💲 Paid licence | A licence covering training can be bought | Only if the owner buys it |
| ❔ Unclear: ask | No licence found, or contradictory terms | Ask the authors in writing first |
| 🟡 Research only | Non-commercial or academic terms, without an outright ML ban | Internal experiments at most; never in shipped weights |
| ⛔ No | Terms bar ML training, no rights at all (ripped assets), or derived from such data | Never use |

The owner's direction (5 December): avoid anything whose terms say "no training". We don't want to deal with it,
and the repository never says we used it.

## What the law says, briefly

It is often said that training is legal because the data is not redistributed. That is partly true, for copyright
in some countries. But there are two separate questions, and the second is why we still follow each licence.

**1. Copyright: may the owner stop us copying their data into training?** The answer depends on the country, and
is still unsettled.

- **United States: fair use, decided case by case.**
  - In 2025 two district courts found training on lawfully obtained books to be fair use: *Bartz v. Anthropic*
    (June 2025) and *Kadrey v. Meta* (June 2025, narrowly).
  - In *Bartz*, keeping pirated copies was not fair use, and the case settled for $1.5 billion.
  - The first appeals-court ruling, *Thomson Reuters v. Ross* (Third Circuit, 29 September 2026), **rejected**
    fair use. The tool was non-generative and was built to substitute for the source.
  - So "it's only training" is not a rule. The weakest case is a model that competes with the data's own market,
    and a text-to-motion model does compete with mocap libraries. No appeals court has yet ruled on generative
    training.
- **United Kingdom.** *Getty Images v. Stability AI* (High Court, 4 November 2025) held that trained weights are
  not an "infringing copy" of the images; an appeal was allowed in December 2025. The UK's text-and-data-mining
  exception covers non-commercial research only.
- **EU and Japan.**
  - The EU allows text and data mining for research (DSM Directive, Article 3). Anyone else may mine too
    (Article 4), unless the rights holder has opted out in machine-readable form.
  - Japan's Article 30-4 is broad.
  - We have not re-checked these two in this survey.
- **Creative Commons' position.** A CC licence does not apply where an exception or fair use already allows the
  use. On that view, CC BY-NC data could be trained on in the US without the NC condition applying. That is
  CC's view, not a court's, and we do not rely on it for weights we ship.

**2. Contract: did we agree not to?** Registering or clicking "I agree" to download a dataset is a contract.
AMASS, Motion-X, MotionMillion, BONES-SEED and a Mixamo account all work this way.

- Courts are split on whether copyright law overrides such terms. *Reddit v. Anthropic* (N.D. Cal.) let contract
  claims go ahead; *X Corp. v. Bright Data* found them pre-empted.
- The safe assumption is that **terms we accepted bind us, whatever fair use says.**
- That is why AMASS is a ⛔ here and not a 🟡: its licence says it "prohibits the use of the Dataset to train
  methods/algorithms/neural networks/etc. for commercial use of any kind".
- Mixamo's terms bar using its content to "create, train, test, or otherwise improve any machine learning
  algorithms or artificial intelligence systems".

**What this means for us.**

- Train shipped models only on ✅ data.
- 🟡 data may inform internal experiments, but its weights never ship.
- ⛔ data is never downloaded for training.
- Keep the attribution file (`ATTRIBUTION.md`) for every dataset, as the curation plan requires.

Sources:

- [Third Circuit, *Thomson Reuters v. Ross*](https://www.ballardspahr.com/insights/alerts-and-articles/2026/10/third-circuit-addresses-fair-use-in-ai-training-but-leaves-generative-ai-questions-unresolved)
- [2026 case round-up](https://www.nortonrosefulbright.com/en/knowledge/publications/ce8eaa5f/ai-in-litigation-series-an-update-on-ai-copyright-cases-in-2026)
- [*Getty v. Stability* (UK)](https://cms.law/en/gbr/publication/artificial-intelligence-and-copyright-case-tracker/united-kingdom-getty-images-us-inc-ors-v-stability-ai-ltd2)
- [Creative Commons on AI training](https://creativecommons.org/using-cc-licensed-works-for-ai-training-2/)
- [Contract pre-emption, *Reddit v. Anthropic*](https://www.crowell.com/en/insights/client-alerts/northern-district-of-california-court-holds-state-tort-and-contract-claims-not-preempted-by-federal-copyright-act-remands-reddit-v-anthropic-to-state-court)
- [AMASS licence](https://amass.is.tue.mpg.de/license.html)
- [Mixamo Additional Terms](https://wwwimages2.adobe.com/content/dam/cc/en/legal/servicetou/Mixamo-Addl-Terms-en_US-20210623.pdf)
- [Community list of motion datasets and their commercial status](https://github.com/Shimingyi/awesome-animation-datasets)

## What to use, per model

| Model | Use now (✅) | After a check | Gap |
| --- | --- | --- | --- |
| **T2** text to motion | CMU and ACCAD (in D1.1); **100STYLE** (about 22 h of styled locomotion); AIST++ motion annotations (dance, no video or music); SAM (about 9 h BVH); Adult2Child and the Environment-aware Motion Matching data (small); **RoboMoCap** (200+ h, CC BY 4.0, confirmed 7 December: BVH only, never its SMPL-X fits); Quaternius and **Mesh2Motion** CC0 animations (Mesh2Motion's human set includes sword attacks, hit reactions and deaths); animated Objaverse objects per item | BONES-SEED (71K motions; custom licence; ask whether we qualify); KIT-ML (no licence stated) | Large captioned sets (HumanML3D, Motion-X, MotionMillion, RoMo) are all non-commercial or AMASS-based. Our own capture fills specific actions |
| **T3** critic | The T2 data plus code-made corruptions (D3) | same as T2 | none beyond T2's |
| **T1** rigging and parts | Articulation-XL2.0 and Rig-XL (Objaverse part) **per item**: permissive object licences, no Mixamo rigs; Quaternius, Kenney and Poly Pizza rigged characters; fused props (procedural, Quaternius CC0 weapons, Google Scanned Objects) | Anymate (230K; no dataset licence); HumanRig; TailorRig | Mechanical articulations: PartNet-Mobility is non-commercial |
| **Animals and creatures** | **Mesh2Motion** (CC0, hand-keyed: dragon, bird, fox, horse, snake, spider, shark, kaiju); Quaternius CC0 animals and monsters (dragons included); **Sketchfab** animated models, CC0 and CC BY only, no NoAI tag (hundreds of dragons, wolves, horses, dinosaurs); animal objects in Objaverse per item; then retargeting by body-part roles and D6 v3 variation (`data-curation-plan.md` 11A item 13) | QuadFM (11,784 captioned quadruped clips; still "released soon" on 7 December); Truebones Zoo (paid; terms silent on ML: ask in writing); CGTrader listings without "No AI" (paid) | No large permissive animal *mocap* exists, and the artist animations above are the substitute: resemblance, not biomechanics. The Unity Asset Store is ⛔ (its EULA bars AI training). MANN dog is non-commercial; DeformingThings4D and AnimalML3D are ⛔ |

**Letters to send** (the ❔ rows worth the most). **On hold**: the owner decides when (5 December). Until then,
train only on ✅ rows.

- RoboMoCap: confirm the licence.
- Bones Studio: does an Apache-2.0 tool qualify for BONES-SEED?
- KIT (H2T): the KIT-ML licence.
- Anymate: the dataset licence.
- Truebones: may the Zoo be used to train a model?
- QuadFM: the release licence.

## The tables

The tables are generated from `resources/registry/datasets.json`.

- **Known:** citations of the dataset's paper (Crossref; OpenAlex or Semantic Scholar as fallbacks; arXiv-only papers often have none), Hugging Face downloads per month, and
  GitHub stars.
- **For:** the Forge models it can feed.
- **Fit:**
  - `direct`: our readers already handle it;
  - `convert`: needs a format or skeleton conversion (SMPL, FBX or glTF to a Forge rig);
  - `derive`: needs extraction (pose from video, or rig labels from meshes).

<!-- survey:tables:start -->

*82 datasets; ✅ Yes 21, ✅ Per item 10, 💲 Paid licence 3, ❔ Unclear: ask 12, 🟡 Research only 23, ⛔ No 13. Registry updated 2026-12-24, refreshed 2026-12-05.*

### Human motion

| Dataset | Data | Size | Known | For | Fit | Licence | Train & ship in the Forge? | Why |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [100STYLE](https://ianxmason.github.io/100style/) | Optical mocap BVH, 100 locomotion styles, phase labels | ~4M frames, 810 clips (~22 h) | 90 cites | T2, T3 | direct | CC BY 4.0 (project page) | ✅ Yes | CC BY 4.0 on the project page; confirm the Zenodo record shows the same before download. Best permissive source of styled locomotion. |
| [ACCAD Open Motion Project](https://accad.osu.edu/research/motion-lab/mocap-system-and-data) | Optical mocap, BVH | ~300 files, 3 performers (+ figure sets) | — | T2, T3 | direct | CC BY 3.0 | ✅ Yes | CC BY; attribution in ATTRIBUTION.md. In use (D1.1). |
| [Adult2Child](https://zenodo.org/records/4079507) | Mocap of adults acting as children (style) | 973 clips (~3.1 h) | — | T2 | direct | CC BY 4.0 (Zenodo record 4079507) | ✅ Yes | Confirmed at the source 6 December 2026: Zenodo Rights CC BY 4.0 (Kinder-Gator 2.0). Children's motion: rare. |
| [AIST++](https://google.github.io/aistplusplus_dataset/factsfigures.html) | SMPL fits + 3D keypoints of dance from multi-view video, 10 genres | 1,408 sequences (~5.2 h) | 615 cites, ★391 | T2 | convert | Annotations CC BY 4.0 (Google); videos and music under AIST Dance Video DB terms | ✅ Yes | Use the motion annotations only; never the videos or music. SMPL fits need conversion to a Forge rig without the SMPL model files. |
| [CMU Graphics Lab Motion Capture Database](http://mocap.cs.cmu.edu/) | Optical mocap, ASF/AMC skeletons, trial descriptions | 2,605 trials, 144 subjects (~9 h) | — | T2, T3 | direct | Free for research and inside commercially sold products; no resale of the data | ✅ Yes | Terms allow use in commercial products; no ML restriction. In use (D1.1). |
| [Environment-aware Motion Matching data](https://zenodo.org/records/17220516) | Locomotion mocap among obstacles | 60 clips (~0.85 h) | 4 cites | T2 | direct | CC BY 4.0 (Zenodo record 17220516, data only) | ✅ Yes | Confirmed at the source 6 December 2026: Zenodo Rights CC BY 4.0 for the data (the website is CC BY-SA). |
| [Full Body Motion Capture of Single Individuals Following External Perturbations from Different Directions](https://doi.org/10.5281/zenodo.10512652) | Optical marker mocap (C3D, 200 Hz) of people pushed at the shoulder with a pole, with the push force | 21 people, 60 pushes each (5 directions, 3 strengths), 1.2 GB | — | T2, T3 | convert | CC BY 4.0 (Zenodo record 10512652) | ✅ Yes | Real answers to a push, with its moment and direction: our hits were flinches laid over standing people, and staggers of 14 people. Read by forge_motion.pushes. |
| [HDM05 (MPI)](https://resources.mpi-inf.mpg.de/HDM05/) | Optical mocap C3D/ASF/AMC, 70 motion classes | ~1,500 clips, 5 actors (~3 h) | — | T2, T3 | direct | CC BY-SA 3.0 | ✅ Yes | CC BY-SA: share-alike may reach adapted data we redistribute. Dropped from D2.1 on 6 December 2026: the host returns HTTP 403 for every page and file, also in a browser; record doi:10.17616/R38P9K. |
| [Multimodal dataset of 37 Kyokushin karate athletes](https://doi.org/10.6084/m9.figshare.12315629) | Optical marker mocap with solved segment origins (C3D), one and two people | 1,411 files, 3,229 kicks and punches, 9.9 GB | — | T2, T3 | convert | CC0 1.0 (figshare licence field; the parent collection is tagged CC BY 4.0, so it is credited) | ✅ Yes | Named kicks and punches by children and adults, and in the two-person files how the other one blocks them. Read by forge_motion.karate; the answers to a punch are too small to use. |
| [RoboMoCap](https://huggingface.co/datasets/BitRobot/robomocap) | Optical marker mocap + egocentric cameras, whole body | 200+ h, 14 subjects, 291 task protocols; ~5 TB with video | — | T2, T3 | convert | CC BY 4.0 (Hugging Face card licence field and License section; not gated) | ✅ Yes | Confirmed at the source 7 December 2026: the card says CC BY 4.0 and the dataset is not gated. Take each session's raw/mocap/Body0.bvh (and the description text) only; never the SMPL-X or MANO fits, whose body models bar training. 286 of 5,896 BVH files reportedly have an all-zero skeleton: the gate drops them. In use since December: 10,267 clips, our largest source, and since 23 December also the tasks first set aside (dodge, lie down, get up, stagger, two-handed swings). |
| [SAM (spatial-audio-driven motion)](https://huggingface.co/datasets/JimSYXu/SAM) | Vicon mocap C3D/BVH at 120 fps + spatial audio | >9 h | 160 HF dl/mo | T2, T3 | direct | CC BY 4.0 (dataset card licence field) | ✅ Yes | Confirmed at the source 6 December 2026: the Hugging Face card's licence field is cc-by-4.0. Take the BVH only. |
| [Touché: data-driven interactive sword fighting (University of Bath)](https://doi.org/10.15125/BATH-00754) | Mocap solved to a game skeleton (CSV, 30 fps): a fighter guards with a two-handed sword | 30 files, 14 minutes, one fighter, 78 MB | — | T2, T3 | convert | CC BY 4.0 (the record's licence field for animation_data.zip) | ✅ Yes | Real parries, high, low and to both sides, and the wait on guard: our blocks came from karate and from two hand-made packs. Guards only, no attacks. Read by forge_motion.guards; the skeleton is left-handed and its rest pose is not given. |
| [AnimationGPT (CMP combat motions)](https://github.com/Shimingyi/awesome-animation-datasets) | Game-style combat motions + text | 15k clips (~26.4 h) | — | T2 | convert | Not specified (repository MIT) | ❔ Unclear: ask | Source of the motions and their rights unclear. |
| [BONES-SEED (Bones Studio)](https://huggingface.co/datasets/bones-studio/seed) | Studio mocap, SOMA and Unitree G1 formats | 71,132 motions (+71,088 mirrored), 522 actors (~144 h) | 20.1k HF dl/mo | T2, T3 | convert | Gated custom BONES-SEED License: academic research and qualifying startups; commercial licence separate | ❔ Unclear: ask | Large, clean and recent; terms are a custom gated licence. Read LICENSE.md and ask licensing@bones.studio whether an open-source tool qualifies. |
| [Edinburgh locomotion (Holden et al.)](https://theorangeduck.com/page/deep-learning-framework-character-motion-synthesis-and-editing) | Locomotion mocap BVH | 47 clips (~0.3 h) | 2 cites | T2 | direct | none stated at the source | ❔ Unclear: ask | Checked 6 December 2026: the official page states no terms, and the archive bundles other labs' mocap. Not used; CMU and HDM05 come from their own sources. |
| [KIT Motion-Language](https://motion-annotation.humanoids.kit.edu/dataset/) | Mocap (KIT Whole-Body DB) + crowd-sourced sentences | 3,911 motions, 6,278 texts (~11 h) | 334 cites | T2 | convert | Not stated on the download page | ❔ Unclear: ask | Classic benchmark without a stated licence; the KIT database host did not resolve on 2026-12-05. Ask KIT H2T. |
| [OpenT2M](https://arxiv.org/abs/2603.18623) | Motion from video + text | >1M sequences (~2,800 h) | 4 cites | T2 | convert | Not found; sources include 3DPW and Ego-Exo4D (restricted) | ❔ Unclear: ask | Likely inherits non-commercial terms from its video sources. |
| [Bandai Namco Research Motiondataset 1+2](https://github.com/BandaiNamcoResearchInc/Bandai-Namco-Research-Motiondataset) | Studio mocap BVH, actions in many styles | ~3,100 clips (~3.9 h), 3 actors | ★3.4k | T2 | direct | CC BY-NC 4.0 (repository README; some press says NC-ND) | 🟡 Research only | Non-commercial. |
| [BEAT / BEAT2](https://github.com/PantoMatrix/PantoMatrix) | Speech + full-body gesture mocap | ~76 h, 30 speakers | 178 cites | T2 | convert | Non-commercial (BEAT); BEAT2 contradictory (Apache-2.0 claims vs CC BY-NC-SA) | 🟡 Research only | Treat as non-commercial until the authors resolve the conflict. |
| [Embody 3D (Meta)](https://github.com/Shimingyi/awesome-animation-datasets) | Multi-person body, hand and face motion | ~500 h, 9,151 clips | — | T2 | convert | Meta non-commercial research licence | 🟡 Research only | Non-commercial. |
| [FineDance](https://github.com/THUSIGSICLAB/FineDance) | Dance mocap (FBX, SMPL) + music | 14.6 h (7.7 h public), 22 genres | 94 cites, ★5 | T2 | convert | Non-commercial scientific research licence | 🟡 Research only | Non-commercial. |
| [HiPHI (Noitom)](https://github.com/Shimingyi/awesome-animation-datasets) | High-precision inertial/optical mocap | ~309 h, 18k clips | — | T2 | convert | ModalityNet Open Research License v1.0 (non-commercial) | 🟡 Research only | Non-commercial research licence. |
| [Human3.6M](http://vision.imar.ro/human3.6m/) | Mocap + video, 17 scenarios | 3.6M poses, 11 subjects (~2.9 h mocap) | 4.2k cites | T2 | convert | Academic licence; commercial licence on request | 🟡 Research only | Academic only. |
| [HumanAct12](https://ericguo5513.github.io/action-to-motion/) | Action-labelled 3D poses | 1,191 clips, 12 actions | — | T2 | convert | Academic research only | 🟡 Research only | Academic only. |
| [HUMOTO (Adobe Research)](https://github.com/Shimingyi/awesome-animation-datasets) | Human-object interaction mocap | 735 clips (~2.2 h) | — | T2 | convert | Adobe Research License v1.1 (commercial on request) | 🟡 Research only | Research licence. |
| [Inter-X](https://github.com/Shimingyi/awesome-animation-datasets) | Two-person interaction mocap + text | 11k clips (~37.5 h) | 143 cites | T2 | convert | Research use only | 🟡 Research only | Research only. |
| [InterHuman (InterGen)](https://github.com/tr3e/InterGen) | Two-person interaction mocap + text | 7,779 interactions (~20.9 h) | 148 cites, ★335 | T2 | convert | CC BY-NC-SA 4.0; redistribution prohibited | 🟡 Research only | Non-commercial. |
| [LaFAN1 (Ubisoft La Forge)](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) | Studio mocap BVH, locomotion and actions | 77 sequences, 496,672 frames (~4.6 h), 5 subjects | 296 cites, ★1.7k | T2, T3 | direct | CC BY-NC-ND 4.0 | 🟡 Research only | Non-commercial, no derivatives. |
| [Motion-X / Motion-X++](https://github.com/IDEA-Research/Motion-X) | Whole-body SMPL-X motion from video + text | 81.1K sequences (Motion-X), 120.5K (++) | 47 cites, ★908 | T2 | convert | CC BY-NC-SA 4.0 annotations + each sub-dataset's licence; form-gated | 🟡 Research only | Non-commercial, and sub-datasets (AMASS, GRAB, HuMMan) add their own restrictions. |
| [MotionMillion](https://huggingface.co/datasets/InternRobotics/MotionMillion) | Motion extracted from web video + text | ~2M sequences (~2,000 h) | 29 cites, 908 HF dl/mo | T2 | convert | CC BY-NC-SA 4.0; gated | 🟡 Research only | Largest open text-motion set; non-commercial. |
| [Motorica Dance](https://github.com/Shimingyi/awesome-animation-datasets) | Dance mocap | 121 clips (~6 h) | — | T2 | direct | Motorica terms of use (non-commercial) | 🟡 Research only | Non-commercial. |
| [NTU RGB+D 120](https://rose1.ntu.edu.sg/dataset/actionRecognition/) | Kinect skeletons + RGB-D video, 120 actions | 114,480 samples | 1.7k cites | T3 | derive | Research use only (registration) | 🟡 Research only | Research only; Kinect skeletons are noisy. |
| [RoMo (+ RoMo Hands)](https://romodataset.github.io/) | Motion + text | 813,938 sequences (~1,238 h) | — | T2 | convert | CC BY-NC 4.0 | 🟡 Research only | Non-commercial. |
| [Seamless Interaction (Meta)](https://github.com/Shimingyi/awesome-animation-datasets) | Dyadic conversation video + body/face motion | ~4,000 h | — | T2 | derive | CC BY-NC 4.0 | 🟡 Research only | Non-commercial; conversational gestures only. |
| [SFU Motion Capture Database](http://mocap.cs.sfu.ca/) | Optical mocap BVH/C3D | ~30 subjects × 12 categories | — | T2 | direct | 'Free for research purposes'; 'cannot be used for commercial products or resale' | 🟡 Research only | Explicitly not for commercial products. |
| [SnapMoGen](https://github.com/Shimingyi/awesome-animation-datasets) | Mocap + expressive captions | 20k clips (~43.7 h) | 10 cites | T2 | convert | Snap Inc. non-commercial licence | 🟡 Research only | Non-commercial. |
| [ZeroEGGS (Ubisoft)](https://github.com/ubisoft/ubisoft-laforge-ZeroEGGS) | Speech + gesture mocap, 19 styles | 67 clips (~2.2 h) | 101 cites, ★434 | T2 | direct | CC BY-NC-ND 4.0 | 🟡 Research only | Non-commercial, no derivatives. |
| [AMASS](https://amass.is.tue.mpg.de/license.html) | SMPL fits of 15+ mocap datasets | 11,000+ motions (~41.5 h) | 1.4k cites | T2 | convert | MPI non-commercial scientific research licence; registration | ⛔ No | Licence text: 'prohibits the use of the Dataset to train methods/algorithms/neural networks/etc. for commercial use of any kind'. Commercial licence via ps-license@tue.mpg.de. |
| [BABEL](https://babel.is.tue.mpg.de/) | Frame-level action labels on AMASS | ~43.5 h, 250+ action categories | 222 cites | T2, T3 | convert | MPI non-commercial; motions under AMASS terms | ⛔ No | Built on AMASS. |
| [HumanML3D](https://github.com/EricGuo5513/HumanML3D) | AMASS + HumanAct12 motions with crowd-sourced captions | 14,616 motions, 44,970 texts (~28.6 h) | 740 cites, ★1.6k | T2 | convert | Captions and code MIT; motions under AMASS/HumanAct12 terms | ⛔ No | The standard benchmark, but every motion comes from AMASS, which bars training for commercial use. |

### Animal and creature motion

| Dataset | Data | Size | Known | For | Fit | Licence | Train & ship in the Forge? | Why |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Blender Studio open movie production files](https://studio.blender.org/) | Production .blend files with rigs and shot animation (Sintel's dragon, Spring's creatures, Big Buck Bunny's animals) | several films; creature shots per film | — | T1, T2 | derive | CC BY (Sintel 3.0, Spring 4.0); some projects CC BY-SA or CC BY-ND (Agent 327) | ✅ Yes | Artist-quality creature animation under CC BY. Check each film's licence; never ND or SA projects. Access may need a Blender Studio subscription and old Blender versions: lower priority than Mesh2Motion and Sketchfab. |
| [Mesh2Motion animation library](https://github.com/Mesh2Motion/mesh2motion-assets) | Hand-keyed animations on one rig per type: dragon, bird, fox (cat, dog, horse, panda meshes), horse, snake, spider, shark/whale, kaiju/T-rex, human (~200 clips, some from Quaternius) | ~280 clips (dragon 12, fox 21, horse 14, spider 11, kaiju 10, bird 9, snake 8, shark 7, human ~200) | — | T1, T2, T3 | convert | CC0 1.0 (assets repository LICENSE; code MIT) | ✅ Yes | CC0, hand-keyed by the author, and covers exactly our creature gap: the dragon walks, takes off, flaps, glides, lands, roars, breathes fire, attacks, is hurt and dies. One rig per type, so every clip is a seed for retargeting, not volume. In use (8 December): every creature rig in D6 v3 and its fills, the kaiju, the iguana (lizard set), the human library (D7 characters) and 32 rigged meshes (D4 Source C). Excluded: the share-alike mesh variants (bunny, jay, sintel, sophia), and the 42 human clips that are benchmark rig 2's performances (Quaternius UAL volume 1; evaluation only, data plan rule 1.3, enforced by verify). |
| [Quaternius animated packs (animals, monsters, characters)](https://quaternius.itch.io/lowpoly-animated-animals) | Rigged low-poly FBX/glTF with walk/run/idle/attack/death clips | dozens of rigs, ~5–15 clips each | — | T1, T2, T3 | convert | CC0 | ✅ Yes | Public domain; the main permissive source of non-human motion. (The Universal Animation Library stays evaluation-only by our choice.) |
| [Animated Objaverse / Objaverse-XL assets](https://huggingface.co/datasets/allenai/objaverse) | Rigged, animated user models (all families) | ~16,190 clips (~21 h) per community count | — | T1, T2 | convert | Per object (CC BY, CC0, some NC/SA); metadata ODC-BY | ✅ Per item | Use objects whose own licence is CC0/CC BY, and drop Mixamo-rigged ones (joint names). |
| [Sketchfab downloadable animated models (CC0 / CC BY only)](https://sketchfab.com/licenses) | Artist-made rigged and animated models of every kind, downloaded through the Sketchfab API | searched 7 Dec: dragon 600+, dinosaur 600+, wolf 501, horse 253, griffin 48, wyvern 29 animated and downloadable | — | T1, T2, T3 | convert | Per model; about 88% of the creature results are CC BY. NoAI tag: the uploader opts out of AI datasets | ✅ Per item | Use only CC0 and CC BY models that carry no NoAI tag and no Mixamo rig (joint names); drop NC, ND, SA and 'Free Standard'. Keep each model's author and URL for ATTRIBUTION.md. Download needs the owner's Sketchfab API token; re-read the Sketchfab terms before the first bulk download. |
| [UniML3D](https://huggingface.co/datasets/Linzhan/UniML3D) | Captioned clips on many skeletons; subsets objaverse / mixamo / truebones | ~13,769 clips on ~7,430 skeletons | — | T2 | convert | Mixed: objaverse subset per object; mixamo and truebones subsets carry those vendors' terms; captions ODC-BY | ✅ Per item | Only the objaverse subset, per object (32-hex Sketchfab ids resolvable; 24-hex ids not). The other subsets are refused in code. |
| [DogML (T2QRM)](https://arxiv.org/abs/2603.24021) | Dog/quadruped motion + text | not stated | — | T2 | convert | Not found | ❔ Unclear: ask | No licence found. |
| [QuadFM](https://github.com/GaoLii/QuadFM) | Quadruped motion + text | 11,784 clips, 35,352 descriptions | ★18 | T2 | convert | Not yet released | ❔ Unclear: ask | Exactly our gap (captioned quadruped motion). The repository is Apache-2.0, which covers the code; the data licence comes with the release. Recheck then. |
| [Truebones Zoo](https://truebones.gumroad.com/l/skZMC) | Animal rigs + mocap/keyframe animations, 70+ species | 1,219 clips (~1.4 h) | — | T1, T2 | convert | Paid pack (~US$99); 'royalty free, any purpose including commercial and research'; no resale or redistribution | ❔ Unclear: ask | Terms found are silent on ML training; plan rule 1.1 bars it today. Only with Truebones' written OK. |
| [MANN dog mocap (AI4Animation)](https://github.com/sebastianstarke/AI4Animation) | Dog optical mocap BVH | 51 clips (~0.5 h) | 252 cites, ★9.0k | T2 | direct | CC BY-NC 4.0 (secondary sources) | 🟡 Research only | Non-commercial per the sources found; no licence in the original download seen. |
| [AnimalML3D (OmniMotionGPT)](https://arxiv.org/abs/2311.18303) | Animal motion + captions | 1,240 motions, 3,720 texts, 36 animals | 30 cites | T2 | convert | Motions from DeformingThings4D | ⛔ No | Inherits DeformingThings4D. |
| [DeformingThings4D](https://github.com/rabbityl/DeformingThings4D) | Animated meshes (humanoids from Mixamo, animals) | 1,972 sequences (1,772 animal, 200 humanoid) | 197 cites, ★370 | T1, T2 | convert | Non-commercial terms of use; characters from Adobe Mixamo | ⛔ No | Non-commercial and built on Mixamo content. |

### Rigged and skinned 3D assets

| Dataset | Data | Size | Known | For | Fit | Licence | Train & ship in the Forge? | Why |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Kenney asset packs](https://kenney.nl/support) | Low-poly models, a few rigged/animated characters | thousands of assets | — | T1, props | convert | CC0 | ✅ Yes | Public domain. |
| [Articulation-XL2.0](https://huggingface.co/datasets/Seed3D/Articulation-XL2.0) | Rigged meshes with skeletons + skin weights, from Objaverse-XL | 48K+ models | 25 cites, 2.7k HF dl/mo | T1 | derive | Annotations CC BY 4.0; each mesh under its Objaverse-XL licence | ✅ Per item | Filter to permissive object licences, and drop Mixamo-rigged items (mixamorig joints; 707 of 1,997 in the test split). Converter enforces the Mixamo check. |
| [OpenGameArt 3D](https://opengameart.org/) | Game assets, some rigged/animated | thousands of 3D entries | — | T1, T2, props | convert | Per asset: CC0, CC BY, CC BY-SA, GPL… | ✅ Per item | Prefer CC0/CC BY; avoid GPL for weights. |
| [Poly Pizza](https://poly.pizza/) | Low-poly models (some animated) | ~10K models | — | T1, props | convert | Per model: CC0 or CC BY | ✅ Per item | Keep the per-model credit. |
| [Rig-XL + VRoid (UniRig)](https://github.com/VAST-AI-Research/UniRig) | Rigged models from Objaverse(-XL); 2,061 VRoid Hub characters | 14K+ models | 21 cites, ★2.5k | T1 | derive | Repository MIT; assets per Objaverse object; VRoid models under each model's VRoid Hub conditions | ✅ Per item | Objaverse part per object; skip the VRoid subset (per-model conditions often restrict use). |
| [3DBiCar (RaBit)](https://gaplab.cuhk.edu.cn/projects/RaBit/) | Biped cartoon characters, topology-consistent | 1,500 models | 28 cites | T1 | derive | Not checked | ❔ Unclear: ask | Not checked online yet. |
| [Anymate](https://github.com/yfde/Anymate) | Rigged/skinned assets from Objaverse-XL | 230K assets | 11 cites, ★144 | T1 | derive | Dataset licence not stated; assets inherit Objaverse-XL per-object terms | ❔ Unclear: ask | Largest rigging set; no dataset licence found. Per-item at best, with the Mixamo-rig check. |
| [HumanRig](https://c8241998.github.io/HumanRig/) | AI-generated T-pose humanoid meshes on one skeleton | 11,434 meshes | 18 cites | T1 | derive | Not found | ❔ Unclear: ask | No licence found; meshes come from a generator whose terms also matter. |
| [TailorRig human-mix](https://huggingface.co/tencent/TailorRig) | Humanoids with garment chains | ~38K | — | T1 | derive | Unverified | ❔ Unclear: ask | Read the terms before use (registry note since 2 December). |
| [Adobe Mixamo (and Mixamo-rigged meshes)](https://wwwimages2.adobe.com/content/dam/cc/en/legal/servicetou/Mixamo-Addl-Terms-en_US-20210623.pdf) | Characters, auto-rigs and animations | ~2,500 animations, ~100 characters | — | T1, T2 | convert | Mixamo Additional Terms (2021) | ⛔ No | Terms bar using Mixamo content to 'create, train, test, or otherwise improve any machine learning algorithms or artificial intelligence systems'. |
| [RigNet ModelsResource-RigNetv1](https://github.com/zhan-xu/RigNet) | Rigged characters ripped from video games (The Models Resource) | 2,703 models | ★1.5k | T1 | derive | No licence from the games' rights holders; code dual-licensed | ⛔ No | The models are game assets without the owners' permission. |
| [SMPL / SMPL-X / MANO body models](https://smpl-x.is.tue.mpg.de/modellicense.html) | Parametric body models | models, not data | 1.3k cites | — | reference | MPI non-commercial; commercial via Meshcapade | ⛔ No | Licence: 'prohibits the use of the Software to train methods/algorithms/neural networks/etc.' We don't need SMPL; it is why AMASS-family data is closed to us. |

### Static 3D shapes and scans

| Dataset | Data | Size | Known | For | Fit | Licence | Train & ship in the Forge? | Why |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Amazon Berkeley Objects (ABO)](https://amazon-berkeley-objects.s3.amazonaws.com/index.html) | Product models with materials | 7,953 models | 194 cites | props | convert | CC BY 4.0 | ✅ Yes | The ABO page states 'licensed under the Creative Commons Attribution 4.0 International Public License'. Static product models with materials: good props for fused statues. |
| [Google Scanned Objects](https://app.gazebosim.org/GoogleResearch/fuel/collections/Scanned%20Objects%20by%20Google%20Research) | High-quality scans of household items | 1,030 objects | 474 cites | props | convert | CC BY 4.0 | ✅ Yes | Props for fused statues; static only. |
| [Smithsonian Open Access 3D](https://www.si.edu/openaccess) | Museum scans | thousands of models | — | props | convert | CC0 (Open Access items) | ✅ Yes | Public domain items only (check each item's CC0 flag). |
| [Objaverse 1.0](https://huggingface.co/datasets/allenai/objaverse) | Sketchfab models with metadata (some rigged/animated) | 800K+ objects (~721K CC BY 4.0 per the card) | 998 cites | T1, props | derive | Per object (mostly CC BY; some CC0, NC, SA); collection ODC-BY 1.0 | ✅ Per item | Use the per-object licence field; drop NC/ND items and Mixamo-rigged ones. |
| [Objaverse-XL](https://huggingface.co/datasets/allenai/objaverse-xl) | Objects from GitHub, Thingiverse, Sketchfab, Polycam, Smithsonian | 10.2M objects | 210 cites, 7.1k HF dl/mo | T1, props | derive | Per object; metadata ODC-BY 1.0 | ✅ Per item | Per-object licences vary widely; skip GitHub files without a licence and the Polycam part (non-commercial, on request). |
| [PartNet-Mobility (SAPIEN)](https://sapien.ucsd.edu/) | Articulated objects with hinge/slider joints | 2,346 objects | 413 cites | T1 | derive | Research terms (ShapeNet-derived) | 🟡 Research only | Would suit the mechanical family; non-commercial. |
| [ShapeNet](https://shapenet.org/terms) | Categorised CAD models | ~51,300 models (ShapeNetCore) | — | props | convert | Terms of use: non-commercial research and education | 🟡 Research only | Non-commercial terms. |

### Video and image sources

| Dataset | Data | Size | Known | For | Fit | Licence | Train & ship in the Forge? | Why |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Kinetics-700](https://github.com/cvdfoundation/kinetics-dataset) | YouTube action clips | ~650K clips, 700 classes | 4.8k cites | T2 | derive | Annotations CC BY 4.0; videos stay under YouTube's terms | ⛔ No | Downloading YouTube videos breaks YouTube's terms; the annotations alone are useless to us. |
| [Pexels videos](https://www.pexels.com/terms-of-service/) | Stock video | millions | — | T2 | derive | Pexels Licence; terms prohibit data mining and automated collection, explicitly including machine-learning purposes, without permission | ⛔ No | Terms bar ML collection without Pexels' permission. |
| [Pixabay videos](https://pixabay.com/service/license-summary/) | Stock video | millions | — | T2 | derive | Content Licence; Pixabay's guide says content can't be used to train machine-learning models | ⛔ No | Pixabay states its content may not train ML models. |

### Commercial libraries

| Dataset | Data | Size | Known | For | Fit | Licence | Train & ship in the Forge? | Why |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Fab (Epic Games marketplace)](https://dev.epicgames.com/documentation/fab/licenses-and-pricing-in-fab) | Marketplace content, including the former Unreal Marketplace and Sketchfab store | very large | — | T1, T2 | convert | Standard licence (NoAI tag: no use in AI datasets or as AI inputs) or CC BY | ✅ Per item | CC BY listings are usable like Sketchfab's. Standard-licence listings: only those without the NoAI tag, and only after reading the current Standard licence text; until then, CC BY listings only. |
| [CGTrader animated models (licences without 'No AI')](https://www.cgtrader.com/pages/terms-and-conditions) | Paid rigged and animated models, including many animated dragons | thousands of animated creature listings | — | T1, T2 | convert | CGTrader terms permit machine-learning use unless the seller chose a 'No AI' licence (per CGTrader's announcement) | 💲 Paid licence | A paid way to buy artist creature animation cleared for training. Read the current terms and each listing's licence before buying; never 'Royalty Free No AI' or 'Editorial No AI'. |
| [Rokoko motion dataset (for AI)](https://www.rokoko.com/mocap/motion-dataset) | Studio and user mocap | 1.2M+ clips (10,000+ h) | — | T2, T3 | convert | Commercial licence; Rokoko says it is cleared for commercial training | 💲 Paid licence | The cleanest large option if a budget appears. |
| [Uthana motion data](https://uthana.com/solutions/data) | Studio mocap | 75,000+ clips | — | T2 | convert | Commercial licence available | 💲 Paid licence | Paid alternative. |
| [MoCap Online animation packs](https://mocaponline.com/pages/ai-usage-permit) | Commercial mocap packs | thousands of clips | — | T2 | direct | AI Usage Permit prohibits training AI/ML models on the files | ⛔ No | Explicit AI-training ban. |
| [Unity Asset Store packs](https://unity.com/legal/as-terms) | Paid and free animal, monster and dragon packs with animations | thousands of packs | — | T1, T2 | convert | Asset Store Terms of Service and EULA, section 3.8: no AI or ML training without express consent | ⛔ No | The EULA bars training on store assets, free ones included, unless the provider and/or Unity consent in writing. |

### First-party

| Dataset | Data | Size | Known | For | Fit | Licence | Train & ship in the Forge? | Why |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Forge procedural motion and fused props | Code-generated gaits, fused props, corruptions | unlimited | — | T1, T2, T3 | direct | First-party | ✅ Yes | Capped per plan (procedural ≤ 20% of an action's train windows). |
| Our own capture (phone video + pose estimation, or an inertial suit) | Motions we record ourselves | as much as we record | — | T2, T3 | derive | Ours (check the capture tool's terms on output ownership) | ✅ Yes | Fills gaps (in-place loops, idle variety, attacks) with no third-party terms. |

### Found by the script, not reviewed yet

*Top 40 of 126 by downloads or stars. The licence tag is what the host reports; read the terms before adding a row above.*

| Name | Host | Licence tag | Screen hint | Popularity | First seen |
| --- | --- | --- | --- | --- | --- |
| [hudsonburke/rat-hindlimb-mocap](https://huggingface.co/datasets/hudsonburke/rat-hindlimb-mocap) | huggingface | mit | ✅ Yes | 11.8k dl | 2026-12-05 |
| [codepawl/cmu-mocap-glb](https://huggingface.co/datasets/codepawl/cmu-mocap-glb) | huggingface | other | ❔ Unclear: ask | 9.3k dl | 2026-12-05 |
| [kehong/MoCapAnythingV2-data-sample](https://huggingface.co/datasets/kehong/MoCapAnythingV2-data-sample) | huggingface | other | ❔ Unclear: ask | 8.3k dl | 2026-12-05 |
| [EntVista/metrixel-cmu-mocap-clean](https://huggingface.co/datasets/EntVista/metrixel-cmu-mocap-clean) | huggingface | other | ❔ Unclear: ask | 3.3k dl | 2026-12-05 |
| [Tdongxu/A_Synchronized_Lower_Limb_AMG_sEMG_and_Mocap](https://huggingface.co/datasets/Tdongxu/A_Synchronized_Lower_Limb_AMG_sEMG_and_Mocap) | huggingface | cc-by-4.0 | ✅ Yes | 2.5k dl | 2026-12-05 |
| [Zhutengjie/human_motion](https://huggingface.co/datasets/Zhutengjie/human_motion) | huggingface | none | ❔ Unclear: ask | 1.8k dl | 2026-12-05 |
| [kehong/MoCapAnythingV2-data](https://huggingface.co/datasets/kehong/MoCapAnythingV2-data) | huggingface | other | ❔ Unclear: ask | 1.7k dl | 2026-12-05 |
| [codepawl/parkour-mocap-glb](https://huggingface.co/datasets/codepawl/parkour-mocap-glb) | huggingface | apache-2.0 | ✅ Yes | 1.6k dl | 2026-12-05 |
| [DenisKochetov/Diffusion4D-Animated-Mocap-7440](https://huggingface.co/datasets/DenisKochetov/Diffusion4D-Animated-Mocap-7440) | huggingface | other | ❔ Unclear: ask | 1.3k dl | 2026-12-05 |
| [neosapience/TA2.0_animation_dataset](https://huggingface.co/datasets/neosapience/TA2.0_animation_dataset) | huggingface | apache-2.0 | ✅ Yes | 1.3k dl | 2026-12-05 |
| [YaojieShen/hhtools_parkour_mocap](https://huggingface.co/datasets/YaojieShen/hhtools_parkour_mocap) | huggingface | apache-2.0 | ✅ Yes | 1.3k dl | 2026-12-05 |
| [human-motion-capture/OmniHuMo](https://huggingface.co/datasets/human-motion-capture/OmniHuMo) | huggingface | none | ❔ Unclear: ask | 984 dl | 2026-12-05 |
| [microsoft/mocapact-data](https://huggingface.co/datasets/microsoft/mocapact-data) | huggingface | cdla-permissive-2.0 | ❔ Unclear: ask | 853 dl | 2026-12-05 |
| [chadfaulk/A_PROBE_HUMAN_MOTION_DATA_FOR_HUMANOID_CONTROL](https://huggingface.co/datasets/chadfaulk/A_PROBE_HUMAN_MOTION_DATA_FOR_HUMANOID_CONTROL) | huggingface | cc0-1.0 | ✅ Yes | 719 dl | 2026-12-05 |
| [datapointai/text-2-video-human-preferences-motion](https://huggingface.co/datasets/datapointai/text-2-video-human-preferences-motion) | huggingface | cc-by-4.0 | ✅ Yes | 714 dl | 2026-12-05 |
| [AmmarkoV/MocapNET-CMUBVH-Dataset](https://huggingface.co/datasets/AmmarkoV/MocapNET-CMUBVH-Dataset) | huggingface | afl-3.0 | ❔ Unclear: ask | 655 dl | 2026-12-05 |
| [introvoyz045/mocap-infra-0828-trial22223](https://huggingface.co/datasets/introvoyz045/mocap-infra-0828-trial22223) | huggingface | none | ❔ Unclear: ask | 629 dl | 2026-12-05 |
| [ohad204/human-motion](https://huggingface.co/datasets/ohad204/human-motion) | huggingface | mit | ✅ Yes | 611 dl | 2026-12-05 |
| [Ahaskar04/aloha-handover-no-mocap](https://huggingface.co/datasets/Ahaskar04/aloha-handover-no-mocap) | huggingface | mit | ✅ Yes | 559 dl | 2026-12-05 |
| [Mickey27tsing/mocap-infra-0828-trial22223](https://huggingface.co/datasets/Mickey27tsing/mocap-infra-0828-trial22223) | huggingface | none | ❔ Unclear: ask | 557 dl | 2026-12-05 |
| [codepawl/sign-language-mocap-glb](https://huggingface.co/datasets/codepawl/sign-language-mocap-glb) | huggingface | other | ❔ Unclear: ask | 539 dl | 2026-12-05 |
| [introvoyz042/mocap-infra-0828-trial22223](https://huggingface.co/datasets/introvoyz042/mocap-infra-0828-trial22223) | huggingface | none | ❔ Unclear: ask | 513 dl | 2026-12-05 |
| [StudioGaltMocap/sign-language-mocap-archive](https://huggingface.co/datasets/StudioGaltMocap/sign-language-mocap-archive) | huggingface | cc0-1.0 | ✅ Yes | 488 dl | 2026-12-05 |
| [nekomata-project/motion-capture-data](https://huggingface.co/datasets/nekomata-project/motion-capture-data) | huggingface | other | ❔ Unclear: ask | 481 dl | 2026-12-05 |
| [eyesjapan/eyesjapan-mocap](https://huggingface.co/datasets/eyesjapan/eyesjapan-mocap) | huggingface | cc-by-nc-4.0 | 🟡 Research only | 443 dl | 2026-12-05 |
| [OpenLoong/mocap_dataes](https://huggingface.co/datasets/OpenLoong/mocap_dataes) | huggingface | apache-2.0 | ✅ Yes | 412 dl | 2026-12-05 |
| [datapointai/text-2-video-human-preferences-motion-v2-large](https://huggingface.co/datasets/datapointai/text-2-video-human-preferences-motion-v2-large) | huggingface | cc-by-4.0 | ✅ Yes | 299 dl | 2026-12-05 |
| [squaredcuber/animacy-human-motion](https://huggingface.co/datasets/squaredcuber/animacy-human-motion) | huggingface | cc-by-4.0 | ✅ Yes | 269 dl | 2026-12-05 |
| [human-motion-capture/processed_test_dataset_of_AnyMo](https://huggingface.co/datasets/human-motion-capture/processed_test_dataset_of_AnyMo) | huggingface | none | ❔ Unclear: ask | 249 dl | 2026-12-05 |
| [ACICULA/mocap2radar](https://huggingface.co/datasets/ACICULA/mocap2radar) | huggingface | cc-by-4.0 | ✅ Yes | 237 dl | 2026-12-05 |
| [januaryonlakestreet/ku_mocap_vr](https://huggingface.co/datasets/januaryonlakestreet/ku_mocap_vr) | huggingface | cc-by-3.0 | ✅ Yes | 212 dl | 2026-12-05 |
| [una-dinosauria/cmu-mocap](https://github.com/una-dinosauria/cmu-mocap) | github | none | ❔ Unclear: ask | ★206 | 2026-12-05 |
| [dnaveenr/cmu_mocap](https://huggingface.co/datasets/dnaveenr/cmu_mocap) | huggingface | other | ❔ Unclear: ask | 167 dl | 2026-12-05 |
| [rxr1/cmu-mocap-glb](https://huggingface.co/datasets/rxr1/cmu-mocap-glb) | huggingface | other | ❔ Unclear: ask | 166 dl | 2026-12-05 |
| [gulucaptain/Human-Motion-Video-for-Generative-Model](https://huggingface.co/datasets/gulucaptain/Human-Motion-Video-for-Generative-Model) | huggingface | apache-2.0 | ✅ Yes | 163 dl | 2026-12-05 |
| [pratikshapai/human-motion-tracking-deeplabcut](https://huggingface.co/datasets/pratikshapai/human-motion-tracking-deeplabcut) | huggingface | none | ❔ Unclear: ask | 154 dl | 2026-12-05 |
| [Appleartsstudios/Full_Length_Motion_Capture_Dataset](https://huggingface.co/datasets/Appleartsstudios/Full_Length_Motion_Capture_Dataset) | huggingface | other | ❔ Unclear: ask | 140 dl | 2026-12-05 |
| [eyesjapan/eyesjapan-mocap-smplx](https://huggingface.co/datasets/eyesjapan/eyesjapan-mocap-smplx) | huggingface | cc-by-nc-4.0 | 🟡 Research only | 139 dl | 2026-12-05 |
| [datapointai/text-2-video-human-preferences-motion-v2-medium](https://huggingface.co/datasets/datapointai/text-2-video-human-preferences-motion-v2-medium) | huggingface | cc-by-4.0 | ✅ Yes | 138 dl | 2026-12-05 |
| [squaredcuber/animacy-human-motion-large](https://huggingface.co/datasets/squaredcuber/animacy-human-motion-large) | huggingface | other | ❔ Unclear: ask | 118 dl | 2026-12-05 |

<!-- survey:tables:end -->

## Keeping it current

- Run `python -m text2model_forge.learn.dataset_survey all` monthly, and before any training run on a new source.
  It takes about 10 minutes, most of it waiting on rate limits. Set `GITHUB_TOKEN`, `OPENALEX_API_KEY` or `S2_API_KEY` to go faster or count arXiv-only papers.
- Read every `⚠ review` row's licence page, then update the row in the registry.
- Datasets the script found are listed under "Found by the script". Add the ones worth having to the registry
  with a verdict, after reading their terms. Licence tags reported by hosts are often wrong or missing.
- A dataset enters a curation run only through the source registry (`learn/sources.py`) and the curation plan's
  rules (`docs/data-curation-plan.md` sections 1 and 3).
