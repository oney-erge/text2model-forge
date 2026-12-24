"""Registry of training sources with their terms (plan §4 T, "One data pipeline serves every model").

A source is admitted only with a recorded licence. ``use`` says what weights trained on it may do:
``commercial`` (CC0, CC-BY, MIT), ``research`` (non-commercial or mixed per-object terms until
filtered), or ``excluded`` (terms forbid redistribution or ML training). ``weights_licence`` gives
the most restrictive use across the sources a model was trained on.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field

from ..schemas import StrictModel

Use = Literal["commercial", "research", "excluded"]
SourceKind = Literal["hf_dataset", "url", "manual"]


class Source(StrictModel):
    name: str
    kind: SourceKind
    location: str
    licence: str
    use: Use
    provides: list[str] = Field(default_factory=list)
    families: list[str] = Field(default_factory=list)
    notes: str = ""
    terms_url: str = ""
    attribution: str = ""
    evaluation_only: bool = False


SOURCES: dict[str, Source] = {source.name: source for source in (
    Source(name="uniml3d", kind="hf_dataset", location="Linzhan/UniML3D",
           licence="mixed: Objaverse-XL per object; annotations ODC-BY 1.0", use="research",
           provides=["motion", "rig", "skin", "captions", "mesh"],
           families=["humanoid", "quadruped", "bird", "dragon", "serpent", "arthropod", "marine", "mechanical"],
           notes="the objaverse subset only (the other subsets are excluded); filter Objaverse-XL objects to CC0/CC-BY for commercial weights"),
    Source(name="articulation-xl2", kind="hf_dataset", location="Seed3D/Articulation-XL2.0",
           licence="CC-BY-4.0 annotations; meshes per Objaverse-XL object", use="research",
           provides=["rig", "skin", "mesh"], families=["humanoid", "quadruped", "bird", "mechanical", "other"],
           notes="48K rigged models; per-object licence filter needed for commercial weights"),
    Source(name="anymate", kind="url", location="https://github.com/yfde/Anymate",
           licence="per Objaverse-XL object", use="research", provides=["rig", "skin", "mesh"],
           notes="~230K rigged assets; dataset licence not stated in the repo"),
    Source(name="tailorrig-human-mix", kind="hf_dataset", location="tencent/TailorRig",
           licence="unverified", use="research", provides=["rig", "skin", "mesh", "parts"], families=["humanoid"],
           notes="38K humanoids with garment chains; read the terms before use"),
    Source(name="uniml3d-objaverse", kind="manual",
           location=(Path.home() / "t2mf-native/data/uniml3d/features/objaverse").as_posix() + "/",
           licence="mixed: Objaverse-XL per object; captions ODC-BY 1.0", use="research",
           provides=["motion", "rig", "captions"], families=["humanoid"],
           notes="UniML3D clips for rigged Objaverse-XL objects; use category == bipedal only; exclude every Mixamo path or identifier; resolve per-object licences for 32-hex ids",
           terms_url="https://github.com/objverse/objaverse-xl/blob/main/LICENSE"),
    Source(name="cmu-mocap", kind="url", location="http://mocap.cs.cmu.edu/allasfamc.zip",
           licence="This data is free for use in research projects. You may include this data in commercially-sold products, but you may not resell this data directly, even in converted form.",
           use="commercial", provides=["motion"], families=["humanoid"],
           notes="Trial index: http://mocap.cs.cmu.edu/search.php?subjectnumber=%&motion=%; download only the zip and index; never redistribute the data",
           terms_url="http://mocap.cs.cmu.edu/",
           attribution="The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217."),
    Source(name="accad-open-motion", kind="url", location="https://accad.osu.edu/research/motion-lab/mocap-system-and-data",
           licence="Open Motion Project by ACCAD/The Ohio State University is licensed under a Creative Commons Attribution 3.0 Unported License.",
           use="commercial", provides=["motion"], families=["humanoid"],
           notes="D1 uses Female1_bvh.zip, Male1_bvh.zip and Male2_bvh.zip plus description PDFs; attribution required",
           terms_url="https://creativecommons.org/licenses/by/3.0/",
           attribution="Open Motion Project by ACCAD/The Ohio State University is licensed under a Creative Commons Attribution 3.0 Unported License."),
    # D2.1 sources (docs/data-curation-plan.md 8.0a; docs/dataset-survey.md). Where the survey says "confirm at the
    # source", the source is `research` until the data worker records the licence it found there (rule 1.2).
    Source(name="100style", kind="url", location="https://zenodo.org/records/8127870",
           licence="CC BY 4.0 (Zenodo record 8127870 and the project page agree, checked 5 December 2026)",
           use="commercial", provides=["motion"], families=["humanoid"],
           notes="100STYLE.zip (1.47 GB): 810 BVH takes of one performer, 100 styles x 8 movements, 60 fps, cm; "
                 "Frame_Cuts.csv trims each take, Dataset_List.csv describes each style. Not the 14.8 GB labelled zip",
           terms_url="https://creativecommons.org/licenses/by/4.0/",
           attribution="100STYLE dataset by Ian Mason, Sebastian Starke and Taku Komura (\"Real-Time Style Modelling of "
                       "Human Locomotion via Feature-Wise Transformations and Local Motion Phases\", 2022), CC BY 4.0."),
    Source(name="hdm05", kind="url", location="https://resources.mpi-inf.mpg.de/HDM05/",
           licence="CC BY-SA 3.0", use="research", provides=["motion"], families=["humanoid"],
           notes="ASF/AMC at 120 fps, 5 actors. Share-alike: research until the owner decides whether it reaches weights. "
                 "Dropped from D2.1 (owner, 6 December 2026): its host refuses all access (HTTP 403, also in a browser), and "
                 "it adds little over CMU and ACCAD",
           terms_url="https://creativecommons.org/licenses/by-sa/3.0/",
           attribution="M. Müller, T. Röder, M. Clausen, B. Eberhardt, B. Krüger, A. Weber: Documentation Mocap Database "
                       "HDM05. Technical report CG-2007-2, Universität Bonn, 2007. CC BY-SA 3.0."),
    Source(name="aistpp", kind="url", location="https://google.github.io/aistplusplus_dataset/",
           licence="annotations CC BY 4.0 (Google); videos and music under the AIST Dance Video Database terms (not used)",
           use="commercial", provides=["motion"], families=["humanoid"],
           notes="keypoints3d annotations only, fitted to a Forge rig (learn.keypoint_fit); never the SMPL files, videos or music",
           terms_url="https://google.github.io/aistplusplus_dataset/factsfigures.html",
           attribution="AIST++ annotations (Li, Yang, Ross, Kanazawa: \"AI Choreographer\", ICCV 2021), CC BY 4.0, built on "
                       "the AIST Dance Video Database (Tsuchida et al., ISMIR 2019)."),
    # Reviewer, 6 December: SAM, Adult2Child and motion matching confirmed CC BY 4.0 at their sources; Edinburgh has
    # no terms at its source and bundles other labs' mocap, so it stays research and unused.
    Source(name="sam", kind="hf_dataset", location="JimSYXu/SAM",
           licence="CC BY 4.0 (Hugging Face dataset card JimSYXu/SAM, licence field cc-by-4.0, checked 6 December 2026)",
           use="commercial", provides=["motion"], families=["humanoid"],
           notes="Vicon BVH at 120 fps (bvh/ and retarget/), 25.2 GB with audio, C3D and NPZ: take only the BVH. Motions "
                 "are reactions to spatial audio, so read the label mapping",
           terms_url="https://creativecommons.org/licenses/by/4.0/",
           attribution="SAM spatial-audio-driven motion dataset (Hugging Face JimSYXu/SAM), CC BY 4.0."),
    Source(name="edinburgh-locomotion", kind="manual",
           location="https://theorangeduck.com/page/deep-learning-framework-character-motion-synthesis-and-editing",
           licence="none stated at the source (checked 6 December 2026); bundles other labs' mocap", use="research",
           provides=["motion"], families=["humanoid"],
           notes="not used: no terms at the source, and its CMU and HDM05 parts are taken from their own sources"),
    Source(name="adult2child", kind="url", location="https://zenodo.org/records/4079507",
           licence="CC BY 4.0 (Zenodo record 4079507, Kinder-Gator 2.0, checked 6 December 2026)", use="commercial",
           provides=["motion"], families=["humanoid"],
           notes="Kinder_Gator_MIG2020.zip (2.4 GB): children's and adults' locomotion and exercise motions",
           terms_url="https://creativecommons.org/licenses/by/4.0/",
           attribution="Kinder-Gator 2.0 dataset (Dong, Aristidou, Shamir, Mahler, Jain: \"Adult2Child: Motion Style Transfer "
                       "using CycleGANs\", MIG 2020, doi:10.5281/zenodo.4079507), CC BY 4.0."),
    Source(name="robomocap", kind="hf_dataset", location="BitRobot/robomocap",
           licence="CC BY 4.0 (Hugging Face dataset card BitRobot/robomocap: licence field and License section; not gated; "
                   "checked 7 December 2026)", use="commercial", provides=["motion", "text"], families=["humanoid"],
           notes="200+ h of 120 fps optical mocap of 14 people doing 291 task protocols, with egocentric video. Take each "
                 "session's raw/mocap/Body0.bvh, annotations.json and meta.json only (about 50 GB); never the SMPL-X or "
                 "MANO fits. 286 of 5,896 BVH files reportedly hold an all-zero skeleton: the 4.5 gate drops them",
           terms_url="https://huggingface.co/datasets/BitRobot/robomocap",
           attribution="RoboMoCap (BitRobot), CC BY 4.0; cite arXiv:2611.10994"),
    Source(name="kyokushin-karate", kind="url", location="https://doi.org/10.6084/m9.figshare.12315629",
           licence="CC0 1.0 (figshare licence field of the dataset; its parent collection is tagged CC BY 4.0; checked 23 December 2026)",
           use="commercial", provides=["motion"], families=["humanoid"],
           notes="1,411 C3D files of 37 athletes, children and adults: reverse punch, front kick, low and high roundhouse kick, spinning back "
                 "kick, in the air, on a shield and between two people. Take the segment origins only (forge_motion.karate)",
           terms_url="https://doi.org/10.6084/m9.figshare.12315629",
           attribution="Szczesna, Blaszczyszyn, Pawlyta: Multimodal dataset of 37 Kyokushin karate athletes (figshare 2021, "
                       "doi:10.6084/m9.figshare.12315629; Scientific Data 8:13, doi:10.1038/s41597-021-00801-5)."),
    Source(name="bath-touche", kind="url", location="https://doi.org/10.15125/BATH-00754",
           licence="CC BY 4.0 (University of Bath Research Data Archive, licence field of animation_data.zip; checked 24 December 2026)",
           use="commercial", provides=["motion"], families=["humanoid"],
           notes="14 minutes of one fighter who follows the blows of an opponent with a two-handed sword. Take data/captures/*.CSV of "
                 "animation_data.zip only (forge_motion.guards)",
           terms_url="https://creativecommons.org/licenses/by/4.0/",
           attribution="Dehesa, Vidler, Lutteroth, Padget: Dataset for \"Touché: Data-Driven Interactive Sword Fighting in Virtual Reality\" "
                       "(University of Bath 2020, doi:10.15125/BATH-00754), CC BY 4.0."),
    Source(name="inria-push-recovery", kind="url", location="https://doi.org/10.5281/zenodo.10512652",
           licence="CC BY 4.0 (Zenodo record 10512652, licence field; checked 24 December 2026)",
           use="commercial", provides=["motion"], families=["humanoid"],
           notes="C3D markers of 21 adults who are pushed at the shoulder with a pole, from five directions at three strengths, 60 times each. "
                 "Take the markers and the push force only (forge_motion.pushes)",
           terms_url="https://creativecommons.org/licenses/by/4.0/",
           attribution="Chatagnon, Pontonnier, Olivier, Hoyet, Pettré: Full Body Motion Capture of Single Individuals Following External "
                       "Perturbations from Different Directions (Zenodo 2024, doi:10.5281/zenodo.10512652), CC BY 4.0."),
    Source(name="mesh2motion", kind="url", location="https://github.com/Mesh2Motion/mesh2motion-assets",
           licence="CC0 1.0 (assets repository LICENSE; checked 7 December 2026)", use="commercial",
           provides=["motion", "rig"], families=["dragon", "bird", "quadruped", "serpent", "arthropod", "marine", "kaiju", "floating", "humanoid"],
           notes="Hand-keyed animation on one rig per type (rigs/<type>/animation-<type>-<clip>.blend). The animation files "
                 "link their rig from the author's disk, so the rig file is opened and the clips' actions appended "
                 "(synth.reference). Some mesh variations are not CC0: use rigs and animations only",
           terms_url="https://github.com/Mesh2Motion/mesh2motion-assets/blob/main/LICENSE",
           attribution="Mesh2Motion (Scott Petrovic and contributors), CC0"),
    Source(name="d6-v3", kind="manual", location="synth.v3 (reference clips moved onto Forge rigs and varied in code)",
           licence="Derived from CC0 references (Mesh2Motion); Forge code is Apache-2.0", use="commercial",
           provides=["motion"], families=["dragon", "bird", "quadruped", "serpent", "arthropod", "marine", "kaiju"],
           notes="D6 v3 (data-curation-plan 11A item 13): each row records its reference clip and licence in lineage",
           terms_url="https://github.com/Mesh2Motion/mesh2motion-assets/blob/main/LICENSE",
           attribution="Motion derived from Mesh2Motion (CC0)"),
    Source(name="motion-matching-env", kind="url", location="https://zenodo.org/records/17220516",
           licence="CC BY 4.0 (Zenodo record 17220516, data only; checked 6 December 2026)", use="commercial",
           provides=["motion"], families=["humanoid"],
           notes="DataEMM.zip (53 MB): over 50 minutes of Xsens Awinda capture. The project website is CC BY-SA; the data "
                 "is CC BY",
           terms_url="https://creativecommons.org/licenses/by/4.0/",
           attribution="Environment-aware Motion Matching data (Ponton, Andrews, Andújar, Pelechano, ACM TOG 2025, "
                       "doi:10.1145/3763334), CC BY 4.0."),
    Source(name="quaternius-animated", kind="manual", location="https://quaternius.com/",
           licence="CC0 1.0 (per pack; each pack folder records it in licence.json)", use="commercial",
           provides=["motion", "rig"], families=["quadruped", "bird", "humanoid", "other"],
           notes="animated animal, monster and character packs, including Universal Animation Library 2; volume 1 is benchmark-only",
           terms_url="https://creativecommons.org/publicdomain/zero/1.0/"),
    Source(name="quaternius-lowpoly-medieval-weapons", kind="url",
           location="https://opengameart.org/sites/default/files/MedievalPack.zip",
           licence="CC0 1.0 (OpenGameArt page 'Low Poly Medieval Weapons', uploader quaternius)", use="commercial",
           provides=["mesh"], notes="8 weapons; D4 Source B props (data plan 10.2)",
           terms_url="https://creativecommons.org/publicdomain/zero/1.0/"),
    Source(name="kaykit-adventurers", kind="url",
           location="https://github.com/KayKit-Game-Assets/KayKit-Character-Pack-Adventures-1.0",
           licence="CC0 1.0 (pack LICENSE.txt, Kay Lousberg)", use="commercial", provides=["mesh"],
           notes="the pack's 14 weapon and shield models (colour variants dropped); D4 Source B props (data plan 10.2)",
           terms_url="https://creativecommons.org/publicdomain/zero/1.0/"),
    Source(name="forge-procedural-props", kind="manual", location="text2model_forge.learn.fused_props.procedural_prop",
           licence="first-party", use="commercial", provides=["mesh"],
           notes="blades, hafted weapons and shield discs built from primitives (data plan 10.2)"),
    Source(name="forge-fused-props", kind="manual", location="text2model_forge.learn.fused_props",
           licence="first-party construction; each record carries its character's and prop's licences", use="commercial",
           provides=["rig", "skin", "mesh", "parts"], families=["humanoid"],
           notes="D4 Source B statues: a character with a weapon and a cape welded on (data plan 10.2)"),
    Source(name="kaykit-character-animations", kind="manual", location="https://kaylousberg.itch.io/kaykit-character-animations",
           licence="CC0 1.0 (KayKit Character Animations, Free 1.1 archive License.txt)", use="commercial",
           provides=["motion", "rig"], families=["humanoid"],
           notes="Rig_Medium and Rig_Large GLB animation sets by Kay Lousberg",
           terms_url="https://kaylousberg.itch.io/kaykit-character-animations"),
    Source(name="poly-pizza", kind="url", location="https://poly.pizza/",
           licence="per model: CC0 1.0 or CC BY 3.0 (recorded with each file, 15 December 2026)", use="commercial",
           provides=["motion", "rig"], families=["quadruped", "kaiju", "arthropod", "marine", "bird"],
           notes="rigged and animated creatures, nearly all by Quaternius (CC0); packs-v1 (data plan 15). Each row names its model "
                 "and author in its rights",
           terms_url="https://poly.pizza/", attribution="Per model: title, author and licence are in each row"),
    Source(name="sketchfab-creatures", kind="hf_dataset", location="Linzhan/UniML3D (Objaverse subset), Sketchfab items",
           licence="per model: CC BY 4.0 (Objaverse 1.0 annotations)", use="commercial",
           provides=["motion", "rig"], families=["quadruped", "bird", "arthropod", "marine"],
           notes="25 animals read and cleared one by one (data plan 15): franchise characters, converted game files and unclear origins "
                 "refused. Captions are Forge's own, not UniML3D's",
           terms_url="https://creativecommons.org/licenses/by/4.0/", attribution="Per model: title, author and page are in each row"),
    Source(name="forge-procedural-motion", kind="manual", location="synth.trails",
           licence="Apache-2.0 (first-party, procedural)", use="commercial", provides=["motion"], families=["serpent", "marine"],
           notes="slithers along the snake's own track and swims with a travelling body wave; parameters in each row's lineage",
           terms_url="https://github.com/oney-erge/text2model-forge/blob/main/LICENSE", attribution="Text2Model Forge"),
    Source(name="lifelike-dog-bvh", kind="url", location="https://ndownloader.figshare.com/files/43971117",
           licence="CC BY 4.0 (Figshare record 24968946, raw_bvh_data.zip)", use="commercial",
           provides=["motion"], families=["quadruped"],
           notes="Raw Labrador motion only; exclude the retargeted robot trajectories",
           terms_url="https://creativecommons.org/licenses/by/4.0/",
           attribution="Lei Han et al., Lifelike agility and play in quadrupedal robots, raw BVH, "
                       "https://doi.org/10.6084/m9.figshare.24968946, CC BY 4.0."),
    Source(name="quaternius-ual-standard", kind="manual",
           location=(Path.home() / "Text2ModelForgeRuns/sources/quaternius_universal_animation_library_standard").as_posix() + "/",
           licence="CC0", use="excluded", provides=["motion", "rig"], families=["humanoid"],
           notes="Evaluation-only benchmark asset; never enters training datasets, splits, statistics or fits",
           evaluation_only=True),
    Source(name="truebones-zoo", kind="manual", location="https://truebones.gumroad.com/l/skZMC",
           licence="commercial pack, no redistribution", use="excluded", provides=["motion", "rig", "mesh"],
           notes="buy the pack to use locally; never redistribute data or derived weights without checking terms"),
    Source(name="amass", kind="url", location="https://amass.is.tue.mpg.de", licence="non-commercial research",
           use="research", provides=["motion"], families=["humanoid"]),
    Source(name="deformingthings4d", kind="url", location="https://github.com/rabbityl/DeformingThings4D",
           licence="non-commercial research", use="research", provides=["motion", "mesh"],
           families=["humanoid", "quadruped"]),
    Source(name="forge-made", kind="manual", location="text2model-forge deliveries",
           licence="as the delivered asset", use="commercial", provides=["motion", "rig", "skin", "parts", "behaviour"],
           notes="flywheel data; flagged so evaluation never uses it"),
)}


def weights_licence(source_names: list[str]) -> dict:
    """The most restrictive use across training sources, for the trained model's qualification record."""
    unknown = [name for name in source_names if name not in SOURCES]
    if unknown:
        raise ValueError(f"unregistered training sources: {unknown}")
    uses = [SOURCES[name].use for name in source_names]
    if "excluded" in uses:
        verdict: Use = "excluded"
    elif "research" in uses:
        verdict = "research"
    else:
        verdict = "commercial"
    return {"use": verdict, "sources": {name: SOURCES[name].licence for name in source_names}}
