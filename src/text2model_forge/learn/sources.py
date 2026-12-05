"""Registry of training sources with their terms (plan §4 T, "One data pipeline serves every model").

A source is admitted only with a recorded licence. ``use`` says what weights trained on it may do:
``commercial`` (CC0, CC-BY, MIT), ``research`` (non-commercial or mixed per-object terms until
filtered), or ``excluded`` (terms forbid redistribution or ML training). ``weights_licence`` gives
the most restrictive use across the sources a model was trained on.
"""
from __future__ import annotations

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
           licence="mixed: Objaverse-XL per object, Mixamo terms; annotations ODC-BY 1.0", use="research",
           provides=["motion", "rig", "skin", "captions", "mesh"],
           families=["humanoid", "quadruped", "bird", "dragon", "serpent", "arthropod", "marine", "mechanical"],
           notes="features/ is training-ready (~2.3 GB); filter Objaverse-XL objects to CC0/CC-BY for commercial weights"),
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
           location="C:/Users/oneye/t2mf-native/data/uniml3d/features/objaverse/",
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
    Source(name="quaternius-ual-standard", kind="manual",
           location="C:/Users/oneye/Text2ModelForgeRuns/sources/quaternius_universal_animation_library_standard/",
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
