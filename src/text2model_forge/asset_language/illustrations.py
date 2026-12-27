"""Compositions consume named, versioned artwork. Edits can only change the supplied mask."""

from __future__ import annotations

import io
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

from PIL import Image, ImageColor, ImageOps
from pydantic import Field, model_validator

from ..hashing import sha256_bytes, sha256_file
from ..schemas import StrictModel
from .build_library import local
from .program import Id, Hash, Text, key

Fraction = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Dimension = Annotated[int, Field(ge=8, le=4096, strict=True)]


class Identity(StrictModel):
    image: str | None = None
    asset: Id | None = None
    part: Id | None = None
    sha256: Hash | None = None
    traits: Text | None = None
    licence: Text | None = None

    @model_validator(mode="after")
    def one_source(self):
        if bool(self.asset) == bool(self.image) or (self.part and not self.asset):
            raise ValueError("give an image or a pack asset with an optional part")
        return self


class Style(StrictModel):
    background: str = "#00000000"
    words: Text | None = None


class Placement(StrictModel):
    identity: Id
    box: tuple[Fraction, Fraction, Fraction, Fraction]
    mirror: bool = False

    @model_validator(mode="after")
    def ordered(self):
        x, y, end, bottom = self.box
        if x >= end or y >= bottom:
            raise ValueError("expected left, top, right, bottom in increasing order")
        return self


class Edit(StrictModel):
    instruction: Text
    mask: str
    seed: Annotated[int, Field(ge=0, lt=2**32)] = 42


class Illustration(StrictModel):
    to: str
    size: tuple[Dimension, Dimension]
    style: Id | None = None
    background: Id | None = None
    cast: list[Placement] = Field(min_length=1, max_length=32)
    edits: list[Edit] = Field(default_factory=list, max_length=12)

    def references(self):
        return list(dict.fromkeys([*([self.background] if self.background else []), *(p.identity for p in self.cast)]))

    def boxes(self):
        for entry in self.cast:
            x, y, right, bottom = (round(f * n) for f, n in zip(entry.box, self.size * 2))
            if right <= x or bottom <= y:
                raise ValueError(f"{entry.identity} has no room on the canvas")
            yield entry, (x, y, right, bottom)


def _png(image):
    stream = io.BytesIO()
    image.save(stream, "PNG")
    return stream.getvalue()


def compose(scene, style, sources):
    """Start with exact references. The bottom of each box anchors the actor."""
    canvas = Image.new("RGBA", scene.size, ImageColor.getcolor(style.background, "RGBA"))
    if scene.background:
        with Image.open(sources[scene.background]) as source:
            canvas.alpha_composite(ImageOps.fit(source.convert("RGBA"), scene.size, Image.Resampling.LANCZOS))
    for entry, (x, y, right, bottom) in scene.boxes():
        with Image.open(sources[entry.identity]) as source:
            actor = ImageOps.contain(source.convert("RGBA"), (right - x, bottom - y), Image.Resampling.LANCZOS)
        if entry.mirror:
            actor = ImageOps.mirror(actor)
        canvas.alpha_composite(actor, (x + (right - x - actor.width) // 2, bottom - actor.height))
    return _png(canvas)


def repaint(source, prompt, seed, comfy_url):
    """Use the same native workflow and loopback policy as Studio."""
    from urllib.request import ProxyHandler, build_opener

    from ..settings import resolve_settings
    from ..studio_comfy import qwen_image_edit_2511_workflow
    from .sculpting import _loopback, _NoRedirect, StudioComfyClient

    settings = resolve_settings()
    url = _loopback(comfy_url or settings.get("studio.comfy_url"))
    client = StudioComfyClient(url, timeout=15, opener=build_opener(ProxyHandler({}), _NoRedirect()))
    name = client.upload_image(sha256_bytes(source) + ".png", source, "text2model_forge")
    graph = qwen_image_edit_2511_workflow(prompt=prompt, negative_prompt="", seed=seed, prefix="Text2ModelForge/illustration",
                                          source_image=name, tiled_vae=settings.get("quality.standard")["vae_tiling"])
    with TemporaryDirectory() as folder:
        images = client.generate(workflow=graph, destination=Path(folder), timeout_seconds=settings.get("sculpt.image_timeout_seconds"))
        if len(images) != 1:
            raise ValueError("expected one edited illustration")
        return images[0].read_bytes()


def recipe(scene, style, identities, sources, root):
    references = {name: {"definition": identities[name].model_dump(), "sha256": sha256_file(path) if path.is_file() else None}
                  for name, path in sources.items()}
    for name, ref in references.items():
        if identities[name].sha256 and ref["sha256"] and ref["sha256"] != identities[name].sha256:
            raise ValueError(f"{name} changed since its reference was pinned")
    workflow = {}
    if scene.edits:
        from .. import studio_comfy
        from ..settings import resolve_settings

        workflow = {"model": "qwen-image-edit-2511", "code": sha256_file(Path(studio_comfy.__file__)),
                    "tiled_vae": resolve_settings().get("quality.standard")["vae_tiling"]}
    return {"workflow": workflow, "scene": scene.model_dump(mode="json", exclude={"to"}), "style": style.model_dump(),
            "references": references, "masks": [sha256_file(local(root, edit.mask)) for edit in scene.edits],
            "implementation": sha256_file(Path(__file__))}


def render(scene, style, sources, facts, root, library, comfy_url):
    from ..schemas import AssetStage

    image = compose(scene, style, sources)
    words = [style.words, *(item["definition"]["traits"] for item in facts["references"].values())]
    for edit, mask_hash in zip(scene.edits, facts["masks"]):
        prompt = ". ".join(filter(None, [edit.instruction, *words]))
        request = key([facts["workflow"], facts["implementation"], sha256_bytes(image), prompt, edit.seed, mask_hash])
        cached = library.hit(request)
        if cached:
            image = cached["result.png"]
            continue
        with Image.open(local(root, edit.mask)) as raw:
            mask = raw.convert("L")
        original = Image.open(io.BytesIO(image)).convert("RGBA")
        result = repaint(image, prompt, edit.seed, comfy_url)
        with Image.open(io.BytesIO(result)) as edited:
            candidate = edited.convert("RGBA").resize(scene.size, Image.Resampling.LANCZOS)
        image = _png(Image.composite(candidate, original, mask))
        library.save({"result.png": image}, {"workflow": "qwen-image-edit-2511"}, AssetStage.concept, request)
    return image
