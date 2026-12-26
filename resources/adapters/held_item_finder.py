"""Which part of a fused character is the sword? Marks the items a brief names on the generated mesh, for the rig to move whole.

Image-to-3D returns a character and what it holds as one surface. The rig's own guess (``welds.carried_pieces``) takes what lies farther from the
bones than the body reaches: it cut a knight's sword in two, took half of his shield, and lost a wizard's staff where it runs along the arm.
A picture model knows a sword when it sees one, so this asks one:

1. draw the character from eight sides and have the local vision model box each item the brief names;
2. turn each box into a pixel mask with a segmenter (SAM 2.1, Apache-2.0) and carry the masks back to the surface: a vertex is the item when at
   least two views, and half of those that see it, say so;
3. give the segmenter points on what was found and ask for the whole thing they lie on, from twenty angles: a shield seen from the front came
   out by half, and a box round that half cannot reach the rest (23 December: 34 of 37 characters right in place of 31, none lost);
4. look again from twelve new angles, box the answer's own outline, and let those masks vote in its place.

An item seen from fewer than three sides is asked for once more by its kind: the drawing may hold an axe where the brief said mace.

The drawing may also hold what nobody named: a king asked for with a shield came with a scepter too, and it bent. So the model is first
shown the character twice and asked what it holds, and what the brief does not account for is looked for as well (23 December: on 49
characters it listed all 54 held things, nothing for the four with empty hands, and one thing too many). With no ``--items`` at all, it
looks for whatever it sees.

Each item comes back ``found``, ``not sure`` or ``nothing held``. Only found items are written for the rig. The rule for that was fixed on 21
December, before the characters it is tested on were made (docs/design/useful-models.md, section 6).

    python held_item_finder.py --mesh CHARACTER.glb [--items longsword "round shield"] --weights SAM2_FOLDER --output-directory OUT

Runs in an environment with torch and transformers (the motion worker's); nothing here imports the pipeline."""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

VIEWS, SIZE = 8, 768                    # the first look: eight sides at eye level
LOOK_SIZE = 1024
LOOKS = [(math.radians(22.5 + 45 * k), 0.0) for k in range(8)] + [(math.radians(90 * k), math.radians(35)) for k in range(4)]
NEAR = 0.01                             # a vertex this close (of the picture's scale) behind the nearest surface is seen
SHARE, FEWEST = 0.5, 2                  # of the views that see a vertex, and at least so many, for it to be the item
ROUNDS = 3                              # of majority over mesh edges, to tidy the edge
SMALLEST_LOOK = 20                      # vertices of the first answer an angle must see to vote
WHOLE_HOLDS, WHOLE_LARGEST, WHOLE_SURE, WHOLE_LOOKS = 0.8, 1 / 3, 0.80, 3      # a mask of the whole: of the part shown, of the character's
#                                                                              # picture, how sure the segmenter is, and in how many pictures


def verdict(boxed: int, looks: int, agreement: float, share: float) -> str:
    """``boxed``: first views with a box, of 8; ``looks``: second angles that agreed, of 12; ``agreement``: mean share of masks behind the
    vertices taken; ``share``: of the surface. A broken character's fragments come out as an item over a third of it."""
    if boxed == 0:
        return "nothing held"
    return "not sure" if boxed < 3 or looks < 4 or agreement < 0.70 or share > 0.35 else "found"


# --------------------------------------------------------------------------- drawing

def surface(glb: Path):
    """The mesh turned z up and facing -y (as Blender holds it): vertices, faces, and a sampler of coloured surface points."""
    import trimesh

    mesh = trimesh.load(glb, force="mesh")
    turn = lambda p: np.stack([p[:, 0], -p[:, 2], p[:, 1]], axis=1)                              # noqa: E731  (glTF is y up)
    vertices, faces = np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int64)
    visual = mesh.visual
    colours = np.asarray((visual if hasattr(visual, "vertex_colors") else visual.to_color()).vertex_colors)[:, :3].astype(np.float32)
    if len(colours) != len(vertices):
        colours = np.full((len(vertices), 3), 150.0, np.float32)
    area, normals = mesh.area_faces, np.asarray(mesh.face_normals)

    def sample(count: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        face = rng.choice(len(faces), count, p=area / area.sum())
        a, b = rng.random(count), rng.random(count)
        a, b = np.where(a + b > 1, 1 - a, a), np.where(a + b > 1, 1 - b, b)
        w = np.stack([1 - a - b, a, b], axis=1)
        return turn(np.einsum("nk,nkd->nd", w, vertices[faces[face]])), np.einsum("nk,nkd->nd", w, colours[faces[face]]), turn(normals[face])

    return turn(vertices), faces, sample


def frame(points: np.ndarray) -> tuple[np.ndarray, float]:
    low, high = points.min(axis=0), points.max(axis=0)
    return (low + high) / 2, 1.1 * float((high - low).max())


def project(points: np.ndarray, azimuth: float, elevation: float, centre: np.ndarray, scale: float):
    """Picture coordinates (right and down, 0 to 1) and depth (larger is nearer). Azimuth 0 looks at the character's front."""
    right = np.array([math.cos(azimuth), math.sin(azimuth), 0.0])
    toward = math.cos(elevation) * np.array([math.sin(azimuth), -math.cos(azimuth), 0.0]) + math.sin(elevation) * np.array([0.0, 0.0, 1.0])
    offset = points - centre
    return offset @ right / scale + 0.5, 0.5 - offset @ np.cross(toward, right) / scale, offset @ toward


def draw(points, colours, normals, azimuth: float, elevation: float, centre, scale: float, size: int) -> np.ndarray:
    towards = np.array([math.sin(azimuth), -math.cos(azimuth), 0.5 if elevation == 0 else 0.3])
    light = 0.30 + 0.70 * np.abs(normals @ (towards / np.linalg.norm(towards)))
    shade = np.clip(colours * light[:, None] * 1.25, 0, 255).astype(np.uint8)
    u, v, depth = project(points, azimuth, elevation, centre, scale)
    x, y = pixels(u, v, size)
    order = np.argsort(depth)                                              # far first, near drawn last
    image = np.full((size, size, 3), 245, np.uint8)
    for dx in (0, 1):                                                      # two pixels a point close the gaps
        for dy in (0, 1):
            image[np.clip(y[order] + dy, 0, size - 1), np.clip(x[order] + dx, 0, size - 1)] = shade[order]
    return image


def pixels(u, v, size: int):
    return np.clip((u * size).astype(int), 0, size - 1), np.clip((v * size).astype(int), 0, size - 1)


def seen_at(vertices, points, azimuth: float, elevation: float, centre, scale: float, size: int):
    """Each vertex's pixel, and whether the nearest surface there is its own."""
    from scipy import ndimage

    u, v, depth = project(points, azimuth, elevation, centre, scale)
    x, y = pixels(u, v, size)
    nearest = np.full((size, size), -np.inf)
    np.maximum.at(nearest, (y, x), depth)
    nearest = ndimage.maximum_filter(nearest, size=3)
    u, v, depth = project(vertices, azimuth, elevation, centre, scale)
    x, y = pixels(u, v, size)
    return x, y, depth >= nearest[y, x] - NEAR * scale


# --------------------------------------------------------------------------- the two models

SERVER_REST_S = 5.0          # before the one second try, when the model server failed


def asker(url: str, model: str, *, cpu: bool = False, timeout: float = 900):
    """``chat(text, images, context, **more)`` -> the model's words."""
    from io import BytesIO

    from PIL import Image

    def chat(text: str, images: list[np.ndarray], context: int, **more) -> str:
        pictures = []
        for image in images:
            buffer = BytesIO()
            Image.fromarray(image).save(buffer, "PNG")
            pictures.append(base64.b64encode(buffer.getvalue()).decode())
        body = {"model": model, "stream": False, "keep_alive": "2m", "messages": [{"role": "user", "content": text, "images": pictures}],
                "options": {"temperature": 0, "num_ctx": context, **({"num_gpu": 0} if cpu else {})}, **more}
        request = urllib.request.Request(f"{url}/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as reply:
                return json.loads(reply.read())["message"]["content"]
        except urllib.error.HTTPError as error:
            # The server answers 5xx now and then while it loads the model again (one of eleven test characters, 23 December). One
            # more try: without it the whole character went back to the guess for a single lost answer.
            if error.code < 500:
                raise
            time.sleep(SERVER_REST_S)
            with urllib.request.urlopen(request, timeout=timeout) as reply:
                return json.loads(reply.read())["message"]["content"]

    return chat


def boxer(url: str, model: str, *, cpu: bool = False, timeout: float = 900):
    """``ask(image, item)`` -> [x1, y1, x2, y2] in thousandths of the picture, or None."""
    chat = asker(url, model, cpu=cpu, timeout=timeout)

    def ask(image: np.ndarray, item: str) -> list[float] | None:
        return first_box(chat(f"Locate the {item} that the character holds in this picture. Report the bounding box of the whole {item} (its tip to its "
                              "handle) in JSON: [{\"bbox_2d\": [x1, y1, x2, y2], \"label\": \"...\"}]. If it is not visible answer [].", [image], 4096))

    return ask


WHAT_IS_HELD = ("These are two pictures of the same character, from the front and from the side. List every separate object the character holds in a hand "
                "or carries on an arm: a weapon, a shield, a staff, a tool, a lamp, a book and the like. Leave out clothes, armour, gloves, belts, jewellery, "
                "hair, horns, wings, and weapons that hang at the belt or on the back. Name each object in one to three plain words. If the hands are empty "
                "the list is empty.")
HELD_SCHEMA = {"type": "object", "required": ["held"], "properties": {"held": {"type": "array", "maxItems": 4, "items": {
    "type": "object", "required": ["object", "where"], "properties": {
        "object": {"type": "string"}, "where": {"type": "string", "enum": ["left hand", "right hand", "both hands", "on the arm"]}}}}}}


def lister(url: str, model: str, *, cpu: bool = False, timeout: float = 900):
    """``look([front, side])`` -> the names of what the character holds, in the model's own words."""
    chat = asker(url, model, cpu=cpu, timeout=timeout)

    def look(images: list[np.ndarray]) -> list[str]:
        try:
            held = json.loads(chat(WHAT_IS_HELD, images, 8192, format=HELD_SCHEMA))["held"]
        except (ValueError, KeyError):
            return []
        return [name for name in (str(thing["object"]).strip().lower() for thing in held) if name]

    return look


def shape_of(name: str) -> str:
    """What the two lists can be compared by. The model's names are rough (a dagger is a sword to it, a mace an axe, a spear a staff), so
    everything long is one shape."""
    name = name.lower()
    return "shield" if "shield" in name or "buckler" in name else "bow" if re.search(r"bow\b", name) else "long"


def unnamed(items: list[str], seen: list[str]) -> list[str]:
    """What the pictures show beyond the brief's ``items``: of each shape, as many as there are more of it."""
    left = [shape_of(item) for item in items]
    more: list[str] = []
    for name in seen:
        shape = shape_of(name)
        if shape in left:
            left.remove(shape)
        elif name not in more and name not in (item.lower() for item in items):
            more.append(name)
    return more


def first_box(answer: str) -> list[float] | None:
    number = r"\s*(-?\d+(?:\.\d+)?)\s*"
    found = re.search(rf"\[{number},{number},{number},{number}\]", answer)
    box = [float(v) for v in found.groups()] if found else None
    return box if box and box[2] > box[0] and box[3] > box[1] else None


def masker(weights: Path, device: str):
    """``mask(image, box in pixels)`` -> a boolean picture."""
    import torch
    from transformers import Sam2Model, Sam2Processor

    os.environ.setdefault("USE_HUB_KERNELS", "NO")          # transformers 5 would fetch replacement routines from the internet
    processor = Sam2Processor.from_pretrained(weights)
    model = Sam2Model.from_pretrained(weights, use_safetensors=True).eval().to(device)

    def mask(image: np.ndarray, box: list[float]) -> np.ndarray:
        inputs = processor(images=image, input_boxes=[[[float(v) for v in box]]], return_tensors="pt")
        with torch.no_grad():
            out = model(**{k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}, multimask_output=False)
        return np.asarray(processor.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"])[0]).reshape(-1, *image.shape[:2])[0].astype(bool)

    def whole(image: np.ndarray, points: list[list[float]]) -> list[tuple[np.ndarray, float]]:
        """The things all ``points`` may lie on, each with how sure the segmenter is of it."""
        inputs = processor(images=image, input_points=[[points]], input_labels=[[[1] * len(points)]], return_tensors="pt")
        with torch.no_grad():
            out = model(**{k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}, multimask_output=True)
        found = np.asarray(processor.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"])[0]).reshape(-1, *image.shape[:2]).astype(bool)
        return list(zip(found, out.iou_scores.float().cpu().numpy().reshape(-1).tolist()))

    mask.whole = whole
    return mask


# --------------------------------------------------------------------------- from pictures to the surface

def edges(count: int, faces: np.ndarray):
    from scipy import sparse

    a, b = np.concatenate([faces[:, [0, 1, 2]].ravel(), faces[:, [1, 2, 0]].ravel()]), np.concatenate([faces[:, [1, 2, 0]].ravel(), faces[:, [0, 1, 2]].ravel()])
    links = sparse.coo_matrix((np.ones(len(a)), (a, b)), shape=(count, count)).tocsr()
    links.data[:] = 1.0
    return links + sparse.identity(count, format="csr")


def vote(seen: np.ndarray, hit: np.ndarray, links, spread: int) -> np.ndarray:
    """Per vertex: is it the item. One view alone decides nothing: such a vertex, and one no view sees, asks its neighbours."""
    value = np.where(seen >= FEWEST, np.where(hit >= FEWEST, hit / np.maximum(seen, 1), 0.0), np.nan)
    known = ~np.isnan(value)
    for _ in range(spread):
        total, weight = links @ np.nan_to_num(value), links @ (~np.isnan(value)).astype(float)
        value = np.where(known, value, np.where(weight > 0, total / np.maximum(weight, 1), np.nan))
    label = np.nan_to_num(value) >= SHARE
    degree = np.asarray(links.sum(axis=1)).ravel()
    for _ in range(ROUNDS):
        label = (links @ label.astype(float)) / degree >= 0.5
    return label


def spread_points(x: np.ndarray, y: np.ndarray, rng, count: int = 5) -> list[list[float]]:
    """``count`` points of a patch of pixels, far from each other and drawn in from its rim."""
    chosen = [int(rng.integers(len(x)))]
    for _ in range(count - 1):
        chosen.append(int(np.min([np.hypot(x - x[k], y - y[k]) for k in chosen], axis=0).argmax()))
    out = []
    for k in chosen:
        near = np.argsort(np.hypot(x - x[k], y - y[k]))[:max(20, len(x) // 12)]
        out.append([float(np.median(x[near])), float(np.median(y[near]))])
    return out


def grown(vertices, dense, first: np.ndarray, whole, links, middle, wide) -> np.ndarray:
    """The first answer with the rest of the thing it lies on."""
    from scipy import ndimage

    seen, hit, used, rng = np.zeros(len(vertices)), np.zeros(len(vertices)), 0, np.random.default_rng(0)
    for azimuth, elevation in LOOKS + [(2 * math.pi * k / VIEWS, 0.0) for k in range(VIEWS)]:
        x, y, visible = seen_at(vertices, dense[0], azimuth, elevation, middle, wide, LOOK_SIZE)
        shown = first & visible
        if shown.sum() < 2 * SMALLEST_LOOK:
            continue
        image = draw(*dense, azimuth, elevation, middle, wide, LOOK_SIZE)
        body = ndimage.binary_closing(image.min(axis=-1) < 240, iterations=2).sum()
        fit = [(sure, mask) for mask, sure in whole(image, spread_points(x[shown], y[shown], rng))
               if sure >= WHOLE_SURE and mask[y[shown], x[shown]].mean() >= WHOLE_HOLDS and mask.sum() <= WHOLE_LARGEST * body]
        if fit:
            used += 1
            seen += visible
            hit += visible & ndimage.binary_dilation(max(fit, key=lambda pair: pair[0])[1], iterations=1)[y, x]
    return first | vote(seen, hit, links, spread=8) if used >= WHOLE_LOOKS else first


def kind_of(item: str) -> str:
    return "shield" if "shield" in item.lower() else "weapon"


def looked_at(sample) -> list[np.ndarray]:
    """The two pictures ``lister`` is shown."""
    few = sample(200_000)
    centre, scale = frame(few[0])
    return [draw(*few, azimuth, 0.0, centre, scale, SIZE) for azimuth in (0.0, math.radians(50))]


def find(vertices, faces, sample, items: list[str], ask, mask, *, log=print) -> tuple[np.ndarray, dict]:
    """Labels (0 body, k item k; found items only) and what was seen of each item."""
    from scipy import ndimage

    few, dense = sample(200_000), sample(600_000)
    centre, scale = frame(few[0])
    pictures = [draw(*few, 2 * math.pi * k / VIEWS, 0.0, centre, scale, SIZE) for k in range(VIEWS)] if items else []
    middle, wide = frame(dense[0])
    links = edges(len(vertices), faces)
    labels, report = np.zeros(len(vertices), np.int64), {}
    for number, item in enumerate(items, 1):
        started = time.monotonic()
        seen, hit, boxed = np.zeros(len(vertices)), np.zeros(len(vertices)), 0
        boxes = [ask(picture, item) for picture in pictures]
        if sum(box is not None for box in boxes) < 3 and kind_of(item) != item.lower():
            boxes = [box if box is not None else ask(picture, kind_of(item)) for box, picture in zip(boxes, pictures)]
        for k, (picture, box) in enumerate(zip(pictures, boxes)):
            if box is None:
                continue
            boxed += 1
            inside = ndimage.binary_dilation(mask(picture, [v / 1000 * SIZE for v in box]), iterations=1)
            x, y, visible = seen_at(vertices, dense[0], 2 * math.pi * k / VIEWS, 0.0, middle, wide, SIZE)
            seen += visible
            hit += visible & inside[y, x]
        first = vote(seen, hit, links, spread=5) if boxed else np.zeros(len(vertices), bool)
        if hasattr(mask, "whole") and first.sum() >= SMALLEST_LOOK:
            first = grown(vertices, dense, first, mask.whole, links, middle, wide)
        seen, hit, looks = np.zeros(len(vertices)), np.zeros(len(vertices)), 0
        for azimuth, elevation in LOOKS if first.sum() >= SMALLEST_LOOK else ():
            x, y, visible = seen_at(vertices, dense[0], azimuth, elevation, middle, wide, LOOK_SIZE)
            shown = first & visible
            if shown.sum() < SMALLEST_LOOK:
                continue
            (x1, x2), (y1, y2) = np.percentile(x[shown], [1, 99]), np.percentile(y[shown], [1, 99])
            again = mask(draw(*dense, azimuth, elevation, middle, wide, LOOK_SIZE), [x1 - 6, y1 - 6, x2 + 6, y2 + 6])
            if again[y[shown], x[shown]].mean() < 0.5:                     # it took something else: this angle does not vote
                continue
            looks += 1
            seen += visible
            hit += visible & ndimage.binary_dilation(again, iterations=1)[y, x]
        taken = vote(seen, hit, links, spread=8) if looks else first
        agreement = float(np.mean((hit / np.maximum(seen, 1))[taken])) if looks and taken.any() else 0.0
        share = float(taken.mean())
        answer = verdict(boxed, looks, agreement, share) if taken.any() or not boxed else "not sure"
        report[item] = {"verdict": answer, "views_with_a_box": boxed, "looks_that_agreed": looks, "agreement": round(agreement, 3),
                        "share_of_surface": round(share, 4), "seconds": round(time.monotonic() - started, 1)}
        if answer == "found":
            labels[taken & (labels == 0)] = number
        log(f"{item}: {json.dumps(report[item])}")
    return labels, report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--items", nargs="*", default=[], help="what the brief puts in the character's hands and on its arms")
    parser.add_argument("--only-named", action="store_true", help="look for these items only, not for what else the pictures show")
    parser.add_argument("--weights", type=Path, required=True, help="a local folder with SAM 2.1's safetensors")
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--model", default="qwen3-vl:8b-instruct", help="the vision model that draws the boxes, in Ollama")
    parser.add_argument("--ollama", default="http://127.0.0.1:11434")
    parser.add_argument("--device", default="cuda", help="for the segmenter")
    parser.add_argument("--cpu", action="store_true", help="run both models on the CPU")
    args = parser.parse_args(argv)
    if args.only_named and not args.items:
        parser.error("--only-named needs --items")
    vertices, faces, sample = surface(args.mesh)
    extra = [] if args.only_named else unnamed(args.items, lister(args.ollama, args.model, cpu=args.cpu)(looked_at(sample)))
    names = [*args.items, *extra]
    cut = masker(args.weights, "cpu" if args.cpu else args.device) if names else None              # empty hands: nothing to load it for
    labels, report = find(vertices, faces, sample, names, boxer(args.ollama, args.model, cpu=args.cpu), cut, log=lambda line: print(line, flush=True))
    # Nobody asked for the extra ones: one that is not surely found is no reason to let the rig guess, so it is only told.
    unsure = {name: report.pop(name) for name in extra if report[name]["verdict"] != "found"}
    args.output_directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output_directory / "held_items.npz", points=vertices, labels=labels, names=np.array(names))
    (args.output_directory / "held_items.json").write_text(json.dumps({"items": report, "not_in_the_brief": extra, "seen_but_not_marked": unsure,
                                                                       "model": args.model}, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
