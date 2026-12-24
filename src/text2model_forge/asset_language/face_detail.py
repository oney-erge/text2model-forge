"""Recover registered facial detail by inverting the GLB's bilinear color sampler.

A UV island may be smaller than a source pixel. Direct texel-center projection
then misses the samples that actually contribute to a rendered eye. Work in
screen space, fit the four texels of each visible sample together and keep
every texel accessible from outside the observed face patch fixed.
"""

from __future__ import annotations

import hashlib
import io

import numpy as np
from PIL import Image, ImageFilter

from .appearance_audit import _first_hit, _load, _render
from .texture_regions import _replace_image, _source


def _portrait(reference, points):
    """A face oval oriented by measured eye roll, in original image pixels."""
    try:
        landmarks = np.array([[p["x"], p["y"]] for p in points["face"]], float)
        eyes = np.array([points["eye_pixels"][k] for k in ("right_iris", "left_iris")], float)
    except (KeyError, ValueError, TypeError):
        return None
    if (len(landmarks) < 3 or eyes.shape != (2, 2)
            or not np.isfinite(eyes).all() or not np.isfinite(landmarks).all()
            or (landmarks < 0).any() or (landmarks >= reference.size).any()
            or (eyes < 0).any() or (eyes >= reference.size).any()):
        return None
    across = eyes[1] - eyes[0]
    baseline = np.linalg.norm(across)
    # At least four source samples per eye are needed to distinguish an iris.
    if baseline < 8 or across[0] <= 0:
        return None
    x, y = across / baseline
    frame = np.array([[x, -y], [y, x]])
    local = landmarks @ frame
    radii = np.ptp(local, axis=0) / 2
    center = ((local.min(0) + local.max(0)) / 2) @ frame.T
    if (np.min(radii) <= 0
            or np.any(np.linalg.norm((eyes-center) @ frame / radii, axis=1) >= 1)):
        return None
    # Include surrounding hair, ears and neck. Keep enough unedited samples
    # for boundary constraints when the original face already fills the view.
    span = np.abs(frame) @ radii
    extent = span * np.clip(255 / span.max(), 1.25, 2.05)
    start = np.maximum(0, np.floor(center-extent).astype(int))
    end = np.minimum(reference.size, np.ceil(center+extent).astype(int))
    crop = reference.crop((*start, *end))
    if max(crop.size) > 512:
        return None
    return crop, start, center-start, frame / radii, eyes-start, baseline


def _pinned(uv, faces, visible, width, height):
    """Conservative sampler footprints of unseen triangles, including UV seams.

    Use a difference array of UV rectangles. Work is linear in the number of
    faces plus the atlas area, even when a hidden chart overlaps the whole face.
    Freeze both border rows and columns for all glTF wrap modes.
    """
    corners = (uv * [width, height] - .5)[faces[~visible]]
    lo = np.floor(corners.min(axis=1)).astype(int)
    hi = np.floor(corners.max(axis=1)).astype(int) + 2
    x0, y0 = np.maximum(lo, 0).T
    x1, y1 = np.minimum(hi, [width, height]).T
    counts = np.zeros((height+1, width+1), np.int32)
    for col, row, delta in ((x0, y0, 1), (x1, y0, -1), (x0, y1, -1), (x1, y1, 1)):
        np.add.at(counts, (row, col), delta)
    for axis in (0, 1):
        counts.cumsum(axis=axis, dtype=np.int32, out=counts)
    pinned = counts[:-1, :-1] > 0
    pinned[:, [0, -1]] = True
    pinned[[0, -1]] = True
    return pinned


def _linear(display):
    c = display / 255
    return np.where(c <= .04045, c / 12.92, ((c+.055)/1.055)**2.4)


def _exposure(xyz, faces, visible, sample_faces, basis, support):
    """Taper near hidden surfaces in mesh space, across split UV islands.

    Projecting up to the last visible sample creates hard color cuts on the
    far side of a nose or brow. Accumulate observed support at coincident
    vertices. A boundary touches a hidden triangle, so its correction tends
    to zero. Spread this constraint one edge inward before interpolation.
    """
    coords, index = np.unique(xyz, axis=0, return_inverse=True)
    triangles = index.ravel()[faces]
    ids = triangles[sample_faces]
    mass = np.bincount(ids.ravel(), weights=basis.ravel(), minlength=len(coords))
    total = np.bincount(ids.ravel(), weights=(support[:, None] * basis).ravel(),
                        minlength=len(coords))
    strength = total / np.maximum(mass, 1e-9)
    strength[triangles[~visible]] = 0
    adjacent = triangles[visible]
    minimum = strength.copy()
    np.minimum.at(minimum, adjacent, strength[adjacent].min(axis=1)[:, None])
    return np.einsum("ij,ij->i", basis, ((strength+minimum)*.5)[ids]).clip(0, 1)


def _display(linear):
    return 255 * np.where(linear <= .0031308, linear*12.92, 1.055*linear**(1/2.4)-.055)


def _fit(texels, taps, weights, target, locked):
    """Bounded linear-light least squares with a native-albedo prior.

    A is the four-tap sampling matrix. For nonnegative rows summing to one,
    diag(A.T @ 1) bounds A.T @ A from above. This gives a stable diagonal
    update with no dense texture Jacobian and no dependency on a GPU solver.
    """
    original = _linear(texels)
    values = original.copy()
    mass = np.bincount(taps.ravel(), weights=weights.ravel(), minlength=len(values))
    prior = .02 * np.median(mass[mass > 0])
    step = np.where(locked, 0., 1 / (mass + prior))[:, None]
    for _ in range(8):
        error = target - np.einsum("ij,ijk->ik", weights, values[taps])
        update = np.stack([
            np.bincount(taps.ravel(), weights=(weights * channel[:, None]).ravel(),
                        minlength=len(values))
            for channel in error.T
        ], axis=1)
        values = np.clip(values + step * (update + prior * (original - values)), 0, 1)
    return np.rint(_display(values)).astype(np.uint8)


def _measure(source, offset, scale, shape, reference, masks):
    """Measure decoded pixels at native resolution, independently of the fitting grid."""
    xyz, faces, materials, two_sided = _load(source)
    rgb, _, seen = _render(xyz, faces, materials, two_sided, offset, scale, shape)
    error = np.abs(rgb.astype(float) - reference)
    gradients = [np.array(np.gradient(x @ [.2126, .7152, .0722])) for x in (rgb, reference)]
    metrics = {}
    for name, mask in masks.items():
        valid = seen & mask
        if not valid.any():
            return None
        a, b = (field[:, valid].ravel() for field in gradients)
        metrics[name+"_rgb_mae"] = float(error[valid].mean())
        metrics[name+"_gradient_cosine"] = float(a @ b / max(np.linalg.norm(a)*np.linalg.norm(b), 1e-9))
        metrics[name+"_samples"] = int(valid.sum())
    return metrics


def refine_face(source: bytes, reference: Image.Image, points: dict):
    """Refine a registered +Z-front, Y-up static body after global paint.

    The caller verifies the image/landmark hash and front registration. No
    landmarks are synthesized. Return the exact input when the visible support
    is uncertain or either eye regresses after GLB serialization.
    """
    digest = hashlib.sha256(source).hexdigest()
    report = dict(view="front", method="bilinear face fit", visual_approval=False,
                  source_sha256=digest, result_sha256=digest)

    def skip(reason):
        return source, dict(report, status="skipped", reason=reason)

    portrait = _portrait(reference, points)
    if portrait is None:
        return skip("need a resolved frontal face and two measured irises")
    crop, start, center, frame, eyes, baseline = portrait
    doc, blob, mesh, part, mat, texture, encoded, uv, faces = _source(source, 0, 0)
    if (len(doc["meshes"]) != 1 or len(mesh["primitives"]) != 1 or mat.get("doubleSided")
            or mat.get("alphaMode", "OPAQUE") != "OPAQUE"):
        return skip("face fit requires one opaque single-sided native surface")
    sampler = doc["samplers"][texture["sampler"]] if "sampler" in texture else {}
    if sampler.get("magFilter") == 9728 or sampler.get("minFilter") in (9728, 9984, 9986):
        return skip("face fit requires bilinear sampling")
    with Image.open(io.BytesIO(encoded)) as bitmap:
        width, height = bitmap.size
        if width * height > 4096**2:
            return skip("texture exceeds the local editing budget")
        atlas = np.array(bitmap.convert("RGBA"))

    rows, cols = np.where(np.asarray(reference.convert("RGBA"))[:, :, 3] >= 128)
    xyz = _load(source)[0]
    if not len(rows) or np.ptp(rows) == 0 or not np.ptp(xyz[:, 1]):
        return skip("empty or degenerate projection")
    scale = np.ptp(rows) / np.ptp(xyz[:, 1])
    image_center = np.array([cols.min()+cols.max(), rows.min()+rows.max()]) / 2
    mesh_center = (xyz.max(0) + xyz.min(0)) / 2
    offset = image_center - start - mesh_center[:2] * [scale, -scale]
    pixels = xyz[:, :2] * [scale, -scale] + offset

    # Fit subpixels to recover tiny UV islands. Keep the working set bounded.
    zoom = 3 if max(crop.size) <= 672 // 3 else 1
    crop = crop.convert("RGBA")
    image = np.asarray(crop.resize(tuple(np.array(crop.size)*zoom), Image.Resampling.BICUBIC))
    tri = xyz[faces]
    normal = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    facing = normal[:, 2] / np.maximum(np.linalg.norm(normal, axis=1), 1e-12)
    front = np.flatnonzero(facing > 0)
    _, ids, bary = _first_hit((pixels+.5)*zoom-.5, xyz[:, 2], faces[front], image.shape[:2])
    seen = ids >= 0
    row, col = np.where(seen)
    visible_faces = front[ids[seen]]
    samples = (np.column_stack((col, row))+.5) / zoom - .5
    distance = np.linalg.norm((samples-center) @ frame, axis=1)
    # A smooth feather avoids a projected cutoff on the cheeks. Taper
    # grazing triangles and keep transparent edge colors out of the fit.
    q = np.clip((1.04-distance)/.32, 0, 1)
    confidence = q*q*(3-2*q)
    confidence *= image[row, col, 3] > 250
    for eye in eyes:
        x, y = np.rint((eye+.5)*zoom-.5).astype(int)
        if not (0 <= y < seen.shape[0] and 0 <= x < seen.shape[1]
                and seen[y, x] and image[y, x, 3] > 250):
            return skip("iris falls outside the visible face")
    if not confidence.any():
        return skip("no safely visible face samples")
    visible = np.zeros(len(faces), bool)
    visible[visible_faces] = True
    pinned = _pinned(uv, faces, visible, width, height)

    coords = np.einsum("ij,ijk->ik", bary[seen], uv[faces[visible_faces]]) * [width, height] - .5
    lower = np.floor(coords).astype(int)
    u, v = (coords-lower).T
    weights = np.column_stack(((1-u)*(1-v), u*(1-v), (1-u)*v, u*v))
    addresses = ((lower[:, 1, None]+[0, 0, 1, 1]) % height * width
                 + (lower[:, 0, None]+[0, 1, 0, 1]) % width)
    active, inverse = np.unique(addresses, return_inverse=True)
    taps = inverse.reshape(addresses.shape)
    locked = pinned.ravel()[active]
    if locked.all():
        return skip("face shares all sampled texels with unobserved surfaces")
    support = np.clip((facing[visible_faces]-.10)/.37, 0, 1)
    if locked.any():
        free = 1 - np.einsum("ij,ij->i", weights, locked[taps])
        support = _exposure(xyz, faces, visible, visible_faces, bary[seen], support * free)
    confidence *= support
    colors = atlas.reshape(-1, 4)[active, :3]
    current = np.einsum("ij,ijk->ik", weights, _linear(colors)[taps])
    observed = image[row, col, :3]
    # Carry high-frequency facial contrast while retaining some native
    # low-frequency lighting. The filter radius follows the inter-iris scale.
    diff = np.full_like(image[:, :, :3], 128)
    diff[row, col] = np.clip(128 + (observed-_display(current))/2, 0, 255)
    smooth = Image.fromarray(diff).filter(ImageFilter.GaussianBlur(float(zoom*baseline*.30)))
    low = np.asarray(smooth)[row, col].astype(float)*2 - 255
    # Outside the measured oval a reference can disagree with the native
    # hairline, collar or contour. Transfer only locally supported details.
    # Erode alpha in the original resolution so edge spill never becomes a
    # colored stripe on a cheek or strand of hair.
    outer = np.clip((1.92-distance)/.56, 0, 1)
    agreement = 1 / (1 + (np.linalg.norm(low, axis=1) / 55)**4)
    radius = max(1, round(.05*baseline))
    matte = crop.getchannel("A").filter(ImageFilter.MinFilter(2*radius+1))
    agreement *= np.asarray(matte.resize(tuple(image.shape[:2][::-1])))[row, col] > 250
    chroma_shift = np.ptp(observed-_display(current), axis=1)
    agreement /= 1 + (chroma_shift/42)**4
    coverage = outer*outer*(3-2*outer)*agreement*.78
    confidence += (1-q*q*(3-2*q))*support*coverage*(image[row, col, 3] > 250)
    goal = _linear(np.clip(observed-.30*low, 0, 255))
    target = current + confidence[:, None] * (goal-current)
    fitted = _fit(colors, taps, weights, target, locked)
    changed = np.any(fitted != colors, axis=1)
    if not changed.any():
        return skip("no supported face detail changes")
    atlas.reshape(-1, 4)[active, :3] = fitted
    result, _ = _replace_image(doc, blob, 0, 0, part, mat, texture, atlas)

    grid = np.stack(np.meshgrid(np.arange(crop.width), np.arange(crop.height)), axis=-1)
    mask = np.asarray(crop)[:, :, 3] > 250
    regions = {"face": mask & (np.linalg.norm((grid-center) @ frame, axis=2) < .88)}
    for name, eye in zip(("right_eye", "left_eye"), eyes):
        regions[name] = mask & (np.linalg.norm(grid-eye, axis=2) < .24*baseline)
    regions["eyes"] = regions["right_eye"] | regions["left_eye"]
    args = (offset, scale, mask.shape, np.asarray(crop)[:, :, :3], regions)
    before = _measure(source, *args)
    after = _measure(result, *args)
    if before is None or after is None:
        return skip("missing eye patches in decoded geometry")
    if (before["face_rgb_mae"] <= after["face_rgb_mae"]
            or any(before[k+"_rgb_mae"] < after[k+"_rgb_mae"] for k in regions)
            or after["eyes_gradient_cosine"] < before["eyes_gradient_cosine"]):
        return skip("registered error or eye contrast did not improve")
    report.update(status="unreviewed face repair", result_sha256=hashlib.sha256(result).hexdigest(),
                  changed_texels=int(changed.sum()), protected_texels=int(locked.sum()),
                  supersampling=zoom, before=before, after=after)
    return result, report
