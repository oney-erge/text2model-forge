"""Preview a timing change on one GLB clip. Only dense, floating-point TRS tracks are supported."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import struct
from dataclasses import dataclass

import numpy as np

from ..articulation.motion import quat_slerp, quat_to_matrix


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _number(value: float) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _item(sequence: list, index: int) -> dict:
    _require(type(index) is int and 0 <= index < len(sequence), "invalid GLB index")
    return sequence[index]


def _accessor(doc: dict, blob: bytes, index: int, kind: str) -> np.ndarray:
    a = _item(doc["accessors"], index)
    _require(
        a["type"] == kind and a["componentType"] == 5126 and "sparse" not in a and not a.get("normalized"),
        "expected a dense float animation accessor",
    )
    view = _item(doc["bufferViews"], a["bufferView"])
    width = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}[kind]
    length, count = view["byteLength"], a["count"]
    base, offset = view.get("byteOffset", 0), a.get("byteOffset", 0)
    stride = view.get("byteStride", width * 4)
    _require(
        view["buffer"] == 0
        and not view.get("extensions")
        and all(type(x) is int and x >= 0 for x in (base, offset, length, count, stride))
        and count > 0
        and stride >= width * 4
        and stride % 4 == (base + offset) % 4 == 0
        and offset + (count - 1) * stride + width * 4 <= length
        and base + length <= doc["buffers"][0]["byteLength"],
        "invalid animation buffer view",
    )
    out = np.ndarray((count, width), "<f4", blob, base + offset, (stride, 4)).astype(float)
    _require(np.isfinite(out).all(), "non-finite animation keys")
    return out


@dataclass
class _Clip:
    doc: dict
    blob: bytes
    index: int
    times: dict[int, np.ndarray]
    tracks: dict[tuple[int, str], tuple[int, np.ndarray, str]]

    @property
    def grid(self) -> np.ndarray:
        return np.unique(np.concatenate(list(self.times.values())))

    def segment(self, start: float, end: float) -> tuple[int, int]:
        grid = self.grid
        i, j = (int(np.argmin(abs(grid - t))) for t in (start, end))
        _require(
            i < j and abs(grid[i] - start) <= 1e-6 and abs(grid[j] - end) <= 1e-6,
            "choose clip key boundaries within the animation",
        )
        for index, values, mode in self.tracks.values():
            if mode == "STEP" or np.ptp(values, axis=0).max() < 1e-6:
                continue
            # A rate break inside a moving linear interval would alter the poses between its keys.
            keys = self.times[index]
            for edge in (grid[i], grid[j]):
                if keys[0] < edge < keys[-1]:
                    _require(edge in keys, "choose a key boundary on every moving track")
        return i, j

    def sample(self, node: int, path: str, at: np.ndarray, default: tuple) -> np.ndarray:
        track = self.tracks.get((node, path))
        if track is None:
            value = np.asarray(self.doc["nodes"][node].get(path, default), dtype=float)
            _require(value.shape == (len(default),) and np.isfinite(value).all(), "invalid joint transform")
            return value
        index, values, mode = track
        keys = self.times[index]
        low = (np.searchsorted(keys, at, side="right") - 1).clip(0, len(keys) - 1)
        if mode == "STEP" or len(keys) == 1:
            return values[low]
        low = low.clip(max=len(keys) - 2)
        fraction = ((at - keys[low]) / (keys[low + 1] - keys[low])).clip(0, 1)[:, None]
        a, b = values[low], values[low + 1]
        if path == "rotation":
            return quat_slerp(a, b, fraction)
        return a + (b - a) * fraction

    def speed(self, joint: str, i: int, j: int) -> float:
        """Mean signed velocity of the named joint origin along world +Z over the selected interval."""
        nodes = self.doc["nodes"]
        matches = [n for n, node in enumerate(nodes) if node.get("name") == joint]
        _require(isinstance(joint, str) and joint.strip() and len(matches) == 1, "expected one named joint")
        parents = {}
        for n, node in enumerate(nodes):
            for child in node.get("children", []):
                _item(nodes, child)
                _require(child not in parents, "joint has multiple parents")
                parents[child] = n
        at = self.grid[[i, j]]
        points = np.zeros((2, 3))
        n, seen = matches[0], set()
        while n is not None:
            _require(n not in seen and "matrix" not in nodes[n], "expected a TRS tree")
            seen.add(n)
            q = self.sample(n, "rotation", at, (0, 0, 0, 1))
            _require(np.allclose(np.linalg.norm(q, axis=-1), 1, atol=1e-4), "invalid joint rotation")
            points *= self.sample(n, "scale", at, (1, 1, 1))
            points = np.einsum("...ij,...j->...i", quat_to_matrix(q), points)
            points += self.sample(n, "translation", at, (0, 0, 0))
            n = parents.get(n)
        speed = float((points[1, 2] - points[0, 2]) / (at[1] - at[0]))
        _require(math.isfinite(speed), "invalid world-space velocity")
        return speed


def _unpack_glb(data: bytes) -> tuple[dict, bytes]:
    try:
        tag, version, total, size, kind = struct.unpack_from("<4sIII4s", data)
        _require((tag, version, total, kind) == (b"glTF", 2, len(data), b"JSON") and size % 4 == 0, "expected GLB 2")
        doc = json.loads(data[20 : 20 + size])
        length, kind = struct.unpack_from("<I4s", data, 20 + size)
        blob = data[28 + size :]
        _require(
            doc["asset"]["version"] == "2.0"
            and kind == b"BIN\0"
            and length == len(blob)
            and length % 4 == 0
            and len(doc["buffers"]) == 1
            and "uri" not in doc["buffers"][0]
            and 0 <= length - doc["buffers"][0]["byteLength"] < 4,
            "expected one embedded GLB buffer",
        )
        return doc, blob
    except (AttributeError, KeyError, TypeError, IndexError, struct.error, OverflowError) as exc:
        raise ValueError("malformed GLB envelope") from exc


def _pack_glb(doc: dict, binary: bytes | bytearray) -> bytes:
    header = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode()
    header += b" " * (-len(header) % 4)
    return (
        struct.pack("<4sIII4s", b"glTF", 2, 28 + len(header) + len(binary), len(header), b"JSON")
        + header
        + struct.pack("<I4s", len(binary), b"BIN\0")
        + binary
    )


def _read(data: bytes, clip: str) -> _Clip:
    doc, blob = _unpack_glb(data)
    try:
        matches = [i for i, a in enumerate(doc["animations"]) if a.get("name") == clip]
        _require(isinstance(clip, str) and clip.strip() and len(matches) == 1, "expected one matching clip")
        anim = doc["animations"][matches[0]]
        times, tracks, used = {}, {}, set()
        for channel in anim["channels"]:
            target = channel["target"]
            n, path = target["node"], target["path"]
            _require(
                path in ("translation", "rotation", "scale", "weights")
                and not target.get("extensions")
                and "matrix" not in _item(doc["nodes"], n)
                and (n, path) not in tracks,
                "expected unique TRS channels",
            )
            sampler = _item(anim["samplers"], channel["sampler"])
            used.add(channel["sampler"])
            mode, index = sampler.get("interpolation", "LINEAR"), sampler["input"]
            _require(mode in ("STEP", "LINEAR") and not sampler.get("extensions"), "unsupported interpolation")
            if index not in times:
                keys = _accessor(doc, blob, index, "SCALAR").ravel()
                _require(keys[0] >= 0 and (np.diff(keys) > 0).all(), "non-increasing key times")
                times[index] = keys
            if path == "weights":
                mesh = _item(doc["meshes"], doc["nodes"][n]["mesh"])
                counts = {len(p.get("targets", [])) for p in mesh["primitives"]}
                _require(len(counts) == 1 and next(iter(counts)) > 0, "inconsistent morph target count")
                width = next(iter(counts))
                values = _accessor(doc, blob, sampler["output"], "SCALAR").reshape(-1, width)
            else:
                values = _accessor(doc, blob, sampler["output"], "VEC4" if path == "rotation" else "VEC3")
            _require(len(values) == len(times[index]), "time and pose counts differ")
            if path == "rotation":
                _require(np.allclose(np.linalg.norm(values, axis=1), 1, atol=1e-4), "invalid quaternion")
            tracks[n, path] = index, values, mode
        _require(times and len(used) == len(anim["samplers"]), "empty or unused animation sampler")
        return _Clip(doc, blob, matches[0], times, tracks)
    except (AttributeError, KeyError, TypeError, IndexError, struct.error, OverflowError) as exc:
        raise ValueError("malformed GLB animation") from exc


def _rewrite(source: _Clip, start: float, end: float, rate: float) -> bytes:
    doc, binary = copy.deepcopy(source.doc), bytearray(source.blob)
    mapped = {}
    # Time accessors can be shared across clips. Append one new copy per distinct clock.
    for sampler in doc["animations"][source.index]["samplers"]:
        index = sampler["input"]
        if index not in mapped:
            t = source.times[index]
            keys = (t + (1 / rate - 1) * np.clip(t - start, 0, end - start)).astype("<f4")
            _require(np.isfinite(keys).all() and (np.diff(keys) > 0).all(), "timing collision")
            mapped[index] = len(doc["accessors"])
            doc["accessors"].append(
                {
                    "bufferView": len(doc["bufferViews"]),
                    "componentType": 5126,
                    "count": len(keys),
                    "type": "SCALAR",
                    "min": [float(keys[0])],
                    "max": [float(keys[-1])],
                }
            )
            doc["bufferViews"].append({"buffer": 0, "byteOffset": len(binary), "byteLength": keys.nbytes})
            binary.extend(keys.tobytes())
        sampler["input"] = mapped[index]
    doc["buffers"][0]["byteLength"] = len(binary)
    return _pack_glb(doc, binary)


def _verify(source: _Clip, edited: _Clip, start: float, end: float, rate: float) -> float:
    """Re-read the result. Undo only the allowed layout changes and compare the entire document."""
    _require(edited.blob.startswith(source.blob), "original binary changed")
    restored = copy.deepcopy(edited.doc)
    restored["buffers"][0]["byteLength"] = source.doc["buffers"][0]["byteLength"]
    for key in ("accessors", "bufferViews"):
        del restored[key][len(source.doc[key]) :]
    old = source.doc["animations"][source.index]["samplers"]
    new = restored["animations"][source.index]["samplers"]
    for a, b in zip(old, new, strict=True):
        t, u = source.times[a["input"]], edited.times[b["input"]]
        expected = np.where(t < start, t, start + (np.minimum(t, end) - start) / rate + np.maximum(0, t - end))
        _require(np.allclose(u, expected, rtol=0, atol=1e-5), "incorrect timing")
        b["input"] = a["input"]
    _require(restored == source.doc, "changed data outside the requested clocks")
    before, after = source.grid, edited.grid
    _require(len(before) == len(after), "timing collision across channels")
    drift = max(
        float(np.max(abs(source.sample(n, path, before, ()) - edited.sample(n, path, after, ()))))
        for n, path in source.tracks
    )
    _require(drift < 1e-5, "pose drift at corresponding keys")
    return drift


def _source(data: bytes, source_sha256: str, clip: str, start_s: float, end_s: float) -> tuple[_Clip, int, int]:
    _require(isinstance(data, bytes) and hashlib.sha256(data).hexdigest() == source_sha256, "stale GLB")
    _require(_number(start_s) and _number(end_s) and 0 <= start_s < end_s, "invalid time range")
    source = _read(data, clip)
    return source, *source.segment(start_s, end_s)


def _receipt(source: _Clip, edited: _Clip, data: bytes, sha: str, start: float, end: float, rate: float) -> dict:
    drift = _verify(source, edited, start, end, rate)
    return {
        "source_sha256": sha,
        "result_sha256": hashlib.sha256(data).hexdigest(),
        "clip": source.doc["animations"][source.index]["name"],
        "start_s": start,
        "end_s": end,
        "selected_rate": rate,
        "seconds": [float(source.grid[-1]), float(edited.grid[-1])],
        "samples": len(source.grid),
        "max_local_component_drift": drift,
        "other_clips_preserved": len(source.doc["animations"]) - 1,
        "original_binary_preserved": True,
        "pose_keys_preserved": True,
        "clock_checked": True,
        "release": "unreviewed preview",
    }


def retime(
    data: bytes, *, source_sha256: str, clip: str, start_s: float, end_s: float, rate: float
) -> tuple[bytes, dict]:
    """Scale playback speed between two key times. Later intervals keep their original lengths."""
    _require(_number(rate) and 0.5 <= rate <= 1.5 and rate != 1, "invalid playback rate")
    source, _, _ = _source(data, source_sha256, clip, start_s, end_s)
    result = _rewrite(source, start_s, end_s, rate)
    return result, _receipt(source, _read(result, clip), result, source_sha256, start_s, end_s, rate)


def optimize(
    data: bytes, *, source_sha256: str, clip: str, start_s: float, end_s: float, target_m_s: float, joint: str
) -> tuple[bytes, dict]:
    """Keep a verified trial only if it improves mean forward speed. A rollback returns the source bytes."""
    _require(_number(target_m_s) and 0 < target_m_s <= 3, "target speed must be in (0, 3] m/s")
    source, i, j = _source(data, source_sha256, clip, start_s, end_s)
    baseline = best = source.speed(joint, i, j)
    result = data
    receipt = _receipt(source, source, data, source_sha256, start_s, end_s, 1.0)
    trials = []
    for rate in (0.75, 0.9, 1.25):
        trial = {"rate": rate}
        trials.append(trial)
        try:
            candidate = _rewrite(source, start_s, end_s, rate)
            edited = _read(candidate, clip)
            proof = _receipt(source, edited, candidate, source_sha256, start_s, end_s, rate)
            speed = edited.speed(joint, i, j)
            trial.update(speed_m_s=speed, absolute_error_m_s=abs(speed - target_m_s))
            if baseline > 0 and abs(speed - target_m_s) < abs(best - target_m_s):
                best, result, receipt = speed, candidate, proof
        except ValueError as exc:
            trial["rejected"] = str(exc)
    receipt.update(
        joint=joint,
        target_m_s=target_m_s,
        baseline_m_s=baseline,
        achieved_m_s=best,
        trials=trials,
        rolled_back=result is data,
    )
    return result, receipt
