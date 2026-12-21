"""Fit a phase-conditioned preference from the locally reviewed RoboMoCap windows.

Usage: python -m scripts.fit_motion_prior PATH_TO_REVIEWED_DATASET --out prior.toml
Only the train partition is read. Evaluation holds out each training performer
in turn, then all training performers contribute to the portable coefficients.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from text2model_forge.articulation.contracts import ArticulationSpec
from text2model_forge.articulation.motion import MotionClip, clip_world
from text2model_forge.asset_language.motion_prior import JUMP, WALK, basis


def selected(root):
    status = json.loads((root/"status.json").read_bytes())
    if status.get("status") != "ready_for_training" or status.get("dataset_version") != "t2-robomocap-v1":
        raise ValueError("expected the reviewed RoboMoCap v1 release")
    with (root/"manifest.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            r = json.loads(line)
            # Both original window and current performer partition must be training-only.
            if (r["split"] != "train" or not r["file"].startswith("windows/train/")
                    or r["tier"] != "A" or r["subset"] != "standard"
                    or r["action"] not in ("jump", "walk_forward") or r["flags"]["derived"]
                    or r["flags"]["review"] or r["props"] or r["style"] != "neutral"
                    or r["text"]["caption_ai"].get("phrase") or abs(r["measurements"]["turn_deg"]) > 10
                    or r["in_place"]):
                continue
            rights = r["rights"]
            if (r["source_id"] != "robomocap" or rights["source_id"] != r["source_id"]
                    or rights["bucket"] != "commercial" or not rights["licence"].startswith("CC BY 4.0")
                    or rights["item_id"] != r["take_id"]):
                raise ValueError(f"unverified provenance: {r['row_id']}")
            path = (root/r["file"]).resolve()
            if not path.is_relative_to((root/"windows/train").resolve()):
                raise ValueError("expected a train window")
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != r["file_sha256"]:
                raise ValueError(f"window hash mismatch: {r['row_id']}")
            with np.load(io.BytesIO(data), allow_pickle=False) as d:
                if any(str(d[key]) != r[key] for key in ("row_id", "action", "source_id", "split", "take_id")):
                    raise ValueError("source metadata mismatch")
                rig = ArticulationSpec.model_validate_json(str(d["spec_json"]))
                clip = MotionClip(float(d["fps"]), d["joint_ids"].tolist(), d["rotations"].astype(float),
                                  d["root_translation"].astype(float))
                body = clip_world(rig, clip)[:, :, :3, 3]/float(d["rest_height"])
            if not np.isfinite(body).all():
                raise ValueError("nonfinite capture")
            yield r, {j.joint_id: body[:, i] for i, j in enumerate(rig.joints)}, clip.fps


def unit(v):
    return v / np.maximum(1.e-9, np.linalg.norm(v, axis=-1, keepdims=True))


def observe(x):
    hip = x["LeftUpLeg"]-x["RightUpLeg"]
    shoulders = x["LeftArm"]-x["RightArm"]
    spine = x["Neck"]-x["Hips"]
    yaw = np.unwrap(np.arctan2(shoulders[:, 1], shoulders[:, 0]))
    pitch = np.arctan2(-spine[:, 1], spine[:, 2])
    back = np.stack((-np.sin(yaw), np.cos(yaw), np.zeros(len(yaw))), axis=-1)
    arms = []
    for side in ("Left", "Right"):
        upper = x[side+"ForeArm"]-x[side+"Arm"]
        lower = x[side+"Hand"]-x[side+"ForeArm"]
        arm = np.arctan2((upper*back).sum(1), -upper[:, 2])-pitch
        flex = np.arccos((unit(upper)*unit(lower)).sum(1).clip(-1, 1))
        arms.append(np.column_stack((arm, flex)))
    pelvic = np.unwrap(np.arctan2(hip[:, 1], hip[:, 0]))
    roll = -np.arcsin(unit(hip)[:, 2].clip(-1, 1))
    return arms, np.column_stack((pelvic, yaw, roll, x["Hips"][:, 0], x["Hips"][:, 2], pitch))


def interp(times, y):
    return np.stack([np.interp(times, np.arange(len(column)), column) for column in y.T], axis=-1)


def strides(x, fps):
    from scipy.signal import find_peaks

    arms, trunk = observe(x)
    # Extremal ankle separation corresponds to double support. One full
    # stride needs two intervening, oppositely signed load transfers.
    spread = x["RightFoot"][:, 1]-x["LeftFoot"][:, 1]
    peaks = find_peaks(abs(spread), height=.20, distance=fps/4, prominence=.10)[0]
    grid = np.linspace(0., 1., 65)
    for a, b, c in zip(peaks, peaks[1:], peaks[2:]):
        if (spread[a]*spread[b] >= 0 or spread[b]*spread[c] >= 0
                or max(b-a, c-b) > .9*fps or max(b-a, c-b) > 1.5*min(b-a, c-b)):
            continue
        if x["Hips"][a, 1]-x["Hips"][c, 1] < .35:
            continue
        phase = np.interp(grid, [0., .5, 1.], [a, b, c])
        cycle = interp(phase, trunk)
        # Remove turn and linear drift. Align into the same left-led frame.
        cycle -= grid[:, None]*(cycle[-1]-cycle[0])
        sign = np.sign(spread[a])
        cycle[:, :4] *= sign
        # Fold both halves using bilateral symmetry.
        left, right = (interp(phase, arm) for arm in arms)
        if sign < 0:
            left, right = right, left
        arm = .5*(left[:-1]+np.roll(right[:-1], 32, axis=0))
        y = np.column_stack((arm, cycle[:-1]))
        y[:, 2:] = .5*(y[:, 2:]+np.roll(y[:, 2:], 32, axis=0)*[-1, -1, -1, -1, 1, 1])
        y -= y.mean(0)
        if np.ptp(y[:, 0]) < np.radians(6.) or np.corrcoef(y[:, 0], np.cos(grid[:-1]*2*np.pi))[0,1] < .4:
            continue
        yield y


def leaps(x, fps):
    arms, trunk = observe(x)
    height = np.minimum(x["LeftToeBase"][:, 2], x["RightToeBase"][:, 2])
    air = height - np.quantile(height, .15) > .025
    starts, ends = np.flatnonzero(air & ~np.r_[False, air[:-1]]), np.flatnonzero(air & ~np.r_[air[1:], False])
    for i, (a, b) in enumerate(zip(starts, ends)):
        if not .13*fps <= b-a <= .75*fps:
            continue
        margin = min(a, len(air)-1-b, round(1.1*fps),
                     a-ends[i-1] if i else a, starts[i+1]-b if i+1<len(starts) else len(air)-1-b)
        if margin < .50*fps:
            continue
        z = x["Hips"][:, 2]
        load = a-margin + np.argmin(z[a-margin:a])
        settle = b + np.argmin(z[b:b+margin])
        if not a-margin < load < a < b < settle < b+margin:
            continue
        phase = np.interp(np.linspace(0., 1., 65), [0., .2, 1/3, 2/3, .8, 1.],
                          [a-margin, load, a, b, settle, b+margin])
        y = interp(phase, np.column_stack((.5*(arms[0]+arms[1]), trunk[:, -1])))
        y -= np.linspace(y[0], y[-1], len(y))
        if np.ptp(y[:, 0]) < np.radians(15.) or np.ptp(y[:, 0]) > np.pi:
            continue
        yield y


def standardize(y):
    return y / np.maximum(1.e-8, abs(y).max(axis=-2, keepdims=True))


def fit(action, samples):
    from text2model_forge.asset_language.controls import _sample

    if not samples:
        raise ValueError(f"no verified {action} samples available")
    n = len(samples[0][1])
    u = np.linspace(0., 1., n, endpoint=action == "jump")
    if action == "walk":
        c, s = np.cos(u*2*np.pi), np.sin(u*2*np.pi)
        reference = np.column_stack((c, -c, -c, c, -s, s, 1-2*c*c, 2*c*s))
    else:
        # Analytic jump for the same takeoff and landing fractions.
        z = _sample(((0.,0.),(.22,1.),(.46,-1.),(.59,-.85),(.79,.7),(1.,0.)), u, "value")
        reference = np.column_stack((z, -z, z))
    X = basis(action, u)
    # Project phase curves into a smooth, low dimensional basis. Penalize
    # acceleration through the Gram matrix of discrete second differences.
    acc = np.diff(X, n=2, axis=0)
    operator = np.linalg.solve(X.T@X+32*acc.T@acc, X.T)
    people = sorted({k for k, _ in samples})
    if len(people) < 3:
        raise ValueError("at least three independent performers are needed")
    data = [standardize(np.stack([y for k, y in samples if k == person])) for person in people]
    means = np.stack([x.mean(axis=0) for x in data])
    scores = []
    for i, x in enumerate(data):
        y = np.delete(means, i, axis=0).mean(axis=0)
        pred = standardize(X @ (operator @ y))
        scores.append([np.mean((x-p)**2, axis=(0,1)) for p in (reference, pred)])
    before, after = np.sqrt(np.mean(scores, axis=0))
    print(action, f"{len(samples)} cycles across {len(people)} training performers")
    print("analytic",before.round(4), np.sqrt(np.mean(before**2)))
    print("phase fit",after.round(4), np.sqrt(np.mean(after**2)))
    coefficients = operator @ means.mean(axis=0)
    # The receiving pose determines the range.
    dense = basis(action, np.linspace(0., 1., 2049)) @ coefficients
    coefficients /= np.maximum(1.e-8, abs(dense).max(axis=0))
    return coefficients.T, before, after, len(people)


def train(root, output):
    windows = {"walk": [], "jump": []}
    records = {}
    for row, x, fps in selected(root):
        label = "jump" if row["action"] == "jump" else "walk"
        for y in (leaps if label == "jump" else strides)(x, fps):
            windows[label].append((row["performer_id"], y))
            records[row["row_id"]] = row["file_sha256"]
    digest = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
    lines = [
        '# Refit with python -m scripts.fit_motion_prior ROOT --out FILE',
        'version = 1',
        'source = "RoboMoCap (BitRobot), arXiv:2611.10994"',
        'url = "https://huggingface.co/datasets/BitRobot/robomocap"',
        'license = "CC BY 4.0"',
        'license_url = "https://creativecommons.org/licenses/by/4.0/"',
        'adaptation = "Normalized joint and load curves fitted from original BVH capture"',
        'dataset = "t2-robomocap-v1"',
        'split = "train"',
        f'window_count = {len(records)}',
        f'window_hashes_sha256 = "{digest}"',
    ]
    for action, keys in (("walk", WALK), ("jump", JUMP)):
        coeff, before, after, n = fit(action, windows[action])
        lines.extend(["", f"[{action}]", f"samples = {len(windows[action])}", f"performers = {n}"])
        for key, values in zip(keys, coeff):
            lines.append(f"{key} = {json.dumps(values.round(9).tolist())}")
        lines.extend([f'[{action}.leave_one_performer_out]',
                      f'channels = {json.dumps(keys)}',
                      f'analytic_rmse = {json.dumps(before.round(6).tolist())}',
                      f'fit_rmse = {json.dumps(after.round(6).tolist())}'])
    with output.open("x", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    train(args.root, args.out)
