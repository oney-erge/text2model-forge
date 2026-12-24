"""CPU pose and face observations for an image used in an aligned reconstruction."""

import argparse
import hashlib
import json
from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions
from PIL import Image


def observe(source, pose_model, face_model=None):
    with Image.open(source) as original:
        rgba = original.convert("RGBA")
    background = Image.new("RGBA", rgba.size, (128, 128, 128, 255))
    background.alpha_composite(rgba)
    rgb = background.convert("RGB")

    def native(im):
        return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(im))

    with vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(pose_model)), num_poses=1
        )
    ) as detector:
        result = detector.detect(native(rgb))
    if len(result.pose_landmarks) != 1:
        raise ValueError("expected one measured person in the source image")

    def points(items):
        return [
            {
                "x": p.x,
                "y": p.y,
                "z": p.z,
                "visibility": p.visibility,
                "presence": p.presence,
            }
            for p in items
        ]

    pose = points(result.pose_landmarks[0])
    world = points(result.pose_world_landmarks[0])
    output = {
        "image_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "pose_model_sha256": hashlib.sha256(pose_model.read_bytes()).hexdigest(),
        "pose": pose,
        "pose_world": world,
        "face": [],
        "eye_pixels": {},
    }
    if face_model is not None:
        facial_pose = np.array(
            [[p["x"] * rgb.width, p["y"] * rgb.height] for p in pose[:11]]
        )
        centre = (facial_pose.min(axis=0) + facial_pose.max(axis=0)) / 2
        side = max(64, int(np.ptp(facial_pose, axis=0).max() * 2.8))
        left, top = np.floor(centre - side / 2).astype(int)
        crop = rgb.crop((left, top, left + side, top + side)).resize((512, 512))
        with vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(face_model)), num_faces=1
            )
        ) as detector:
            face = detector.detect(native(crop))
        output["face_model_sha256"] = hashlib.sha256(
            face_model.read_bytes()
        ).hexdigest()
        if face.face_landmarks:
            output["face"] = [
                {"x": p.x * side + left, "y": p.y * side + top, "z": p.z}
                for p in face.face_landmarks[0]
            ]
            if len(output["face"]) >= 478:
                for label, index in (
                    ("right_iris", 468),
                    ("left_iris", 473),
                    ("right_eye_outer", 33),
                    ("left_eye_outer", 263),
                    ("nose", 1),
                ):
                    point = output["face"][index]
                    output["eye_pixels"][label] = [point["x"], point["y"]]
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--pose-model", type=Path, required=True)
    parser.add_argument("--face-model", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = observe(args.image, args.pose_model, args.face_model)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
