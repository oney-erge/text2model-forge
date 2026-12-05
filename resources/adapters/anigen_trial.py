"""AniGen (T0): one image in, a rigged mesh out, brought into Forge's articulation kernel (plan §4 T0).

    python anigen_trial.py setup-script --out setup_anigen_wsl.sh      # writes, does not run, a WSL setup
    python anigen_trial.py generate --image CONCEPT.png --out-dir RUN [--wsl-python ...] [--repo ...]   # GPU
    python anigen_trial.py import --glb RUN/mesh.glb --out RIG.npz [--blender ...]                      # CPU

AniGen (MIT code and weights, VAST-AI-Research) generates shape, skeleton and skin in one pass from
a single image. Its bones carry no semantic names, so the import keeps them unnamed: the Labeller
(9B) or ``detection.branches`` names them, and the fused-statue benchmark compares positions. The
output then runs through the same Behaviour Sheet, binding, physics and F3 as every other rig.
Nothing here has been run on this machine yet: the weights (~22 GB) are not downloaded.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

REPO = "https://github.com/VAST-AI-Research/AniGen"
PINNED = "c49db3d6b466537a02ccf2286688903d77af7e4f"

SETUP = f"""#!/usr/bin/env bash
# AniGen in WSL2 for an RTX 5090 (Blackwell needs CUDA >= 12.8). Review before running.
set -euo pipefail
REPO_DIR=${{REPO_DIR:-$HOME/AssetForgeDarknessWorkers/AniGen}}
ENV=${{ENV:-$HOME/miniconda3/envs/anigen}}
[ -d "$REPO_DIR" ] || git clone {REPO} "$REPO_DIR"
git -C "$REPO_DIR" checkout {PINNED}
[ -d "$ENV" ] || conda create -y -p "$ENV" python=3.10
"$ENV/bin/pip" install --index-url https://download.pytorch.org/whl/cu128 torch torchvision
cd "$REPO_DIR" && PATH="$ENV/bin:$PATH" bash setup.sh --basic
# Weights download on first run (ensure_ckpts); ~22 GB. Keep them on a disk with room (WSL root had 59 GB free on 2026-12-03).
"""


def generate(image: Path, out_dir: Path, *, wsl_python: str, repo: str, seed: int = 42, joints_density: int = 1) -> dict:
    windows = str(image.resolve()).replace("\\\\", "/")
    drive, rest = windows[0].lower(), windows[2:]
    wsl_image = f"/mnt/{drive}{rest}"
    out = str(out_dir.resolve()).replace("\\\\", "/")
    wsl_out = f"/mnt/{out[0].lower()}{out[2:]}"
    command = ["wsl.exe", "-d", "Ubuntu-24.04", "--", "bash", "-lc",
               f"cd {repo} && {wsl_python} example.py --image_path '{wsl_image}' --output_dir '{wsl_out}' --seed {seed} "
               f"--joints_density {joints_density} --output_name anigen"]
    subprocess.run(command, check=True)
    return {"glb": str(out_dir / "anigen" / "mesh.glb")}


def import_rig(glb: Path, out: Path, blender: str) -> dict:
    adapter = Path(__file__).resolve().parent / "articulation_blend_export.py"
    subprocess.run([blender, "--background", "--factory-startup", "--python", str(adapter), "--", "--import", str(glb),
                    "--out", str(out)], check=True, capture_output=True, text=True)
    return json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(prog="anigen_trial")
    commands = parser.add_subparsers(dest="command", required=True)
    s = commands.add_parser("setup-script")
    s.add_argument("--out", type=Path, required=True)
    g = commands.add_parser("generate")
    g.add_argument("--image", type=Path, required=True)
    g.add_argument("--out-dir", type=Path, required=True)
    g.add_argument("--wsl-python", default="/home/oneye/miniconda3/envs/anigen/bin/python")
    g.add_argument("--repo", default="/home/oneye/AssetForgeDarknessWorkers/AniGen")
    g.add_argument("--seed", type=int, default=42)
    i = commands.add_parser("import")
    i.add_argument("--glb", type=Path, required=True)
    i.add_argument("--out", type=Path, required=True)
    i.add_argument("--blender", required=True)
    args = parser.parse_args()
    if args.command == "setup-script":
        args.out.write_text(SETUP, encoding="utf-8")
        print(f"wrote {args.out} (not run)")
    elif args.command == "generate":
        print(json.dumps(generate(args.image, args.out_dir, wsl_python=args.wsl_python, repo=args.repo, seed=args.seed)))
    else:
        print(json.dumps(import_rig(args.glb, args.out, args.blender), indent=1))


if __name__ == "__main__":
    main()
