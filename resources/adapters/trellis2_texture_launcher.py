"""Launch the existing-mesh TRELLIS.2 texturer inside a configured WSL environment."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

from wsl_launch import windows_path_to_wsl


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distro", default="")
    parser.add_argument("--wsl-python", required=True)
    parser.add_argument("--source", required=True, help="absolute TRELLIS.2 source path inside WSL")
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7132026)
    parser.add_argument("--resolution", type=int, choices=[512, 1024], default=512)
    parser.add_argument("--texture-size", type=int, choices=[1024, 2048, 4096], default=1024)
    args = parser.parse_args()
    worker = Path(__file__).resolve().with_name("trellis2_texture_worker.py")
    command = ["wsl.exe"]
    if args.distro:
        command += ["--distribution", args.distro]
    command += ["--exec", args.wsl_python, windows_path_to_wsl(str(worker)), "--source", args.source,
                "--mesh", windows_path_to_wsl(str(args.mesh)),
                "--reference", windows_path_to_wsl(str(args.reference)),
                "--output", windows_path_to_wsl(str(args.output)),
                "--report", windows_path_to_wsl(str(args.report)),
                "--seed", str(args.seed), "--resolution", str(args.resolution),
                "--texture-size", str(args.texture_size)]
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
