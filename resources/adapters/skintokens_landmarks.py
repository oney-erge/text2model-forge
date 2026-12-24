"""Forge's biped landmarks for a mesh, from the skeleton SkinTokens predicts for it.

    python skintokens_landmarks.py --mesh candidate.glb --output-directory DIR [--command JSON] [--rigged RIG.glb]

Runs the rigger (by default ``skintokens_shim/run.sh`` in WSL, on the GPU, about a minute), reads its skeleton by shape
(``text2model_forge.articulation.biped_landmarks``) and writes ``DIR/landmarks.json``: the 26 named positions the D4 rig is
built from, in the mesh's own Blender coordinates. ``--rigged`` reads an existing rigged GLB instead of running the rigger.
Exits 1 with the reason on one line when the rigger fails or its skeleton is not a biped; D4 then keeps its own proportions."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from text2model_forge.articulation.biped_landmarks import NotABiped, landmarks_from_skeleton, read_positions, read_skin  # noqa: E402

RIGGER = "SkinTokens (VAST-AI, MIT), commit 273b691d35989d71cd17ff2895fdc735097b92d1"
SAME_BODY = 0.02          # of the height: the rigger's copy of the mesh and the mesh itself may differ by this much at the bounds


def to_wsl(path: Path) -> str:
    resolved = path.resolve()
    return f"/mnt/{resolved.drive[0].lower()}{resolved.as_posix()[2:]}"


def default_command() -> list[str]:
    return ["wsl.exe", "-e", "bash", to_wsl(Path(__file__).resolve().parent / "skintokens_shim" / "run.sh")]


def landmarks_for(mesh: Path, rigged: Path) -> dict:
    """The landmarks in ``mesh``'s coordinates. The rigger writes its own copy of the mesh; when the two differ at the bounds
    the landmarks are carried over by the bounding boxes."""
    joints, parents, vertices = read_skin(rigged)
    result = landmarks_from_skeleton(joints, parents, vertices)
    body = read_positions(mesh)
    low, high, own_low, own_high = body.min(axis=0), body.max(axis=0), vertices.min(axis=0), vertices.max(axis=0)
    height = float(high[2] - low[2])
    shift = float(max(np.abs(own_low - low).max(), np.abs(own_high - high).max())) / max(height, 1e-9)
    if shift > SAME_BODY:
        scale = (high - low) / np.maximum(own_high - own_low, 1e-9)
        result["landmarks"] = {name: [float(v) for v in (np.asarray(place) - own_low) * scale + low]
                               for name, place in result["landmarks"].items()}
    result.update(rigger=RIGGER, mesh=str(mesh), rigged=str(rigged), bounds_shift_of_height=round(shift, 4),
                  carried_by_bounds=shift > SAME_BODY)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--command", help="JSON list: the rigger's command; the mesh and the output GLB are appended (as WSL paths "
                                          "when it starts with wsl.exe)")
    parser.add_argument("--rigged", type=Path, help="an already rigged GLB of this mesh: the rigger is not run")
    parser.add_argument("--timeout-seconds", type=float, default=900.0)
    args = parser.parse_args(argv)
    out = args.output_directory.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rigged = args.rigged.resolve() if args.rigged else out / "skintokens_rig.glb"
    try:
        if args.rigged is None:
            command = json.loads(args.command) if args.command else default_command()
            path = to_wsl if Path(command[0]).name.lower() == "wsl.exe" else (lambda p: str(p.resolve()))
            done = subprocess.run([*command, path(args.mesh), path(rigged)], capture_output=True, text=True, encoding="utf-8",
                                  errors="replace", timeout=args.timeout_seconds)
            (out / "skintokens.log").write_text((done.stdout or "") + (done.stderr or ""), encoding="utf-8")
            if done.returncode != 0 or not rigged.is_file():
                raise RuntimeError(f"the rigger exited {done.returncode} (see skintokens.log)")
        result = landmarks_for(args.mesh.resolve(), rigged)
    except (NotABiped, RuntimeError, OSError, ValueError, subprocess.TimeoutExpired) as error:
        print(f"skintokens landmarks unavailable: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    (out / "landmarks.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"landmarks": str(out / "landmarks.json"), "joints": result["joints"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
