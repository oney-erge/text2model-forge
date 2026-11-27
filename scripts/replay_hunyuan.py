"""Replay Hunyuan3D from one saved image while recording time and mesh measurements."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

from text2model_forge import trace
from text2model_forge.env_snapshot import snapshot
from text2model_forge.mesh_measures import measure
from text2model_forge.studio_comfy import StudioComfyClient as ComfyClient, hunyuan3d_workflow


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8188")
    parser.add_argument("--seed", type=int, default=7132026)
    parser.add_argument("--steps", type=int, nargs="+", default=[20, 10, 5])
    parser.add_argument("--octree", type=int, default=256)
    parser.add_argument("--timeout", type=float, default=1800)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    records = args.out / "results.jsonl"
    if records.exists():
        raise FileExistsError(f"{records} already exists; choose a new output folder")
    image = args.image.read_bytes()
    manifest = {
        "image": str(args.image.resolve()), "image_sha256": hashlib.sha256(image).hexdigest(),
        "url": args.url, "seed": args.seed, "steps": args.steps, "octree": args.octree,
        "timeout_seconds": args.timeout,
    }
    (args.out / "inputs.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    environment = snapshot(SimpleNamespace(comfy_url=args.url))
    (args.out / "env.json").write_text(json.dumps(environment, indent=2) + "\n", encoding="utf-8")
    client = ComfyClient(args.url)
    uploaded = client.upload_image(f"replay-{manifest['image_sha256'][:20]}.png", image)
    failed = False
    with trace.activate(args.out / "trace.jsonl"):
        for steps in args.steps:
            destination = args.out / f"steps-{steps}"
            destination.mkdir(exist_ok=False)
            workflow = hunyuan3d_workflow(image=uploaded, prefix=f"replay-{steps}", seed=args.seed,
                                         steps=steps, octree_resolution=args.octree)
            (destination / "workflow.json").write_text(json.dumps(workflow, indent=2) + "\n", encoding="utf-8")
            record = {"steps": steps}
            started = time.perf_counter()
            try:
                output = client.generate(workflow=workflow, destination=destination, timeout_seconds=args.timeout)
                record["generation_seconds"] = round(time.perf_counter() - started, 3)
                mesh = next(path for path in output if path.suffix.lower() == ".glb")
                record["mesh"] = str(mesh.relative_to(args.out))
                record["mesh_sha256"] = hashlib.sha256(mesh.read_bytes()).hexdigest()
                measurement_started = time.perf_counter()
                record["measurements"] = measure(mesh).to_dict()
                record["measurement_seconds"] = round(time.perf_counter() - measurement_started, 3)
                record["status"] = "completed"
            except Exception as exc:
                failed = True
                record["generation_seconds"] = round(time.perf_counter() - started, 3)
                record["status"] = "error"
                record["error"] = f"{type(exc).__name__}: {exc}"
            with records.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record) + "\n")
            print(json.dumps(record), flush=True)
            if failed:
                break
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
