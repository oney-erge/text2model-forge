"""Experimental command-line interface for the articulation kernel."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .contracts import ArticulationSpec, Joint
from .kinematics import forward_kinematics
from .probes import probe_joint
from .repair import request_repair
from .search import SearchRequest, _positions, optimize
from ..localdeploy import LocalDeployStructuredClient


def _fixture() -> tuple[ArticulationSpec, SearchRequest]:
    """A labelled kinematic control, not a generated asset or model run."""
    rig = ArticulationSpec(source_sha256="0" * 64, family="synthetic_control", coordinate_system="right-handed z-up metres",
        joints=[Joint(joint_id="root", kind="fixed", translation=(0, 0, 0), rotation_xyzw=(0, 0, 0, 1), confidence=1),
                Joint(joint_id="hinge", parent_id="root", kind="revolute", translation=(0, 0, 0),
                      rotation_xyzw=(0, 0, 0, 1), axis=(0, 0, 1), lower=-2, upper=2, confidence=1),
                Joint(joint_id="tip", parent_id="hinge", kind="fixed", translation=(1, 0, 0),
                      rotation_xyzw=(0, 0, 0, 1), confidence=1)])
    request = SearchRequest.model_validate({"action": "hinge control", "duration_seconds": 1.0,
        "variables": [{"joint_id": "hinge", "lower": -2, "upper": 2, "initial": 0}],
        "goals": [{"joint_id": "tip", "position": [0, 1, 0], "tolerance": 0.01}], "seed": 7})
    return rig, request


def main() -> int:
    parser = argparse.ArgumentParser(prog="forge-amms", description="Experimental bounded kinematic search; does not produce a rigged GLB.")
    commands = parser.add_subparsers(dest="command", required=True)
    benchmark = commands.add_parser("benchmark", help="Run a labelled synthetic hinge control")
    benchmark.add_argument("--out", type=Path, required=True, help="New JSON report path")
    search = commands.add_parser("optimize", help="Optimize an explicitly supplied articulation graph and search request")
    search.add_argument("--rig", type=Path, required=True)
    search.add_argument("--request", type=Path, required=True)
    search.add_argument("--out", type=Path, required=True, help="New JSON report path")
    search.add_argument("--review-model", help="Optionally request one structured reviewer-guided restart")
    search.add_argument("--review-url", default="http://127.0.0.1:11434/v1")
    search.add_argument("--api-key-env", help="Environment variable containing the reviewer API key")
    probe = commands.add_parser("probe", help="Measure single-joint deformation on a bound mesh")
    probe.add_argument("--rig", type=Path, required=True)
    probe.add_argument("--mesh", type=Path, required=True, help="NPZ with rest, weights and names arrays")
    probe.add_argument("--edges", type=Path, required=True, help="NPZ with edges array")
    probe.add_argument("--regions", type=Path, help="Optional NPZ with named boolean rigid-region masks")
    probe.add_argument("--joint", required=True)
    probe.add_argument("--value", type=float, action="append", required=True, help="Joint value; repeat for multiple poses")
    probe.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")
    if args.command == "probe":
        rig = ArticulationSpec.model_validate_json(args.rig.read_text(encoding="utf-8"))
        with np.load(args.mesh, allow_pickle=False) as mesh, np.load(args.edges, allow_pickle=False) as edge_data:
            regions = {}
            if args.regions:
                with np.load(args.regions, allow_pickle=False) as region_data:
                    regions = {name: region_data[name] for name in region_data.files}
            probes = probe_joint(rig, mesh["rest"], edge_data["edges"], mesh["names"].tolist(), mesh["weights"],
                                 args.joint, args.value, rigid_regions=regions)
        sources = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in
                   (("rig", args.rig), ("mesh", args.mesh), ("edges", args.edges), ("regions", args.regions)) if path}
        payload = {"schema_version": 1, "source_sha256": sources, "probes": probes,
                   "limitations": ["Measurements only, not a calibrated acceptance or export verification.",
                                   "Correct mesh-to-graph coordinates and region masks must be established independently."]}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, allow_nan=False)
            handle.write("\n")
        print(f"measured {len(probes)} poses: {args.out}")
        return 0
    if args.command == "benchmark":
        rig, request = _fixture()
    else:
        rig = ArticulationSpec.model_validate_json(args.rig.read_text(encoding="utf-8"))
        request = SearchRequest.model_validate_json(args.request.read_text(encoding="utf-8"))
    result = optimize(rig, request)
    repair_record = None
    review_failed = False
    if args.command == "optimize" and args.review_model:
        try:
            key = os.environ[args.api_key_env] if args.api_key_env else "local"
            client = LocalDeployStructuredClient(base_url=args.review_url, api_key=key, timeout_seconds=60)
            proposal, revised = request_repair(rig, request, result, client=client, model=args.review_model)
            restarted = optimize(rig, revised)
            use_restart = restarted.best is not None and (
                result.best is None or
                (restarted.status == "target_reached" and result.status != "target_reached") or
                (restarted.status == result.status and restarted.best.score < result.best.score))
            repair_record = {"proposal": proposal.model_dump(mode="json"), "request": revised.model_dump(mode="json"),
                             "result": restarted.model_dump(mode="json"), "selected": use_restart,
                             "original_request": request.model_dump(mode="json"),
                             "original_result": result.model_dump(mode="json")}
            if use_restart:
                result, request = restarted, revised
        except Exception as exc:
            # Keep the original evidence available, and signal the failed requested reviewer.
            repair_record = {"error": f"{type(exc).__name__}: {exc}"}
            review_failed = True
    payload = result.model_dump(mode="json")
    payload["input_kind"] = "synthetic_control" if args.command == "benchmark" else "user_supplied"
    payload["rig"] = rig.model_dump(mode="json")
    payload["request"] = request.model_dump(mode="json")
    payload["reviewer_restart"] = repair_record
    payload["trajectory_samples"] = []
    if result.best:
        values = np.array([result.best.parameters[v.joint_id] for v in request.variables])
        for t in np.linspace(0.0, 1.0, 31):
            positions = _positions(request.variables, values, float(t))
            transforms = forward_kinematics(rig, positions)
            payload["trajectory_samples"].append({"time_fraction": float(t), "joint_values": positions,
                                                  "joint_positions": {key: matrix[:3, 3].tolist() for key, matrix in transforms.items()}})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(f"{result.status}: {args.out} ({len(result.candidates)} candidates; experimental kinematics)")
    return 3 if review_failed else 0 if result.status == "target_reached" else 2


if __name__ == "__main__":
    raise SystemExit(main())
