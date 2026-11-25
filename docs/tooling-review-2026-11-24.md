# Tooling review — 24 November 2026

This review identifies candidates for qualification. Upstream descriptions do not establish
that a worker is compatible with Forge or that its outputs satisfy its gates.

| Candidate | Upstream evidence | Forge decision |
|---|---|---|
| Blender 5.2 LTS | [Blender LTS releases](https://www.blender.org/download/lts/) list 5.2.5 and 4.5.17 as maintained. | Compare against the 4.5 adapter baseline with real import, cleanup, render, export and reimport before changing the default. The Windows machine tested here has no configured Blender. |
| Blender 5.3 | [Blender downloads](https://www.blender.org/download/) identify 5.3.0 as the current stable release. | Evaluate alongside LTS rather than assuming API compatibility. |
| TRELLIS.2 | [Upstream](https://github.com/microsoft/TRELLIS.2) describes image-to-3D with PBR and a Linux/NVIDIA 24 GB prerequisite. | The existing qualification is a single partial 5090 smoke test. Benchmark against InstantMesh using the same inputs and assess license and checkpoint provenance. |
| Pixal3D | [Tencent ARC's repository](https://github.com/TencentARC/Pixal3D) describes pixel-aligned image-to-3D generation and a multi-view inference release. | New candidate for a controlled comparison. No Forge integration or local qualification exists yet. |
| InstantMesh | Existing local WSL smoke generated a GLB on a synthetic crate on an RTX 5090. | Fast baseline. Validate appearance, texture and full stage-chain compatibility before selecting as a general default. |
| Docker GPU on Windows | [Docker documentation](https://docs.docker.com/desktop/features/gpu/) requires the WSL 2 backend for NVIDIA GPU passthrough to Linux containers. | Test the container separately from native Windows/WSL workers. Docker is absent on the current host. |

The core install on 24 November used a new checkout and workspace on the existing Windows
account. It completed the deterministic offline tutorial. The installation log is stored
outside Git under the local diagnostics workspace. Shared Python and model caches, services,
and Windows account state prevent treating this as a clean-machine live qualification.

The live crate run reached D2 and saved three InstantMesh attempts. Its diagnostic images
were dominated by triangle outlines, and the reviewer rejected the result. Rendering the
third saved mesh without per-face outlines produced a recognizable crate. This establishes
a diagnostic defect, not a new approval or proof that the mesh is production ready. The
existing evidence and decisions remain unchanged and need a fresh review.

For a decision, repeat the same crate, handled mug, and asymmetric prop across shortlisted
backends and Blender versions. Record exact source and weights, model terms, duration, peak
device memory, install interventions, input hashes, visual assessments, geometry checks,
delivery format and failures. Follow with the ten-case static-prop corpus and independent
GLB validation. Do not promote a worker on a single smoke test.
