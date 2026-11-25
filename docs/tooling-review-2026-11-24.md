# Tooling review — 24 November 2026

This review identifies candidates for qualification. Upstream descriptions do not establish
that a worker is compatible with Forge or that its outputs satisfy its gates.

| Candidate | Upstream evidence | Forge decision |
|---|---|---|
| Blender 5.2 LTS | [Blender LTS releases](https://www.blender.org/download/lts/) list 5.2.5 and 4.5.17 as maintained. | Compare against the 4.5 adapter baseline with real import, cleanup, render, export and reimport before changing the default. A portable 4.5.17 was installed locally on 25 November. |
| Blender 5.3 | [Blender downloads](https://www.blender.org/download/) identify 5.3.0 as the current stable release. | Evaluate alongside LTS rather than assuming API compatibility. |
| TRELLIS.2 | [Upstream](https://github.com/microsoft/TRELLIS.2) describes image-to-3D with PBR and a Linux/NVIDIA 24 GB prerequisite. | The earlier partial 5090 smoke is now supplemented by a same-input crate comparison. The crate looked stronger than InstantMesh but its raw mesh was not watertight and three cleanup variants failed visual gates; see the [field test](field-test-2026-11-25.md). A wider corpus and complete checkpoint provenance remain necessary. |
| Pixal3D | [Tencent ARC's repository](https://github.com/TencentARC/Pixal3D) describes pixel-aligned image-to-3D generation and a multi-view inference release. | New candidate for a controlled comparison. No Forge integration or local qualification exists yet. Check the exact model and [third-party notices](https://github.com/TencentARC/Pixal3D/blob/master/NOTICE), not only the top-level license. |
| TripoSG | [Upstream](https://github.com/VAST-AI-Research/TripoSG) describes image-conditioned mesh generation and an 8 GB CUDA requirement. | The local environment needs a fresh qualification. Verify background-removal model terms and the applicable scope of the [nested third-party license](https://github.com/VAST-AI-Research/TripoSG/blob/main/triposg/LICENSE), which includes Tencent Hunyuan FlashVDM terms; do not assume the top-level MIT label covers every component. |
| Hunyuan3D 2.1 | [Upstream notices](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1/blob/main/Notice.txt) describe dependencies and their terms. | Review the exact weights and third-party terms before use. The available records include territory restrictions and do not establish a globally cleared default. |
| Qwen reviewer | The local 27B Ollama model exhausted a 100-token budget in reasoning and returned an empty structured answer. A retry with `reasoning_effort=none` returned a valid object on 25 November. | Forge now retries this specific response shape within its bounded budget. The 8B vision model compiled the actual crate brief. Wider model and endpoint compatibility still needs testing. |
| InstantMesh | Existing local WSL smoke generated a GLB on a synthetic crate on an RTX 5090. | Fast baseline. Validate appearance, texture and full stage-chain compatibility before selecting as a general default. |
| Docker GPU on Windows | [Docker documentation](https://docs.docker.com/desktop/features/gpu/) describes NVIDIA GPU passthrough using the WSL 2 backend. | A CPU control-plane trial succeeded with Docker Engine installed in Ubuntu WSL; GPU passthrough and a containerized live production run remain unqualified. |

The core install on 24 November used a new checkout and workspace on the existing Windows
account. It completed the deterministic offline tutorial. The installation log is stored
outside Git under the local diagnostics workspace. Shared Python and model caches, services,
and Windows account state prevent treating this as a clean-machine live qualification.

The live crate run reached D2 and saved three InstantMesh attempts. Its diagnostic images
were dominated by triangle outlines, and the reviewer rejected the result. Rendering the
third saved mesh without per-face outlines produced a recognizable crate. This establishes
a diagnostic defect, not a new approval or proof that the mesh is production ready. The
existing evidence and decisions remain unchanged and need a fresh review.

On 25 November a checksum-verified Blender 4.5.17 LTS portable archive was obtained from
an [official Blender mirror](https://projects.blender.org/infrastructure/mirror/wiki). The
worker imported and rendered the synthetic InstantMesh smoke mesh. Its original repair
failed on four inconsistent winding edges. After recalculating winding, topology passed,
but diagnostic images compared different materials and falsely exceeded the visual-change
budget. Temporary, restored diagnostic materials fixed the comparison. The same smoke
mesh then passed both topology and visual-change gates. A separate probe of the real crate
attempt still failed the component-count gate with 148 components against a limit of 32.
These checks do not constitute human approval or a production-ready live delivery. A later exploratory continuation and its final rejection are described in [the field test](field-test-2026-11-25.md).

For a decision, repeat the same crate, handled mug, and asymmetric prop across shortlisted
backends and Blender versions. Record exact source and weights, model terms, duration, peak
device memory, install interventions, input hashes, visual assessments, geometry checks,
delivery format and failures. Follow with the ten-case static-prop corpus and independent
GLB validation. Do not promote a worker on a single smoke test.
