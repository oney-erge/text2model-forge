# First-run and live crate field test — 25 November 2026

This is a record of one local evaluation, not a clean-machine certification or a
production asset approval. The Windows account, Python and model caches, GPU,
ComfyUI, and Ollama were already in use. The native Studio and original project
were retained; the continuation used an isolated copy of the crate workspace.

## Docker first run

- Installed Docker Engine and Compose inside the existing Ubuntu 24.04 WSL
  distribution. This was a persistent change to that distribution, not a Docker
  Desktop installation. A Docker service was started there.
- Cloned the repository into a fresh WSL directory, built the Compose image,
  and started isolated Studio and Ollama containers on alternative ports. The
  successful rebuild reused layers from the first attempt; it was not a
  no-cache build or a clean machine. Both containers became healthy and Studio
  returned HTTP 200.
- Created the offline tutorial, downloaded its GLB, and opened the file with
  trimesh (one geometry). Restarted the Studio container and verified that the
  tutorial project persisted. This tests the control plane and fixture, not
  real model generation, GPU passthrough, model downloads, or host ComfyUI
  connectivity from the container. The isolated Ollama container had no model
  weights installed.
- The first attempt used `/tmp`; a WSL restart removed the checkout and turned
  the intended config bind mount into a directory. The persistent checkout
  corrected that. Package index metadata also needed refreshing before Docker
  could be installed. These interventions are first-run friction.
- The build and startup log is `docker-clean-install.log` in the local
  diagnostics directory. It contains both attempts, including the layer reuse.
- A second isolated build used the updated local branch at commit `74e1af6`.
  Its offline tutorial completed, its GLB reimported, and the project persisted
  through a Studio container restart. Its log is `docker-updated-branch.log`.
  The checkout was then updated to `20e7243`, rebuilt, and a new offline
  tutorial completed; the earlier tutorial also survived the rebuild. The
  material-review fix was exercised with native Blender, not by the container
  tutorial. No container trial exercised GPU production generation. The final
  rebuild log is `docker-final-branch.log`.
- The image was rebuilt again at `29470ea` after the final-approval fixes. A
  new offline tutorial completed. A separate synthetic container check rejected
  an attempt to skip D10 and persisted a synthetic final approval as completed.
  The rebuild log is `docker-final-approval.log`.

## Live crate

The source project was created at commit `8adcb77` and generated three real
InstantMesh candidates. A corrected diagnostic of iteration 3 was recorded as
additional, hash-bound evidence in the isolated copy. The original remains
unchanged. The user's explicit request delegated the gate checks to the
assistant; each assistant-authored decision says so and is **not** an
independent human review.

The assistant approved the corrected D2 result for exploration, then enabled
voxel remeshing and largest-component cleanup for that isolated run. The
original 148 components fell to one, with topology checks passing, but small
parts may have been lost and the model reviewer still rejected its shape. The
assistant nevertheless advanced D3 solely to exercise later stages. The
resulting surface bake passed numeric checks after both model files' SHA-256
values were independently checked against existing license and installer
records, and those records were registered in the isolated workspace. Its
painted appearance was pale and lacked material distinction.

Real execution uncovered and motivated fixes for stale cached provenance,
ComfyUI's identical-output cache returning no images, use of the wrong surface
review endpoint, and per-view metrics rejected by a scalar evidence schema.
The surface critic also had a character-specific prompt and schema; it now
receives the current asset specification and uses general feature and material
criteria. The earlier crate surface review predates that last prompt fix.

The static D9 path now exports a material-bearing GLB candidate and independently
reimports it for finite mesh geometry. The runtime manifest records its hash;
it remains unapproved. The actual crate GLB contained one mesh and vertex
colors. It had 357,084 triangles and is approximately 60 MB, substantially too
large for many runtime uses. After welding positional duplicates for analysis it
was watertight, but that does not validate appearance, engine behavior, or
production readiness. The Blender master remains the source of truth.

The final visual check **rejected** the candidate for shipment: it is
misshapen, has missing detail, and exhibits pale surfaces and dark artifacts.
The initial final board was inadvertently rendered with a green geometry-only
material, so it could not represent the painted surface. Delivery diagnostics
were corrected to render the source material while geometry comparisons retain
their neutral material. A new final board shows the beige surface and still has
pronounced dark regions; their cause has not been isolated to texture, lighting,
or geometry. A separate temporary emission-only material probe of the right
view did not show those black regions. This indicates that the delivery lighting
or its interaction with the mesh contributes to the discrepancy; it does not
establish an engine-ready appearance. The source file was not modified. A new
rejection was recorded against the corrected board.
At the time of the test, rejecting D10 regenerated identical evidence and
returned to the review gate. The rejection flow now keeps the gate open and
directs the user to roll back to an earlier stage instead. No production
approval is claimed. Static GLB export does not
establish the quality or portability of animated or articulated assets, and the
runtime manifest currently contains machine-local paths rather than a portable
bundle. Engine import and visual fidelity have not been qualified.

The final review now includes the D9 GLB as hash-checked evidence so the
completed-project screen can offer it after approval. Synthetic tests exercise
the full approval-to-completion transition and reject altered manifests or
models. The final approval gate cannot be skipped; older runs with a skipped
final gate are blocked until final review is rebuilt. These changes do not
approve the actual crate.

## Same-input geometry comparison

TRELLIS.2 was run separately on the exact D2 iteration-3 RGBA input (SHA-256
beginning `6e0c86432e64`). The source was revision
`75fbf0183001ed9876c8dbb35de6b68552ee08bd`; the cached weights snapshot
identifier was `af44b45f2e35a493886929c6d786e563ec68364d`. Model loading was
offline. The existing qualification record notes prior approval for its gated
image encoder; the excluded RMBG-2.0 model was not used. The weight files were
not independently rehashed, so the snapshot identifier is not a complete
file-integrity audit.

The worker reported 276 seconds and about 13.7 GB peak Torch allocation, not a
whole-device peak. Its 66 MB GLB reimported as one textured geometry with
finite coordinates, 987,498 triangles, and a failed raw watertight check. Its
SHA-256 is `20952eb95e5dc1629f35f851cc3c70eca288ecdd095d9cbf2dd4000203152981`.
The same Blender diagnostic lighting was applied to both original candidates.
On this one input, TRELLIS.2 showed a clearer box shape, slats, and corner
brackets than InstantMesh. This is a visual observation, not a benchmark or
qualification: triangle count, topology, texture fidelity, and downstream
behavior still need verification. The original candidates, comparison image,
request, response, and worker and render logs are in the local
`trellis-crate-comparison` diagnostics directory. No Studio gate or shipping
decision was changed by the comparison.

The existing Studio diagnostic rendered this dense GLB, then consumed about
20 GB while constructing separate meshes for 19,208 fragments. The isolated
baseline was stopped after about 235 seconds when the host had less than 1 GB
free. The diagnostic now batches face-normal calculations and counts adjacency
components without creating fragment meshes. On the same GLB it completed in
about 11 seconds with an observed sampled peak of roughly 710 MiB; its image
was pixel-identical to the saved baseline and its component count matched the
independent Blender analysis. This is one local measurement, not a general
performance guarantee. The local TRELLIS.2 worker was registered as an
optional, experimental backend in the machine-local configurations; the
default backend was not changed.

The same GLB was then processed by the CPU diagnostic inside the Docker image
built from `780576c`. It also reported 19,208 components. The container and
native images differed in three color channels by at most two intensity levels.
A fresh offline tutorial completed in that image. This tests real mesh
diagnostics in the container, but not containerized GPU generation or cleanup.

A second TRELLIS.2 run used the same input and seed with Studio-style output
settings: a 300,000-triangle target and a 2048 texture. It completed in about
202 seconds and yielded a 19 MB GLB with 293,584 triangles. The raw mesh had
6,199 face-adjacency components and was not watertight. Its silhouette and
materials remained visually similar in the diagnostic views. A separate
voxel-and-decimation cleanup produced a single closed mesh with 394,612
triangles, but failed the unchanged visual gate (`0.3441` versus `0.25`).
Pre-welding the source at either `0.00001` or `0.0000001` units also failed
the stricter pre-weld visual comparison (`0.0524` versus `0.03`), so it was
not promoted or used to bypass cleanup. These exploratory files and logs are
under `trellis-crate-compact` in the local diagnostics directory.

Two isolated Blender cleanup attempts both failed the existing visual-change
gate, although the exported meshes passed the topology check. With voxel
fraction `0.003` and largest-component cleanup, the maximum measured change
was `0.2568` against the unchanged `0.25` limit, and the export grew to about
4.49 million triangles. A second attempt used voxel fraction `0.006` and a
200,000 pre-export face target; it exported about 395,000 triangles, but the
change rose to `0.3037`, also failing the same limit. The comparison renders
show significant missing regions. These are rejected research outputs, not
approved repairs. The largest-component policy can also discard details.

The first cleanup attempt exposed quadratic component scanning on this
fragmented mesh. An ordered single scan preserves the component ordering while
avoiding repeated full scans. A regression test measures the scan count and
checks connected and disconnected groups. After the fix, the first full
cleanup attempt produced its failure report in about 72 seconds; its initial
attempt was stopped during analysis and its partial log was retained.

## Next qualification work

1. Compare several image-to-3D workers using the same crate, handled mug, and
   asymmetric prop, recording source and checkpoint hashes, licenses, device
   memory, timing, component loss, and visual acceptance. Add a larger corpus
   before promoting a default.
2. Diagnose dark projection artifacts, material color fidelity, detail loss,
   overly dense triangulation and decimation tradeoffs against the original
   approved concept. A topology pass is not a visual quality pass.
3. Build a genuinely portable runtime bundle with relative paths, reimport and
   engine smoke tests, asset-size budgets, and separate explicit ship approval.
   Qualify the articulated and animated paths independently.
4. Test a fresh machine and fresh GPU-enabled container with actual model
   downloads, licenses, host/service networking, restart recovery, and all
   production stages. Improve actionable first-run diagnostics using recorded
   failures, without claiming the offline tutorial proves the live stack.
