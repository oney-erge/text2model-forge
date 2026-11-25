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
