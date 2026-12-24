# A model larger than the card

A Design change, started on 23 December 2026. A generator that is listed with 24 GB was refused on a card with 8 GB before it had started. This page says what failed, where the change lives, what it replaces and how it is measured. The gap is [G57](../gaps.md#g57-a-card-smaller-than-the-model-was-refused-before-it-could-try).

## What failed

| Seen | Cause |
| --- | --- |
| `sculpt` with `geometry = "trellis2.4b"` ended with "GPU admission denied" on a card with 8 GB | A worker's need was one number, 24 GB. It is an estimate for the whole model at its finest detail, and the admission compared it with what was free |
| The worker can hold one part of the model on the card at a time. `sculpt` never asked for it | `staged` was a parameter that only one caller passed |
| The peak on record, 5.5 GB on a card with 32 GB, was read as the need of the model | It counts what PyTorch held. The CUDA context, the sparse convolution, the mesh tools and the baking keep memory beside it |

## What the model is made of

TRELLIS.2-4B is not one network of 24 GB. Its [checkpoints](https://huggingface.co/microsoft/TRELLIS.2-4B/tree/main/ckpts) are five flow networks of 2.6 GB each and two decoders of 1 GB each, and its own [pipeline](https://github.com/microsoft/TRELLIS.2/blob/main/trellis2/pipelines/trellis2_image_to_3d.py) moves each one to the card just before it is used. The weights are never the limit, so nothing has to be streamed layer by layer, as a language model larger than the card has to be.

What grows is the work, with the surface of the thing: the two decoders that turn the latent cells into a mesh and its materials, and the tools that write the mesh. That is what `detail` sets.

| `detail` | Reported by others on smaller cards |
| --- | --- |
| `512` | Runs on a card with 10 GB ([issue 215](https://github.com/microsoft/TRELLIS.2/issues/215)) |
| `1024`, `1024_cascade` | 6.9 GiB on a card with 12 GB. On a card with 6 GB only with decoders that work in tiles: 2.7 to 4.8 GiB in PyTorch and 4.2 to 6.9 GiB of the whole card while the mesh is written ([notes of one fork](https://github.com/4lbi3/trellis2-rocm/blob/main/docs/REFERENCE.md)) |
| `1536_cascade` | On a card with 16 GB only with tiled decoders ([another fork](https://github.com/overyonder/espalier)) |

These are the reports of others, with code of their own. None of them is a run of this worker.

## Where it lives

| Part | Home | Why there |
| --- | --- | --- |
| The least a worker can run in, `least_bound_gb` | `GpuMemoryEnvelope` in `schemas.py`, written in the worker's manifest | It is a fact about the worker, beside the whole need. A worker that does not name it is admitted as before |
| The decision | `admit_gpu_job` in `gpu.py`, called by `WorkerManager.run` | One place decides who gets the card. It admits the whole need, or what is free less the safety margin if the worker can hold itself to that |
| Telling the worker | `TEXT2MODEL_FORGE_GPU_BOUND_GB`, set only by the admission. `wsl_launch.py` carries it into WSL and drops any other value | A binding, a caller or a machine file cannot grant memory |
| Keeping to it | `_MemoryBudget` in `trellis2_worker.py` | Staged weights, a PyTorch limit of the bound less `outside_gib`, the peak of every stage, and the bound repeated in the answer |
| Checking it | `_measured` in `external_worker.py` | An answer that does not confirm its bound is refused. The readings of the whole card are added, and a warning if it showed more than was admitted |

Staging changes how the weights are held, not what is computed, so the recipe and the revision of a model stay the same. `detail` changes the result. It stays a setting, and a machine with a small card sets it lower in `[asset_defaults.sculpt.surface.trellis2_4b]`.

A stage that does not fit ends the job and names the stage, the bound and the next smaller `detail`. Nothing is tried again with other settings.

## What it replaces

- The single number in the admission, for workers that name `least_bound_gb`.
- The wait in `sculpt` for the whole envelope after the image model has been unloaded.
- The sentences that said a card needs 24 GB, in [the asset language](../asset-language.md#sculpt-a-fighter-or-a-set-from-words), [the 8 GB stack](../8gb-local-stack.md) and `machine.example.toml`.

## How it is measured

In tests, with a stand-in for the model: admission for what is free, refusal below the least, the bound reaching the worker only from the admission, a worker that keeps to it, one that names the stage that did not fit, and an answer without a confirmed bound. Files: `test_workers_optimizer.py`, `test_trellis2_contract.py`, `test_external_worker_failures.py`, `test_wsl_launch.py`.

On a card, one row for each `detail`, from the worker's diagnostics. Each row has a record in `resources/qualifications/`:

| Card | `detail` | Bound | Most in PyTorch | Whole card at its highest | Time | Result |
| --- | --- | --- | --- | --- | --- | --- |
| RTX 3080 Laptop, 8 GB | `512` | 6.73 GiB | 2.91 GiB | 5.36 GiB, of which 0.34 were taken before | 320 s | 957,766 triangles with 4K materials, one whole figure ([record](../../resources/qualifications/trellis2-4b_wsl2_rtx3080_laptop_8gb.json)) |
| RTX 3080 Laptop, 8 GB | `1024`, `1024_cascade`, `1536_cascade` | | | | | **Not run yet.** The first run at `1024` was stopped by the owner while its weights were loading |

So `512` fits with 1.4 GiB to spare, and the tools beside PyTorch take about as much of the card as the model does. To fill in the next row, with a job name that has not been used:

```powershell
python resources/adapters/build_smoke_request.py --image tests/fixtures/concepts/short_biped_fixture_rgba_v1.png `
  --output-directory C:/AssetForgeRuns/small-card/t1024/output --job-id trellis2.small-card.1024.v1 `
  --artifact-id concept.goblin.smoke.v1 --out C:/AssetForgeRuns/small-card/t1024/request.json --text pipeline_type=1024
python -m text2model_forge run-worker --worker-id trellis2.4b --request C:/AssetForgeRuns/small-card/t1024/request.json --timeout 3000
```

What the first runs brought to light, and no stand-in had shown:

| Seen | Cause | Fixed in |
| --- | --- | --- |
| The answer had no peak for each stage, and nobody watched the memory of the computer | The worker decided whether to watch its stages before it had read its bound | `_MemoryBudget` |
| "14 GiB host RAM free, need at least 16" | The floor was the one for a whole model. A job that holds one part at a time needs less | `STAGED_HOST_RAM_FLOOR_GIB`, 8 GiB. An estimate. The answer now says how much the worker held, in `peak_process_ram_bytes` |
| `nvidia-smi.exe` failed with exit code 255 | A worker's environment did not say where Windows keeps its programs, and NVIDIA's library cannot start without that | The variables `WorkerManager.run` passes on |

Two things can spoil such a run and both are shown. Under Windows the driver may move memory of the card into the memory of the computer instead of failing, and a job then takes many times as long. PyTorch does not see this, the reading of the whole card does, and the answer then carries a warning. And `least_bound_gb = 6.0` is still an estimate. The run at `512` took 5.0 GiB of the card for itself.

## Next: decoders that work in tiles

With weights out of the way, the decoders are what is expected to keep `1024` and above off a small card. Run `1024` once before building this: it may fit. The method is the same that lets a language model run on a card smaller than itself: plan what has to be on the card at once, and refuse with a reason where it does not fit.

1. Free the conditioning and the latents of earlier stages before decoding. One report brought a peak from 21 to 11 GB with that alone ([issue 188](https://github.com/microsoft/TRELLIS.2/issues/188)).
2. Decode the sparse latent in blocks that overlap by the reach of the convolutions, and keep the inner part of each block.
3. Write the mesh in parts where the mesh tool allows it.

It is done when the mesh of a tiled run equals that of a whole run on a large card within the tolerance of the model comparison, and `1024_cascade` stays under the bound on a card with 8 GB with the table above filled in.
