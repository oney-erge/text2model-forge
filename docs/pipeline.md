# The pipeline, stage by stage

For people and AI agents changing or debugging the pipeline. Stage logic lives in
`src/text2model_forge/studio_pipeline.py` (`_run_d0` … `_run_d10`); the contracts in `studio_models.py` and
`schemas.py`; the settings in `profiles/base.toml`. Run files are described in [run-data.md](run-data.md).

## Flow

```mermaid
flowchart LR
  D0[D0 brief] --> D1[D1 concept] --> D2[D2 3D mesh] --> D3[D3 cleanup]
  D3 -->|deformable| D4[D4-D6 rig] --> D7[D7 motion] --> D8
  D3 -->|static| D8[D8 texture] --> D9[D9 package] --> D10[D10 review]
```

A stage that does not apply to the asset (rig and motion for a prop) is `skipped` with its reason.

| Stage | Input → output | Hard checks (code) | Judge (qwen3.5:9b) | Default gate |
|---|---|---|---|---|
| D0 Brief | text or image brief → typed `StudioAssetSpec` | schema, explicit handedness | compiles the spec in small calls | none |
| D1 Concept | spec → candidate pictures and cutouts | alpha, framing, equipment | brief checks per candidate (counts, one object, round seat), then a ranking review | yes |
| D2 3D generation | approved cutout → raw mesh | finite, ≥1000 vertices/faces; measured: legs, seat, upright, sheets | shape-only comparison, only if measurements pass | level 1 |
| D3 Cleanup | raw mesh → clean GLB | topology and visual-change budgets; measured: also floating, strands, holes | none: gates and measurements decide | level 1 |
| D4–D6 Rig | clean mesh → skeleton and weights (bipeds), hinges (rigid parts) | landmarks, weights, deformation | rig stress board | D4 |
| D7 Motion | rig + donor clips → animated GLB | components, actions | motion board | yes |
| D8 Texture | mesh + concept → painted vertex colours | coverage and colour budgets, registered model files | surface review and mediator | yes |
| D9 Package | textured asset → runtime GLB | reimport, triangle and size budgets | none | none |
| D10 Review | delivered GLB → approval | assembly; measured checks | narrow visual checks (material, palette, texture, parts against the concept); code computes the verdict | yes |

## How a stage is judged

1. **Measure first.** `mesh_measures.py` and `asset_judge.measured_checks(stage, brief)` answer what geometry can
   answer. A failed critical or major check rejects without a model call, and the failure text feeds the optimizer.
2. **Brief checks at D1** (`asset_judge.build_concept_checks`): one narrow question each, strict JSON, observation
   before answer. Leg counts are asked about the lower part of the picture. A candidate that fails is ranked last, D1
   keeps generating until one passes (`[stages.D1].requirement_max_candidates`), and if none does the review says why.
3. **Model questions** with the evidence they need. D2 is told the mesh is untextured. D3 asks no model, and D10
   uses narrow checks (`[stages.D10].checklist = "decide"`): the broad "would you ship it?" question rejected every
   clean stool on qwen3.5:9b, inventing breaks where one leg stood behind another.
4. **Verdict in code.** The model's answers are inputs, never the final word: `autonomy.evaluate_gate` decides who
   approves, and `StudioStore.decide()` records it.

A count the approved concept already got wrong is reported at D1 and not held against D2/D3.

## Optimizer

At D1–D3 a failed attempt gets one typed correction from the stage's allowlist (`stage_optimizer.py`), a blinded
referee compares it with the best so far, and a plateau stops the loop. See [autonomy-and-optimizer.md](autonomy-and-optimizer.md).

## Autonomy

Level 1 asks a person at D1, D2, D3, D4, D7, D8 and D10. Level 2 asks at D1 and D10. Level 3 never asks. A release
approved by the AI stays held until a person confirms it unless `release_requires_human = false` (the hands-off
setting).

## Replaying one stage

- Mesh generation from a saved cutout: `python scripts/replay_hunyuan.py --image <geometry_seed_rgba.png> --out <dir>`
- The judge on saved meshes: `text2model-forge judge-bench --cases <folder> --out <dir>`
- Render cost: `scripts/benchmark_render.py`
- A whole matrix: `text2model-forge campaign` ([run-data.md](run-data.md))
