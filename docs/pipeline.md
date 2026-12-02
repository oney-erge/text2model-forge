# The pipeline, stage by stage

For people and AI agents changing or debugging the pipeline. Stage logic lives in
`src/text2model_forge/studio_pipeline.py` (`_run_d0` … `_run_d10`); the contracts in `studio_models.py` and
`schemas.py`; the settings in `profiles/base.toml`. Run files are described in [run-data.md](run-data.md).

## Stage identifiers

Studio stores short IDs such as `D3` with the labels in [studio_models.py](../src/text2model_forge/studio_models.py). The compiler, worker requests and artifact records use the serialized [AssetStage enum](../src/text2model_forge/schemas.py). The numbers do not provide a one-to-one translation. For example:

| Operation | Studio stage | Worker/compiler vocabulary |
|---|---|---|
| Clean the mesh | `D3` Cleanup | Studio submits `blender.repair` with `AssetStage.geometry` (`D2_geometry`). Standalone retopology requests can use `D4_topology`. |
| Propose the skeleton | `D4` Canonical structure / skeleton | The biped rig proposal uses `AssetStage.rig` (`D5_rig`). The enum's `D3_anatomy` belongs to the compiler protocol. |

Use the Studio stage ID when finding a gate or a run folder. Use the operation ID and typed stage expected by the adapter when constructing a worker request. Keep persisted enum values intact when reading old runs, lineage and approvals. [Planned compatibility work](plan.md#6-models-as-settings-first-run-and-gates)

## Flow

```mermaid
flowchart LR
  D0[D0 brief] --> D1[D1 concept] --> D2[D2 3D mesh] --> D3[D3 cleanup]
  D3 -->|deformable| D4[D4-D6 rig] --> D7[D7 motion] --> D8
  D3 -->|static| D8[D8 texture] --> D9[D9 package] --> D10[D10 review]
```

A stage that does not apply to the asset (rig and motion for a prop) is `skipped` with its reason.

The descriptions below summarize the stage flow; actual checks depend on the run's revision, settings and available evidence. An audit found cases in which selected candidates and recorded verdicts diverged. Inspect the selected artifact and its underlying observations before treating a pass as proof that the brief was met. See [run data](run-data.md) and the [evidence contract](plan.md#28-carry-context-through-the-whole-run).

| Stage | Input → output | Hard checks (code) | Judge (qwen3.5:9b) | Default gate |
|---|---|---|---|---|
| D0 Brief | text or image brief → typed `StudioAssetSpec` | schema, explicit handedness | compiles the spec in small calls | none |
| D1 Concept | spec → candidate pictures and cutouts | alpha, framing, equipment | brief checks per candidate (counts, one object, round seat), then a ranking review | yes |
| D2 3D generation | approved cutout → raw mesh | finite, ≥1000 vertices/faces; measured: legs, seat, upright, sheets | shape-only comparison, only if measurements pass | level 1 |
| D3 Cleanup | raw mesh → clean GLB | topology and visual-change budgets; measured: also floating, strands, holes | measured result when available, otherwise visual cleanup review | level 1 |
| D4–D6 Rig | clean mesh → skeleton and weights (bipeds), hinges (rigid parts) | landmarks, weights, deformation | rig stress board | D4 |
| D7 Motion | rig + donor clips → animated GLB | components, actions | motion board | yes |
| D8 Texture | mesh + concept → painted vertex colours | coverage and colour budgets, registered model files | surface review and mediator | yes |
| D9 Package | textured asset → runtime GLB | reimport, triangle and size budgets | none | none |
| D10 Review | delivered GLB → approval | assembly; measured checks | narrow visual checks (material, palette, texture, parts against the concept); code computes the verdict | yes |

## How a stage is judged

1. **Measure first.** `mesh_measures.py` and `asset_judge.measured_checks(stage, brief)` answer what geometry can
   answer. At D2/D3 a measured major or critical failure supplies the failed review without asking a model to rediscover the defect. D10 can also collect visual evidence.
2. **Brief checks at D1** (`asset_judge.build_concept_checks`): one narrow question each, strict JSON, observation
   before answer. Leg counts are asked about the lower part of the picture. A candidate that fails is ranked last, D1
   keeps generating until one passes (`[stages.D1].requirement_max_candidates`), and if none does the review says why.
3. **Visual evidence.** D2 reviews the untextured shape when measurements allow it. D3 normally decides cleanup from topology and measured checks. It can request a visual cleanup review if measurements are unavailable. D10 modes are described below.
4. **Verdict in code.** The model's answers are inputs, never the final word: `autonomy.evaluate_gate` decides who
   approves, and `StudioStore.decide()` records it.

D1 checks every generated character or creature for franchise likeness: the 9B names the character the design
copies, or writes none, and only a name fails the check. D10 gives an unsure visual answer one second look with
the renders cropped to the asset before it counts as unknown.

D2 is decided by its checks (`[stages.D2].review = "checklist"`, the default): the measured checks, then one narrow
question, "does the mesh have the concept's parts?", on the front and 45-degree tiles of the four-view render. Only a
"no" in both view orders rejects; an unsure answer passes and is asked again at D10. The broad "credible cleanup
input?" review runs only when the mesh cannot be measured or `review = "broad"` is set. On 27 November 2026 the
broad review vetoed 28 of 54 failed D2 attempts although every measured check passed.

If a selected concept already failed its leg count or seat-shape check, D2/D3 can omit that inherited defect from their reconstruction checks. D10 measures the delivered static asset against the original brief again. Today a defect can travel this far. The [cross-stage recovery plan](plan.md#24-levers-including-upstream) routes it back to its producer.

For static delivery with measured gates enabled, `[stages.D10].checklist` controls final review:

| Mode | Decision and evidence |
|---|---|
| `decide` (default) | When both measured and visual results exist, code combines them. A major or critical failure rejects, and a required unknown without a failure yields uncertain. If either result set is absent, D10 falls back to broad review and applies any measured veto. |
| `shadow` | Broad review contributes the decision, subject to measured failures. D10 records the checklist beside it when visual checks run. |
| `off` | Broad review with the measured veto. D10 skips the extra checklist visual questions. |

Look for `measurements.json` and, when written, `judge.json` in `D10_runtime/iteration-NN/`. A checklist verdict, an autonomy decision to deliver a flagged candidate and a person's release confirmation are separate records. Other delivery paths use the broad review.

## Optimizer

At D1–D3 a failed attempt gets one typed correction from the stage's allowlist (`stage_optimizer.py`), a blinded
referee compares it with the best so far, and a plateau stops the loop. See [autonomy-and-optimizer.md](autonomy-and-optimizer.md).

## Autonomy

Level 1 asks a person at D1, D2, D3, D4, D7, D8 and D10. With default ownership, level 2 reserves D1 and D10 for a person and can escalate other gates. Level 3 decides applicable gates automatically unless a stage override reserves one for a person. A release
approved by the AI stays held until a person confirms it unless `release_requires_human = false` (the hands-off
setting).

## Replaying one stage

- Mesh generation from a saved cutout: `python scripts/replay_hunyuan.py --image <geometry_seed_rgba.png> --out <dir>`
- The judge on saved meshes: `text2model-forge judge-bench --cases <folder> --out <dir>`
- Render cost: `scripts/benchmark_render.py`
- A whole matrix: `text2model-forge campaign --plan static-props --out results` ([campaign data](run-data.md#a-campaign))
