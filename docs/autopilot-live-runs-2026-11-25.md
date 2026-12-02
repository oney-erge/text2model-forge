# Autopilot on a real stack: six live runs, 25 November 2026

This is a record of what happened when the autonomy and optimizer code met real models for the first time. It is
not a benchmark and not a qualification. One brief, one machine, six runs, each started after fixing what the
previous one exposed.

**Setup.** RTX 5090 (32 GB), Windows 11. Reviewer and judge: Qwen3-VL 8B through Ollama. Concepts: ComfyUI. Geometry:
InstantMesh through WSL2 (the machine's configured D2 backend; the local ComfyUI has no Hunyuan3D checkpoint).
Cleanup: Blender 4.5.17. Command, the same each time:

```bash
text2model-forge make "A single sturdy three-legged wooden workshop stool with a round worn seat, simple joinery, \
no moving parts, and neutral studio presentation." --autonomy 3 --use "Game-ready asset" --no-prompt
```

## What each run exposed

| Run | Reached | What went wrong | Fix |
|---|---|---|---|
| 1 | D1 | The concept review failed with "accepts one or two concept images": the default sent three candidates to a reviewer that accepts two. The judge then counted its own failed review as a rejection, and the correction planner choked on the meaningless instruction. | `concept_review_limit` capped at 2; an unavailable review is not a verdict |
| 2 | D2 | The judge looked at the InstantMesh stool and said it had four legs, not three, and silhouette overlap with the concept was 0.55: a real defect the numeric gates had passed. It proposed switching backend, to Hunyuan3D, which is not installed. ComfyUI answered HTTP 400 and the stage died. | Backends are offered only if they can run, and the model's schema is narrowed to them |
| 3 | D2 | The same, on the last allowed attempt, so nothing was left to retry. | A crashing correction is rolled back and logged; a crash on the last attempt opens the gate on the best attempt |
| 4 | D2 | The judge switched to TRELLIS.2 (needs 24 GiB; 19 GiB free beside the resident reviewer and ComfyUI). GPU admission refused it. The older out-of-memory retry then replaced the correction with octree settings that backend ignores and reran InstantMesh, and the judge kept re-proposing the same switch because the crash was never logged as tried. | Corrections are rolled back before the generic retry, whatever the failure |
| 5 | D3 | D2 shipped its best attempt, flagged. D3 ran five cleanup attempts; the fourth, requested by the judge at the escalated gate, failed a topology hard gate and ended the run. | A crash past the stage limit keeps the best attempt and gives the gate a review of the crash |
| 6 | D8 | D0 to D3 ran unattended to completion: concept approved by the judge, five geometry attempts, five cleanup attempts, both shipped best-effort and flagged *needs attention*. D4 to D7 skipped (static prop). D8's surface bake then failed with `too_many_uncovered_vertices` on the flawed mesh. | `make --out` now writes a partial bundle (best geometry, report) when a run fails |

Run six took roughly eight minutes from the brief to the D8 failure on this machine.

## What it shows, and what it does not

- The mechanics work against real models: constrained typed proposals from an 8B vision model, rollback, blinded
  comparison, plateau detection, the judge deciding and flagging gates, and a run that is kept and resumable when it
  stops. Six real bugs that no fake exposed were found and fixed in the process.
- **The loop did not make the stool better.** The judge was right that the geometry was wrong, but none of its
  corrections (reseed, switch backend, remesh settings) produced a three-legged stool, every comparison after the first
  attempt came back "no meaningful difference", and its second cleanup diagnosis contradicted its first. With one
  fixed backend and an 8B judge, there was not much of an operation space to search. Whether the loop helps on
  assets a backend can get right, or with a stronger judge, is exactly what `text2model-forge experiment` is for. It has
  not been run.
- **No finished asset came out of this.** D8 failed, so there was no D9 or D10, no delivery GLB, and no approval of any
  kind beyond the judge's flagged ones. The stool's silhouette problem is a geometry-backend problem that the
  pipeline surfaced rather than solved.
- Hunyuan3D, TRELLIS.2 and the surface stage were not exercised successfully on this machine. The clean-machine
  container trial (see the setup guide) installs the native Hunyuan3D route.

## Clean-machine runs, 26 November

The same brief, run in a fresh Ubuntu 24.04 container (WSL2, RTX 5090) installed by the launcher: Z-Image concepts,
native Hunyuan3D, Qwen3-VL 8B as reviewer, Blender 4.5.17. Every blocker below was found by these runs, fixed, and
covered by a test.

| Run | Reached | What it exposed |
|---|---|---|
| A (resumed through each fix) | D10 | The depth ControlNet was never installed; no view saw the underside of the seat; no install recorded the model hashes D8 requires. It then delivered a washed-out surface (sRGB written as linear colour), 300,000 triangles against a 100,000 budget, and a final "AI review" that was written in code without looking. |
| B (fresh, with those fixed) | D3 | The mesh needed fragments removed and a remesh. The optimizer was not told which topology checks failed, and each correction replaced the previous one, so no attempt could carry both. |
| C (fresh, with the loop fixed) | D10 in 26 minutes | Completed unattended: 99,628 triangles, 14.3 MB, within budget, release held for a person, D1, D2, D3 and D8 flagged. Cleanup passed after the judge removed fragments and then added a remesh on top. |

**Run C's asset is still not good.** The colour is now right, but thin strands and torn sheets hang between the legs (a
Hunyuan3D reconstruction artifact), the concept had four legs for a three-legged brief, and D2's four corrections
made no measurable difference (silhouette overlap 0.56). The D1 and D10 reviews both said the requirements were met.

## Can the judge be trusted at the final gate?

Four test cases, brief "three-legged stool": run C's asset and run A's (both broken), a clean three-legged control and
a clean four-legged one rendered in Blender. Exactly the D10 review call, temperature 0, one pass each.

| Reviewer and input | Broken assets approved | Clean control with three legs |
|---|---|---|
| Qwen3-VL 8B, board at 768 px (what ran) | 2 of 3 | approved |
| Qwen3-VL 8B, same board at 1536 px | 3 of 3 | approved |
| Qwen3-VL 8B, four views as separate images | 0 of 3 | rejected (no wood texture) |
| Qwen 3.6 27B, board | 0 of 3 (one reply failed to parse, since fixed) | rejected (no wood texture) |

No setup counted legs correctly. With four legs at right angles, each straight-on view shows three, so the delivery
board itself hides the answer: a three-quarter view would be needed. Four cases are too few to choose a prompt, so
the D10 prompt is unchanged; the release gate that asks a person to look is what protects the result.

