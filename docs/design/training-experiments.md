# How to run the P5 and P6 experiments

Suppose the wizard raises his staff and then walks slowly. To see how well this worked, we need the location of the staff, the distance from its grip to the hand, the order of the two movements and the walking speed. A convincing video can still show a staff slipping out of the wizard's hand.

In [P5 and P6](../plan.md#training-and-hugging-face), P5 covers measurements and training, and P6 covers the benchmark, packages and release checks. Record results and decisions in the [training log](../training-log.md). Keep the recipe and scorer frozen for each paired comparison. The [product tests](editable-assets.md#deciding-what-generalizes) use their own reserved subjects.

## Existing pilot

On 19 December the separate training checkout had finished the four T1 runs, started the first T2 wording run and queued the matched T3 comparison. Check current files for changes to this schedule. The standalone commands in this document reproduce individual experiments in a fresh directory. Repeating them alongside the queue would duplicate work.

Use PowerShell on the training machine for this read-only check. The two roots are local conventions. If a folder is absent, locate the active study from its launch record before assuming the queue is idle.

```powershell
$q = Join-Path $HOME 't2mf-native/train/m4-queue'
$p = Join-Path $HOME 't2mf-p5/train/p5-pilot-01'
Get-Content "$q/p5.log" -Tail 6
Import-Csv "$p/gpu-time.csv" | Select-Object job, seconds, outcome
Get-ChildItem "$p/t2-*/train.log" | ForEach-Object { Get-Content -LiteralPath $_.FullName -Tail 1 }
Get-ChildItem "$p/t2-*/audit.json","$p/t3-*-final/t3_eval.json" -ErrorAction SilentlyContinue
```

Match each job in `p5_jobs.json` to its state in `p5_state.json`, pinned checkout, settings, training log and exam. Compare the code revisions as well as the command lines. Different queue entries can use different checkouts. Verify that any timing or power control changes leave sampling and optimization unchanged before interpreting a pair. Count actual device time from the ledger and the open attempt separately. A missing exam means the result is pending.

| Study | Evidence on 19 December | Next decision |
| --- | --- | --- |
| T1, paired control and damaged copies | Training log at `15453ba` and `t1-warrior-ten-samples.json`. At 4,000 steps each of the four runs failed the joint sword and body screen on all ten point samples of one warrior. | Keep the original screen. Review the labels and checkpoint selection before another T1 run. |
| T2, original and expanded wording | The scheduled comparison uses two seeds, 40,000 steps and compilation in both arms. Each completed exam should produce `audit.json`. | Check that both exams used the same weights within each run. Apply the paired wording rule in P5.2. Only then decide on long training. |
| T3, original and balanced captions | The queue specifies the same 30,000 steps and architecture in both arms. No new paired verdict at this checkpoint. | Compare fixed last steps on the same swapped cache and reference clips. Review physical errors and sentence matching independently. |
| Grip prediction | The 20 GPU hour allowance covers a separate study. The measurement and dataset still need implementation. | Verify known sockets in G3 first. Only fund a learned fit if correct bindings work and inferred bindings fail on unseen imports. |

For T1, check the training log on `work/p5-training` if its entries have not yet reached this checkout. The old screen counts every non-skin prediction on a body point as an error. Most of these predictions on the warrior were mounted parts. Counting only held predictions would change the result to 35 passing readings out of 40. This change of definition would leave the original failures in place and still cover only one asset.

1. Have the reviewer mark skin, joint-mounted plates, cloth and held equipment on separate meshes. Inspect the labels against posed renders. Decide how the reader should treat each class and record a new metric version if the definition changes. Rescore both controls and both variants. Keep the original results alongside them.
2. Preselect the point draws and average them per mesh. Report the range. Separate repeated measurements of one mesh from independent body families. Reserve unseen fused imports before changing the reader.
3. For a future comparison, propose the existing 70% weapon recall requirement as a minimum for checkpoint eligibility on validation statues, alongside the 10% body error limit. Lock this decision before training. If no checkpoint qualifies, report that. Select without warrior feedback. Keep the 50% warrior sword and 10% body checks and apply them to unseen imports separately.

The paired T1 changes through `1348c1e` and the T3 trainer changes in `7d2f5d2` belong to the training branch. Integrate them on an idle checkout with their tests and log. Verify the motion environment supplies SciPy for the new T1 augmentation or isolate that dependency before distributing it. Leave pinned jobs on their original code and run only one heavy job on the GPU at a time.

## First assignment, CPU only

Start with the saved-run audit below and the recorded armour example. Return the two audit reports, the demo history,
the fixture hashes and a short list of missing inputs or conflicting queue entries. End the first assignment there.
No source conversion, model access, training or publication is needed to check the saved results. A missing archive
blocks that comparison only. Record its path and continue the independent checks.

| Task | Original audit input | Needed to reproduce or extend it |
| --- | --- | --- |
| T1 anatomy | One seed-zero D4 baseline and the welded statue check | Use the paired implementation and the reader decision above for a new comparison. |
| Grip pilot | Authored rigid attachments, GLB preview and undo | Build the grip dataset, fit, evaluator and timed trainer described under P5.1. No grip training command exists yet. |
| T2 | CPU release cache, trainer, raw and wording exams | Approved source snapshot, exam fixtures, CLIP and a free GPU slot for the training example. |
| T3 | Caption swaps and scoring on a saved model | Verify the trainer controls on the selected branch. The historical comparison is diagnostic. |
| P6 | Local verification, T2 export and scorer | A clean selected run, rights review, reproducible installation and separate owner release decisions. |

### Verification on saved runs

Use PowerShell at the repository root with Python 3.11 or newer. Start a fresh session for this assignment.
Set `FORGE_TRAIN_ROOT` to the directory containing `train`, `$o` to the archive containing the submission and
experiment directories, and `$evidence` to a new private folder. The [audit](../../scripts/motion_release_audit.py)
uses the standard library and reads the files in place. The demo needs the project dependencies installed.

```powershell
if (-not $env:FORGE_TRAIN_ROOT) { $env:FORGE_TRAIN_ROOT = "$HOME/t2mf-native" }
$t = Join-Path $env:FORGE_TRAIN_ROOT 'train'
$o = Join-Path (Split-Path -Parent $PWD.Path) 'outputs'
$data = "$t/release-packages/creature-motion-v1-6eb4ed032ce8"
$long = "$t/m4-t2-any-long1"
$evidence = Join-Path $HOME 'forge-p5-audit-01'
New-Item -ItemType Directory -Path $evidence -ErrorAction Stop | Out-Null
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:PYTHONPATH = "$PWD/src$([IO.Path]::PathSeparator)$PWD/resources/training"
function Invoke-ForgeExperiment {
    python -B @args
    if ($LASTEXITCODE -ne 0) { throw "Experiment stopped with exit code $LASTEXITCODE" }
}
Invoke-ForgeExperiment scripts/motion_release_audit.py `
    --index "$data/index.jsonl" --t1 "$t/m3-t1-d4b" --t2 $long `
    --staged-model "$o/forge-motion-hf-submission/model" --t3 "$t/r6b-t3-d3-v2" `
    --matched "$o/forge-motion-experiments/critic-r6b-matched-comparison.json" |
    Set-Content "$evidence/archive.json" -Encoding utf8
Invoke-ForgeExperiment scripts/motion_release_audit.py --t3 "$o/forge-motion-experiments/t3-balanced" |
    Set-Content "$evidence/balanced.json" -Encoding utf8
Invoke-ForgeExperiment "$data/verify.py"
Invoke-ForgeExperiment scripts/armour_demo.py --out "$evidence/armour"
$history = Get-Content "$evidence/armour/history.json" -Raw | ConvertFrom-Json
if ($history.reversible -ne $true) { throw 'Undo check failed' }
$fixtures = "$HOME/t2mf-native/any-motion-20261202/imports"
Get-FileHash -LiteralPath "$fixtures/warrior_statue.npz","$fixtures/statue_truth_labels.json" -Algorithm SHA256 -ErrorAction Stop |
    Export-Csv "$evidence/fixtures.csv" -NoTypeInformation
```

If the submission or matched comparison is missing, omit its optional argument and record the missing check.
The audit also accepts `--t1`, `--t2`, `--t3` and `--index` independently. Exit zero means the selected evidence
could be read and compared. Inspect the counts, failed checks and staging comparisons. The [demo](../../scripts/armour_demo.py)
replays saved edits without a model and verifies parent hashes. Inspect the exported hand and weapon in motion.
Reversible edits alone cannot establish contact. Compare the fixture digests against the approved copy, and keep
these reports private because they may contain local paths.

| Saved result | What it tells us |
| --- | --- |
| T1, 91.43% validation weapon recall, 0% warrior sword recall, 100% of the warrior body called rigid | A model can find most held objects on validation statues and still freeze the wearer on an imported character. At step 2,000, sword recall was 57.11% and the body error was still 53.85%. |
| T2, 130,000 steps, 44/52 frozen, 83/156 fresh development cases | Training saw the primary caption in 42/52 frozen cases. The 156 fresh cases use 75 sentences across rigs. People passed 54/108, creatures 29/48. This is one training seed. |
| T3, R6b, area under the ROC curve (AUROC) 0.9389, 8.84% false alarms, 80/142 correct caption choices | The balanced run got 127/142, AUROC 0.8583, physical AUROC 0.8574 and 7.20% false alarms. It also used a smaller network and fewer steps. We still need a controlled comparison. |
| Creature package, 7,966 clips, 964 source movements | Of 1,025 test clips, 676 have a new rig only, 192 a new movement only and 157 both. Just 14 have a new movement, rig and main caption together. They cover two movements. |

## Freeze the data and the comparison

1. Follow [data review, section 6A](../data-curation-plan.md) for every source. Require `ready_for_training`, record the approval receipt and exclude rejected rows. Check the [registry](../../resources/registry/datasets.json) separately for training, release of derivatives, redistribution of originals and attribution. Keep private examples out of packages.
2. Keep the current splits for comparison. For the new split, group by original recording, performer and take, procedural motion template, body lineage, prop lineage and sentence family. Include mirrors, overlapping windows, retargets, remeshes, alternate captions and persona text. Resolve aliases and review near duplicates. Sample the underlying sources before making variants.
3. Assign whole groups on each axis to train, validation and blind test in an 80/10/10 ratio using a fixed shuffle seed of 17. Build combinations within partitions for the fully unseen test. Keep crossings in separate diagnostic sets to vary one axis at a time. Exclude any blind group from training and selection. Freeze the assignments and audit intersections again after conversion. The release audit compares exact IDs and primary text in test against train. Check ancestry and validation overlap separately.
4. For a motion pilot, reserve at least five independent movements, three rigs and three human phrasings per reported family and action in the blind set. Start with walk, turn and jump on people and trot on quadrupeds. Mark sparse combinations as unmeasured. Extend coverage before making a family claim. Publish counts of independent examples alongside counts of clips.
5. Record the commit and local diff, environment lock, GPU and driver, data and split hashes, scorer, inputs, negative controls, stop rule and compute limit in each run directory. Save the exact commands, cache options, text encoder revision, random seeds, draw counts per source, checkpoints, per-case predictions, worst frames, rendered clips, elapsed GPU time and peak memory. A failed or incomplete run stays in the record.

Compare recipes at equal length with training seeds 0 and 1. Report both runs and the mean, pairing results by source, rig, prompt and sampling seed. Report gains and losses and a 95% interval from 2,000 paired resamples of source groups. For wording, resample sentence families together across rigs and treat the two training seeds as separate replicates. If the gain reverses, hold the decision and inspect the paired clips.

## Prepare a run

The remaining examples describe separate future jobs. Open a fresh shell with the installed motion environment
and the machine's normal device policy. Reuse the definitions of `Invoke-ForgeExperiment`, `FORGE_TRAIN_ROOT` and
`PYTHONPATH` above. Verify that Python resolves this checkout even if a second copy is installed. Work offline.
Use an independent, writable snapshot of the approved data outside the archive. Set `FORGE_EXPERIMENT_ROOT`
to the snapshot directory containing `train`. Check for links and absolute paths back to the archive.
The [recipe driver](../../resources/training/forge_motion/go.py) can replace a release when inputs change.

```powershell
if (-not $env:FORGE_EXPERIMENT_ROOT) { throw 'Set a private experiment root first' }
$archive = (Resolve-Path -LiteralPath $env:FORGE_TRAIN_ROOT -ErrorAction Stop).Path
$snapshot = (Resolve-Path -LiteralPath $env:FORGE_EXPERIMENT_ROOT -ErrorAction Stop).Path
if ($archive -eq $snapshot -or $snapshot.StartsWith($archive + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Use a separate copy of the training data'
}
$env:FORGE_TRAIN_ROOT = $snapshot
$t = Join-Path $env:FORGE_TRAIN_ROOT 'train'
if (-not (Test-Path -LiteralPath $t -PathType Container)) { throw 'Missing train snapshot' }
$work = Join-Path $t 'p5-pilot-01'
New-Item -ItemType Directory -Path $work -ErrorAction Stop | Out-Null
$pause = "$work/PAUSE"
Invoke-ForgeExperiment -c "import sys, forge_motion, text2model_forge as f; print(sys.executable, forge_motion.__file__, f.__file__)"
Invoke-ForgeExperiment -m forge_motion.go list
```

Use this setup once per study. In a later shell, restore the same paths without recreating the study directory.
Choose a fresh run ID for every arm and seed. Review the external queue, including any scheduled wording run,
and reserve one owner-approved GPU slot. The T1 and T2 trainers call `keep_awake(True)` on Windows. Their
440 W target needs working power telemetry. Neither example starts the machine's external 450 W guard or queue.

To pause T1 or T2, create `$pause` from a second shell using its absolute path. The wrapper reports exit 75 as a
stop. Verify `latest.pt` and the saved step in the log. Once cleared, move the pause marker aside and append
`--resume` to the identical training command. Check the run, arguments, seed, inputs and checkpoint hashes first.
An exam or cache build does not honor this file. Stop for missing approval, changed inputs, nonfinite loss,
memory errors or budget exhaustion. Reserve enough time to checkpoint. The [T2 trainer](../../resources/training/forge_motion/train.py)
can halve `max_tokens` after an allocation failure and continue. If the log shows that change, pause the run and
repeat both arms with the same feasible budget. Do not pool results across budgets.

## P5.1. T1 on fused geometry and weapon grips

For separate assets, carry the part ID and socket directly into the rig. For imported or fused geometry, reproduce the T1 baseline on D4 v1.2. The warrior check reads `warrior_statue.npz` and `statue_truth_labels.json` from `$HOME/t2mf-native/any-motion-20261202/imports` independently of `FORGE_TRAIN_ROOT`. Verify the two fixture hashes first.

**T1 dispatches before the cache-only branch in [go.py](../../resources/training/forge_motion/go.py).**
Do not use `--cache-only` to inspect T1. Check `status.json` for `ready_for_training`, the approved `manifest.jsonl`
and all its referenced files separately. Require both train and validation rows, including validation statues
with source `B` and labeled body and held points. The next command trains the single historical control.

```powershell
if (Test-Path "$work/t1-control-0") { throw 'Choose a fresh run or verify the resume checkpoint' }
Invoke-ForgeExperiment -m forge_motion.go t1-d4b --dataset "$t/t1-anatomy-data-v1" `
    --run "$work/t1-control-0" --steps 4000 --power-target 440 --pause-file $pause
Invoke-ForgeExperiment scripts/motion_release_audit.py --t1 "$work/t1-control-0"
```

The recipe samples 4,096 points, batch 32, learning rate 0.0004, warmup 200 steps, validation every 500 and warrior checks every 1,000. Inspect `train.log`, `REPORT.md`, `exam/summary.json` and the labeled surfaces for the checkpoint with the lowest validation loss. Read the step from `best.pt` because the final report can label an earlier checkpoint with the last training step.

For paired reproduction, check seed forwarding in [run_recipe](../../resources/training/forge_motion/t1_d4.py) and the actual saved seeds. The earlier implementation could train seed zero twice. Verify common validation subsets, isolation of the warrior check's random state, retained checkpoints and recovery against an uninterrupted run. Use the [existing pilot](#existing-pilot) to identify the branch and pending decisions.

The paired study held architecture and sampling fixed and added training copies with fused handles, missing edges and clothing in contact with the weapon. Give the control equal draws of the originals. Among validation checkpoints with body false rigidity at or below 10%, maximize strict held weapon recall and break ties by lower validation loss. A checkpoint needs at least 70% weapon recall on held-out statues because a low body error alone can favor a model that overlooks the weapon. On the development warrior the model must find at least 50% of the sword while misclassifying at most 10% of the body. This prevents a model from passing by treating the person and weapon as a single rigid object. Repeat the two warrior limits on unseen fused imports and publish every failure.

### Grip pilot to implement

This is the [single 20 GPU hour study](model-comparison.md#an-experiment-limited-to-20-gpu-hours).
First build a CPU fixture with a known socket on the exported armour example. Reopen the GLB, evaluate the
world transforms of the hand and handle at every key, and save a trace in meters. The hand and handle should
coincide at the authored contact points after applying their local offsets. In a copy, displace the handle
by 10 cm and verify a 10 cm increase in separation from a coincident grip. Test a wrong hand and an empty hand.
Save the asset hash, expected result, observed result, worst frame and a render for each case. Stop here if
the measurement cannot detect these controls. The existing [attachment test](../../tests/test_armour.py)
checks parenting and key times. It does not measure those two contact points.

Use 40 body lineages and 40 prop lineages split 32/4/4 on each axis. For each partition, pair each body with four props and include a no-prop control. Save the separate meshes, part IDs, joint transforms, contact vertices, socket origin, signed shaft and palm axes, units, hand, handle length and any rotational symmetry. Render six calibrated views with depth and masks. Produce three copies per assembly, clean, fused and partly occluded with remeshing. Keep the original triangle correspondence or flag it unknown.

That gives 160/20/20 assemblies and 600 copies in total, including the negatives. Use all four prop lineages
in the small partitions and balance the training assignments. The two training arms get identical assembly
draws. One always uses the clean copy and the other samples the three copies equally. Keep validation and test
copies fixed. Report the four held-out body lineages and four prop lineages as a pilot, with counts per lineage.
Save `assemblies.jsonl`, `split.json`, `contacts.jsonl` and `controls.json` with stable IDs joining every trace to its
source and version. These are proposed outputs for the missing implementation.

* Compare authored sockets, the nearest handle axis to the palm, T1 with that geometric fit and a small learned fit. Test a cape touching the wrist, a bare hand, swapped hands, a blade offered as the handle and a second prop crossing the first. Include two-handed grips and a chain with independently moving rigid links.
* Start with a shared point network on 4,096 positions, normals and distances to each palm. Use widths 64, 128 and 256 with pooled context. Predict part labels, contact probability, hand, socket translation, two orthogonal axes and confidence. Use cross entropy for labels, binary cross entropy for contact and confidence, smooth L1 for translation in handle lengths and angular error in radians modulo symmetry. Start with unit weights. Mask unavailable labels and regress poses only on valid grips. Use AdamW, learning rate 0.0003, batch 16, 4,000 steps. Calibrate acceptance on validation only.
* Reimport the assembly. Measure the socket relative to its hand every frame through lift, walk and strike. Report coverage, wrong hand, false attachment on negatives, body error and maximum rigid distance drift divided by prop length. Measure both contacts for a two-handed weapon. Score links individually. A cape has no rigid hand socket.
* Continue only if both seeds improve accepted correct grips over the geometric fit, coverage reaches 80%, at least 90% of accepted grips have the correct hand, position error within 5% of handle length and angle within 15°, and no negative gets attached. Require rigid drift below 0.1%. Report numerators as well as percentages. If authored sockets fail, fix binding or export first. An abstention requests review.

## P5.2. T2 on new wording and new bodies

Use the 29.9M model with 120 frames at 30 fps, width 384, depth 6, six heads, world root coordinates and warmup of 1,000 steps. The standalone 40,000-step example omits compilation. To reproduce the scheduled comparison, use its saved arguments including `--compile` for both arms. Keep compilation identical and verify Triton locally before enabling it.

Check all the `t2-any` entries in [RECIPES](../../resources/training/forge_motion/go.py). The snapshot needs
the source manifests, splits, status receipts and files, `train/exam-set-v1` including the frozen rigs and open
prompts, and `train/exam-wording-v1/wording.json`. The cache builder uses OpenAI CLIP, including its per-token
outputs. Check the pinned revision in [portable.py](../../resources/training/forge_motion/portable.py), the
installed `clip` module and the verified local `$HOME/.cache/clip/ViT-B-32.pt` before calling it offline.
The wheel's motion extras alone do not install that module.

Prepare one cell at a time. Use `$words = $true` and then `$false` for each training seed 0 and 1.
Both arms keep the source paraphrases. The switch adds [generated wording variants](../../resources/training/forge_motion/recaption.py).

```powershell
$seed = 0
$words = $true
$arm = if ($words) { 'words' } else { 'original' }
$run = "$work/t2-$arm-$seed"
$cache = "$work/cache-$arm"
if (Test-Path $run) { throw 'Choose a fresh cell or verify the resume checkpoint' }
$recipe = @('t2-any', '--release', '--relabel', '--balanced-sampling',
    '--cell-power', '0.5', '--people-share', '0.65', '--contact-loss', '1',
    '--steps', '40000', '--batch', '24', '--max-tokens', '72000', '--lr', '0.0003',
    '--save-every', '10000', '--validation-windows', '1000', '--seed', $seed,
    '--no-exam', '--no-deliver', '--cache', $cache, '--run', $run)
if ($words) { $recipe += '--wordings' }
Invoke-ForgeExperiment -m forge_motion.go @recipe --cache-only --device cpu
$release = "$t/releases/t2-any-relabel"
$receipt = Get-Content "$release/status.json" -Raw | ConvertFrom-Json
$manifest = (Get-FileHash "$release/manifest.jsonl" -Algorithm SHA256 -ErrorAction Stop).Hash
$auditHash = (Get-FileHash "$release/audit.json" -Algorithm SHA256 -ErrorAction Stop).Hash
if ($receipt.manifest_sha256 -ne $manifest -or $receipt.audit_sha256 -ne $auditHash) {
    throw 'Release files disagree with their receipt'
}
Invoke-ForgeExperiment -c "import json,sys,pathlib; d=json.loads(pathlib.Path(sys.argv[1]).read_text(encoding='utf8')); print(json.dumps(d['release_cache'], indent=2))" "$cache/index.json"
```

Compare the full manifest and audit digests, exam digest and options in `release_cache` to the approved study
record. Check the historical manifest against `$archive/train/m4-t2-any-long1/meta.json` when available.
The prefix `6eb4ed032ce8` only identifies the example. A different selection needs a new baseline.
Keep separate caches by wording arm and share each cache read-only between its two seeds after the build.
Check for `windows.npy`, `windows.json`, `caption_tokens.npy`, `caption_token_lengths.npy`, normalization statistics
and the augmented arm's `recaption.json`. Verify the source row IDs and actual draws in the pair. Equal seeds
alone cannot establish equal draws. Save a draw trace if needed. The next block spends GPU time.

```powershell
Invoke-ForgeExperiment -m forge_motion.go @recipe --power-target 440 --pause-file $pause
if (-not (Test-Path "$run/best.pt")) { throw 'Missing selected checkpoint' }
if ((Get-Content "$run/meta.json" -Raw | ConvertFrom-Json).manifest_sha256 -ne $manifest) {
    throw 'Training manifest changed'
}
if (Test-Path "$run/exam/wording-dev.json") { throw 'Prior wording results exist' }
$bestHash = (Get-FileHash "$run/best.pt" -Algorithm SHA256 -ErrorAction Stop).Hash
Invoke-ForgeExperiment -m forge_motion.exam --run $run --checkpoint best --cfg 3 --seeds '1,2,3'
Invoke-ForgeExperiment -m forge_motion.exam_wording --run $run --checkpoint best `
    --split dev --seeds 1 2 3 --device cuda
if ((Get-FileHash "$run/best.pt" -Algorithm SHA256 -ErrorAction Stop).Hash -ne $bestHash) {
    throw 'Exam weights changed'
}
Invoke-ForgeExperiment scripts/motion_release_audit.py --t2 $run
```

Retain `go.log`, the training log, `meta.json`, `best.pt`, `exam/best/release-metrics.json`,
`exam/best/release-exam.html` and `exam/wording-dev.json`. The automatic frozen exam uses `best.pt` and the
automatic wording exam defaults to the latest moving average. The explicit calls align the two checkpoints.
The [wording exam](../../resources/training/forge_motion/exam_wording.py) can reuse rows by filename and
settings without comparing weight hashes. Only continue an interrupted exam after matching the digest,
prompt and scorer versions. Sampling seeds 1, 2 and 3 determine the two-of-three verdict for each case.

| Comparison | Hold fixed | Continue when both training seeds agree |
| --- | --- | --- |
| Remove `--wordings` | Same source rows, draws and contact loss | Keep augmentation if it gains more fresh cases than it loses and retains the control's passing frozen cases. |
| Set `--contact-loss 0` | Same wording cache and world root | Keep contact loss if stance foot travel falls at least 10% with no lost jump, turn or walk cases. Measure horizontal travel per planted second in body heights using fixed reference contact labels. |
| Add `--heading-root` | Same words and contact loss | Keep heading coordinates if more turns pass and no forward or in-place walk regresses. Score in world space after decoding. |
| Add approved dense rigs and real planted turns | Same sample budget and recipe, fresh paired control | Continue if the unseen dense rigs gain cases and the sparse rigs lose none. Keep evaluation bodies and their ancestors out. |

Start with the wording comparison and change one factor per follow-up. Before a longer run, inspect the sliding turns and zero-height jumps. Use a stationary clip, reversed direction, shuffled captions, opposite hand and reversed step order as negative controls. A rule that approves its counterexample needs repair and a new version. Rescore both arms under that version.

For the product, compare the raw generator, the parsed request forced through T2 and the full director with capture and library enabled. Keep prompt, rig and seed paired. Save the parsed action, selected source, fallback reason and the exported time series per step. Check start and end times, speed in m/s, foot sliding, takeoff, landing, hand and order. The estimated 112/156 combines a reader decision with a known result. Only generation and playback can measure execution.

The proposed raw screens are 46/52 frozen and 94/156 fresh. Also report every required action on every body. The rig cohort has 47 passes, 8 failures and 55 awaiting review. Reaching 85% needs at least 94/110 passes, or 47 more among the 55 pending reviews. Publish the performance and combined holdouts separately. Keep 100 open prompts for owner judgment, with a target of 60 correct, and 20 blind character pairs with 14 correct contrasts. For 40 randomized blind pairs against UniMate, require at least 20 wins or ties and report ties separately. Match durations, views and rigs and disclose prompt adaptations.

After selecting the checkpoint and locking the scorer, run the 50 reserved sentences once with the wording command above using `--split confirm`. Keep their text private and exclude the set from further tuning. Report failures even when the aggregate passes.

## P5.3. T3 checks for physical errors and sentence agreement

R6b trained for 30,000 steps at width 384 and depth 6. The balanced run used 14,000 at width 256 and depth 4. Repeat at equal size and duration. Start with the approved D3 cache and create a separate index of reciprocal caption swaps.

```powershell
$base = "$t/caches/t3-d3-v1"
$swap = "$work/t3-swaps"
if (Test-Path $swap) { throw 'Choose a new comparison index' }
Invoke-ForgeExperiment -m forge_motion.t3_d3 balance-captions --base $base --out $swap
Invoke-ForgeExperiment -c "import json,sys,pathlib; d=json.loads(pathlib.Path(sys.argv[1]).read_text(encoding='utf8')); print(d['feature_cache'], d['caption_swap_seed'], d['caption_swaps'], d['census'])" "$swap/index.json"
```

The new index replaces `text_mismatch` rows and shares the base features. Confirm the resolved `feature_cache`
is in the snapshot, the swap seed is 42 and all splits have swaps. Compare source, family and rig counts, and
retain the two index hashes. Check clean real motion in validation and test before calibrating. A rebuild with
`t3_d3 build` can skip missing clips or captions, so reconcile its census with the selected manifest first.

The [T3 CLI](../../resources/training/forge_motion/t3_d3.py) at the original language baseline lacked seed, pause and power controls. The [training branch](#existing-pilot) added them. On the chosen checkout verify the saved seed, full optimizer and random state recovery, power guard and tested pause path before scheduling any new comparison. Use the saved arguments for both seeds and both caches with a different run name each time.

The trainer selects by aggregate AUROC on the original cache and by the average of physical AUROC and caption
accuracy on the balanced cache. Compare the fixed last step of both runs on the same balanced cache. Stage
the final weights in a fresh evaluation directory because the scorer reads `best.pt` and writes `t3_eval.json`.
For CPU scoring, set `$critic` to a trusted, finished run and `$t2Reference` to one fixed T2 run with all its
raw samples. Use the same T2 reference for all four cells. Verify the original cache path in the critic's
`meta.json` because `agree` uses it for normalization.

```powershell
if (-not $critic -or -not $t2Reference) { throw 'Select completed T3 and T2 runs' }
Invoke-ForgeExperiment -c "import torch,sys; d=torch.load(sys.argv[1], map_location='cpu', weights_only=True); print(d['meta']['cache'], d['meta']['seed'], d['step']); sys.exit(int(d['step'] != 30000))" "$critic/latest.pt"
$evaluation = Join-Path $work ((Split-Path -Leaf $critic) + '-final')
New-Item -ItemType Directory -Path $evaluation -ErrorAction Stop | Out-Null
Copy-Item -LiteralPath "$critic/meta.json" -Destination $evaluation -ErrorAction Stop
Copy-Item -LiteralPath "$critic/latest.pt" -Destination "$evaluation/best.pt" -ErrorAction Stop
Invoke-ForgeExperiment -m forge_motion.t3_d3 eval --cache $swap --run $evaluation --device cpu
Invoke-ForgeExperiment -m forge_motion.t3_d3 agree --run $evaluation --t2-run $t2Reference --label best --device cpu
Invoke-ForgeExperiment scripts/motion_release_audit.py --t3 $evaluation
```

Retain `train_summary.json` for the training selection and the separate `t3_eval.json` and `t3_agree_*.json`
for fixed-step scoring. Check the number of rule-scored samples against the saved T2 exam. The agreement code
ignores visual-only cases and can skip missing clips. The caption metric gives ties half credit. The present
evaluator reports global clean false alarms. Per-family calibration checks and the two-output model below
still require code.

Use batch 32 and AdamW at 0.0003, holding out whole source motions before corruption. Keep the correct clip and caption together as a positive. Pair clips with smooth wrong actions from the same family and source, swapping captions both ways. Add left versus right, fast versus slow and reversed sequences. Separately corrupt foot contact, root jumps, grip and prop rigidity. Mesh errors require geometry and part traces, so mark unavailable signals unknown.

Calibrate at the 95th percentile of clean real validation scores for each model. Lock the threshold. Report per-kind recall, aggregate and physical AUROC, clean false alarms by family, caption wins and ties, and rule agreement on the generated clips. Compare caption-only and motion-only controls for leakage. Require aggregate AUROC at least 0.95 and at most 5% clean false alarms. For a proposed two-output critic also require physical AUROC at least 0.95 and 85% correct reciprocal choices on new groups. Separate the physical and semantic losses if one improves at the other's expense. Keep the critic advisory until blind owner review. Reserve a fresh test before using it as a training reward.

## How much GPU time to reserve

| Decision | Budget for two recipes and two seeds | Basis |
| --- | --- | --- |
| T1 control and degradation | 25 minutes recorded | The four completed training entries total 1,505.1 seconds in the pilot ledger. Exclude them from remaining time. |
| Grip pilot including its timing run | [20 hours total](model-comparison.md#an-experiment-limited-to-20-gpu-hours) | Up to one hour of timing comes out of the two hours for controls. Reuse matching T1 results and count only new GPU time. |
| T2 control and one variant | About 6.2 hours at 40,000 steps, then about 20 hours if both advance to 130,000 from scratch | About 5 active hours per long run. The shorter schedule includes its own decay. |
| T3 original and balanced | About 4.6 hours | About 69 minutes per 30,000 steps. |

The original short T2 and T3 estimates total about 10.8 hours before subtracting completed jobs. Keep these separate from the 20 hour grip cap.
Allow about 20 more hours for the longer T2 comparison if the pilot warrants it. These estimates exclude GPU exams and rendering outside
the grip pilot. Time the first 500 steps during a scheduled run and update the estimate. Stop after the first
comparison if its continuation rule fails. A single 20 hour allocation for grips gives no additional GPU time
for these studies.

## P6. Reproduce the benchmark and stage the release

Stage the cleared data and exam independently of model quality. Use a clean disposable build checkout and new
output folders to keep the old 50,000-step submission with manifest `9f117ebaf9cc` separate. Explicitly assign
`$selectedT2` from the selection record. Never assume the last arm trained was the one selected. The example
below stages a combined candidate for inspection.

```powershell
$run = (Resolve-Path -LiteralPath $selectedT2 -ErrorAction Stop).Path
$stage = "$work/p6"
if (Test-Path $stage) { throw 'Choose a new staging directory' }
$revision = git rev-parse HEAD
if ($LASTEXITCODE -ne 0) { throw 'Missing scorer revision' }
$runManifest = (Get-Content "$run/meta.json" -Raw | ConvertFrom-Json).manifest_sha256
if ((Get-FileHash "$t/releases/t2-any-relabel/manifest.jsonl" -ErrorAction Stop).Hash -ne $runManifest) {
    throw 'Selection and release differ'
}
Invoke-ForgeExperiment -m forge_motion.package_dataset --root $env:FORGE_TRAIN_ROOT `
    --release "$t/releases/t2-any-relabel" --out "$stage/data"
Invoke-ForgeExperiment "$stage/data/verify.py"
Invoke-ForgeExperiment scripts/motion_release_audit.py --index "$stage/data/index.jsonl"
Invoke-ForgeExperiment -m forge_motion.package_exam --out "$stage/exam" --commit $revision
Invoke-ForgeExperiment -m forge_motion.portable export --run $run --out "$stage/model"
Invoke-ForgeExperiment scripts/motion_release_audit.py --t2 $run --staged-model "$stage/model" |
    Set-Content "$stage/model-audit.json" -Encoding utf8
$staged = (Get-Content "$stage/model-audit.json" -Raw | ConvertFrom-Json).t2.staging
if ($staged.manifest_matches -ne $true -or $staged.step_matches -ne $true -or
    (Get-Content "$stage/data/summary.json" -Raw | ConvertFrom-Json).release_manifest_sha256 -ne $runManifest) {
    throw 'Staged data, model and exam disagree'
}
Invoke-ForgeExperiment -m forge_motion.portable sample --model "$stage/model" `
    --rig "$stage/exam/rigs/warrior.json" --prompt 'A person turns around.' `
    --seed 1 --raw --device cpu --out "$stage/turn.glb"
Invoke-ForgeExperiment -m build --wheel --no-isolation --outdir "$stage/dist"
```

The packaged scorer skips missing files, so first map the frozen D5 samples from a trusted local run into the benchmark layout. Require the same prompts, all 52 cases and the same three seeds.

```powershell
$source = "$run/exam/best"
$results = Get-Content "$source/release-metrics.json" -Raw | ConvertFrom-Json
$exam = Get-Content "$stage/exam/exam_set.json" -Raw | ConvertFrom-Json
$cases = @($results.cases | Where-Object cohort -eq 'frozen D5')
if ($results.planted -ne $false -or $cases.Count -ne 52) { throw 'Need 52 raw cases' }
New-Item -ItemType Directory -Path "$stage/clips" -ErrorAction Stop | Out-Null
foreach ($body in $exam.rigs) {
    $folder = "$stage/clips/$($body.id)"
    New-Item -ItemType Directory -Path $folder -ErrorAction Stop | Out-Null
    foreach ($prompt in $exam.prompts.($body.family).PSObject.Properties) {
        $cell = @($cases | Where-Object { $_.rig -ceq $body.id -and $_.action -ceq $prompt.Name })
        if ($cell.Count -ne 1 -or $cell[0].prompt -cne $prompt.Value) { throw 'Unmatched case' }
        if (($cell[0].samples.seed -join ',') -ne '1,2,3') { throw 'Invalid seeds' }
        foreach ($sample in $cell[0].samples) {
            $name = "$($body.id)_$($prompt.Name)_$($sample.seed).npz"
            Copy-Item -LiteralPath "$source/$($sample.file)" -Destination "$folder/$name" -ErrorAction Stop
        }
    }
}
if (@(Get-ChildItem "$stage/clips" -Recurse -File).Count -ne 156) { throw 'Incomplete set' }
Invoke-ForgeExperiment -m forge_motion.exam_rules --exam-set "$stage/exam" --clips "$stage/clips"
$score = Get-Content "$stage/clips/exam_rules.json" -Raw | ConvertFrom-Json
if ($score.refused_rigs.Count -ne 0 -or $score.samples.Count -ne 156 -or
    @($score.ruled_cells_passing.PSObject.Properties).Count -ne 52) { throw 'Incomplete scoring' }
foreach ($cell in $cases) {
    $key = "$($cell.rig)/$($cell.action)"
    if ($cell.scored -ne 3 -or $score.ruled_cells_passing.$key -ne ($cell.verdict -ceq 'pass')) {
        throw "Rescore differs for $key"
    }
    foreach ($sample in $cell.samples) {
        $row = @($score.samples | Where-Object {
            $_.rig -ceq $cell.rig -and $_.action -ceq $cell.action -and $_.seed -eq $sample.seed
        })
        if ($row.Count -ne 1 -or $row[0].pass -ne $sample.pass) { throw "Seed differs for $key" }
    }
}
```

1. Require zero refused rigs, three scored samples per case and no unreviewed rows. Remove one seed in a scratch copy to test coverage. Compare every verdict with the original run and keep fresh wording results separate.
2. Verify the exported tensors against the chosen moving average, normalization statistics against the run cache and the selected step against the exam. Reinstall the wheel and pinned dependencies from a local wheelhouse in a clean environment outside the checkout. With cached encoder weights, repeat the CPU sample and compare joint IDs, times and transforms. The portable GLB shows an animated skeleton. Review skinned character playback separately.
3. Give T1 a standalone mesh predictor, labeled imported example and false rigid body test. Give T3 a standalone scorer, clean calibration fixture and a smooth wrong-action pair. Both interfaces still need implementation. Each model needs a separate card with scope, exclusions, source terms, attribution, compute, hashes, units, axes, seeds, scorer revision, raw predictions and visible failure cases.
4. Rebuild the Space with the exact wheel, bundle and example hashes. Show whether a sample came from the model, a correction or a fallback. Scan packages for private paths, tokens and restricted data. Hash the final files and verify after copying. Send the owner the checklist and rendered comparisons for each candidate. Publish only the approved packages on Hugging Face and record their immutable revisions in the training log.
