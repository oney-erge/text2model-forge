# How to run the P5 and P6 experiments

Suppose the wizard raises his staff and then walks slowly. To see how well this worked, we need the location of the staff, the distance from its grip to the hand, the order of the two movements and the walking speed. A convincing video can still show a staff slipping out of the wizard's hand.

In [P5 and P6](../plan.md#training-and-hugging-face), P5 covers measurements and training, and P6 covers the benchmark, packages and release checks. Record results and decisions in the [training log](../training-log.md). The pilot sizes, budgets and continuation rules below are proposals to freeze before collecting results. The first table gives the measurements on saved runs.

## Verification on saved runs

Use PowerShell at the repository root with Python 3.11 or newer. For the saved runs, set `FORGE_TRAIN_ROOT` to the directory containing `train`. The default is shown below. Set `$o` to the archive containing the submission and experiment directories. The [audit](../../scripts/motion_release_audit.py) uses the standard library and reads the files in place.

```powershell
if (-not $env:FORGE_TRAIN_ROOT) { $env:FORGE_TRAIN_ROOT = "$HOME/t2mf-native" }
$t = Join-Path $env:FORGE_TRAIN_ROOT 'train'
$o = Join-Path (Split-Path -Parent $PWD.Path) 'outputs'
$data = "$t/release-packages/creature-motion-v1-6eb4ed032ce8"
$long = "$t/m4-t2-any-long1"
function Invoke-ForgeExperiment {
    python -B @args
    if ($LASTEXITCODE -ne 0) { throw "Experiment stopped with exit code $LASTEXITCODE" }
}
Invoke-ForgeExperiment scripts/motion_release_audit.py `
    --index "$data/index.jsonl" --t1 "$t/m3-t1-d4b" --t2 $long `
    --staged-model "$o/forge-motion-hf-submission/model" --t3 "$t/r6b-t3-d3-v2" `
    --matched "$o/forge-motion-experiments/critic-r6b-matched-comparison.json"
Invoke-ForgeExperiment scripts/motion_release_audit.py --t3 "$o/forge-motion-experiments/t3-balanced"
```

Exit zero means the audit could read and compare the selected evidence. Read the counts, failed checks and staging comparisons. Run `Invoke-ForgeExperiment "$data/verify.py"` separately to check the packaged clip hashes and counts.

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

The remaining commands describe future experiments. Use a separate writable snapshot of the approved data, the installed motion training environment, locally cached CLIP ViT-B/32 weights and a clean checkout. Disable network access and check any absolute cache references in metadata. The [recipe driver](../../resources/training/forge_motion/go.py) can rebuild a release when inputs change. Inspect the release and cache hashes before spending GPU time.

```powershell
if (-not $env:FORGE_EXPERIMENT_ROOT) { throw 'Set a private experiment root first' }
if ((Resolve-Path $env:FORGE_EXPERIMENT_ROOT).Path -eq (Resolve-Path $env:FORGE_TRAIN_ROOT).Path) {
    throw 'Use a separate copy of the training data'
}
$env:FORGE_TRAIN_ROOT = (Resolve-Path $env:FORGE_EXPERIMENT_ROOT).Path
$t = Join-Path $env:FORGE_TRAIN_ROOT 'train'
$work = Join-Path $t 'p5-pilot-01'
New-Item -ItemType Directory -Path $work -ErrorAction Stop | Out-Null
$pause = "$work/PAUSE"
Invoke-ForgeExperiment -m forge_motion.go list
```

Use one owner-approved GPU job at a time. The queue calls `keep_awake.hold()` and keeps the 450 W safety guard active. Use a 440 W target and pause T1 or T2 via the supplied file. Exit 75 means the trainer saved a checkpoint and paused. Resume the same run with `--resume` once cleared. Stop at a safe point for missing approvals, changed inputs, nonfinite loss, memory errors or a spent budget. Record any change in token budget and repeat its control.

## P5.1. T1 on fused geometry and weapon grips

For separate assets, carry the part ID and socket directly into the rig. For imported or fused geometry, reproduce the T1 baseline on D4 v1.2. The warrior check reads `warrior_statue.npz` and `statue_truth_labels.json` from `$HOME/t2mf-native/any-motion-20261202/imports` independently of `FORGE_TRAIN_ROOT`. Verify the two fixture hashes first.

```powershell
Invoke-ForgeExperiment -m forge_motion.go t1-d4b --dataset "$t/t1-anatomy-data-v1" `
    --run "$work/t1-control-0" --steps 4000 --power-target 440 --pause-file $pause
Invoke-ForgeExperiment scripts/motion_release_audit.py --t1 "$work/t1-control-0"
```

The recipe samples 4,096 points, batch 32, learning rate 0.0004, warmup 200 steps, validation every 500 and warrior checks every 1,000. Inspect `exam/summary.json` and the labeled surfaces for the checkpoint with the lowest validation loss. The runner omits the seed when calling the [trainer](../../resources/training/forge_motion/t1_d4.py). Wire it through and retain the evaluated checkpoints before comparing two seeds. Read the step from the checkpoint itself because the final report can label an earlier checkpoint with the last training step.

For the next run, keep architecture and sampling fixed and add training copies with fused handles, missing edges and clothing in contact with the weapon. Give the control equal draws of the originals. Among validation checkpoints with body false rigidity at or below 10%, maximize strict held weapon recall and break ties by lower validation loss. Require at least 70% held-out weapon recall, at least 50% warrior sword recall and at most 10% warrior body error. This means the checkpoint at step 2,000 fails because it freezes more than half the body despite finding enough of the sword. The warrior is a development example. Repeat the two warrior limits on unseen fused imports and publish every failure.

### Grip pilot to implement

Use 40 body lineages and 40 prop lineages split 32/4/4 on each axis. For each partition, pair each body with four props and include a no-prop control. Save the separate meshes, part IDs, joint transforms, contact vertices, socket origin, signed shaft and palm axes, units, hand, handle length and any rotational symmetry. Render six calibrated views with depth and masks. Produce three copies per assembly, clean, fused and partly occluded with remeshing. Keep the original triangle correspondence or flag it unknown.

* Compare authored sockets, the nearest handle axis to the palm, T1 with that geometric fit and a small learned fit. Test a cape touching the wrist, a bare hand, swapped hands, a blade offered as the handle and a second prop crossing the first. Include two-handed grips and a chain with independently moving rigid links.
* Start with a shared point network on 4,096 positions, normals and distances to each palm. Use widths 64, 128 and 256 with pooled context. Predict part labels, contact probability, hand, socket translation, two orthogonal axes and confidence. Use cross entropy for labels, binary cross entropy for contact and confidence, smooth L1 for translation in handle lengths and angular error in radians modulo symmetry. Start with unit weights. Mask unavailable labels and regress poses only on valid grips. Use AdamW, learning rate 0.0003, batch 16, 4,000 steps. Calibrate acceptance on validation only.
* Reimport the assembly. Measure the socket relative to its hand every frame through lift, walk and strike. Report coverage, wrong hand, false attachment on negatives, body error and maximum rigid distance drift divided by prop length. Measure both contacts for a two-handed weapon. Score links individually. A cape has no rigid hand socket.
* Continue only if both seeds improve accepted correct grips over the geometric fit, coverage reaches 80%, at least 90% of accepted grips have the correct hand, position error within 5% of handle length and angle within 15°, and no negative gets attached. Require rigid drift below 0.1%. Report numerators as well as percentages. If authored sockets fail, fix binding or export first. An abstention requests review.

## P5.2. T2 on new wording and new bodies

Use the 29.9M model with 120 frames at 30 fps, width 384, depth 6, six heads, world root coordinates and warmup of 1,000 steps. The example trains a 40,000-step control without the compilation used in the archived 130,000-step run. Keep compilation identical across arms and verify Triton locally before enabling it.

```powershell
$seed = 0
$run = "$work/t2-control-$seed"
$recipe = @('t2-any', '--release', '--relabel', '--balanced-sampling',
    '--cell-power', '0.5', '--people-share', '0.65', '--wordings', '--contact-loss', '1',
    '--steps', '40000', '--batch', '24', '--max-tokens', '72000', '--lr', '0.0003',
    '--save-every', '10000', '--validation-windows', '1000', '--seed', $seed,
    '--no-exam', '--no-deliver', '--run', $run)
Invoke-ForgeExperiment -m forge_motion.go @recipe --cache-only --device cpu
```

Check the resulting cache index and release receipt against the historical manifest starting with `6eb4ed032ce8`. If the manifest changed, record a new baseline and use the approved cache arguments for training.

```powershell
Invoke-ForgeExperiment -m forge_motion.go @recipe --power-target 440 --pause-file $pause
if (-not (Test-Path "$run/best.pt")) { throw 'Missing selected checkpoint' }
Invoke-ForgeExperiment -m forge_motion.exam --run $run --checkpoint best --cfg 3 --seeds '1,2,3'
Invoke-ForgeExperiment -m forge_motion.exam_wording --run $run --checkpoint best `
    --split dev --seeds 1 2 3 --device cuda
Invoke-ForgeExperiment scripts/motion_release_audit.py --t2 $run
```

Use a fresh run directory for every arm and seed. Explicit checkpoint selection matters. The automatic frozen exam uses `best.pt` and the automatic wording exam defaults to the latest moving average. The audit compares their contents. Sampling seeds 1, 2 and 3 determine the two-of-three verdict for each case.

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
Invoke-ForgeExperiment -m forge_motion.t3_d3 balance-captions --base $base --out $swap
```

The [T3 CLI](../../resources/training/forge_motion/t3_d3.py) currently uses seed zero and lacks safe pause and power options. Add seed forwarding, checkpoint and resume support and the same GPU guard before launching the comparison. The existing arguments below specify the first control. Repeat with the swap cache and a different run name. The trainer selects checkpoints by aggregate AUROC on the original cache and by the average of physical AUROC and caption accuracy on the balanced cache. Compare the fixed last step of both runs on the same balanced cache. Stage the final weights in a fresh evaluation directory because the scorer reads `best.pt` and writes `t3_eval.json`.

```powershell
$critic = "$work/t3-control-0"
Invoke-ForgeExperiment -m forge_motion.t3_d3 train --cache $base --run $critic `
    --steps 30000 --dim 384 --depth 6 --heads 6 --device cuda
$evaluation = "$critic-final"
New-Item -ItemType Directory -Path $evaluation -ErrorAction Stop | Out-Null
Copy-Item -LiteralPath "$critic/meta.json" -Destination $evaluation -ErrorAction Stop
Copy-Item -LiteralPath "$critic/latest.pt" -Destination "$evaluation/best.pt" -ErrorAction Stop
Invoke-ForgeExperiment -m forge_motion.t3_d3 eval --cache $swap --run $evaluation --device cpu
Invoke-ForgeExperiment -m forge_motion.t3_d3 agree --run $evaluation --t2-run $run --label best --device cpu
Invoke-ForgeExperiment scripts/motion_release_audit.py --t3 $evaluation
```

Use batch 32 and AdamW at 0.0003, holding out whole source motions before corruption. Keep the correct clip and caption together as a positive. Pair clips with smooth wrong actions from the same family and source, swapping captions both ways. Add left versus right, fast versus slow and reversed sequences. Separately corrupt foot contact, root jumps, grip and prop rigidity. Mesh errors require geometry and part traces, so mark unavailable signals unknown.

Calibrate at the 95th percentile of clean real validation scores for each model. Lock the threshold. Report per-kind recall, aggregate and physical AUROC, clean false alarms by family, caption wins and ties, and rule agreement on the generated clips. Compare caption-only and motion-only controls for leakage. Require aggregate AUROC at least 0.95 and at most 5% clean false alarms. For a proposed two-output critic also require physical AUROC at least 0.95 and 85% correct reciprocal choices on new groups. Separate the physical and semantic losses if one improves at the other's expense. Keep the critic advisory until blind owner review. Reserve a fresh test before using it as a training reward.

## How much GPU time to reserve

| Decision | Budget for two recipes and two seeds | Basis |
| --- | --- | --- |
| T1 control and degradation | 24 minutes | About 6 minutes per 4,000 steps previously. Cap the separate grip prototype at one additional hour for its first timing run. |
| T2 control and one variant | About 6.2 hours at 40,000 steps, then about 20 hours if both advance to 130,000 from scratch | About 5 active hours per long run. The shorter schedule includes its own decay. |
| T3 original and balanced | About 4.6 hours | About 69 minutes per 30,000 steps. |

Time the first 500 steps to update the estimate and budget data review, caching, exams and rendering separately. Stop after the first comparison if its continuation rule fails.

## P6. Reproduce the benchmark and stage the release

Stage the cleared data and exam independently of model quality. Use a clean revision and new output folders to keep the old 50,000-step submission with manifest `9f117ebaf9cc` separate. The example below stages the selected T2 run in `$run` for inspection.

```powershell
$stage = "$work/p6"
$revision = git rev-parse HEAD
Invoke-ForgeExperiment -m forge_motion.package_dataset --root $env:FORGE_TRAIN_ROOT `
    --release "$t/releases/t2-any-relabel" --out "$stage/data"
Invoke-ForgeExperiment "$stage/data/verify.py"
Invoke-ForgeExperiment scripts/motion_release_audit.py --index "$stage/data/index.jsonl"
Invoke-ForgeExperiment -m forge_motion.package_exam --out "$stage/exam" --commit $revision
Invoke-ForgeExperiment -m forge_motion.portable export --run $run --out "$stage/model"
Invoke-ForgeExperiment scripts/motion_release_audit.py --t2 $run --staged-model "$stage/model"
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
```

1. Require zero refused rigs, three scored samples per case and no unreviewed rows. Remove one seed in a scratch copy to test coverage. Compare every verdict with the original run and keep fresh wording results separate.
2. Verify the exported tensors against the chosen moving average, normalization statistics against the run cache and the selected step against the exam. Reinstall the wheel and pinned dependencies from a local wheelhouse in a clean environment outside the checkout. With cached encoder weights, repeat the CPU sample and compare joint IDs, times and transforms. The portable GLB shows an animated skeleton. Review skinned character playback separately.
3. Give T1 a standalone mesh predictor, labeled imported example and false rigid body test. Give T3 a standalone scorer, clean calibration fixture and a smooth wrong-action pair. Both interfaces still need implementation. Each model needs a separate card with scope, exclusions, source terms, attribution, compute, hashes, units, axes, seeds, scorer revision, raw predictions and visible failure cases.
4. Rebuild the Space with the exact wheel, bundle and example hashes. Show whether a sample came from the model, a correction or a fallback. Scan packages for private paths, tokens and restricted data. Hash the final files and verify after copying. Send the owner the checklist and rendered comparisons for each candidate. Publish only the approved packages on Hugging Face and record their immutable revisions in the training log.
