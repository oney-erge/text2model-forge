# Replay a cast of saved local reconstructions without a generation worker.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Inputs,
    [Parameter(Mandatory)][string]$Destination,
    [Parameter(Mandatory)][string]$Editor,
    [Parameter(Mandatory)][string]$Blender,
    [string]$Python = 'python',
    [string]$Cast = (Join-Path $PSScriptRoot 'duel.cast'),
    [string]$Handling = (Join-Path $PSScriptRoot 'digits.forge'),
    [string]$Performance,
    [string]$Motion = (Join-Path $PSScriptRoot '../locomotion/armed.forge')
)
$ErrorActionPreference = 'Stop'
$root = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Destination)
if (Test-Path -LiteralPath $root) { throw 'Supply a new destination for each replay.' }
$inputPath = (Resolve-Path -LiteralPath $Inputs).Path
$base = Split-Path -LiteralPath $inputPath
$actors = @((Get-Content -LiteralPath $inputPath -Raw | ConvertFrom-Json).actors)
if (!$actors.Count -or @($actors.id | Sort-Object -Unique).Count -ne $actors.Count) {
    throw 'Supply a nonempty set of distinct actors.'
}
$equipped = @($actors | Where-Object { $_.actor }).Count
if ($equipped) {
    if ($equipped -ne $actors.Count -or !$Performance -or $PSBoundParameters.ContainsKey('Cast') -or
        $PSBoundParameters.ContainsKey('Motion')) {
        throw 'Supply an actor file on every input and one -Performance. Omit -Cast and -Motion.'
    }
} else {
    $Cast = (Resolve-Path -LiteralPath $Cast).Path
}
if ($Performance) {
    $Performance = (Resolve-Path -LiteralPath $Performance).Path
    & $Python -m text2model_forge program perform $Performance --check
    if ($LASTEXITCODE) { throw 'Invalid performance.' }
}
$viewer = Join-Path $PSScriptRoot '../unity/Build-ForgeViewer.ps1'
$programs = Join-Path $root 'programs'
function Invoke-HandlingStage {
    & $Python -m text2model_forge program @args
    if ($LASTEXITCODE) { throw "Check the stage evidence in $root" }
}
foreach ($a in $actors) {
    if ($a.id -isnot [string] -or $a.id -cnotmatch '\A[a-z][a-z0-9_]{0,47}\z') {
        throw 'Invalid actor id in inputs.'
    }
    foreach ($key in 'front','back','profile','source','landmarks') {
        $a.$key = (Resolve-Path -LiteralPath (Join-Path $base $a.$key)).Path
    }
    if ($a.reuseSkin) {
        $a.reuseSkin = (Resolve-Path -LiteralPath (Join-Path $base $a.reuseSkin)).Path
    }
    if ($equipped) {
        $a.actor = (Resolve-Path -LiteralPath (Join-Path $base $a.actor)).Path
        $check = Invoke-HandlingStage perform $Performance --actor $a.actor --check | ConvertFrom-Json
        if ($check.actor -cne $a.id) { throw "Actor declaration does not match $($a.id)." }
    }
}
New-Item -ItemType Directory -Path $root | Out-Null
if ($equipped) {
    New-Item -ItemType Directory -Path $programs | Out-Null
    foreach ($a in $actors) {
        Invoke-HandlingStage perform $a.actor --prepare "$programs/$($a.id).forge"
    }
} else {
    Invoke-HandlingStage cast $Cast --score $Motion --out $programs
}
$compiled = Get-ChildItem -LiteralPath $programs -Filter '*.forge' -File
if ((($compiled.BaseName | Sort-Object) -join ',') -cne (($actors.id | Sort-Object) -join ',')) {
    throw 'Cast and input actor ids must match exactly.'
}
$rows = @(foreach ($a in $actors) {
    $id = $a.id
    $body = Join-Path $root "$id-body"
    $take = Join-Path $root "$id-take"
    $options = @('build-reference', "$programs/$id.forge",
        '--source', $a.source, '--image', $a.front, '--back-image', $a.back,
        '--right-image', $a.profile, '--landmarks', $a.landmarks, '--fit-views', 'generated',
        '--refine', 'both', '--face-detail', '--blend-seams', '--fit-fingers',
        '--weights', 'volume-layers', '--auto-strain', '--out', $body)
    if (!$equipped) { $options += @('--cast', $Cast) }
    if ($a.reuseSkin) { $options += @('--reuse-skin', $a.reuseSkin) }
    Invoke-HandlingStage @options | Out-Host
    Invoke-HandlingStage review-build $body --dense --blender $Blender --out "$body-review" | Out-Host
    if ($Performance) {
        $solve = @('perform', $Performance, '--build', $body, '--out', $take)
        if ($equipped) { $solve += @('--actor', $a.actor) }
        if (!$equipped -or $PSBoundParameters.ContainsKey('Handling')) { $solve += @('--handling', $Handling) }
        Invoke-HandlingStage @solve | Out-Host
    } else {
        Invoke-HandlingStage handle $Handling --build $body --out $take | Out-Host
    }
    & $Python -m scripts.check_handle_contact $take --output "$take/carry.json" | Out-Host
    if ($LASTEXITCODE) { throw "Failed wrist or grip check for $id" }
    if ($Performance) {
        & $Python -m scripts.check_carried_body $take --fps 60 --output "$take/body-contact.json" | Out-Host
        if ($LASTEXITCODE) { throw "Failed carried prop check for $id" }
    }
    [ordered]@{id=$id; label=$a.label; build="$id-body"; take="$id-take"
        front=$a.front; back=$a.back; profile=$a.profile}
})
& $viewer -Editor $Editor -Destination "$root/unity" -Player
foreach ($a in $rows) {
    $take = Join-Path $root $a.take
    $info = Get-Content -LiteralPath "$take/handling.json" -Raw | ConvertFrom-Json
    $parameters = @{Editor=$Editor; Destination="$root/unity"; Model="$take/asset.glb"
        Name=$a.id; Socket=$info.socket; Weapon=$info.part; Articulated=($info.hand_rig.joints -gt 0)}
    if ($info.cape) { $parameters.Cloth = $true }
    & $viewer @parameters
}
@{web='unity/Web';actors=$rows} | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath "$root/studio.json" -Encoding utf8
Write-Output "$root/studio.json"
