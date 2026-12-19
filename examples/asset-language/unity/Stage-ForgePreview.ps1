# .\Stage-ForgePreview.ps1 -Kit ..\kit -Destination C:\Temp\ForgePreview
# Run the staged project with Unity.exe -batchmode -projectPath ... -executeMethod ForgePreview.Import -quit
# Open Assets/ForgePreview.unity and press Play. Evidence is saved beside Assets.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Kit,
    [Parameter(Mandatory)][string]$Destination
)

$ErrorActionPreference = 'Stop'
$kitRoot = (Resolve-Path -LiteralPath $Kit).ProviderPath
$project = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Destination)
if (Test-Path -LiteralPath $project) { throw 'Choose a new project path. Existing directories are protected.' }
$hashes = foreach ($index in 0..5) {
    $model = Join-Path $kitRoot "$index.glb"
    $digest = (Get-FileHash -Algorithm SHA256 -LiteralPath $model).Hash
    $report = Join-Path $kitRoot "$index.report.json"
    if (Test-Path -LiteralPath $report) {
        $receipt = Get-Content -LiteralPath $report -Raw | ConvertFrom-Json
        if ($receipt.source_sha256 -ne $digest) { throw "GLB differs from $report" }
    }
    $digest
}
New-Item -ItemType Directory -Path $project | Out-Null
foreach ($relative in 'Assets/ForgePlayer.cs', 'Assets/Editor/ForgePreview.cs',
                       'Packages/manifest.json', 'ProjectSettings/ProjectVersion.txt') {
    $target = Join-Path $project $relative
    New-Item -ItemType Directory -Path (Split-Path -Parent $target) -Force | Out-Null
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot $relative) -Destination $target
}
$models = Join-Path $project 'Assets/Models'
New-Item -ItemType Directory -Path $models | Out-Null
foreach ($index in 0..5) {
    $target = Join-Path $models "$index.glb"
    Copy-Item -LiteralPath (Join-Path $kitRoot "$index.glb") -Destination $target
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath $target).Hash -ne $hashes[$index]) {
        throw "Staged model $index differs from its source"
    }
}
Write-Output $project
