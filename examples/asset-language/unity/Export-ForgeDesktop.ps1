# Export the selected continuous takes and verify their scene bindings in a clean Unity project.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Editor,
    [Parameter(Mandatory)][string]$Viewer,
    [Parameter(Mandatory)][string[]]$Name,
    [Parameter(Mandatory)][string]$Destination
)

$ErrorActionPreference = 'Stop'
$exe = (Resolve-Path -LiteralPath $Editor).ProviderPath
$root = (Resolve-Path -LiteralPath $Viewer).ProviderPath
$stage = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Destination)
if ((Test-Path -LiteralPath $stage) -or (Test-Path -LiteralPath "$stage.zip")) {
    throw 'Choose a new staging path and archive.'
}
if (-not (Test-Path -LiteralPath "$root/.forge-viewer" -PathType Leaf)) {
    throw 'Start with a staged Forge viewer.'
}
if (($Name | Sort-Object -Unique | Measure-Object).Count -ne $Name.Count) { throw 'Duplicate scene name.' }
foreach ($id in $Name) {
    if ($id -cnotmatch '^[a-z0-9_-]+$') { throw 'Expected local scene names.' }
    $report = Get-Content -LiteralPath "$root/Web/models/$id.json" -Raw | ConvertFrom-Json
    if (-not $report.passed -or -not $report.releases -or $report.sourceSha256 -ne
        (Get-FileHash -LiteralPath "$root/Project/Assets/Models/$id.glb" -Algorithm SHA256).Hash) {
        throw "Missing or stale handling evidence for $id."
    }
}
foreach ($relative in 'Assets/Models','Assets/Editor','Evidence','Packages','ProjectSettings') {
    New-Item -ItemType Directory -Path (Join-Path $stage $relative) -Force | Out-Null
}
foreach ($file in 'ForgeStudio.cs','ForgePerformance.cs','ForgeFloor.shader','ForgeFloor.mat','Models') {
    Copy-Item -LiteralPath "$root/Project/Assets/$file.meta" -Destination "$stage/Assets"
    if ($file -eq 'ForgeFloor.mat') {
        Copy-Item -LiteralPath "$root/Project/Assets/$file" -Destination "$stage/Assets"
    } elseif ($file -ne 'Models') {
        Copy-Item -LiteralPath "$PSScriptRoot/Viewer/$file" -Destination "$stage/Assets"
    }
}
Copy-Item -LiteralPath "$PSScriptRoot/Viewer/Editor/ForgeDesktop.cs" -Destination "$stage/Assets/Editor"
foreach ($id in $Name) {
    foreach ($suffix in 'asset','asset.meta','glb','glb.meta','unity','unity.meta') {
        Copy-Item -LiteralPath "$root/Project/Assets/Models/$id.$suffix" -Destination "$stage/Assets/Models"
    }
    Copy-Item -LiteralPath "$root/Web/models/$id.json" -Destination "$stage/Evidence"
}
foreach ($file in 'manifest.json','packages-lock.json') {
    Copy-Item -LiteralPath "$root/Project/Packages/$file" -Destination "$stage/Packages"
}
foreach ($file in 'ProjectVersion.txt','GraphicsSettings.asset','ProjectSettings.asset','QualitySettings.asset') {
    Copy-Item -LiteralPath "$root/Project/ProjectSettings/$file" -Destination "$stage/ProjectSettings"
}

$line = '-batchmode -nographics -projectPath "' + $stage + '" -buildTarget Win64 -job-worker-count 4 ' +
    '-executeMethod ForgeDesktop.Verify -quit -logFile "' + $stage + '/desktop.log"'
$job = Start-Process -WindowStyle Hidden -FilePath $exe -ArgumentList $line -PassThru
$job.WaitForExit()
if ($job.ExitCode -or -not (Test-Path -LiteralPath "$stage/Evidence/desktop.json")) {
    throw "Unity import failed. Inspect $stage/desktop.log."
}
$check = Get-Content -LiteralPath "$stage/Evidence/desktop.json" -Raw | ConvertFrom-Json
if (-not $check.passed -or $check.scenes.Count -ne $Name.Count) { throw 'Incomplete desktop verification.' }
$scenes = ($Name | ForEach-Object { "Assets/Models/$_.unity" }) -join [Environment]::NewLine
@"
Forge local playback

Extract this archive into a writable directory. Open that directory in Unity Hub with Unity $($check.unity).
Unity restores glTFast through the Package Manager. Open one of the scenes below and press Play.
Stop Play mode before opening another scene.

$scenes

Use the Game window toolbar to pause, scrub, set playback speed or switch cameras.
Drag the scene to orbit. Scroll to zoom. Reset restores the current view.
Each model's GLB is beside its scene. The Evidence folder records the sampled motion for each
import and a fresh desktop replay. These development examples have no release approval.
"@ | Set-Content -LiteralPath "$stage/START-HERE.txt" -Encoding utf8

Add-Type -AssemblyName System.IO.Compression.FileSystem
$archive = [IO.Compression.ZipFile]::Open("$stage.zip", [IO.Compression.ZipArchiveMode]::Create)
try {
    $files = @((Get-Item -LiteralPath "$stage/START-HERE.txt"))
    foreach ($dir in 'Assets','Packages','ProjectSettings','Evidence') {
        $files += Get-ChildItem -LiteralPath "$stage/$dir" -File -Recurse
    }
    foreach ($file in $files) {
        $relative = $file.FullName.Substring($stage.Length + 1).Replace('\','/')
        [IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
            $archive, $file.FullName, $relative, [IO.Compression.CompressionLevel]::Fastest
        ) | Out-Null
    }
} finally { $archive.Dispose() }
Write-Output "$stage.zip"
