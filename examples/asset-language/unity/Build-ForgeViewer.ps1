# Set up the reusable viewer once with -Player. Add one continuous take per invocation.
# Serve <Destination>/Web over loopback HTTP and open index.html?asset=models/name.bundle
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Editor,
    [Parameter(Mandatory)][string]$Destination,
    [switch]$Player,
    [ValidatePattern('^[a-z0-9_-]+$')][string]$Name,
    [string]$Model,
    [ValidateSet('hand_l','hand_r')][string]$Socket,
    [ValidatePattern('^[A-Za-z0-9_-]+$')][string]$Weapon = 'weapon',
    [switch]$FixedControl,
    [switch]$Articulated,
    [switch]$Cloth
)

$ErrorActionPreference = 'Stop'
$exe = (Resolve-Path -LiteralPath $Editor).ProviderPath
$root = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Destination)
$project = Join-Path $root 'Project'
$web = Join-Path $root 'Web'
$marker = Join-Path $root '.forge-viewer'
if (-not $Player -and -not $Model) { throw 'Specify -Player or -Model' }
if ($Articulated -and ($FixedControl -or -not $Model)) { throw 'Articulated validation needs a moving model.' }
if ($Cloth -and ($FixedControl -or -not $Model)) { throw 'Cloth validation needs a moving model.' }
if ($Model -and (-not $Name -or -not $Socket)) { throw 'Specify -Name and -Socket for each GLB' }
if ($Name -and $Name -cnotmatch '^[a-z0-9_-]+$') { throw 'Use a lower-case bundle name' }
if (Test-Path -LiteralPath $root) {
    if (-not (Test-Path -LiteralPath $marker -PathType Leaf)) { throw 'Choose a new destination or a staged viewer directory.' }
} else {
    New-Item -ItemType Directory -Path $root | Out-Null
    New-Item -ItemType File -Path $marker | Out-Null
}
$lock = Join-Path $project 'Temp/UnityLockfile'
if (Test-Path -LiteralPath $lock) {
    # An interrupted import can leave the file behind after the Editor releases its handle.
    try { [IO.File]::Open($lock, 'Open', 'Read', 'None').Dispose() }
    catch { throw 'Close the staged Unity project before rebuilding.' }
}
foreach ($relative in 'Assets/Models', 'Assets/Editor', 'Packages', 'ProjectSettings') {
    New-Item -ItemType Directory -Path (Join-Path $project $relative) -Force | Out-Null
}
Copy-Item -LiteralPath "$PSScriptRoot/ProjectSettings/ProjectVersion.txt" -Destination "$project/ProjectSettings"
$packages = Get-Content -LiteralPath "$PSScriptRoot/Packages/manifest.json" -Raw | ConvertFrom-Json
foreach ($module in 'assetbundle','unitywebrequestassetbundle') {
    $packages.dependencies | Add-Member -NotePropertyName "com.unity.modules.$module" -NotePropertyValue '1.0.0' -Force
}
$packages | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath "$project/Packages/manifest.json" -Encoding utf8
Get-ChildItem -LiteralPath "$PSScriptRoot/Viewer" -File -Recurse |
    Where-Object { $_.Extension -in '.cs','.jslib','.shader' } |
    ForEach-Object {
        $relative = $_.FullName.Substring("$PSScriptRoot/Viewer/".Length)
        Copy-Item -LiteralPath $_.FullName -Destination (Join-Path "$project/Assets" $relative) -Force
    }

function Invoke-ForgeViewerBuild([string]$Method, [string]$Log, [string]$Options) {
    $line = '-batchmode -nographics -projectPath "' + $project + '" -buildTarget WebGL -job-worker-count 4 ' +
        '-executeMethod ' + $Method + ' -quit -logFile "' + $Log + '" ' + $Options
    # The editor can start a licensing client shared with another project.
    # Wait for the batch editor itself, not the entire process tree.
    $process = Start-Process -FilePath $exe -ArgumentList $line -WindowStyle Hidden -PassThru
    $process.WaitForExit()
    if ($process.ExitCode) { throw "Unity failed with code $($process.ExitCode). Inspect $Log" }
}

if ($Player) {
    Invoke-ForgeViewerBuild 'ForgeWeb.Player' "$root/player.log" ''
    if (-not (Test-Path -LiteralPath "$web/Build/Web.loader.js")) { throw 'Missing Unity loader' }
    Copy-Item -LiteralPath "$PSScriptRoot/Viewer/index.html" -Destination "$web/index.html" -Force
}

if ($Model) {
    $source = (Resolve-Path -LiteralPath $Model).ProviderPath
    $sha = (Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash
    $target = Join-Path $project "Assets/Models/$Name.glb"
    Copy-Item -LiteralPath $source -Destination $target -Force
    $options = "-forgeName $Name -forgeSocket $Socket -forgeWeapon $Weapon"
    if ($FixedControl) { $options += ' -forgeFixedControl' }
    if ($Articulated) { $options += ' -forgeArticulated' }
    if ($Cloth) { $options += ' -forgeCloth' }
    Invoke-ForgeViewerBuild 'ForgeBundle.Model' "$root/$Name.log" $options
    $report = Get-Content -LiteralPath "$web/models/$Name.json" -Raw | ConvertFrom-Json
    $bundle = Join-Path $web "models/$Name.bundle"
    if (-not $report.passed -or $report.sourceSha256 -ne $sha -or
        $report.bundleSha256 -ne (Get-FileHash -LiteralPath $bundle -Algorithm SHA256).Hash) {
        throw "Mismatched Unity bundle for $Name"
    }
    Write-Output $bundle
}
if (Test-Path -LiteralPath "$web/index.html" -PathType Leaf) { Write-Output "$web/index.html" }
