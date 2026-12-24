[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Glb,
    [Parameter(Mandatory)][string]$Manifest,
    [Parameter(Mandatory)][string]$Destination
)
$ErrorActionPreference = 'Stop'
$receipt = Get-Content -LiteralPath $Manifest -Raw | ConvertFrom-Json
if ((Get-FileHash -Algorithm SHA256 -LiteralPath $Glb).Hash -ne $receipt.sha256) {
    throw 'GLB does not match its action manifest'
}
$project = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Destination)
if (Test-Path -LiteralPath $project) { throw 'Choose a new project directory' }
New-Item -ItemType Directory -Path $project | Out-Null
foreach ($relative in 'Assets/ForgeActionPlayer.cs', 'Assets/ForgeRuntimePlayer.cs', 'Assets/Editor/ForgeActions.cs',
                       'Packages/manifest.json', 'ProjectSettings/ProjectVersion.txt') {
    $target = Join-Path $project $relative
    New-Item -ItemType Directory -Path (Split-Path -Parent $target) -Force | Out-Null
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot $relative) -Destination $target
}
$assets = Join-Path $project 'Assets/Actions'
New-Item -ItemType Directory -Path $assets | Out-Null
Copy-Item -LiteralPath $Glb -Destination (Join-Path $assets 'asset.glb')
Copy-Item -LiteralPath $Manifest -Destination (Join-Path $assets 'actions.json')
Write-Output $project
