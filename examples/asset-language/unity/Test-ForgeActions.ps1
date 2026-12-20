[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Build,
    [Parameter(Mandatory)][string]$Destination,
    [Parameter(Mandatory)][string]$Editor
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath $Build).Path
$target = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Destination)
$unity = (Resolve-Path -LiteralPath $Editor).Path
if (Test-Path -LiteralPath $target) { throw 'Choose a new test directory' }

function Read-ForgeJson([string]$Path) {
    Get-Content -LiteralPath $Path -Raw | ConvertFrom-Json
}

$buildReceipt = Read-ForgeJson (Join-Path $root 'build.json')
$continuous = (Get-FileHash -LiteralPath (Join-Path $root 'asset.glb') -Algorithm SHA256).Hash
if ($buildReceipt.asset_sha256 -ne $continuous) { throw 'Continuous asset differs from its build' }
$program = Read-ForgeJson (Join-Path $root 'program.json')
$checks = @()
foreach ($label in 'actions', 'in-place') {
    $manifest = Join-Path $root "$label.json"
    $receipt = Read-ForgeJson $manifest
    $policy = if ($label -eq 'actions') { 'relative' } else { 'in_place' }
    if ($receipt.source_sha256 -ne $continuous -or $receipt.clips.Count -ne $program.phases.Count) {
        throw "$label differs from the continuous asset or program"
    }
    for ($i = 0; $i -lt $receipt.clips.Count; $i++) {
        $item = $receipt.clips[$i]
        $phase = $program.phases[$i]
        if ($item.clip -cne "$($program.asset).$($phase.id)" -or $item.action -ne $phase.action -or
            $item.target -ne $phase.target -or $item.root_policy -ne $policy -or
            [math]::Abs($item.duration_seconds - $phase.seconds / $phase.rate) -gt 0.00001) {
            throw "Unexpected $label action at index $i"
        }
    }
    $project = Join-Path $target $label
    $log = Join-Path $target "$label.log"
    & (Join-Path $PSScriptRoot 'Stage-ForgeActions.ps1') -Glb (Join-Path $root "$label.glb") -Manifest $manifest -Destination $project | Out-Null
    $arguments = @('-batchmode', '-nographics', '-quit', '-job-worker-count', '3',
        '-projectPath', ('"{0}"' -f $project), '-executeMethod', 'ForgeActions.Import', '-logFile', ('"{0}"' -f $log))
    $process = Start-Process -FilePath $unity -ArgumentList $arguments -WindowStyle Hidden -PassThru -Wait
    if ($process.ExitCode -ne 0) { throw "Unity rejected $label. See $log" }
    $reading = Read-ForgeJson (Join-Path $project 'Evidence/actions-import.json')
    if (!$reading.passed -or $reading.packageSha256 -ne $receipt.sha256 -or $reading.sourceSha256 -ne $continuous -or
        $reading.clips.Count -ne $program.phases.Count -or ($reading.clips.Count -gt 1 -and !$reading.sequence.passed)) {
        throw "Incomplete Unity playback evidence for $label"
    }
    $checks += $reading
}
$result = [ordered]@{ source_sha256 = $continuous.ToLowerInvariant(); imports = $checks; visual_approval = $false }
$result | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath (Join-Path $target 'imports.json') -Encoding utf8
Write-Output (Join-Path $target 'imports.json')
