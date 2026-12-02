function Initialize-Install {
  param([string]$RepositoryRoot, [string]$ProductName)
  $script:InstallProduct = $ProductName
  $script:InstallState = Join-Path $RepositoryRoot ".setup"
  $script:InstallLog = Join-Path $script:InstallState "install.log"
  $script:InstallLock = $null
  New-Item -ItemType Directory -Force -Path $script:InstallState | Out-Null
  if ((Test-Path -LiteralPath $script:InstallLog) -and (Get-Item -LiteralPath $script:InstallLog).Length -gt 1MB) {
    Move-Item -LiteralPath $script:InstallLog -Destination "$script:InstallLog.1" -Force
  }
  Add-InstallLog "start pid=$PID platform=$([Environment]::OSVersion.Platform)"
}

function Add-InstallLog {
  param([string]$Message)
  if (-not $script:InstallLog) { return }
  $stamp = [DateTimeOffset]::Now.ToString("o")
  Add-Content -LiteralPath $script:InstallLog -Value "$stamp $Message" -Encoding UTF8
}

function Enter-InstallLock {
  param([int]$TimeoutSeconds = 60)
  if ($script:InstallLock) { return }
  $path = Join-Path $script:InstallState "install.lock"
  $deadline = [DateTime]::UtcNow.AddSeconds($TimeoutSeconds)
  while ([DateTime]::UtcNow -lt $deadline) {
    try {
      $stream = [IO.File]::Open($path, [IO.FileMode]::OpenOrCreate, [IO.FileAccess]::ReadWrite, [IO.FileShare]::None)
    } catch [IO.IOException] {
      Start-Sleep -Milliseconds 250
      continue
    }
    try {
      $stream.SetLength(0)
      $bytes = [Text.Encoding]::UTF8.GetBytes("pid=$PID`nstarted=$([DateTimeOffset]::Now.ToString('o'))`n")
      $stream.Write($bytes, 0, $bytes.Length)
      $stream.Flush()
      Add-InstallLog "lock acquired"
      $script:InstallLock = $stream
      return
    } catch {
      $stream.Dispose()
      throw
    }
  }
  throw "Another $script:InstallProduct installation is still running. Wait for it to finish, then retry. Lock: $path"
}

function Exit-InstallLock {
  if (-not $script:InstallLock) { return }
  $script:InstallLock.Dispose()
  $script:InstallLock = $null
  Remove-Item -LiteralPath (Join-Path $script:InstallState "install.lock") -Force -ErrorAction SilentlyContinue
  Add-InstallLog "lock released"
}

function Write-InstallFailure {
  param($ErrorRecord)
  $message = if ($ErrorRecord.Exception) { $ErrorRecord.Exception.Message } else { [string]$ErrorRecord }
  Add-InstallLog "failure: $message"
  Write-Host ""
  Write-Host "$script:InstallProduct setup failed: $message" -ForegroundColor Red
  Write-Host "Read the full setup log: $script:InstallLog" -ForegroundColor Yellow
}

function Test-InstallTransientError {
  param($ErrorRecord)
  $message = if ($ErrorRecord.Exception) { $ErrorRecord.Exception.ToString() } else { [string]$ErrorRecord }
  if ($message -match '(?i)checksum|hash mismatch|access denied|permission|unauthorized|forbidden|not found|404|unsupported|invalid argument|license') { return $false }
  return $message -match '(?i)timed? out|temporar|connection|name resolution|network|reset by peer|429|408|500|502|503|504|service unavailable|gateway'
}

function Invoke-InstallRetry {
  param([string]$Label, [scriptblock]$Operation, [int]$Attempts = 3)
  for ($attempt = 1; $attempt -le $Attempts; $attempt++) {
    try {
      & $Operation
      return
    } catch {
      if ($attempt -ge $Attempts -or -not (Test-InstallTransientError $_)) { throw }
      $delay = [Math]::Min(4, [Math]::Pow(2, $attempt - 1))
      Add-InstallLog "$Label transient failure attempt=$attempt retry_in=${delay}s"
      Start-Sleep -Seconds $delay
    }
  }
}

# Runs a native command and returns its exit code and its stdout/stderr as plain text lines.
# Windows PowerShell 5.1, which run.bat starts, raises a terminating error for the first stderr
# line of a redirected native command while $ErrorActionPreference is "Stop", and uv and npm print
# ordinary progress there ("Using CPython 3.12"). The preference is relaxed for this call only;
# callers check ExitCode.
function Invoke-InstallNative {
  param([string]$FilePath, [string[]]$Arguments = @())
  $previous = $ErrorActionPreference
  $ErrorActionPreference = "Continue"
  try {
    $lines = @(& $FilePath @Arguments 2>&1 | ForEach-Object { [string]$_ })
    $exitCode = $LASTEXITCODE
  } finally {
    $ErrorActionPreference = $previous
  }
  return [pscustomobject]@{ ExitCode = $exitCode; Output = $lines }
}

# An interrupted first setup can leave a .venv folder without a Python inside it, and uv refuses to
# reuse or replace such a folder ("not a valid Python environment"), so every retry fails the same way.
# Only a folder with no Python executable is removed; a working environment is never touched.
function Remove-IncompleteVenv {
  param([string]$RepositoryRoot)
  $venv = Join-Path $RepositoryRoot ".venv"
  if (-not (Test-Path -LiteralPath $venv)) { return }
  if (Test-Path -LiteralPath (Join-Path $venv "Scripts\python.exe")) { return }
  Add-InstallLog "removing incomplete .venv left by an interrupted setup"
  Remove-Item -LiteralPath $venv -Recurse -Force
}

function Invoke-NativeQuiet {
  # Runs a native command for its exit code ($LASTEXITCODE) and stdout lines, dropping
  # stderr. Use it for probes such as "docker info": under Windows PowerShell 5.1 with
  # $ErrorActionPreference = "Stop", redirecting a native command's stderr (2>$null,
  # *>$null) turns any stderr line into a terminating error.
  param([string]$FilePath, [string[]]$Arguments = @())
  $previous = $ErrorActionPreference
  $ErrorActionPreference = "Continue"
  try {
    return @(& $FilePath @Arguments 2>$null | ForEach-Object { [string]$_ })
  } finally {
    $ErrorActionPreference = $previous
  }
}

function Save-InstallDownload {
  param([string]$Url, [string]$Destination, [string]$Label = "download")
  $parent = Split-Path -Parent $Destination
  if ($parent) { New-Item -ItemType Directory -Force -Path $parent | Out-Null }
  # curl first: it resumes a partial file (kept between attempts and runs) and Invoke-WebRequest is very slow for
  # multi-gigabyte files on Windows PowerShell 5.1.
  $partial = "$Destination.partial"
  $curl = [bool](Get-Command curl.exe -ErrorAction SilentlyContinue)
  $attempts = 5
  $lastError = $null
  for ($attempt = 1; $attempt -le $attempts; $attempt++) {
    try {
      if ($curl) {
        $options = @('--fail', '--location', '--connect-timeout', '30', '--speed-limit', '1024', '--speed-time', '120')
        # A progress bar when a person is watching; quiet in logs and pipes.
        if ([Console]::IsErrorRedirected) { $options += @('--silent', '--show-error') } else { $options += '--progress-bar' }
        # HTTP/2 stream errors (exit 92) are retried over HTTP/1.1.
        if ($attempt -gt 1) { $options += '--http1.1' }
        if ((Test-Path -LiteralPath $partial) -and (Get-Item -LiteralPath $partial).Length -gt 0) { $options += @('--continue-at', '-') }
        $http = & curl.exe @options --output $partial --write-out '%{http_code}' $Url
        $code = $LASTEXITCODE
        if ($code -eq 22 -and "$http" -match '^4' -and "$http" -notmatch '^(408|416|429)$') {
          Remove-Item -LiteralPath $partial -Force -ErrorAction SilentlyContinue
          throw "$Label failed: the server refused the request (HTTP $http)"
        }
        # 416: the partial does not match what the server has now; 33: it cannot resume. Both start over.
        if ("$http" -eq '416' -or $code -eq 33) { Remove-Item -LiteralPath $partial -Force -ErrorAction SilentlyContinue }
        # "network" marks it transient, so it is retried rather than ending the install.
        if ($code -ne 0) { throw "network error: curl download interrupted with exit $code" }
      } else {
        $ProgressPreference = 'SilentlyContinue'
        Invoke-WebRequest -UseBasicParsing -Uri $Url -OutFile $partial
      }
      if (-not (Test-Path -LiteralPath $partial) -or (Get-Item -LiteralPath $partial).Length -eq 0) { throw "network error: $Label returned an empty file" }
      Move-Item -LiteralPath $partial -Destination $Destination -Force
      Add-InstallLog "$Label completed"
      return
    } catch {
      $lastError = $_
      if (-not $curl) { Remove-Item -LiteralPath $partial -Force -ErrorAction SilentlyContinue }
      if (-not (Test-InstallTransientError $_)) { throw }
      if ($attempt -lt $attempts) { Write-Warning "$Label interrupted (attempt $attempt of $attempts); resuming..."; Start-Sleep -Seconds ($attempt * 2) }
    }
  }
  throw "$Label failed after $attempts attempts; run the same command again to resume it: $($lastError.Exception.Message)"
}

function Assert-InstallFreeSpace {
  param([string]$Path, [double]$RequiredGB)
  $full = [IO.Path]::GetFullPath($Path)
  $root = [IO.Path]::GetPathRoot($full)
  $drive = [IO.DriveInfo]::new($root)
  $available = $drive.AvailableFreeSpace / 1GB
  if ($available -lt $RequiredGB) { throw "Insufficient disk space for $script:InstallProduct. Required: ${RequiredGB} GB. Available: $([Math]::Round($available, 1)) GB on $root" }
  Add-InstallLog "disk available_gb=$([Math]::Round($available, 1)) required_gb=$RequiredGB"
}

function Complete-Install {
  Add-InstallLog "bootstrap complete"
  Exit-InstallLock
}
