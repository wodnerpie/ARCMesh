# CPU-only monitor fixture for Workbench regression tests.
# It never starts a probe, D3D, a GPU workload or any real worker. It writes the
# same launch-pinned receipt shape the production monitor emits, from the
# Workbench's own launch.json pins. Modes are selected with ARCMESH_STUB_MODE
# (receipt tests) or ARCMESH_PRINTSTUB_MODE (witness tests).
[CmdletBinding(DefaultParameterSetName = "Paired")]
param(
    [string] $BuildDir = "",
    [string] $RunRoot = ".",
    [string] $Workload = "PatchMatch",
    [int] $WorkerTimeoutSeconds = 300,
    [string] $ReconstructArgs = "",
    [string] $AlignArgs = "",
    [switch] $NoWorkload,
    [switch] $SelfTest
)

$ErrorActionPreference = "Stop"
$runRoot = (Resolve-Path -LiteralPath $RunRoot).Path
$mode = $env:ARCMESH_STUB_MODE
if ([string]::IsNullOrEmpty($mode)) { $mode = "success" }
$printMode = $env:ARCMESH_PRINTSTUB_MODE

$pinPath = Join-Path $runRoot "launch.json"
if (-not (Test-Path -LiteralPath $pinPath)) {
    [Console]::Error.WriteLine("stub: missing launch.json at $pinPath")
    exit 2
}
$pin = Get-Content -LiteralPath $pinPath -Raw | ConvertFrom-Json

$argText = ""
if (-not [string]::IsNullOrEmpty($ReconstructArgs)) { $argText = $ReconstructArgs }
elseif (-not [string]::IsNullOrEmpty($AlignArgs)) { $argText = $AlignArgs }
Set-Content -LiteralPath (Join-Path $runRoot "argv.txt") -Encoding UTF8 `
    -Value @("WORKLOAD=$Workload", "ARGS=$argText")

function Write-Summary($summary) {
    $summary | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $runRoot "summary.json") -Encoding UTF8
}

function New-Lane($phase, $lane, $samples, $timeouts, $errors, $coverage) {
    [pscustomobject][ordered]@{
        phase = $phase
        lane = $lane
        samples = $samples
        timeouts = $timeouts
        errors = $errors
        sufficient_coverage = ($coverage -ge 0.7)
        sampled_span_fraction = $coverage
    }
}

function Write-AlignModel {
    if ([string]::IsNullOrEmpty($env:ARCMESH_STUB_IMAGES)) { return }
    $images = @(Get-ChildItem -LiteralPath $env:ARCMESH_STUB_IMAGES -File | Sort-Object Name)
    if ($images.Count -eq 0) { return }
    $model = Join-Path $runRoot "align-gpu"
    $m = [regex]::Match($pin.worker_args, '--output\s+"([^"]+)"')
    if (-not $m.Success) {
        $m = [regex]::Match($pin.worker_args, '--output\s+(\S+)')
    }
    if ($m.Success) { $model = $m.Groups[1].Value }
    New-Item -ItemType Directory -Path $model -Force | Out-Null
    Set-Content -LiteralPath (Join-Path $model "cameras.txt") -Encoding ASCII -Value @(
        "# Camera list with one line of data per camera:",
        "# CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]",
        "1 PINHOLE 512 512 256 256 256 256"
    )
    $lines = New-Object System.Collections.Generic.List[string]
    $lines.Add("# Image list with two lines of data per image:")
    $lines.Add("# IMAGE_ID, QW QX QY QZ TX TY TZ, CAMERA_ID, NAME")
    $lines.Add("# POINTS2D[] as (X, Y, POINT3D_ID)")
    $id = 1
    foreach ($image in $images) {
        $lines.Add("$id 1 0 0 0 0 0 0 1 $($image.Name)")
        $lines.Add("")
        $id++
    }
    Set-Content -LiteralPath (Join-Path $model "images.txt") -Encoding ASCII -Value $lines
    Set-Content -LiteralPath (Join-Path $model "points3D.txt") -Encoding ASCII -Value @(
        "# 3D point list with one line of data per point:",
        "# POINT3D_ID, X Y Z, R G B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)"
    )
}

if ($printMode -eq "hang" -or $mode -eq "slow") {
    $child = Start-Process -FilePath "$env:SystemRoot\System32\ping.exe" `
        -ArgumentList @("-n", "60", "127.0.0.1") -PassThru -WindowStyle Hidden
    Set-Content -LiteralPath (Join-Path $runRoot "worker.pid") -Encoding ASCII -Value $child.Id
    Start-Sleep -Seconds 60
    exit 0
}

if ($NoWorkload) {
    # The old broken argv shape (-Workload Reconstruct -NoWorkload without args)
    # must fail through the real -File transport, exactly like the production guard.
    if ($Workload -ne "PatchMatch" -and [string]::IsNullOrEmpty($ReconstructArgs) -and
        [string]::IsNullOrEmpty($AlignArgs)) {
        [Console]::Error.WriteLine("stub: -Workload $Workload with -NoWorkload requires workload args")
        exit 2
    }
    if ($printMode -eq "timeout") {
        Start-Sleep -Seconds 2
        exit 1
    }
    $idleUiTimeout = 0
    if ($printMode -eq "idle-fault") { $idleUiTimeout = 1 }
    $stats = @(
        New-Lane "idle" "ui" 12 $idleUiTimeout 0 0.95
        New-Lane "idle" "graphics" 12 0 0 0.95
        New-Lane "recovery" "ui" 12 0 0 0.95
        New-Lane "recovery" "graphics" 12 0 0 0.95
    )
    Write-Summary ([ordered]@{
        sampler_exit_code = 0
        sampler_timed_out = $false
        sampler_sha256 = $pin.sampler_sha256
        worker = $null
        stats = $stats
    })
    exit 0
}

$worker = [ordered]@{
    exit_code = 0
    timed_out = $false
    sha256 = $pin.worker_sha256
    workload = $pin.workload
    arguments = $pin.worker_args
    stop_reason = $null
    timeout_seconds = [int]$pin.worker_timeout_seconds
}
$stats = @(
    New-Lane "load" "ui" 12 0 0 0.95
    New-Lane "load" "graphics" 12 0 0 0.95
)

switch ($mode) {
    "success" {
        if ($pin.workload -eq "Align") { Write-AlignModel }
    }
    "ui-fail" {
        $stats[0].timeouts = 1
        $stats[0].sufficient_coverage = $false
    }
    "graphics-fail" {
        $stats[1].timeouts = 1
        $stats[1].sufficient_coverage = $false
    }
    "coverage-loss" {
        $stats[0].sufficient_coverage = $false
        $stats[0].sampled_span_fraction = 0.40
    }
    "malformed" {
        Set-Content -LiteralPath (Join-Path $runRoot "summary.json") -Encoding UTF8 -Value "{not-json"
        exit 0
    }
    "nosummary" {
        exit 0
    }
    "badhash" {
        $worker.sha256 = ("0" * 64)
    }
    "nofields" {
        $worker.Remove("arguments")
        $worker.Remove("timeout_seconds")
    }
    "badexit" {
        # summary is healthy; the launcher exit must still fail the receipt
        Write-Summary ([ordered]@{
            sampler_exit_code = 0
            sampler_timed_out = $false
            sampler_sha256 = $pin.sampler_sha256
            worker = $worker
            stats = $stats
        })
        exit 1
    }
    "truncated" {
        Set-Content -LiteralPath (Join-Path $runRoot "summary.json") -Encoding UTF8 `
            -Value '{"sampler_exit_code":0,'
        exit 0
    }
    "wrongargs" {
        $worker.arguments = "wrong args"
    }
    "fracsamples" {
        $stats[0].samples = 1.5
    }
    "nosamples" {
        $stats[0].PSObject.Properties.Remove("samples")
    }
    "strsamples" {
        $stats[0].samples = "many"
    }
    "zerosamples" {
        $stats[0].samples = 0
    }
    "wrongtimeout" {
        $worker.timeout_seconds = [int]$pin.worker_timeout_seconds + 1
    }
    default {
        [Console]::Error.WriteLine("stub: unknown mode $mode")
        exit 3
    }
}

Write-Summary ([ordered]@{
    sampler_exit_code = 0
    sampler_timed_out = $false
    sampler_sha256 = $pin.sampler_sha256
    worker = $worker
    stats = $stats
})
exit 0
