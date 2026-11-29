# Run from a Windows shell with the oneAPI environment loaded.
[CmdletBinding(DefaultParameterSetName = "Paired")]
param(
    [string] $BuildDir = "build\windows-relwithdebinfo",
    [string] $RunRoot = "runs",
    [ValidateSet("PatchMatch", "Sweep")]
    [string] $Workload = "PatchMatch",
    [Parameter(ParameterSetName = "Paired")]
    [switch] $HighResOnly,
    [ValidateRange(1, 90)]
    [int] $WorkerTimeoutSeconds = 60,
    [Parameter(ParameterSetName = "Idle")]
    [switch] $NoWorkload,
    [Parameter(ParameterSetName = "Control")]
    [switch] $SelfTest
)

$ErrorActionPreference = "Stop"

function Get-Sha256($Path) {
    $stream = [IO.File]::OpenRead((Resolve-Path -LiteralPath $Path).Path)
    $algorithm = [Security.Cryptography.SHA256]::Create()
    try {
        [BitConverter]::ToString($algorithm.ComputeHash($stream)).Replace("-", "").ToLowerInvariant()
    } finally {
        $algorithm.Dispose()
        $stream.Dispose()
    }
}

function Start-LoggedProcess($Executable, $Arguments, $Log, $NormalPriority) {
    $info = [Diagnostics.ProcessStartInfo]::new()
    $info.FileName = (Resolve-Path -LiteralPath $Executable).Path
    $info.Arguments = $Arguments
    $info.WorkingDirectory = (Get-Location).Path
    $info.UseShellExecute = $false
    $info.CreateNoWindow = $true
    $info.RedirectStandardInput = $true
    $info.RedirectStandardOutput = $true
    $info.RedirectStandardError = $true

    $job = [pscustomobject]@{
        Process = [Diagnostics.Process]::new()
        Output = $null
        ErrorLog = $null
        Copies = @()
        Started = $false
        Launch = 0L
        Begin = 0L
    }
    try {
        $job.Output = [IO.File]::Open($Log, "CreateNew", "Write", "Read")
        $job.ErrorLog = [IO.File]::Open("$Log.stderr.txt", "CreateNew", "Write", "Read")
        $job.Process.StartInfo = $info
        $job.Launch = [Diagnostics.Stopwatch]::GetTimestamp()
        $job.Started = $job.Process.Start()
        if (-not $job.Started) { throw "failed to start $Executable" }
        $job.Begin = [Diagnostics.Stopwatch]::GetTimestamp()
        $job.Copies = @(
            $job.Process.StandardOutput.BaseStream.CopyToAsync($job.Output)
            $job.Process.StandardError.BaseStream.CopyToAsync($job.ErrorLog)
        )
        if ($NormalPriority -and -not $job.Process.HasExited) {
            $job.Process.PriorityClass = [Diagnostics.ProcessPriorityClass]::Normal
        }
        return $job
    } catch {
        Close-LoggedProcess $job
        throw
    }
}

function Close-LoggedProcess($Job) {
    if ($null -eq $Job) { return }
    try {
        if ($Job.Started) {
            if (-not $Job.Process.HasExited) {
                try {
                    $Job.Process.Kill()
                } catch [InvalidOperationException] {
                    if (-not $Job.Process.HasExited) { throw }
                }
                if (-not $Job.Process.WaitForExit(3000)) {
                    throw "could not confirm exit of the started process ($($Job.Process.Id))"
                }
            }
            if (-not [Threading.Tasks.Task]::WaitAll([Threading.Tasks.Task[]] $Job.Copies, 3000)) {
                throw "timed out draining logs from the started process ($($Job.Process.Id))"
            }
        }
    } finally {
        $Job.Process.Dispose()
        if ($null -ne $Job.Output) { $Job.Output.Dispose() }
        if ($null -ne $Job.ErrorLog) { $Job.ErrorLog.Dispose() }
    }
}

function New-Phase($Name, $Begin) {
    [pscustomobject]@{ name = $Name; begin_qpc = $Begin; end_qpc = [Diagnostics.Stopwatch]::GetTimestamp() }
}

function Measure-Lane($Samples, $Phase, $Lane, $MillisecondsPerTick) {
    # Attribute a long sample to the phase that issued it, even if it finished in the next one.
    $rows = @($Samples | Where-Object {
        $_.lane -eq $Lane -and [long] $_.begin_qpc -ge $Phase.begin_qpc -and
        [long] $_.begin_qpc -lt $Phase.end_qpc
    } | Sort-Object { [long] $_.begin_qpc })
    $elapsed = @($rows | Where-Object status -eq "ok" | ForEach-Object {
        ([long] $_.end_qpc - [long] $_.begin_qpc) * $MillisecondsPerTick
    })
    $wake = @($rows | ForEach-Object {
        ([long] $_.begin_qpc - [long] $_.scheduled_qpc) * $MillisecondsPerTick
    })
    $timeouts = @($rows | Where-Object status -eq "timeout").Count
    $errors = $rows.Count - $elapsed.Count - $timeouts
    $phaseTicks = $Phase.end_qpc - $Phase.begin_qpc
    $coverage = if ($rows.Count -ge 2 -and $phaseTicks -gt 0) {
        ([long] $rows[-1].begin_qpc - [long] $rows[0].begin_qpc) /
            $phaseTicks
    } else { 0.0 }
    # The 100 ms sampler may miss slots under contention, but a tiny sample set
    # spread over a long interval is not evidence of normal progress.
    $minimumSamples = [Math]::Max(3, [Math]::Floor($phaseTicks * $MillisecondsPerTick / 200.0))
    $worst = ($elapsed | Measure-Object -Maximum).Maximum
    [pscustomobject]@{
        phase = $Phase.name
        lane = $Lane
        samples = $rows.Count
        max_completed_ms = $worst
        count_ge_50ms = @($elapsed | Where-Object { $_ -ge 50 }).Count
        count_ge_200ms = @($elapsed | Where-Object { $_ -ge 200 }).Count
        timeouts = $timeouts
        errors = $errors
        max_wake_delay_ms = ($wake | Measure-Object -Maximum).Maximum
        sampled_span_fraction = $coverage
        sufficient_coverage = $rows.Count -ge $minimumSamples -and $coverage -ge 0.7 -and $errors -eq 0
    }
}

$probe = $null
$worker = $null
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    if (-not [Diagnostics.Stopwatch]::IsHighResolution) { throw "QPC clock unavailable" }
    if ($HighResOnly -and $Workload -ne "Sweep") {
        throw "-HighResOnly applies to the Sweep workload"
    }
    $probeExe = Join-Path $BuildDir "arcmesh_desktop_probe.exe"
    $workerExe = Join-Path $BuildDir "arcmesh_gpu_$($Workload.ToLowerInvariant())_tests.exe"
    $samplerHash = Get-Sha256 $probeExe
    $workerHash = $null
    if (-not ($NoWorkload -or $SelfTest)) { $workerHash = Get-Sha256 $workerExe }

    $name = "desktop-probe-" + [DateTime]::UtcNow.ToString("yyyyMMddTHHmmssZ") + "-" +
        [Guid]::NewGuid().ToString("N").Substring(0, 8)
    $out = (New-Item -ItemType Directory -Path (Join-Path $RunRoot $name)).FullName
    $samplesPath = Join-Path $out "samples.csv"
    Write-Host "Artifacts: $out"
    $arguments = if ($SelfTest) { "--self-test" } else { "" }
    $probe = Start-LoggedProcess $probeExe $arguments $samplesPath $false
    $phases = @()
    $workerStatus = $null

    if ($SelfTest) {
        $probeFinished = $probe.Process.WaitForExit(5000)
        $phases += New-Phase "control" $probe.Launch
    } else {
        Start-Sleep -Milliseconds 1500
        if ($probe.Process.HasExited) { throw "sampler exited during warm-up; see $out" }

        $idleBegin = [Diagnostics.Stopwatch]::GetTimestamp()
        Start-Sleep -Seconds 5
        $phases += New-Phase "idle" $idleBegin

        if (-not $NoWorkload) {
            $workerArguments = if ($HighResOnly) { "--high-res-only" } else { "" }
            $worker = Start-LoggedProcess $workerExe $workerArguments (Join-Path $out "workload.log") $true
            $elapsedTicks = [Diagnostics.Stopwatch]::GetTimestamp() - $worker.Launch
            $remainingMs = [Math]::Max(0, $WorkerTimeoutSeconds * 1000 -
                [Math]::Ceiling($elapsedTicks * 1000.0 / [Diagnostics.Stopwatch]::Frequency))
            $finishedInTime = $worker.Process.WaitForExit([int] $remainingMs)
            if (-not $finishedInTime -and -not $worker.Process.HasExited) {
                try {
                    $worker.Process.Kill()
                } catch [InvalidOperationException] {
                    if (-not $worker.Process.HasExited) { throw }
                }
                if (-not $worker.Process.WaitForExit(3000)) { throw "could not stop $Workload" }
            }
            $phases += New-Phase "load" $worker.Begin
            $workerStatus = [pscustomobject]@{
                workload = $Workload
                arguments = $workerArguments
                pid = $worker.Process.Id
                exit_code = $worker.Process.ExitCode
                timed_out = -not $finishedInTime
                timeout_seconds = $WorkerTimeoutSeconds
                sha256 = $workerHash
            }
        }

        $recoveryBegin = [Diagnostics.Stopwatch]::GetTimestamp()
        Start-Sleep -Seconds 2
        $phases += New-Phase "recovery" $recoveryBegin
        $probe.Process.StandardInput.Close()
        $probeFinished = $probe.Process.WaitForExit(4000)
    }

    $probeExit = $null
    if ($probeFinished) { $probeExit = $probe.Process.ExitCode }
    Close-LoggedProcess $probe
    $probe = $null
    $samples = @(Import-Csv -LiteralPath $samplesPath)
    $scale = 1000.0 / [Diagnostics.Stopwatch]::Frequency
    if ($SelfTest) {
        $lanes = @("control")
    } else {
        $lanes = @("ui", "graphics")
    }
    $stats = @(foreach ($phase in $phases) {
        foreach ($lane in $lanes) { Measure-Lane $samples $phase $lane $scale }
    })
    $controlDetected = $null
    if ($SelfTest) {
        $controlDetected = $stats[0].timeouts -gt 0 -or $stats[0].count_ge_200ms -gt 0
    }
    [pscustomobject]@{
        qpc_frequency_hz = [Diagnostics.Stopwatch]::Frequency
        sampler_sha256 = $samplerHash
        sampler_exit_code = $probeExit
        sampler_timed_out = -not $probeFinished
        control_detected = $controlDetected
        worker = $workerStatus
        phases = $phases
        stats = $stats
    } | ConvertTo-Json -Depth 5 | Set-Content -Encoding UTF8 -LiteralPath (Join-Path $out "summary.json")
    if ($SelfTest) {
        Write-Host "Positive control detected: $controlDetected (timeouts: $($stats[0].timeouts))"
    } else {
        $stats | Format-Table phase, lane, samples, max_completed_ms, count_ge_50ms, count_ge_200ms, timeouts, errors, sufficient_coverage
    }

    if (-not $probeFinished -or $probeExit -ne 0) { throw "sampler failed or timed out; see $out" }
    if ($SelfTest -and -not $controlDetected) { throw "positive control was not detected; see $out" }
    if ($null -ne $workerStatus -and ($workerStatus.timed_out -or $workerStatus.exit_code -ne 0)) {
        throw "$Workload failed or timed out; see $out"
    }
} finally {
    try { Close-LoggedProcess $worker } finally {
        try { Close-LoggedProcess $probe } finally { Pop-Location }
    }
}
