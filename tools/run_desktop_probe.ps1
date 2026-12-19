# Run from a Windows shell with the oneAPI environment loaded.
[CmdletBinding(DefaultParameterSetName = "Paired")]
param(
    [string] $BuildDir = "build\windows-relwithdebinfo",
    [string] $RunRoot = "runs",
    [ValidateSet("PatchMatch", "Sweep", "Reconstruct", "Align", "Matching")]
    [string] $Workload = "PatchMatch",
    [Parameter(ParameterSetName = "Paired")]
    [switch] $HighResOnly,
    [ValidateRange(1, 1800)]
    [int] $WorkerTimeoutSeconds = 60,
    # Reconstruct workload only: the full argument string for `arcmesh.exe reconstruct ...`
    # (bounded by --budget-seconds/--budget-memory-mib in the arguments themselves).
    [string] $ReconstructArgs = "",
    # Align workload only: the full argument string for `arcmesh.exe align ...`.
    [string] $AlignArgs = "",
    [Parameter(ParameterSetName = "Idle")]
    [switch] $NoWorkload,
    [Parameter(ParameterSetName = "Control")]
    [switch] $SelfTest,
    # Deterministic check of the per-lane health/stop logic on synthetic rows:
    # no probe, no worker, no desktop stall.
    [Parameter(ParameterSetName = "Health")]
    [switch] $HealthSelfTest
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
        # Health checks tail the sampler's stdout while it is running. Disable
        # managed write buffering so a flushed sample can be read before exit.
        $job.Output = [IO.FileStream]::new(
            $Log, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::Read, 1)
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

# Reads the sampler's CSV, tolerating a header or a trailing row that is mid-write:
# returns $null while the file cannot be parsed yet, the rows otherwise.
function Read-ProbeSamples($Path) {
    try {
        $rows = @(Import-Csv -LiteralPath $Path)
        if ($rows.Count -gt 0 -and [string]::IsNullOrEmpty($rows[0].lane)) { return $null }
        return $rows
    } catch {
        return $null
    }
}

# Per-lane health. Each required lane is tracked independently, so one lane dying,
# going stale, erroring or never starting stops the owned worker even while the
# other lane keeps sampling. $LaneState is a hashtable lane -> state object and is
# updated in place; returns the stop reason or $null.
function Update-LaneHealth($LaneState, $Lanes, $Rows, $Now, $WorkerBegin, $StaleSeconds, $Frequency, $GraceSeconds) {
    foreach ($row in $Rows) {
        $lane = [string] $row.lane
        if ($Lanes -notcontains $lane) { continue }
        $begin = 0L
        if (-not [long]::TryParse([string] $row.begin_qpc, [ref] $begin)) { continue }
        $status = [string] $row.status
        if ([string]::IsNullOrEmpty($status)) { continue } # partial trailing row mid-write
        if ($begin -lt $WorkerBegin) { continue }
        $state = $LaneState[$lane]
        $state.seen = $true
        if ($begin -gt $state.last_begin) { $state.last_begin = $begin }
        if ($status -eq "timeout") { $state.timeouts += 1 }
        elseif ($status -ne "ok") { $state.errors += 1 }
    }
    foreach ($lane in $Lanes) {
        $state = $LaneState[$lane]
        if ($state.timeouts -gt 0) { return "lane_timeout:$lane" }
        if ($state.errors -gt 0) { return "lane_error:$lane" }
        if (-not $state.seen) {
            # A lane that has not sampled yet is only a failure once the worker has
            # been running past the grace window; before that the CSV may simply hold
            # no worker-lifetime row yet.
            if (($Now - $WorkerBegin) -gt [long]($GraceSeconds * $Frequency)) {
                return "lane_never_started:$lane"
            }
            continue
        }
        if (($Now - $state.last_begin) -gt [long]($StaleSeconds * $Frequency)) {
            return "lane_coverage_lost:$lane"
        }
    }
    return $null
}

function Invoke-HealthSelfTest {
    $frequency = [Diagnostics.Stopwatch]::Frequency
    $lanes = @("ui", "graphics")
    $workerBegin = 1000L
    $newState = {
        $h = @{}
        foreach ($lane in $lanes) {
            $h[$lane] = [pscustomobject]@{ seen = $false; last_begin = 0L; timeouts = 0; errors = 0 }
        }
        return $h
    }
    $row = { param($lane, $begin, $status) [pscustomobject]@{ lane = $lane; begin_qpc = "$begin"; status = $status } }
    $cases = @(
        @{ name = "both lanes healthy"; now = 1000L + 2L * $frequency; expect = $null
           rows = @(& $row "ui" 1000 "ok"; & $row "graphics" 1000 "ok") },
        @{ name = "graphics lane stale while ui fresh"; now = 1000L + 12L * $frequency; expect = "lane_coverage_lost:graphics"
           rows = @(& $row "ui" 1000 "ok"; & $row "graphics" 1000 "ok"; & $row "ui" (1000L + 10L * $frequency) "ok") },
        @{ name = "ui never started, past grace"; now = 1000L + 12L * $frequency; expect = "lane_never_started:ui"
           rows = @(& $row "graphics" 1000 "ok"; & $row "graphics" (1000L + 10L * $frequency) "ok") },
        @{ name = "ui never started, within grace"; now = 1000L + 2L * $frequency; expect = $null
           rows = @(& $row "graphics" 1000 "ok") },
        @{ name = "empty parsed file within grace"; now = 1000L + 2L * $frequency; expect = $null
           rows = @() },
        @{ name = "ui timeout row"; now = 1000L + 2L * $frequency; expect = "lane_timeout:ui"
           rows = @(& $row "ui" 1000 "timeout"; & $row "graphics" 1000 "ok") },
        @{ name = "ui error row"; now = 1000L + 2L * $frequency; expect = "lane_error:ui"
           rows = @(& $row "ui" 1000 "error"; & $row "graphics" 1000 "ok") },
        @{ name = "malformed rows tolerated"; now = 2000L + 2L * $frequency; expect = $null
           rows = @(& $row "ui" "not-a-number" "ok"; & $row "graphics" 1000 "ok"
                    [pscustomobject]@{ lane = "ui"; begin_qpc = "2000"; status = "ok" }) },
        @{ name = "partial trailing row with empty status tolerated"; now = 2000L + 2L * $frequency; expect = $null
           rows = @(& $row "ui" 1000 "ok"; & $row "graphics" 1000 "ok"
                    [pscustomobject]@{ lane = "ui"; begin_qpc = "2000"; status = "" }) }
    )
    $failed = 0
    foreach ($case in $cases) {
        $state = & $newState
        $got = Update-LaneHealth $state $lanes @($case.rows) $case.now $workerBegin 5 $frequency 10
        $ok = ($got -eq $case.expect)
        $gotText = if ($null -eq $got) { "<null>" } else { $got }
        $expectText = if ($null -eq $case.expect) { "<null>" } else { $case.expect }
        Write-Host ("health case '{0}': got {1}, expected {2} -> {3}" -f $case.name, $gotText, $expectText, $(if ($ok) { "PASS" } else { "FAIL" }))
        if (-not $ok) { $failed += 1 }
    }
    if ($failed -gt 0) { throw "$failed health self-test case(s) failed" }
    Write-Host "health self-test: all cases passed"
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

if ($HealthSelfTest) {
    Invoke-HealthSelfTest
    return
}

$probe = $null
$worker = $null
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    if (-not [Diagnostics.Stopwatch]::IsHighResolution) { throw "QPC clock unavailable" }
    if ($HighResOnly -and $Workload -ne "Sweep") {
        throw "-HighResOnly applies to the Sweep workload"
    }
    if ($Workload -eq "Reconstruct" -and [string]::IsNullOrWhiteSpace($ReconstructArgs)) {
        throw "-ReconstructArgs is required for the Reconstruct workload"
    }
    if ($Workload -eq "Align" -and -not ($NoWorkload -or $SelfTest) -and
        [string]::IsNullOrWhiteSpace($AlignArgs)) {
        throw "-AlignArgs is required for the Align workload"
    }
    $probeExe = Join-Path $BuildDir "arcmesh_desktop_probe.exe"
    # Reconstruct runs the real CLI as the owned worker; the other workloads keep their
    # test executables.
    $workerExe = if ($Workload -eq "Reconstruct" -or $Workload -eq "Align") {
        Join-Path $BuildDir "arcmesh.exe"
    } else {
        Join-Path $BuildDir "arcmesh_gpu_$($Workload.ToLowerInvariant())_tests.exe"
    }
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
            $workerArguments = if ($HighResOnly) { "--high-res-only" }
                elseif ($Workload -eq "Reconstruct") { $ReconstructArgs }
                elseif ($Workload -eq "Align") { $AlignArgs }
                else { "" }
            $worker = Start-LoggedProcess $workerExe $workerArguments (Join-Path $out "workload.log") $true
            # The owned worker is stopped when the worker timeout fires, when either probe
            # lane records a timeout, when either lane stops sampling (lost coverage), or
            # when the sampler itself dies; a stopped worker is recorded, never left running.
            $frequency = [Diagnostics.Stopwatch]::Frequency
            $deadline = $worker.Launch + [long]($WorkerTimeoutSeconds * $frequency)
            $stopReason = $null
            $finishedInTime = $false
            # Per-lane state: ui and graphics are judged independently, so one lane
            # stopping while the other continues still stops the owned worker.
            $requiredLanes = @("ui", "graphics")
            $laneState = @{}
            foreach ($lane in $requiredLanes) {
                $laneState[$lane] = [pscustomobject]@{ seen = $false; last_begin = 0L; timeouts = 0; errors = 0 }
            }
            $parseFails = 0
            while ($true) {
                if ($worker.Process.HasExited) { $finishedInTime = $true; break }
                $now = [Diagnostics.Stopwatch]::GetTimestamp()
                if ($now -ge $deadline) { break }
                if ($probe.Process.HasExited) { $stopReason = "sampler_lost"; break }
                if (Test-Path -LiteralPath $samplesPath) {
                    $rows = Read-ProbeSamples $samplesPath
                    if ($null -eq $rows) {
                        # The sampler may be mid-write on the header or a trailing row;
                        # a file that stays unreadable is itself lost coverage.
                        $parseFails += 1
                        if ($parseFails -ge 5) { $stopReason = "samples_unreadable"; break }
                    } else {
                        $parseFails = 0
                        $stopReason = Update-LaneHealth $laneState $requiredLanes $rows $now `
                            $worker.Begin 5 $frequency 10
                        if ($null -ne $stopReason) { break }
                    }
                }
                Start-Sleep -Milliseconds 2000
            }
            if (-not $worker.Process.HasExited) {
                try {
                    $worker.Process.Kill()
                } catch [InvalidOperationException] {
                    if (-not $worker.Process.HasExited) { throw }
                }
                if (-not $worker.Process.WaitForExit(3000)) { throw "could not stop $Workload" }
            }
            if ($null -eq $stopReason -and -not $finishedInTime) { $stopReason = "worker_timeout" }
            $phases += New-Phase "load" $worker.Begin
            $workerStatus = [pscustomobject]@{
                workload = $Workload
                arguments = $workerArguments
                pid = $worker.Process.Id
                exit_code = $worker.Process.ExitCode
                timed_out = -not $finishedInTime
                stop_reason = $stopReason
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
    if (-not $SelfTest -and -not $NoWorkload) {
        # Acceptance: every required lane must have stayed covered and healthy for the
        # whole worker lifetime. Measure-Lane attributes a sample to the phase that
        # issued it, so a timeout that finishes around worker exit is still counted.
        foreach ($lane in @("ui", "graphics")) {
            $laneStats = @($stats | Where-Object { $_.phase -eq "load" -and $_.lane -eq $lane })
            if ($laneStats.Count -eq 0) {
                throw "lane '$lane' produced no load-phase samples; the workload was not covered; see $out"
            }
            $laneStat = $laneStats[0]
            if (-not $laneStat.sufficient_coverage -or $laneStat.timeouts -gt 0 -or $laneStat.errors -gt 0) {
                throw "lane '$lane' did not stay healthy during the workload (timeouts=$($laneStat.timeouts), errors=$($laneStat.errors), sampled_span_fraction=$($laneStat.sampled_span_fraction)); see $out"
            }
        }
    }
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
