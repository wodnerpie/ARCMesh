param(
    [Parameter(Mandatory = $true)][string]$Executable,
    [Parameter(Mandatory = $true)][string]$OutputRoot
)

$ErrorActionPreference = 'Stop'
$exe = (Resolve-Path -LiteralPath $Executable).Path
$root = (New-Item -ItemType Directory -Path (Join-Path $OutputRoot "soak-test-$([Guid]::NewGuid().ToString('N'))")).FullName
$baseline = Join-Path $root 'baseline'
$restarted = Join-Path $root ("run with spaces " + [char]0x00E9)
$steps = 24

function Run-Soak([string]$Directory, [string[]]$Options = @()) {
    $json = & $exe soak --run $Directory --steps $steps --checkpoint-every 2 @Options
    if ($LASTEXITCODE -ne 0) {
        throw "GPU soak did not complete (exit $LASTEXITCODE). Test output: $root"
    }
    return ($json | ConvertFrom-Json)
}

function Expect-Rejection([string[]]$Arguments, [string]$Message, [string]$Name) {
    $output = Join-Path $root "$Name.out.txt"
    $err = Join-Path $root "$Name.err.txt"
    $child = Start-Process -FilePath $exe -PassThru -NoNewWindow -Wait `
        -ArgumentList $Arguments -RedirectStandardOutput $output -RedirectStandardError $err
    if ($child.ExitCode -ne 1 -or (Get-Content -LiteralPath $err -Raw) -notmatch $Message) {
        throw "Expected rejection '$Message'; check $err and $output."
    }
}

function Get-LastWriteUtc([string]$Path) {
    try {
        return (Get-Item -LiteralPath $Path -ErrorAction Stop).LastWriteTimeUtc
    } catch {
        return $null
    }
}

function Assert-WorkerRunning($Worker) {
    if ($Worker.HasExited) {
        $message = Get-Content -LiteralPath (Join-Path $root 'interrupted.err.txt') -Raw -ErrorAction SilentlyContinue
        throw "Worker exited (code $($Worker.ExitCode)) before the restart test could interrupt it. $message"
    }
}

$expected = Run-Soak $baseline
$argsForWorker = @('soak', '--run', "`"$restarted`"", '--steps', $steps, '--checkpoint-every', 2)
$worker = Start-Process -FilePath $exe -PassThru -NoNewWindow -ArgumentList $argsForWorker `
    -RedirectStandardOutput (Join-Path $root 'interrupted.out.txt') `
    -RedirectStandardError (Join-Path $root 'interrupted.err.txt')
try {
    $slotA = Join-Path $restarted 'checkpoint-a.bin'
    $slotB = Join-Path $restarted 'checkpoint-b.bin'
    $deadline = [DateTime]::UtcNow.AddSeconds(30)
    while ($null -eq (Get-LastWriteUtc $slotB)) {
        Assert-WorkerRunning $worker
        if ([DateTime]::UtcNow -ge $deadline) {
            throw 'Timed out waiting for the second checkpoint slot.'
        }
        Start-Sleep -Milliseconds 10
    }
    # A new run starts in slot A at step 0, then fills B, then A again at step 4.
    # Poll timestamps only: opening a slot would block the worker's atomic replace.
    $bTime = Get-LastWriteUtc $slotB
    while ($null -eq ($aTime = Get-LastWriteUtc $slotA) -or $aTime -le $bTime) {
        Assert-WorkerRunning $worker
        if ([DateTime]::UtcNow -ge $deadline) {
            throw 'Timed out waiting for work in both checkpoint slots.'
        }
        Start-Sleep -Milliseconds 10
    }
    $worker.Kill()
    if (!$worker.WaitForExit(10000)) {
        throw 'Interrupted worker did not exit.'
    }
} finally {
    if (!$worker.HasExited) {
        $worker.Kill()
        $worker.WaitForExit()
    }
}

$slots = @(Get-ChildItem -LiteralPath $restarted -Filter 'checkpoint-?.bin' | ForEach-Object {
    $bytes = [IO.File]::ReadAllBytes($_.FullName)
    [pscustomobject]@{ Path = $_.FullName; Bytes = $bytes; Step = [BitConverter]::ToUInt64($bytes, 24) }
} | Sort-Object Step -Descending)
if ($slots.Count -ne 2 -or $slots[0].Step -ge $steps -or $slots[0].Step -le $slots[1].Step -or
    $slots[1].Step -lt 2) {
    throw 'Expected two distinct checkpoints from a run killed before completion.'
}

$lock = [IO.File]::Open((Join-Path $restarted 'worker.lock'), 'Open', 'ReadWrite', 'None')
try {
    Expect-Rejection ($argsForWorker + '--resume') 'Lock GPU soak run' 'concurrent-writer'
} finally {
    $lock.Dispose()
}

Expect-Rejection @('soak', '--run', "`"$restarted`"", '--steps', ($steps + 1), '--resume') `
    'protocol or target step count is incompatible' 'wrong-target'

Copy-Item -LiteralPath $slots[0].Path -Destination (Join-Path $root 'before-corruption.bin')
$slots[0].Bytes[40] = $slots[0].Bytes[40] -bxor 1
[IO.File]::WriteAllBytes($slots[0].Path, $slots[0].Bytes)
[IO.File]::WriteAllBytes(($slots[0].Path + '.tmp'), [byte[]]@(0xff))
$recovered = Run-Soak $restarted @('--resume', '--stop-after', '1')
if ($recovered.status -ne 'paused' -or $recovered.resumed_from -ne $slots[1].Step -or
    $recovered.completed_steps -ne ($slots[1].Step + 1) -or $recovered.corrupt_slots -ne 1) {
    throw 'Resume did not fall back to the previous valid checkpoint.'
}

$actual = Run-Soak $restarted @('--resume')
if ($actual.status -ne 'complete' -or $actual.resumed_from -ne $recovered.completed_steps -or
    $actual.completed_steps -ne $steps -or $actual.digest -ne $expected.digest -or
    $actual.memory.owned_bytes -ne 0 -or $expected.memory.owned_bytes -ne 0) {
    throw "Restart output did not match the uninterrupted run. Test output: $root"
}
$done = Run-Soak $restarted @('--resume')
if ($done.resumed_from -ne $steps -or $done.digest -ne $expected.digest -or $null -ne $done.memory) {
    throw 'Resuming a completed run should return the saved digest without GPU work.'
}
Expect-Rejection $argsForWorker 'requires a new run directory' 'existing-run'

$unrecoverable = Join-Path $root 'both-corrupt'
Copy-Item -LiteralPath $restarted -Destination $unrecoverable -Recurse
foreach ($slot in Get-ChildItem -LiteralPath $unrecoverable -Filter 'checkpoint-?.bin') {
    [IO.File]::WriteAllBytes($slot.FullName, [byte[]]@(0))
}
Expect-Rejection @('soak', '--run', "`"$unrecoverable`"", '--steps', $steps, '--resume') `
    'No valid GPU soak checkpoint' 'both-corrupt'

Write-Output ("Killed at checkpoint {0}; recovered at {1}; matching {2}-step digest {3}. Evidence: {4}" -f
    $slots[0].Step, $slots[1].Step, $steps, $actual.digest, $root)
