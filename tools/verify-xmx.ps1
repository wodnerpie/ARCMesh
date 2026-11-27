param(
    [string]$Executable = "$PSScriptRoot\..\build\windows-relwithdebinfo\arcmesh.exe",
    [string]$OutputDirectory = "$PSScriptRoot\..\build\xmx-$([Guid]::NewGuid().ToString('N'))"
)

$ErrorActionPreference = 'Stop'
$exe = (Resolve-Path -LiteralPath $Executable).Path
$ocloc = (Get-Command ocloc.exe -CommandType Application).Source
if (Test-Path -LiteralPath $OutputDirectory) {
    throw 'Choose a new output directory so the JIT cache belongs to this run.'
}
$run = New-Item -ItemType Directory -Path $OutputDirectory
$cache = Join-Path $run.FullName 'cache'
$reportPath = Join-Path $run.FullName 'results.json'
$tracePath = Join-Path $run.FullName 'cache-trace.txt'

$cacheSettings = @{
    SYCL_CACHE_PERSISTENT = '1'
    SYCL_CACHE_DIR = $cache
    SYCL_CACHE_TRACE = '1'
}
$previousSettings = @{}
try {
    foreach ($key in $cacheSettings.Keys) {
        $previousSettings[$key] = [Environment]::GetEnvironmentVariable($key, 'Process')
        [Environment]::SetEnvironmentVariable($key, $cacheSettings[$key], 'Process')
    }
    $process = Start-Process -FilePath $exe -ArgumentList 'bench --suite gpu_kernels --json' `
        -NoNewWindow -PassThru -Wait -WorkingDirectory $run.FullName `
        -RedirectStandardOutput $reportPath -RedirectStandardError $tracePath
} finally {
    foreach ($key in $previousSettings.Keys) {
        [Environment]::SetEnvironmentVariable($key, $previousSettings[$key], 'Process')
    }
}
if ($process.ExitCode -ne 0) {
    throw "Benchmark failed (exit $($process.ExitCode)). See $reportPath and $tracePath."
}
$report = Get-Content -LiteralPath $reportPath -Raw | ConvertFrom-Json
$gemm = @($report.cases | Where-Object { $_.implementation -eq 'joint_matrix_fp16_fp32' -and $_.passed })
if ($report.status -ne 'ok' -or $report.device.backend -ne 'level_zero' -or $gemm.Count -ne 1) {
    throw 'The run did not verify the Level Zero joint_matrix GEMM.'
}

# oneAPI 2026.1 x64 cache format: uint64 count, uint64 payload size, then zebin.
$kernel = 'BenchXmxGemm'
$entries = @(Get-ChildItem -LiteralPath $cache -Recurse -File -Filter '*.bin' | Where-Object {
    [Text.Encoding]::ASCII.GetString([IO.File]::ReadAllBytes($_.FullName)).Contains($kernel)
})
if ($entries.Count -ne 1) {
    throw "Expected one cached device binary for $kernel; found $($entries.Count)."
}
$entry = [IO.File]::ReadAllBytes($entries[0].FullName)
if ($entry.Length -lt 20 -or [BitConverter]::ToUInt64($entry, 0) -ne 1 -or
    [BitConverter]::ToUInt64($entry, 8) -ne ($entry.Length - 16) -or
    [BitConverter]::ToUInt32($entry, 16) -ne 0x464C457F) {
    throw 'Unexpected SYCL cache format; cannot extract a zebin.'
}
$zebin = Join-Path $run.FullName 'bench-xmx.zebin'
$payload = [byte[]]::new($entry.Length - 16)
[Array]::Copy($entry, 16, $payload, 0, $payload.Length)
[IO.File]::WriteAllBytes($zebin, $payload)

$dump = Join-Path $run.FullName 'disassembly'
& $ocloc disasm -file $zebin -device acm-g10 -dump $dump
if ($LASTEXITCODE -ne 0) {
    throw "ocloc disasm failed (exit $LASTEXITCODE)."
}
$assembly = @(Get-ChildItem -LiteralPath $dump -File -Filter "*$kernel*.asm")
if ($assembly.Count -ne 1) {
    throw "Could not identify the disassembly for $kernel."
}
$dpas = @(Select-String -LiteralPath $assembly[0].FullName -Pattern '^\s*dpasw?\.')
if ($dpas.Count -eq 0) {
    throw "No DPAS instructions found in $kernel."
}

$evidence = [ordered]@{
    kernel = $kernel
    device = $report.device.name
    backend = $report.device.backend
    dpas_instruction_count = $dpas.Count
    first_dpas_instruction = $dpas[0].Line.Trim()
    zebin_sha256 = (Get-FileHash -LiteralPath $zebin).Hash.ToLowerInvariant()
    results_sha256 = (Get-FileHash -LiteralPath $reportPath).Hash.ToLowerInvariant()
}
$evidence | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $run.FullName 'xmx-evidence.json')
Write-Output "Verified $($dpas.Count) DPAS instructions in $kernel. Results: $($run.FullName)"
