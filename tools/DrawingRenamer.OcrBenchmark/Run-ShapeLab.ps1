[CmdletBinding()]
param(
    [string] $BenchmarkExe,
    [string] $Adapter = 'NVIDIA GeForce GTX 1650',
    [string] $OutputDirectory = (Join-Path $env:LOCALAPPDATA 'DRenamer\AdaptiveOCR\Logs')
)
# Run from a normal PowerShell 5.1+ account; only fabricated in-memory rows enter this tool.
# The shared log is an allowlisted projection. No OCR text, paths, raw ORT trace or stderr.
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version 2.0
$log = $null
$rc = 1
function Write-Metric([string] $line) {
    [IO.File]::AppendAllText($script:log, $line + [Environment]::NewLine, [Text.UTF8Encoding]::new($false))
}
function Invoke-ProbeProcess([string] $file, [string[]] $argv, [int] $timeoutMs) {
    $psi = New-Object Diagnostics.ProcessStartInfo
    $psi.FileName = $file
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $true
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    # Our inputs are fixed switches or validated hardware names with no quote, slash or CR/LF.
    foreach($a in $argv) { if($a -match '[\r\n"\\]') { throw [ArgumentException]::new('Invalid child argument.') } }
    $psi.Arguments = (($argv | ForEach-Object { '"' + $_ + '"' }) -join ' ')
    $p = New-Object Diagnostics.Process
    $p.StartInfo = $psi
    try {
        if (-not $p.Start()) { throw [InvalidOperationException]::new('Child process did not start.') }
        $stdout = $p.StandardOutput.ReadToEndAsync()
        $stderr = $p.StandardError.ReadToEndAsync()
        if (-not $p.WaitForExit($timeoutMs)) {
            if (-not $p.HasExited) { $p.Kill() }
            throw [TimeoutException]::new('Synthetic benchmark timed out.')
        }
        $p.WaitForExit()
        [void] $stderr.GetAwaiter().GetResult()
        [PSCustomObject]@{ ExitCode = $p.ExitCode; Stdout = $stdout.GetAwaiter().GetResult() }
    } finally { $p.Dispose() }
}
try {
    [void] [IO.Directory]::CreateDirectory([IO.Path]::GetFullPath($OutputDirectory))
    $log = Join-Path ([IO.Path]::GetFullPath($OutputDirectory)) ('ShapeLab_' + [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ') + '_' + [Guid]::NewGuid().ToString('N').Substring(0,8) + '.txt')
    Write-Metric 'DRenamer.ShapeLabReport=1; data=synthetic'
    # Accept an exact DXGI display name, not a path or free-form command.
    if($Adapter -notmatch '^[\p{L}\p{N} ()+._:-]{1,120}$') { throw [ArgumentException]::new('Invalid adapter.') }
    if([string]::IsNullOrWhiteSpace($BenchmarkExe)) { $BenchmarkExe = Join-Path $PSScriptRoot 'bin\Release\net10.0\win-x64\DrawingRenamer.OcrBenchmark.exe' }
    $exe = Get-Item -LiteralPath $BenchmarkExe -ErrorAction Stop
    if($exe.PSIsContainer -or $exe.Name -ne 'DrawingRenamer.OcrBenchmark.exe') { throw [ArgumentException]::new('Not the expected benchmark.') }
    Write-Metric ('BenchmarkSha256=' + (Get-FileHash -LiteralPath $exe.FullName -Algorithm SHA256).Hash)
    foreach($name in @('DrawingRenamer.OcrBenchmark.dll','DrawingRenamer.Core.dll')) {
        Write-Metric ($name+'-Sha256=' + (Get-FileHash -LiteralPath (Join-Path $exe.DirectoryName $name) -Algorithm SHA256).Hash)
    }
    # Optional vendor inventory (direct DXGI selection still takes place in the benchmark).
    # Do NOT use Win32_VideoController.AdapterRAM: it is uint32 and cannot verify 4+ GiB.
    $vram = $false
    if($Adapter -like 'NVIDIA*') {
        foreach($candidate in @((Join-Path $env:SystemRoot 'System32\nvidia-smi.exe'),(Join-Path $env:ProgramFiles 'NVIDIA Corporation\NVSMI\nvidia-smi.exe'))) {
            if (-not (Test-Path -LiteralPath $candidate -PathType Leaf)) { continue }
            try {
                $probe = Invoke-ProbeProcess $candidate @('--query-gpu=name,memory.total','--format=csv,noheader,nounits') 12000
                if($probe.ExitCode -eq 0) {
                    $hits = @($probe.Stdout -split '\r?\n' | ForEach-Object {
                        if($_ -match '^([^,]+),\s*([0-9]+)\s*$' -and $Matches[1].Trim() -ieq $Adapter) { $Matches[2] }
                    })
                    if($hits.Count -eq 1) { Write-Metric ('NvidiaReportedTotalMiB=' + $hits[0]); $vram = $true }
                }
            } catch { } # Optional: hardware capacity unverified, not a failed inference trial.
            break
        }
    }
    if(-not $vram) { Write-Metric 'NvidiaReportedTotalMiB=unverified' }
    $allowed = @(
        '^model=(eslav|en); sha256=[0-9A-F]{64}$',
        '^requestedEP=(CPU|DML); input=[0-9,-]+; output=[0-9,-]+; symbols=[A-Za-z0-9.,?_-]*; sessionInitMs=[0-9.]+$',
        '^width=\d+; signalRows=\d+/\d+; distinctSequences=\d+; supportedBatches=[0-9,]+$',
        '^width=\d+; batch=\d+; cpuRefSequenceMismatches=\d+; cpuRefThresholdRows=\d+; maxAbsMeanConfidenceDelta=[0-9.]+; eightRowsRunMsP50=[0-9.]+; eightRowsRunMsP95=[0-9.]+; eightRowsWallMsP50=[0-9.]+; processPeakWorkingSetMiB=\d+$',
        '^config=(dynamic|pinned-NW); sessionInitMs=[0-9.]+; eightRowsRunMsP50=[0-9.]+; eightRowsRunMsP95=[0-9.]+$',
        '^config=(dynamic|pinned-NW); providerNodeEvents=((CPUExecutionProvider|DmlExecutionProvider):[0-9]+,?)+$',
        '^(SyntheticParity|ProbeParityAndPlacement): (pass|fail)$',
        '^ERROR: [a-zA-Z0-9_.]+; HRESULT=0x[0-9A-Fa-f]{8}; results incomplete\.$'
    )
    foreach($phase in @('batch','probe')) {
        $argv = if($phase -eq 'batch') { @('--shape-lab',$Adapter) } else { @('--shape-lab','--probe',$Adapter) }
        Write-Metric ('Phase=' + $phase)
        $result = Invoke-ProbeProcess $exe.FullName $argv 600000
        $passed=$false
        foreach($line in ($result.Stdout -split '\r?\n')) {
            if($line -match ('^ORT=(?<ort>[0-9.]+); repeats=(?<n>\d+); rowsPerTrial=(?<rows>\d+); adapter='+[Regex]::Escape($Adapter)+'; index=(?<idx>\d+)$')) {
                Write-Metric ('ORT='+$Matches.ort+'; repeats='+$Matches.n+'; rowsPerTrial='+$Matches.rows+'; adapter='+$Adapter+'; index='+$Matches.idx)
                continue
            }
            if($allowed | Where-Object { $line -match $_ } | Select-Object -First 1) {
                Write-Metric $line
                if(($phase -eq 'batch' -and $line -ceq 'SyntheticParity: pass') -or ($phase -eq 'probe' -and $line -ceq 'ProbeParityAndPlacement: pass')) { $passed=$true }
            }
        }
        Write-Metric ('ChildExitCode=' + $result.ExitCode)
        if($result.ExitCode -ne 0) { $rc=$result.ExitCode; break }
        if(-not $passed) { $rc=6; break }
        $rc=0
    }
} catch {
    $rc=1
    if($log) { Write-Metric ('RunnerErrorType=' + $_.Exception.GetType().Name) }
} finally {
    if($log) { Write-Metric ('ExitCode=' + $rc); Write-Output ('Report: ' + $log) }
}
exit $rc