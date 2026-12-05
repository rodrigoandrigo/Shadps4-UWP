param(
    [Parameter(Mandatory = $true)][string]$Package,
    [ValidateRange(10, 1800)][int]$DurationSeconds = 90,
    [string]$Schedule = '',
    [string]$UserDirectory = '',
    [string]$RuntimeDirectory = '',
    [string]$TextInputValue = '',
    [switch]$Capture,
    [ValidateRange(1, 300)][int]$CaptureIntervalSeconds = 30,
    [switch]$NoProfile,
    [ValidateRange(1, 240)][double]$TargetFps = 60,
    [string]$UpdatePackage = ''
)
$ErrorActionPreference = 'Stop'
$repository = Split-Path $PSScriptRoot -Parent
$Package = (Resolve-Path -LiteralPath $Package).Path
if ($UpdatePackage) { $UpdatePackage = (Resolve-Path -LiteralPath $UpdatePackage).Path }
if (!$RuntimeDirectory) { $RuntimeDirectory = Join-Path $repository 'shadPS4-UWP\Runtime\Release' }
$RuntimeDirectory = (Resolve-Path -LiteralPath $RuntimeDirectory).Path
$run = Join-Path $repository ('Build\GameplayD3D12\' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $run -Force | Out-Null
if (!$UserDirectory) { $UserDirectory = Join-Path $run 'user' }
$UserDirectory = [IO.Path]::GetFullPath($UserDirectory)
New-Item -ItemType Directory -Path $UserDirectory -Force | Out-Null
$original = @{}
foreach ($name in @('PATH', 'GAME_PROFILE', 'GAME_SYNTH_PAD', 'GAME_SYNTH_PAD_FILE', 'GAME_UPDATE_PACKAGE', 'SHADPS4_UWP_ISOLATED_INPUT', 'SHADPS4_UWP_CAPTURE_FRAMES', 'SHADPS4_UWP_TEST_TEXT')) {
    $original[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
}
try {
    $sourceRuntimeDirectory = $RuntimeDirectory
    $RuntimeDirectory = Join-Path $run 'runtime'
    New-Item -ItemType Directory -Path $RuntimeDirectory -Force | Out-Null
    foreach ($name in @('shadPS4.dll', 'dxcompiler.dll', 'dxil.dll', 'SDL3.dll')) {
        Copy-Item -LiteralPath (Join-Path $sourceRuntimeDirectory $name) -Destination $RuntimeDirectory
    }
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    $vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    Import-Module (Join-Path $vs 'Common7\Tools\Microsoft.VisualStudio.DevShell.dll')
    Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64' | Out-Null
    $exe = Join-Path $run 'gameplay.exe'
    & cl.exe /nologo /EHsc /std:c++20 /MD (Join-Path $PSScriptRoot 'diagnostics\gameplay.cpp') "/Fe:$exe" "/Fo:$run\gameplay.obj" /link runtimeobject.lib windowsapp.lib 2>&1 |
        Out-File (Join-Path $run 'compile.log')
    if ($LASTEXITCODE) { throw "Compilation failed: $run\compile.log" }
    $framework = Get-AppxPackage -Name Microsoft.VCLibs.140.00 | Where-Object Architecture -eq X64 | Select-Object -First 1
    $env:PATH = "$RuntimeDirectory;$($framework.InstallLocation);$env:PATH"
    if ($NoProfile) {
        Remove-Item Env:GAME_PROFILE -ErrorAction SilentlyContinue
    } else {
        $env:GAME_PROFILE = '1'
    }
    [Environment]::SetEnvironmentVariable('GAME_UPDATE_PACKAGE', $UpdatePackage, 'Process')
    $env:GAME_SYNTH_PAD = $Schedule
    $inputFile = Join-Path $run 'input.txt'
    [IO.File]::WriteAllText($inputFile, $Schedule + "`n", [Text.UTF8Encoding]::new($false))
    $env:GAME_SYNTH_PAD_FILE = $inputFile
    $env:SHADPS4_UWP_ISOLATED_INPUT = '1'
    [Environment]::SetEnvironmentVariable('SHADPS4_UWP_TEST_TEXT', $TextInputValue, 'Process')
    [Environment]::SetEnvironmentVariable('SHADPS4_UWP_CAPTURE_FRAMES', $(if ($Capture) {'1'} else {$null}), 'Process')
    $arguments = '"{0}" "{1}" {2} {3}' -f $Package, $UserDirectory, $DurationSeconds, $CaptureIntervalSeconds
    $process = Start-Process -FilePath $exe -ArgumentList $arguments -WorkingDirectory $run -WindowStyle Hidden `
        -RedirectStandardOutput "$run\stdout.log" -RedirectStandardError "$run\stderr.log" -PassThru
    $null = $process.Handle
    Write-Host "Run: $run"
    Write-Host "Isolated input schedule: $inputFile"
    $timeout = !$process.WaitForExit(($DurationSeconds + 60) * 1000)
    if ($timeout) { $process.Kill(); $process.WaitForExit() }
    $process.WaitForExit()
    $code = $process.ExitCode
    $samples = @(Get-Content "$run\stdout.log" | ForEach-Object {
        if ($_ -match '^GAME_SAMPLE seconds=([\d.]+) frames=(\d+) fps=([\d.]+)$') {
            [pscustomobject]@{
                Seconds = [double]::Parse($Matches[1], [Globalization.CultureInfo]::InvariantCulture)
                Frames = [long]$Matches[2]
                Fps = [double]::Parse($Matches[3], [Globalization.CultureInfo]::InvariantCulture)
            }
        }
    })
    $samples | ConvertTo-Json -Depth 3 | Set-Content "$run\samples.json"
    [pscustomobject]@{
        Package = $Package; UpdatePackage = $UpdatePackage
        UserDirectory = $UserDirectory; DurationSeconds = $DurationSeconds
        RuntimeSnapshot = $RuntimeDirectory
        Schedule = $Schedule; Timeout = $timeout; ExitCode = $code
        CaptureEnabled = [bool]$Capture
        CaptureIntervalSeconds = $CaptureIntervalSeconds
        ProfilingRequested = !$NoProfile
        ProfilingEnabled = [bool](Select-String -LiteralPath "$run\stderr.log" -SimpleMatch 'NATIVE_PROFILE' -Quiet)
        TargetFps = $TargetFps
        SamplesNearTargetFps = @($samples | Where-Object { $_.Fps -ge ($TargetFps - 1) -and $_.Fps -le ($TargetFps + 1) }).Count
        MeanSampleFps = ($samples | Measure-Object -Property Fps -Average).Average
        UpdatePackageMounted = [bool](Select-String -LiteralPath "$run\stdout.log" -SimpleMatch 'UPDATE_PACKAGE_MOUNTED=1' -Quiet)
        DebuggerObserved = [bool](Select-String -LiteralPath "$run\stdout.log" -SimpleMatch 'DEBUGGER_OBSERVED=1' -Quiet)
        TextInputProvided = [bool]$TextInputValue
        Coverage = 'Offscreen native D3D12; menu/loading/gameplay phases require confirmation'
        GameplayVerified = $false
        Target29To30FpsVerified = $false
        SampleCount = $samples.Count
        SamplesAt29To30Fps = @($samples | Where-Object { $_.Fps -ge 29 -and $_.Fps -le 30 }).Count
        PeakSampleFps = ($samples | Measure-Object -Property Fps -Maximum).Maximum
        DllSha256 = (Get-FileHash "$RuntimeDirectory\shadPS4.dll").Hash
        PackageInstalled = $false
    } | ConvertTo-Json | Set-Content "$run\summary.json"
    Write-Host "Results: $run"
    if ($timeout -or $code) { throw "Execution failed or timed out: $code" }
} finally {
    if ($process) {
        if (!$process.HasExited) { $process.Kill(); $process.WaitForExit() }
        $process.Dispose()
    }
    foreach ($name in $original.Keys) { [Environment]::SetEnvironmentVariable($name, $original[$name], 'Process') }
}
