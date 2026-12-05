param(
    [ValidateSet('Debug', 'Release')][string]$Configuration = 'Release',
    [ValidateSet('Both', 'Dozen', 'D3D12', 'Storage')][string]$Backend = 'Both',
    [ValidateRange(1, 100)][int]$Repetitions = 1,
    [ValidateRange(10, 3600)][int]$TimeoutSeconds = 120,
    [string]$RuntimeDirectory = '',
    [string]$OutputDirectory = ''
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$repository = Split-Path $PSScriptRoot -Parent
if (!$RuntimeDirectory) { $RuntimeDirectory = Join-Path $repository "shadPS4-UWP\Runtime\$Configuration" }
$RuntimeDirectory = (Resolve-Path -LiteralPath $RuntimeDirectory).Path
if (!(Test-Path -LiteralPath (Join-Path $RuntimeDirectory 'shadPS4.dll'))) {
    throw 'Build the UWP core first. This script does not install packages.'
}
if (!$OutputDirectory) { $OutputDirectory = Join-Path $repository 'Build\ScriptDiagnostics' }
$runDirectory = Join-Path ([IO.Path]::GetFullPath($OutputDirectory)) ([guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $runDirectory -Force | Out-Null
$originalPath = $env:PATH
$results = @()
try {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    $visualStudio = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (!$visualStudio) { throw 'Visual Studio C++ tools were not found.' }
    Import-Module (Join-Path $visualStudio 'Common7\Tools\Microsoft.VisualStudio.DevShell.dll')
    Enter-VsDevShell -VsInstallPath $visualStudio -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64' | Out-Null
    $executable = Join-Path $runDirectory 'shadps4-uwp-diagnostic.exe'
    $object = Join-Path $runDirectory 'shadps4-uwp-diagnostic.obj'
    & cl.exe /nologo /EHsc /std:c++20 /MD (Join-Path $PSScriptRoot 'diagnostics\shadps4-uwp.cpp') "/Fo:$object" "/Fe:$executable" /link runtimeobject.lib 2>&1 |
        Out-File -LiteralPath (Join-Path $runDirectory 'compile.log') -Encoding utf8
    if ($LASTEXITCODE) { throw "Diagnostic compilation failed. See $runDirectory\compile.log" }
    $framework = Get-AppxPackage -Name Microsoft.VCLibs.140.00 |
        Where-Object Architecture -eq X64 | Sort-Object Version -Descending | Select-Object -First 1
    if (!$framework) { throw 'The installed x64 UWP VCLibs runtime was not found. Nothing was installed.' }
    $env:PATH = "$RuntimeDirectory;$($framework.InstallLocation);$env:PATH"
    $backends = if ($Backend -eq 'Both') { @('Dozen', 'D3D12') } else { @($Backend) }
    foreach ($selected in $backends) {
        for ($iteration = 1; $iteration -le $Repetitions; ++$iteration) {
            $caseDirectory = Join-Path $runDirectory "$selected-$iteration"
            New-Item -ItemType Directory -Path $caseDirectory | Out-Null
            $stdout = Join-Path $caseDirectory 'stdout.log'
            $stderr = Join-Path $caseDirectory 'stderr.log'
            $argument = switch ($selected) { 'Dozen' { 'vulkan' } 'D3D12' { 'd3d12' } 'Storage' { 'storage' } }
            $started = [DateTime]::UtcNow
            $process = Start-Process -FilePath $executable -ArgumentList $argument -WorkingDirectory $caseDirectory `
                -WindowStyle Hidden -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
            $null = $process.Handle
            $timedOut = !$process.WaitForExit($TimeoutSeconds * 1000)
            if ($timedOut) {
                $process.Kill()
                $process.WaitForExit()
            }
            $process.WaitForExit()
            $exitCode = $process.ExitCode
            $output = Get-Content -LiteralPath $stdout -Raw
            $passed = !$timedOut -and $exitCode -eq 0 -and
                $output -match 'INPUT_ISOLATION=NO_WINDOW_NO_INPUT_POLLING' -and
                $output -match 'DIAGNOSTIC_RESULT=PASS'
            $results += [pscustomobject]@{
                Backend = $selected; Iteration = $iteration; Passed = $passed
                TimedOut = $timedOut; ExitCode = $exitCode
                DurationSeconds = ([DateTime]::UtcNow - $started).TotalSeconds
                Stdout = $stdout; Stderr = $stderr
            }
            Write-Host "$selected iteration $iteration`: $(if ($passed) {'PASS'} else {'FAIL'})"
            $process.Dispose()
        }
    }
} finally {
    $env:PATH = $originalPath
    [pscustomobject]@{
        Scope = 'Native UWP DLL storage and graphics environment; no game or packaged UI'
        InputIsolation = 'No window, input polling, SendKeys, mouse automation or computer use'
        PackageInstalled = $false
        Runtime = $RuntimeDirectory
        DllSha256 = (Get-FileHash -LiteralPath (Join-Path $RuntimeDirectory 'shadPS4.dll') -Algorithm SHA256).Hash
        Results = @($results)
    } | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $runDirectory 'summary.json') -Encoding utf8
    Write-Host "Results: $runDirectory"
}
if (@($results | Where-Object { !$_.Passed }).Count) { throw 'One or more diagnostics failed. See summary.json.' }
