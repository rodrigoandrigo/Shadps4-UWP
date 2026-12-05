param(
    [string]$BuildDirectory = '',
    [string]$OutputDirectory = '',
    [ValidateRange(10, 3600)][int]$TimeoutSeconds = 120,
    [ValidateRange(1, 32)][int]$Jobs = 4
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$repository = Split-Path $PSScriptRoot -Parent
if (!$BuildDirectory) { $BuildDirectory = Join-Path $repository 'Build\UWP-Release' }
$BuildDirectory = (Resolve-Path -LiteralPath $BuildDirectory).Path
$cachePath = Join-Path $BuildDirectory 'CMakeCache.txt'
if (!(Test-Path -LiteralPath $cachePath)) { throw 'Configure the UWP Release core before running this script.' }
$cache = Get-Content -LiteralPath $cachePath
function CacheValue([string]$Name) {
    $entry = $cache | Where-Object { $_ -match ('^' + [regex]::Escape($Name) + ':') } | Select-Object -First 1
    if (!$entry) { throw "Missing CMake setting: $Name" }
    return $entry.Substring($entry.IndexOf('=') + 1)
}
if ((CacheValue 'CMAKE_BUILD_TYPE') -ne 'Release') { throw 'This diagnostic requires Release objects.' }
if (!$OutputDirectory) { $OutputDirectory = Join-Path $repository 'Build\D3D12Parity' }
$run = Join-Path ([IO.Path]::GetFullPath($OutputDirectory)) ([guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $run -Force | Out-Null
$originalPath = $env:PATH
$passed = $false
$exitCode = $null
function Invoke-NativeLogged([string]$Tool, [string[]]$Arguments, [string]$Log) {
    $previousPreference = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        & $Tool @Arguments *> $Log
        $code = $LASTEXITCODE
    } finally { $ErrorActionPreference = $previousPreference }
    if ($code) { throw "$Tool failed with exit code $code. See $Log" }
}
try {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    $vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (!$vs) { throw 'Visual Studio C++ tools were not found.' }
    Import-Module (Join-Path $vs 'Common7\Tools\Microsoft.VisualStudio.DevShell.dll')
    Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64' | Out-Null
    Invoke-NativeLogged 'cmake' @('-S', $repository, '-B', $BuildDirectory) (Join-Path $run 'configure.log')
    $response = Join-Path $BuildDirectory 'CMakeFiles\shadps4.rsp'
    $revisionObject = Join-Path $BuildDirectory 'CMakeFiles\shadps4.dir\src\common\scm_rev.cpp.obj'
    if (!(Test-Path -LiteralPath $response) -and (Test-Path -LiteralPath $revisionObject)) {
        & cmake -E touch $revisionObject
        if ($LASTEXITCODE) { throw 'Could not request regeneration of the link response file.' }
    }
    Invoke-NativeLogged 'cmake' @('--build', $BuildDirectory, '--target', 'shadps4', '--parallel', "$Jobs", '--', '-d', 'keeprsp') (Join-Path $run 'build.log')
    if (!(Test-Path -LiteralPath $response)) { throw 'The Ninja link response file was not generated.' }
    $cache = Get-Content -LiteralPath $cachePath
    $glslang = Join-Path $BuildDirectory 'externals/glslang/StandAlone/glslangValidator.exe'
    if (!(Test-Path -LiteralPath $glslang)) { throw 'Build glslangValidator before running the shader diagnostic.' }
    foreach ($stage in @('vert', 'tesc', 'tese')) {
        Invoke-NativeLogged $glslang @('-V', (Join-Path $PSScriptRoot "diagnostics/tessellation-types.$stage"),
            '-o', (Join-Path $run "tessellation-types.$stage.spv")) (Join-Path $run "spirv-$stage.log")
    }
    Invoke-NativeLogged $glslang @('-V', (Join-Path $PSScriptRoot 'diagnostics/point-size.vert'),
        '-o', (Join-Path $run 'point-size.vert.spv')) (Join-Path $run 'spirv-point-size.log')
    Invoke-NativeLogged $glslang @('-V', (Join-Path $PSScriptRoot 'diagnostics/point-pass.geom'),
        '-o', (Join-Path $run 'point-pass.geom.spv')) (Join-Path $run 'spirv-point-pass.log')
    Invoke-NativeLogged $glslang @('-V', '-DHALF_VIEWPORT=1', (Join-Path $PSScriptRoot 'diagnostics/point-size.vert'),
        '-o', (Join-Path $run 'point-viewport.vert.spv')) (Join-Path $run 'spirv-point-viewport.log')
    Invoke-NativeLogged $glslang @('-V', '-DVIEWPORT_LAYER=1', (Join-Path $PSScriptRoot 'diagnostics/point-pass.geom'),
        '-o', (Join-Path $run 'point-layer.geom.spv')) (Join-Path $run 'spirv-point-layer.log')
    Invoke-NativeLogged $glslang @('-V', (Join-Path $PSScriptRoot 'diagnostics/point-identity.frag'),
        '-o', (Join-Path $run 'point-identity.frag.spv')) (Join-Path $run 'spirv-point-identity.log')
    Invoke-NativeLogged $glslang @('-V', '-DMATCH_POINT_COLORS=1',
        (Join-Path $PSScriptRoot 'diagnostics/point-identity.frag'),
        '-o', (Join-Path $run 'point-matching.frag.spv')) (Join-Path $run 'spirv-point-matching.log')
    foreach ($stage in @('vert', 'geom')) {
        $name = if ($stage -eq 'vert') { 'line-size' } else { 'line-pass' }
        Invoke-NativeLogged $glslang @('-V', (Join-Path $PSScriptRoot "diagnostics/$name.$stage"),
            '-o', (Join-Path $run "$name.$stage.spv")) (Join-Path $run "spirv-$name.log")
    }
    Invoke-NativeLogged $glslang @('-V', '-DMATCH_LINE_COLORS=1',
        (Join-Path $PSScriptRoot 'diagnostics/point-identity.frag'),
        '-o', (Join-Path $run 'line-matching.frag.spv')) (Join-Path $run 'spirv-line-matching.log')
    Invoke-NativeLogged $glslang @('-V', '-DCONTROL_BARRIER=1',
        (Join-Path $PSScriptRoot 'diagnostics/tessellation-types.tesc'), '-o',
        (Join-Path $run 'tessellation-barrier.spv')) (Join-Path $run 'spirv-barrier.log')
    Invoke-NativeLogged $glslang @('-V', '-DMISMATCHED_INPUT=1',
        (Join-Path $PSScriptRoot 'diagnostics/tessellation-types.tese'), '-o',
        (Join-Path $run 'tessellation-mismatch.spv')) (Join-Path $run 'spirv-mismatch.log')
    Invoke-NativeLogged $glslang @('-V', '-DMISMATCHED_ARRAY=1',
        (Join-Path $PSScriptRoot 'diagnostics/tessellation-types.tese'), '-o',
        (Join-Path $run 'tessellation-array-mismatch.spv')) (Join-Path $run 'spirv-array-mismatch.log')
    foreach ($variant in @('MISMATCHED_BUILTIN', 'NEGATIVE_CLIP', 'NEGATIVE_CULL', 'POINT_MODE')) {
        Invoke-NativeLogged $glslang @('-V', "-D$variant=1",
            (Join-Path $PSScriptRoot 'diagnostics/tessellation-types.tese'), '-o',
            (Join-Path $run "tessellation-$variant.spv")) (Join-Path $run "spirv-$variant.log")
    }
    $clang = CacheValue 'CMAKE_CXX_COMPILER'
    $d3dRoot = CacheValue 'SHADPS4_D3D12_SOURCE_DIR'
    $runtime = CacheValue 'SHADPS4_UWP_OUTPUT_DIR'
    $dxcRuntime = CacheValue 'SHADPS4_DXC_RUNTIME_DIR'
    $importsLog = Join-Path $run 'native-imports.log'
    Invoke-NativeLogged 'dumpbin.exe' @('/IMPORTS', (Join-Path $BuildDirectory 'shadPS4.dll')) $importsLog
    $nativeDependencies = (Get-Content -LiteralPath $importsLog -Raw) +
        (Get-Content -LiteralPath $response -Raw)
    if ($nativeDependencies -match '(?i)spirv_to_dxil|dxil_spirv|mesa[-_]|vulkan_dzn') {
        throw 'The native core must use SPIRV-Cross and DXC without Mesa compiler dependencies.'
    }
    $dxcInclude = [IO.Path]::GetFullPath((Join-Path $dxcRuntime '..\..\inc'))
    $includes = @('src', 'externals/ext-boost', 'externals/half/include', 'externals/vulkan-headers/include',
        'externals/spdlog/include', 'externals/robin-map/include', 'externals/magic_enum/include') |
        ForEach-Object { '/I' + (Join-Path $repository $_) }
    $includes += @(('/I' + (Join-Path $d3dRoot 'platform/xbox_uwp')),
        ('/I' + (Join-Path $BuildDirectory '_deps/fmt-src/include')), ('/I' + $dxcInclude))
    $object = Join-Path $run 'resource-group.obj'
    $executable = Join-Path $run 'resource-group.exe'
    $compileArguments = @('/nologo', '/std:c++latest', '/EHsc', '/MD', '/DNOMINMAX', '/DSHADPS4_UWP') +
        $includes + @('/c', (Join-Path $PSScriptRoot 'diagnostics/d3d12-resource-group.cpp'), "/Fo$object")
    Invoke-NativeLogged $clang $compileArguments (Join-Path $run 'compile.log')
    $clangRoot = Split-Path (Split-Path $clang -Parent) -Parent
    $builtins = Get-ChildItem -LiteralPath (Join-Path $clangRoot 'lib/clang') -Recurse -Filter clang_rt.builtins-x86_64.lib |
        Sort-Object FullName -Descending | Select-Object -First 1
    if (!$builtins) { throw 'The compiler-rt x64 builtins library was not found.' }
    $store = Join-Path $env:VCToolsInstallDir 'lib/x64/store'
    Push-Location $BuildDirectory
    try {
        Invoke-NativeLogged 'link.exe' @('/nologo', "@$response", $object, "/OUT:$executable",
            '/SUBSYSTEM:CONSOLE', '/NODEFAULTLIB:libcmt', "/LIBPATH:$store", $builtins.FullName,
            '/INCLUDE:__udivti3') (Join-Path $run 'link.log')
    } finally { Pop-Location }
    foreach ($name in @('dxcompiler.dll', 'dxil.dll')) {
        Copy-Item -LiteralPath (Join-Path $runtime $name) -Destination $run
    }
    $framework = Get-AppxPackage -Name Microsoft.VCLibs.140.00 | Where-Object Architecture -eq X64 |
        Sort-Object Version -Descending | Select-Object -First 1
    if (!$framework) { throw 'The existing x64 UWP VCLibs runtime was not found. Nothing was installed.' }
    $env:PATH = "$runtime;$($framework.InstallLocation);$env:PATH"
    $stdout = Join-Path $run 'stdout.log'
    $stderr = Join-Path $run 'stderr.log'
    $process = Start-Process -FilePath $executable -WorkingDirectory $run -WindowStyle Hidden `
        -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
    $null = $process.Handle
    if (!$process.WaitForExit($TimeoutSeconds * 1000)) {
        $process.Kill()
        $process.WaitForExit()
        throw 'Resource group diagnostic timed out.'
    }
    $process.WaitForExit()
    $exitCode = $process.ExitCode
    $process.Dispose()
    $output = Get-Content -LiteralPath $stdout -Raw
    $passed = $exitCode -eq 0 -and $output -match 'RESOURCE_GROUP_PASS scenarios=15' -and
        $output -match 'TESSELLATION_TYPES_PASS.*wide-line=stipple=viewport=layer=replay.*facing=both-windings=front-stencil=samples1\+4.*domain-point-capture=two-patches=identity=readback.*builtins=clip=cull=packed' -and
        $output -match 'CONVERTED_IMAGE_GROUP_PASS scenarios=8' -and
        $output -match 'DEPTH_STENCIL_GROUP_PASS scenarios=12' -and
        $output -match 'PACKED_COLOR_GROUP_PASS scenarios=6' -and
        $output -match 'SHARED_BC_GROUP_PASS scenarios=9' -and
        $output -match 'RESIDENT_PRESENTATION_GROUP_PASS scenarios=9' -and
        $output -match 'PRESENTATION_SUBRESOURCE_GROUP_PASS scenarios=5' -and
        $output -match 'POINT_SIZE_PASS sizes=1,3,5' -and
        $output -match 'POINT_CAPTURE_PASS geometry=stream-out=counter=indirect=replay=primitive-id=readback'
    Write-Host $output
    if (!$passed) { throw 'Resource group diagnostic failed; see stdout.log and stderr.log.' }
} finally {
    $env:PATH = $originalPath
    [pscustomobject]@{
        Passed = $passed; ExitCode = $exitCode; PackageInstalled = $false
        Coverage = 'Real ImageCache, ShaderCache and GpuCommands: 15 typed-view scenarios; 8 converted-format scenarios; 12 depth/stencil scenarios; 9 shared-BC scenarios; 9 resident-presentation scenarios; 5 presentation-subresource scenarios; 6 packed-color scenarios; 44 raster scenarios with wide/stippled lines, points, two viewports/layers, both windings, front-only stencil, samples 1/4, resolve, indirect capture and readback'
        Scope = 'PC native diagnostic, not complete Vulkan parity or Xbox gameplay'
    } | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $run 'summary.json') -Encoding utf8
    Write-Host "Results: $run"
}
