# rk4v4-patch build.ps1
# Rebuilds strata-poly.exe on Windows (ROCm/HIP, gfx1100).
# Logic mirrors H:\gongzuoqu\1\hip_build_win_rk4v4.bat, with parameterized paths.
# Does NOT touch the service or the deployed exe.
param(
    [string]$SourceRoot = 'H:\work\train\kvllama\kvmem-poly2',
    [string]$BuildDir   = ''
)
$ErrorActionPreference = 'Stop'
if (-not $BuildDir) { $BuildDir = Join-Path $SourceRoot 'backends\polystrata\build-hip-win-rk4v4' }

$ROCM    = 'H:\amd-venv\Lib\site-packages\_rocm_sdk_devel'
$ROCM_F  = 'H:/amd-venv/Lib/site-packages/_rocm_sdk_devel'
$VS      = 'H:\VS2022'
$BITCODE = "$ROCM_F/lib/llvm/amdgcn/bitcode"
$SRC     = ($SourceRoot -replace '\\','/') + '/backends/polystrata'
$KVMEM   = ($SourceRoot -replace '\\','/') + '/kvmem'
$BUILD   = ($BuildDir -replace '\\','/')

# Build a temp .bat that sets up the toolchain and runs cmake, then invoke it.
$bat = Join-Path $env:TEMP ('rk4v4-build-' + [guid]::NewGuid().ToString('N') + '.bat')
$lines = @(
 '@echo off',
 'setlocal',
 "set `"ROCM=$ROCM`"",
 "set `"ROCM_F=$ROCM_F`"",
 "set `"BITCODE=$BITCODE`"",
 "set `"VS=$VS`"",
 'call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1',
 'set "HIP_PLATFORM=amd"',
 'set "HIP_PATH=%ROCM%"',
 'set "ROCM_PATH=%ROCM%"',
 'set "PATH=%ROCM%\bin;%ROCM%\lib\llvm\bin;%VS%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;%VS%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%PATH%"',
 "set `"SRC=$SRC`"",
 "set `"KVMEM=$KVMEM`"",
 "set `"BUILD=$BUILD`"",
 'if not exist "%BUILD%\build.ninja" (',
 '  cmake -G Ninja -S "%SRC%/engine" -B "%BUILD%" -DCMAKE_BUILD_TYPE=Release ^',
 '    -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_BUILD_TESTS=OFF ^',
 '    -DSTRATA_BUILD_SPLIT=OFF -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PORTABLE=ON ^',
 '    "-DCMAKE_HIP_ARCHITECTURES=gfx1100" ^',
 '    "-DCMAKE_C_COMPILER=%ROCM_F%/lib/llvm/bin/clang.exe" "-DCMAKE_CXX_COMPILER=%ROCM_F%/lib/llvm/bin/clang++.exe" ^',
 '    "-DCMAKE_HIP_COMPILER=%ROCM_F%/lib/llvm/bin/clang++.exe" "-DCMAKE_HIP_COMPILER_ROCM_ROOT=%ROCM_F%" ^',
 '    "-DCMAKE_PREFIX_PATH=%ROCM_F%" "-DCMAKE_HIP_FLAGS=--rocm-path=%ROCM_F% --rocm-device-lib-path=%BITCODE%" ^',
 '    "-DSTRATA_KVMEM_SOURCE_DIR=%KVMEM%"',
 '  if errorlevel 1 exit /b 2',
 ')',
 'cmake --build "%BUILD%" --target strata-poly -j %NUMBER_OF_PROCESSORS%',
 'if errorlevel 1 exit /b 3',
 'endlocal'
)
Set-Content -Path $bat -Value $lines -Encoding ASCII
& cmd /c $bat
$rc = $LASTEXITCODE
Remove-Item $bat -Force -ErrorAction SilentlyContinue
if ($rc -ne 0) { Write-Host "build failed RC=$rc"; exit $rc }
$exe = Join-Path $BuildDir 'strata-poly.exe'
if (-not (Test-Path $exe)) { Write-Host 'build failed: strata-poly.exe missing'; exit 1 }
$i = Get-Item $exe
$h = (Get-FileHash $exe -Algorithm SHA256).Hash
Write-Host "WIN_BUILD_OK EXE=$exe size=$($i.Length) sha256=$h"
exit 0