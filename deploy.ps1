# rk4v4-patch deploy.ps1
# Copies a freshly built strata-poly.exe into the poly3 shell.
# Refuses to run while strata-poly is running (stop the service first).
# Keeps one .bak-rk4v4-<timestamp> of the previous exe.
param(
    [string]$BuildDir  = 'H:\work\train\kvllama\kvmem-poly2\backends\polystrata\build-hip-win-rk4v4',
    [string]$ExePath   = '',
    [string]$Poly3Root = 'D:\KVMem\amd\kvmem-v0.20.poly3'
)
$ErrorActionPreference = 'Stop'
if (-not $ExePath) { $ExePath = Join-Path $BuildDir 'strata-poly.exe' }
if (-not (Test-Path $ExePath)) { Write-Host "exe not found: $ExePath"; exit 1 }

$running = Get-Process strata-poly -ErrorAction SilentlyContinue
if ($running) { Write-Host 'strata-poly is running; stop the service first'; exit 1 }

$dst = Join-Path $Poly3Root 'workers\polystrata\strata-poly.exe'
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
if (Test-Path $dst) { Copy-Item $dst ($dst + ".bak-rk4v4-$stamp") -Force }
$tmp = $dst + '.tmp'
Copy-Item $ExePath $tmp -Force
Move-Item $tmp $dst -Force
$i = Get-Item $dst
Write-Host "deployed: $dst size=$($i.Length) sha256=$((Get-FileHash $dst -Algorithm SHA256).Hash)"
exit 0