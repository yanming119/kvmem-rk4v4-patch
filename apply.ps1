# rk4v4-patch apply.ps1
# Applies the rk4v4 changes onto a KVMem source tree (and optionally the poly3 shell).
# Modes:
#   patch    - git apply the exported patches; requires baseline HEADs to match manifest.
#   snapshot - copy the 15 snapshot files over the targets, keeping .bak backups.
# Only touches files listed in manifest.json under -SourceRoot / -Poly3Root.
param(
    [string]$SourceRoot = 'H:\work\train\kvllama\kvmem-poly2',
    [string]$Poly3Root  = 'D:\KVMem\amd\kvmem-v0.20.poly3',
    [ValidateSet('patch','snapshot')]
    [string]$Mode = 'patch',
    [switch]$SkipPoly3
)

$ErrorActionPreference = 'Stop'
$pkgRoot  = Split-Path -Parent $MyInvocation.MyCommand.Path
$manifest = Get-Content (Join-Path $pkgRoot 'manifest.json') -Raw | ConvertFrom-Json

function Get-GitHead([string]$repo) {
    try {
        $out = & git -C $repo rev-parse HEAD 2>$null
        if ($LASTEXITCODE -ne 0 -or -not $out) { return $null }
        return ($out | Select-Object -First 1).ToString().Trim()
    } catch { return $null }
}

if ($Mode -eq 'patch') {
    $rootHead = Get-GitHead $SourceRoot
    $subRepo  = Join-Path $SourceRoot 'backends\polystrata'
    $subHead  = Get-GitHead $subRepo
    if ($rootHead -ne $manifest.root_commit -or $subHead -ne $manifest.sub_commit) {
        Write-Host 'KVMem baseline changed: use -Mode snapshot after review'
        exit 2
    }
    $rootPatch = Join-Path $pkgRoot 'patches\root-launch_contract.patch'
    $subPatch  = Join-Path $pkgRoot 'patches\sub-polystrata.patch'
    $newPatch  = Join-Path $pkgRoot 'patches\sub-kvmem-new.patch'
    & git -C $SourceRoot apply --check $rootPatch
    if ($LASTEXITCODE -ne 0) { Write-Host 'apply --check failed: root-launch_contract.patch'; exit 1 }
    & git -C $subRepo apply --check $subPatch
    if ($LASTEXITCODE -ne 0) { Write-Host 'apply --check failed: sub-polystrata.patch'; exit 1 }
    & git -C $subRepo apply --check $newPatch
    if ($LASTEXITCODE -ne 0) { Write-Host 'apply --check failed: sub-kvmem-new.patch'; exit 1 }
    & git -C $SourceRoot apply $rootPatch
    if ($LASTEXITCODE -ne 0) { Write-Host 'git apply failed: root-launch_contract.patch'; exit 1 }
    & git -C $subRepo apply $subPatch
    if ($LASTEXITCODE -ne 0) { Write-Host 'git apply failed: sub-polystrata.patch'; exit 1 }
    & git -C $subRepo apply $newPatch
    if ($LASTEXITCODE -ne 0) { Write-Host 'git apply failed: sub-kvmem-new.patch'; exit 1 }
    # Post-patch hash check: git checkout may materialise CRLF (core.autocrlf) on some files.
    # If the content matches the manifest after CRLF->LF normalisation, rewrite as LF.
    foreach ($f in @($manifest.files | Where-Object { $_.kind -eq 'source' })) {
        $p = Join-Path $SourceRoot ($f.target -replace '/', '\')
        if (-not (Test-Path $p)) { Write-Host "missing after patch: $($f.target)"; exit 1 }
        $h = (Get-FileHash $p -Algorithm SHA256).Hash
        if ($h -ne $f.sha256) {
            $txt = [IO.File]::ReadAllText($p) -replace "`r`n", "`n"
            [IO.File]::WriteAllText($p, $txt, (New-Object System.Text.UTF8Encoding($false)))
            $h2 = (Get-FileHash $p -Algorithm SHA256).Hash
            if ($h2 -ne $f.sha256) { Write-Host "post-patch sha256 mismatch: $($f.target) ($h2)"; exit 1 }
        }
    }
    Write-Host 'patch mode applied OK'
    exit 0
}

# ---- snapshot mode ----
$files = @($manifest.files)
if ($SkipPoly3) { $files = @($files | Where-Object { $_.kind -ne 'poly3' }) }

# pass 1: verify every snapshot file against the manifest
foreach ($f in $files) {
    $snap = Join-Path $pkgRoot ('snapshot\' + ($f.snapshot -replace '/', '\'))
    if (-not (Test-Path $snap)) { Write-Host "missing snapshot file: $($f.snapshot)"; exit 1 }
    $h = (Get-FileHash $snap -Algorithm SHA256).Hash
    if ($h -ne $f.sha256) { Write-Host "snapshot sha256 mismatch: $($f.snapshot)"; exit 1 }
}

# pass 2: backup target, then copy via .tmp + atomic move
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
foreach ($f in $files) {
    $snap = Join-Path $pkgRoot ('snapshot\' + ($f.snapshot -replace '/', '\'))
    if ($f.kind -eq 'poly3') { $dst = Join-Path $Poly3Root ($f.target -replace '/', '\') }
    else                     { $dst = Join-Path $SourceRoot ($f.target -replace '/', '\') }
    if (Test-Path $dst) { Copy-Item $dst ($dst + ".bak-rk4v4-$stamp") -Force }
    $tmp = $dst + '.tmp'
    Copy-Item $snap $tmp -Force
    Move-Item $tmp $dst -Force
    Write-Host "applied: $($f.snapshot)"
}
Write-Host 'snapshot mode applied OK'
exit 0