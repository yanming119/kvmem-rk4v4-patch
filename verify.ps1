# rk4v4-patch verify.ps1
# Read-only checks: runs the two static acceptance scripts (via the "py" launcher;
# bare "python" is a WindowsApps stub on this machine) and re-verifies the 15
# snapshot files against manifest.json. Exits 0 only when everything passes.
$pkgRoot  = Split-Path -Parent $MyInvocation.MyCommand.Path
$manifest = Get-Content (Join-Path $pkgRoot 'manifest.json') -Raw | ConvertFrom-Json
$fail = 0

# The acceptance script filename contains CJK characters; build it from code
# points so this file stays pure ASCII (no BOM needed).
$accDir     = 'H:\work\train\proj\kvrk4v4'
$yanshouPy  = [string]([char]0x9A8C) + [char]0x6536 + '.py'   # 2026-12-18 name

Write-Host '=== acceptance script 1 (yanshou.py) ==='
& py (Join-Path $accDir $yanshouPy)
$rc1 = $LASTEXITCODE
Write-Host "RC=$rc1"
if ($rc1 -ne 0) { $fail = 1 }

Write-Host '=== acceptance script 2 (verify_check.py) ==='
& py (Join-Path $accDir 'verify_check.py')
$rc2 = $LASTEXITCODE
Write-Host "RC=$rc2"
if ($rc2 -ne 0) { $fail = 1 }

Write-Host '=== snapshot sha256 vs manifest ==='
foreach ($f in @($manifest.files)) {
    $snap = Join-Path $pkgRoot ('snapshot\' + ($f.snapshot -replace '/', '\'))
    if (-not (Test-Path $snap)) { Write-Host "missing: $($f.snapshot)"; $fail = 1; continue }
    $h = (Get-FileHash $snap -Algorithm SHA256).Hash
    if ($h -ne $f.sha256) { Write-Host "mismatch: $($f.snapshot)"; $fail = 1 }
    else { Write-Host "OK: $($f.snapshot)" }
}

if ($fail -eq 0) { Write-Host 'VERIFY OK'; exit 0 }
Write-Host 'VERIFY FAILED'; exit 1