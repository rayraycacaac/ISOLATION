param(
    [string]$Target = 'D:\project\SWAG-LINK',
    [string]$Subdir = 'FGSSI-main',
    [switch]$Commit,
    [switch]$Push
)
# Copy FGSSI-main's git-tracked files into an existing repo as a subdirectory,
# then optionally commit and push. Runs entirely with YOUR user permissions.
#
# Usage:
#   .\tools\push_to_isolation.ps1 -Commit              # copy + commit
#   .\tools\push_to_isolation.ps1 -Commit -Push        # copy + commit + push
#   .\tools\push_to_isolation.ps1                      # copy only, show status

$ErrorActionPreference = 'Stop'

$src = Split-Path $PSScriptRoot -Parent
$dst = Join-Path $Target $Subdir

if (-not (Test-Path (Join-Path $Target '.git'))) {
    throw "Not a git repository: $Target"
}
if (-not (Test-Path $src)) {
    throw "Source not found: $src"
}

$files = & git -C $src ls-files
Write-Host ("source: {0} tracked files" -f ($files | Measure-Object).Count)

foreach ($f in $files) {
    $to = Join-Path $dst $f
    $dir = Split-Path $to -Parent
    if (-not (Test-Path $dir)) { New-Item -ItemType Directory -Force -Path $dir | Out-Null }
    Copy-Item (Join-Path $src $f) $to -Force
}

$copied = Get-ChildItem $dst -Recurse -File
$mb = ($copied | Measure-Object Length -Sum).Sum / 1MB
Write-Host ("copied: {0} files, {1:N2} MB -> {2}" -f $copied.Count, $mb, $dst)

& git -C $Target add $Subdir
$staged = & git -C $Target status --porcelain $Subdir
Write-Host ("staged entries: {0}" -f ($staged | Measure-Object).Count)

$bad = $staged | Where-Object { $_ -match '\.npy|\.pth|\.log|/data/|data_design|runs_full' }
if ($bad) {
    Write-Host "WARNING: data-like files were staged:" -ForegroundColor Red
    $bad | ForEach-Object { Write-Host "  $_" }
    throw "Aborting: exclude data before committing."
}

if ($Commit) {
    & git -C $Target commit -m "FGSSI-main: LTM positive gains on hidden source distributions (+5.9..+15.0), model docs, six-network benchmark"
    Write-Host "committed." -ForegroundColor Green
}

if ($Push) {
    & git -C $Target push
}

Write-Host ""
Write-Host "next:"
Write-Host ("  cd {0}" -f $Target)
Write-Host "  git log --oneline -1"
Write-Host "  git push"
