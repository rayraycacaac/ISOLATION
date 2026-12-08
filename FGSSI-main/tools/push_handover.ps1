param(
    [string]$Target = 'D:\project\SWAG-LINK',
    [string]$Dest = 'FGSSI-main-v2/docs/HANDOVER.md',
    [switch]$Push
)
# Push ONLY docs/HANDOVER.md into the ISOLATION repo. Everything else stays untouched.
# Run this in YOUR terminal (the sandbox cannot write to SWAG-LINK and cannot use SSH).
#
# Usage:
#   .\tools\push_handover.ps1            # copy + commit (local only)
#   .\tools\push_handover.ps1 -Push      # copy + commit + push to GitHub

$ErrorActionPreference = 'Stop'

$root = Split-Path $PSScriptRoot -Parent
$src = Join-Path $root 'docs\HANDOVER.md'
$dst = Join-Path $Target ($Dest -replace '/', '\')

if (-not (Test-Path $src)) { throw "source not found: $src" }
if (-not (Test-Path (Join-Path $Target '.git'))) { throw "not a git repository: $Target" }

$dir = Split-Path $dst -Parent
if (-not (Test-Path $dir)) { New-Item -ItemType Directory -Force -Path $dir | Out-Null }
Copy-Item $src $dst -Force
Write-Host ("copied -> {0}  ({1:N0} bytes)" -f $dst, (Get-Item $dst).Length)

& git -C $Target add $Dest
$staged = & git -C $Target status --porcelain -- $Dest
if (-not $staged) {
    Write-Host 'no change (already identical), nothing to commit.'
    exit 0
}
Write-Host 'staged:'
$staged | ForEach-Object { Write-Host ("  " + $_) }

& git -C $Target commit -m 'docs: add handover for the agent communication layer'
if ($LASTEXITCODE -ne 0) { throw 'commit failed' }
Write-Host 'committed.' -ForegroundColor Green

if ($Push) {
    & git -C $Target push
    if ($LASTEXITCODE -ne 0) { throw 'push failed (check SSH key / remote access)' }
    Write-Host 'pushed.' -ForegroundColor Green
} else {
    Write-Host 'not pushed (add -Push to push).'
}
