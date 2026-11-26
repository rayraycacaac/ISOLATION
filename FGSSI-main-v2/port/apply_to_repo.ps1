param(
    [switch]$WhatIf
)
# Sync the ported files (main.py / model.py / dataLodaer.py) into the ISOLATION repo.
# The sandbox can only write D:\project\FGSSI-main, so this script must be run by you.
$ErrorActionPreference = 'Stop'

$src = Join-Path $PSScriptRoot 'code'
$dst = 'D:\project\SWAG-LINK\swaglink\code'
if (-not (Test-Path $dst)) { throw "target not found: $dst" }

$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$bak = Join-Path $dst ".backup_$stamp"
New-Item -ItemType Directory -Force -Path $bak | Out-Null

$files = @('main.py', 'model.py', 'dataLodaer.py')
foreach ($f in $files) {
    Copy-Item (Join-Path $dst $f) (Join-Path $bak $f) -Force
    if (-not $WhatIf) {
        Copy-Item (Join-Path $src $f) (Join-Path $dst $f) -Force
    }
    $tag = if ($WhatIf) { ' (whatif, not written)' } else { '' }
    Write-Host ("{0} -> {1}{2}" -f $f, $dst, $tag)
}

Write-Host ""
Write-Host "backup: $bak"
Write-Host "next:  cd D:\project\SWAG-LINK ; git status ; git add -A ; git commit -m 'port: temporal fix + memory module' ; git push"
