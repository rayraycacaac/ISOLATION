param(
    [int]$Folds = 2,
    [int]$Epochs = 1,
    [string]$Device = 'cuda:0',
    [string]$Python = 'C:\Users\user\.conda\envs\TGASI\python.exe'
)

# FGSSI quick run:   .\run.ps1 -Folds 2 -Epochs 1
# FGSSI full run:    .\run.ps1 -Folds 10 -Epochs 20
# NOTE: keep this file ASCII-only; Windows PowerShell 5.1 reads non-BOM UTF-8 as ANSI.

if (-not (Test-Path $Python)) {
    throw "Python not found: $Python (pass -Python <path-to-torch-python>)"
}

$env:FGSSI_FOLDS = $Folds
$env:FGSSI_EPOCHS = $Epochs
$env:FGSSI_DEVICE = $Device

Push-Location $PSScriptRoot
try {
    Write-Host ("FGSSI: folds={0} epochs={1} device={2}" -f $Folds, $Epochs, $Device) -ForegroundColor Cyan
    & $Python main.py
} finally {
    Pop-Location
}
