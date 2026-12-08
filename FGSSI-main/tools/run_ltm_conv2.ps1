$ErrorActionPreference = 'Continue'
# Convergence check for community / region (3 folds x 12 epochs)
$py = 'C:\Users\user\.conda\envs\TGASI\python.exe'
$env:PYTHONIOENCODING = 'utf-8'
Set-Location 'D:\project\FGSSI-main'

$env:FGSSI_DATASET = 'Facebook'
$env:FGSSI_NUM_NODES = '4039'
$env:FGSSI_SOURCE_NUM = '404'
$env:FGSSI_FOLDS = '3'
$env:FGSSI_EPOCHS = '12'
$env:FGSSI_MEMORY = '0'
$env:FGSSI_BACKBONE = 'gru'

foreach ($mode in @('community', 'region')) {
    foreach ($ltm in @(0, 1)) {
        $env:FGSSI_DATA_ROOT = "data\bench_ltm\$mode"
        $env:FGSSI_LTM = "$ltm"
        $log = "ltm_conv_${mode}_m${ltm}.log"
        & $py main.py *> $log
        $f = @()
        foreach ($l in (Select-String -Path $log -Pattern 'Test acc: \[\d+/\d+ \(100%\)')) {
            if ($l.Line -match 'F-score:([0-9.]+)') { $f += [double]$Matches[1] }
        }
        $mean = 0
        if ($f.Count -gt 0) { $mean = [math]::Round((($f | Measure-Object -Average).Average), 4) }
        Write-Host ("{0,-11} LTM={1}  F={2}  folds=({3})" -f $mode, $ltm, $mean, ($f -join '/'))
    }
}
Write-Host 'COMMUNITY/REGION CONV DONE'
