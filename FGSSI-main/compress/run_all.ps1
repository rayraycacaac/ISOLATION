$ErrorActionPreference = 'Continue'
# Accuracy-cost frontier across six networks
$py = 'C:\Users\user\.conda\envs\TGASI\python.exe'
$env:PYTHONIOENCODING = 'utf-8'
Set-Location 'D:\project\FGSSI-main'

$nets = @(
    @{ name = 'Karate';    root = 'data\bench'; samples = 0 },
    @{ name = 'Jazz';      root = 'data\bench'; samples = 0 },
    @{ name = 'Facebook';  root = 'data';       samples = 0 },
    @{ name = 'Twitch_es'; root = 'data\bench'; samples = 0 },
    @{ name = 'Page_large';root = 'data\bench'; samples = 200 },
    @{ name = 'Gowalla';   root = 'data\bench'; samples = 100 }
)

foreach ($n in $nets) {
    Write-Host ("=== {0} ===" -f $n.name)
    $common = "--dataset $($n.name) --data-root $($n.root)"
    if ($n.samples -gt 0) { $common += " --samples $($n.samples)" }

    Write-Host -NoNewline '  [base ] '
    Invoke-Expression "$py compress\run.py $common --feats 8 --t-steps 5 --backbone tf --d-model 32" 2>&1 | Select-String 'F=' | ForEach-Object { $_.Line }

    Write-Host -NoNewline '  [mid  ] '
    Invoke-Expression "$py compress\run.py $common --feats 4 --t-steps 5 --backbone gru --d-model 32" 2>&1 | Select-String 'F=' | ForEach-Object { $_.Line }

    Write-Host -NoNewline '  [tiny ] '
    Invoke-Expression "$py compress\run.py $common --feats 4 --t-steps 3 --backbone gru --d-model 8" 2>&1 | Select-String 'F=' | ForEach-Object { $_.Line }
}
Write-Host 'FRONTIER DONE'
