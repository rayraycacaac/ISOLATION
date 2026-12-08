$ErrorActionPreference = 'Continue'
# Memory ablation on the four smaller networks (3 folds x 3 epochs, memory ON)
$py = 'C:\Users\user\.conda\envs\TGASI\python.exe'
$env:PYTHONIOENCODING = 'utf-8'
Set-Location 'D:\project\FGSSI-main'

$cfg = @(
    @{ net = 'Karate';    nodes = 34;   sources = 3;   root = 'data\bench' },
    @{ net = 'Jazz';      nodes = 198;  sources = 20;  root = 'data\bench' },
    @{ net = 'Facebook';  nodes = 4039; sources = 404; root = 'data' },
    @{ net = 'Twitch_es'; nodes = 4648; sources = 465; root = 'data\bench' }
)

foreach ($c in $cfg) {
    Write-Host ("=== {0} + memory (ablation) ===" -f $c.net)
    & $py tools\train_subgraph.py --data-root $c.root --dataset $c.net --nodes $c.nodes --sources $c.sources --folds 3 --epochs 3 --memory 1 2>&1 | Out-Host
}
Write-Host 'ABLATION DONE'
