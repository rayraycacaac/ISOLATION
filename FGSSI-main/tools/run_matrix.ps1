$ErrorActionPreference = 'Continue'
# Full matrix: dense (whole graph) vs subgraph (paper-style infected subgraph)
# Same protocol: 4 folds x 4 epochs, 8-dim features
$py = 'C:\Users\user\.conda\envs\TGASI\python.exe'
$env:PYTHONIOENCODING = 'utf-8'
Set-Location 'D:\project\FGSSI-main'

$cfg = @(
    @{ net = 'Karate';    nodes = 34;   sources = 3;   root = 'data\bench' },
    @{ net = 'Jazz';      nodes = 198;  sources = 20;  root = 'data\bench' },
    @{ net = 'Facebook';  nodes = 4039; sources = 404; root = 'data' },
    @{ net = 'Twitch_es'; nodes = 4648; sources = 465; root = 'data\bench' }
)

$rows = @()
foreach ($c in $cfg) {
    Write-Host ("=== subgraph {0} ===" -f $c.net)
    $out = & $py tools\train_subgraph.py --data-root $c.root --dataset $c.net --nodes $c.nodes --sources $c.sources --folds 4 --epochs 4 2>&1
    foreach ($l in $out) { Write-Host $l }
    $folds = @()
    foreach ($l in ($out | Select-String 'TEST_F=')) {
        if ($l.Line -match 'TEST_F=([0-9.]+)') { $folds += [double]$Matches[1] }
    }
    $mean = 0
    if ($folds.Count -gt 0) { $mean = [math]::Round((($folds | Measure-Object -Average).Average), 4) }
    $rows += [pscustomobject]@{ net = $c.net; method = 'subgraph'; folds = ($folds -join '/'); mean = $mean }
}

foreach ($c in $cfg) {
    Write-Host ("=== dense {0} ===" -f $c.net)
    $env:FGSSI_DATA_ROOT = $c.root
    $env:FGSSI_DATASET = $c.net
    $env:FGSSI_NUM_NODES = $c.nodes
    $env:FGSSI_SOURCE_NUM = $c.sources
    $env:FGSSI_FOLDS = '4'
    $env:FGSSI_EPOCHS = '4'
    $env:FGSSI_MEMORY = '0'
    $env:FGSSI_LTM = '0'
    $env:FGSSI_BACKBONE = 'gru'
    $log = "m_dense_$($c.net).log"
    & $py main.py *> $log
    $f = @()
    foreach ($l in (Select-String -Path $log -Pattern 'Test acc: \[\d+/\d+ \(100%\)')) {
        if ($l.Line -match 'F-score:([0-9.]+)') { $f += [double]$Matches[1] }
    }
    $mean = 0
    if ($f.Count -gt 0) { $mean = [math]::Round((($f | Measure-Object -Average).Average), 4) }
    Write-Host ("  folds: {0}" -f ($f -join '/'))
    $rows += [pscustomobject]@{ net = $c.net; method = 'dense'; folds = ($f -join '/'); mean = $mean }
}

Write-Host ''
Write-Host '================ SUMMARY ================'
$rows | Format-Table -AutoSize
$rows | ConvertTo-Json | Set-Content 'm_matrix_result.json' -Encoding utf8
Write-Host 'saved -> m_matrix_result.json'
