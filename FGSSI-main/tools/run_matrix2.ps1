$ErrorActionPreference = 'Continue'
# Full matrix: 4 networks x {dense, subgraph} x {no memory, short-term memory}
# Protocol: 3 folds x 3 epochs, 8-dim features (+8-dim memory when enabled)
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

foreach ($mem in @(0, 1)) {
    foreach ($c in $cfg) {
        Write-Host ("=== subgraph {0} mem={1} ===" -f $c.net, $mem)
        $out = & $py tools\train_subgraph.py --data-root $c.root --dataset $c.net --nodes $c.nodes --sources $c.sources --folds 3 --epochs 3 --memory $mem 2>&1
        $folds = @()
        foreach ($l in ($out | Select-String 'TEST_F=')) {
            if ($l.Line -match 'TEST_F=([0-9.]+)') { $folds += [double]$Matches[1] }
        }
        foreach ($l in $out) { if ($l -match 'MEAN_TEST_F') { Write-Host $l } }
        $mean = 0; if ($folds.Count -gt 0) { $mean = [math]::Round((($folds | Measure-Object -Average).Average), 4) }
        $rows += [pscustomobject]@{ net = $c.net; method = 'subgraph'; memory = $mem; folds = ($folds -join '/'); mean = $mean }
    }
}

foreach ($mem in @(0, 1)) {
    foreach ($c in $cfg) {
        Write-Host ("=== dense {0} mem={1} ===" -f $c.net, $mem)
        $env:FGSSI_DATA_ROOT = $c.root
        $env:FGSSI_DATASET = $c.net
        $env:FGSSI_NUM_NODES = $c.nodes
        $env:FGSSI_SOURCE_NUM = $c.sources
        $env:FGSSI_FOLDS = '3'
        $env:FGSSI_EPOCHS = '3'
        $env:FGSSI_MEMORY = "$mem"
        $env:FGSSI_LTM = '0'
        $env:FGSSI_BACKBONE = 'gru'
        $log = "m2_dense_$($c.net)_m$mem.log"
        & $py main.py *> $log
        $f = @()
        foreach ($l in (Select-String -Path $log -Pattern 'Test acc: \[\d+/\d+ \(100%\)')) {
            if ($l.Line -match 'F-score:([0-9.]+)') { $f += [double]$Matches[1] }
        }
        $mean = 0; if ($f.Count -gt 0) { $mean = [math]::Round((($f | Measure-Object -Average).Average), 4) }
        Write-Host ("  folds: {0}  mean={1}" -f ($f -join '/'), $mean)
        $rows += [pscustomobject]@{ net = $c.net; method = 'dense'; memory = $mem; folds = ($f -join '/'); mean = $mean }
    }
}

Write-Host ''
Write-Host '================ SUMMARY ================'
$rows | Format-Table -AutoSize
$rows | ConvertTo-Json | Set-Content 'm2_matrix_result.json' -Encoding utf8
Write-Host 'saved -> m2_matrix_result.json'
