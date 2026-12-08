$ErrorActionPreference = 'Continue'
# Feature / memory ablation ladder
#   n_feat=2 : only 2-dim state one-hot        (no handcrafted augmentation)
#   n_feat=8 : 2 + 2 relative + 4 absolute     (handcrafted augmentation)
#   memory=1 : short-term memory on top
$py = 'C:\Users\user\.conda\envs\TGASI\python.exe'
$env:PYTHONIOENCODING = 'utf-8'
Set-Location 'D:\project\FGSSI-main'

$cfg = @(
    @{ net = 'Karate';    nodes = 34;   sources = 3;   root = 'data\bench' },
    @{ net = 'Jazz';      nodes = 198;  sources = 20;  root = 'data\bench' },
    @{ net = 'Facebook';  nodes = 4039; sources = 404; root = 'data' },
    @{ net = 'Twitch_es'; nodes = 4648; sources = 465; root = 'data\bench' }
)

foreach ($nf in @(2, 8)) {
  foreach ($mem in @(0, 1)) {
    if ($nf -eq 8 -and $mem -eq 0) { continue }   # already measured
    if ($nf -eq 8 -and $mem -eq 1) { continue }   # already measured
    foreach ($c in $cfg) {
        Write-Host ("=== {0}  n_feat={1} memory={2} ===" -f $c.net, $nf, $mem)
        & $py tools\train_subgraph.py --data-root $c.root --dataset $c.net --nodes $c.nodes --sources $c.sources --folds 3 --epochs 3 --n-feat $nf --memory $mem 2>&1 | Select-String -Pattern 'MEAN_TEST_F'
    }
  }
}
Write-Host 'LADDER DONE'
