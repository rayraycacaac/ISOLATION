$ErrorActionPreference = 'Continue'
# G5 / G6: sparse infected-subgraph training (dense is impossible at this scale)
$py = 'C:\Users\user\.conda\envs\TGASI\python.exe'
$env:PYTHONIOENCODING = 'utf-8'
Set-Location 'D:\project\FGSSI-main'

Write-Host '=== G5 Page-Large (22470) ==='
& $py tools\train_subgraph_sparse.py --data-root data\bench --dataset Page_large --nodes 22470 --sources 2247 --folds 3 --epochs 2 --batch 4 2>&1 | Out-Host

Write-Host '=== G6 Gowalla (196591) ==='
& $py tools\train_subgraph_sparse.py --data-root data\bench --dataset Gowalla --nodes 196591 --sources 19659 --folds 3 --epochs 2 --batch 2 --otf 1 2>&1 | Out-Host

Write-Host 'LARGE MATRIX DONE'
