$ErrorActionPreference = 'Continue'
# G5 / G6 with short-term memory enabled (same protocol: 3 folds x 2 epochs)
$py = 'C:\Users\user\.conda\envs\TGASI\python.exe'
$env:PYTHONIOENCODING = 'utf-8'
Set-Location 'D:\project\FGSSI-main'

Write-Host '=== G5 Page-Large + memory ==='
& $py tools\train_subgraph_sparse.py --data-root data\bench --dataset Page_large --nodes 22470 --sources 2247 --folds 3 --epochs 2 --batch 4 --memory 1 2>&1 | Out-Host

Write-Host '=== G6 Gowalla + memory ==='
& $py tools\train_subgraph_sparse.py --data-root data\bench --dataset Gowalla --nodes 196591 --sources 19659 --folds 3 --epochs 2 --batch 2 --otf 1 --memory 1 2>&1 | Out-Host

Write-Host 'MEMORY LARGE DONE'
