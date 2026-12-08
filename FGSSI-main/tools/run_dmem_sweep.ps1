$ErrorActionPreference = 'Continue'
# d_mem sweep on Facebook: how far can the 8-dim memory be compressed?
$py = 'C:\Users\user\.conda\envs\TGASI\python.exe'
$env:PYTHONIOENCODING = 'utf-8'
Set-Location 'D:\project\FGSSI-main'

foreach ($d in @(1, 2, 4)) {
    Write-Host ("=== Facebook  d_mem={0} ===" -f $d)
    & $py tools\train_subgraph.py --data-root data --dataset Facebook --nodes 4039 --sources 404 `
        --folds 2 --epochs 2 --memory 1 --mem-dim $d 2>&1 | Select-String -Pattern 'MEAN_TEST_F|记忆置零' | Out-Host
}
Write-Host 'SWEEP DONE'
