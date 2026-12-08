# 多网络支持（论文 Table I 的六个数据集）

## 1. 改了什么

### `tools/make_dataset.py`（重写）

| 能力 | 说明 |
|---|---|
| `--network` | `karate` / `jazz` / `facebook` / `twitch_es` / `page_large` / `gowalla`，各自对应 `data/raw/networks/` 下的原始文件与解析格式（edgelist / gz / csv，Jazz 是 1-based） |
| 源数量 | **默认 10% 节点**（论文设定），可用 `--source-num` 覆盖 |
| `--auto-p` | **按平均度校准传播概率**：`p_eff = p × 43.69 / mean_degree`，以 Facebook（平均度 43.69）为基准。否则稀疏小图（Karate 平均度 4.6）上 p=0.012 几乎不传播 |
| `--snapshot-mode fixed\|random` | `fixed`：播种后 `[skip, skip+4]` 五个等距时刻；`random`：先传播 `--t-max` 步，再随机挑 5 个递增时刻（对齐论文的"随机可用时间戳"） |
| `--source-mode` | `uniform` / `degree` / `persistent`（之前做源分布实验用的） |
| `--max-gb` | 特征数组内存上限（默认 0.8 GB），超过直接拒绝并说明原因 |
| 输出 | `<out>/<Network>/` 放三个 txt；`<out>/` 放 `static_Feas_<net>.npy`、`static_Feas_<net>_4567.npy`、`Dice_<net>.npy`、`modelpara_<net>.pth`（按网络分文件，互不覆盖） |

### `main.py`

新增三个环境变量与按网络命名的数据文件：

```python
args.dataset      = os.environ.get('FGSSI_DATASET', args.dataset)
args.network_verNum = int(os.environ.get('FGSSI_NUM_NODES', ...))
args.source_num     = int(os.environ.get('FGSSI_SOURCE_NUM', ...))
_NET = args.dataset.lower()   # static_Feas_<net>.npy / Dice_<net>.npy / modelpara_<net>.pth
```

## 2. 验证结果

| 网络 | 节点 | 边 | 源(10%) | 生成耗时 | 训练冒烟 |
|---|---|---|---|---|---|
| Karate | 34 | 78 | 3 | 2 s | 2 折 × 3 epoch → **F 0.779 / 0.763** |
| Jazz | 198 | 2742 | 20 | 2 s | — |
| Facebook | 4039 | 88234 | 404 | （已有数据） | 见以往实验 ~0.80 |
| Twitch-ES | 4648 | 59382 | 465 | 7 s | 2 折 × 1 epoch → **F 0.743 / 0.760**（73 s） |
| Page-Large | 22470 | 170823 | 2247 | ✗ 被拦截 | dense 邻接需 2 GB，训练必然 OOM |
| loc-Gowalla | 196591 | 950327 | 19659 | ✗ 被拦截 | 特征数组 14.6 GB |

拦截时的报错是明确的：

```
特征数组约 1.7 GB 超过上限 0.8 GB：该网络需要稀疏/子图方案，当前 dense 版模型不支持
```

## 3. 怎么用

```powershell
# 1) 生成数据（每个网络独立）
python tools/make_dataset.py --network karate --out data/bench
python tools/make_dataset.py --network jazz   --out data/bench
python tools/make_dataset.py --network twitch_es --out data/bench

# 2) 训练
$env:FGSSI_DATA_ROOT='data/bench'
$env:FGSSI_DATASET='Karate'        # 目录名，首字母大写
$env:FGSSI_NUM_NODES='34'
$env:FGSSI_SOURCE_NUM='3'
$env:FGSSI_FOLDS='2'; $env:FGSSI_EPOCHS='3'
python main.py
```

生成脚本结束时会直接打印这四行设置，复制粘贴即可。

## 4. 两个需要知道的行为

**① `--snapshot-mode random` 的窗口要调小才合理**

默认 `--t-max 20` 在 Karate 上会传播到 94% 感染，源被稀释到几乎没有信号：

```
t0=0.276 t1=0.525 t2=0.733 t3=0.870 t4=0.944
```

建议 `--t-max 8~10`，让最后一个快照落在 40%~60% 感染区间——这才接近论文的口径
（论文 F1 0.52~0.71，说明源被稀释但没消失）。

**② 大网络需要另一套实现**

论文对 G5/G6 用的是**感染子图抽取**（只对已感染节点连边建图）。当前 `dataReader` 建的是
`V×V` 稠密邻接 + 稠密 Dice + `A_hat`，节点数一大就爆内存。要支持 Page-Large / Gowalla，需要：

1. 邻接与 Dice 改稀疏（scipy csr / torch.sparse）；
2. GCN 的 `L @ support` 改成稀疏矩阵乘；
3. 每样本按快照抽感染子图，模型在子图上前向（论文的做法）。

这是一个独立的工程任务，约 1–2 天。
