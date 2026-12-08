# 六个网络的完整结果（含 G5/G6）

## 1. 为什么之前 G5/G6 跑不动，现在可以

| | 之前（稠密） | 现在（稀疏） |
|---|---|---|
| 邻接表示 | `A_csr[U][:,U].toarray()` → $O(U^2)$ | 始终 CSR → $O(E')$ |
| GCN | `torch.bmm(L, X)` 稠密 | `torch.sparse.mm(L, X)` |
| G6 感染 30% 时内存 | $60550^2\times4\text{B}=14$ GB | ~500k 边 ≈ **10 MB** |
| G6 结果 | 跑不动 | **F=0.8935，214 s/epoch** |

另外两项配套改动：
- **快照存 npy**（G6 的 txt 有 $5000\times196591\approx10^9$ token，解析不可行）；
- **特征按需计算**（`--otf 1`；G6 的 npy 特征要 24 GB）。

## 2. 结果

**子图路径（论文方式）**

| 网络 | 节点 | 感染率 | 候选集 U | 无记忆 F | +记忆 F | 随机基线 |
|---|---|---|---|---|---|---|
| G1 Karate | 34 | 45% | 15 | 0.7606 | **0.7906** | 0.194 |
| G2 Jazz | 198 | 51% | 102 | 0.7358 | **0.7455** | 0.197 |
| G3 Facebook | 4039 | 46% | 1866 | 0.7997 | **0.8006** | 0.216 |
| G4 Twitch-ES | 4648 | 53% | 2440 | **0.8248** | 0.8242 | 0.191 |
| G5 Page-Large | 22470 | 29% | 6584 | 0.8848 | — | 0.341 |
| G6 Gowalla | 196591 | 31% | 60550 | 0.8935 | — | 0.325 |

**全图路径（dense，只能到 G4）**

| 网络 | 无记忆 F | +记忆 F | 随机基线 |
|---|---|---|---|
| Karate | 0.7680 | 0.7666 | 0.088 |
| Jazz | 0.6916 | 0.6850 | 0.101 |
| Facebook | 0.7348 | 0.7403 | 0.100 |
| Twitch-ES | 0.7970 | 0.7908 | 0.100 |

**归一化后 $(F-b)/(1-b)$**

| 网络 | dense | subgraph |
|---|---|---|
| Karate | **0.746** | 0.703 |
| Jazz | 0.657 | 0.671 |
| Facebook | 0.705 | 0.744 |
| Twitch-ES | 0.774 | 0.784 |
| Page-Large | — | 0.825 |
| Gowalla | — | **0.842** |

## 3. 运行开销

| 网络 | 子图训练 | 稠密训练 |
|---|---|---|
| Karate | 9 s/epoch | 3 s/epoch |
| Facebook | 24 s/epoch | 20 s/epoch |
| Twitch-ES | 24 s/epoch | 22 s/epoch |
| Page-Large | 44 s/epoch | ✗ 卡死 |
| Gowalla | 214 s/epoch | ✗ 不可能 |

## 4. 必须写进论文的三个坑

**① 大网络的 F 高，主要来自"候选集里源占比高"**

G5/G6 的感染率 30% 左右，源占候选 **32~34%**；而 Facebook 只有 22%。
随机基线从 0.10（全图）涨到 0.34（G5）——所以原始 F 不能跨网络比较，必须同时报归一化值。

**② 源占 10% 是硬约束**

源必须全部被感染 ⇒ 感染率 ≥ 10% ⇒ 候选集 ≥ 源集。
在"低感染率 + 10% 源"的组合下，任务必然简单（感染率 15% 时源占候选 67%，F 直接到 0.945）。
论文 G5/G6 的 F1 只有 0.482/0.509，说明他们的观测窗口落在"感染集远大于源集"的区间。

**③ 两个实现的口径不同，不能直接比绝对值**

dense 在全图 4039 个候选里排名，subgraph 只在感染集里排名。

## 5. 复现

```powershell
# G5
python tools\make_dataset.py --network page_large --out data\bench --target-infected-frac 0.30 --max-gb 3
python tools\train_subgraph_sparse.py --data-root data\bench --dataset Page_large --nodes 22470 --sources 2247 --folds 3 --epochs 2 --batch 4

# G6
python tools\make_dataset.py --network gowalla --out data\bench --target-infected-frac 0.30 --snapshot-format npy --no-features --max-gb 30
python tools\train_subgraph_sparse.py --data-root data\bench --dataset Gowalla --nodes 196591 --sources 19659 --folds 3 --epochs 2 --batch 2 --otf 1
```

## 6. 已知不足

1. G5/G6 只跑了 **3 折 × 2 epoch**（G6 每 epoch 3.5 分钟），与四个小网络的 3 折 × 3 epoch 不完全一致；
2. G5/G6 **没有 dense 对照组**（物理上不可能），只有子图路径；
3. 大网络的特征是**按需计算**的近似（中心性用幂迭代 30 次）；
4. 单种子，没有配对检验。
