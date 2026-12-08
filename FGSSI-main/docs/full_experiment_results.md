# 完整实验结果（论文式感染子图 + 8 维特征 + 8 维短时记忆）

## 1. 协议

| 项 | 值 |
|---|---|
| 数据 | 自建基准：Karate(34) / Jazz(198) / Facebook(4039) / Twitch-ES(4648) |
| 源数量 | 10% 节点（Karate 3、Jazz 20、Facebook 404、Twitch-ES 465） |
| 特征 | **8 维**：2 状态 one-hot + 2 相对感染率 + 4 绝对特征（度/中心性/绝对感染数/未感染数） |
| 短时记忆 | `d_mem=8`，拼在 9 维编码（8 特征 + 1 GCN）之后 → GRU/Transformer 输入 17 维 |
| 评测 | 3 折 × 3 epoch，F = top-K 命中率 |
| 两种实现 | `dense`（全图 V×V）/ `subgraph`（论文式：每快照感染节点诱导子图） |

## 2. 原始 F（3 折均值）

| 网络 | dense 无记忆 | dense +记忆 | subgraph 无记忆 | subgraph +记忆 |
|---|---|---|---|---|
| Karate | 0.7680 | 0.7666 | 0.7606 | **0.7906** |
| Jazz | 0.6916 | 0.6850 | 0.7358 | **0.7455** |
| Facebook | 0.7348 | 0.7403 | 0.7997 | **0.8006** |
| Twitch-ES | 0.7970 | 0.7908 | **0.8248** | 0.8242 |

## 3. 关键：原始 F 不能直接比

子图路径把候选集从 V 缩到"感染过的节点" U，随机基线因此不同：

| 网络 | dense 随机基线 K/V | subgraph 随机基线 K/\|U\| |
|---|---|---|
| Karate | 0.088 | 0.194 |
| Jazz | 0.101 | 0.197 |
| Facebook | 0.100 | **0.217** |
| Twitch-ES | 0.100 | 0.191 |

所以 Facebook 上 subgraph 的 0.7997 与 dense 的 0.7348 **不是同一把尺子**。
用归一化分数 $\frac{F-b}{1-b}$ 重新比较：

| 网络 | dense 无记忆 | dense +记忆 | subgraph 无记忆 | subgraph +记忆 |
|---|---|---|---|---|
| Karate | **0.746** | 0.744 | 0.703 | 0.740 |
| Jazz | 0.657 | 0.650 | 0.671 | **0.683** |
| Facebook | 0.705 | 0.711 | 0.744 | **0.745** |
| Twitch-ES | 0.774 | 0.768 | **0.784** | 0.783 |

## 4. 三条结论

**① 归一化之后，两种实现基本打平（差 ≤0.04）**

- subgraph 在 Facebook（+0.039）、Jazz（+0.014）、Twitch（+0.010）略优；
- dense 在 Karate 上反而更好（+0.043）。

说明"感染子图"主要改变的是**问题规模与候选集**，而不是模型能力——这也解释了为什么论文能在 G5/G6 上跑（子图把规模砍掉了）。

**② 短时记忆只在最小网络上有效**

| 网络 | 记忆带来的归一化增益 |
|---|---|
| Karate（34 节点） | **+0.037** |
| Jazz（198） | +0.012 |
| Facebook（4039） | +0.001 |
| Twitch-ES（4648） | −0.001 |

与之前的判断一致：**记忆是"样本/信息不足时的补偿"，网络一大，主干自己就能拟合**。

**③ 所有方法最终都落在同一区间**

归一化后 12 个格子全在 **0.65~0.79**，跨度小于网络之间的差异（Karate 0.70 vs Twitch 0.78）。
这再次支持"瓶颈在信息而非结构"。

## 5. 复现

```powershell
# 子图路径（论文方式）
python tools/train_subgraph.py --data-root data/bench --dataset Facebook --nodes 4039 --sources 404 \
       --folds 3 --epochs 3 --memory 1

# 全图路径
$env:FGSSI_DATA_ROOT='data'; $env:FGSSI_DATASET='Facebook'
$env:FGSSI_NUM_NODES='4039'; $env:FGSSI_SOURCE_NUM='404'
$env:FGSSI_FOLDS='3'; $env:FGSSI_EPOCHS='3'; $env:FGSSI_MEMORY='1'
python main.py

# 一次性跑完 16 组
powershell -NoProfile -File tools\run_matrix2.ps1
```

## 6. 限制

1. **3 折 × 3 epoch**，单种子；差异 <0.01 的部分不可信（需 10 折 + 配对检验）；
2. 子图脚本**没有 Dice 项**（dense 路径有），两者不是完全同构；
3. 只跑了 4 个网络；Page-Large / Gowalla 仍需"低感染率"生成（`--max-infected-frac`，未实现）；
4. 归一化用的基线是**理论上限**（随机猜的期望命中率），实际每折基线会有波动。
