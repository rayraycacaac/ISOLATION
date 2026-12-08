# tf/：把主干换成 Transformer（实验版）

> 只动**时序建模部分**：`GRU(逐节点) + GAT(5 时刻注意力)` → `TemporalTransformer`。
> GCN 与图传播分支保持不动（空间聚合仍由它们负责）。

## 1. 结构

```
x (B,5,4039,9)  ──►  Linear(9→d) + 可学习时间位置编码
                ──►  TransformerEncoder(2 层, 4 头, d=32)   在 T 维做自注意力
                ──►  对 T 做 mean-pool
                ──►  Linear(d→2) + softmax  ──►  (B,2,4039)
```

与原实现的两个关键差别：

1. 原 GAT 的最后一行是 `F.softmax(out_[:, 0, :], dim=1)` —— **只用了 t=0 一个槽位**；
   现在对 5 个时刻做池化。
2. 原 `GRU(9→4) + GAT(4→2)` 只有 396 个参数；Transformer 版 754~17,698 个。

## 2. 踩过的坑（重要）

第一版分类头直接输出 **logits**，但 `weight_loss` 是对 `pred` 直接取 `log` 的（原 GAT 输出的是 softmax 概率），
于是 `log(负数)` → **loss 变成负数**（-150 / -1405），训练完全错。必须：

```python
return F.softmax(logits, dim=-1).reshape(B, N, -1)
```

## 3. 结果（2 折，FC 特征 = 时序修复后的 9 维输入）

| 训练轮数 | 基线 GRU+GAT | **TemporalTransformer** | Δ |
|---|---|---|---|
| 1 epoch | 0.7175 | **0.7948** | **+7.7** |
| 3 epoch | 0.7212 | **0.8017** | **+8.1** |
| 5 epoch | — | 0.8019 | — |
| 8 epoch | 0.7967 | **0.8019** | +0.5 |

**容量对照（8 epoch，同一架构只改宽度/深度）**

| 配置 | 参数量 | 测试 F |
|---|---|---|
| d=8, 1 层 | **754** | 0.8018 |
| d=16, 1 层 | 2,530 | 0.8022 |
| d=32, 2 层 | 17,698 | 0.8019 |

→ **参数量差 23 倍，结果一样**。收益来自"注意力 + 时序池化"这个结构，不是容量。

## 4. 结论

- **可行**：代码跑通、形状正确、比原架构快（测试 0.089 s/iter vs 0.15）。
- **有提点，但主要体现在收敛速度**：1 个 epoch 就到 0.795，基线要 8 个 epoch 才到 0.797。
- **上限基本没变**（0.802 vs 0.797）：说明**瓶颈不在时序建模**，而在输入信息本身。
  这与之前的结论一致——手工特征通道、记忆模块的增益都在 ±2 点内。

## 5. 运行

```powershell
cd D:\project\FGSSI-main          # 必须在这个目录下跑，main.py 用相对路径 ./data/

$env:FGSSI_FOLDS='2'; $env:FGSSI_EPOCHS='3'; $env:FGSSI_MEMORY='0'
python tf\main.py

# 容量对照
$env:FGSSI_TF_DIM='8'; $env:FGSSI_TF_LAYER='1'
python tf\main.py
```

环境变量：`FGSSI_TF_DIM` / `FGSSI_TF_LAYER` / `FGSSI_FOLDS` / `FGSSI_EPOCHS` /
`FGSSI_MEMORY` / `FGSSI_EXTRA_NPY`（与原仓库一致）。

## 6. 还没验证的

1. 只有 2 折；10 折复核才能定论（尤其 8 epoch 的 +0.5 是噪声级）。
2. 没做 10 折 20 epoch 的完整协议对照（基线在该协议下 fold1 = 0.8012）。
3. 时序池化只试了 mean，没试 CLS token / attention pooling。
4. 与记忆模块一起用的组合没测。
