# 模型说明文档（完整版）

> 覆盖基础 FGSSI 管线 + 全部自研模块。所有维度/公式与代码一致。

## 0. 总览

```
输入：5 个快照（每节点感染状态 0/1）× 一张静态图
        │
        ▼
┌─ 编码器（每个时间步 t）─────────────────────────────┐
│  8 维特征 ──┬─ GCN(2→1)      ──► 1 维              │
│             └─ A_hat 传播(8)  ──► 8 维              │
│        concat ──► 9 维编码                          │
└────────────────────────────────────────────────────┘
        │   （可选模块插在这里）
        ▼
   时序骨干：GRU(9→2×双向×3层→4)  或  Transformer(T 维)
        │
        ▼
   GAT 时序注意力(5×5) ──► 每节点 2 类（源/非源）
        │
        ▼
   top-K 命中率 F@K
```

## 1. 输入

- **图**：无向静态图 $G=(V,E)$，邻接 $A$（稀疏 CSR）。
- **快照**：$S \in \{0,1\}^{T \times N}$，$T=5$，$S_{t,i}=1$ 表示节点 $i$ 在 $t$ 时刻已感染。
- **源标签**：每样本 $K$ 个源节点（论文设定 $K = 10\% \times N$，Facebook 上 $K=404$）。

## 2. 8 维输入特征

| 通道 | 名称 | 定义 |
|---|---|---|
| 0 | 状态·未感染 | $1 - S_{t,i}$ |
| 1 | 状态·已感染 | $S_{t,i}$ |
| 2 | 相对感染率 | 已感染邻居数 / 度数 |
| 3 | 相对未感染率 | $1 -$ 通道2 |
| 4 | 度数(归一) | $d_i / \max d$ |
| 5 | 特征向量中心性 | 幂迭代 30 次 |
| 6 | 绝对感染数 | 已感染邻居数 / $\max d$ |
| 7 | 绝对未感染数 | $(d_i -$ 已感染邻居数$) / \max d$ |

其中"已感染邻居数" = $A \cdot S_{:,t}$（图上传播一次）。

## 3. 编码器（每时间步）

$$h_t^{\text{gcn}} = \text{ReLU}\big(\hat A\, \text{Linear}_{2\to16}(S_t)\big) \to \text{Linear}_{16\to1}$$

$$\hat A = D^{-1/2}(A+I)D^{-1/2}$$

$$h_t^{\text{prop}} = \hat A \cdot \text{feat}_t \in \mathbb{R}^8$$

$$\text{enc}_t = \big[h_t^{\text{gcn}};\ h_t^{\text{prop}}\big] \in \mathbb{R}^9$$

## 4. 时序骨干

### GRU（默认）
$$\text{seq} = [\text{enc}_0,\dots,\text{enc}_4],\qquad \text{GRU}(\text{hidden}=2,\ \text{layers}=3,\ \text{bidirectional}) \to \mathbb{R}^4$$

### Transformer（可选）
时间维做自注意力，`mean-pool` 后投影。**注意：在 19.6 万节点的 Gowalla 上 Transformer 会因 kernel 限制崩溃，GRU 可正常运行。**

## 5. GAT 时序注意力

对每个节点，把 5 个时刻的 4 维表示做多头注意力（4 头）：
$$z_i = \text{GAT}\big([\text{enc}_i^0,\dots,\text{enc}_i^4]\big) \in \mathbb{R}^2$$

最终 $P(\text{源}) = \text{softmax}(z_i)$。

## 6. 损失函数

加权二分类交叉熵 + 概率回归：

$$\mathcal{L} = \sum_i \Big[ w_I\, y_i\log p_I + w_S\,(1-y_i)\log p_S \Big] + 2\cdot\text{MSE}(\hat p_{\text{gcn}}, y)$$

$$w_S = K/N,\quad w_I = 1 - w_S$$

## 7. 自研模块

### 7.1 短时记忆 STM（`NodeShortTermMemory`）

```python
m_t = GRUCell(concat[x_t, m_{t-1}], m_{t-1})     # 沿时间累积轨迹
M   = LayerNorm(stack(m_t))                       # (T,N,8)
g   = sigmoid(Linear(concat[x, M]))               # 逐节点门控
out = g * M                                       # 8 维，拼进 GRU 输入 → 17 维
```

- 657 参数（d_mem=8）；
- **有效秩仅 1.38**：8 维可无损压到 1 维；
- 消融：训练后置零掉 1.7~19.5 点，但重新训练不加它也能到同样精度 → **推理期捷径，非信息增量**。

### 7.2 长期记忆 LTM（`LongTermMemory`）

```python
# 写：训练时按 batch 累计平均（无梯度）
stats = [源频率, 平均首次感染时刻, 末态感染率]     # (N,3)
count = 参与统计的 episode 数
# 读：
h = MLP(concat[stats, log1p(count)])              # (N,8)
out = gate(current_repr) * h                       # 残差注入
```

- **有效条件**：源分布存在"稳定且特征不可见的节点级偏差"。
  实测（3 折 × 12 epoch，Facebook）：

| 分布 | 无 LTM | 有 LTM | 增益 | 结论 |
|---|---|---|---|---|
| drift | 0.797 | 0.877 | **+8.0** | ✅ 真增益 |
| persistent | 0.802 | 0.862 | **+5.9** | ✅ 真增益 |
| community | 0.822 | 0.822 | −0.03 | ❌ 加速假象 |
| region | 0.786 | 0.776 | −0.99 | ❌ 加速假象 |
| uniform / degree | — | — | 0 | 无偏差可用 |

- **这是唯一经收敛检验的正增量模块。**

### 7.3 智能体通信 + 马尔科夫平衡（`agentcomm/`）

```python
# 每时间步：
h   = MLP(feats_t)                                  # 智能体状态 (N,8)
W   = softmax_topk( judge([h_i, h_j]) )              # 两两判断"该不该传"
b   = (1-α)·h + α·W·b   （迭代 rounds 轮）           # 马尔科夫平衡，α<1
H10 = MLP( STM_GRU([b_0..b_T]) , b_T )               # 1 维，带 skip
tok = [8 特征, 1 传播, H10] → Transformer
```

- **通信图与社交图重叠 0%**（全新结构）；
- 平衡态单独读出 F=0.7966（随机 0.10）；
- 但主指标不涨（0.8020 vs 0.8021）——信息冗余；
- 判断器需**辅助监督** $\mathcal{L}_{aux}(b^*,y)$ 才能获得梯度。

### 7.4 特征协商（`FeatureVote`）

每智能体对 8 个特征发表意见，沿图做 DeGroot 协商，收敛成特征权重后加权输入。
- 权重收敛到"状态位最重要"（正确但无信息量）；
- 精度 −0.3（无增益）。

## 8. 实验结果总账

| 模块 | 精度增量 | 备注 |
|---|---|---|
| LTM（隐藏源分布） | **+5.9 ~ +8.0** | ✅ 唯一有效 |
| STM 8→1 压缩 | ±0.0 | 无损（工程价值） |
| 稀疏子图 | 0 | 让 G6 可跑（14 GB→10 MB） |
| 模型压缩（GRU） | −0.1~−1.3 | 参数 −87%、时间 −56% |
| STM / Transformer / 智能体通信 / 特征协商 / 再排序 | ±0.0 | 信息冗余，无增量 |

## 9. 环境与运行

```powershell
# 环境：conda TGASI（py3.9 + torch2.1.0+cu121）
# 数据生成
python tools\make_dataset.py --network facebook --out data\bench_ltm\drift --source-mode drift

# 训练
$env:FGSSI_DATA_ROOT='data\bench_ltm\drift'; $env:FGSSI_DATASET='Facebook'
$env:FGSSI_NUM_NODES='4039'; $env:FGSSI_SOURCE_NUM='404'
$env:FGSSI_FOLDS='3'; $env:FGSSI_EPOCHS='12'
$env:FGSSI_LTM='1'; $env:FGSSI_MEMORY='0'; $env:FGSSI_BACKBONE='gru'
python main.py
```

## 10. 关键代码位置

| 模块 | 文件 |
|---|---|
| GCN / GAT / STM / LTM / AgentConsensus | `model.py` |
| 训练主流程 | `main.py` |
| 数据读取 | `dataReader.py` |
| 智能体通信层（独立包） | `agentcomm/` |
| 数据生成 | `tools/make_dataset.py` |
