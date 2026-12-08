# 长期记忆模块：实现与实测

> 代码：`model.py::LongTermMemory`、`main.py` 三处接线
> 开关：`FGSSI_LTM=1`、`FGSSI_LTM_DIM=8`（默认关闭，不影响原行为）

---

## 1. 它和短时记忆的分工

| | 短时记忆 `NodeShortTermMemory` | **长期记忆 `LongTermMemory`** |
|---|---|---|
| 作用域 | **单个样本内部**的 5 个时刻 | **跨样本**，按节点 id 索引 |
| 状态 | 每个节点一条隐状态轨迹 m_t | 每个节点一行统计表 `stats[N,S]` |
| 何时重置 | 每个 batch 从零开始 | 每个 **fold** 重新建表，训练中累积 |
| 谁写 | 网络自己（可微） | 训练循环（无梯度，累计平均） |
| 读法 | 门控后拼进 GRU 输入 | 门控后**残差**加到节点表示 |

一句话：短时记忆记"这一局怎么打的"，长期记忆记"这个人的历史档案"。

---

## 2. 数据结构

```python
self.register_buffer('stats', torch.zeros(n_nodes, n_stats))   # (4039, 3)
self.register_buffer('count', torch.zeros(n_nodes))            # (4039,)
```

`register_buffer` 的两个好处：跟着 `.to(device)` 走；不参与梯度、不进优化器。

三个统计量（`n_stats=3`）：

| 槽 | 含义 | 取值范围 |
|---|---|---|
| 0 | 该节点成为源的经验频率 | 0~1 |
| 1 | 平均首次被观察到的感染时刻（按 T 归一化） | 0~1 |
| 2 | 末时刻的快照里该节点的感染率 | 0~1 |

---

## 3. 写：累计平均，只在训练时

```python
@torch.no_grad()
def update(self, snapshots, label_hot):
    # snapshots: (B,T,N) 0/1；label_hot: (B,N) 0/1
    t_first = 首次感染时刻(B,N)
    batch_stats = stack([label_hot.mean(0), t_first.mean(0)/T, snapshots[:,T-1].mean(0)], dim=1)  # (N,3)
    c = self.count.unsqueeze(1)
    self.stats.copy_((self.stats * c + batch_stats) / (c + 1.0))   # 累计平均
    self.count.add_(1.0)
```

三个设计点：

1. **累计平均而不是固定 EMA**：`stats_t = (stats_{t-1}·c + x)/(c+1)`。
   冷启动（`c=0`）时第一笔就是原值，不会被 0 拖慢；样本多了自然趋于稳定。
2. **按 batch 更新一次**（不是按样本）：4039 节点 × 32 样本的统计一次算完，几乎零开销
   （实测 189 次 update ≈ 3 epoch × 63 batch）。
3. `@torch.no_grad()` + buffer：这条路径完全不可微，不会污染计算图。

**注意**：`update()` 只在 `train()` 里调用，`mytest()` 里只读不写（见 §5）。

---

## 4. 读：投影 + 逐节点门控 + 残差

```python
def summary(self):                      # (N, d_mem)
    conf = log1p(self.count).unsqueeze(1)                 # 置信度：见过多少 episode
    return self.proj(torch.cat([self.stats, conf], dim=1))

def forward(self, node_repr):           # (B,T,N,C) -> (B,1,N,C)
    h  = node_repr.mean(dim=1)                            # (B,N,C) 当前节点表示
    lt = self.summary()                                   # (N,d)
    g  = self.gate(torch.cat([h, lt.expand(B,-1,-1)], -1))# (B,N,1) 逐节点门控
    return self.out(g * lt).unsqueeze(1)                  # 投回 C 维，沿 T 广播
```

- `count` 用 `log1p` 压缩后作为**置信度**一起喂进去：没见过的节点 `log1p(0)=0`，投影输出接近
  "无信息"，门控也会自动压低 → 冷启动安全；
- 门控偏置初始化为 **-2**（`sigmoid(-2)≈0.12`）：训练初期档案几乎不生效，避免未训练的表污染分类头
  （这个教训来自短时记忆：直接用拼接注入时，Karate 上曾把 F 从 0.91 打到 0.31）；
- 输出**投回 `C` 维做残差相加**，不改变 GAT 的输入维度，因此不需要动下游结构。

---

## 5. 接线（main.py 三处）

```python
# ① 每个 fold 新建空表（关键：折间不共享，避免泄漏）
LTM = LongTermMemory(args.network_verNum, in_dim=4, d_mem=args.ltm_dim).to(args.device) \
    if args.use_ltm else None

# ② 训练：先写，再读
if LTM is not None:
    LTM.update(data[2], labels_mul_hot)   # data[2] 是 (B,T,N) 快照，之前一直没被用到
    pred = pred + LTM(pred)

# ③ 测试：只读，绝不更新
if LTM is not None:
    pred = pred + LTM(pred)
```

顺带说明：`data[2]`（快照张量）在这个仓库里此前**从未被训练/测试使用过**（只在 `collate_batch`
里拼出来），长期记忆正好把它用上了。

## 6. 防泄漏的三道保险

1. **只在 `train()` 里 update**，测试集上表是冻结的；
2. **每个 fold 重建空表**，10 折之间互不影响；
3. 表里存的是**训练样本的统计量**，不是标签本身；且 `count` 随折数增长，测试时只读不增。

> 如果测试时也 update，就等于"在线把测试样本的答案记进档案"，是典型的数据泄漏。
> 这一点在代码里靠"调用位置"保证，没有运行时断言——如果要更严格，可以在 `mytest` 里加
> `assert LTM.count.sum().item() == 训练集更新次数累计`。

---

## 7. 实测结果（2 折，重建数据集）

| 配置 | 3 epoch | 8 epoch |
|---|---|---|
| 基线（无 LTM） | 0.7212 | 0.7966 |
| **+ 长期记忆** | **0.7256**（+0.44） | **0.8008**（+0.42） |

运行日志确认表确实在学：

```
LTM table: updates=189  nodes_seen=4039  mean_source_freq=0.1000
```

- `updates=189` = 63 batch × 3 epoch ✓
- `nodes_seen=4039` = 全部节点都被更新过 ✓
- `mean_source_freq=0.1000` = 404/4039，**正好等于"源均匀随机"的理论值**

## 8. 为什么涨不动：诊断（这是本节最重要的部分）

我在离线数据上直接算了这三个槽与"节点度"的关系（`stats` 是数据集属性，可离线复现）：

| 槽 | 标准差 | 与度的 Spearman |
|---|---|---|
| 0 源频率 | **0.0095**（几乎常数） | — |
| 1 平均首感时刻 | 0.181 | **−0.983** |
| 2 末时刻感染率 | 0.281 | **+0.982** |

而且槽 1 与槽 2 之间相关 **−0.998**——它们本质是同一个量的两种写法。

**结论：这张长期记忆表 ≈ "节点度的非线性变换"**，而度已经是输入特征的第 4 个通道。
信息完全冗余，所以 +0.4 点只是噪声。

槽 0 更是常数（0.067~0.132 的波动纯属 1000 个样本的抽样噪声），
因为 `tools/make_dataset.py` 里源是 `rng.choice(4039, 404)` **均匀随机**抽的。

---

## 9. 让长期记忆真正有用的三个前提

| 前提 | 现状 | 怎么改 |
|---|---|---|
| **源分布有偏好** | 均匀随机 → 槽 0 恒为 0.1 | 模拟器改成按 `degree^α` / 社区 / 影响力前 20% 抽样 |
| **统计量不可由输入推出** | 槽 1/2 与度共线 0.98 | 换成"跨样本才有的信息"：例如该节点在**其他样本**里作为源的频次、被查询次数、模型在历史 episode 上的平均错误率 |
| **表要能表达非线性角色** | 只有 3 个标量槽 | 加一列可学习的角色嵌入（`role_emb[N,d]`，EMA 更新模型隐状态），而不是手工统计 |

换句话说：**模块本身实现是对的（写入/读出/门控/冻结都对），但它记的东西在当前数据上不存在。**
这和之前"手工特征通道无效""记忆模块 +2 但有限"是同一个根因——**数据里没有可记的规律**。

---

## 10. 运行

```powershell
cd D:\project\FGSSI-main
$env:FGSSI_LTM='1'; $env:FGSSI_LTM_DIM='8'
$env:FGSSI_FOLDS='2'; $env:FGSSI_EPOCHS='8'
python main.py
```

启动日志会打印表统计：

```
LTM table: updates=189  nodes_seen=4039  mean_source_freq=0.1000
```

## 11. 尚未实现的部分

1. **可学习的角色嵌入**（`role_emb[N,d]`，用模型隐状态 EMA 更新）——当前只有手工统计槽；
2. **跨数据集迁移**：表按节点 id 索引，换图就失效，需要改成"按结构相似度检索"；
3. **置信度校准**：`count` 只是计数，没有校准成"档案正确率"；
4. **与短时记忆的联合门控**：现在两者各自独立残差相加，没有共享门控。
