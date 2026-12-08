# 按 FGSSI 论文实现的"感染子图"训练路径

论文原文（p.4308）：

> "for each snapshot $\mathcal{G}=(V,E,Y)$ in a topology network $G=(V,E)$, we construct a subgraph
> $G'=(V',E')$ where $V'=\{v_i\in V\mid Y(v_i)=1\}$ is the set of infected nodes,
> $E'=\{(u,v)\in E\mid u,v\in V'\}$ ... **without evaluating the uninfected nodes**."

## 1. 实现

**数据层（`dataReader.py`）**

- 邻接矩阵改为 **scipy CSR**（不再建 $V\times V$ 稠密矩阵）；
- 只有节点数 ≤ 6000 时才额外构建稠密副本（供旧的 dense 管线使用），大图只保留 CSR。

**子图路径（`tools/train_subgraph.py`）**

1. 每个样本取 $U=\bigcup_t V'_t$（感染单调 ⇒ $U=V'_{T-1}$）作为候选节点集；
2. 每个时刻 $t$，把 $A$ 限制在 $V'_t\times V'_t$ 上得到 $A_t$（不在 $V'_t$ 的行/列置 0，等价于不参与消息传递）；
3. GCN 与图传播都在 $A_t$ 上做：$\hat A_t=D^{-1/2}(A_t+I)D^{-1/2}$；
4. 只在 $U$ 内打分，取 top-$K$（$K$ = 真实源数）；
5. 因此随机基线变为 $K/\lvert U\rvert$（论文口径，Facebook 上约 0.217 而不是 0.10）。

**模型层（`model.py`）**

- `GraphConv.forward_batched(x, A)`：支持每样本一张子图邻接的批量 Laplacian 与消息传递；
- `GCN.forward(data, T_index, adj=None)`：`adj` 为 `(B,N,N)` 时走子图分支；
- `GAT.forward`：节点数由输入决定（原来写死 `args.network_verNum`）。

## 2. 实测

| 网络 | 节点 | 子图规模 U | 每 epoch | 测试 F（1 epoch） |
|---|---|---|---|---|
| Karate | 34 | ~15 | 9 s | 0.705 / 0.689（3 epoch） |
| Twitch-ES | 4648 | ~2400 | 24 s | 0.674 / 0.784 |

对照：同一份 Karate 数据、旧的**全图 dense** 管线，1 epoch 是 0.714 / 0.718。

> ⚠️ 两组数字**不可直接比**：子图脚本目前只用了 2 维状态特征（没有那 6 维静态/动态特征），
> 也没有 Dice 项，候选集还从 34 个缩到了 ~15 个。要做公平对比需要把 8 维特征也搬进子图路径。

## 3. 回归检查

改成稀疏邻接后，原来的 dense 管线在 Facebook 上 **逐位复现**：

```
改之前: F = 0.6943 / 0.7406 (1 epoch, 2 折)
改之后: F = 0.6943 / 0.7406
```

## 4. 对 G5/G6 的意义

内存瓶颈已经解决（邻接不再稠密化）。但还差一步：**感染规模**。

当前的 `--auto-p` 按分支因子校准，会让所有网络都跑到 ~46% 感染。
G6 有 196591 节点，46% = 9 万节点 ⇒ 子图 $90000^2\times4B=32$ GB，仍然不可行。

论文的设定是 "low infection rates"，所以需要：

```
--max-infected-frac 0.02     # 比如约束末快照 ≤2% 节点感染
```

G6 在 2% 时子图 ≈ 3932 节点，子图邻接 62 MB/样本，batch=8 时 496 MB —— 可行。

这一步还没实现（`make_dataset.py` 需要按目标感染比例反解 $p$）。

## 5. 用法

```powershell
python tools/train_subgraph.py --data-root data/bench --dataset Twitch_es \
       --nodes 4648 --sources 465 --folds 2 --epochs 1
```
