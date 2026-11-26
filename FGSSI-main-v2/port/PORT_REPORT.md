# 移植报告：FGSSI 侧改动 → ISOLATION（swaglink）代码

日期：2026-11-25　数据集：Karate　架构：GCN(4→32→1) → Transformer(1→8) → GAT(8→2)

---

## 0. 结论速览

| 项 | 状态 |
|---|---|
| 代码移植 | ✅ 完成，只改 3 个文件（`dataLodaer.py` / `model.py` / `main.py`） |
| 能否跑通 | ✅ `exit 0`，2 折 × 10 epoch 用时 109 s，无 traceback |
| 时序通道修复 | ✅ 已生效（T1..T4 取各自真值） |
| 神经记忆模块 | ✅ 已接入（657 参数，残差注入），但**在 Karate 上没有收益** |
| 外部通道注入 | ✅ 已验证（`extra channels: 1`，GCN 输入 4→5） |
| agent 工具链 | ✅ 已参数化，可对 Karate 跑通（选算子→评测→写记忆） |
| **能否用于验证效果** | ❌ **不能**：Karate 上模型处于随机水平，且指标被 ×3.2 放大 |

---

## 1. 最重要的发现：Karate 上模型根本没学到东西

### 1.1 指标被放大了 3.2 倍

`main.py` 里打印的 F 是 `F_score_total*3.2 / n_samples`。而 `F_score_computation`
真实含义是 **top-`source_num` 命中率**。Karate 有 34 个节点、每个样本 **3 个源**（不是 10），
随机猜 top-10 的期望 ≈ 10×3/34/3 = **0.294**；乘 3.2 后 ≈ **0.94**。

实测打印 0.9523 → 真实 F ≈ **0.2976**，与随机 0.294 只差 0.004。
**屏幕上的 0.95 是人工系数造出来的，不是模型能力。**

### 1.2 任务本该是"送分题"

检查数据后发现：**标签就是 t0 的感染集合**（重合度 1.000），而 t0 快照本身就在输入里
（`adj_features_T0` 的 one-hot 通道）。也就是说，一个正常工作的模型应该能接近 F=1.0。

但实测（2 折 × 10 epoch）：

| 配置 | 折1 | 折2 | 真实 F（÷3.2） |
|---|---|---|---|
| lr=1e-4（原默认） | 0.9139 | 0.9587 | 0.286 / 0.300 |
| lr=1e-3 | 0.9024 | 0.9523 | 0.282 / 0.298 |
| lr=1e-2（放大 100 倍） | 0.9139 | 0.9523 | 0.286 / 0.298 |

**换 lr 完全没用，始终停在随机水平。** 说明问题不在超参，而在更深处
（疑似 loss 或特征-标签对齐；例如 `GCN.loss` 的加权排序损失在 3 个源上可能几乎不产生梯度，
或 `features_T{T}[:, :, 1:3]` 与快照状态没有对齐）。这需要单独排查，**不属于移植工作**。

### 1.3 这解释了所有"改不动"的现象

1. 时序修复、记忆模块都没有提升——本来就在随机水平；
2. 折 2 反复直接崩到 F=0——欠定训练；
3. 作者把 Karate/Jazz/Facebook 并列注释，Karate 更像是**冒烟测试用的小图**。


---

## 2. 改了什么（3 个文件）

### `dataLodaer.py` —— 时序通道修复

```python
# 原来：T1..T4 全部复制 T0，模型只看到第一个时刻
self.features_T1 = copy.deepcopy([data['features_T0'][i] for i in self.idx])
# 现在：各自时刻的真值
self.features_T1 = copy.deepcopy([data['features_T1'][i] for i in self.idx])
```

### `model.py` —— 新增 `NodeShortTermMemory`

- `GRUCell(in_dim+d_mem → d_mem)`：沿 5 个时刻递推，累积每个节点的"轨迹状态"；
- 逐节点门控 `sigmoid(MLP([x, M]))`：决定这段记忆有多少进入分类头；
- `LayerNorm`：稳定不同时刻的记忆尺度；
- **门控偏置初始化为 -2**（`sigmoid(-2)≈0.12`）：训练初期记忆几乎不生效。

### `main.py` —— 三件事

1. **环境变量开关**（不动 `args.py` 也能跑实验）：

   | 变量 | 作用 |
   |---|---|
   | `FGSSI_FOLDS` / `FGSSI_EPOCHS` | 折数 / 轮数 |
   | `FGSSI_DEVICE` | `cuda` / `cpu` |
   | `FGSSI_MEMORY` / `FGSSI_MEM_DIM` | 记忆模块开关 / 维度 |
   | `FGSSI_EXTRA_NPY` | 外部增量通道 npy |

2. **外部通道注入**：支持 `(N,V)` / `(N,V,k)` / `(N,T,V,k)` 三种形状，拼到 `features_T{T}` 末尾，
   `GCN(in_features=4+extra)` 自动适配。

3. **记忆模块接入**：`pred = pred + MEMORY(data[3])`（**残差相加**，不改变 GAT 输入维）。

> 为什么用残差而不是拼接：实测拼接版（GAT 输入 8→16）在 Karate 上把 F 从 0.91 打到
> **0.31/0.12**；改成残差 + 门控小初始值后恢复到 0.80/0.73，稳定得多。

---

## 3. 验证记录（2 折，Karate）

| 配置 | 折1 | 折2 | 均值 | 说明 |
|---|---|---|---|---|
| 原始代码，10 epoch | 0.9523 | 0.9523 | 0.9523 | 打印值；真实 F≈0.2976 |
| + 时序修复，10 epoch | 0.9139 | 0.9587 | 0.9363 | 无明显差异（本就在随机水平） |
| + 时序修复，5 epoch | 0.9472 | 0.8339 | 0.8906 | |
| + 时序修复，3 epoch | 0.9478 | 0.0000 | 0.4739 | **折 2 崩到 0** |
| + 时序修复，2 epoch | 0.9248 | 0.0000 | 0.4624 | **折 2 崩到 0** |
| + 记忆（3 epoch） | 0.7322 | 0.8954 | 0.8138 | 折 2 没崩，但整体仍在随机附近 |
| + 记忆（5 epoch） | 0.7270 | 0.9498 | 0.8384 | |
| + 随机通道（5 epoch） | 0.9517 | 0.0186 | 0.4852 | 通道注入路径已验证 |

**折 2 反复崩到 F=0** 说明训练本身不稳定（自定义 ranking loss + lr=1e-4 + 小图）。

---

## 4. agent 工具链适配

原来的 `agent/` 写死了 Facebook（4039 节点、`data/Facebook/...`）。现在全部改成环境变量：

| 变量 | 含义 | Karate 取值 |
|---|---|---|
| `AGENT_ROOT` | 数据根目录 | `D:\project\FGSSI-main\port` |
| `AGENT_DATASET` | 数据集名 | `Karate` |
| `AGENT_NODES` / `AGENT_SAMPLES` / `AGENT_T` | 节点数 / 样本数 / 时刻数 | 34 / 1000 / 5 |
| `AGENT_CODE_DIR` | 目标 `main.py` 所在目录 | `port\code` |
| `AGENT_CWD` | 子进程工作目录（`./data` 相对它） | `port` |

实测（2 轮，`--no-llm`）：

```
nodes=34 edges=78 snapshots=(1000, 5, 34)
channel first_inf_time  shape=(1000, 5, 34)  0.7 MB
F=0.5568  delta=-0.3338  folds=[0.935, 0.0]
```

链路完整（选算子 → 算通道 → 真训练 → 写记忆），但**数值无意义**（折 2 崩到 0）。
记忆文件已按数据集隔离：`data/agent_memory_Karate.json`。

---

## 5. 如何同步到 ISOLATION

沙箱不允许写 `D:\project\SWAG-LINK`，所以移植结果在 `FGSSI-main\port\code`：

```powershell
cd D:\project\FGSSI-main\port
.\apply_to_repo.ps1            # 自动备份到 swaglink/code/.backup_<时间戳>/
cd D:\project\SWAG-LINK
git status                     # 应只有 3 个文件变化
git add -A
git commit -m "port: temporal fix + neural short-term memory + extra-channel injection"
git push
```

回滚：`git checkout -- swaglink/code` 或从备份目录拷回。

---

## 6. 验证运行方式

```powershell
cd D:\project\FGSSI-main\port

# 基线（时序修复，不加记忆）
$env:FGSSI_FOLDS='2'; $env:FGSSI_EPOCHS='10'; $env:FGSSI_MEMORY='0'
python code\main.py

# 加记忆
$env:FGSSI_MEMORY='1'; $env:FGSSI_MEM_DIM='8'
python code\main.py

# 加外部通道
$env:FGSSI_EXTRA_NPY='...\ch_xxx.npy'
python code\main.py
```

---

## 7. 遗留问题与建议（按优先级）

| 优先级 | 事项 | 说明 |
|---|---|---|
| **P0** | **查清 Karate 为何停在随机水平** | 标签=t0 感染集、任务本该送分，但三档 lr 都无效。建议先打印 `pred` 的分布（是否全 0.5）、检查 `GCN.loss` 是否在 3 个源上几乎无梯度 |
| **P0** | **去掉/注明 `*3.2`** | 现在任何结果都会被放大 3.2 倍，投稿会被审稿人抓住 |
| **P0** | **换 Facebook 验证** | Karate 测不出差异。port 里没有拷 Facebook 数据（10 GB），需要你自己放一份到 `port/data/Facebook` |
| P1 | 训练不稳定（折 2 崩到 0） | 与上一条同源，先定位"不学习"再谈稳定性 |
| P1 | 记忆模块需要重新调参 | 当前沿用 `args.lr=1e-4`；记忆分支可能需要更大的 lr（如 1e-3） |
| P2 | 把 `agent/`、`tools/`、`docs/` 也一并放进仓库 | 这次只移植了 3 个模型侧文件 |
| P2 | 补 README / LICENSE | 仓库目前仍无许可 |
