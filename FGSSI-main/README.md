# FGSSI + Memory Agent

在 FGSSI（时序源点识别）代码基础上做的工程修复、可复现数据管线、以及一个"记忆增强"的增量智能体原型。

> **来源声明**：`main.py` / `model.py` / `args.py` / `dataReader.py` / `dataLodaer.py`
> 的原始版本来自论文 *FGSSI: A Feature-Enhanced Framework With Transferability for
> Sequential Source Identification*（IEEE TDSC 2025）的公开实现
> <https://github.com/cgao-comp/FGSSI>。本仓库在其之上做了大量修改（见下），
> `agent/`、`tools/`、`docs/` 为新增。

---

## 1. 任务

给定社交网络连续 5 个时刻的感染快照（4039 节点），推断这一轮的源节点集合（404 个，约占 10%）。
指标 **F@404**：按"是源"的概率取 top-404，计算命中真实源的比例（随机基线 ≈ 0.1）。

## 2. 目录

```
main.py / model.py / args.py / dataReader.py / dataLodaer.py   主干
agent/
  ops.py                  9 个传播记忆算子（向量化）
  llm.py                  本地 Ollama 客户端（强制 JSON 解码 + 解析回退）
  memory.py               短期 / 长期记忆
  evaluate.py             子进程评测，解析 F@404
  run_agent.py            智能体主循环
  sweep.py                全算子扫描（4 折 × 3 epoch）
  compare_strategies.py   策略对照（llm / priority / ucb / random / oracle）
tools/
  make_dataset.py         用 SNAP Facebook 图重建同格式数据集
  profile_step.py         单步分段计时
docs/                     设计文档与实验结果
```

## 3. 数据

原始数据仅发布于 Google Drive（本机不可达）。`tools/make_dataset.py` 用 SNAP 官方
Facebook 网络（4039 节点 / 88234 边）+ 独立级联模拟生成**同格式**数据集：

```powershell
python tools/make_dataset.py --p 0.012 --skip 1
```

产出 `data/Facebook/*.txt`、`data/static_Feas_facebook*.npy`、`data/Dice_facebook.npy`、
`data/modelpara_trainingAvailable_abs.pth`。**`data/` 不入库**（约 1.5 GB）。

## 4. 运行

```powershell
pip install -r requirements.txt
.\run.ps1 -Folds 2 -Epochs 1          # 冒烟测试（约 1 分钟）
.\run.ps1 -Folds 10 -Epochs 20        # 完整实验（约 2 小时）
```

环境变量：`FGSSI_FOLDS` / `FGSSI_EPOCHS` / `FGSSI_DEVICE` / `FGSSI_FEATURES` /
`FGSSI_EXTRA_NPY` / `FGSSI_MEMORY` / `FGSSI_MEM_DIM` / `FGSSI_PROFILE`。

## 5. 相对原始仓库的修改

- **修复**：`cuda:1` 硬编码、测试段未定义的 `GCN_Fea_Out`、GAT 设备不匹配、
  pth 文件名不一致、`torch.log` 下溢。
- **修复时序通道**：原本 `features_T1..T4` 全部复制 `T0`，模型实际只看到 t0 一个时刻。
- **加速**：内置 `sum()` 逐元素累加 → 张量求和（单步 1.9 s → 0.22 s）、
  逐节点 GRU 循环 → 整批前向、Laplacian 与常量 A 复用。
- **新增**：神经短时记忆模块 `NodeShortTermMemory`、外部增量通道注入、智能体工具链。

## 6. 主要实验结论

4 折 × 3 epoch，基线 F = 0.7457：

| 方案 | ΔF |
|---|---|
| 神经短时记忆（657 参数） | **+1.98** |
| 最好的手工算子（pagerank） | +1.04 |
| 其余 8 个手工算子 | −1.32 ~ +0.61 |

四种筛选策略（llm / ucb / priority / random）在预算 3 内结果差 < 0.001，
而随机抽样标准差为 0.004 —— 说明手工算子之间的差异已在噪声内。
详见 `docs/agent_v2_results.md`。

## 7. 说明

- 数据为**重建数据**，指标不能与论文数字对标；
- 数字基于 4 折 × 3 epoch 单种子，`+1.98` 仍需 10 折复核；
- 长期记忆（跨 episode 节点角色表）尚未实现，需先让数据具备"源有偏好"的分布。
