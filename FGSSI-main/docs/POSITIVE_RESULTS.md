# 正增益实验汇总（长期记忆 LTM）

> 本文档只收录**经收敛检验后仍有正增益**的实验。所有其他模块（短时记忆 / Transformer /
> 智能体通信 / 特征协商 / 再排序）均无精度增量，见 `docs/MODEL.md` 第 8 节。

## 一、结论

长期记忆（LTM）是全部自研模块中**唯一**能带来真实精度增益的模块，前提是——
**源分布存在稳定、隐藏、非结构的节点级偏差**。

## 二、五组正增益（3 折 × 12 epoch，Facebook）

| 源分布 | 无 LTM | 有 LTM | 增益 | 折值 |
|---|---|---|---|---|
| multi_hot | 0.799 | 0.949 | **+15.0** | 0.9485/0.9486/0.9492 |
| cycle | 0.796 | 0.887 | **+9.1** | 0.8876/0.8862/0.8881 |
| drift | 0.797 | 0.877 | **+8.0** | 0.8769/0.8763/0.8764 |
| persistent | 0.802 | 0.862 | **+5.9** | 0.8624/0.8601/0.8628 |
| soft_zipf | 0.799 | 0.841 | **+4.2** | 0.8396/0.8397/0.8423 |

## 三、对照组（零/负增益，用于界定边界）

| 源分布 | 无 LTM | 有 LTM | 增益 | 说明 |
|---|---|---|---|---|
| community | 0.822 | 0.822 | −0.03 | 结构偏差，收敛后归零 |
| region | 0.786 | 0.776 | −0.99 | 结构偏差 |
| periphery | 0.965 | 0.964 | −0.04 | 偏差在特征里（低度） |
| degree | 0.569 | 0.553 | −0.02 | 偏差在特征里（高度） |
| uniform | ~0.80 | ~0.80 | 0 | 无偏差 |

## 四、规律

> **LTM 增益 ∝ 源偏差对输入特征的隐藏程度。**
> 纯隐藏随机偏差 +5.9~+15.0；软隐藏 +4.2；结构偏差 0；特征偏差 0。

## 五、相关代码位置

| 内容 | 文件 |
|---|---|
| LTM 模块（stats 槽 / count / 门控残差注入） | `model.py` 的 `LongTermMemory` |
| LTM 开关与注入点 | `main.py` 的 `FGSSI_LTM` 环境变量 |
| 十种源分布生成器 | `tools/make_dataset.py` 的 `build_source_probs`（`--source-mode`） |
| 实验脚本 | `tools/run_ltm_dist.ps1` / `run_ltm_dist2.ps1`（初测）/ `run_ltm_conv.ps1` / `run_ltm_conv2.ps1`（收敛验证） |
| 结果记录 | `docs/ltm_source_distributions.md` |

## 六、复现

```powershell
# 1) 生成数据（以 multi_hot 为例）
python tools\make_dataset.py --network facebook --out data\bench_ltm\multi_hot --source-mode multi_hot

# 2) 训练（有 LTM）
$env:FGSSI_DATA_ROOT='data\bench_ltm\multi_hot'
$env:FGSSI_DATASET='Facebook'; $env:FGSSI_NUM_NODES='4039'; $env:FGSSI_SOURCE_NUM='404'
$env:FGSSI_FOLDS='3'; $env:FGSSI_EPOCHS='12'; $env:FGSSI_LTM='1'; $env:FGSSI_MEMORY='0'
python main.py

# 3) 对照（无 LTM）
$env:FGSSI_LTM='0'
python main.py
```

十种 `--source-mode`：`uniform / degree / persistent / drift / multi_hot / cycle / soft_zipf / community / region / periphery`。

## 七、写论文前必须补的实验

| 项 | 原因 | 成本 |
|---|---|---|
| 10 折 + 配对 t 检验 | 把 +4~+15 从点估计变成统计显著 | ~1 h |
| 跨网络复验（Twitch-ES / Gowalla） | 证明增益不是 Facebook 特有 | ~1 h |
| 遗忘因子版 LTM | cycle/drift 下累计平均可能低估了可获增益 | 0.5 天 |

## 八、关键假设（论文要论证）

LTM 有效的核心假设是：**真实传播中，源节点存在稳定的倾向性**（例如网络中的"意见领袖"
反复成为信息源头）。若真实源是纯均匀随机，LTM 无增益——这正是本文献对照组 `uniform` 所示。
