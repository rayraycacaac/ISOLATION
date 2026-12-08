# 长期记忆在"隐藏源分布"下的增益

## 结论

长期记忆（LTM）在源分布存在**隐藏的、稳定的节点级偏差**时，能带来**经收敛检验的精度增量**。

## 全部八种分布（3 折 × 12 epoch，Facebook）

| 源分布 | 偏差性质 | LTM0 | LTM1 | 增益 | 结论 |
|---|---|---|---|---|---|
| multi_hot | 3 组不相交惯犯（纯隐藏） | 0.799 | 0.949 | **+15.0** | ✅ |
| cycle | 惯犯每 100 集轮换（纯隐藏） | 0.796 | 0.887 | **+9.1** | ✅ |
| drift | 前后两半惯犯不同（纯隐藏） | 0.797 | 0.877 | **+8.0** | ✅ |
| persistent | 固定惯犯（纯隐藏） | 0.802 | 0.862 | **+5.9** | ✅ |
| soft_zipf | 每节点隐藏 Zipf 软分数（隐藏但软） | 0.799 | 0.841 | **+4.2** | ✅ |
| community | 集中在少数社区（泄露到图结构） | 0.822 | 0.822 | −0.03 | ❌ |
| region | 集中在 2 跳区域（同上） | 0.786 | 0.776 | −0.99 | ❌ |
| periphery | 低度节点（偏差在特征里） | 0.965 | 0.964 | −0.04 | ❌ |

## 规律

> **LTM 的增益 ∝ 源偏差相对输入特征的"隐藏程度"。**

- **纯隐藏随机偏差**（multi_hot / cycle / drift / persistent）：+5.9 ~ +15.0，收敛后依然存在；
- **软隐藏偏差**（soft_zipf）：+4.2，说明 LTM 不依赖硬阈值的热集合；
- **结构偏差**（community / region）：5 epoch 看着有 +1.5~2，收敛后归零；
- **特征可解释偏差**（degree / periphery）：0（无论正负相关）。

LTM 之所以有效：它的 `stats` 槽存的是**跨样本**的源频率 / 首次感染时刻 / 末态感染率，
这正是"单个 episode 内看不到、只能跨样本累积"的信息。结构偏差在收敛后会被 GCN 追上，
特征偏差则从一开始就写在输入里。

## 增益大小的解释

multi_hot（+15）> cycle（+9）≈ drift（+8）> persistent（+6）> soft_zipf（+4）：

- multi_hot 是 3 个**紧凑**的热集合（每集 ~269 节点），源频率统计能精准定位；
- persistent 是 1 个大集合（808 节点）配 Zipf 权重，更分散；
- soft_zipf 无硬集合，热/冷对比最软，所以增益最小但仍为正。

## 全部源分布模式（tools/make_dataset.py --source-mode）

| mode | 定义 |
|---|---|
| `uniform` | 均匀随机（对照） |
| `degree` | $p \propto \text{deg}^\alpha$（偏差在特征里） |
| `persistent` | 固定一小撮"惯犯"，按 Zipf 分配概率 |
| `drift` | 前 500 集惯犯 A，后 500 集 B，互不相交 |
| `multi_hot` | 3 组不相交惯犯，同时活跃 |
| `cycle` | 惯犯每 100 集在 A/B 间轮换 |
| `soft_zipf` | 每节点一个隐藏 Zipf 软分数（无硬集合） |
| `community` | Louvain 社区，源集中在最大 30% 社区 |
| `region` | 随机节点的 2 跳邻域 |
| `periphery` | $p \propto \text{deg}^{-\alpha}$（低度节点） |

## 复现

```powershell
# 生成（以 multi_hot 为例）
python tools\make_dataset.py --network facebook --out data\bench_ltm\multi_hot --source-mode multi_hot

# 训练（LTM 开/关）
$env:FGSSI_DATA_ROOT='data\bench_ltm\multi_hot'; $env:FGSSI_DATASET='Facebook'
$env:FGSSI_NUM_NODES='4039'; $env:FGSSI_SOURCE_NUM='404'
$env:FGSSI_FOLDS='3'; $env:FGSSI_EPOCHS='12'; $env:FGSSI_LTM='1'
python main.py
```

## 局限与待办

1. 目前只在 Facebook 上测；需在 Twitch-ES / Gowalla 上复验正增益是否随规模变化；
2. LTM 用累计平均更新；cycle/drift 下试**滑动窗口 / 遗忘因子**版可能进一步拉开差距；
3. 真实场景中源是否有"稳定隐藏偏差"是未知的——这正是 LTM 论文要论证的关键假设；
4. 建议补 10 折 + 配对检验，把 +4~+15 的增益从"点估计"变成"统计显著"。
