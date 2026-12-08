# -*- coding: utf-8 -*-
"""agentcomm: 智能体动态通信层（独立实现）

与主仓库的 `model.py` 解耦，只依赖 dataReader 提供的数据格式。

流程（每个时间步 t）：
  1. 确定"被激活"的智能体（activation.py）
  2. 激活的智能体两两判断"要不要同步信息"（comm.py: PairwiseJudge）
  3. 决定同步的节点对之间形成一条边
  4. 在形成的通信图上做马尔科夫平衡传播（comm.py: equilibrium）
  5. 平衡态写入短期记忆，沿 t 聚合，压缩成一维 H10（memory.py）
  6. [8 特征 + 1 GCN + H10] 共 10 维 → Transformer（model.py）
"""
from .config import Config
from .activation import build_active_mask
from .comm import PairwiseJudge, form_edges, equilibrium
from .memory import ShortTermMemory
from .model import AgentCommModel

__all__ = [
    'Config', 'build_active_mask', 'PairwiseJudge', 'form_edges',
    'equilibrium', 'ShortTermMemory', 'AgentCommModel',
]
