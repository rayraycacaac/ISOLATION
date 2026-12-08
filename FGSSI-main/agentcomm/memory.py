# -*- coding: utf-8 -*-
"""短期记忆：沿时间聚合智能体平衡态，压缩成 H10。"""
import torch
import torch.nn as nn


class ShortTermMemory(nn.Module):
    """把每个时间步的平衡态 b_t 依次压入 GRU，最后压缩成一维 H10。

    与主仓库旧版 STM 的区别：
      - 输入不是原始特征，而是**通信平衡后的状态**（信息已经在智能体间同步过）
      - 输出维度由 h10_dim 控制，默认 1
    """

    def __init__(self, d_state=8, stm_dim=8, h10_dim=1, skip='last'):
        super(ShortTermMemory, self).__init__()
        self.skip = skip
        self.cell = nn.GRUCell(d_state, stm_dim)
        self.norm = nn.LayerNorm(stm_dim)
        in_dim = stm_dim + (0 if skip == 'none' else d_state)
        self.out = nn.Sequential(
            nn.Linear(in_dim, stm_dim), nn.GELU(), nn.Linear(stm_dim, h10_dim)
        )

    def forward(self, states, own_state=None):
        """states: (T,N,d_state)；own_state: (N,d_state) 节点自身状态（skip 用）"""
        T, N, _ = states.shape
        m = states.new_zeros(N, self.cell.hidden_size)
        for t in range(T):
            m = self.cell(states[t], m)
        m = self.norm(m)
        if self.skip != 'none' and own_state is not None:
            m = torch.cat([m, own_state], dim=-1)      # 保留节点身份，防止被共识抹平
        return self.out(m)
