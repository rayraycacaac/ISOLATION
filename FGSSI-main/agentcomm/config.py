# -*- coding: utf-8 -*-
"""配置。所有可调项集中在这里，保证实验可复现。"""
from dataclasses import dataclass


@dataclass
class Config:
    # ---- 数据 ----
    n_nodes: int = 4039
    n_timesteps: int = 5
    in_dim: int = 8                 # 每个节点每时刻的输入特征维

    # ---- 激活规则 ----
    #   'new'      : t 时刻新感染的节点（默认，最贴近"刚被激活"）
    #   'infected' : t 时刻已感染的全部节点
    #   'frontier' : 已感染且至少有一个未感染邻居
    activation: str = 'new'

    # ---- 通信 ----
    d_state: int = 8                # 智能体状态维
    top_k: int = 8                  # 每个源智能体最多连出多少条边
    pair_chunk: int = 32            # 两两打分的分块大小（控制显存）
    edge_threshold: float = 0.5     # sigmoid 打分阈值：决定"同不同步"
    soft_edges: bool = True         # True=软权重（可微），False=硬阈值

    # ---- 平衡 ----
    rounds: int = 3                  # 马尔科夫迭代轮数
    alpha: float = 0.5               # 自留项：alpha<1 才能保持逐节点差异

    # ---- 记忆 ----
    stm_dim: int = 8                # 短期记忆单元维
    h10_dim: int = 1                # 输出给 Transformer 的 H10 维
    use_h10: bool = True            # 消融：False 时只送 9 个特征
    h10_skip: str = 'last'
    vote: str = 'off'               # 特征协商: off / global / node
    vote_tau: float = 1.0
    vote_lambda: float = 0.0        # 熵正则权重          # H10 是否保留节点自身状态: none / last / enc

    # ---- Transformer ----
    d_model: int = 32
    n_heads: int = 4
    n_layers: int = 2
    dropout: float = 0.1

    # ---- 训练 ----
    epochs: int = 2
    folds: int = 2
    batch_size: int = 4
    lr: float = 3e-3
