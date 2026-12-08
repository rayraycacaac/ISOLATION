# -*- coding: utf-8 -*-
"""智能体协商选择特征。

每个智能体对自己的 8 个特征发表"重要性意见" p_i ∈ R^F；
相邻智能体沿图交换意见并迭代（DeGroot 共识），收敛后聚合为特征权重：

  global : 所有节点共享一组权重（"大家最终同意用哪几个特征"）
  node   : 每个节点一组权重（局部视角）

权重经 softmax(p / tau) 得到；tau 越小越接近硬选择，配合熵正则可解释。
"""
import torch
import torch.nn as nn


class FeatureVote(nn.Module):
    def __init__(self, in_dim=8, hidden=32, mode='global', rounds=3, alpha=0.5, tau=1.0):
        super(FeatureVote, self).__init__()
        self.mode = mode
        self.rounds = rounds
        self.alpha = alpha
        self.tau = tau
        self.opinion = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, in_dim)
        )

    def forward(self, feats, edge_index=None):
        """feats: (T,N,F) → (weights, feats_reweighted)

        weights: global 模式 (F,)，node 模式 (T,N,F)
        """
        T, N, F = feats.shape
        # 意见取时间平均，减少抖动（讨论的是"特征是否重要"，与时刻无关）
        x = feats.mean(dim=0)                    # (N,F)
        p = self.opinion(x)                      # (N,F)

        if edge_index is not None and edge_index.numel() > 0:
            src, dst = edge_index[0], edge_index[1]
            deg = torch.zeros(N, device=feats.device).index_add_(
                0, src, torch.ones(src.numel(), device=feats.device))
            for _ in range(self.rounds):
                msg = torch.zeros_like(p).index_add_(0, src, p[dst])
                msg = msg / deg.clamp_min(1.0).unsqueeze(-1)
                p = (1.0 - self.alpha) * p + self.alpha * msg

        if self.mode == 'global':
            w = torch.softmax(p.mean(dim=0) / self.tau, dim=-1)        # (F,)
            return w, feats * w.view(1, 1, -1)
        w = torch.softmax(p / self.tau, dim=-1)                        # (N,F)
        return w, feats * w.unsqueeze(0)

    def entropy(self, w):
        """协商结果的不确定性，用作稀疏正则。"""
        if self.mode == 'global':
            return -(w * torch.log(w.clamp_min(1e-9))).sum()
        return -(w * torch.log(w.clamp_min(1e-9))).sum(-1).mean()
