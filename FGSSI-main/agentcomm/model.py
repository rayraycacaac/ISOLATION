# -*- coding: utf-8 -*-
"""整体模型：特征 → 智能体通信 → 短期记忆 H10 → Transformer → 判别。"""
import numpy as np
import torch
import torch.nn as nn

from .activation import build_active_mask
from .comm import PairwiseJudge, form_edges, equilibrium
from .memory import ShortTermMemory
from .feature_vote import FeatureVote


class NodeEncoder(nn.Module):
    """把 8 维输入特征编码成智能体状态（即"我掌握的源证据"）。"""

    def __init__(self, in_dim=8, d_state=8):
        super(NodeEncoder, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 32), nn.GELU(),
            nn.Linear(32, d_state),
        )

    def forward(self, x):
        return self.net(x)


class TemporalTransformer(nn.Module):
    """沿时间轴做自注意力；每个节点是一个序列。"""

    def __init__(self, in_dim, d_model=32, n_heads=4, n_layers=2, dropout=0.1, n_t=5):
        super(TemporalTransformer, self).__init__()
        self.inp = nn.Linear(in_dim, d_model)
        self.pos = nn.Parameter(torch.zeros(1, n_t, d_model))
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads,
                                           dim_feedforward=2 * d_model,
                                           dropout=dropout, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, tokens):
        """tokens: (N, T, in_dim) → (N, d_model)"""
        h = self.inp(tokens) + self.pos[:, :tokens.shape[1]]
        h = self.enc(h)
        return self.norm(h.mean(dim=1))


class AgentCommModel(nn.Module):
    def __init__(self, cfg, adj=None):
        super(AgentCommModel, self).__init__()
        self.cfg = cfg
        self.adj = adj                                   # scipy 稀疏邻接，供 frontier 规则使用
        self.encoder = NodeEncoder(cfg.in_dim, cfg.d_state)
        self.judge = PairwiseJudge(cfg.d_state)
        self.stm = ShortTermMemory(cfg.d_state, cfg.stm_dim, cfg.h10_dim,
                                   getattr(cfg, 'h10_skip', 'last'))
        self.gcn = nn.Linear(2, 1)                       # 第 9 个特征：状态通道的线性投影
        self.transformer = TemporalTransformer(
            cfg.in_dim + 1 + (cfg.h10_dim if cfg.use_h10 else 0), cfg.d_model, cfg.n_heads,
            cfg.n_layers, cfg.dropout, cfg.n_timesteps)
        self.head = nn.Sequential(nn.Linear(cfg.d_model, cfg.d_model), nn.GELU(),
                                  nn.Linear(cfg.d_model, 2))
        self.vote = None
        if getattr(cfg, 'vote', 'off') != 'off':
            self.vote = FeatureVote(cfg.in_dim, mode=cfg.vote, tau=cfg.vote_tau)
        self.aux = nn.Linear(cfg.d_state, 1)     # 辅助头：平衡态直接预测源标签
        self._ei = None

    def forward(self, snaps, feats, edge_prop, ablate_h10=False, collect_edges=False):
        """snaps: (T,N) 0/1；feats: (T,N,8)；edge_prop: (T,N) 图上传播结果（见 train.py）"""
        T, N, _ = feats.shape
        vote_w = None
        if self.vote is not None:
            if self._ei is None and self.adj is not None:
                coo = self.adj.tocoo()
                self._ei = torch.from_numpy(np.vstack([coo.row, coo.col]).astype('int64')).to(feats.device)
            vote_w, feats = self.vote(feats, self._ei)      # 协商后的特征权重
        states = []
        h_all = []
        n_edges = []
        for t in range(T):
            h = self.encoder(feats[t])                                   # (N, d)
            h_all.append(h)
            prev = snaps[t - 1] if t > 0 else torch.zeros_like(snaps[t])
            mask = build_active_mask(snaps[t], prev, self.cfg.activation, self.adj)
            mask = mask.to(h.device)
            src, dst, w = form_edges(self.judge, h, mask, self.cfg.top_k,
                                     self.cfg.pair_chunk, self.cfg.edge_threshold,
                                     self.cfg.soft_edges)
            n_edges.append(0 if src is None else int(src.numel()))
            states.append(equilibrium(h, src, dst, w, self.cfg.rounds, self.cfg.alpha))
        if ablate_h10:
            states = torch.stack([s.detach() * 0 for s in states], dim=0)
        else:
            own = states[-1] if getattr(self.cfg, 'h10_skip', 'last') != 'enc' else h_all[-1]
        states = torch.stack(states, dim=0)                              # (T, N, d)
        h10 = self.stm(states, own)                                      # (N, 1)

        g = self.gcn(feats[:, :, :2])                                    # (T, N, 1)
        if self.cfg.use_h10:
            if ablate_h10:
                h10 = torch.zeros_like(h10)
            tokens = torch.cat([feats, g, h10.unsqueeze(0).expand(T, -1, -1)], dim=-1)
        else:
            tokens = torch.cat([feats, g], dim=-1)
        z = self.transformer(tokens.permute(1, 0, 2))                     # (N,T,C) → (N,d_model)
        self._vote_w = vote_w
        aux = self.aux(states).squeeze(-1)       # (T, N) 辅助预测
        return self.head(z), sum(n_edges) / max(T, 1), aux
