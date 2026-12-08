# -*- coding: utf-8 -*-
"""智能体两两判断 + 马尔科夫平衡传播。"""
import torch
import torch.nn as nn


class PairwiseJudge(nn.Module):
    """判断"智能体 i 要不要把自己的信息同步给 j"。

    输入两个智能体的状态，输出一个标量打分；sigmoid 后即"同步概率"。
    用 top-k + softmax 得到实际的转移权重（等价于在稀疏候选上做一次软选择）。
    """

    def __init__(self, d_state=8, hidden=32):
        super(PairwiseJudge, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * d_state, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, hi, hj):
        """hi: (..., d)；hj: (..., d) → (...,)"""
        return self.net(torch.cat([hi, hj], dim=-1)).squeeze(-1)


def _topk_scores(judge, h, idx, top_k, chunk):
    """在激活集合 idx 上两两打分并取每个源的前 top_k（分块控制显存）。

    注意：不能用 torch.no_grad()，否则两两判断器学不到东西；
    分块保证显存占用为 O(chunk × A) 而不是 O(A²)。
    """
    n = idx.numel()
    srcs, dsts, vals = [], [], []
    pos = torch.arange(n, device=h.device)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        si = idx[start:end]
        hi = h[si]                                        # (c, d)
        pair_i = hi.unsqueeze(1).expand(end - start, n, -1)
        pair_j = h[idx].unsqueeze(0).expand(end - start, n, -1)
        s = judge(pair_i, pair_j)                         # (c, n)
        s[pos[start:end].view(-1, 1) == pos.view(1, -1)] = float('-inf')   # 去掉自环
        k = min(top_k, n - 1) if n > 1 else 0
        if k <= 0:
            continue
        topv, topi = s.topk(k, dim=1)
        srcs.append(si.unsqueeze(1).expand(-1, k).reshape(-1))
        dsts.append(idx[topi].reshape(-1))
        vals.append(topv.reshape(-1))
    if not srcs:
        return None, None, None
    return torch.cat(srcs), torch.cat(dsts), torch.cat(vals)


def form_edges(judge, h, active_mask, top_k=8, chunk=32,
               threshold=0.5, soft=True):
    """两两判断 → 形成通信边。返回 (src, dst, w)。"""
    idx = torch.nonzero(active_mask, as_tuple=False).squeeze(1)
    if idx.numel() < 2:
        return None, None, None
    src, dst, score = _topk_scores(judge, h, idx, top_k, chunk)
    if src is None:
        return None, None, None
    prob = torch.sigmoid(score)
    if soft:
        w = prob                                     # 软权重，可微场景下的近似
    else:
        keep = prob > threshold
        src, dst, w = src[keep], dst[keep], prob[keep]
        if src.numel() == 0:
            return None, None, None
    # 按源节点归一化（行随机矩阵）
    norm = torch.zeros(h.shape[0], device=h.device).index_add_(0, src, w)
    w = w / (norm[src] + 1e-9)
    return src, dst, w


def equilibrium(h, src, dst, w, rounds=3, alpha=0.5):
    """b <- (1-alpha) h + alpha * sum_j W_ij b_j，迭代 rounds 轮。

    alpha < 1 是必需的：alpha=1 且收敛时所有节点趋同（DeGroot 共识），
    逐节点信息会消失；带自留项时平衡点是个性化 PageRank。
    """
    if src is None:
        return h
    b = h
    for _ in range(rounds):
        msg = torch.zeros_like(b).index_add_(0, src, w.unsqueeze(-1) * b[dst])
        b = (1.0 - alpha) * h + alpha * msg
    return b
