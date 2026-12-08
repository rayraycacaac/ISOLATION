# -*- coding: utf-8 -*-
"""compress: 在保持精度的前提下压缩模型复杂度。

与仓库原有实现完全解耦：数据加载、模型、训练都在本文件夹内，不 import 仓库代码。

跑的是"精度-开销"前沿：特征维数、时间步数、骨干、节点范围 四个维度组合，
输出 F 与每秒开销，用于回答"哪些压缩是无损的"。

用法：
  python compress/run.py --dataset Facebook --data-root data --sources 404
  python compress/run.py --dataset Facebook --feats 4 --t-steps 3 --backbone gru
"""
import argparse
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- 数据层

def read_edges(path):
    rows = []
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) >= 2:
                rows.append((int(p[0]), int(p[1])))
    return np.asarray(rows, dtype=np.int64)


def load(root, dataset, t_steps):
    d = os.path.join(root, dataset)
    edges = read_edges(os.path.join(d, '%s_A.txt' % dataset))
    n = int(edges.max()) + 1
    A = sp.csr_matrix((np.ones(len(edges) * 2, dtype=np.float32),
                       (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])),
                      shape=(n, n))
    A.sum_duplicates()
    A.data[:] = 1.0

    labels = np.array([[int(x) for x in l.split()]
                       for l in open(os.path.join(d, '%s_graph_labels.txt' % dataset)) if l.strip()])

    npy = os.path.join(d, '%s_snapshots.npy' % dataset)
    if os.path.exists(npy):
        snaps = np.load(npy).astype(np.float32)
    else:
        rows = [l.split() for l in open(os.path.join(d, '%s_snapshots.txt' % dataset)) if l.strip()]
        snaps = np.array(rows, dtype=np.float32).reshape(-1, 5, n)

    key = dataset.lower()
    p_rel = os.path.join(root, 'static_Feas_%s.npy' % key)
    p_abs = os.path.join(root, 'static_Feas_%s_4567.npy' % key)
    has_extra = os.path.exists(p_rel) and os.path.exists(p_abs)
    if has_extra:
        rel = np.load(p_rel); absf = np.load(p_abs)
    else:
        print('[data] 缺少 %s 的特征 npy，退化为 2 维 one-hot' % dataset)

    # 特征顺序: [状态0, 状态1, 相对感染率, 相对未感染率, 度, 中心性, 绝对感染, 绝对未感染]
    feats = []
    for t in range(t_steps):
        oh = np.stack([1.0 - snaps[:, t], snaps[:, t]], axis=-1)
        if has_extra:
            feats.append(np.concatenate([oh, rel[:, t], absf[:, t]], axis=-1).astype(np.float32))
        else:
            feats.append(oh.astype(np.float32))
    feats = np.stack(feats, axis=1)
    return A, snaps[:, :t_steps], labels, feats


# ---------------------------------------------------------------- 模型

class TFBackbone(nn.Module):
    def __init__(self, in_dim, d_model=32, heads=4, layers=2, n_t=5, dropout=0.1):
        super().__init__()
        self.inp = nn.Linear(in_dim, d_model)
        self.pos = nn.Parameter(torch.zeros(1, n_t, d_model))
        enc = nn.TransformerEncoderLayer(d_model, heads, 2 * d_model, dropout, batch_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):                  # (N,T,C)
        h = self.inp(x) + self.pos[:, :x.shape[1]]
        return self.norm(self.enc(h).mean(1))


class GRUBackbone(nn.Module):
    def __init__(self, in_dim, d_model=32, n_t=5, **kw):
        super().__init__()
        self.gru = nn.GRU(in_dim, d_model // 2, num_layers=1, batch_first=True, bidirectional=True)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        h, _ = self.gru(x)
        return self.norm(h[:, -1])


class CompactModel(nn.Module):
    """token = [选中的特征, 图上传播 1 维] → 骨干 → 二分类。"""

    def __init__(self, feat_dim, backbone='tf', n_t=5, d_model=32):
        super().__init__()
        self.prop = nn.Linear(2, 1)
        bb = TFBackbone if backbone == 'tf' else GRUBackbone
        self.backbone = bb(feat_dim + 1, d_model=d_model, n_t=n_t)
        self.head = nn.Linear(d_model, 2)

    def forward(self, feats, adj):
        # feats: (T,N,C)；adj: 稀疏 Laplacian (T 个共享) —— 用同一张图
        support = feats[:, :, :2] @ self.prop.weight.t() + self.prop.bias       # (T,N,1)
        prop = torch.stack([torch.sparse.mm(adj, support[t]) for t in range(feats.shape[0])], dim=0)
        tok = torch.cat([feats, prop], dim=-1).permute(1, 0, 2)                 # (N,T,C+1)
        return self.head(self.backbone(tok))


# ---------------------------------------------------------------- 工具

def laplacian(A, device):
    n = A.shape[0]
    A1 = (A + sp.eye(n, dtype=np.float32)).tocsr()
    d = np.asarray(A1.sum(1)).ravel()
    dinv = (1.0 / np.sqrt(np.maximum(d, 1e-6))).astype(np.float32)
    L = sp.diags(dinv) @ A1 @ sp.diags(dinv)
    coo = L.tocoo()
    idx = torch.from_numpy(np.vstack([coo.row, coo.col]).astype(np.int64)).to(device)
    val = torch.from_numpy(coo.data.astype(np.float32)).to(device)
    return torch.sparse_coo_tensor(idx, val, coo.shape, device=device).coalesce()


def topk_hit(logits, labels, k):
    idx = torch.topk(logits[:, :, 1], k, dim=1).indices
    hit = torch.zeros(logits.shape[0], logits.shape[1], device=logits.device)
    hit.scatter_(1, labels, 1.0)
    return torch.gather(hit, 1, idx).sum(1).mean().item() / k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', default='data')
    ap.add_argument('--dataset', default='Facebook')
    ap.add_argument('--sources', type=int, default=0)
    ap.add_argument('--feats', type=int, default=8, choices=[2, 4, 6, 8])
    ap.add_argument('--t-steps', type=int, default=5, choices=[1, 2, 3, 5])
    ap.add_argument('--backbone', default='tf', choices=['tf', 'gru'])
    ap.add_argument('--d-model', type=int, default=32)
    ap.add_argument('--folds', type=int, default=2)
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--lr', type=float, default=3e-3)
    ap.add_argument('--seed', type=int, default=111)
    ap.add_argument('--samples', type=int, default=0, help='0=全部；大网络建议 100~200')
    ap.add_argument('--quiet', action='store_true')
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    A, snaps, labels, feats = load(a.data_root, a.dataset, a.t_steps)
    keep = {8: [0, 1, 2, 3, 4, 5, 6, 7], 6: [0, 1, 2, 4, 5, 6],
            4: [0, 1, 2, 6], 2: [0, 1]}[a.feats]
    if feats.shape[-1] < 8:
        keep = list(range(feats.shape[-1]))
    feats = feats[:, :, :, keep] if feats.ndim == 4 else feats[:, :, :, keep]
    if a.samples and a.samples < feats.shape[0]:
        feats = feats[:a.samples]; snaps = snaps[:a.samples]; labels = labels[:a.samples]

    n = A.shape[0]
    k_src = labels.shape[1]
    adj = laplacian(A, dev)
    S = torch.from_numpy(snaps).float().to(dev)
    Ft = torch.from_numpy(feats).float().to(dev)
    L = torch.from_numpy(labels).long().to(dev)

    order = np.random.RandomState(a.seed).permutation(len(labels))
    stride = len(order) // a.folds
    results = []
    t_train = 0.0
    for fold in range(a.folds):
        te = order[fold * stride:(fold + 1) * stride]
        tr = np.concatenate([order[:fold * stride], order[(fold + 1) * stride:]])
        model = CompactModel(feats.shape[-1], a.backbone, a.t_steps, a.d_model).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=a.lr)
        pos_w = torch.tensor((n - k_src) / k_src, device=dev)

        def run(ids, train):
            tot_f, tot_l, nb = 0.0, 0.0, 0
            for s in range(0, len(ids), a.batch):
                idx = torch.from_numpy(ids[s:s + a.batch]).long().to(dev)
                if train:
                    opt.zero_grad()
                logits = torch.stack([model(Ft[j], adj) for j in idx])
                tgt = torch.zeros(len(idx), n, device=dev)
                tgt.scatter_(1, L[idx], 1.0)
                loss = F.binary_cross_entropy_with_logits(
                    logits[:, :, 1] - logits[:, :, 0], tgt, pos_weight=pos_w)
                if train:
                    (loss / len(idx)).backward()
                    opt.step()
                tot_f += topk_hit(logits, L[idx], k_src) * len(idx)
                tot_l += loss.item() * len(idx)
                nb += len(idx)
            return tot_l / nb, tot_f / nb

        t0 = time.time()
        for ep in range(a.epochs):
            model.train()
            run(np.random.permutation(tr), True)
        train_sec = (time.time() - t0) / a.epochs
        t_train += train_sec
        model.eval()
        with torch.no_grad():
            _, vf = run(te, False)
        results.append(vf)

    n_params = sum(p.numel() for p in model.parameters())
    tag = 'feats=%d T=%d %s d=%d' % (a.feats, a.t_steps, a.backbone, a.d_model)
    print('%-28s F=%.4f  params=%-7d %.1f s/epoch' % (tag, np.mean(results), n_params, t_train / a.folds))


if __name__ == '__main__':
    main()
