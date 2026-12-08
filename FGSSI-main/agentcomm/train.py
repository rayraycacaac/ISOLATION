# -*- coding: utf-8 -*-
"""训练/评测脚本。

用法：
  python -m agentcomm.train --data-root data --dataset Facebook --nodes 4039 --sources 404 \
         --folds 2 --epochs 2 --activation new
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

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agentcomm.config import Config
from agentcomm.model import AgentCommModel


def _read_edges(path):
    rows = []
    for line in open(path):
        p = line.split()
        if len(p) >= 2:
            rows.append((int(p[0]), int(p[1])))
    a = np.array(rows, dtype=np.int64)
    return a


def load_dataset(root, dataset, pick_t=5, with_features=True):
    d = os.path.join(root, dataset)
    name = dataset
    edges = _read_edges(os.path.join(d, '%s_A.txt' % name))
    n = int(edges.max()) + 1
    A = sp.csr_matrix((np.ones(len(edges) * 2, dtype=np.float32),
                       (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])),
                      shape=(n, n))
    A.sum_duplicates(); A.data[:] = 1.0

    labels = np.array([[int(x) for x in l.split()] for l in open(os.path.join(d, '%s_graph_labels.txt' % name)) if l.strip()])

    npy = os.path.join(d, '%s_snapshots.npy' % name)
    if os.path.exists(npy):
        snaps = np.load(npy).astype(np.float32)
    else:
        raw = [l.split() for l in open(os.path.join(d, '%s_snapshots.txt' % name)) if l.strip()]
        snaps = np.array([[float(v) for v in row] for row in raw], dtype=np.float32).reshape(-1, pick_t, n)

    feats = []
    for t in range(pick_t):
        oh = np.stack([1.0 - snaps[:, t], snaps[:, t]], axis=-1)          # (N,V,2)
        if with_features:
            rel = np.load(os.path.join(root, 'static_Feas_%s.npy' % dataset.lower()))
            absf = np.load(os.path.join(root, 'static_Feas_%s_4567.npy' % dataset.lower()))
            oh = np.concatenate([oh, rel[:, t], absf[:, t]], axis=-1)
        feats.append(oh.astype(np.float32))
    feats = np.stack(feats, axis=1)                                       # (N,T,V,C)
    return A, snaps, labels, feats


def topk_hit(logits, labels, k):
    """logits: (B, N, 2)"""
    idx = torch.topk(logits[:, :, 1], k, dim=1).indices
    hit = torch.zeros(logits.shape[0], logits.shape[1], device=logits.device)
    hit.scatter_(1, labels, 1.0)
    return torch.gather(hit, 1, idx).sum(1).mean().item() / k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', default='data')
    ap.add_argument('--dataset', default='Facebook')
    ap.add_argument('--nodes', type=int, default=0)
    ap.add_argument('--sources', type=int, default=0)
    ap.add_argument('--folds', type=int, default=2)
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--activation', default='new', choices=['new', 'infected', 'frontier'])
    ap.add_argument('--top-k', type=int, default=8)
    ap.add_argument('--rounds', type=int, default=3)
    ap.add_argument('--alpha', type=float, default=0.5)
    ap.add_argument('--no-features', action='store_true')
    ap.add_argument('--no-h10', action='store_true', help='消融：不送 H10，只送 9 个特征')
    ap.add_argument('--ablate-h10', action='store_true', help='训练后把 H10 置零再测')
    ap.add_argument('--h10-skip', default='last', choices=['none','last','enc'])
    ap.add_argument('--feat-set', type=int, default=8, choices=[2, 4, 6, 8],
                    help='特征子集: 8=全部 6=去冗余对 4=只留感染率 2=只留状态')
    ap.add_argument('--t-steps', type=int, default=5, help='只用前 k 个时间步')
    ap.add_argument('--aux-lambda', type=float, default=0.0, help='辅助监督权重（让 b* 直接预测源标签）')
    ap.add_argument('--vote', default='off', choices=['off','global','node'])
    ap.add_argument('--vote-tau', type=float, default=1.0)
    ap.add_argument('--vote-lambda', type=float, default=0.0)
    ap.add_argument('--lr', type=float, default=3e-3)
    ap.add_argument('--seed', type=int, default=111)
    ap.add_argument('--device', default='cuda:0')
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device(a.device if torch.cuda.is_available() else 'cpu')

    A, snaps, labels, feats = load_dataset(a.data_root, a.dataset, with_features=not a.no_features)
    # --- 特征子集：顺序为 [状态0, 状态1, 相对感染率, 相对未感染率, 度, 中心性, 绝对感染, 绝对未感染]
    keep = {8: [0, 1, 2, 3, 4, 5, 6, 7],
            6: [0, 1, 2, 4, 5, 6],
            4: [0, 1, 2, 6],
            2: [0, 1]}[a.feat_set]
    # --- 特征子集：feats 形状是 (样本, T, 节点, 特征)，要切最后一维
    if feats.shape[-1] >= 8:
        feats = feats[:, :, :, keep]
    # --- 时间步截断
    if a.t_steps < feats.shape[1]:
        feats = feats[:, :a.t_steps]
        snaps = snaps[:, :a.t_steps]
    print('feat_set=%d (实际 %d 维)  T=%d' % (a.feat_set, feats.shape[-1], feats.shape[1]))
    n = A.shape[0]
    global_cfg_t = feats.shape[1]
    cfg = Config(n_nodes=n, in_dim=feats.shape[-1], activation=a.activation, n_timesteps=global_cfg_t,
                 top_k=a.top_k, rounds=a.rounds, alpha=a.alpha,
                 use_h10=not a.no_h10, h10_skip=a.h10_skip,
                 vote=a.vote, vote_tau=a.vote_tau, vote_lambda=a.vote_lambda)
    k_src = labels.shape[1]
    print('dataset=%s nodes=%d sources=%d feats=%d activation=%s'
          % (a.dataset, n, k_src, cfg.in_dim, cfg.activation))

    order = np.random.RandomState(a.seed).permutation(len(labels))
    stride = len(order) // a.folds
    results = []
    for fold in range(a.folds):
        te_idx = order[fold * stride:(fold + 1) * stride]
        tr_idx = np.concatenate([order[:fold * stride], order[(fold + 1) * stride:]])

        model = AgentCommModel(cfg, adj=A).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=a.lr)
        pos_w = torch.tensor((n - k_src) / k_src, device=dev)

        snaps_t = torch.from_numpy(snaps).float().to(dev)
        feats_t = torch.from_numpy(feats).float().to(dev)
        labels_t = torch.from_numpy(labels).long().to(dev)

        def run(indices, train):
            tot_f, tot_l, nb = 0.0, 0.0, 0
            for s in range(0, len(indices), a.batch):
                idx = torch.from_numpy(indices[s:s + a.batch]).long().to(dev)
                batch_f = 0.0
                if train:
                    opt.zero_grad()
                logs, auxs = [], []
                for j in idx:
                    logit, _, aux = model(snaps_t[j], feats_t[j], None,
                                          ablate_h10=getattr(a, 'ablate_h10', False) and not train)
                    logs.append(logit); auxs.append(aux.mean(0))
                logits = torch.stack(logs)
                aux_all = torch.stack(auxs)                     # (B, N)
                target = torch.zeros(logits.shape[0], n, device=dev)
                target.scatter_(1, labels_t[idx], 1.0)
                loss = F.binary_cross_entropy_with_logits(
                    logits[:, :, 1] - logits[:, :, 0], target, pos_weight=pos_w)
                if a.aux_lambda > 0:
                    loss = loss + a.aux_lambda * F.binary_cross_entropy_with_logits(
                        aux_all, target, pos_weight=pos_w)
                if train:
                    (loss / len(idx)).backward()
                    opt.step()
                tot_f += topk_hit(logits, labels_t[idx], k_src) * len(idx)
                tot_l += loss.item() * len(idx)
                nb += len(idx)
            return tot_l / nb, tot_f / nb

        t0 = time.time()
        for ep in range(a.epochs):
            model.train()
            tl, tf = run(np.random.permutation(tr_idx), True)
            print('fold %d epoch %d  train loss=%.4f F=%.4f (%.0fs)'
                  % (fold + 1, ep + 1, tl, tf, time.time() - t0), flush=True)
        model.eval()
        with torch.no_grad():
            vl, vf = run(te_idx, False)
        results.append(vf)
        print('fold %d  TEST_F=%.4f  loss=%.4f' % (fold + 1, vf, vl), flush=True)

    print('MEAN_TEST_F = %.4f  folds=%s' % (np.mean(results), [round(x, 4) for x in results]))


if __name__ == '__main__':
    main()
