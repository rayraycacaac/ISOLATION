# -*- coding: utf-8 -*-
"""严格按 FGSSI 论文方式训练：每个快照单独抽取"感染节点诱导子图"。

特征与 dense 路径完全一致（8 维）：
  通道 0-1  快照状态 one-hot（未感染/已感染）
  通道 2-3  相对感染率 / 未感染率        <- static_Feas_<net>.npy
  通道 4-7  归一化度 / 特征向量中心性 / 绝对感染数 / 绝对未感染数 <- static_Feas_<net>_4567.npy
再经 GCN 得到 1 维 → GRU 输入 9 维。

子图部分（论文 p.4308）：
  每个快照 t，V'_t = 该时刻已感染节点，E' = 两端都在 V'_t 的边；
  只在 V'_t 上做消息传递；候选集 U = 最后一个快照的感染集，只在 U 内取 top-K。

用法：
  python tools/train_subgraph.py --data-root data/bench --dataset Karate \
         --nodes 34 --sources 3 --folds 2 --epochs 8
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import args as A
from dataReader import DataReader
from model import GCN, GAT, NodeShortTermMemory

DEV = None
MEM_DUMP = None   # 训练后收集记忆输出，用于有效秩分析


def build_args(ns):
    global DEV
    A.dataset = ns.dataset
    A.data_root = ns.data_root
    A.network_verNum = ns.nodes
    A.source_num = ns.sources
    A.graph_num = ns.samples
    A.Nodes_total_NUM = ns.nodes * ns.samples
    A.folds = ns.folds
    A.epochs = ns.epochs
    A.batch_size = ns.batch
    A.filters = [int(x) for x in ns.filters.split(',')]
    A.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    DEV = A.device
    A.use_memory = bool(ns.memory)
    A.mem_dim = ns.mem_dim
    torch.manual_seed(ns.seed)
    np.random.seed(ns.seed)


class SubData(Dataset):
    """返回 (idx, snapshots(T,V), labels(K), features[(T,V,C)...])"""

    def __init__(self, dr, fold, split, rel, absf, n_feat):
        self.idx = dr.data['splits'][fold][split]
        self.snaps = dr.data['snapshots']
        self.labels = dr.data['targets']
        self.onehot = [dr.data['features_T%d' % t] for t in range(A.pick_T_num)]
        self.rel = rel
        self.absf = absf
        self.n_feat = n_feat

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        g = int(self.idx[i])
        feats = []
        for t in range(A.pick_T_num):
            base = self.onehot[t][g]                      # (V,2)
            if self.n_feat == 8:
                base = np.concatenate([base, self.rel[g, t], self.absf[g, t]], axis=1)
            feats.append(base)
        return g, np.asarray(self.snaps[g]), np.asarray(self.labels[g]), np.stack(feats)


def collate_subgraph(batch, A_csr):
    B = len(batch)
    T = A.pick_T_num
    snaps = [b[1] for b in batch]
    feats = [b[3] for b in batch]                     # (T,V,C)
    labels = [b[2] for b in batch]
    C = feats[0].shape[-1]

    Us, A_subs = [], []
    for b in range(B):
        U = np.where(snaps[b][-1] > 0)[0]
        if len(U) == 0:
            U = np.array([0])
        Us.append(U)
        A_subs.append(A_csr[U][:, U].toarray().astype(np.float32))

    Umax = max(len(u) for u in Us)
    x = torch.zeros(B, T, Umax, C)
    mask = torch.zeros(B, T, Umax)
    A_pad = torch.zeros(B, Umax, Umax)
    lab_local = torch.zeros(B, labels[0].shape[0], dtype=torch.long)

    for b in range(B):
        n = len(Us[b])
        x[b, :, :n, :] = torch.from_numpy(feats[b][:, Us[b], :]).float()
        mask[b, :, :n] = torch.from_numpy(snaps[b][:, Us[b]]).float()
        A_pad[b, :n, :n] = torch.from_numpy(A_subs[b])
        pos = {int(g): i for i, g in enumerate(Us[b])}
        lab_local[b] = torch.tensor([pos[int(g)] for g in labels[b]], dtype=torch.long)
    return A_pad.to(DEV), x.to(DEV), mask.to(DEV), lab_local.to(DEV)


def lap(A_t):
    I = torch.eye(A_t.shape[-1], device=A_t.device).unsqueeze(0)
    At = A_t + I
    d = At.sum(-1).clamp_min(1e-6).pow(-0.5)
    return torch.diag_embed(d) @ At @ torch.diag_embed(d)


def fscore(pred, label_hot, k):
    idx = torch.topk(pred[:, 1, :], k, dim=1).indices
    hits = torch.gather(label_hot, 1, idx).float().sum(1)
    return (hits / k).mean().item()


def run_epoch(loader, models, opt, mode, ablate_mem=False):
    gcn_list, gru, gat, mem = models
    total_loss, total_f, n = 0.0, 0.0, 0
    for A_pad, x, mask, lab_local in loader:
        B, T, U, _ = x.shape
        if opt is not None:
            opt.zero_grad()
        outs, props = [], []
        for t in range(T):
            m = mask[:, t]
            A_t = A_pad * (m.unsqueeze(1) * m.unsqueeze(2))
            prop = torch.bmm(lap(A_t), x[:, t])
            g = gcn_list[t]([None, None, None, x], t, A_t)
            outs.append(g); props.append(prop)
        out = torch.cat([torch.stack(outs, 1), torch.stack(props, 1)], dim=3)
        if mem is not None:
            mem_out = mem(x)
            if MEM_DUMP is not None and mode == 'test':
                MEM_DUMP.append(mem_out.detach().cpu()[:, :A.pick_T_num].reshape(-1, mem_out.shape[-1]))
            if ablate_mem:
                mem_out = torch.zeros_like(mem_out)      # 消融：训练后把记忆通道置零
            out = torch.cat([out, mem_out], dim=3)

        h, _ = gru(out.permute(0, 2, 1, 3).reshape(B * U, T, -1))
        pred = h.reshape(B, U, T, -1).permute(0, 2, 1, 3)

        pred_att = torch.zeros(B, U, 2, device=DEV)
        ADG = torch.ones(T, T, device=DEV)
        for b in range(B):
            pred_att[b] = gat(pred[b], ADG)
        pred = pred_att.transpose(1, 2)

        label_hot = torch.zeros(B, U, device=DEV)
        label_hot.scatter_(1, lab_local, 1.0)
        loss = gcn_list[0].weight_loss(pred=pred, label_sourceNum=lab_local,
                                       label_hot=label_hot.long(),
                                       prob_pred=torch.stack(outs, 1)[:, 0].squeeze(-1))
        if mode == 'train':
            loss.backward(); opt.step()
        total_loss += loss.item() * B
        total_f += fscore(pred, label_hot, A.source_num) * B
        n += B
    return total_loss / n, total_f / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', default='data/bench')
    ap.add_argument('--dataset', default='Karate')
    ap.add_argument('--nodes', type=int, required=True)
    ap.add_argument('--sources', type=int, required=True)
    ap.add_argument('--samples', type=int, default=1000)
    ap.add_argument('--folds', type=int, default=2)
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--filters', default='16')
    ap.add_argument('--n-feat', type=int, default=8, choices=[2, 8])
    ap.add_argument('--memory', type=int, default=0)
    ap.add_argument('--mem-dim', type=int, default=8)
    ap.add_argument('--seed', type=int, default=111)
    ap.add_argument('--lr', type=float, default=0.003)
    ap.add_argument('--dump-mem', default='', help='把测试集记忆输出存到该 npz，用于有效秩分析')
    ns = ap.parse_args()
    build_args(ns)

    net = ns.dataset.lower()
    rnd_state = np.random.RandomState(ns.seed)
    dr = DataReader(data_dir=os.path.join(ns.data_root, ns.dataset) + '/',
                    rnd_state=rnd_state, folds=ns.folds)
    A_csr = dr.data['adj_csr']

    rel = absf = None
    if ns.n_feat == 8:
        rel = np.load(os.path.join(ns.data_root, 'static_Feas_%s.npy' % net))
        absf = np.load(os.path.join(ns.data_root, 'static_Feas_%s_4567.npy' % net))
        print('features: 2 + %d + %d = 8' % (rel.shape[-1], absf.shape[-1]))

    print('dataset=%s nodes=%d sources=%d n_feat=%d' % (ns.dataset, ns.nodes, ns.sources, ns.n_feat))
    results = []
    for fold in range(ns.folds):
        def make(split, shuffle):
            ds = SubData(dr, fold, split, rel, absf, ns.n_feat)
            return DataLoader(ds, batch_size=ns.batch, shuffle=shuffle, num_workers=0,
                              collate_fn=lambda b: collate_subgraph(b, A_csr))
        train_loader, test_loader = make('train', True), make('test', False)

        gcn_list = [GCN(in_features=2, out_features=1, filters=A.filters, n_hidden=0,
                        dropout=0.2, behavior_identity=False, FC=True, Dice_M1=None).to(DEV)
                    for _ in range(A.pick_T_num)]
        gru = nn.GRU(1 + ns.n_feat + (ns.mem_dim if ns.memory else 0), hidden_size=2, num_layers=3,
                     batch_first=True, bidirectional=True).to(DEV)
        gat = GAT(nfeat=4, nhid=-1, nclass=2, dropout=0, alpha=0.01, nheads=4).to(DEV)
        mem = NodeShortTermMemory(in_dim=ns.n_feat, d_mem=ns.mem_dim).to(DEV) if ns.memory else None

        params = sum([list(g.parameters()) for g in gcn_list], []) + list(gru.parameters()) + list(gat.parameters())
        if mem is not None:
            params += list(mem.parameters())
        opt = torch.optim.Adam(params, lr=ns.lr)

        t0 = time.time()
        for ep in range(ns.epochs):
            [g.train() for g in gcn_list]; gru.train(); gat.train()
            if mem is not None:
                mem.train()
            tl, tf = run_epoch(train_loader, (gcn_list, gru, gat, mem), opt, 'train')
        [g.eval() for g in gcn_list]; gru.eval(); gat.eval()
        global MEM_DUMP
        if ns.dump_mem and mem is not None:
            MEM_DUMP = []
        with torch.no_grad():
            vl, vf = run_epoch(test_loader, (gcn_list, gru, gat, mem), None, 'test')
            if mem is not None:
                _, vf0 = run_epoch(test_loader, (gcn_list, gru, gat, mem), None, 'test', ablate_mem=True)
                print('fold %d  记忆置零后 F=%.4f  记忆贡献=%.4f' % (fold + 1, vf0, vf - vf0), flush=True)
        results.append(vf)
        print('fold %d  TRAIN_F=%.4f  TEST_F=%.4f  loss=%.4f  (%.0fs)'
              % (fold + 1, tf, vf, vl, time.time() - t0), flush=True)

    print('MEAN_TEST_F = %.4f  (folds: %s)' % (np.mean(results), [round(x, 4) for x in results]))
    if ns.dump_mem and MEM_DUMP:
        arr = torch.cat(MEM_DUMP, 0).numpy()
        np.savez(ns.dump_mem, mem=arr)
        print('memory dump saved: %s  shape=%s' % (ns.dump_mem, arr.shape))


if __name__ == '__main__':
    main()
