# -*- coding: utf-8 -*-
"""稀疏子图训练（论文式）：邻接始终以 scipy CSR 保存，绝不 densify。

为什么需要：G6 有 196591 节点，感染 30% 时子图 U≈59k，
稠密邻接 U²×4B = 14 GB；稀疏邻接只有 ~400k 条边 ≈ 10 MB。

用法：
  python tools/train_subgraph_sparse.py --data-root data/bench --dataset Page_large \
         --nodes 22470 --sources 2247 --folds 2 --epochs 3
  加 --otf 1 表示特征在训练时按需计算（G6 特征 npy 有 24 GB，必须用这个）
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
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import args as A
from dataReader import DataReader
from model import GCN, GAT, NodeShortTermMemory, AgentConsensus

DEV = None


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


def laplacian_csr(A):
    """D^-1/2 (A + I) D^-1/2，输入输出都是 CSR。"""
    n = A.shape[0]
    A1 = A + sp.eye(n, format='csr', dtype=np.float32)
    d = np.asarray(A1.sum(1)).ravel()
    dinv = (1.0 / np.sqrt(np.maximum(d, 1e-6))).astype(np.float32)
    D = sp.diags(dinv, format='csr')
    return (D @ A1 @ D).astype(np.float32).tocsr()


def to_torch_sparse(csr):
    coo = csr.tocoo()
    idx = torch.from_numpy(np.vstack([coo.row, coo.col]).astype(np.int64)).to(DEV)
    val = torch.from_numpy(coo.data.astype(np.float32)).to(DEV)
    return torch.sparse_coo_tensor(idx, val, coo.shape, device=DEV).coalesce()


class SparseSubData(Dataset):
    """每个样本返回 (idx, snapshots(T,V), labels, 子图 CSR, 特征(T,V,C) 或 None)"""

    def __init__(self, dr, fold, split, A_csr, rel, absf, n_feat, otf, cent=None):
        self.idx = dr.data['splits'][fold][split]
        self.snaps = dr.data['snapshots']
        self.labels = dr.data['targets']
        self.A = A_csr
        self.rel = rel
        self.absf = absf
        self.n_feat = n_feat
        self.otf = otf
        self.lazy = bool(dr.data.get('lazy_features', False))
        self.onehot = None if self.lazy else [dr.data['features_T%d' % t] for t in range(A.pick_T_num)]
        if otf:
            deg = np.asarray(A_csr.sum(1)).ravel().astype(np.float32)
            self.deg = deg
            self.max_deg = float(deg.max())
            # 特征向量中心性由外部计算并传入（幂迭代，G6 上 networkx 太慢）
            self.cent = cent

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        g = int(self.idx[i])
        snap = np.asarray(self.snaps[g])                    # (T,V)
        lab = np.asarray(self.labels[g])
        U = np.where(snap[-1] > 0)[0]
        if len(U) == 0:
            U = np.array([0])
        A_sub = self.A[U][:, U].tocsr()                     # 稀疏，不 densify

        feats = []
        for t in range(A.pick_T_num):
            f2 = (np.stack([1.0 - snap[t], snap[t].astype(np.float32)], axis=-1)
                  if self.lazy else self.onehot[t][g])
            if self.n_feat == 2:
                feats.append(f2[U])
            elif not self.otf:
                feats.append(np.concatenate([f2, self.rel[g, t], self.absf[g, t]], 1)[U])
            else:
                # 按需计算：相对感染率 + 绝对感染数
                inf = self.A @ snap[t].astype(np.float32)   # (V,) 已感染邻居数
                rel = inf[U] / np.maximum(self.deg[U], 1e-6)
                h4 = self.deg[U] / self.max_deg
                h6 = inf[U] / self.max_deg
                h7 = (self.deg[U] - inf[U]) / self.max_deg
                h5 = self.cent[U] / max(float(self.cent.max()), 1e-6)
                f = np.stack([f2[U, 0], f2[U, 1], rel, 1.0 - rel, h4, h5, h6, h7], 1)
                feats.append(f.astype(np.float32))
        pos = {int(x): k for k, x in enumerate(U)}
        lab_local = np.array([pos[int(x)] for x in lab], dtype=np.int64)
        return U, snap[:, U], lab_local, A_sub, np.stack(feats)


def collate(batch):
    return batch       # 稀疏路径逐样本处理，不做 padding


def gcn_forward_sparse(gcn, x_t, Ah_t, Ah_dense=None):
    """x_t: (U, C) 特征；Ah_t: 稀疏 Laplacian。复刻 GCN.forward 的单层逻辑。"""
    conv = gcn.gconv[0]
    support = x_t[:, :2] @ conv.weight                  # (U, C_out)
    out = torch.sparse.mm(Ah_t, support)
    if conv.bias is not None:
        out = out + conv.bias
    out = F.relu(out)
    out = gcn.fc(out)
    return out


def fscore(pred, label_hot, k):
    # pred: (B, 2, U)；k 必须相对"节点维"(dim=2) 取，不能相对类别维
    k_eff = min(k, pred.shape[2])
    idx = torch.topk(pred[:, 1, :], k_eff, dim=1).indices
    hits = torch.gather(label_hot, 1, idx).float().sum(1)
    return (hits / k).mean().item()


def run_epoch(loader, models, opt, mode, ablate_mem=False, ablate_agent=False):
    # models: (gcn_list, gru, gat, mem, agent)
    gcn_list, gru, gat, mem, agent = models
    tot_loss, tot_f, n = 0.0, 0.0, 0
    for batch in loader:
        if opt is not None:
            opt.zero_grad()
        batch_loss = 0.0
        batch_f = 0.0
        for (U, snapU, lab_local, A_sub, feats) in batch:
            Ulen = len(U)
            x = torch.from_numpy(feats).float().to(DEV)      # (T,U,C)
            m = torch.from_numpy(snapU.astype(np.float32)).to(DEV)  # (T,U)
            outs, props = [], []
            for t in range(A.pick_T_num):
                mt = np.asarray(snapU[t], dtype=bool)
                A_t = sp.diags(mt.astype(np.float32)) @ A_sub @ sp.diags(mt.astype(np.float32))
                Ah = laplacian_csr(A_t)
                Ah_t = to_torch_sparse(Ah)
                g = gcn_forward_sparse(gcn_list[t], x[t], Ah_t)
                prop = torch.sparse.mm(Ah_t, x[t])
                outs.append(g); props.append(prop)
            out = torch.cat([torch.stack(outs, 0), torch.stack(props, 0)], dim=2)  # (T,U,1+C)
            if agent is not None:
                _coo = A_sub.tocoo()
                _ei = torch.from_numpy(np.vstack([_coo.row, _coo.col]).astype(np.int64)).to(DEV)
                a_out = agent(x.unsqueeze(0), _ei, Ulen)[0]
                if ablate_agent:
                    a_out = torch.zeros_like(a_out)
                out = torch.cat([out, a_out], dim=2)
            if mem is not None:
                # 完整轨迹 (1,T,U,d_mem) -> (T,U,d_mem)；不能只取 t=0 再广播
                mem_out = mem(x.unsqueeze(0))[0]
                if ablate_mem:
                    mem_out = torch.zeros_like(mem_out)   # 消融：把记忆分支置零
                out = torch.cat([out, mem_out], dim=2)

            seq_in = out.permute(1, 0, 2)                          # (U,T,C)
            h, _ = gru(seq_in)
            pred4 = h.permute(1, 0, 2)                             # (T,U,4)
            ADG = torch.ones(A.pick_T_num, A.pick_T_num, device=DEV)
            pred2 = gat(pred4, ADG)                                # (U,2)
            pred = pred2.transpose(0, 1).unsqueeze(0)              # (1,2,U)

            label_hot = torch.zeros(1, Ulen, device=DEV)
            lh = torch.from_numpy(lab_local).long().to(DEV).view(1, -1)
            label_hot.scatter_(1, lh, 1.0)
            loss = gcn_list[0].weight_loss(pred=pred, label_sourceNum=lh,
                                           label_hot=label_hot.long(),
                                           prob_pred=torch.stack(outs, 0)[0].squeeze(-1).unsqueeze(0))
            if mode == 'train':
                (loss / len(batch)).backward()          # 逐样本累积，按批大小平均，避免梯度随 batch 放大
            batch_loss += loss.item()
            batch_f += fscore(pred, label_hot, A.source_num)
            n += 1
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
        if mode == 'train' and opt is not None:
            opt.step()
        tot_loss += batch_loss
        tot_f += batch_f
    return tot_loss / max(n, 1), tot_f / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', default='data/bench')
    ap.add_argument('--dataset', default='Page_large')
    ap.add_argument('--nodes', type=int, required=True)
    ap.add_argument('--sources', type=int, required=True)
    ap.add_argument('--samples', type=int, default=1000)
    ap.add_argument('--folds', type=int, default=2)
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--filters', default='16')
    ap.add_argument('--n-feat', type=int, default=8)
    ap.add_argument('--otf', type=int, default=0, help='1=特征按需计算（G6 必须）')
    ap.add_argument('--memory', type=int, default=0)
    ap.add_argument('--agent', type=int, default=0, help='1=启用智能体通信+马尔科夫平衡')
    ap.add_argument('--agent-dim', type=int, default=8)
    ap.add_argument('--agent-rounds', type=int, default=3)
    ap.add_argument('--agent-alpha', type=float, default=0.5)
    ap.add_argument('--mem-dim', type=int, default=8)
    ap.add_argument('--seed', type=int, default=111)
    ap.add_argument('--lr', type=float, default=0.003)
    ns = ap.parse_args()
    build_args(ns)

    net = ns.dataset.lower()
    dr = DataReader(data_dir=os.path.join(ns.data_root, ns.dataset) + '/',
                    rnd_state=np.random.RandomState(ns.seed), folds=ns.folds)
    A_csr = dr.data['adj_csr']
    print('dataset=%s nodes=%d sources=%d otf=%d' % (ns.dataset, ns.nodes, ns.sources, ns.otf))

    rel = absf = None
    if ns.n_feat == 8 and not ns.otf:
        rel = np.load(os.path.join(ns.data_root, 'static_Feas_%s.npy' % net))
        absf = np.load(os.path.join(ns.data_root, 'static_Feas_%s_4567.npy' % net))

    cent = None
    if ns.otf:
        cpath = os.path.join(ns.data_root, 'centrality_%s.npy' % net)
        if os.path.exists(cpath):
            cent = np.load(cpath)
            print('centrality loaded from cache')
        else:
            print('computing eigenvector centrality (power iteration)...')
            v = np.ones(ns.nodes, dtype=np.float32)
            for _ in range(30):
                v = A_csr @ v
                nv = float(np.linalg.norm(v)) or 1.0
                v = v / nv
            cent = v
            np.save(cpath, cent)
            print('centrality cached ->', cpath)

    for fold in range(ns.folds):
        def make(split, shuffle):
            ds = SparseSubData(dr, fold, split, A_csr, rel, absf, ns.n_feat, bool(ns.otf), cent=cent)
            return DataLoader(ds, batch_size=ns.batch, shuffle=shuffle, num_workers=0, collate_fn=collate)
        tr, te = make('train', True), make('test', False)

        gcn_list = [GCN(in_features=2, out_features=1, filters=A.filters, n_hidden=0,
                        dropout=0.2, behavior_identity=False, FC=True, Dice_M1=None).to(DEV)
                    for _ in range(A.pick_T_num)]
        gru = nn.GRU(1 + ns.n_feat + (ns.mem_dim if ns.memory else 0) + (1 if ns.agent else 0), hidden_size=2, num_layers=3,
                     batch_first=True, bidirectional=True).to(DEV)
        gat = GAT(nfeat=4, nhid=-1, nclass=2, dropout=0, alpha=0.01, nheads=4).to(DEV)
        mem = NodeShortTermMemory(in_dim=ns.n_feat, d_mem=ns.mem_dim).to(DEV) if ns.memory else None
        agent = AgentConsensus(in_dim=ns.n_feat, d_state=ns.agent_dim,
                               n_rounds=ns.agent_rounds, alpha=ns.agent_alpha).to(DEV) if ns.agent else None
        params = sum([list(g.parameters()) for g in gcn_list], []) + list(gru.parameters()) + list(gat.parameters())
        if mem is not None:
            params += list(mem.parameters())
        if agent is not None:
            params += list(agent.parameters())
        opt = torch.optim.Adam(params, lr=ns.lr)

        for ep in range(ns.epochs):
            [g.train() for g in gcn_list]; gru.train(); gat.train()
            t0 = time.time()
            tl, tf = run_epoch(tr, (gcn_list, gru, gat, mem, agent), opt, 'train')
            print('fold %d epoch %d  train loss=%.4f F=%.4f  (%.0fs)' % (fold + 1, ep + 1, tl, tf, time.time() - t0), flush=True)
        [g.eval() for g in gcn_list]; gru.eval(); gat.eval()
        with torch.no_grad():
            vl, vf = run_epoch(te, (gcn_list, gru, gat, mem, agent), None, 'test')
            if mem is not None:
                _, vf0 = run_epoch(te, (gcn_list, gru, gat, mem, agent), None, 'test', ablate_mem=True)
                print('fold %d  TEST_F=%.4f | 记忆置零后 F=%.4f | 记忆贡献=%.4f'
                      % (fold + 1, vf, vf0, vf - vf0), flush=True)
            if agent is not None:
                _, vf1 = run_epoch(te, (gcn_list, gru, gat, mem, agent), None, 'test', ablate_agent=True)
                print('fold %d  TEST_F=%.4f | 智能体置零后 F=%.4f | 智能体贡献=%.4f'
                      % (fold + 1, vf, vf1, vf - vf1), flush=True)
        print('fold %d  TEST_F=%.4f  loss=%.4f' % (fold + 1, vf, vl), flush=True)


if __name__ == '__main__':
    main()
