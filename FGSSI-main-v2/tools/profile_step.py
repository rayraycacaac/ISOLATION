# -*- coding: utf-8 -*-
"""Time each block of one training iteration with synthetic tensors (no dataset needed)."""
import os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import args as A

A.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
A.filters = [16]
sys.argv = ['x']
from model import GCN, GAT

V, T, C, B = 4039, 5, 8, 8
dev = A.device


def t(fn, n=3, label=''):
    fn()
    torch.cuda.synchronize() if dev.type == 'cuda' else None
    s = time.time()
    for _ in range(n):
        fn()
    torch.cuda.synchronize() if dev.type == 'cuda' else None
    ms = (time.time() - s) / n * 1000
    print('%-34s %8.1f ms' % (label, ms))
    return ms


adj = torch.rand(V, V, device=dev)
adj = (adj > 0.99).float()
adj = ((adj + adj.t()) > 0).float()
eye = torch.eye(V, device=dev)
D = torch.diag(adj.sum(1)) ** (-0.5)
D[torch.isinf(D)] = 0
A_hat = (D @ (adj + eye) @ D).float()

x = torch.rand(B, T, V, C, device=dev)
out_cls = torch.rand(B, T, V, 1, device=dev)
feat = torch.cat((torch.rand(B, T, V, 1, device=dev), x), dim=3) \
             .permute(0, 2, 1, 3).reshape(B * V, T, C + 1)
pred = torch.rand(B, T, V, 4, device=dev)
ADG = torch.ones(T, T, device=dev)

t(lambda: A_hat @ (adj + eye) @ A_hat, 3, 'laplacian (2x V^3 matmul)')
t(lambda: torch.einsum('ij,btjc->btic', A_hat, x), 3, 'einsum A_hat @ x')
t(lambda: torch.matmul(A_hat, x.reshape(B * T, V, C)), 3, 'matmul A_hat @ x (B*T,V,C)')

gcn = [GCN(in_features=2, out_features=1, filters=A.filters, n_hidden=0, dropout=0.2,
           behavior_identity=True, FC=True, Dice_M1=eye).to(dev) for _ in range(T)]
data = [adj.unsqueeze(0), None, None, x, None]
t(lambda: [g(data, i) for i, g in enumerate(gcn)], 3, 'GCN forward x5')

gru = torch.nn.GRU(9, 2, num_layers=3, batch_first=True, bidirectional=True).to(dev)
t(lambda: gru(feat), 3, 'GRU over B*V sequences')

gat = GAT(nfeat=4, nhid=-1, nclass=2, dropout=0, alpha=0.01, nheads=4).to(dev)
def gat_all():
    with torch.no_grad():
        for b in range(B):
            gat(pred[b], ADG)
t(gat_all, 3, 'GAT x B samples')

# full step incl. backward
full = torch.cat((out_cls, x), dim=3)
opt = torch.optim.Adam(sum([list(g.parameters()) for g in gcn], []) + list(gru.parameters()) + list(gat.parameters()), lr=1e-3)
def step():
    opt.zero_grad()
    outs = [g(data, i) for i, g in enumerate(gcn)]
    o = torch.stack(outs, dim=1)
    f = torch.cat((o, x), dim=3)
    seq = f.permute(0, 2, 1, 3).reshape(B * V, T, C + 1)
    h, _ = gru(seq)
    p = h.reshape(B, V, T, -1).permute(0, 2, 1, 3)
    loss = p.pow(2).mean() + A_hat.sum() * 0
    loss.backward()
    opt.step()
t(step, 2, 'full train step (fwd+bwd)')
