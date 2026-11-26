# -*- coding: utf-8 -*-
"""验证: (1) GAT 单样本路径 vs batched 路径数值等价; (2) DuelingQNet 单图 vs 批量padding 等价;
(3) backbone 前向提速倍数"""
import time
import numpy as np
import torch

import args
args.device = 'cuda'
args.network_verNum = 198
args.pick_T_num = 5

from model import GAT
from rl_keynode import DuelingQNet

torch.manual_seed(0)
np.random.seed(0)

# ---------- 1. GAT 等价性 ----------
gat = GAT(nfeat=8, nhid=-1, nclass=2, dropout=0, alpha=0.01, nheads=8).cuda().eval()
x = torch.randn(4, 5, 198, 8, device='cuda')
A = torch.ones(198, 198, device='cuda')
with torch.no_grad():
    outs = torch.stack([gat(x[b], A) for b in range(4)])
    outb = gat(x, A)
d1 = (outs - outb).abs().max().item()
print('[GAT] single-vs-batched max diff = %.3e' % d1)

# ---------- 2. DuelingQNet 等价性 (变长 m, padding) ----------
net = DuelingQNet(13, 64).cuda().eval()
ms = [5, 9, 7]
xs, As = [], []
for m in ms:
    xs.append(np.random.randn(m, 13).astype(np.float32))
    adj = (np.random.rand(m, m) > 0.6).astype(np.float32)
    adj = np.maximum(adj, adj.T) + np.eye(m, dtype=np.float32)
    As.append(adj)
with torch.no_grad():
    qs_single = [net(torch.from_numpy(x).cuda(), torch.from_numpy(a).cuda()) for x, a in zip(xs, As)]
    m_max = max(ms)
    xb = torch.zeros(3, m_max, 13); Ab = torch.zeros(3, m_max, m_max); nmb = torch.zeros(3, m_max)
    for i, (x, a) in enumerate(zip(xs, As)):
        m = x.shape[0]
        xb[i, :m] = torch.from_numpy(x); Ab[i, :m, :m] = torch.from_numpy(a); nmb[i, :m] = 1.0
    qb = net(xb.cuda(), Ab.cuda(), node_mask=nmb.cuda())
d2 = max(float((qs_single[i] - qb[i, :ms[i]]).abs().max()) for i in range(3))
print('[DQN] single-vs-batched max diff = %.3e' % d2)

# ---------- 3. 速度对比: 逐样本循环 (旧) vs batched (新), 模拟 Facebook 规模 ----------
for (B, N) in [(32, 4039), (1, 4039), (32, 198)]:
    args.network_verNum = N
    x = torch.randn(B, 5, N, 8, device='cuda')
    A = torch.ones(N, N, device='cuda')
    with torch.no_grad():
        for _ in range(2): gat(x, A); [gat(x[b], A) for b in range(B)]
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(5):
            for b in range(B): gat(x[b], A)
        torch.cuda.synchronize()
        t_loop = (time.time() - t0) / 5
        t0 = time.time()
        for _ in range(5): gat(x, A)
        torch.cuda.synchronize()
        t_batch = (time.time() - t0) / 5
    print('[Speed] B=%d N=%d  loop=%.3fs  batched=%.4fs  speedup=%.1fx'
          % (B, N, t_loop, t_batch, t_loop / max(t_batch, 1e-9)))

print('ALL TESTS DONE')
