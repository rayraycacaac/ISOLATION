# -*- coding: utf-8 -*-
"""
gen_karate_data.py — 生成符合 swaglink DataReader 格式的合成 Karate 数据集 (SI 传播)
仅用于跑通全流程; 拿到真实数据后替换 ./data/Karate/ 下的文件即可
"""
import os
import numpy as np
import networkx as nx

rng = np.random.RandomState(111)

N = 34
G_NUM = 1000
T = 5
SOURCE_NUM = 10
P_INF = 0.25
MAX_INF_RATIO = 0.8
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'Karate')
os.makedirs(OUT, exist_ok=True)

G = nx.karate_club_graph()
edges = list(G.edges())
adj = nx.to_numpy_array(G)


def si_simulate(sources, p, steps, max_ratio):
    infected = np.zeros(N, dtype=int)
    infected[list(sources)] = 1
    snaps = []
    for _ in range(steps):
        new_infected = infected.copy()
        for v in np.where(infected == 1)[0]:
            for u in G.neighbors(v):
                if infected[u] == 0 and rng.rand() < p:
                    new_infected[u] = 1
        infected = new_infected
        snaps.append(infected.copy())
        if infected.mean() >= max_ratio:
            break
    while len(snaps) < steps:
        snaps.append(snaps[-1].copy())
    return np.array(snaps)


def lpsi(Y, adjM, weight=0.5):
    D = np.diag(adjM.sum(1))
    Dn = np.power(D, -0.5)
    Dn[np.isinf(Dn)] = 0
    S = Dn @ adjM @ Dn
    return (1 - weight) * np.linalg.solve(np.identity(adjM.shape[0]) - weight * S, Y)


def features(Y, adjM, weight=0.5):
    d1 = Y.copy().astype(float)
    d2 = lpsi(Y, adjM, weight)
    V3 = Y.copy(); V3[V3 == -1] = 0
    d3 = lpsi(V3, adjM, weight)
    V4 = Y.copy(); V4[V4 == 1] = 0
    d4 = lpsi(V4, adjM, weight)
    return np.stack([d1, d2, d3, d4], axis=1)


with open(os.path.join(OUT, 'Karate_A.txt'), 'w') as f:
    for u, v in edges:
        f.write('%d %d\n' % (u, v))

f_lab = open(os.path.join(OUT, 'Karate_graph_labels.txt'), 'w')
f_snap = open(os.path.join(OUT, 'Karate_snapshots.txt'), 'w')
f_feat = [open(os.path.join(OUT, 'Karate_features_T%d.txt' % t), 'w') for t in range(T)]

for g in range(G_NUM):
    sources = sorted(rng.choice(N, size=SOURCE_NUM, replace=False).tolist())
    snaps = si_simulate(sources, P_INF, T, MAX_INF_RATIO)
    f_lab.write(' '.join(map(str, sources)) + ' \n')
    for t in range(T):
        f_snap.write(' '.join(map(str, snaps[t].tolist())) + '\n')
    for t in range(T):
        Y = snaps[t] * 2 - 1  # 未感染记为 -1 (LPSI 约定)
        fea = features(Y, adj)
        for n in range(N):
            f_feat[t].write(' '.join('%.6f' % x for x in fea[n]) + '\n')
    if (g + 1) % 200 == 0:
        print('generated %d/%d' % (g + 1, G_NUM))

f_lab.close()
f_snap.close()
for f in f_feat:
    f.close()
print('done ->', OUT)
