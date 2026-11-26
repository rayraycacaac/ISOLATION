# -*- coding: utf-8 -*-
"""
gen_real_data.py — 真实拓扑 + IC 传播, 生成 swaglink DataReader 格式数据

与 FGSSI (Table I / Sec IV-C) 对齐:
  - 数据集: karate(34/78), jazz(198/2742), facebook(4039/88234) —— 即论文 G1~G3
  - 传播模型: IC (Independent Cascade), 低感染率
  - ground-truth 源: 10% 节点
  - 快照: 传播过程中随机抽取 pick_T 个不同时间戳 (FGSSI: random snapshots)

用法:
  python gen_real_data.py --dataset karate   --graphs 1000
  python gen_real_data.py --dataset jazz     --graphs 1000
  python gen_real_data.py --dataset facebook --graphs 1000
"""
import argparse
import gzip
import json
import os

import networkx as nx
import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(CODE, 'data', 'raw')

DEFAULTS = {
    'karate':     dict(p=0.15),
    'jazz':       dict(p=0.035),
    'facebook':   dict(p=0.03),
    'twitch_es':  dict(p=0.03),
    'page_large': dict(p=0.05),
    'gowalla':    dict(p=0.08),
}


def load_graph(name):
    """返回最大连通分量, 节点重编号为 0..N-1"""
    if name == 'karate':
        G = nx.karate_club_graph()
    elif name == 'jazz':
        path = os.path.join(RAW, 'out.arenas-jazz')
        edges = []
        with open(path) as f:
            for line in f:
                if line.startswith('%') or not line.strip():
                    continue
                u, v = line.split()[:2]
                if u != v:
                    edges.append((int(u), int(v)))
        G = nx.Graph(edges)
    elif name == 'facebook':
        edges = []
        with gzip.open(os.path.join(RAW, 'facebook_combined.txt.gz'), 'rt') as f:
            for line in f:
                u, v = line.split()[:2]
                edges.append((int(u), int(v)))
        G = nx.Graph(edges)
    elif name in ('twitch_es', 'page_large'):
        fname = 'twitch_ES_edges.csv' if name == 'twitch_es' \
            else 'musae_facebook_edges.csv'
        G = nx.Graph()
        with open(os.path.join(RAW, fname)) as f:
            next(f)  # 表头
            for line in f:
                u, v = line.strip().split(',')[:2]
                G.add_edge(int(u), int(v))
    elif name == 'gowalla':
        G = nx.Graph()
        with gzip.open(os.path.join(RAW, 'loc-gowalla_edges.txt.gz'), 'rt') as f:
            for line in f:
                u, v = line.split()[:2]
                G.add_edge(int(u), int(v))
    else:
        raise ValueError('unknown dataset: ' + name)
    G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    G = nx.convert_node_labels_to_integers(G)
    return G


def ic_snapshots(src, dst, N, sources, p, rng, pick_T=5, max_steps=30):
    """IC 传播 (向量化); 返回随机抽取的 pick_T 个时间戳快照 [T, N]"""
    infected = np.zeros(N, dtype=bool)
    infected[sources] = True
    active = np.zeros(N, dtype=bool)
    active[sources] = True
    snaps = [infected.astype(np.int8).copy()]
    for _ in range(max_steps):
        emask = active[src] & (~infected[dst])
        if not emask.any():
            break
        trial = rng.rand(int(emask.sum())) < p
        newly = np.zeros(N, dtype=bool)
        newly[dst[emask][trial]] = True
        newly &= ~infected
        if not newly.any():
            break
        infected |= newly
        active = newly
        snaps.append(infected.astype(np.int8).copy())
    if len(snaps) >= pick_T:
        idx = sorted(rng.choice(len(snaps), size=pick_T, replace=False).tolist())
    else:
        idx = list(range(len(snaps))) + [len(snaps) - 1] * (pick_T - len(snaps))
    return np.stack([snaps[i] for i in idx]), len(snaps)


def lpsi_inverse(adj, weight=0.5):
    """(I - w*S)^{-1} 只需计算一次, 所有图/快照复用"""
    d = adj.sum(1)
    with np.errstate(divide='ignore'):
        dn = np.power(d, -0.5)
    dn[np.isinf(dn)] = 0.0
    S = np.diag(dn) @ adj @ np.diag(dn)
    return np.linalg.inv(np.identity(adj.shape[0]) - weight * S).astype(np.float32)


def compute_features(invA, snaps):
    """snaps: [T, N] 0/1 -> feats: [T, N, 4]  (d1=Y, d2=lpsi(Y), d3=lpsi(Y+), d4=lpsi(Y-))"""
    Y = (snaps.astype(np.float32) * 2 - 1)      # 未感染记 -1 (LPSI 约定)
    V3 = Y.copy()
    V3[V3 == -1] = 0
    V4 = Y.copy()
    V4[V4 == 1] = 0
    d2 = (invA @ Y.T).T
    d3 = (invA @ V3.T).T
    d4 = (invA @ V4.T).T
    return np.stack([Y, d2, d3, d4], axis=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=list(DEFAULTS.keys()))
    ap.add_argument('--graphs', type=int, default=1000)
    ap.add_argument('--p', type=float, default=None)
    ap.add_argument('--pick-T', type=int, default=5)
    ap.add_argument('--src-ratio', type=float, default=0.1)
    ap.add_argument('--seed', type=int, default=111)
    cfg = ap.parse_args()

    p = cfg.p if cfg.p is not None else DEFAULTS[cfg.dataset]['p']
    rng = np.random.RandomState(cfg.seed)
    name = {'karate': 'Karate', 'jazz': 'Jazz', 'facebook': 'Facebook',
              'twitch_es': 'TwitchES', 'page_large': 'PageLarge',
              'gowalla': 'Gowalla'}[cfg.dataset]
    out = os.path.join(CODE, 'data', name)
    os.makedirs(out, exist_ok=True)

    G = load_graph(cfg.dataset)
    N = G.number_of_nodes()
    E = G.number_of_edges()
    k_src = max(1, int(round(cfg.src_ratio * N)))
    print('[%s] N=%d E=%d avg_deg=%.2f  源节点数=%d  IC p=%.3f'
          % (cfg.dataset, N, E, 2.0 * E / N, k_src, p), flush=True)

    adj = nx.to_numpy_array(G, dtype=np.float32)
    invA = lpsi_inverse(adj)
    edges = np.array(list(G.edges()), dtype=np.int64)
    src = np.concatenate([edges[:, 0], edges[:, 1]])
    dst = np.concatenate([edges[:, 1], edges[:, 0]])

    with open(os.path.join(out, '%s_A.txt' % name), 'w') as f:
        for u, v in G.edges():
            f.write('%d %d\n' % (u, v))

    f_lab = open(os.path.join(out, '%s_graph_labels.txt' % name), 'w')
    f_snap = open(os.path.join(out, '%s_snapshots.txt' % name), 'w')
    f_feat = [open(os.path.join(out, '%s_features_T%d.txt' % (name, t)), 'w')
              for t in range(cfg.pick_T)]

    inf_ratios, casc_len = [], []
    for g in range(cfg.graphs):
        sources = rng.choice(N, size=k_src, replace=False)
        snaps, L = ic_snapshots(src, dst, N, sources, p, rng, pick_T=cfg.pick_T)
        casc_len.append(L)
        inf_ratios.append(float(snaps.max(axis=0).mean()))
        feats = compute_features(invA, snaps)
        f_lab.write(' '.join(map(str, sorted(sources.tolist()))) + ' \n')
        for t in range(cfg.pick_T):
            f_snap.write(' '.join(map(str, snaps[t].tolist())) + '\n')
        for t in range(cfg.pick_T):
            for n in range(N):
                f_feat[t].write(' '.join('%.6f' % x for x in feats[t, n]) + '\n')
        if (g + 1) % 200 == 0:
            print('  generated %d/%d  (mean infected %.3f)'
                  % (g + 1, cfg.graphs, np.mean(inf_ratios)), flush=True)

    f_lab.close()
    f_snap.close()
    for f in f_feat:
        f.close()

    meta = dict(dataset=name, nodes=N, edges=E, graphs=cfg.graphs,
                source_num=k_src, ic_p=p, pick_T=cfg.pick_T, seed=cfg.seed,
                mean_infected_ratio=float(np.mean(inf_ratios)),
                mean_cascade_len=float(np.mean(casc_len)))
    with open(os.path.join(out, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print('done -> %s  mean_infected=%.3f  mean_cascade_len=%.1f'
          % (out, meta['mean_infected_ratio'], meta['mean_cascade_len']), flush=True)


if __name__ == '__main__':
    main()