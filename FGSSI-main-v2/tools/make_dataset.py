# -*- coding: utf-8 -*-
"""
Rebuild a dataset that is byte-format compatible with the authors' original files.

Why: the authors' data lives only on Google Drive (unreachable from this machine, no
GitHub release). This script uses the public SNAP Facebook graph (4039 nodes / 88234
edges, matching args.network_verNum) and simulates 1000 independent-cascade diffusion
processes to produce:

  data/Facebook/Facebook_A.txt              edge list (0-based)
  data/Facebook/Facebook_graph_labels.txt   404 source node ids per line
  data/Facebook/Facebook_snapshots.txt      5000 lines = 1000 samples x 5 steps, 4039 bits each
  data/static_Feas_facebook.npy             (1000,5,4039,2)  relative features h2,h3
  data/static_Feas_facebook_4567.npy        (1000,5,4039,4)  absolute features h4..h7
  data/Dice_facebook.npy                    (4039,4039)      node Dice similarity
  data/modelpara_trainingAvailable_abs.pth  propagation weights (Prop_esNet state_dict)

NOTE: this is a *format-compatible reconstruction*, good for running/debugging the code.
It will not reproduce the numbers in the paper. Drop the authors' data/ over this
directory to switch back to the real dataset.

Usage:
  python tools/make_dataset.py                  # p=0.012, 1000 samples
  python tools/make_dataset.py --p 0.02 --samples 200
"""

import argparse
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, 'data', 'raw', 'facebook_combined.txt')
DATA = os.path.join(ROOT, 'data')
FB = os.path.join(DATA, 'Facebook')

T_STEPS = 5          # args.pick_T_num
SOURCE_NUM = 404     # args.source_num
N_NODES = 4039       # args.network_verNum
N_SAMPLES = 1000     # args.graph_num


def log(msg):
    print('[%s] %s' % (time.strftime('%H:%M:%S'), msg), flush=True)


def load_edges():
    if not os.path.exists(RAW):
        raise SystemExit(
            'missing %s, download it first:\n'
            '  python -c "import urllib.request;open(r\'%s.gz\',\'wb\').write('
            'urllib.request.urlopen(\'https://snap.stanford.edu/data/facebook_combined.txt.gz\').read())"\n'
            '  then gunzip it to %s' % (RAW, RAW, RAW))
    pairs = np.loadtxt(RAW, dtype=np.int64)
    assert pairs.shape[1] == 2
    assert pairs.min() >= 0 and pairs.max() == N_NODES - 1, \
        'node ids do not match args.network_verNum'
    log('edges=%d nodes=%d' % (len(pairs), N_NODES))
    return pairs


def build_adj(pairs):
    rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
    cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
    data = np.ones(len(rows), dtype=np.float32)
    A = sp.csr_matrix((data, (rows, cols)), shape=(N_NODES, N_NODES))
    A.sum_duplicates()
    A.data[:] = 1.0
    return A


def build_source_probs(deg, mode, alpha=1.5, frac=0.2, persist_prob=0.85, rng=None):
    """设计源分布：返回长度 4039 的采样概率。

    uniform   : 均匀随机（对照；长期记忆的源频率槽恒为常数）
    degree    : p ∝ deg^alpha（"影响力大的节点更容易成为源"）
    persistent: 固定一批"惯犯"节点承载大部分源（长期记忆真正有信息的场景）
    """
    w = np.ones(N_NODES, dtype=np.float64)
    if mode == 'uniform':
        pass
    elif mode == 'degree':
        w = np.power(np.maximum(deg, 1.0), alpha)
    elif mode == 'persistent':
        k = max(int(frac * N_NODES), SOURCE_NUM)
        hot = rng.choice(N_NODES, k, replace=False)          # 固定的"惯犯"集合
        w = np.full(N_NODES, (1.0 - persist_prob) / N_NODES)
        # 惯犯之间再按 Zipf 分配，制造偏好差异
        zipf = 1.0 / np.power(np.arange(1, k + 1), 1.1)
        zipf /= zipf.sum()
        w[hot] += persist_prob * zipf
    else:
        raise ValueError('unknown source-mode: %s' % mode)
    w = w / w.sum()
    # 保底：每节点至少极小概率，避免 rng.choice 的边界问题
    return 0.999 * w + 0.001 / N_NODES


def simulate(A, p, samples, rng, skip=1, source_probs=None):
    """Step-wise independent cascade: every infected node tries each edge with prob p per step.

    skip=1 means the observation window starts one step *after* seeding, so the source set is
    not directly readable from the first snapshot (otherwise the task is trivial).
    """
    steps = T_STEPS + skip
    full = np.zeros((samples, steps, N_NODES), dtype=np.uint8)
    targets = np.zeros((samples, SOURCE_NUM), dtype=np.int64)
    for i in range(samples):
        if source_probs is None:
            seeds = rng.choice(N_NODES, SOURCE_NUM, replace=False)
        else:
            seeds = rng.choice(N_NODES, SOURCE_NUM, replace=False, p=source_probs)
        x = np.zeros(N_NODES, dtype=np.float32)
        x[seeds] = 1.0
        full[i, 0] = x.astype(np.uint8)
        targets[i] = np.sort(seeds)
        for t in range(1, steps):
            z = A @ x                                   # infected neighbours per node
            prob = 1.0 - np.power(1.0 - p, z, dtype=np.float32)
            new = (rng.random(N_NODES) < prob).astype(np.float32)
            x = np.maximum(x, new)                      # infection is irreversible
            full[i, t] = x.astype(np.uint8)
        if (i + 1) % 100 == 0:
            log('  simulate %d/%d samples' % (i + 1, samples))
    return full[:, skip:], targets


def write_graph_files(pairs, snapshots, targets):
    os.makedirs(FB, exist_ok=True)

    f_a = os.path.join(FB, 'Facebook_A.txt')
    with open(f_a, 'w') as f:
        for a, b in pairs:
            f.write('%d %d\n' % (a, b))
    log('wrote %s (%d lines)' % (f_a, len(pairs)))

    f_l = os.path.join(FB, 'Facebook_graph_labels.txt')
    with open(f_l, 'w') as f:
        for row in targets:
            f.write(' '.join(map(str, row.tolist())) + ' \n')
    log('wrote %s (%d lines)' % (f_l, len(targets)))

    f_s = os.path.join(FB, 'Facebook_snapshots.txt')
    lut = np.array(['0', '1'])
    with open(f_s, 'w') as f:
        for i in range(snapshots.shape[0]):
            for t in range(T_STEPS):
                f.write(' '.join(lut[snapshots[i, t]].tolist()) + ' \n')
    log('wrote %s (%d lines)' % (f_s, snapshots.shape[0] * T_STEPS))


def build_features(A, snapshots):
    deg = np.asarray(A.sum(1)).ravel().astype(np.float32)
    max_deg = float(deg.max())
    log('degree: min=%.0f max=%.0f mean=%.2f' % (deg.min(), max_deg, deg.mean()))

    samples, steps = snapshots.shape[0], snapshots.shape[1]
    inf_num = np.zeros((samples, steps, N_NODES), dtype=np.float32)
    for i in range(samples):
        for t in range(steps):
            inf_num[i, t] = A @ snapshots[i, t].astype(np.float32)
        if (i + 1) % 200 == 0:
            log('  infected-neighbour count %d/%d' % (i + 1, samples))

    # h2,h3: relative infection rate (staticFea_relative)
    rel = np.empty((samples, steps, N_NODES, 2), dtype=np.float32)
    rel[..., 0] = inf_num / deg
    rel[..., 1] = 1.0 - rel[..., 0]

    # h4..h7: normalised degree, eigenvector centrality, absolute infected/uninfected (staticFea_abs)
    import networkx as nx
    G = nx.from_numpy_array(A)
    log('eigenvector centrality ...')
    eig = nx.eigenvector_centrality_numpy(G)
    h5 = np.array([eig[i] for i in range(N_NODES)], dtype=np.float32)
    h4 = deg / max_deg

    abs_fea = np.empty((samples, steps, N_NODES, 4), dtype=np.float32)
    abs_fea[..., 0] = h4[None, None, :]
    abs_fea[..., 1] = h5[None, None, :]
    abs_fea[..., 2] = inf_num / max_deg
    abs_fea[..., 3] = (deg[None, None, :] - inf_num) / max_deg
    return rel, abs_fea


def build_dice(A):
    log('Dice similarity matrix (4039x4039) ...')
    M = A.toarray().astype(np.float32)
    deg = M.sum(1, keepdims=True)
    inter = M @ M.T
    denom = deg + deg.T
    np.maximum(denom, 1e-12, out=denom)
    S = 2.0 * inter / denom
    np.fill_diagonal(S, 1.0)
    return S.astype(np.float32)


def save(rel, abs_fea, S, A, p):
    np.save(os.path.join(DATA, 'static_Feas_facebook.npy'), rel)
    np.save(os.path.join(DATA, 'static_Feas_facebook_4567.npy'), abs_fea)
    np.save(os.path.join(DATA, 'Dice_facebook.npy'), S)

    import torch
    W = (A.toarray() * p).astype(np.float32)
    obj = {'net': None, 'net_params': {'weight': torch.from_numpy(W)},
           'optimizer': {}, 'epoch': 0}
    ck = os.path.join(DATA, 'modelpara_trainingAvailable_abs.pth')
    torch.save(obj, ck)
    # main.py:70 saves ..._abs_facebook.pth while main.py:432 loads ..._abs.pth;
    # write both names so either code path works.
    torch.save(obj, os.path.join(DATA, 'modelpara_trainingAvailable_abs_facebook.pth'))
    log('wrote weights %s' % ck)


def main():
    global DATA, FB
    ap = argparse.ArgumentParser()
    ap.add_argument('--p', type=float, default=0.012, help='per-step per-edge transmission probability')
    ap.add_argument('--samples', type=int, default=N_SAMPLES)
    ap.add_argument('--seed', type=int, default=111)
    ap.add_argument('--skip', type=int, default=1,
                    help='steps to skip before the observation window starts')
    # ---- 源分布设计（本次实验的核心变量）----
    ap.add_argument('--source-mode', default='uniform',
                    choices=['uniform', 'degree', 'persistent'])
    ap.add_argument('--alpha', type=float, default=1.5, help='degree 模式的幂次')
    ap.add_argument('--persistent-frac', type=float, default=0.2, help='惯犯集合占比')
    ap.add_argument('--persist-prob', type=float, default=0.85, help='源落在惯犯集合内的概率')
    ap.add_argument('--out', default=None, help='输出数据根目录（默认 data/）')
    a = ap.parse_args()

    if a.out:
        DATA = os.path.abspath(a.out)
        FB = os.path.join(DATA, 'Facebook')
        os.makedirs(FB, exist_ok=True)

    rng = np.random.default_rng(a.seed)
    pairs = load_edges()
    A = build_adj(pairs)
    deg = np.asarray(A.sum(1)).ravel()

    probs = None
    if a.source_mode != 'uniform':
        probs = build_source_probs(deg, a.source_mode, a.alpha, a.persistent_frac,
                                   a.persist_prob, rng)
        top = np.argsort(-probs)[:10]
        log('source-mode=%s  top10 nodes=%s  p(top10)=%.3f' %
            (a.source_mode, top.tolist(), probs[top].sum()))

    t0 = time.time()
    snapshots, targets = simulate(A, a.p, a.samples, rng, skip=a.skip, source_probs=probs)
    frac = snapshots.mean(axis=2).mean(axis=0)
    log('infected fraction: ' + ' '.join('t%d=%.3f' % (i, f) for i, f in enumerate(frac)))

    write_graph_files(pairs, snapshots, targets)
    rel, abs_fea = build_features(A, snapshots)
    S = build_dice(A)
    save(rel, abs_fea, S, A, a.p)

    log('done in %.1f s' % (time.time() - t0))
    log('shapes: snapshots=%s rel=%s abs=%s dice=%s' %
        (snapshots.shape, rel.shape, abs_fea.shape, S.shape))


if __name__ == '__main__':
    main()
