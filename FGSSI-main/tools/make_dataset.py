# -*- coding: utf-8 -*-
"""按论文 Table I 的六个网络生成 FGSSI 数据。

支持：
  karate(34) jazz(198) facebook(4039) twitch_es(4648) page_large(22470) gowalla(196591)

用法：
  python tools/make_dataset.py --network karate
  python tools/make_dataset.py --network jazz --snapshot-mode random
  python tools/make_dataset.py --network facebook --out data/bench

每个网络输出到 <out>/<Network>/ 与 <out>/ 下的 npy/pth：
  <Network>/<Network>_A.txt / _graph_labels.txt / _snapshots.txt
  static_Feas_<net>.npy  static_Feas_<net>_4567.npy  Dice_<net>.npy  modelpara_<net>.pth

训练时配套设置：
  FGSSI_DATA_ROOT=<out>  FGSSI_NUM_NODES=<n>  FGSSI_SOURCE_NUM=<k>  args.dataset=<Network>
"""
import argparse
import os
import time

import numpy as np
import scipy.sparse as sp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, 'data', 'raw', 'networks')
DATA = os.path.join(ROOT, 'data')

T_STEPS = 5
SNAP_FORMAT = 'txt'
N_SAMPLES = 1000
SOURCE_FRAC = 0.10          # 论文：10% 节点作为源

# name -> (文件, 解析格式, 节点编号基准, 论文里的节点数)
NETWORKS = {
    'karate':    ('karate.edgelist', 'edgelist', 0, 34),
    'jazz':      ('jazz.edgelist', 'edgelist', 1, 198),
    'facebook':  ('facebook_combined.txt.gz', 'edgelist_gz', 0, 4039),
    'twitch_es': ('twitch_es/edges.csv', 'csv', 0, 4648),
    'page_large': ('page_large/edges.csv', 'csv', 0, 22470),
    'gowalla':   ('loc-gowalla_edges.txt.gz', 'edgelist_gz', 0, 196591),
}


def log(msg):
    print('[%s] %s' % (time.strftime('%H:%M:%S'), msg), flush=True)


# ---------------------------------------------------------------- 加载

def _read_pairs(path, fmt):
    if fmt == 'edgelist':
        arr = [l.split()[:2] for l in open(path) if l.strip()]
    elif fmt == 'edgelist_gz':
        import gzip
        with gzip.open(path, 'rt') as f:
            arr = [l.split()[:2] for l in f if l.strip()]
    elif fmt == 'csv':
        arr = []
        for l in open(path):
            if not l.strip():
                continue
            p = l.strip().split(',')
            if len(p) < 2:
                continue
            try:
                int(p[0]), int(p[1])
            except ValueError:
                continue           # 表头
            arr.append(p[:2])
    else:
        raise ValueError(fmt)
    return np.array(arr, dtype=np.int64)


def load_edges(network):
    fname, fmt, base, expect_n = NETWORKS[network]
    path = os.path.join(RAW, fname)
    if not os.path.exists(path):
        raise SystemExit('缺少 %s，见 data/raw/networks/README.md' % path)
    pairs = _read_pairs(path, fmt)
    pairs -= base
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]          # 去自环
    # 无向去重
    lo = np.minimum(pairs[:, 0], pairs[:, 1])
    hi = np.maximum(pairs[:, 0], pairs[:, 1])
    pairs = np.unique(np.stack([lo, hi], 1), axis=0)
    n = int(pairs.max()) + 1
    if n != expect_n:
        log('注意：%s 实际节点数 %d，论文 Table I 为 %d（保留实际值）' % (network, n, expect_n))
    log('network=%s nodes=%d edges=%d' % (network, n, len(pairs)))
    return pairs, n


def build_adj(pairs, n):
    rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
    cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
    A = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, n))
    A.sum_duplicates()
    A.data[:] = 1.0
    return A


# ---------------------------------------------------------------- 传播模拟

def probe_infected_frac(A, n, p, source_num, rng, steps, samples=20):
    """小规模试探：跑 samples 个传播，返回最后一步的感染比例。"""
    tot = 0.0
    for _ in range(samples):
        seeds = rng.choice(n, source_num, replace=False)
        x = np.zeros(n, dtype=np.float32)
        x[seeds] = 1.0
        for _t in range(1, steps):
            z = A @ x
            prob = 1.0 - np.power(1.0 - p, z, dtype=np.float32)
            x = np.maximum(x, (rng.random(n) < prob).astype(np.float32))
        tot += float(x.mean())
    return tot / samples


def calibrate_p(A, n, source_num, target_frac, steps, seed=7, iters=7):
    """二分搜索 p，使末步感染比例接近 target_frac。"""
    lo, hi = 1e-5, 0.5
    best = (1e9, lo, 0.0)
    rng = np.random.default_rng(seed)
    for _ in range(iters):
        mid = float(np.sqrt(lo * hi))
        f = probe_infected_frac(A, n, mid, source_num, np.random.default_rng(seed), steps)
        if abs(f - target_frac) < best[0]:
            best = (abs(f - target_frac), mid, f)
        if f > target_frac:
            hi = mid
        else:
            lo = mid
    return best[1], best[2]


def build_source_probs(deg, mode, n, source_num, alpha=1.5, frac=0.2, persist_prob=0.85, rng=None, A=None):
    w = np.ones(n, dtype=np.float64)
    if mode == 'uniform':
        pass
    elif mode == 'degree':
        w = np.power(np.maximum(deg, 1.0), alpha)
    elif mode == 'persistent':
        k = max(int(frac * n), source_num)
        hot = rng.choice(n, k, replace=False)
        w = np.full(n, (1.0 - persist_prob) / n)
        zipf = 1.0 / np.power(np.arange(1, k + 1), 1.1)
        zipf /= zipf.sum()
        w[hot] += persist_prob * zipf
    elif mode == 'community':
        # 源集中在少数社区：社区标签不在任何输入特征里，LTM 才可能有增量
        import networkx as nx
        G = nx.from_scipy_sparse_array(A)
        comms = sorted(nx.community.louvain_communities(G, seed=0), key=len, reverse=True)
        k_hot = max(1, int(0.3 * len(comms)))
        hot = np.concatenate([np.asarray(list(c)) for c in comms[:k_hot]])
        w = np.full(n, 0.1 / n)
        w[hot] += 0.9 / len(hot)
    elif mode == 'region':
        # 源集中在某个节点的 2 跳邻域
        import networkx as nx
        G = nx.from_scipy_sparse_array(A)
        seed_node = int(rng.integers(n))
        region = np.array(list(nx.single_source_shortest_path_length(G, seed_node, cutoff=2).keys()))
        w = np.full(n, 0.1 / n)
        w[region] += 0.9 / len(region)
    elif mode == 'multi_hot':
        # 三组不相交惯犯，同时活跃：隐藏性高
        nsets = 3
        k = max(int(frac * n / nsets), source_num // nsets)
        sets = [rng.choice(n, k, replace=False) for _ in range(nsets)]
        w = np.full(n, 0.05 / n)
        for hot in sets:
            w[hot] += 0.95 / (nsets * len(hot))
    elif mode == 'soft_zipf':
        # 每个节点一个隐藏的 Zipf 软分数（无硬阈值），更贴近真实
        score = np.zeros(n)
        perm = rng.permutation(n)
        score[perm] = 1.0 / np.power(np.arange(1, n + 1), 0.8)
        w = score
    elif mode == 'periphery':
        # 源偏好在低度节点：偏差与已知特征负相关
        w = 1.0 / np.power(np.maximum(deg, 1.0), alpha)
    elif mode == 'drift':
        # 前后两半的惯犯集合完全不同：考验 LTM 的更新方式
        k = max(int(frac * n), source_num)
        first = rng.choice(n, k, replace=False)
        rest = np.setdiff1d(np.arange(n), first)
        second = rng.choice(rest, k, replace=False)
        def _mk(hot):
            ww = np.full(n, 0.1 / n); ww[hot] += 0.9 / len(hot)
            return 0.999 * (ww / ww.sum()) + 0.001 / n
        return [_mk(first), _mk(second)]
    else:
        raise ValueError(mode)
    w /= w.sum()
    return 0.999 * w + 0.001 / n


def simulate(A, n, p, samples, source_num, rng, skip=1, source_probs=None,
             snapshot_mode='fixed', t_max=20):
    """独立级联。snapshot_mode=fixed 取播种后 [skip, skip+4] 五个等距时刻；
    random 则先在 t_max 步内传播，再随机挑 5 个递增时刻（对齐论文的采集方式）。"""
    steps = (T_STEPS + skip) if snapshot_mode == 'fixed' else t_max
    snaps = np.zeros((samples, T_STEPS, n), dtype=np.uint8)
    targets = np.zeros((samples, source_num), dtype=np.int64)
    for i in range(samples):
        if source_probs is None:
            seeds = rng.choice(n, source_num, replace=False)
        elif isinstance(source_probs, list):
            probs_i = source_probs[i] if len(source_probs) == samples else (source_probs[0] if i < samples // 2 else source_probs[1])
            seeds = rng.choice(n, source_num, replace=False, p=probs_i)
        else:
            seeds = rng.choice(n, source_num, replace=False, p=source_probs)
        x = np.zeros(n, dtype=np.float32)
        x[seeds] = 1.0
        full = np.zeros((steps, n), dtype=np.uint8)
        full[0] = x.astype(np.uint8)
        for t in range(1, steps):
            z = A @ x
            prob = 1.0 - np.power(1.0 - p, z, dtype=np.float32)
            new = (rng.random(n) < prob).astype(np.float32)
            x = np.maximum(x, new)
            full[t] = x.astype(np.uint8)

        if snapshot_mode == 'fixed':
            snaps[i] = full[skip:skip + T_STEPS]
        else:
            # 从 [1, steps-2] 里挑 5 个递增时刻，保证有扩散过程可看
            pick = np.sort(rng.choice(np.arange(1, steps - 1), T_STEPS, replace=False))
            snaps[i] = full[pick]
        targets[i] = np.sort(seeds)
        if (i + 1) % 200 == 0:
            log('  simulate %d/%d' % (i + 1, samples))
    return snaps, targets


# ---------------------------------------------------------------- 写文件

def write_graph_files(out, network, pairs, snaps, targets):
    d = os.path.join(out, network)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, '%s_A.txt' % network), 'w') as f:
        for a, b in pairs:
            f.write('%d %d\n' % (a, b))
    with open(os.path.join(d, '%s_graph_labels.txt' % network), 'w') as f:
        for row in targets:
            f.write(' '.join(map(str, row.tolist())) + ' \n')
    if SNAP_FORMAT in ('npy', 'both'):
        np.save(os.path.join(d, '%s_snapshots.npy' % network), snaps)
    if SNAP_FORMAT == 'npy':
        log('快照已存为 npy（跳过 txt）')
        return
    lut = np.array(['0', '1'])
    with open(os.path.join(d, '%s_snapshots.txt' % network), 'w') as f:
        for i in range(snaps.shape[0]):
            for t in range(T_STEPS):
                f.write(' '.join(lut[snaps[i, t]].tolist()) + ' \n')
    log('写入 %s（%d 条边 / %d 样本 / %d 快照行）' % (d, len(pairs), len(targets), snaps.shape[0] * T_STEPS))


def build_features(A, snaps, n):
    deg = np.asarray(A.sum(1)).ravel().astype(np.float32)
    max_deg = float(deg.max())
    samples = snaps.shape[0]
    inf_num = np.zeros((samples, T_STEPS, n), dtype=np.float32)
    for i in range(samples):
        for t in range(T_STEPS):
            inf_num[i, t] = A @ snaps[i, t].astype(np.float32)

    rel = np.empty((samples, T_STEPS, n, 2), dtype=np.float32)
    rel[..., 0] = inf_num / np.maximum(deg, 1e-6)
    rel[..., 1] = 1.0 - rel[..., 0]

    import networkx as nx
    G = nx.from_numpy_array(A)
    log('  计算特征向量中心性（%d 节点）' % n)
    eig = nx.eigenvector_centrality_numpy(G)
    h5 = np.array([eig[i] for i in range(n)], dtype=np.float32)
    h4 = deg / max_deg

    abs_fea = np.empty((samples, T_STEPS, n, 4), dtype=np.float32)
    abs_fea[..., 0] = h4[None, None, :]
    abs_fea[..., 1] = h5[None, None, :]
    abs_fea[..., 2] = inf_num / max_deg
    abs_fea[..., 3] = (deg[None, None, :] - inf_num) / max_deg
    return rel, abs_fea


def build_dice(A):
    M = A.toarray().astype(np.float32)
    deg = M.sum(1, keepdims=True)
    inter = M @ M.T
    denom = deg + deg.T
    np.maximum(denom, 1e-12, out=denom)
    S = 2.0 * inter / denom
    np.fill_diagonal(S, 1.0)
    return S.astype(np.float32)


def save(out, network, rel, abs_fea, S, A, p):
    import torch
    np.save(os.path.join(out, 'static_Feas_%s.npy' % network), rel)
    np.save(os.path.join(out, 'static_Feas_%s_4567.npy' % network), abs_fea)
    np.save(os.path.join(out, 'Dice_%s.npy' % network), S)
    W = (A.toarray() * p).astype(np.float32)
    obj = {'net': None, 'net_params': {'weight': torch.from_numpy(W)}, 'optimizer': {}, 'epoch': 0}
    torch.save(obj, os.path.join(out, 'modelpara_%s.pth' % network))
    log('写入 npy / pth')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--network', required=True, choices=sorted(NETWORKS))
    ap.add_argument('--p', type=float, default=0.012, help='每步每边的传播概率')
    ap.add_argument('--auto-p', type=int, default=1, help='1=按平均度校准 p（跨网络可比）')
    ap.add_argument('--target-infected-frac', type=float, default=0.0,
                    help='>0 时按该末步感染比例反解 p（需要 >= 源比例）')
    ap.add_argument('--samples', type=int, default=N_SAMPLES)
    ap.add_argument('--seed', type=int, default=111)
    ap.add_argument('--skip', type=int, default=1, help='fixed 模式下观测窗口起点')
    ap.add_argument('--snapshot-mode', default='fixed', choices=['fixed', 'random'])
    ap.add_argument('--t-max', type=int, default=20, help='random 模式下的传播总步数')
    ap.add_argument('--source-num', type=int, default=0, help='0 = 10%% 节点（论文设定）')
    ap.add_argument('--source-mode', default='uniform', choices=['uniform', 'degree', 'persistent', 'community', 'region', 'drift', 'multi_hot', 'soft_zipf', 'periphery', 'cycle'])
    ap.add_argument('--alpha', type=float, default=1.5)
    ap.add_argument('--max-gb', type=float, default=0.8, help='特征数组的显存/内存上限')
    ap.add_argument('--out', default=None)
    ap.add_argument('--no-features', action='store_true', help='跳过 npy 特征生成（大图用）')
    ap.add_argument('--snapshot-format', default='txt', choices=['txt', 'npy', 'both'],
                    help='快照存 txt 还是 npy（G6 的 txt 有 10 亿 token，必须用 npy）')
    a = ap.parse_args()

    global SNAP_FORMAT
    SNAP_FORMAT = a.snapshot_format
    net = a.network
    out = os.path.abspath(a.out) if a.out else os.path.join(DATA, 'bench')
    os.makedirs(out, exist_ok=True)

    pairs, n = load_edges(net)
    source_num = a.source_num or max(1, int(round(SOURCE_FRAC * n)))
    est = n * T_STEPS * a.samples * 4 * 4 / 2 ** 30
    log('nodes=%d sources=%d(%.0f%%) samples=%d 特征数组约 %.1f GB' %
        (n, source_num, 100.0 * source_num / n, a.samples, est))
    if est > a.max_gb and not a.no_features:
        raise SystemExit('特征数组约 %.1f GB 超过上限 %.1f GB：该网络需要稀疏/子图方案，'
                         '当前 dense 版模型不支持' % (est, a.max_gb))

    A = build_adj(pairs, n)
    deg = np.asarray(A.sum(1)).ravel()
    # 跨网络可比：按平均度把传播概率归一化（Facebook 平均度 43.69 为基准），
    # 否则稀疏小图（Karate 平均度 4.6）上 p=0.012 几乎不传播。
    steps_for_cal = a.t_max if a.snapshot_mode == 'random' else (T_STEPS + a.skip)
    if a.target_infected_frac > 0:
        if a.target_infected_frac < source_num / float(n):
            raise SystemExit('目标感染比例 %.3f 小于源比例 %.3f，无解（源必须全部被感染）'
                             % (a.target_infected_frac, source_num / float(n)))
        p_eff, f_hat = calibrate_p(A, n, source_num, a.target_infected_frac, steps_for_cal)
        log('按目标感染率反解: p=%.5f -> 预期末步感染 %.3f（目标 %.3f）'
            % (p_eff, f_hat, a.target_infected_frac))
    elif a.auto_p:
        p_eff = a.p * 43.69 / max(float(deg.mean()), 1e-6)
        log('自动校准传播概率: p=%.4f -> %.4f（平均度 %.2f）' % (a.p, p_eff, deg.mean()))
    else:
        p_eff = a.p
    rng = np.random.default_rng(a.seed)
    probs = None
    if a.source_mode == 'cycle':
        k = max(int(0.2 * n), source_num)
        sets = [rng.choice(n, k, replace=False) for _ in range(2)]
        seq = []
        for i in range(a.samples):
            hot = sets[(i // 100) % 2]
            ww = np.full(n, 0.1 / n); ww[hot] += 0.9 / len(hot)
            seq.append(0.999 * (ww / ww.sum()) + 0.001 / n)
        probs = seq
    elif a.source_mode != 'uniform':
        probs = build_source_probs(deg, a.source_mode, n, source_num, a.alpha, rng=rng, A=A)

    t0 = time.time()
    log('开始模拟（snapshot-mode=%s, p=%.3f）' % (a.snapshot_mode, p_eff))
    snaps, targets = simulate(A, n, p_eff, a.samples, source_num, rng,
                              skip=a.skip, source_probs=probs,
                              snapshot_mode=a.snapshot_mode, t_max=a.t_max)
    frac = snaps.mean(axis=2).mean(axis=0)
    log('感染比例: ' + ' '.join('t%d=%.3f' % (i, f) for i, f in enumerate(frac)))

    write_graph_files(out, net.capitalize(), pairs, snaps, targets)
    if a.no_features:
        log('已跳过 npy 特征（训练时用 --otf 1 按需计算）')
    else:
        rel, abs_fea = build_features(A, snaps, n)
        S = build_dice(A)
        save(out, net.lower(), rel, abs_fea, S, A, a.p)

    log('完成，用时 %.0f s' % (time.time() - t0))
    log('训练时设置：FGSSI_DATA_ROOT=%s  FGSSI_NUM_NODES=%d  FGSSI_SOURCE_NUM=%d  args.dataset=%s'
        % (out, n, source_num, net.capitalize()))


if __name__ == '__main__':
    main()
