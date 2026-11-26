# -*- coding: utf-8 -*-
"""传播记忆算子库。

每个算子把 (邻接 A, 快照 snapshots) 变成一条增量通道 (1000, 5, 4039) 或 (4039,)。
智能体（本地小模型）从这些算子里挑一个，评估后把 ΔF 写回记忆。

设计原则：
- 全部向量稀疏矩阵批量运算，单算子 1~5 秒；
- 静态算子（kcore/pagerank/clustering）结果缓存到 data/agent_cache/；
- 算子语义围绕"传播记忆"：谁先感染、谁支持了本步扩散、谁在早期处于中心。
"""

import os

import numpy as np
import scipy.sparse as sp

# 可配置：默认指向 FGSSI-main/Facebook；移植场景用环境变量切到别的数据集
ROOT = os.environ.get('AGENT_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, 'data')
CACHE = os.environ.get('AGENT_CACHE', os.path.join(DATA, 'agent_cache'))

DATASET = os.environ.get('AGENT_DATASET', 'Facebook')
N_SAMPLES = int(os.environ.get('AGENT_SAMPLES', 1000))
T_STEPS = int(os.environ.get('AGENT_T', 5))
N_NODES = int(os.environ.get('AGENT_NODES', 4039))


def _ds_path(kind):
    """数据集文件路径：data/<dataset>/<dataset>_<kind>.txt"""
    override = os.environ.get('AGENT_%s_FILE' % kind.upper())
    if override:
        return os.path.join(DATA, DATASET, override)
    return os.path.join(DATA, DATASET, '%s_%s.txt' % (DATASET, kind))

OPS = {}


def register(name, desc, kind='dynamic'):
    def deco(fn):
        OPS[name] = {'fn': fn, 'desc': desc, 'kind': kind}
        return fn
    return deco


# ---------------------------------------------------------------- 数据加载

def load_graph():
    """返回 csr 邻接、度、边列表。"""
    pairs = np.loadtxt(_ds_path('A'), dtype=np.int64)
    rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
    cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
    A = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                      shape=(N_NODES, N_NODES))
    A.sum_duplicates()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(1)).ravel().astype(np.float32)
    return A, deg, pairs


def load_snapshots():
    """(1000,5,4039) uint8，带缓存。"""
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, 'snap.npy')
    if os.path.exists(path):
        return np.load(path)
    txt = _ds_path('snapshots')
    try:
        import pandas as pd
        raw = pd.read_csv(txt, sep=' ', header=None, dtype=np.uint8).values
    except Exception:
        raw = np.loadtxt(txt, dtype=np.uint8, ndmin=2)
    snap = raw.reshape(N_SAMPLES, T_STEPS, N_NODES)
    np.save(path, snap)
    return snap


def _prop(A, X):
    """A @ X，X 为 (V, M) -> (V, M)。"""
    return A @ X


def _blocks(snap):
    """(N,T,V) -> (N*T, V) float32"""
    return snap.reshape(N_SAMPLES * T_STEPS, N_NODES).astype(np.float32)


def _unblocks(Y):
    """(V, N*T) -> (N,T,V)"""
    return np.ascontiguousarray(Y.T).reshape(N_SAMPLES, T_STEPS, N_NODES)


def _tfirst(snap):
    """每个样本每个节点的首次感染时刻；(N,V) float32，未感染 = T。"""
    t_first = np.full((N_SAMPLES, N_NODES), T_STEPS, dtype=np.float32)
    for t in range(T_STEPS - 1, -1, -1):
        mask = snap[:, t] > 0
        t_first[mask] = t
    return t_first


# ---------------------------------------------------------------- 动态算子

@register('first_inf_time', '每个节点首次被观察到的感染时刻（未感染记为 5），静态铺到各时刻')
def op_first_inf_time(A, deg, snap):
    tf = _tfirst(snap)
    return np.repeat(tf[:, None, :], T_STEPS, axis=1)


@register('time_since_infection', '当前时刻距离该节点首次感染过去了多久（未感染为 0）')
def op_time_since_infection(A, deg, snap):
    tf = _tfirst(snap)
    t_idx = np.arange(T_STEPS, dtype=np.float32)[None, :, None]
    dt = np.clip(t_idx - tf[:, None, :], 0, T_STEPS)
    return dt * snap.astype(np.float32)


@register('frontier', '本步新增感染（传播前沿），即 snap[t]-snap[t-1]')
def op_frontier(A, deg, snap):
    fr = snap.astype(np.int8).copy()
    fr[:, 1:] = snap[:, 1:] - snap[:, :-1]
    return np.clip(fr, 0, 1).astype(np.float32)


@register('nbr_frontier_ratio', '邻居中本步新增感染的比例 = A@frontier/deg')
def op_nbr_frontier_ratio(A, deg, snap):
    fr = op_frontier(A, deg, snap)
    Y = _prop(A, _blocks(fr).T)
    return _unblocks(Y) / deg[None, None, :]


@register('nbr_support', '本步被感染的邻居的"被支持度" = A@(frontier/deg)，衡量谁可能传播了它们')
def op_nbr_support(A, deg, snap):
    fr = op_frontier(A, deg, snap)
    W = _blocks(fr) / deg[None, :]
    return _unblocks(_prop(A, W.T))


@register('nbr_early_gap', '感染邻居的平均"领先时长"：邻居比我晚感染多少，衡量我是否是早期中心')
def op_nbr_early_gap(A, deg, snap):
    tf = _tfirst(snap)
    tf_rep = np.repeat(tf[:, None, :], T_STEPS, axis=1).reshape(-1, N_NODES)
    inf = _blocks((snap > 0).astype(np.float32))
    S1 = _prop(A, (inf * tf_rep).T)          # (V, N*T)
    S2 = _prop(A, inf.T)                     # (V, N*T)
    t_idx = np.tile(np.arange(T_STEPS, dtype=np.float32), N_SAMPLES)[None, :]
    gap = (t_idx * S2 - S1) / np.maximum(S2, 1.0)
    return _unblocks(gap)


# ---------------------------------------------------------------- 静态算子

def _static(name, fn):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, name + '.npy')
    if os.path.exists(path):
        return np.load(path)
    v = fn().astype(np.float32)
    np.save(path, v)
    return v


def _nx_graph(pairs):
    import networkx as nx
    G = nx.Graph()
    G.add_nodes_from(range(N_NODES))
    G.add_edges_from(pairs.tolist())
    return G


@register('kcore', 'k-core 数，衡量节点处于网络核心的程度', kind='static')
def op_kcore(A, deg, snap):
    import networkx as nx
    def f():
        G = _nx_graph(np.loadtxt(_ds_path('A'), dtype=np.int64))
        core = nx.core_number(G)
        return np.array([core[i] for i in range(N_NODES)], dtype=np.float32) / 100.0
    return _static('kcore', f)


@register('pagerank', 'PageRank，衡量全局影响力', kind='static')
def op_pagerank(A, deg, snap):
    import networkx as nx
    def f():
        G = _nx_graph(np.loadtxt(_ds_path('A'), dtype=np.int64))
        pr = nx.pagerank(G, alpha=0.85, tol=1e-6)
        return np.array([pr[i] for i in range(N_NODES)], dtype=np.float32)
    return _static('pagerank', f)


@register('clustering', '聚类系数，衡量局部抱团程度', kind='static')
def op_clustering(A, deg, snap):
    import networkx as nx
    def f():
        G = _nx_graph(np.loadtxt(_ds_path('A'), dtype=np.int64))
        cc = nx.clustering(G)
        return np.array([cc[i] for i in range(N_NODES)], dtype=np.float32)
    return _static('clustering', f)


# ---------------------------------------------------------------- 统一入口

def compute(name, A, deg, snap, S):
    """返回 (1000,5,4039) float32 通道。静态算子自动铺满 5 个时刻，
    并统一按最大值归一化到 [0,1]，避免不同算子量纲差异造成"假增益"。"""
    out = OPS[name]['fn'](A, deg, snap)
    out = np.asarray(out, dtype=np.float32)
    if out.ndim == 1:
        out = np.repeat(out[None, None, :], N_SAMPLES, axis=0)
        out = np.repeat(out, T_STEPS, axis=1)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    mx = float(out.max())
    if mx > 0:
        out = out / mx
    return np.ascontiguousarray(out, dtype=np.float32)


def describe_all():
    return {k: v['desc'] for k, v in OPS.items()}
