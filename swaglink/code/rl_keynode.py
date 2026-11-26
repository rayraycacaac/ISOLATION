# -*- coding: utf-8 -*-
"""
rl_keynode.py — 观测成本语义下的关键节点选择 (GCOMB 两阶段范式 · 无泄漏 · 向量化版)

设定 (观测成本):
  网络拓扑免费可知; 观测一个节点 = 支付一次成本, 获取其多快照传播特征;
  在预算 k 内自适应选择观测序列, 使溯源 F1 最大化。

泄漏约束 (与初版一致):
  1) 候选剪枝只用结构先验 (度 + k-shell), 不依赖全观测后验概率;
  2) 候选集随观测自适应扩张: 已观测感染节点的 1 跳邻居优先进入候选;
  3) 未观测节点的感染状态对策略不可见 (以 -1 未知标记表示);
  4) 前沿/距离信号仅由已观测节点计算;
  5) 全观测后验仅作为 oracle 上界基线, 在评估中单独标注。

工程优化 (不改变算法语义):
  A) GraphStatic: 拓扑/结构先验全数据集共享一份 (nbrs 稀疏邻接表, 无 dense adj);
  B) 观测 mask 常驻 GPU (每步单 bit 写入), 后验留在 GPU 算 F1/LL/熵,
     每步仅 m (<=cand_m) 个后验值回传 CPU 用于状态构造;
  C) replay batch 直接在 device 上分配;
  D) 向量化 rollout: n_envs 个环境并行, Q 网络批量前向。
"""
import heapq
import math
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------ Q 网络
class GATLayer(nn.Module):
    """稠密 GAT 层, 作用于 m 个候选节点的诱导子图 (m <= cand_m, 很小)"""

    def __init__(self, in_f, out_f, alpha=0.2):
        super().__init__()
        self.W = nn.Linear(in_f, out_f, bias=False)
        self.a = nn.Linear(2 * out_f, 1, bias=False)
        self.leaky = nn.LeakyReLU(alpha)

    def forward(self, h, adj):
        # h: [m, Fin] 或 [B, m, Fin]; adj: [m, m] 或 [B, m, m] (含自环的 0/1 矩阵)
        Wh = self.W(h)
        if h.dim() == 2:
            m = Wh.shape[0]
            wh_i = Wh.unsqueeze(1).expand(m, m, -1)
            wh_j = Wh.unsqueeze(0).expand(m, m, -1)
        else:
            m = Wh.shape[1]
            wh_i = Wh.unsqueeze(2).expand(-1, -1, m, -1)
            wh_j = Wh.unsqueeze(1).expand(-1, m, -1, -1)
        e = self.leaky(self.a(torch.cat([wh_i, wh_j], dim=-1)).squeeze(-1))
        e = e.masked_fill(adj <= 0, -1e9)
        attn = torch.softmax(e, dim=-1)
        return F.elu(attn @ Wh)


class DuelingQNet(nn.Module):
    """Dueling: V(s) 评估整体观测进度, A(s,a) 评估单节点的边际观测价值"""

    def __init__(self, in_dim, hidden=64):
        super().__init__()
        self.gat1 = GATLayer(in_dim, hidden)
        self.gat2 = GATLayer(hidden, hidden)
        self.val = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.adv = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x, adj, valid=None, node_mask=None):
        # x: [m, Fin] 或 [B, m, Fin] (batched 时 padding 节点 adj 全 0, 注意力被隔离)
        h = self.gat2(self.gat1(x, adj), adj)
        if x.dim() == 2:
            v = self.val(h.mean(dim=0, keepdim=True)).squeeze()
            a = self.adv(h).squeeze(-1)
            q = v + a - a.mean()
        else:
            if node_mask is None:
                node_mask = torch.ones(x.shape[:2], device=x.device)
            nm = node_mask.unsqueeze(-1).float()
            h = h * nm                                     # 清零 padding 节点的表示
            cnt = nm.sum(dim=1).clamp(min=1.0)             # [B, 1] 真实节点数
            v = self.val(h.sum(dim=1) / cnt).squeeze(-1)   # [B]
            a = self.adv(h).squeeze(-1) * nm.squeeze(-1)   # [B, m] (padding 清零)
            q = v.unsqueeze(1) + a - a.sum(dim=1, keepdim=True) / cnt
        if valid is not None:
            q = q.masked_fill(~valid, -1e9)
        return q


# --------------------------------------------------------------- 经验回放
class ReplayBuffer:
    def __init__(self, capacity=20000):
        self.buf = []
        self.capacity = capacity
        self.pos = 0

    def push(self, *transition):
        if len(self.buf) < self.capacity:
            self.buf.append(transition)
        else:
            self.buf[self.pos] = transition
        self.pos = (self.pos + 1) % self.capacity

    def sample(self, batch, rng):
        idx = rng.choice(len(self.buf), size=min(batch, len(self.buf)), replace=False)
        return [self.buf[i] for i in idx]

    def __len__(self):
        return len(self.buf)


# ------------------------------------------------------- 图静态数据 (全数据集共享)
def core_numbers(deg, nbrs):
    """Batagelj-Zaversnik k-core 分解 (稀疏邻接表版)"""
    N = len(nbrs)
    cur_deg = deg.astype(np.int64).copy()
    core = cur_deg.copy()
    alive = np.ones(N, dtype=bool)
    heap = [(int(cur_deg[v]), v) for v in range(N)]
    heapq.heapify(heap)
    while heap:
        d, v = heapq.heappop(heap)
        if not alive[v] or d != cur_deg[v]:
            continue
        core[v] = d
        alive[v] = False
        for u in nbrs[v]:
            if alive[u] and cur_deg[u] > d:
                cur_deg[u] -= 1
                heapq.heappush(heap, (int(cur_deg[u]), int(u)))
    return core


class GraphStatic:
    """同一网络的所有级联样本共享: 稀疏邻接表 + 结构先验 (每图只建一次)

    不保存 dense 邻接矩阵: FB (N=4039) 的 dense float32 为 65MB/份,
    1150 个 env 工厂各存一份就是 ~75GB; 稀疏邻接表仅 ~2MB。
    """

    def __init__(self, adj_dense):
        N = adj_dense.shape[0]
        self.N = N
        self.deg = adj_dense.sum(1).astype(np.float32)
        self.nbrs = [np.where(adj_dense[v] > 0)[0] for v in range(N)]
        self.nbr_sets = [set(map(int, nb)) for nb in self.nbrs]
        core = core_numbers(self.deg, self.nbrs).astype(np.float32)
        deg_n = self.deg / max(float(self.deg.max()), 1.0)
        core_n = core / max(float(core.max()), 1.0)
        self.struct_score = 0.5 * deg_n + 0.5 * core_n
        self.deg_norm = deg_n.astype(np.float32)
        self.kshell_norm = core_n.astype(np.float32)
        self.struct_order = np.argsort(-self.struct_score)

    def cand_adjacency(self, candidates):
        """候选诱导子图 (含自环) 0/1 矩阵, m <= cand_m 所以很小"""
        m = len(candidates)
        cset = [self.nbr_sets[int(c)] for c in candidates]
        A = np.zeros((m, m), dtype=bool)
        for i in range(m):
            si = cset[i]
            for j in range(m):
                if i == j or int(candidates[j]) in si:
                    A[i, j] = True
        return A


# ------------------------------------------------------------------- 环境
class KeyNodeEnv:
    """观测点选择环境: 未观测节点特征被掩码, 观测后冻结主干重新推理

    策略可见信息: 拓扑 + 已观测节点的感染状态 + 当前(掩码)后验。
    策略不可见信息: 未观测节点的感染状态 / 全观测后验 / 标签。

    数据流: mask 以 GPU tensor 常驻 (每步单 bit 写入), infer_fn 返回 GPU 后验,
    F1/LL/熵在 GPU 上以 torch 计算, 每步仅候选节点的 m 个后验值回传 CPU。
    """

    FEAT_DIM = 16
    # 每候选特征: [当前后验概率, 度, k-shell, 已观测, 前沿, 距已观测感染节点(<=4跳),
    #              剩余预算, 已观测感染占比(全局), T0..T4 感染状态(未知=-1),
    #              已观测感染邻居的最早感染时间(归一化, 无=1), 已观测邻居感染占比,
    #              是否存在T0感染邻居]
    # 后三项是回溯追踪的关键信号 (仅用已观测信息, 部署合法):
    #   邻居 T1-T2 感染 -> 候选可能是上游(疑似源); 邻居 T0 感染 -> 候选偏下游

    def __init__(self, infer_fn, snapshots, gstatic, labels_hot, budget, device,
                 labels_hot_t=None, beta=1.0, source_num=10, cand_m=24,
                 step_cost=0.0, w_f1=1.0, w_ll=0.5, w_inf=0.0, w_src=0.0):
        self.infer_fn = infer_fn          # mask_t[N](GPU) -> 源概率 [N](GPU)
        self.snapshots = snapshots        # [T, N] 0/1 (共享, 不全暴露给策略)
        self.g = gstatic                  # GraphStatic (全数据集共享)
        self.labels_hot = labels_hot      # 共享 numpy
        self.labels_hot_t = labels_hot_t  # 共享 GPU tensor (F1/LL 用)
        self.budget = budget
        self.beta = beta
        self.source_num = source_num
        self.step_cost = step_cost
        self.w_f1 = w_f1
        self.w_ll = w_ll
        self.w_inf = w_inf              # shaping: 观测到感染节点 (训练期真值)
        self.w_src = w_src              # shaping: 观测到真源 (训练期真值)
        self.N = gstatic.N
        self.cand_m = max(4, min(cand_m, self.N))
        self.device = device

        self.deg_norm = gstatic.deg_norm
        self.kshell_norm = gstatic.kshell_norm
        self.struct_score = gstatic.struct_score
        self.struct_order = gstatic.struct_order
        self.nbrs = gstatic.nbrs
        self.any_infected = (snapshots.max(axis=0) > 0).astype(np.float32)
        # 每节点最早感染时刻 (0..T-1), 未感染记为 T; 邻居时间特征的数据源
        T = snapshots.shape[0]
        self.first_inf = np.where(self.any_infected > 0,
                                  snapshots.argmax(axis=0), T).astype(np.float32)
        self._T = float(T)
        if labels_hot_t is not None:
            self._src_mask_t = labels_hot_t > 0.5
        else:
            self._src_mask_t = torch.from_numpy(self.labels_hot > 0.5).to(device)
        self._labels_sum = float(self.labels_hot.sum())

    # ---- 内部度量 (GPU 上计算, 仅标量回传) ----
    def _f1(self, prob_t):
        k = min(self.source_num, self.N)
        top = torch.topk(prob_t, k).indices
        return float((self.labels_hot_t[top] > 0.5).float().sum().item() / k)

    def _ll(self, prob_t):
        """真源的 log 后验均值 — 比 ΔF1 稠密得多的训练信号 (仅用训练期标签)"""
        return float(torch.log(prob_t[self._src_mask_t] + 1e-9).mean().item())

    @staticmethod
    def _entropy(prob_t):
        p = prob_t / prob_t.sum().clamp(min=1e-12)
        return float((-(p * torch.log(p + 1e-12)).sum() / math.log(len(p))).item())

    def _valid(self):
        return self.mask[self.candidates] < 0.5

    # ---- 候选集: 前沿优先 + 结构填充 (只依赖拓扑与已观测信息) ----
    def _update_candidates(self):
        obs_inf = (self.mask > 0.5) & (self.any_infected > 0)
        frontier = set()
        for v in np.where(obs_inf)[0]:
            for u in self.nbrs[v]:
                if self.mask[u] < 0.5:
                    frontier.add(int(u))
        # 前沿可超 cand_m (大图会爆显存): 按结构分截断后再用结构序填充
        frontier = sorted(frontier, key=lambda u: -self.struct_score[u])
        cand = list(frontier[:self.cand_m])
        for v in self.struct_order:
            if len(cand) >= self.cand_m:
                break
            v = int(v)
            if self.mask[v] < 0.5 and v not in cand:
                cand.append(v)
        self.candidates = np.array(cand, dtype=np.int64)
        self.cand_adj = self.g.cand_adjacency(self.candidates)
        self._dist_obs_inf = self._bfs_dist(obs_inf, max_depth=4)

    def _bfs_dist(self, sources_mask, max_depth=4):
        dist = np.full(self.N, -1, dtype=np.int32)
        q = deque()
        for v in np.where(sources_mask)[0]:
            dist[int(v)] = 0
            q.append(int(v))
        while q:
            v = q.popleft()
            if dist[v] >= max_depth:
                continue
            for u in self.nbrs[v]:
                if dist[u] < 0:
                    dist[u] = dist[v] + 1
                    q.append(int(u))
        return dist

    def _state(self):
        c = self.candidates
        m = len(c)
        obs = self.mask[c] > 0.5
        # 每步唯一的 D2H: 仅候选节点的 m 个后验值 (而非全图 N 个)
        prob_c = self._prob_t[torch.from_numpy(c).to(self.device)].cpu().numpy()
        snap_cols = []
        for tt in range(self.snapshots.shape[0]):
            col = np.where(obs, self.snapshots[tt, c].astype(np.float32), -1.0)
            snap_cols.append(col.astype(np.float32))
        d = self._dist_obs_inf[c].astype(np.float32)
        frontier = ((~obs) & (d == 1)).astype(np.float32)
        d_feat = np.where(d < 0, 1.0, d / 4.0).astype(np.float32)   # 不可达记为最远
        budget_frac = np.full(m, 1.0 - self.t / max(self.budget, 1), dtype=np.float32)
        n_obs = max(float(self.mask.sum()), 1.0)
        oi_frac = np.full(m, float((self.mask * self.any_infected).sum() / n_obs),
                          dtype=np.float32)
        # ---- 邻居时间特征 (仅由已观测节点计算, 无泄漏) ----
        nbr_min_t = np.ones(m, dtype=np.float32)      # 无已观测感染邻居 -> 1.0
        nbr_inf_frac = np.zeros(m, dtype=np.float32)
        nbr_has_t0 = np.zeros(m, dtype=np.float32)
        for i, v in enumerate(c):
            nb = self.nbrs[int(v)]
            if len(nb) == 0:
                continue
            nb_obs_inf = nb[(self.mask[nb] > 0.5) & (self.any_infected[nb] > 0)]
            if len(nb_obs_inf) == 0:
                continue
            t0s = self.first_inf[nb_obs_inf]
            nbr_min_t[i] = float(t0s.min()) / self._T
            nbr_inf_frac[i] = float(len(nb_obs_inf)) / float(len(nb))
            nbr_has_t0[i] = float(t0s.min() <= 0.0)
        cols = [prob_c.astype(np.float32),
                self.deg_norm[c], self.kshell_norm[c],
                obs.astype(np.float32), frontier, d_feat,
                budget_frac, oi_frac] + snap_cols + \
               [nbr_min_t, nbr_inf_frac, nbr_has_t0]
        return np.stack(cols, axis=1)     # [m, FEAT_DIM]

    # ---- 评估辅助 (基线用, 与 infer_fn 新签名适配) ----
    def f1_with_mask(self, mask_np):
        mask_t = torch.from_numpy(
            np.asarray(mask_np, dtype=np.float32)).to(self.device)
        return self._f1(self.infer_fn(mask_t))

    @property
    def cur_prob(self):
        """numpy 版当前后验 (greedy_adaptive 基线用, 每次调用全量回传)"""
        return self._prob_t.detach().cpu().numpy()

    def expert_action(self, mode='hindsight'):
        """模仿预热专家:
        hindsight - 候选中真源优先, 其次感染节点 (真值, 仅作对照);
        struct    - 结构分最高的合法候选 (可部署冠军策略, 即 degree+kshell 排序)"""
        valid = self._valid()
        if mode == 'struct':
            score = self.struct_score[self.candidates].copy()
        else:
            score = 2.0 * self.labels_hot[self.candidates] \
                + self.any_infected[self.candidates]
        score[~valid] = -np.inf
        return int(np.argmax(score))

    # ---- 接口 ----
    def reset(self):
        self.mask = np.zeros(self.N, dtype=np.float32)
        self.mask_t = torch.zeros(self.N, device=self.device)
        self.t = 0
        self.selected = []
        self._update_candidates()
        self._prob_t = self.infer_fn(self.mask_t)
        self.prev_f1 = self._f1(self._prob_t)
        self.prev_H = self._entropy(self._prob_t)
        self.prev_ll = self._ll(self._prob_t)
        return self._state(), self._valid()

    def step(self, a):
        node = int(self.candidates[a])
        assert self.mask[node] < 0.5, '节点已被观测'
        self.mask[node] = 1.0
        self.mask_t[node] = 1.0                     # GPU 常驻 mask 单 bit 写入
        self.t += 1
        self.selected.append(node)
        self._update_candidates()
        self._prob_t = self.infer_fn(self.mask_t)
        f1 = self._f1(self._prob_t)
        H = self._entropy(self._prob_t)
        ll = self._ll(self._prob_t)
        shaping = self.w_inf * float(self.any_infected[node]) \
            + self.w_src * float(self.labels_hot[node])
        reward = self.w_f1 * (f1 - self.prev_f1) \
            + self.w_ll * (ll - self.prev_ll) \
            + self.beta * (self.prev_H - H) - self.step_cost + shaping
        self.prev_f1, self.prev_H, self.prev_ll = f1, H, ll
        done = self.t >= self.budget
        return self._state(), float(reward), done, \
            {'f1': f1, 'entropy': H, 'selected': list(self.selected)}


# ---------------------------------------------------------------- DQN 智能体
class DQNAgent:
    """Double DQN: 在线网络选动作, 目标网络评估"""

    def __init__(self, in_dim, hidden=64, lr=1e-3, gamma=0.95, device='cuda'):
        self.online = DuelingQNet(in_dim, hidden).to(device)
        self.target = DuelingQNet(in_dim, hidden).to(device)
        self.target.load_state_dict(self.online.state_dict())
        self.opt = torch.optim.Adam(self.online.parameters(), lr=lr)
        self.gamma = gamma
        self.device = device

    def act(self, state, adj, valid, eps, rng):
        return self.act_batch([state], [adj], [valid], eps, rng)[0]

    def act_batch(self, states, adjs, valids, eps, rng):
        """E 个环境一次前向: padding 后批量 Q, 再逐环境 ε-greedy"""
        E = len(states)
        m_max = max(s.shape[0] for s in states)
        Fd = states[0].shape[1]
        dev = self.device
        x = torch.zeros(E, m_max, Fd)
        A = torch.zeros(E, m_max, m_max)
        v = torch.zeros(E, m_max, dtype=torch.bool)
        nm = torch.zeros(E, m_max)
        for i, (s, adj, va) in enumerate(zip(states, adjs, valids)):
            m = s.shape[0]
            x[i, :m] = torch.from_numpy(s)
            A[i, :m, :m] = torch.from_numpy(adj.astype(np.float32))
            v[i, :m] = torch.from_numpy(va)
            nm[i, :m] = 1.0
        explore = rng.rand(E) < eps
        with torch.no_grad():
            q = self.online(x.to(dev), A.to(dev), v.to(dev), node_mask=nm.to(dev))
            a_greedy = q.argmax(dim=1).cpu().numpy()
        actions = []
        for i in range(E):
            if explore[i]:
                actions.append(int(rng.choice(np.where(valids[i])[0])))
            else:
                actions.append(int(a_greedy[i]))
        return actions

    def update(self, batch):
        # 批量版 Double DQN 更新: replay batch 直接在 device 上分配,
        # 每样本仅一次 H2D 拷贝; padding 节点 adj=0 被注意力隔离,
        # node_mask 保证 V(s) 的均值只统计真实候选, 数学上与逐样本循环等价
        Bn = len(batch)
        m_max = max(max(b[0].shape[0], b[4].shape[0]) for b in batch)
        Fd = batch[0][0].shape[1]
        dev = self.device
        x = torch.zeros(Bn, m_max, Fd, device=dev)
        A = torch.zeros(Bn, m_max, m_max, device=dev)
        x2 = torch.zeros(Bn, m_max, Fd, device=dev)
        A2 = torch.zeros(Bn, m_max, m_max, device=dev)
        v2 = torch.zeros(Bn, m_max, dtype=torch.bool, device=dev)
        nm = torch.zeros(Bn, m_max, device=dev)
        nm2 = torch.zeros(Bn, m_max, device=dev)
        act = torch.zeros(Bn, dtype=torch.long, device=dev)
        rew = torch.zeros(Bn, device=dev)
        fin = torch.zeros(Bn, device=dev)
        for i, (s, adj, a, r, s2, adj2, valid2, done) in enumerate(batch):
            m1 = s.shape[0]
            m2 = s2.shape[0]      # 前沿扩展后 next-state 候选可能更多
            x[i, :m1].copy_(torch.from_numpy(s))
            A[i, :m1, :m1].copy_(torch.from_numpy(adj))
            x2[i, :m2].copy_(torch.from_numpy(s2))
            A2[i, :m2, :m2].copy_(torch.from_numpy(adj2))
            v2[i, :m2].copy_(torch.from_numpy(valid2))
            nm[i, :m1] = 1.0
            nm2[i, :m2] = 1.0
            act[i] = a
            rew[i] = float(r)
            fin[i] = float(done)
        q = self.online(x, A, node_mask=nm).gather(1, act.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            a_star = self.online(x2, A2, v2, node_mask=nm2).argmax(dim=1)
            q_next = self.target(x2, A2, node_mask=nm2) \
                .gather(1, a_star.unsqueeze(1)).squeeze(1)
            y = rew + self.gamma * q_next * (1.0 - fin)
        loss = F.smooth_l1_loss(q, y)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 5.0)
        self.opt.step()
        return float(loss.item())

    def sync_target(self):
        self.target.load_state_dict(self.online.state_dict())


def imitate_warmup(agent, env_factories, episodes=60, seed=0, log_every=20,
                   expert='struct'):
    """行为克隆预热: 让 Q 在合法动作上复现专家排序。
    expert='struct' 把策略初始化到 degree+kshell 静态冠军水位,
    RL 随后只需学习自适应增量 (hindsight 专家在部分观测下不可判定, 已弃用)。"""
    tot_loss, n = 0.0, 0
    for ep in range(episodes):
        env = env_factories[ep % len(env_factories)]()
        state, valid = env.reset()
        done = False
        while not done:
            a_exp = env.expert_action(mode=expert)
            x = torch.from_numpy(state).float().to(agent.device)
            A = torch.from_numpy(env.cand_adj.astype(np.float32)).to(agent.device)
            v = torch.from_numpy(valid).to(agent.device)
            q = agent.online(x, A, v)
            loss = F.cross_entropy(
                q.unsqueeze(0),
                torch.tensor([a_exp], dtype=torch.long, device=agent.device))
            agent.opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.online.parameters(), 5.0)
            agent.opt.step()
            tot_loss += float(loss.item())
            n += 1
            state, _, done, _ = env.step(a_exp)
            valid = env._valid()
        if (ep + 1) % log_every == 0:
            print('[BC-%s] ep %d/%d  avg_loss=%.4f' % (expert, ep + 1, episodes, tot_loss / max(n, 1)),
                  flush=True)
            tot_loss, n = 0.0, 0
    agent.sync_target()


def train_agent(agent, env_factories, episodes=400, batch_size=32, warmup=64,
                eps_start=1.0, eps_end=0.05, eps_decay=150.0, target_sync=25,
                seed=111, log_every=20, n_envs=1):
    """向量化 rollout: 每轮并行推进 n_envs 个环境, Q 网络批量前向。
    学习语义与单环境一致 (同样的 transition 流, 每 transition 一次 update)。"""
    rng = np.random.RandomState(seed)
    buffer = ReplayBuffer()
    history = []
    ep = 0
    f_idx = 0
    last_sync = 0
    while ep < episodes:
        n_this = min(n_envs, episodes - ep)
        envs = [env_factories[(f_idx + j) % len(env_factories)]()
                for j in range(n_this)]
        f_idx += n_this
        eps = eps_end + (eps_start - eps_end) * math.exp(-ep / eps_decay)
        states, valids, dones, ep_rs = [], [], [], []
        infos = []
        for env in envs:
            s, va = env.reset()
            states.append(s)
            valids.append(va)
            dones.append(False)
            ep_rs.append(0.0)
        active = list(range(n_this))
        while active:
            acts = agent.act_batch([states[j] for j in active],
                                   [envs[j].cand_adj for j in active],
                                   [valids[j] for j in active], eps, rng)
            still = []
            for k, j in enumerate(active):
                env = envs[j]
                adj_now = env.cand_adj.copy()
                s2, r, done, info = env.step(acts[k])
                v2 = env._valid()
                buffer.push(states[j], adj_now, acts[k], r, s2,
                            env.cand_adj.copy(), v2, done)
                states[j] = s2
                valids[j] = v2
                ep_rs[j] += r
                if done:
                    dones[j] = True
                    history.append({'episode': ep, 'reward': ep_rs[j],
                                    'f1': info.get('f1', 0.0)})
                    ep += 1
                else:
                    still.append(j)
            # 每个 transition 一次 update (与单环境语义一致)
            if len(buffer) >= warmup:
                for _ in range(len(active)):
                    agent.update(buffer.sample(batch_size, rng))
            active = still
        if ep // target_sync > last_sync:
            agent.sync_target()
            last_sync = ep // target_sync
        if ep // log_every > (ep - n_this) // log_every or ep >= episodes:
            recent = history[-log_every:]
            print('[RL] ep %d/%d  eps=%.3f  avg_reward=%.4f  avg_final_F1=%.4f'
                  % (ep, episodes, eps,
                     np.mean([h['reward'] for h in recent]),
                     np.mean([h['f1'] for h in recent])), flush=True)
    agent.sync_target()
    return history


def greedy_rollout(agent, env):
    f1s, sels = greedy_rollout_batch(agent, [env])
    return f1s[0], sels[0]


def greedy_rollout_batch(agent, envs):
    """并行贪心评估 (eps=0)"""
    n = len(envs)
    states, valids, f1s, sels = [], [], [0.0] * n, [None] * n
    for env in envs:
        s, va = env.reset()
        states.append(s)
        valids.append(va)
    active = list(range(n))
    rng = np.random.RandomState(0)
    while active:
        acts = agent.act_batch([states[j] for j in active],
                               [envs[j].cand_adj for j in active],
                               [valids[j] for j in active], 0.0, rng)
        still = []
        for k, j in enumerate(active):
            s2, _, done, info = envs[j].step(acts[k])
            states[j] = s2
            valids[j] = envs[j]._valid()
            if done:
                f1s[j] = info['f1']
                sels[j] = info['selected']
            else:
                still.append(j)
        active = still
    return f1s, sels


def greedy_adaptive_rollout(env):
    """自适应启发式基线: 每步观测当前后验概率最高的候选 (公平的非RL自适应对照)"""
    state, valid = env.reset()
    done, info = False, {}
    while not done:
        probs = env.cur_prob[env.candidates].copy()
        probs[~valid] = -np.inf
        a = int(np.argmax(probs))
        state, _, done, info = env.step(a)
        valid = env._valid()
    return info['f1']


# ---------------------------------------------------------------- witness 选择器
def _all_pairs_shortest_path(nbrs, N, cache_path=None):
    """全对最短路 (每图一次; 优先 scipy.csgraph, 失败回退纯 Python BFS)"""
    import os as _os
    if cache_path and _os.path.exists(cache_path):
        return np.load(cache_path)
    D = None
    try:
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import shortest_path
        indptr = np.zeros(N + 1, dtype=np.int64)
        for v in range(N):
            indptr[v + 1] = indptr[v] + len(nbrs[v])
        indices = np.concatenate(
            [nbrs[v] if len(nbrs[v]) else np.array([], dtype=np.int64)
             for v in range(N)]).astype(np.int64) if N > 0 else np.array([], dtype=np.int64)
        A = csr_matrix((np.ones(len(indices), dtype=np.int8), indices, indptr),
                       shape=(N, N))
        D = shortest_path(A, directed=False, unweighted=True)
    except Exception:
        D = np.full((N, N), np.inf)
        for s in range(N):
            dist = np.full(N, np.inf)
            dist[s] = 0.0
            q = deque([s])
            while q:
                v = q.popleft()
                for u in nbrs[v]:
                    if np.isinf(dist[u]):
                        dist[u] = dist[v] + 1
                        q.append(int(u))
            D[s] = dist
    finite = np.isfinite(D)
    fill = float(D[finite].max() + 1.0) if finite.any() else float(N)
    D = np.where(finite, D, fill).astype(np.float32)
    if cache_path:
        np.save(cache_path, D)
    return D


class WitnessSelector:
    """Spinelli 式自适应观测选择 (不学习, 可部署, GPU):

    思想 (Back to the Source, WWW 2017): 当前(掩码)后验给出 top-L 竞争源假设,
    观测"最能区分这些假设"的节点 (witness node)。两种打分:
      dist_var : 假设到节点的最短路距离的后验加权方差 (解析, 瞬时);
                 感染到达时间近似单调于距离 -> 距离越分散, 观测其感染时间
                 越能区分不同假设源; 除以 (均值+1) 偏好近距早见的观测点。
      ig_mc    : 从每个假设出发做 GPU 批量并行 IC 模拟, 节点首感染时间
                 关于假设的后验互信息 (期望信息增益, 贝叶斯实验设计)。
    只用拓扑 + 当前后验, 不用真值; 观测范围沿用 env.candidates 剪枝集。
    mode=posterior 退化为原 greedy_adaptive (后验最大), 供同一批量框架复用。"""

    def __init__(self, gstatic, device, ic_p, L=16, R=16, t_sim=8,
                 dist_cache=None):
        self.g = gstatic
        self.device = device
        self.ic_p = float(ic_p)
        self.L, self.R, self.t_sim = int(L), int(R), int(t_sim)
        N = gstatic.N
        D = _all_pairs_shortest_path(gstatic.nbrs, N, cache_path=dist_cache)
        self.D_t = torch.from_numpy(D).to(device)                  # [N,N]
        adj = np.zeros((N, N), dtype=np.float32)
        for v in range(N):
            adj[v, gstatic.nbrs[v]] = 1.0
        self.adj_t = torch.from_numpy(adj).to(device)              # [N,N] 稠密
        self.log1mp = math.log(1.0 - self.ic_p)

    @staticmethod
    def _hypotheses(probs, L):
        w, idx = torch.topk(probs, min(L, probs.shape[1]), dim=1)
        w = w / w.sum(dim=1, keepdim=True).clamp(min=1e-12)
        return idx, w                                              # [E,L]

    def _posterior_scores(self, probs, cand_mask):
        return probs.masked_fill(~cand_mask, float('-inf'))

    def dist_var_scores(self, probs, cand_mask):
        idx, w = self._hypotheses(probs, self.L)
        Dl = self.D_t[idx]                                         # [E,L,N]
        mu = (w.unsqueeze(2) * Dl).sum(1)                          # [E,N]
        var = (w.unsqueeze(2) * (Dl - mu.unsqueeze(1)) ** 2).sum(1)
        score = var / (mu + 1.0)
        return score.masked_fill(~cand_mask, float('-inf'))

    def ig_mc_scores(self, probs, cand_mask):
        E, N = probs.shape
        idx, w = self._hypotheses(probs, self.L)
        L = idx.shape[1]
        R, T = self.R, self.t_sim
        K = T + 2                                                  # 桶: 0..T, 从未感染
        src = idx.reshape(-1).repeat_interleave(R)                 # [E*L*R]
        B = src.shape[0]
        ar = torch.arange(B, device=self.device)
        inf = torch.zeros(B, N, dtype=torch.bool, device=self.device)
        inf[ar, src] = True
        front = inf.clone()
        tau = torch.full((B, N), T + 1, dtype=torch.long, device=self.device)
        adj = self.adj_t
        for t in range(1, T + 1):
            expo = front.float() @ adj                             # 活跃邻居计数
            p_inf = -torch.expm1(self.log1mp * expo)               # 1-(1-p)^expo
            new = (torch.rand_like(p_inf) < p_inf) & ~inf
            tau[new] = t
            inf |= new
            front = new
            if not bool(front.any()):
                break
        tau = tau.view(E, L, R, N)
        h = torch.empty(E, L, N, K, device=self.device)
        for k in range(K):
            h[:, :, :, k] = (tau == k).float().mean(dim=2)         # P(tau(u)=k|假设l)
        h = h.clamp(min=1e-9)
        H_l = -(h * h.log()).sum(-1)                               # [E,L,N]
        q = torch.einsum('el,eluk->euk', w, h).clamp(min=1e-9)     # 混合预测分布
        H_q = -(q * q.log()).sum(-1)                               # [E,N]
        mi = H_q - (w.unsqueeze(2) * H_l).sum(1)                   # 互信息=期望信息增益
        return mi.masked_fill(~cand_mask, float('-inf'))

    def scores(self, probs, cand_mask, mode):
        if mode == 'posterior':
            return self._posterior_scores(probs, cand_mask)
        if mode == 'dist_var':
            return self.dist_var_scores(probs, cand_mask)
        return self.ig_mc_scores(probs, cand_mask)


@torch.no_grad()
def witness_rollout_batch(envs, selector, mode='dist_var'):
    """自适应 rollout (批量并行): 每步用 backbone 后验 + 选择器打分选观测点"""
    n = len(envs)
    for env in envs:
        env.reset()
    N = envs[0].N
    dev = selector.device
    f1s, sels = [0.0] * n, [None] * n
    active = list(range(n))
    while active:
        probs = torch.stack([envs[j]._prob_t for j in active])     # [E,N]
        cand_mask = torch.zeros(len(active), N, dtype=torch.bool, device=dev)
        for k, j in enumerate(active):
            env = envs[j]
            cand_mask[k, torch.from_numpy(env.candidates).to(dev)] = \
                torch.from_numpy(env._valid()).to(dev)
        pick = selector.scores(probs, cand_mask, mode).argmax(dim=1).cpu().numpy()
        still = []
        for k, j in enumerate(active):
            env = envs[j]
            node = int(pick[k])
            pos = int(np.where(env.candidates == node)[0][0])
            _, _, done, info = env.step(pos)
            if done:
                f1s[j] = info['f1']
                sels[j] = info['selected']
            else:
                still.append(j)
        active = still
    return f1s, sels
