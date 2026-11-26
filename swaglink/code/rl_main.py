# -*- coding: utf-8 -*-
"""
rl_main.py — 两阶段训练入口 (观测成本语义 · 无泄漏版)

  Stage 1: 训练/加载溯源主干 (5×GCN + Transformer + GAT, 与 main.py 同构;
           注意 main.py 中 args.output_GCN=1 与 Transformer(input_size=8) 不匹配,
           这里统一用 EMB=8)
  Stage 2: 冻结主干, 训练 RL 关键节点选择器 (结构剪枝 + 自适应候选扩张
           + Dueling Double DQN)

  基线设计 (括号内为信息合法性):
    rl              : 本文方法 (拓扑 + 已观测信息, 可部署)
    greedy_adaptive : 自适应贪心, 每步观测当前后验最高候选 (同上, 可部署)
    degree_topk     : 非自适应结构启发式 (只用拓扑, 可部署)
    kshell_topk     : 非自适应结构启发式 (只用拓扑, 可部署)
    random          : 随机 (可部署)
    oracle_topk     : 全观测后验 top-k 【oracle 上界, 不可部署, 仅作参考】
    full_obs        : 观测全部节点 【成本上界】

用法:
  python rl_main.py --dataset karate                       # 有ckpt则加载
  python rl_main.py --dataset jazz --retrain --episodes 600
  python rl_main.py --dataset facebook --budget 50 --cand-m 64 --episodes 800
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

import args
from dataReader import DataReader, split_ids
from model import GCN, Transformer, GAT
from rl_keynode import (KeyNodeEnv, DQNAgent, GraphStatic, train_agent,
                        imitate_warmup, greedy_rollout_batch,
                        greedy_adaptive_rollout,
                        WitnessSelector, witness_rollout_batch)

args.filters = list(map(int, args.filters.split(',')))
EMB = 8  # GCN 每时间戳输出维度, 与 Transformer/GAT 输入一致

# FGSSI Table I 的 G1~G3
DATASET_INFO = {
    'Karate':   dict(nodes=34,   source_num=3),
    'Jazz':     dict(nodes=198,  source_num=20),
    'Facebook': dict(nodes=4039, source_num=404),
    'TwitchES': dict(nodes=4648, source_num=465),
}


def apply_dataset_overrides(cfg):
    args.dataset = cfg.dataset
    info = DATASET_INFO[cfg.dataset]
    args.network_verNum = cfg.nodes or info['nodes']
    args.source_num = cfg.source_num or info['source_num']
    args.graph_num = cfg.graph_num or args.graph_num
    args.Nodes_total_NUM = args.network_verNum * args.graph_num


# ----------------------------------------------------------------- 数据集
def load_data(data_dir, seed, folds):
    """优先读 npz 缓存 (大图上 DataReader 文本解析很慢); 否则走原始 DataReader 并写缓存"""
    cache = os.path.join(data_dir, 'cache.npz')
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        data = {k: z[k] for k in z.files}
        print('== 命中缓存 %s ==' % cache, flush=True)
    else:
        data = DataReader(data_dir=data_dir,
                          rnd_state=np.random.RandomState(seed),
                          folds=folds,
                          use_cont_node_attr=args.use_cont_node_attr).data
        np.savez(cache, **{k: v for k, v in data.items() if k != 'splits'})
        print('== 已写缓存 %s ==' % cache, flush=True)
    graph_num = data['targets'].shape[0]
    rs = np.random.RandomState(seed)
    train_ids, test_ids = split_ids(rs.permutation(graph_num), folds=folds)
    data['splits'] = [{'train': t, 'test': e} for t, e in zip(train_ids, test_ids)]
    return data


class FoldDataset(torch.utils.data.Dataset):
    """替代 dataLodaer.GraphData (原实现 features_T1~T4 误复制 features_T0)"""

    def __init__(self, data, fold_id, split):
        self.idx = data['splits'][fold_id][split]
        self.adj = data['adj_list'][0]
        self.snapshots = data['snapshots']
        self.labels = data['targets']
        self.feats = [data['features_T%d' % t] for t in range(args.pick_T_num)]

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        g = self.idx[i]
        out = [torch.from_numpy(self.adj).float(),
               torch.from_numpy(np.asarray(self.labels[g])),
               torch.from_numpy(np.asarray(self.snapshots[g]))]
        out += [torch.from_numpy(self.feats[t][g]).float() for t in range(args.pick_T_num)]
        return out


def collate_batch(batch):
    B = len(batch)
    C = batch[0][-1].shape[1]
    N = args.network_verNum
    A = torch.zeros(1, N, N)
    A[0] = batch[0][0]
    x = torch.zeros(B, args.pick_T_num, N, C)
    P = torch.zeros(B, args.pick_T_num, N)
    labels = torch.zeros(B, batch[0][1].shape[0])
    for b in range(B):
        for t in range(args.pick_T_num):
            x[b, t] = batch[b][3 + t]
        P[b] = batch[b][2]
        labels[b] = batch[b][1]
    return [A, labels, P, x, torch.tensor(N)]


# ------------------------------------------------------------------ 主干
def temporal_adj():
    T = args.pick_T_num
    ADG = torch.zeros(T, T)
    for i in range(T):
        for j in range(T):
            if abs(i - j) <= 1:
                ADG[i, j] = 1
    return ADG.to(args.device)


def build_backbone():
    GCNs = [GCN(in_features=4, out_features=EMB, n_hidden=args.n_hidden,
                filters=args.filters, dropout=args.dropout,
                behavior_identity=args.behavior_identity, FC=True).to(args.device)
            for _ in range(args.pick_T_num)]
    tran = Transformer(input_size=EMB, hidden_channels=EMB, out_channels=EMB,
                       num_layers=1, use_time=True, use_bn=False).to(args.device)
    gat = GAT(nfeat=EMB, nhid=-1, nclass=2, dropout=0, alpha=0.01,
              nheads=args.nhead).to(args.device)
    return GCNs, tran, gat


def backbone_forward(models, data, ADG):
    """返回 [B, N, 2] 源/非源概率"""
    GCNs, tran, gat = models
    B = data[3].shape[0]
    output = torch.zeros(B, args.pick_T_num, args.network_verNum, EMB).to(args.device)
    for T_index in range(args.pick_T_num):
        output[:, T_index, :, :] = GCNs[T_index](data, T_index)
    pred = tran(output)
    pred = pred.reshape(B, args.network_verNum, args.pick_T_num, -1)
    pred = pred.transpose(1, 2) + output                     # [B, T, N, EMB]
    pred_att = gat(pred, ADG)                              # [B, N, 2] (batched)
    return pred_att


def f1_score(prob, labels_hot, k=None):
    k = k or args.source_num
    B = prob.shape[0]
    s = 0.0
    for i in range(B):
        top = torch.topk(prob[i], k).indices
        s += float(labels_hot[i][top].sum().item()) / k
    return s / B


def train_backbone(models, train_loader, epochs, ADG):
    GCNs, tran, gat = models
    params = [p for g in GCNs for p in g.parameters()] \
        + list(tran.parameters()) + list(gat.parameters())
    opt = optim.Adam(params, lr=args.lr)
    for epoch in range(epochs):
        for g in GCNs:
            g.train()
        tran.train()
        gat.train()
        tot, fs, ns = 0.0, 0.0, 0
        for data in train_loader:
            data = [d.to(args.device) for d in data]
            B = data[3].shape[0]
            opt.zero_grad()
            pred = backbone_forward(models, data, ADG)
            labels = data[1]
            labels_mul_hot = torch.zeros(B, args.network_verNum).to(args.device)
            for i in range(B):
                labels_mul_hot[i, labels[i].long()] = 1
            loss = GCNs[0].loss(pred=pred.transpose(1, 2),
                                label_sourceNum=labels.long(),
                                label_hot=labels_mul_hot.long())
            loss.backward()
            opt.step()
            tot += loss.item() * B
            ns += B
            fs += B * f1_score(pred[:, :, 1], labels_mul_hot)
        print('[Backbone] epoch %d/%d  loss=%.4f  train-F1=%.4f'
              % (epoch + 1, epochs, tot / max(ns, 1), fs / max(ns, 1)), flush=True)


def finetune_backbone_masked(models, train_loader, epochs, ADG, obs_ratio, seed=111,
                             ratio_lo=None, ratio_hi=None):
    """Stage 1.5: mask fine-tuning. At deployment only a few nodes are observed,
    so the backbone must adapt to sparse observation inputs.
    Informative-mask mixture per batch:
      50% uniform random mask   - robustness to arbitrary subsets
      30% infected-biased mask  - backbone sees informative observation patterns
      20% frontier-biased mask  - neighbours of infected nodes (propagation front)
    Expected observed ratio ~ U(0.5r, 1.5r) in all three cases."""
    GCNs, tran, gat = models
    params = [p for g in GCNs for p in g.parameters()] \
        + list(tran.parameters()) + list(gat.parameters())
    opt = optim.Adam(params, lr=args.lr)
    rng = np.random.RandomState(seed)
    N = args.network_verNum
    for epoch in range(epochs):
        for g in GCNs:
            g.train()
        tran.train()
        gat.train()
        tot, fs, ns = 0.0, 0.0, 0
        for data in train_loader:
            data = [d.to(args.device) for d in data]
            B = data[3].shape[0]
            if ratio_lo is not None and ratio_hi is not None:
                ratio = float(np.clip(rng.uniform(ratio_lo, ratio_hi), 0.01, 1.0))
            else:
                ratio = float(np.clip(rng.uniform(0.5, 1.5) * obs_ratio, 0.01, 1.0))
            u = rng.rand()
            if u < 0.5:
                mask = torch.from_numpy(
                    (rng.rand(B, 1, N, 1) < ratio).astype(np.float32)).to(args.device)
            else:
                infected = (data[2][:, -1, :] > 0).float()              # [B, N]
                weight = 1.0 + 2.0 * infected
                if u >= 0.8:
                    nbr_inf = ((infected @ data[0][0]) > 0).float()
                    weight = weight + 1.5 * nbr_inf * (1.0 - infected)
                prob = ratio * N * weight / weight.sum(dim=1, keepdim=True).clamp(min=1e-6)
                prob = prob.clamp(max=1.0)
                mask = (torch.rand(B, N, device=args.device) < prob).float().view(B, 1, N, 1)
            # 全部 4 通道均为感染派生 (one-hot 感染态 + lpsi), 未观测节点整节点置零;
            # one-hot [0,0] 天然充当 "未知" 标志, 拓扑信息经邻接传播免费提供
            data[3] = data[3] * mask
            opt.zero_grad()
            pred = backbone_forward(models, data, ADG)
            labels = data[1]
            labels_mul_hot = torch.zeros(B, N).to(args.device)
            for i in range(B):
                labels_mul_hot[i, labels[i].long()] = 1
            loss = GCNs[0].loss(pred=pred.transpose(1, 2),
                                label_sourceNum=labels.long(),
                                label_hot=labels_mul_hot.long())
            loss.backward()
            opt.step()
            tot += loss.item() * B
            ns += B
            fs += B * f1_score(pred[:, :, 1], labels_mul_hot)
        # train 模式下的 F1 受 dropout 干扰, 每个 epoch 末用 eval 模式重测真实掩码 F1
        for g in GCNs:
            g.eval()
        tran.eval()
        gat.eval()
        fe, ne = 0.0, 0
        with torch.no_grad():
            for bi, edata in enumerate(train_loader):
                if bi >= 5:
                    break
                edata = [d.to(args.device) for d in edata]
                B = edata[3].shape[0]
                emask = (torch.rand(B, 1, N, 1, device=args.device)
                         < obs_ratio).float()
                ed = [edata[0], edata[1], edata[2], edata[3] * emask]
                epred = backbone_forward(models, ed, ADG)
                ehot = torch.zeros(B, N).to(args.device)
                for i in range(B):
                    ehot[i, edata[1][i].long()] = 1
                fe += B * f1_score(epred[:, :, 1], ehot)
                ne += B
        print('[MaskFT-mix] epoch %d/%d  loss=%.4f  trainF1(noisy)=%.4f  eval-F1(masked, r~%.3f)=%.4f'
              % (epoch + 1, epochs, tot / max(ns, 1), fs / max(ns, 1),
                 obs_ratio, fe / max(ne, 1)), flush=True)
@torch.no_grad()
def diag_masked_eval(models, loader, ADG, obs_ratio, n_rep=3, seed=999):
    """仪器诊断: 部署观测率下, 三种观测模式的后验质量。
    若 infected-biased 不明显高于 random, 说明主干对信息型观测不敏感,
    选择器 (无论 RL 还是启发式) 都没有可利用的信号。"""
    rng = np.random.RandomState(seed)
    N = args.network_verNum
    res = {'random': 0.0, 'infected': 0.0, 'frontier': 0.0}
    nb = 0
    for data in loader:
        data = [d.to(args.device) for d in data]
        B = data[3].shape[0]
        labels = data[1]
        labels_mul_hot = torch.zeros(B, N).to(args.device)
        for i in range(B):
            labels_mul_hot[i, labels[i].long()] = 1
        infected = (data[2][:, -1, :] > 0).float()
        nbr_inf = ((infected @ data[0][0]) > 0).float() * (1.0 - infected)
        for rep in range(n_rep):
            ratio = float(np.clip(rng.uniform(0.5, 1.5) * obs_ratio, 0.01, 1.0))
            for name, weight in (('random', torch.ones(B, N, device=args.device)),
                                 ('infected', 1.0 + 2.0 * infected),
                                 ('frontier', 1.0 + 2.0 * infected + 1.5 * nbr_inf)):
                prob = ratio * N * weight / weight.sum(dim=1, keepdim=True).clamp(min=1e-6)
                prob = prob.clamp(max=1.0)
                mask = (torch.rand(B, N, device=args.device) < prob).float().view(B, 1, N, 1)
                d = [data[0], data[1], data[2], data[3] * mask]   # 全通道掩码
                pred = backbone_forward(models, d, ADG)
                res[name] += B * f1_score(pred[:, :, 1], labels_mul_hot)
        nb += B
    for k in res:
        res[k] /= max(nb * n_rep, 1)
    print('[Diag] masked-eval F1 @ r~%.3f: random=%.4f  infected-biased=%.4f  frontier-biased=%.4f'
          % (obs_ratio, res['random'], res['infected'], res['frontier']), flush=True)
    return res


def save_backbone(models, path):
    GCNs, tran, gat = models
    torch.save({'gcn': [g.state_dict() for g in GCNs],
                'tran': tran.state_dict(), 'gat': gat.state_dict()}, path)


def load_backbone(models, path):
    ckpt = torch.load(path, map_location=args.device)
    GCNs, tran, gat = models
    for g, sd in zip(GCNs, ckpt['gcn']):
        g.load_state_dict(sd)
    tran.load_state_dict(ckpt['tran'])
    gat.load_state_dict(ckpt['gat'])


@torch.no_grad()
def eval_backbone(models, loader, ADG):
    for g in models[0]:
        g.eval()
    models[1].eval()
    models[2].eval()
    fs, ns = 0.0, 0
    for data in loader:
        data = [d.to(args.device) for d in data]
        B = data[3].shape[0]
        pred = backbone_forward(models, data, ADG)
        labels = data[1]
        labels_mul_hot = torch.zeros(B, args.network_verNum).to(args.device)
        for i in range(B):
            labels_mul_hot[i, labels[i].long()] = 1
        fs += B * f1_score(pred[:, :, 1], labels_mul_hot)
        ns += B
    return fs / max(ns, 1)


# ------------------------------------------------------------- RL 环境工厂
@torch.no_grad()
def precompute_oracle_probs(models, dataset, ADG, batch_size=64):
    """全观测后验 —— 仅用于 oracle_topk 参考线, 不进入任何可部署模块"""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        collate_fn=collate_batch)
    probs = []
    for data in loader:
        data = [d.to(args.device) for d in data]
        pred = backbone_forward(models, data, ADG)
        probs.append(pred[:, :, 1].cpu().numpy())
    return np.concatenate(probs, axis=0)


def make_env_factories(models, dataset, ADG, cfg):
    """每图一个 env 工厂。

    内存与数据流优化 (不改变算法语义):
      - 拓扑全数据集只建一份 GraphStatic (稀疏邻接表 + 结构先验),
        取代每 env 一份 dense adj (FB: 1150 x 65MB -> ~2MB);
      - 每图的 snapshots / labels / feats 只预处理一次, env 实例共享引用;
      - infer 接受并返回 GPU tensor (mask 常驻 GPU, 后验不回传),
        环境内部仅每步 m 个候选后验值 D2H。
    """
    factories = []
    adj_gpu = None
    gstatic = None
    rowsum0 = None
    for i in range(len(dataset)):
        item = collate_batch([dataset[i]])
        if adj_gpu is None:
            adj_gpu = item[0].to(args.device)
            adj_np = item[0][0].numpy()
            gstatic = GraphStatic(adj_np)
            rowsum0 = adj_np.sum(1)
            del adj_np
        else:
            # 拓扑一致性快速校验 (同网络的不同级联样本应共享同一拓扑)
            rs = item[0][0].numpy().sum(1)
            if not np.allclose(rs, rowsum0):
                raise RuntimeError(
                    '样本 %d 拓扑与样本 0 不一致: 同数据集应共享同一网络' % i)
        labels_hot = np.zeros(args.network_verNum, dtype=np.float32)
        labels_hot[item[1][0].long().numpy()] = 1.0
        labels_hot_t = torch.from_numpy(labels_hot).to(args.device)
        snapshots = item[2][0].cpu().numpy().astype(np.float32)
        feats = item[3].to(args.device)                # [1, T, N, C] (全为感染派生通道)

        def make(models=models, feats=feats, labels_hot=labels_hot,
                 labels_hot_t=labels_hot_t, snapshots=snapshots,
                 gstatic=gstatic, cfg=cfg, ADG=ADG, adj_gpu=adj_gpu):
            def infer(mask_t):
                with torch.no_grad():
                    d = [adj_gpu, None, None, feats * mask_t.view(1, 1, -1, 1)]
                    pred = backbone_forward(models, d, ADG)
                    return pred[0, :, 1].detach()
            return KeyNodeEnv(infer, snapshots, gstatic, labels_hot,
                              budget=cfg.budget, device=args.device,
                              labels_hot_t=labels_hot_t, beta=cfg.beta,
                              source_num=args.source_num, cand_m=cfg.cand_m,
                              w_f1=cfg.w_f1, w_ll=cfg.w_ll,
                              w_inf=cfg.w_inf, w_src=cfg.w_src)
        factories.append(make)
    return factories, gstatic



# ----------------------------------------------------------------- 评估
def evaluate_baselines(test_factories, oracle_probs):
    """与种子无关的对照组 (random 用固定 rng, 各种子下可复现)"""
    rng = np.random.RandomState(0)
    keys = ['greedy_adaptive', 'degree_topk', 'kshell_topk',
            'random', 'oracle_topk', 'full_obs']
    rows = {k: [] for k in keys}
    for i, make in enumerate(test_factories):
        env = make()
        # 成本上界: 观测全部节点
        rows['full_obs'].append(env.f1_with_mask(np.ones(env.N, dtype=np.float32)))
        # oracle 上界: 全观测后验 top-k (不可部署, 仅参考)
        mask = np.zeros(env.N, dtype=np.float32)
        mask[np.argsort(-oracle_probs[i])[:env.budget]] = 1
        rows['oracle_topk'].append(env.f1_with_mask(mask))
        # 非自适应结构启发式 (可部署)
        for name, score in [('degree_topk', env.deg_norm),
                            ('kshell_topk', env.kshell_norm)]:
            mask = np.zeros(env.N, dtype=np.float32)
            mask[np.argsort(-score)[:env.budget]] = 1
            rows[name].append(env.f1_with_mask(mask))
        rs = []
        for _ in range(5):
            mask = np.zeros(env.N, dtype=np.float32)
            mask[rng.choice(env.N, size=env.budget, replace=False)] = 1
            rs.append(env.f1_with_mask(mask))
        rows['random'].append(float(np.mean(rs)))
        # 自适应贪心 (可部署, 非 RL)
        rows['greedy_adaptive'].append(greedy_adaptive_rollout(make()))
    return {k: float(np.mean(v)) for k, v in rows.items()}


def evaluate_rl(agent, test_factories, n_envs=16):
    """单种子 RL 贪心策略评估 (批量并行 rollout), 返回逐环境 F1 列表"""
    scores = []
    for st in range(0, len(test_factories), n_envs):
        envs = [make() for make in test_factories[st:st + n_envs]]
        f1s, _ = greedy_rollout_batch(agent, envs)
        scores.extend(f1s)
    return scores


# ------------------------------------------------------------------ 主流程
IC_P_DEFAULT = {'Karate': 0.15, 'Jazz': 0.035, 'Facebook': 0.03,
                'TwitchES': 0.03, 'PageLarge': 0.05, 'Gowalla': 0.08}


def run_curve(cfg):
    """F1-vs-预算曲线评估: 同一宽观测率掩码微调主干, 多预算对比可部署选择器

    选择器 (信息合法性):
      random / degree_topk / kshell_topk : 静态 (可部署)
      posterior_greedy  : 自适应, 每步观测当前后验最大候选 (原 greedy_adaptive)
      witness_dist_var  : Spinelli 式 witness, 后验加权距离方差 (解析)
      witness_ig_mc     : Spinelli 式 witness, GPU 并行 IC 模拟的信息增益
      oracle_topk / full_obs : 参考线 (不可部署)
    输出: ./data/curve_{ds}.json + ./data/curve_{ds}.png
    """
    budgets = sorted(int(x) for x in cfg.budgets.split(',') if x.strip())
    N = args.network_verNum
    ic_p = cfg.ic_p if cfg.ic_p is not None else IC_P_DEFAULT[args.dataset]
    lo = cfg.ft_lo if cfg.ft_lo is not None else max(0.01, 0.5 * min(budgets) / N)
    hi = cfg.ft_hi if cfg.ft_hi is not None else min(1.0, 1.5 * max(budgets) / N)
    ckpt = './data/backbone_rl_%s.pth' % cfg.dataset
    ckpt_curve = './data/backbone_rl_%s_curve_masked.pth' % cfg.dataset
    out_json = './data/curve_%s.json' % cfg.dataset
    out_png = './data/curve_%s.png' % cfg.dataset

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    print('== [curve] 加载数据 %s (N=%d, 源=%d), budgets=%s, IC p=%.3f =='
          % (args.dataset, N, args.source_num, budgets, ic_p), flush=True)
    data = load_data('./data/%s/' % args.dataset, args.seed, args.folds)
    for t in range(args.pick_T_num):
        data['features_T%d' % t] = np.concatenate(
            (data['adj_features_T%d' % t],
             data['features_T%d' % t][:, :, range(1, 3)]), axis=2).astype(np.float32)
    train_set = FoldDataset(data, cfg.fold, 'train')
    test_set = FoldDataset(data, cfg.fold, 'test')
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              collate_fn=collate_batch)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False,
                             collate_fn=collate_batch)
    print('[curve] train %d / test %d' % (len(train_set), len(test_set)), flush=True)

    ADG = temporal_adj()
    models = build_backbone()
    if os.path.exists(ckpt_curve) and not cfg.retrain:
        load_backbone(models, ckpt_curve)
        print('== [curve] 加载已有宽观测率掩码 ckpt %s ==' % ckpt_curve, flush=True)
    else:
        if os.path.exists(ckpt) and not cfg.retrain:
            load_backbone(models, ckpt)
            print('== [curve] 加载主干 ckpt %s ==' % ckpt, flush=True)
        else:
            print('== [curve] Stage 1: 训练溯源主干 ==', flush=True)
            train_backbone(models, train_loader, cfg.backbone_epochs, ADG)
            save_backbone(models, ckpt)
        print('== [curve] Stage 1.5: 宽观测率掩码微调 [%.3f, %.3f] =='
              % (lo, hi), flush=True)
        finetune_backbone_masked(models, train_loader, cfg.mask_ft_epochs, ADG,
                                 (min(budgets) + max(budgets)) / 2.0 / N,
                                 ratio_lo=lo, ratio_hi=hi)
        save_backbone(models, ckpt_curve)
        print('[curve] 掩码微调完成, 已保存 %s' % ckpt_curve, flush=True)

    for g in models[0]:
        g.eval()
    models[1].eval()
    models[2].eval()
    for p in [p for g in models[0] for p in g.parameters()] \
            + list(models[1].parameters()) + list(models[2].parameters()):
        p.requires_grad_(False)

    full_f1 = eval_backbone(models, test_loader, ADG)
    print('== [curve] 主干(全观测) test-F1 = %.4f ==' % full_f1, flush=True)
    print('== [curve] 预计算 oracle 后验 (仅参考线) ==', flush=True)
    oracle_test = precompute_oracle_probs(models, test_set, ADG)

    keys = ['random', 'degree_topk', 'kshell_topk', 'posterior_greedy',
            'witness_dist_var', 'witness_ig_mc', 'oracle_topk', 'full_obs']
    selector = None
    all_results = {}
    rng = np.random.RandomState(0)
    for k in budgets:
        cfg.budget = k
        test_factories, gstatic = make_env_factories(models, test_set, ADG, cfg)
        if selector is None:
            selector = WitnessSelector(
                gstatic, args.device, ic_p=ic_p,
                L=cfg.wit_l, R=cfg.wit_r, t_sim=cfg.t_sim,
                dist_cache='./data/apsp_%s.npy' % cfg.dataset)
        rows = {kk: [] for kk in keys}
        for i, make in enumerate(test_factories):
            env = make()
            rows['full_obs'].append(env.f1_with_mask(np.ones(env.N, np.float32)))
            mask = np.zeros(env.N, np.float32)
            mask[np.argsort(-oracle_test[i])[:k]] = 1
            rows['oracle_topk'].append(env.f1_with_mask(mask))
            for name, sc in [('degree_topk', env.deg_norm),
                             ('kshell_topk', env.kshell_norm)]:
                mask = np.zeros(env.N, np.float32)
                mask[np.argsort(-sc)[:k]] = 1
                rows[name].append(env.f1_with_mask(mask))
            rs = []
            for _ in range(5):
                mask = np.zeros(env.N, np.float32)
                mask[rng.choice(env.N, size=k, replace=False)] = 1
                rs.append(env.f1_with_mask(mask))
            rows['random'].append(float(np.mean(rs)))
        for st in range(0, len(test_factories), cfg.n_envs):
            envs = [mk() for mk in test_factories[st:st + cfg.n_envs]]
            for mode, key in [('posterior', 'posterior_greedy'),
                              ('dist_var', 'witness_dist_var'),
                              ('ig_mc', 'witness_ig_mc')]:
                torch.manual_seed(0)
                f1s, _ = witness_rollout_batch(envs, selector, mode)
                rows[key] += f1s
            print('[curve] k=%d 自适应 rollout %d/%d'
                  % (k, min(st + cfg.n_envs, len(test_factories)),
                     len(test_factories)), flush=True)
        all_results[str(k)] = {
            kk: {'mean': float(np.mean(rows[kk])),
                 'std': float(np.std(rows[kk]))} for kk in keys}
        line = '  '.join('%s=%.4f' % (kk, all_results[str(k)][kk]['mean'])
                         for kk in keys)
        print('[curve] k=%-3d %s' % (k, line), flush=True)

    all_results['_meta'] = {
        'dataset': args.dataset, 'N': N, 'source_num': args.source_num,
        'ic_p': ic_p, 'ft_range': [lo, hi], 'backbone_full_f1': full_f1,
        'budgets': budgets,
        'witness': {'L': cfg.wit_l, 'R': cfg.wit_r, 't_sim': cfg.t_sim},
    }
    with open(out_json, 'w') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print('[curve] 结果已写入 %s' % out_json, flush=True)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    order = ['random', 'degree_topk', 'kshell_topk', 'posterior_greedy',
             'witness_dist_var', 'witness_ig_mc', 'oracle_topk']
    plt.figure(figsize=(7.5, 4.8))
    for key in order:
        means = [all_results[str(k)][key]['mean'] for k in budgets]
        if key == 'oracle_topk':
            plt.plot(budgets, means, 'k--', alpha=0.5, label=key + ' (upper ref)')
        else:
            plt.plot(budgets, means, '-o', markersize=4, label=key)
    plt.axhline(full_f1, color='gray', ls=':', alpha=0.7,
                label='full_obs (cost upper bound)')
    plt.xlabel('observation budget k (N=%d, %d sources)' % (N, args.source_num))
    plt.ylabel('test F1')
    plt.title('%s: F1 vs observation budget' % args.dataset)
    plt.grid(alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    print('[curve] 曲线已保存 %s' % out_png, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='Karate',
                        choices=list(DATASET_INFO.keys()))
    parser.add_argument('--nodes', type=int, default=None)
    parser.add_argument('--graph-num', type=int, default=None)
    parser.add_argument('--source-num', type=int, default=None)
    parser.add_argument('--retrain', action='store_true')
    parser.add_argument('--episodes', type=int, default=600)
    parser.add_argument('--budget', type=int, default=None)
    parser.add_argument('--cand-m', type=int, default=32)
    parser.add_argument('--beta', type=float, default=1.0)
    parser.add_argument('--w-ll', type=float, default=0.5,
                        help='dense log-likelihood reward weight (training-time credit assignment)')
    parser.add_argument('--w-f1', type=float, default=1.0)
    parser.add_argument('--fold', type=int, default=0)
    parser.add_argument('--train-envs', type=int, default=200)
    parser.add_argument('--backbone-epochs', type=int, default=args.epochs)
    parser.add_argument('--mask-ft-epochs', type=int, default=5)
    parser.add_argument('--w-inf', type=float, default=0.0,
                        help='shaping: 观测到感染节点的训练期奖励')
    parser.add_argument('--w-src', type=float, default=0.0,
                        help='shaping: 观测到真源的训练期奖励')
    parser.add_argument('--imitate', type=int, default=0,
                        help='行为克隆预热 episodes (0=关闭)')
    parser.add_argument('--seeds', type=int, default=1,
                        help='RL 多种子重复次数, 报告 mean±std')
    parser.add_argument('--seed-base', type=int, default=1000)
    parser.add_argument('--n-envs', type=int, default=16,
                        help='向量化 rollout 的并行环境数 (Jazz 可 32, FB 建议 8)')
    parser.add_argument('--mode', default='rl', choices=['rl', 'curve'],
                        help='curve = F1-vs-预算曲线评估 (witness 选择器, 不训练 RL)')
    parser.add_argument('--budgets', default='5,10,15,20,30',
                        help='curve 模式的预算列表 (逗号分隔)')
    parser.add_argument('--ft-lo', type=float, default=None,
                        help='curve 宽观测率微调下界 (默认 0.5*min(k)/N)')
    parser.add_argument('--ft-hi', type=float, default=None,
                        help='curve 宽观测率微调上界 (默认 1.5*max(k)/N)')
    parser.add_argument('--ic-p', type=float, default=None,
                        help='IC 传播概率 (默认按数据集内建值)')
    parser.add_argument('--wit-l', type=int, default=16,
                        help='witness 竞争假设数 top-L')
    parser.add_argument('--wit-r', type=int, default=16,
                        help='witness ig_mc 每个假设的并行模拟数')
    parser.add_argument('--t-sim', type=int, default=8,
                        help='witness ig_mc 的模拟步数 (早感染时间分辨率)')
    cfg = parser.parse_args()

    apply_dataset_overrides(cfg)
    if cfg.mode == 'curve':
        run_curve(cfg)
        return
    if cfg.budget is None:
        cfg.budget = args.source_num
    ckpt = './data/backbone_rl_%s.pth' % cfg.dataset
    ckpt_masked = './data/backbone_rl_%s_b%d_masked.pth' % (cfg.dataset, cfg.budget)
    selector_path = './data/keynode_selector_%s_b%d.pth' % (cfg.dataset, cfg.budget)
    result_path = './data/rl_results_%s_b%d.json' % (cfg.dataset, cfg.budget)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print('== 加载数据 %s (N=%d, 源=%d) =='
          % (args.dataset, args.network_verNum, args.source_num), flush=True)
    data = load_data('./data/%s/' % args.dataset, args.seed, args.folds)
    for t in range(args.pick_T_num):
        data['features_T%d' % t] = np.concatenate(
            (data['adj_features_T%d' % t],
             data['features_T%d' % t][:, :, range(1, 3)]), axis=2).astype(np.float32)

    train_set = FoldDataset(data, cfg.fold, 'train')
    test_set = FoldDataset(data, cfg.fold, 'test')
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              collate_fn=collate_batch)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False,
                             collate_fn=collate_batch)
    print('train %d / test %d' % (len(train_set), len(test_set)), flush=True)

    ADG = temporal_adj()
    models = build_backbone()
    obs_ratio = cfg.budget / float(args.network_verNum)
    if os.path.exists(ckpt_masked) and not cfg.retrain:
        load_backbone(models, ckpt_masked)
        print('== 加载已有掩码微调 ckpt %s ==' % ckpt_masked, flush=True)
    else:
        if os.path.exists(ckpt) and not cfg.retrain:
            load_backbone(models, ckpt)
            print('== 加载已有主干 ckpt %s ==' % ckpt, flush=True)
        else:
            print('== Stage 1: 训练溯源主干 ==', flush=True)
            t0 = time.time()
            train_backbone(models, train_loader, cfg.backbone_epochs, ADG)
            save_backbone(models, ckpt)
            print('主干训练耗时 %.1fs, 已保存 %s' % (time.time() - t0, ckpt), flush=True)
        print('== Stage 1.5: 掩码微调 (观测比例 ~ %.3f) ==' % obs_ratio, flush=True)
        t0 = time.time()
        finetune_backbone_masked(models, train_loader, cfg.mask_ft_epochs, ADG,
                                 obs_ratio)
        save_backbone(models, ckpt_masked)
        print('掩码微调耗时 %.1fs, 已保存 %s' % (time.time() - t0, ckpt_masked),
              flush=True)

    for g in models[0]:
        g.eval()
    models[1].eval()
    models[2].eval()
    for p in [p for g in models[0] for p in g.parameters()] \
            + list(models[1].parameters()) + list(models[2].parameters()):
        p.requires_grad_(False)

    diag_masked_eval(models, test_loader, ADG, obs_ratio)
    full_f1 = eval_backbone(models, test_loader, ADG)
    print('== 主干(全节点观测) test-F1 = %.4f ==' % full_f1, flush=True)

    print('== 预计算 oracle 后验 (仅评估参考, 不参与训练/剪枝/状态) ==', flush=True)
    oracle_test = precompute_oracle_probs(models, test_set, ADG)

    train_factories, _ = make_env_factories(models, train_set, ADG, cfg)
    test_factories, _ = make_env_factories(models, test_set, ADG, cfg)
    rl_train_envs = train_factories[:cfg.train_envs]

    print('== 基线评估 (与种子无关, 只算一次) ==', flush=True)
    results = evaluate_baselines(test_factories, oracle_test)
    print(json.dumps(results, indent=2, ensure_ascii=False), flush=True)

    rl_means, rl_stds, rl_secs = [], [], 0.0
    for s in range(cfg.seeds):
        sd = cfg.seed_base + s
        torch.manual_seed(sd)
        print('== Stage 2 [seed %d]: RL 选择器 (episodes=%d, budget=%d, cand_m=%d, '
              'beta=%.2f, w_inf=%.3f, w_src=%.3f, imitate=%d) =='
              % (sd, cfg.episodes, cfg.budget, cfg.cand_m, cfg.beta,
                 cfg.w_inf, cfg.w_src, cfg.imitate), flush=True)
        agent = DQNAgent(KeyNodeEnv.FEAT_DIM, hidden=64, lr=1e-3, gamma=0.95,
                         device=args.device)
        t0 = time.time()
        if cfg.imitate > 0:
            imitate_warmup(agent, rl_train_envs, episodes=cfg.imitate, seed=sd)
        train_agent(agent, rl_train_envs, episodes=cfg.episodes,
                    eps_decay=max(50.0, cfg.episodes / 2.0), seed=sd,
                    n_envs=cfg.n_envs)
        spath = selector_path if cfg.seeds == 1 \
            else selector_path.replace('.pth', '_s%d.pth' % sd)
        torch.save(agent.online.state_dict(), spath)
        rl_secs += time.time() - t0
        scores = evaluate_rl(agent, test_factories, n_envs=cfg.n_envs)
        rl_means.append(float(np.mean(scores)))
        rl_stds.append(float(np.std(scores)))
        print('[seed %d] RL test-F1 = %.4f (±%.4f), 已保存 %s'
              % (sd, rl_means[-1], rl_stds[-1], spath), flush=True)

    results['rl_per_seed'] = rl_means
    results['rl_mean'] = float(np.mean(rl_means))
    results['rl_std'] = float(np.std(rl_means))
    results['backbone_full_f1'] = full_f1
    results['rl_train_seconds'] = rl_secs
    best_base = max(results[k] for k in
                    ['greedy_adaptive', 'degree_topk', 'kshell_topk', 'random'])
    results['rl_margin_vs_best_baseline'] = results['rl_mean'] - best_base
    print('== 测试集评估 (预算 k=%d / N=%d, 观测成本 %.1f%%, seeds=%d) =='
          % (cfg.budget, args.network_verNum,
             100.0 * cfg.budget / args.network_verNum, cfg.seeds), flush=True)
    print(json.dumps(results, indent=2, ensure_ascii=False), flush=True)
    with open(result_path, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print('结果已写入 %s' % result_path, flush=True)


if __name__ == '__main__':
    main()