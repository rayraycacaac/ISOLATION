import numpy as np
import torch.nn as nn
import torch
import args
import random as rand
import heapq

# NN layers and models
import math
import torch
import torch.nn.functional as F

from torch.nn.parameter import Parameter
from torch.nn.modules.module import Module

class Prop_esNet(Module):
    def __init__(self, adj):
        super(Prop_esNet, self).__init__()
        self.adj_cpu = adj
        self.adj = torch.tensor(adj).to(args.device)

        self.weight = Parameter(torch.FloatTensor(adj.shape[0], adj.shape[1]))
        self.reset_parameters()

    def prob_map(self, snap_pred, snapshot):
        snapshot_seed = snapshot[range(snapshot.shape[0] - snap_pred.shape[0], snapshot.shape[0]), :]
        snapshot_seed = snapshot_seed - snapshot[range(snapshot.shape[0] - snap_pred.shape[0] - 1, snapshot.shape[0] - 1), :] # 3 * V
        act_num = torch.sum(torch.from_numpy(snapshot_seed).float().to(args.device), dim=1)
        assert len(act_num) == snap_pred.shape[0], 'error'

        for i in range(len(act_num)):
            tmp = zip(range(len(snap_pred[i].tolist())), snap_pred[i].tolist())
            largeN = heapq.nlargest(int(act_num[i]), tmp, key=lambda x: x[1])
            for YZ in largeN:
                snap_pred[i][YZ[0]] = 1
            snap_pred[i][torch.where(snap_pred[i] != 1)] = 0
            assert sum(snap_pred[i]) % 1 <= 0.001, 'error'
        return snap_pred


    def reset_parameters(self):
        for row in range(self.adj.shape[0]):
            for col in range(self.adj.shape[0]):
                if self.adj[row][col] < 0.5:
                    self.weight.data[row][col] = 0
                else:
                    self.weight.data[row][col] = rand.choice([0.03, 0.05, 0.07, 0.1, 0.12])


    def forward(self, snapshot_vec_series, time_pick):

        assert len(snapshot_vec_series.shape) == 2, 'error'
        assert snapshot_vec_series.shape[0] == args.pick_T_num == len(time_pick), 'error'
        assert snapshot_vec_series.shape[1] == args.network_verNum, 'error'

        snapshot_vec_series = torch.from_numpy(snapshot_vec_series).float().to(args.device)
        snap_next_pred = torch.zeros(args.pick_T_num-2, args.network_verNum, dtype=float).to(args.device)
        for T_index in range(1, args.pick_T_num-1):
            row_vec = snapshot_vec_series[T_index] - snapshot_vec_series[T_index-1]
            assert torch.sum(snapshot_vec_series[T_index]) == torch.sum(snapshot_vec_series[T_index-1]) \
                   + torch.sum(row_vec), 'error'

            for time in range(time_pick[T_index+1]-time_pick[T_index]):

                row_vec = row_vec.view((1, -1)).expand(self.weight.shape)
                row_vec_temp = row_vec.detach().cpu().numpy()
                P2 = self.weight.T * row_vec

                P3 = torch.ones(self.weight.shape).to(args.device) - P2
                P3_temp = P3.detach().cpu().numpy()
                neg_mul = torch.prod(P3, dim=1)
                neg_mul_temp = neg_mul.detach().cpu().numpy()
                row_vec = torch.ones((args.network_verNum,)).to(args.device) - neg_mul

            snap_next_pred[T_index - 1] = row_vec

        return snap_next_pred

    def loss(self, snap_pred, snapshot):
        snapshot_seed = snapshot[range(snapshot.shape[0] - snap_pred.shape[0], snapshot.shape[0]), :]
        snapshot_seed = snapshot_seed - snapshot[range(snapshot.shape[0] - snap_pred.shape[0] - 1, snapshot.shape[0] - 1), :]
        assert snapshot_seed.shape[0] == snap_pred.shape[0], 'error'
        assert snapshot_seed.shape[1] == snap_pred.shape[1], 'error'
        return F.mse_loss(snap_pred, torch.from_numpy(snapshot_seed).float().to(args.device))


    def parameters_correction(self):
        for row in range(self.adj_cpu.shape[0]):
            for col in range(self.adj_cpu.shape[0]):
                if self.adj_cpu[row][col] < 0.5:
                    self.weight.data[row][col] = 0
                else:
                    if self.weight.data[row][col] < 0:
                        # self.weight.data[row][col] = Parameter(torch.tensor(0.01)) # 0
                        self.weight.data[row][col] = Parameter( abs(self.weight.data[row][col]) )
                        # self.weight.data[row][col] = Parameter(torch.tensor(0.01))


class GraphConv(Module):

    def __init__(self, in_features, out_features, bias=True, scale_identity=False, dropout=0, activation=None,
                 Dice_M2=None):
        super(GraphConv, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = Parameter(torch.FloatTensor(in_features, out_features))
        if bias:
            self.bias = Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()
        self.dropout = dropout
        self.activation = activation
        self.Dice_M2 = Dice_M2
        self.scale_identity=scale_identity

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def Dice_similar(self, A):
        # S = torch.zeros(A.shape[0], A.shape[0])
        # for row in range(A.shape[0]):
        #     for col in range(A.shape[0]):
        #         if row == col:
        #             S[row][col] = 1
        #         if row < col:
        #             s_i_j = 1-distance.dice(A[row].to('cpu'), A[col].to('cpu'))
        #             S[row][col] = s_i_j
        #             S[col][row] = s_i_j
        return self.Dice_M2

    def forward_batched(self, x, A):
        """x: (B, C_in)；A: (B, N, N) 每样本一张子图邻接。返回 (B, C_out)。"""
        W = self.weight.tile(x.shape[0], 1, 1)
        support = torch.bmm(x, W)
        I = torch.eye(A.shape[-1], device=A.device).unsqueeze(0)
        At = A + I
        d = At.sum(-1).clamp_min(1e-6).pow(-0.5)
        L = torch.diag_embed(d) @ At @ torch.diag_embed(d)
        out = torch.bmm(L, support)
        if self.bias is not None:
            out = out + self.bias
        if self.activation is not None:
            out = self.activation(out)
        if self.dropout > 0.01:
            out = F.dropout(out, self.dropout, training=self.training)
        return out

    def laplacian_matrix(self, A):
        D = torch.diag(A.sum(1))
        D_hat = D ** (-0.5)
        D_hat[torch.isinf(D_hat)] = 0

        I = torch.eye(A.shape[0]).to(args.device)
        if self.scale_identity is True:
            S = self.Dice_similar(A).to(args.device)
            return D_hat @ (A + I + S) @ D_hat
        else:
            return D_hat @ (A + I) @ D_hat

    def forward(self, myCollection):  # # Batch * N * Feas/input,  N * N
        input_onestamp, adj = myCollection[0], myCollection[1]
        assert len(input_onestamp.shape) == 3, 'error'

        support = torch.bmm(input_onestamp,
                            self.weight.tile(input_onestamp.shape[0], 1, 1))  # input * output => Batch * input * output

        L = self.laplacian_matrix(adj).to(args.device)
        output = torch.bmm(L.tile(input_onestamp.shape[0], 1, 1), support)
        if self.bias is not None:
            output = output + self.bias
        if self.activation is not None:
            output = self.activation(output)
        if self.dropout > 0.01:
            return (F.dropout(output, self.dropout, training=self.training), myCollection[1])
        else:
            return (output, myCollection[1])

    def __repr__(self):
        return self.__class__.__name__ + ' (' \
               + str(self.in_features) + ' -> ' \
               + str(self.out_features) + ')'


class NodeShortTermMemory(Module):
    """短时记忆（episode 轨迹）。

    沿时间轴为每个节点维护一个隐状态 m_t（GRUCell），相当于把"截至当前时刻的传播轨迹"
    压缩成一个向量；再用逐节点门控 g 决定这段记忆有多少进入编码器。
    输出形状 (B, T, N, d_mem)，拼到 GRU 输入里（GRU 输入维 = 9 + d_mem）。
    """

    def __init__(self, in_dim, d_mem=8):
        super(NodeShortTermMemory, self).__init__()
        self.in_dim = in_dim
        self.d_mem = d_mem
        self.cell = nn.GRUCell(in_dim + d_mem, d_mem)
        self.gate = nn.Sequential(nn.Linear(in_dim + d_mem, 1), nn.Sigmoid())
        self.norm = nn.LayerNorm(d_mem)

    def forward(self, x):                      # x: (B, T, N, C)
        B, T, N, C = x.shape
        m = torch.zeros(B * N, self.d_mem, device=x.device, dtype=x.dtype)
        traj = []
        for t in range(T):
            h = x[:, t].reshape(B * N, C)
            m = self.cell(torch.cat([h, m], dim=1), m)   # 轨迹累积：m_t = f(m_{t-1}, x_t)
            traj.append(m)
        M = torch.stack(traj, dim=1).reshape(B, T, N, self.d_mem)
        M = self.norm(M)
        g = self.gate(torch.cat([x, M], dim=3))          # 逐节点门控，冷启动节点可自动降权
        return g * M


class AgentConsensus(Module):
    """智能体通信 + 马尔科夫平衡，输出 1 维。

    每个节点一个智能体；两个相邻智能体互相评价"这条信息该不该传"，
    得到转移权重 W_ij；按 b <- (1-alpha) b0 + alpha * sum_j W_ij b_j 迭代 n_rounds 轮。

    平衡点：b* = (1-alpha)(I - alpha W)^{-1} b0（个性化 PageRank）。
    注意 alpha < 1 是必须的：alpha=1 且完全收敛时所有智能体趋同，逐节点信息会消失。
    """

    def __init__(self, in_dim, d_state=8, n_rounds=3, alpha=0.5):
        super(AgentConsensus, self).__init__()
        self.d_state = d_state
        self.n_rounds = n_rounds
        self.alpha = alpha
        self.init = nn.Sequential(nn.Linear(in_dim, d_state), nn.ReLU(),
                                  nn.Linear(d_state, d_state))
        self.att = nn.Sequential(nn.Linear(2 * in_dim, d_state), nn.LeakyReLU(0.2),
                                 nn.Linear(d_state, 1))
        self.out = nn.Linear(d_state, 1)

    def forward(self, x, edge_index, n_nodes):
        """x: (B, T, N, C)；edge_index: (2, E)；返回 (B, T, N, 1)。"""
        B, T, N, C = x.shape
        src, dst = edge_index[0], edge_index[1]
        E = src.numel()
        if E == 0:
            return self.out(self.init(x))
        b0 = self.init(x)                       # 每个智能体的初始信念
        b = b0
        src_e = src.view(1, 1, E).expand(B, T, E)
        dst_e = dst.view(1, 1, E).expand(B, T, E)
        for _ in range(self.n_rounds):
            pair = torch.cat([x[:, :, src], x[:, :, dst]], dim=-1)     # (B,T,E,2C)
            score = self.att(pair).squeeze(-1)                          # (B,T,E)
            # 每个源节点对出边的 softmax —— 即"该不该传给谁"
            neg = torch.full((B, T, N), -1e9, device=x.device, dtype=score.dtype)
            mx = neg.scatter_reduce(2, src_e, score, reduce='amax', include_self=True)
            w = torch.exp(score - mx.gather(2, src_e))
            den = torch.zeros(B, T, N, device=x.device, dtype=score.dtype).scatter_add_(2, src_e, w)
            w = w / (den.gather(2, src_e) + 1e-9)
            idx = src_e.unsqueeze(-1).expand(-1, -1, -1, self.d_state)
            msg = torch.zeros(B, T, N, self.d_state, device=x.device, dtype=b.dtype).scatter_add_(
                2, idx, w.unsqueeze(-1) * b[:, :, dst])
            b = (1.0 - self.alpha) * b0 + self.alpha * msg
        return self.out(b)


class LongTermMemory(Module):
    """跨 episode 的节点角色表（长期记忆）。

    存：stats[N, S]  每个节点的历史统计（源频率 / 平均首次感染时刻 / 末时刻感染率）
        count[N]     参与统计的 episode 数（置信度，冷启动为 0）
    读：stats+log(count) -> MLP -> d 维角色向量，用节点当前表示做逐节点门控后残差注入
    写：训练时按 batch 做**累计平均**（无梯度），测试时完全不更新（防泄漏）

    与短时记忆的区别：短时记忆是"这一个样本内部 5 个时刻的轨迹"，随机初始化、样本级；
    长期记忆是"跨样本、按节点 id 索引"的统计表，随训练推进而累积。
    """

    def __init__(self, n_nodes, in_dim, d_mem=8, n_stats=3, gate_bias=-2.0):
        super(LongTermMemory, self).__init__()
        self.n_nodes = n_nodes
        self.in_dim = in_dim
        self.d_mem = d_mem
        # 注册成 buffer：会跟着 .to(device) 走，但不参与梯度
        self.register_buffer('stats', torch.zeros(n_nodes, n_stats))
        self.register_buffer('count', torch.zeros(n_nodes))
        self.proj = nn.Sequential(nn.Linear(n_stats + 1, d_mem), nn.ReLU(), nn.Linear(d_mem, d_mem))
        self.gate = nn.Sequential(nn.Linear(in_dim + d_mem, 1), nn.Sigmoid())
        self.out = nn.Linear(d_mem, in_dim)          # 投回节点表示维度，做残差相加
        nn.init.constant_(self.gate[0].bias, gate_bias)
        self.updates = 0

    def summary(self):
        """(N, d_mem) 角色向量，供读出。"""
        stats = self.stats
        if getattr(self, 'slots', 'all') == 'src':
            # 消融：只用"源频率"槽（uniform 下应为常数，persistent 下才有信息）
            stats = torch.cat([stats[:, :1], torch.zeros_like(stats[:, 1:])], dim=1)
        conf = torch.log1p(self.count).unsqueeze(1)
        h = self.proj(torch.cat([stats, conf], dim=1))
        if getattr(self, 'shuffle', False):
            # 消融：把"节点↔档案"的对应关系打乱。若指标不降，说明增益与节点级记忆无关。
            idx = getattr(self, '_perm', None)
            if idx is None or idx.numel() != h.shape[0]:
                g = torch.Generator(device='cpu').manual_seed(1234)
                self._perm = torch.randperm(h.shape[0], generator=g).to(h.device)
                idx = self._perm
            h = h[idx]
        return h

    def forward(self, node_repr):
        """node_repr: (B, T, N, C) -> (B, 1, N, C)，沿 T 广播的残差。"""
        B, T, N, C = node_repr.shape
        h = node_repr.mean(dim=1)                                  # (B,N,C) 当前表示
        lt = self.summary()                                        # (N,d)
        g = self.gate(torch.cat([h, lt.unsqueeze(0).expand(B, -1, -1)], dim=-1))
        return self.out(g * lt.unsqueeze(0)).unsqueeze(1)          # (B,1,N,C)

    @torch.no_grad()
    def update(self, snapshots, label_hot):
        """用当前 batch 的 episode 更新角色表（累计平均）。

        snapshots: (B, T, N) 0/1 快照；label_hot: (B, N) 0/1 源标签。
        """
        B, T, N = snapshots.shape
        dev = self.stats.device
        snap = snapshots.to(dev).float()
        lab = label_hot.to(dev).float()

        t_first = torch.full((B, N), float(T), device=dev)
        for t in range(T - 1, -1, -1):
            mask = snap[:, t] > 0
            t_first[mask] = float(t)

        batch_stats = torch.stack([
            lab.mean(dim=0),                    # 槽0：成为源的经验频率
            t_first.mean(dim=0) / T,            # 槽1：平均首次感染时刻（归一化）
            snap[:, T - 1].mean(dim=0),         # 槽2：末时刻的感染率
        ], dim=1)                               # (N,3)

        c = self.count.unsqueeze(1)
        self.stats.copy_((self.stats * c + batch_stats) / (c + 1.0))   # 累计平均
        self.count.add_(1.0)
        self.updates += 1

    def reset(self):
        self.stats.zero_()
        self.count.zero_()
        self.updates = 0


class TemporalTransformer(nn.Module):
    """把 GRU + GAT 换成"逐节点时序 Transformer"。

    (B,T,N,C) -> 线性投影到 d_model + 可学习时间位置编码
              -> TransformerEncoder（在 T 维做自注意力）
              -> 对 T 做 mean-pool -> 线性分类头 -> (B,N,2)

    与原 GAT 的关键差别：GAT 的 forward 里 `out_[:, 0, :]` 只取了 t=0 一个槽位，
    这里对 5 个时刻做池化，理论上能吃到完整的时序信息。
    """

    def __init__(self, in_dim, d_model=32, nhead=4, layers=2, nclass=2, dropout=0.1, t_max=5):
        super(TemporalTransformer, self).__init__()
        self.proj = nn.Linear(in_dim, d_model)
        self.pos = nn.Parameter(torch.zeros(1, t_max, 1, d_model))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=2 * d_model,
                                           dropout=dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.norm = nn.LayerNorm(d_model)
        self.cls = nn.Linear(d_model, nclass)

    def forward(self, x):                      # x: (B, T, N, C)
        B, T, N, C = x.shape
        h = self.proj(x) + self.pos[:, :T]     # (B,T,N,d)
        h = h.permute(0, 2, 1, 3).reshape(B * N, T, -1)   # 每个节点一条长度 T 的序列
        h = self.enc(h)
        h = self.norm(h.mean(dim=1))           # 时序池化
        logits = self.cls(h)
        # 原 GAT 输出的是 softmax 概率，weight_loss 直接对它取 log；这里必须对齐，否则 log(负数)
        return torch.nn.functional.softmax(logits, dim=-1).reshape(B, N, -1)   # (B,N,2)


class GCN(nn.Module):

    def __init__(self,
                 in_features,
                 out_features,
                 filters=[64, 64, 64],
                 n_hidden=0,
                 dropout=0.2,
                 behavior_identity=False,
                 FC=True,
                 Dice_M1=None):
        super(GCN, self).__init__()

        # Graph convolution layers
        self.gconv = nn.Sequential(*([GraphConv(in_features=in_features if layer == 0 else filters[layer - 1],
                                                out_features=f,
                                                activation=nn.ReLU(inplace=True),
                                                scale_identity=behavior_identity,
                                                dropout=0.1 if layer != len(filters) - 1 else 0,
                                                Dice_M2=Dice_M1) for layer, f in enumerate(filters)]))

        self.FC = FC
        if FC is True:

            fc = []
            if dropout > 0:
                fc.append(nn.Dropout(p=dropout))
            if n_hidden > 0:
                fc.append(nn.Linear(filters[-1], n_hidden))
                fc.append(nn.ReLU(inplace=True))
                if dropout > 0:
                    fc.append(nn.Dropout(p=dropout))
                n_last = n_hidden
            else:
                n_last = filters[-1]
            fc.append(nn.Linear(n_last, out_features))
            self.fc = nn.Sequential(*fc)

    def forward(self, data, T_index, adj=None):
        if self.FC is True:
            data_features = data[3][:, :, :, range(0, 2)]  # Batch * T * N * Feas
            deta_features_onestamp = data_features[:, T_index, :, :]  # Batch * N * Feas
        else:
            deta_features_onestamp = torch.eye(args.network_verNum, args.network_verNum).tile(data[3].shape[0], 1, 1).to(args.device)  # Batch * N * N

        if adj is not None and adj.dim() == 3:
            # 子图模式：每样本一张 (N,N) 子图邻接
            x = self.gconv[0].forward_batched(deta_features_onestamp, adj)
        else:
            data_adj = data[0] if adj is None else adj
            if len(data_adj.shape) == 3 and adj is None:
                data_adj = data_adj[0]  # N * N
            x = self.gconv((deta_features_onestamp, data_adj))[0]
        if self.FC is True:
            return self.fc(x)
        return x

    # @staticmethod
    def loss(self, pred, label_sourceNum, label_hot=None, prob_pred=None, γ=None, GCN_models=None, RU_model=None):
        B = pred.shape[0]
        V = pred.shape[2]
        k = label_sourceNum.shape[1]
        w_I = k / V
        w_S = 1 - k / V
        if bool(torch.all(label_sourceNum[:, 1:] >= label_sourceNum[:, :-1])):
            # 快速路径：源编号升序时，range(begin, source) 的区间恰好铺满 [0, 最大源编号)
            # 且不含源自身，因此整批可以向量化（原来每批 8*404 次标量运算 -> 3 次张量运算）
            mask = torch.zeros(B, V, device=pred.device)
            mask.scatter_(1, label_sourceNum.long(), 1.0)
            idx = torch.arange(V, device=pred.device).unsqueeze(0)
            prefix = (idx < torch.max(label_sourceNum, 1)[0].unsqueeze(1)).float()
            neg = prefix * (1 - mask)
            pS, pI = pred[:, 0, :], pred[:, 1, :]
            loss_total = ((((1 - pS) + pI) * neg).sum(1) * w_I +
                          ((pS + (1 - pI)) * mask).sum(1) * w_S).sum()
        else:
            loss_total = torch.tensor([0.], ).to(args.device)
            for i in range(B):
                pred_S_one_B = pred[i, 0, :]  # V
                pred_I_one_B = pred[i, 1, :]  # V
                labels_one_B = label_sourceNum[i, :]  # source_num

                begin = 0
                for source_index in labels_one_B:
                    source_index = int(source_index)
                    if source_index > begin:
                        loss_total = loss_total + ((1 - pred_S_one_B[begin:source_index]) + (pred_I_one_B[begin:source_index])).sum() * w_I

                    loss_total = loss_total + ((pred_S_one_B[source_index]) + (1 - pred_I_one_B[source_index])) * w_S
                    begin = source_index
        assert len(prob_pred.squeeze(-1).shape) == len(label_hot.shape), 'error'
        assert prob_pred.squeeze(-1).shape[0] == label_hot.shape[0], 'error'
        assert prob_pred.squeeze(-1).shape[1] == label_hot.shape[1], 'error'

        cross = F.cross_entropy(pred, label_hot)
        mse = F.mse_loss(prob_pred.squeeze(-1), label_hot.float())
        loss_one_batch = loss_total / B

        loss_total = loss_total / B + args.network_verNum * (F.cross_entropy(pred, label_hot) + F.mse_loss(prob_pred.squeeze(-1), label_hot.float()))
        return loss_total


    # @staticmethod
    def weight_loss(self, pred, label_sourceNum, label_hot=None, prob_pred=None):
        B = pred.shape[0]
        loss_total = torch.tensor([0.], ).to(args.device)
        weight_I = 1-(label_sourceNum.shape[1] / pred.shape[2])
        weight_S = label_sourceNum.shape[1] / pred.shape[2]
        for i in range(B):
            pred_S_one_B = pred[i, 0, :]  # V
            pred_I_one_B = pred[i, 1, :]  # V
            labels_one_B = label_sourceNum[i, :]  # source_num

            # 原来是 Python 内置 sum()（对 4039 维张量逐个元素累加，每批约 12 万次标量运算），
            # 改成张量求和，数值等价、快约 1000 倍
            # clamp 防 pred 下溢到 0 时 log(0)=-inf 把 loss 打成 nan（GAT softmax 理论上恒正，但 fp32 会下溢）
            loss_total = loss_total - (weight_I * (label_hot[i] * torch.log(pred_I_one_B.clamp_min(1e-12))).sum() +\
                                        weight_S * ((1-label_hot[i]) * torch.log(pred_S_one_B.clamp_min(1e-12))).sum()) / (pred.shape[2])


        loss_total2 = torch.tensor([0.], ).to(args.device)
        for i in range(B):
            minus = prob_pred.squeeze(-1)[i]-label_hot[i]
            minus_I = minus * label_hot[i]
            minus_S = minus * (1 - label_hot[i])
            loss_total2 = loss_total2 + (minus_I * minus_I).sum() * weight_I + (minus_S * minus_S).sum() * weight_S
        loss_total2 = loss_total2/args.network_verNum



        loss_total = (loss_total + 2 * loss_total2)/B
        return loss_total



def gru_forward( input, initial_states, w_ih, w_hh,b_ih, b_hh ):
    prev_h = initial_states
    bs, T,i_size = input.shape
    h_size =w_ih.shape[0] //3

    batch_w_ih = w_ih.unsqueeze( 0 ).tile(bs, 1, 1)
    batch_w_hh = w_hh.unsqueeze(0).tile(bs, 1, 1)
    output = torch.zeros(bs, T, h_size)
    for t in range(T):
        x = input[ :, t, :]
        w_times_x = torch . bmm ( batch_w_ih,x.unsqueeze(-1))
        w_times_x = w_times_x.squeeze(-1)
        w_times_h_prev = torch. bmm ( batch_w_hh, prev_h.unsqueeze(-1))
        w_times_h_prev = w_times_h_prev.squeeze(-1)
        r_t = torch.sigmoid(w_times_x[:, :h_size]+w_times_h_prev[:,:h_size]+b_ih[ :h_size]+b_hh[ :h_size])
        z_t = torch.sigmoid(w_times_x[ :, h_size:2*h_size]+w_times_h_prev[:, h_size:2*h_size]+\
                            b_ih[h_size:2*h_size]+b_hh[h_size:2*h_size])
        n_t = torch.tanh(w_times_x[ :,2*h_size:3*h_size]+b_ih[2*h_size:3*h_size]+\
                         r_t*(w_times_h_prev[ :, 2*h_size:3*h_size]+b_hh[2*h_size:3*h_size]))
        prev_h = (1 - z_t)*n_t + z_t*prev_h
        output[ :, t,:]= prev_h
    return output, prev_h


class GAT(nn.Module):
    def __init__(self, nfeat, nhid, nclass, dropout, alpha, nheads):
        """Dense version of GAT."""
        super(GAT, self).__init__()
        self.dropout = dropout
        self.nhid = nhid
        self.nclass = nclass

        if nhid > 0:

            self.attentions = [GraphAttentionLayer(nfeat, nhid, dropout=dropout, alpha=alpha, concat=True) for _ in range(nheads)]
            for i, attention in enumerate(self.attentions):
                self.add_module('attention_{}'.format(i), attention)


            self.out_att = GraphAttentionLayer(nhid * nheads, nclass, dropout=dropout, alpha=alpha, concat=False)
        else:
            self.attentions = [GraphAttentionLayer(nfeat, nclass, dropout=dropout, alpha=alpha, concat=False) for _ in range(nheads)]
            for i, attention in enumerate(self.attentions):
                self.add_module('attention_{}'.format(i), attention)

    def forward(self, x, adj):
        x = F.dropout(x, self.dropout, training=self.training)
        if self.nhid > 0:

            x = torch.cat([att(x, adj) for att in self.attentions], dim=1)
            x = F.dropout(x, self.dropout, training=self.training)
            x = F.elu(self.out_att(x, adj))
            return F.log_softmax(x, dim=1)
        else:

            # 节点数按输入决定（子图模式下每个批的子图大小不同）
            n_nodes = x.shape[1]
            out_ = torch.zeros(n_nodes, args.pick_T_num, self.nclass).to(x.device)
            for att in self.attentions:
                out_ = out_ + F.elu(att(x, adj))
            out_ = out_/len(self.attentions)
            out_ = F.dropout(out_, self.dropout, training=self.training)
            return F.softmax(out_[:, 0, :], dim=1)



class GraphAttentionLayer(nn.Module):
    def __init__(self, in_features, out_features, dropout, alpha, concat=True):
        super(GraphAttentionLayer, self).__init__()
        self.dropout = dropout
        self.in_features = in_features
        self.out_features = out_features
        self.alpha = alpha
        self.concat = concat

        # self.W = Parameter(torch.empty(size=(in_features, out_features))).to(args.device)
        # nn.init.xavier_uniform_(self.W.data, gain=1.414)
        # self.a = Parameter(torch.empty(size=(2*out_features, 1))).to(args.device)
        # nn.init.xavier_uniform_(self.a.data, gain=1.414)
        self.W = Parameter(torch.FloatTensor(in_features, out_features))
        self.a = Parameter(torch.FloatTensor(2 * out_features, 1))
        self.reset_parameters()

        self.leakyrelu = nn.LeakyReLU(self.alpha)


    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.W.size(1))
        self.W.data.uniform_(-stdv, stdv)
        if self.a is not None:
            self.a.data.uniform_(-stdv, stdv)


    def forward(self, h, adj, using_loop =False):
        h_p = torch.transpose(h, 0, 1)
        Wh = torch.matmul(h_p, self.W) # h.shape: (node, GRU_unit, in_features), Wh.shape: (node, GRU_unit, out_features)
        alpha_ = torch.zeros(Wh.shape[0], Wh.shape[1], Wh.shape[1]).to(Wh.device)
        if using_loop is True:
            for node_idx in range(Wh.shape[0]):
                Wh_single = Wh[node_idx]
                alpha_[node_idx, 0, 0] = torch.cat((Wh_single[0], Wh_single[0])) @ self.a
                alpha_[node_idx, 0, 1] = torch.cat((Wh_single[0], Wh_single[1])) @ self.a

                alpha_[node_idx, 1, 0] = torch.cat((Wh_single[1], Wh_single[0])) @ self.a
                alpha_[node_idx, 1, 1] = torch.cat((Wh_single[1], Wh_single[1])) @ self.a
                alpha_[node_idx, 1, 2] = torch.cat((Wh_single[1], Wh_single[2])) @ self.a

                alpha_[node_idx, 2, 1] = torch.cat((Wh_single[2], Wh_single[1])) @ self.a
                alpha_[node_idx, 2, 2] = torch.cat((Wh_single[2], Wh_single[2])) @ self.a
                alpha_[node_idx, 2, 3] = torch.cat((Wh_single[2], Wh_single[3])) @ self.a

                alpha_[node_idx, 3, 2] = torch.cat((Wh_single[3], Wh_single[2])) @ self.a
                alpha_[node_idx, 3, 3] = torch.cat((Wh_single[3], Wh_single[3])) @ self.a
                alpha_[node_idx, 3, 4] = torch.cat((Wh_single[3], Wh_single[4])) @ self.a

                alpha_[node_idx, 4, 3] = torch.cat((Wh_single[4], Wh_single[3])) @ self.a
                alpha_[node_idx, 4, 4] = torch.cat((Wh_single[4], Wh_single[4])) @ self.a
        else:
            qq = torch.cat((Wh[:, 0, :], Wh[:, 0, :]), dim=1)
            qqq = qq @ self.a
            alpha_[:, 0, 0] = (torch.cat((Wh[:, 0, :], Wh[:, 0, :]), dim=1) @ self.a).squeeze(1)
            alpha_[:, 0, 1] = (torch.cat((Wh[:, 0, :], Wh[:, 1, :]), dim=1) @ self.a).squeeze(1)

            alpha_[:, 1, 0] = (torch.cat((Wh[:, 1, :], Wh[:, 0, :]), dim=1) @ self.a).squeeze(1)
            alpha_[:, 1, 1] = (torch.cat((Wh[:, 1, :], Wh[:, 1, :]), dim=1) @ self.a).squeeze(1)
            alpha_[:, 1, 2] = (torch.cat((Wh[:, 1, :], Wh[:, 2, :]), dim=1) @ self.a).squeeze(1)

            alpha_[:, 2, 1] = (torch.cat((Wh[:, 2, :], Wh[:, 1, :]), dim=1) @ self.a).squeeze(1)
            alpha_[:, 2, 2] = (torch.cat((Wh[:, 2, :], Wh[:, 2, :]), dim=1) @ self.a).squeeze(1)
            alpha_[:, 2, 3] = (torch.cat((Wh[:, 2, :], Wh[:, 3, :]), dim=1) @ self.a).squeeze(1)

            alpha_[:, 3, 2] = (torch.cat((Wh[:, 3, :], Wh[:, 2, :]), dim=1) @ self.a).squeeze(1)
            alpha_[:, 3, 3] = (torch.cat((Wh[:, 3, :], Wh[:, 3, :]), dim=1) @ self.a).squeeze(1)
            alpha_[:, 3, 4] = (torch.cat((Wh[:, 3, :], Wh[:, 4, :]), dim=1) @ self.a).squeeze(1)

            alpha_[:, 4, 3] = (torch.cat((Wh[:, 4, :], Wh[:, 3, :]), dim=1) @ self.a).squeeze(1)
            alpha_[:, 4, 4] = (torch.cat((Wh[:, 4, :], Wh[:, 4, :]), dim=1) @ self.a).squeeze(1)

        attention = F.softmax(alpha_, dim=2)
        attention = F.dropout(attention, self.dropout, training=self.training).to(args.device)
        h_prime = torch.matmul(attention, Wh)

        if self.concat:
            return F.elu(h_prime)
        else:
            return h_prime

    def forward_highComplex(self, h, adj):
        Wh = torch.mm(h, self.W)
        a_input = self._prepare_attentional_mechanism_input(Wh)
        e = self.leakyrelu(torch.matmul(a_input, self.a).squeeze(2))

        zero_vec = -9e15*torch.ones_like(e)
        attention = torch.where(adj > 0, e, zero_vec)
        attention = F.softmax(attention, dim=1)
        attention = F.dropout(attention, self.dropout, training=self.training)
        h_prime = torch.matmul(attention, Wh)

        if self.concat:
            return F.elu(h_prime)
        else:
            return h_prime

    def _prepare_attentional_mechanism_input(self, Wh):
        N = Wh.size()[0] # number of nodes


        Wh_repeated_in_chunks = Wh.repeat_interleave(N, dim=0)
        Wh_repeated_alternating = Wh.repeat(N, 1)


        all_combinations_matrix = torch.cat([Wh_repeated_in_chunks, Wh_repeated_alternating], dim=1)


        return all_combinations_matrix.view(N, N, 2 * self.out_features)

    def __repr__(self):
        return self.__class__.__name__ + ' (' + str(self.in_features) + ' -> ' + str(self.out_features) + ')'