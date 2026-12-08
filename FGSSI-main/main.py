import math
import os
import sys
import time
import torch
import args as args
import numpy as np
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
import torch.nn as nn
import torch.nn.functional as F
import networkx as nx

from dataReader import DataReader
from dataLodaer import GraphData
from model import GCN
from model import Prop_esNet
from model import GAT
from model import NodeShortTermMemory
from model import LongTermMemory
from model import TemporalTransformer

from scipy.spatial import distance
from torch.utils.data import DataLoader


## 原代码硬编码 cuda:1；此机器只有 1 张卡，改为可用环境变量覆盖（FGSSI_DEVICE=cpu 可跑 CPU）
_device = os.environ.get('FGSSI_DEVICE', 'cuda:0')
if _device.startswith('cuda') and not torch.cuda.is_available():
    _device = 'cpu'
args.device = torch.device(_device)
# 环境变量快速试跑：FGSSI_FOLDS / FGSSI_EPOCHS
args.folds = int(os.environ.get('FGSSI_FOLDS', args.folds))
args.epochs = int(os.environ.get('FGSSI_EPOCHS', args.epochs))
_PROF = os.environ.get('FGSSI_PROFILE') == '1'
# 短时记忆（episode 轨迹）开关：FGSSI_MEMORY=1 打开，FGSSI_MEM_DIM 控制记忆维度
args.use_memory = os.environ.get('FGSSI_MEMORY', '0') == '1'
args.mem_dim = int(os.environ.get('FGSSI_MEM_DIM', 8))
# 长期记忆（跨 episode 节点角色表）：FGSSI_LTM=1 打开
args.use_ltm = os.environ.get('FGSSI_LTM', '0') == '1'
args.ltm_dim = int(os.environ.get('FGSSI_LTM_DIM', 8))
args.data_root = os.environ.get('FGSSI_DATA_ROOT', './data')   # 数据集根目录（源分布实验用）
# 多网络支持：数据集名 / 节点数 / 源数可由环境变量覆盖（配合 tools/make_dataset.py）
args.dataset = os.environ.get('FGSSI_DATASET', args.dataset)
args.network_verNum = int(os.environ.get('FGSSI_NUM_NODES', args.network_verNum))
args.source_num = int(os.environ.get('FGSSI_SOURCE_NUM', args.source_num))
args.Nodes_total_NUM = args.network_verNum * args.graph_num
_NET = str(args.dataset).lower()
# 主干开关：gru = 原 GRU+GAT；tf = TemporalTransformer
args.backbone = os.environ.get('FGSSI_BACKBONE', 'gru').strip().lower()
args.tf_dim = int(os.environ.get('FGSSI_TF_DIM', 32))
args.tf_head = int(os.environ.get('FGSSI_TF_HEAD', 4))
args.tf_layer = int(os.environ.get('FGSSI_TF_LAYER', 2))
print(args.device, 'folds=%d epochs=%d' % (args.folds, args.epochs))

# torch.cuda.set_device(2)
# print()

args.filters = list(map(int, args.filters.split(',')))
args.lr_decay_steps = list(map(int, args.lr_decay_steps.split(',')))
loss_fn = F.cross_entropy

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = True
torch.manual_seed(args.seed)
torch.cuda.manual_seed(args.seed)
torch.cuda.manual_seed_all(args.seed)
rnd_state = np.random.RandomState(args.seed)
# torch.autograd.set_detect_anomaly(True)


def prop_estimation(datareader_all):
    prob_es_net = Prop_esNet(datareader_all.data['adj_list'][0]).to(args.device)
    optimizer_prob = optim.Adam(prob_es_net.parameters(), lr=0.005)
    prob_es_net.train()
    loss_min = 10000
    for epoch in range(10):
        for i, snapshot_5 in enumerate(datareader_all.data['snapshots']):
            optimizer_prob.zero_grad()
            snapshot_pred = prob_es_net(snapshot_5, [1, 2, 3, 4, 5])
            loss = prob_es_net.loss(snap_pred=snapshot_pred.float(), snapshot=snapshot_5)
            loss.backward()
            optimizer_prob.step()
            prob_es_net.parameters_correction()

            if i % 50 == 0:
                print('eopch', (epoch+1), 'at', i, 'sample loss: ', loss)

            if epoch >= 8 or True:
                if loss_min > loss.item():
                    loss_min = loss.item()
                    state = {'net': prob_es_net, 'net_params': prob_es_net.state_dict(),
                             'optimizer': optimizer_prob.state_dict(), 'epoch': epoch}
                    torch.save(state, './data/modelpara_trainingAvailable_abs.pth')



    print('propagation training completed.......')
    return prob_es_net.weight.detach().cpu().numpy()

def dynamicFea(datareader_all):

    avg_infl = torch.mean(network_W)
    neighbor_sum = datareader_all.data['adj_list'].sum(1)
    shpae_GTV = datareader_all.data['snapshots'].shape
    influnce_data = np.zeros((shpae_GTV[0], shpae_GTV[1], shpae_GTV[2], 4))
    for graph_index in range(shpae_GTV[0]):
        print(graph_index)
        for T_index in range(shpae_GTV[1]):
            snap_one = datareader_all.data['snapshots'][graph_index, T_index, :]
            influnce_data[graph_index, T_index, :, 0] = 1 - snap_one
            influnce_data[graph_index, T_index, :, 1] = snap_one

            for node_index in range(shpae_GTV[2]):
                snap_one_node = snap_one.copy()
                node_influence = network_W[node_index, :].clone()  # 198
                node_influence_uninfe = network_W[node_index, :].clone()

                snap_one_node[torch.where(node_influence == 0)[0].cpu()] = 0
                infe_num = snap_one_node.sum()
                total_num = neighbor_sum[0, node_index]
                # inf_rate = infe_num / total_num
                # uninf_rate = 1 - inf_rate

                node_influence[np.where(snap_one_node == 0)[0]] = 0
                # infe_infe_avg = torch.sum(node_influence) / infe_num
                #
                node_influence_uninfe[np.where(snap_one_node == 1)[0]] = 0
                # uninfe_infe_avg = torch.sum(node_influence_uninfe) / (total_num - infe_num)
                #

                influnce_data[graph_index, T_index, node_index, 2] = torch.sum(node_influence).cpu() / total_num
                # influnce_data[graph_index, T_index, node_index, 2] = infe_infe_avg.cpu() * inf_rate

                influnce_data[graph_index, T_index, node_index, 3] = avg_infl - (torch.sum(node_influence_uninfe).cpu() / total_num)
                # influnce_data[graph_index, T_index, node_index, 3] = 1 / (uninfe_infe_avg.cpu() * uninf_rate)

    np.save('./data/dynamic_Feas_facebook.npy', influnce_data)
    return influnce_data


def staticFea_relative(datareader_all):
    avg_infl = torch.mean(network_W)
    neighbor_sum = datareader_all.data['adj_list'].sum(1)
    shpae_GTV = datareader_all.data['snapshots'].shape
    influnce_data = np.zeros((shpae_GTV[0], shpae_GTV[1], shpae_GTV[2], 2))
    for graph_index in range(shpae_GTV[0]):
        print(graph_index)
        for T_index in range(shpae_GTV[1]):
            snap_one = datareader_all.data['snapshots'][graph_index, T_index, :]

            for node_index in range(shpae_GTV[2]):

                snap_one_node = snap_one.copy()
                snap_one_node[np.where(datareader_all.data['adj_list'][0, node_index, :] == 0)] = 0
                infe_num = snap_one_node.sum()
                total_num = neighbor_sum[0, node_index]
                inf_rate = infe_num / total_num
                uninf_rate = 1 - inf_rate

                influnce_data[graph_index, T_index, node_index, 0] = inf_rate
                influnce_data[graph_index, T_index, node_index, 1] = uninf_rate

    np.save('./data/static_Feas_facebook.npy', influnce_data)
    return influnce_data

def staticFea_abs(datareader_all):
    neighbor_sum = datareader_all.data['adj_list'].sum(1)
    max_Nei = max(neighbor_sum[0])
    h4 = neighbor_sum[0]/max_Nei
    h5 = np.zeros(args.network_verNum)
    G = nx.from_numpy_matrix(datareader_all.data['adj_list'])
    eigenvector_centrality = nx.eigenvector_centrality_numpy(G)
    for node_index in range(args.network_verNum):
        h5[node_index] = eigenvector_centrality.get(node_index, 0)
    
    shpae_GTV = datareader_all.data['snapshots'].shape
    influnce_data = np.zeros((shpae_GTV[0], shpae_GTV[1], shpae_GTV[2], 4))  # h6 #h7
    for graph_index in range(shpae_GTV[0]):
        print(graph_index)
        for T_index in range(shpae_GTV[1]):
            snap_one = datareader_all.data['snapshots'][graph_index, T_index, :]

            for node_index in range(shpae_GTV[2]):

                snap_one_node = snap_one.copy()
                snap_one_node[np.where(datareader_all.data['adj_list'][0, node_index, :] == 0)] = 0

                infe_num = snap_one_node.sum()
                total_num = neighbor_sum[0, node_index]

                inf_rate = infe_num / max_Nei
                uninf_rate = (total_num-infe_num) / max_Nei

                influnce_data[graph_index, T_index, node_index, 0] = h4[node_index]
                influnce_data[graph_index, T_index, node_index, 1] = h5[node_index]
                influnce_data[graph_index, T_index, node_index, 2] = inf_rate
                influnce_data[graph_index, T_index, node_index, 3] = uninf_rate
                print(graph_index, "", T_index, "", influnce_data[graph_index, T_index, node_index, :])

    np.save('./data/static_Feas_facebook.npy', influnce_data)
    return influnce_data


def collate_batch(batch):
    B = len(batch)
    Chanels = batch[0][-1].shape[1]
    N_nodes_max = args.network_verNum

    # 邻接矩阵全流程只有一张，直接返回视图，避免每批 65 MB 的 zeros+copy
    A = batch[0][0].unsqueeze(0)

    x = torch.zeros(B, args.pick_T_num, N_nodes_max, Chanels)
    P = torch.zeros(B, args.pick_T_num, N_nodes_max)
    labels = torch.zeros(B, batch[0][1].shape[0])
    for b in range(B):
        x[b, 0, :] = batch[b][3]
        x[b, 1, :] = batch[b][4]
        x[b, 2, :] = batch[b][5]
        x[b, 3, :] = batch[b][6]
        x[b, 4, :] = batch[b][7]
        P[b, :, :] = batch[b][2]
        labels[b, :] = batch[b][1]

    N_nodes = torch.from_numpy(np.array(N_nodes_max)).long()

    return [A, labels, P, x, N_nodes]


def Dice_similar(adj):
    S = torch.zeros(adj.shape[0], adj.shape[0])
    for row in range(adj.shape[0]):
        print(row)
        for col in range(adj.shape[0]):
            if row == col:
                S[row][col] = 1
            if row < col:
                s_i_j = 1 - distance.dice(adj[row], adj[col])
                S[row][col] = s_i_j
                S[col][row] = s_i_j
    np.save('./data/Dice_facebook.npy', S.numpy())
    return S


def Attetion_M(pred, bidirectional=False):  # Batch * T * V * 2
    mid = int(pred.shape[3]/2)

    if bidirectional is True:  # pred: Batch * T * V * 4
        pred_forward = pred[:, :, :, :mid]                 # pred_avg: Batch * T * V * 2
        pred_backward = pred[:, :, :, mid:2*mid]
        pred_2d = (pred_forward+pred_backward)/2
    else:
        pred_2d = pred
    return pred_2d[:, 4, :, :]

def F_score_computation(pred, labels_mul_hot, source_num):
    B = pred.shape[0]
    pred = torch.transpose(pred, 1, 2)

    # 原实现把 4039 个概率 .tolist() 搬到 CPU 再 heapq.nlargest；改为 GPU 上的 topk，
    # 数学定义相同（取"源"概率最高的 source_num 个节点），每批 约 95 ms -> 约 2 ms
    top_idx = torch.topk(pred[:, :, 1], source_num, dim=1).indices           # B * source_num
    hits = torch.gather(labels_mul_hot, 1, top_idx).float().sum(1)           # B
    return (hits / source_num).mean()

def build_A_hat(adj):
    ## adj: (V, V) float32 numpy 数组（GraphData 里已转好，避免每样本重复转换）
    matrixA = torch.from_numpy(np.asarray(adj)).to(args.device)
    D = torch.diag(matrixA.sum(1)).to(args.device)
    D_hat = D ** (-0.5)
    D_hat[torch.isinf(D_hat)] = 0
    I = torch.eye(matrixA.shape[0]).to(args.device)
    return (D_hat @ (matrixA + I) @ D_hat).to(args.device).float()


def propagate_all(A_hat, x):
    """等价于原来 thread pool 里逐 (b, t) 做的 A_hat @ x[b, t]，一次 einsum 算完。"""
    return torch.einsum('ij,btjc->btic', A_hat, x)


def gru_over_nodes(gru_model, out_feats):
    """把 (B, T, V, C) 逐节点喂 GRU 改成整批前向来加速，数学上完全等价。"""
    B, T, V, C = out_feats.shape
    seq = out_feats.permute(0, 2, 1, 3).reshape(B * V, T, C)
    out, _ = gru_model(seq)
    return out.reshape(B, V, T, -1).permute(0, 2, 1, 3)


def _sync():
    if args.device.type == 'cuda':
        torch.cuda.synchronize()
    return time.time()


def _mark(store, name, t0):
    now = _sync()
    store[name] = store.get(name, 0.0) + (now - t0)
    return now


def train(train_loader):
    A_hat = build_A_hat(train_loader.dataset.adj)
    # A_hat_batch = A_hat.unsqueeze(0).unsqueeze(0).tile(args.batch_size, args.pick_T_num, 1, 1).float()


    start = time.time()
    train_loss, n_samples, F_score_total = 0, 0, 0
    # A 是常量：只搬一次到 GPU，避免每批 65 MB 的 H2D 拷贝
    A_dev = torch.from_numpy(train_loader.dataset.adj).to(args.device).unsqueeze(0)
    for batch_idx, data in enumerate(train_loader):
        _p, _t = {}, (_sync() if _PROF else None)
        opt.zero_grad()
        B = data[3].shape[0]
        for i in range(len(data)):
            data[i] = data[i].to(args.device)
        data[0] = A_dev
        if _PROF: _t = _mark(_p, 'h2d', _t)

        output = torch.zeros(data[3].shape[0], data[3].shape[1], data[3].shape[2], args.output_GCN).to(args.device)
        for T_index in range(args.pick_T_num):
            # optimizers[T_index].zero_grad()
            feature_encode_onestamp = GCN_models_CU[T_index](data, T_index)

            output[:, T_index, :, :] = feature_encode_onestamp  # output: Batch * T * N * Output
        if _PROF: _t = _mark(_p, 'gcn', _t)

        labels = data[1]  # Batch * source_num
        labels_mul_hot = torch.zeros(B, args.network_verNum).to(args.device)
        for i in range(B):
            seed_vec = labels[i].long()
            labels_mul_hot[i, :][seed_vec] = 1  # Batch * N
        if _PROF: _t = _mark(_p, 'labels', _t)


        if output.shape[3] == 1:
            earlystamp = data[3][:, 0, :, :]
            earlystamp = earlystamp[:, :, 1]
            output = torch.relu(output).squeeze(-1)  # output: Batch * T * N
            output = (output + earlystamp.unsqueeze(1).repeat(1, args.pick_T_num, 1))/2
            output = output.unsqueeze(3)  # Batch * T * N * 1


        if args.bi_GRU is True:
            pred = torch.zeros(B, args.pick_T_num, args.network_verNum, 4).to(args.device)
        else:
            pred = torch.zeros(B, args.pick_T_num, args.network_verNum, 2).to(args.device)

        out_ = propagate_all(A_hat, data[3])
        _parts = [output, out_]
        if MEMORY is not None:
            _parts.append(MEMORY(data[3]))          # 短时记忆：episode 轨迹 + 逐节点门控
        out_ = torch.concat(_parts, dim=3).float()

        # 长期记忆统一注入到编码器特征（对 GRU / Transformer 两种主干一致）
        if LTM is not None:
            LTM.update(data[2], labels_mul_hot)      # 只有训练时才写
            out_ = out_ + LTM(out_)
        if _PROF: _t = _mark(_p, 'prop', _t)

        if args.backbone == 'tf':
            pred = torch.transpose(TEMPORAL(out_), 1, 2)          # (B,T,N,C) -> (B,2,N)
            if _PROF: _t = _mark(_p, 'tf', _t)
        else:
            pred = gru_over_nodes(GRU_model, out_)
            if _PROF: _t = _mark(_p, 'gru', _t)
            pred_att = torch.zeros(data[3].shape[0], args.network_verNum, 2).to(args.device)
            if args.GAT is True:
                for B in range(data[3].shape[0]):
                    ADG = torch.tensor([[1, 1, 0, 0, 0],
                                        [1, 1, 1, 0, 0],
                                        [0, 1, 1, 1, 0],
                                        [0, 0, 1, 1, 1],
                                        [0, 0, 0, 1, 1]]).to(args.device)
                    pred_att[B, :, :] = GAT_model(pred[B, :, :, :], ADG)
                pred = pred_att
            else:
                pred = Attetion_M(pred, bidirectional=True)
            pred = torch.transpose(pred, 1, 2)
        if _PROF: _t = _mark(_p, 'gat', _t)
        loss = GCN_models_CU[0].weight_loss(pred=pred, label_sourceNum=labels.long(), label_hot=labels_mul_hot.long(), prob_pred=output[:, 0, :, :])
        if _PROF: _t = _mark(_p, 'loss', _t)
        loss.backward()
        opt.step()
        if _PROF: _t = _mark(_p, 'bwd', _t)

        time_iter = time.time() - start
        train_loss += loss.item() * len(output)
        n_samples += len(output)
        F_score_total += len(output) * F_score_computation(pred, labels_mul_hot,
                                    source_num=args.source_num)  # pred: (Batch, 2, V)   labels_mul_hot: (Batch, V)
        if _PROF:
            _t = _mark(_p, 'fscore', _t)
            if batch_idx < 3:
                print('PROF ' + '  '.join('%s=%.1fms' % (k, v * 1000) for k, v in _p.items()), flush=True)
        if batch_idx % args.log_interval == 0 or batch_idx == len(train_loader) - 1 or 0 == 0:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f} (avg: {:.6f})\tF-score:{:.4f} \tsecond/iteration: {:.4f}'.format(
                epoch + 1, n_samples, len(train_loader.dataset),
                100. * (batch_idx + 1) / len(train_loader), loss.item(), train_loss / n_samples, F_score_total / n_samples,
                time_iter / (batch_idx + 1)))

def mytest(test_loader):
    ## 测试不需要梯度：包一层 no_grad，省显存也快一些（数值结果不变）
    with torch.no_grad():
        return _mytest(test_loader)


def _mytest(test_loader):
    if args.backbone == 'tf':
        TEMPORAL.eval()
    else:
        GRU_model.eval()
        GAT_model.eval()
    if MEMORY is not None:
        MEMORY.eval()
    if LTM is not None:
        LTM.eval()
        print('LTM table: updates=%d  nodes_seen=%d  mean_source_freq=%.4f'
              % (LTM.updates, int((LTM.count > 0).sum()), float(LTM.stats[:, 0].mean())))
    A_hat = build_A_hat(test_loader.dataset.adj)
    A_dev = torch.from_numpy(test_loader.dataset.adj).to(args.device).unsqueeze(0)

    start = time.time()
    test_loss, n_samples, F_score_total = 0, 0, 0
    for batch_idx, data in enumerate(test_loader):
        B = data[3].shape[0]
        for i in range(len(data)):
            data[i] = data[i].to(args.device)
        data[0] = A_dev
        output = torch.zeros(data[3].shape[0], data[3].shape[1], data[3].shape[2], args.output_GCN).to(args.device)
        for T_index in range(args.pick_T_num):
            feature_encode_onestamp = GCN_models_CU[T_index](data, T_index)

            output[:, T_index, :, :] = feature_encode_onestamp  # output: Batch * T * N * Output

        labels = data[1]  # Batch * source_num
        labels_mul_hot = torch.zeros(B, args.network_verNum).to(args.device)
        for i in range(B):
            seed_vec = labels[i].long()
            labels_mul_hot[i, :][seed_vec] = 1  # Batch * N

        if output.shape[3] == 1:
            earlystamp = data[3][:, 0, :, :]  # Batch * N * Feature
            earlystamp = earlystamp[:, :, 1]
            output = torch.relu(output).squeeze(-1)  # output: Batch * T * N
            output = (output + earlystamp.unsqueeze(1).repeat(1, args.pick_T_num, 1))/2
            output = output.unsqueeze(3)  # Batch * T * N * 1

        ## 原代码这里引用了一个从未定义的 GCN_Fea_Out，且 GRU 输入拼成 1+2+? 维；
        ## 改为与 train() 完全一致：A_hat 传播的 8 维 + GCN 的 1 维 = 9 维输入
        out_ = propagate_all(A_hat, data[3])
        _parts = [output, out_]
        if MEMORY is not None:
            _parts.append(MEMORY(data[3]))
        out_ = torch.concat(_parts, dim=3).float()

        if LTM is not None:
            out_ = out_ + LTM(out_)                  # 测试时只读，不更新（防泄漏）

        if args.backbone == 'tf':
            pred = torch.transpose(TEMPORAL(out_), 1, 2)
        else:
            pred = gru_over_nodes(GRU_model, out_)

            # Attention
            pred_att = torch.zeros(data[3].shape[0], args.network_verNum, 2).to(args.device)
            if args.GAT is True:
                ADG = torch.tensor([[1, 1, 0, 0, 0],
                                    [1, 1, 1, 0, 0],
                                    [0, 1, 1, 1, 0],
                                    [0, 0, 1, 1, 1],
                                    [0, 0, 0, 1, 1]]).to(args.device)
                for B in range(data[3].shape[0]):
                    pred_att[B, :, :] = GAT_model(pred[B, :, :, :], ADG)
                pred = pred_att
            else:
                pred = Attetion_M(pred, bidirectional=True)

            pred = torch.transpose(pred, 1, 2)  # pred: (Batch, 2, V)
        loss_ = GCN_models_CU[0].loss(pred=pred, label_sourceNum=labels.long(), label_hot=labels_mul_hot.long(), prob_pred=output[:, 0, :, :])
        time_iter = time.time() - start
        test_loss += loss_.item() * len(output)
        n_samples += len(output)

        F_score_total += len(output) * F_score_computation(pred, labels_mul_hot,
                                    source_num=args.source_num)
        if batch_idx % args.log_interval == 0 or batch_idx == len(test_loader) - 1  or 0 == 0:
            # print("\033[0;31;40m", 'aaaa', "\033[0m")
            print("\033[0;31;40m",
                  'Test acc: [{}/{} ({:.0f}%)]\tLoss: {:.6f} (avg: {:.6f})\tF-score:{:.4f} \tsecond/iteration: {:.4f}'.format(
                n_samples, len(test_loader.dataset),
                100. * (batch_idx + 1) / len(test_loader), loss_.item(), test_loss / n_samples, F_score_total / n_samples,
                time_iter / (batch_idx + 1)),
                  "\033[0m")


test_flag = False
n_folds = args.folds
datareader = DataReader(data_dir=os.path.join(args.data_root, args.dataset) + '/',
                        rnd_state=rnd_state,
                        folds=n_folds,
                        use_cont_node_attr=args.use_cont_node_attr) if test_flag is False else None

# 1. Restoring Matrix Information
# prop_estimation(datareader)
# network_W = torch.load('./data/modelpara.pth')['net_params']['weight'].detach().cpu().numpy()
_pth_new = os.path.join(args.data_root, 'modelpara_%s.pth' % _NET)
_pth_old = os.path.join(args.data_root, 'modelpara_trainingAvailable_abs.pth')
_pth = _pth_new if os.path.exists(_pth_new) else _pth_old   # 兼容旧数据命名
network_W = torch.load(_pth, map_location="cpu")['net_params']['weight'].to(args.device)
# network_W = torch.load('./data/modelpara_trainingAvailable_abs.pth')['net_params']['weight'].to(args.device)
# network_W_batch = network_W.repeat(args.graph_num, 1, 1).detach().cpu().numpy()
# datareader.data['features_T0'] = np.concatenate((datareader.data['features_T0'], network_W_batch), axis=2)
# datareader.data['features_T1'] = np.concatenate((datareader.data['features_T1'], network_W_batch), axis=2)
# datareader.data['features_T2'] = np.concatenate((datareader.data['features_T2'], network_W_batch), axis=2)
# datareader.data['features_T3'] = np.concatenate((datareader.data['features_T3'], network_W_batch), axis=2)
# datareader.data['features_T4'] = np.concatenate((datareader.data['features_T4'], network_W_batch), axis=2)

# 2. Generate dynamic information
# dynamicFea(datareader)
# staticFea_relative(datareader)
# staticFea_abs(datareader)
dyn_feas = np.load(os.path.join(args.data_root, 'static_Feas_%s.npy' % _NET))
datareader.data['features_T0'] = np.concatenate((datareader.data['features_T0'], dyn_feas[:, 0, :, :]), axis=2)
datareader.data['features_T1'] = np.concatenate((datareader.data['features_T1'], dyn_feas[:, 1, :, :]), axis=2)
datareader.data['features_T2'] = np.concatenate((datareader.data['features_T2'], dyn_feas[:, 2, :, :]), axis=2)
datareader.data['features_T3'] = np.concatenate((datareader.data['features_T3'], dyn_feas[:, 3, :, :]), axis=2)
datareader.data['features_T4'] = np.concatenate((datareader.data['features_T4'], dyn_feas[:, 4, :, :]), axis=2)

feas_4567 = np.load(os.path.join(args.data_root, 'static_Feas_%s_4567.npy' % _NET))
datareader.data['features_T0'] = np.concatenate((datareader.data['features_T0'], feas_4567[:, 0, :, :]), axis=2)
datareader.data['features_T1'] = np.concatenate((datareader.data['features_T1'], feas_4567[:, 1, :, :]), axis=2)
datareader.data['features_T2'] = np.concatenate((datareader.data['features_T2'], feas_4567[:, 2, :, :]), axis=2)
datareader.data['features_T3'] = np.concatenate((datareader.data['features_T3'], feas_4567[:, 3, :, :]), axis=2)
datareader.data['features_T4'] = np.concatenate((datareader.data['features_T4'], feas_4567[:, 4, :, :]), axis=2)
# ------------------------------------------------
# 拼完是 2(one-hot) + 2(相对) + 4(绝对) = 8 维；dataLodaer 会把这个 list deepcopy 5 份，
# 用 float32 省一半内存（8 维 float64 时 5 份约 1.3 GB）
for _T in range(args.pick_T_num):
    datareader.data['features_T%d' % _T] = np.asarray(
        datareader.data['features_T%d' % _T], dtype=np.float32)

# ------------------------------------------------
# 智能体注入的增量通道：FGSSI_EXTRA_NPY 指向 (1000,5,4039) 或 (1000,5,4039,k) 的 npy
# 通道拼在最后，GRU 输入维随之变成 9+k（见下方 nn.GRU）
args.extra_ch = 0
_extra_path = os.environ.get('FGSSI_EXTRA_NPY', '')
if _extra_path and os.path.exists(_extra_path):
    _extra = np.load(_extra_path)
    if _extra.ndim == 3:
        _extra = _extra[..., None]
    assert _extra.shape[:3] == (args.graph_num, args.pick_T_num, args.network_verNum), \
        'extra channel shape mismatch: %s' % (_extra.shape,)
    args.extra_ch = _extra.shape[3]
    for _T in range(args.pick_T_num):
        datareader.data['features_T%d' % _T] = np.concatenate(
            (datareader.data['features_T%d' % _T], _extra[:, _T].astype(np.float32)), axis=2)
    print('extra channels: %d (from %s)' % (args.extra_ch, _extra_path))

args.n_feat = 8 + args.extra_ch   # 特征通道数（短时记忆模块的输入维）
# datareader.data['features_T0'] = np.concatenate((datareader.data['features_T0'], dyn_feas[:, 0, :, :]), axis=2)
# datareader.data['features_T1'] = np.concatenate((datareader.data['features_T1'], dyn_feas[:, 1, :, :]), axis=2)
# datareader.data['features_T2'] = np.concatenate((datareader.data['features_T2'], dyn_feas[:, 2, :, :]), axis=2)
# datareader.data['features_T3'] = np.concatenate((datareader.data['features_T3'], dyn_feas[:, 3, :, :]), axis=2)
# datareader.data['features_T4'] = np.concatenate((datareader.data['features_T4'], dyn_feas[:, 4, :, :]), axis=2)


# dice_M = Dice_similar(datareader.data['adj_list'][0]).to(args.device)
# sys.exit(0)
dice_M = torch.from_numpy(np.load(os.path.join(args.data_root, 'Dice_%s.npy' % _NET))).to(args.device)

args.start_fold = int(os.environ.get('FGSSI_START_FOLD', 0))   # 断点续跑用
for fold_id in range(args.start_fold, n_folds):
    loaders = []
    for split in ['train', 'test']:
        gdata = GraphData(fold_id=fold_id,
                          datareader=datareader,
                          split=split)

        loader = DataLoader(gdata,
                            batch_size=args.batch_size,
                            shuffle=True,
                            num_workers=args.threads,
                            collate_fn=collate_batch)
        loaders.append(loader)

    print('\nFOLD {}/{}, train {}, test {}'.format(fold_id + 1, n_folds, len(loaders[0].dataset),
                                                   len(loaders[1].dataset)))


    GCN_models_CU = []
    optimizers = []
    schedulers = []
    for i in range(args.pick_T_num):
        GCN_model_CU = GCN(in_features=2,
                        out_features=args.output_GCN,
                        n_hidden=args.n_hidden,
                        filters=args.filters,
                        dropout=args.dropout,
                        behavior_identity=args.behavior_identity,
                        FC = True,
                        Dice_M1=dice_M).to(args.device)  # network_W
        GCN_models_CU.append(GCN_model_CU)


    # 编码器输出维度：GCN 1 + 传播分支 (8+extra) + 短时记忆 mem_dim
    _n_enc = 9 + args.extra_ch + (args.mem_dim if args.use_memory else 0)

    if args.backbone == 'tf':
        TEMPORAL = TemporalTransformer(in_dim=_n_enc, d_model=args.tf_dim, nhead=args.tf_head,
                                       layers=args.tf_layer, nclass=2, dropout=args.dropout,
                                       t_max=args.pick_T_num).to(args.device)
        GRU_model = None
        GAT_model = None
    else:
        GRU_model = nn.GRU(_n_enc, hidden_size=2, num_layers=3, batch_first=True,
                           bidirectional=args.bi_GRU).to(args.device)
        GAT_model = GAT(nfeat=4, nhid=-1, nclass=2, dropout=0, alpha=0.01, nheads=args.nhead).to(args.device)
        TEMPORAL = None

    MEMORY = NodeShortTermMemory(in_dim=args.n_feat, d_mem=args.mem_dim).to(args.device) \
        if args.use_memory else None

    # 长期记忆：每个 fold 重新建一张空表，避免折间泄漏；注入点是编码器特征（两种主干一致）
    LTM = LongTermMemory(n_nodes=args.network_verNum, in_dim=_n_enc, d_mem=args.ltm_dim).to(args.device) \
        if args.use_ltm else None
    if LTM is not None:
        LTM.shuffle = os.environ.get('FGSSI_LTM_SHUFFLE', '0') == '1'   # 消融：打乱节点↔档案
        LTM.slots = os.environ.get('FGSSI_LTM_SLOTS', 'all')            # all | src

    print('\nInitialize model')
    print(GCN_models_CU[0])
    train_params = list(filter(lambda p: p.requires_grad, GCN_models_CU[0].parameters()))
    print('N trainable parameters:', np.sum([p.numel() for p in train_params]))


    print('-------------------------------------------------------------------------------------------')
    print(TEMPORAL if args.backbone == 'tf' else GRU_model)
    _head = TEMPORAL if args.backbone == 'tf' else GRU_model
    print('N trainable parameters:', np.sum([p.numel() for p in _head.parameters()]))

    if args.backbone != 'tf':
        print('-------------------------------------------------------------------------------------------')
        print(GAT_model)
        print('N trainable parameters:', np.sum([p.numel() for p in GAT_model.parameters()]))

    if MEMORY is not None:
        print('-------------------------------------------------------------------------------------------')
        print(MEMORY)
        print('N trainable parameters:', np.sum([p.numel() for p in MEMORY.parameters()]))


    opt = torch.optim.Adam([
        {'params': GCN_models_CU[0].parameters(), 'lr': args.lr_GCN_CU},
        {'params': GCN_models_CU[1].parameters(), 'lr': args.lr_GCN_CU},
        {'params': GCN_models_CU[2].parameters(), 'lr': args.lr_GCN_CU},
        {'params': GCN_models_CU[3].parameters(), 'lr': args.lr_GCN_CU},
        {'params': GCN_models_CU[4].parameters(), 'lr': args.lr_GCN_CU},

    ] + ([{'params': GRU_model.parameters(), 'lr': args.lr_GRU}] if GRU_model is not None else []) \
      + ([{'params': GAT_model.parameters(), 'lr': args.lr_GAT}] if GAT_model is not None else []) \
      + ([{'params': TEMPORAL.parameters(), 'lr': args.lr_GRU}] if TEMPORAL is not None else []) \
      + ([{'params': MEMORY.parameters(), 'lr': args.lr_GAT}] if MEMORY is not None else []) \
      + ([{'params': LTM.parameters(), 'lr': args.lr_GAT}] if LTM is not None else []))
    for epoch in range(args.epochs):
        for i in range(len(GCN_models_CU)):
            GCN_models_CU[i].train()
        # GCN_model_Fea.train()
        if TEMPORAL is not None:
            TEMPORAL.train()
        else:
            GRU_model.train()
            GAT_model.train()
        if MEMORY is not None:
            MEMORY.train()
        if LTM is not None:
            LTM.train()
        train(loaders[0])
    acc = mytest(loaders[1])
