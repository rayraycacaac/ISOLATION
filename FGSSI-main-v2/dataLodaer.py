import os

import numpy as np
import torch
import copy

# 时序通道开关：
#   FGSSI_FEATURES=temporal（默认）-> features_T{T} 取各自时刻的真值
#   FGSSI_FEATURES=legacy           -> 复现原作者行为（T1..T4 全部复制 T0），用于对照实验
_USE_TEMPORAL = os.environ.get('FGSSI_FEATURES', 'temporal').strip().lower() != 'legacy'


class GraphData(torch.utils.data.Dataset):
    def __init__(self,
                 datareader,
                 fold_id,
                 split):
        self.fold_id = fold_id
        self.split = split
        self.rnd_state = datareader.rnd_state
        self.set_fold(datareader.data, fold_id)

    def set_fold(self, data, fold_id):
        self.total = len(data['targets'])
        self.idx = data['splits'][fold_id][self.split]

        # 只读切片，不再 deepcopy：省一半内存和构造时间（原来 5 份 8 通道特征约 580 MB/loader）
        self.snapshots = [data['snapshots'][i] for i in self.idx]
        self.labels = [data['targets'][i] for i in self.idx]

        # 邻接矩阵只转一次 float32（原实现每个样本都做一次 float64->float32 转换，8 样本/批 ≈ 1 GB 内存搬运）
        self.adj = data['adj_list'][0].astype(np.float32)

        # 关键修复：原来 T1..T4 全部复制 features_T0，导致模型只看到 t0 一个时刻，
        # GRU 收到 5 个相同向量、GAT 的时序注意力退化。这里取各自时刻的真值。
        if _USE_TEMPORAL:
            keys = ['features_T%d' % T for T in range(5)]
        else:
            keys = ['features_T0'] * 5

        (self.features_T0,
         self.features_T1,
         self.features_T2,
         self.features_T3,
         self.features_T4) = [[data[k][i] for i in self.idx] for k in keys]

        print('%s: %d/%d%s' % (self.split.upper(), len(self.labels), len(data['targets']),
                               '' if _USE_TEMPORAL else ' (legacy features: T1..T4 = T0)'))

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):

        return [
                torch.from_numpy(self.adj),
                torch.from_numpy(self.labels[index]),
                torch.from_numpy(self.snapshots[index]),

                torch.from_numpy(self.features_T0[index]).float(),
                torch.from_numpy(self.features_T1[index]).float(),
                torch.from_numpy(self.features_T2[index]).float(),
                torch.from_numpy(self.features_T3[index]).float(),
                torch.from_numpy(self.features_T4[index]).float(),
        ]
