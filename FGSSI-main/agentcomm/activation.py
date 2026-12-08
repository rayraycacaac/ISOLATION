# -*- coding: utf-8 -*-
"""激活规则：决定当前时间步有哪些智能体参与通信。"""
import numpy as np
import torch


def build_active_mask(snapshot, prev_snapshot, rule='new', adj=None):
    """返回布尔张量 (N,)：哪些节点此刻是"活跃智能体"。

    snapshot      : (N,) 当前时刻感染状态 0/1
    prev_snapshot : (N,) 上一时刻感染状态（t=0 时传全 0）
    rule          : new / infected / frontier
    adj           : 可选 scipy 稀疏邻接，frontier 规则需要
    """
    cur = torch.as_tensor(snapshot).bool()
    prev = torch.as_tensor(prev_snapshot).bool()

    if rule == 'infected':
        return cur
    if rule == 'new':
        return cur & (~prev)          # 刚被激活
    if rule == 'frontier':
        if adj is None:
            return cur
        deg = np.asarray(adj.sum(1)).ravel()
        inf_nb = adj @ np.asarray(snapshot, dtype=np.float32)
        return cur & torch.as_tensor(inf_nb < deg)
    raise ValueError('unknown activation rule: %s' % rule)


def active_index(mask):
    return torch.nonzero(mask, as_tuple=False).squeeze(1)
