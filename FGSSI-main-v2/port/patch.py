# -*- coding: utf-8 -*-
"""把 FGSSI 侧的改动移植到 swaglink 代码（Karate），全部替换都带断言，避免静默失败。"""
import io
import os

CODE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'code')


def read(p):
    with io.open(p, 'r', encoding='utf-8') as f:
        return f.read()


def write(p, s):
    with io.open(p, 'w', encoding='utf-8', newline='\n') as f:
        f.write(s)


def rep(s, old, new, n=1, tag=''):
    c = s.count(old)
    assert c == n, '[%s] expected %d occurrence(s), found %d' % (tag, n, c)
    return s.replace(old, new)


# ---------------------------------------------------------------- dataLodaer
p = os.path.join(CODE, 'dataLodaer.py')
s = read(p)
old = """        self.features_T0 = copy.deepcopy([data['features_T0'][i] for i in self.idx])  
        self.features_T1 = copy.deepcopy([data['features_T0'][i] for i in self.idx])
        self.features_T2 = copy.deepcopy([data['features_T0'][i] for i in self.idx])
        self.features_T3 = copy.deepcopy([data['features_T0'][i] for i in self.idx])
        self.features_T4 = copy.deepcopy([data['features_T0'][i] for i in self.idx])"""
new = """        # [移植] 原实现 T1..T4 全部复制 T0，模型只看到 t0；这里取各时刻真值
        self.features_T0 = copy.deepcopy([data['features_T0'][i] for i in self.idx])
        self.features_T1 = copy.deepcopy([data['features_T1'][i] for i in self.idx])
        self.features_T2 = copy.deepcopy([data['features_T2'][i] for i in self.idx])
        self.features_T3 = copy.deepcopy([data['features_T3'][i] for i in self.idx])
        self.features_T4 = copy.deepcopy([data['features_T4'][i] for i in self.idx])"""
s = rep(s, old, new, 1, 'dataLodaer-temporal')
write(p, s)

# ---------------------------------------------------------------- model.py
p = os.path.join(CODE, 'model.py')
s = read(p)
assert 'class NodeShortTermMemory' not in s
CLS = '''class NodeShortTermMemory(Module):
    """\\u77ed\\u65f6\\u8bb0\\u5fc6\\uff08episode \\u8f68\\u8ff9\\uff09\\u3002

    \\u6cbf\\u65f6\\u95f4\\u8f74\\u4e3a\\u6bcf\\u4e2a\\u8282\\u70b9\\u7ef4\\u62a4\\u9690\\u72b6\\u6001 m_t\\uff08GRUCell\\uff09\\uff0c
    \\u518d\\u7528\\u9010\\u8282\\u70b9\\u95e8\\u63a7\\u51b3\\u5b9a\\u8fd9\\u6bb5\\u8bb0\\u5fc6\\u591a\\u5c11\\u8fdb\\u5165\\u7f16\\u7801\\u5668\\uff08\\u6b8b\\u5dee\\u76f8\\u52a0\\uff09\\u3002
    """

    def __init__(self, in_dim, d_mem=8, gate_bias=-2.0):
        super(NodeShortTermMemory, self).__init__()
        self.in_dim = in_dim
        self.d_mem = d_mem
        self.cell = nn.GRUCell(in_dim + d_mem, d_mem)
        self.gate = nn.Sequential(nn.Linear(in_dim + d_mem, 1), nn.Sigmoid())
        self.norm = nn.LayerNorm(d_mem)
        # \\u95e8\\u63a7\\u504f\\u7f6e\\u521d\\u59cb\\u4e3a\\u8d1f\\uff1a\\u8bad\\u7ec3\\u521d\\u671f\\u8bb0\\u5fc6\\u51e0\\u4e4e\\u4e0d\\u751f\\u6548\\uff0c\\u907f\\u514d\\u672a\\u8bad\\u7ec3\\u8f68\\u8ff9\\u7279\\u5f81\\u51b2\\u51fb\\u5206\\u7c7b\\u5934
        nn.init.constant_(self.gate[0].bias, gate_bias)

    def forward(self, x):                      # x: (B, T, N, C)
        B, T, N, C = x.shape
        m = torch.zeros(B * N, self.d_mem, device=x.device, dtype=x.dtype)
        traj = []
        for t in range(T):
            h = x[:, t].reshape(B * N, C)
            m = self.cell(torch.cat([h, m], dim=1), m)
            traj.append(m)
        M = torch.stack(traj, dim=1).reshape(B, T, N, self.d_mem)
        M = self.norm(M)
        g = self.gate(torch.cat([x, M], dim=3))
        return g * M


'''
s = rep(s, 'class GCN(nn.Module):', CLS + 'class GCN(nn.Module):', 1, 'model-class')
write(p, s)

# ---------------------------------------------------------------- main.py
p = os.path.join(CODE, 'main.py')
s = read(p)

s = rep(s, 'import os\n', '''import os

# ======================= [\\u79fb\\u690d] \\u73af\\u5883\\u53d8\\u91cf\\u5f00\\u5173 =======================
args.folds = int(os.environ.get('FGSSI_FOLDS', args.folds))
args.epochs = int(os.environ.get('FGSSI_EPOCHS', args.epochs))
_dev = os.environ.get('FGSSI_DEVICE', args.device)
if str(_dev).startswith('cuda') and not torch.cuda.is_available():
    _dev = 'cpu'
args.device = torch.device(_dev)
args.use_memory = os.environ.get('FGSSI_MEMORY', '0') == '1'
args.mem_dim = int(os.environ.get('FGSSI_MEM_DIM', 8))
print('device=%s folds=%d epochs=%d memory=%s' % (args.device, args.folds, args.epochs, args.use_memory))
''', 1, 'main-env')

s = rep(s, 'from model import Transformer',
        'from model import Transformer\nfrom model import NodeShortTermMemory', 1, 'main-import')

EXTRA = '''# ======================= [\\u79fb\\u690d] \\u5916\\u90e8\\u589e\\u91cf\\u901a\\u9053 =======================
# FGSSI_EXTRA_NPY: (graph_num, V) / (graph_num, V, k) / (graph_num, T, V, k)
args.extra_ch = 0
_extra_path = os.environ.get('FGSSI_EXTRA_NPY', '')
if _extra_path and os.path.exists(_extra_path):
    _extra = np.load(_extra_path)
    if _extra.ndim == 2:
        _extra = _extra[..., None]
    if _extra.ndim == 3:
        _extra = np.repeat(_extra[:, None], args.pick_T_num, axis=1)
    assert _extra.shape[1] == args.pick_T_num and _extra.shape[2] == args.network_verNum, \\
        'extra shape mismatch: %s' % (_extra.shape,)
    args.extra_ch = _extra.shape[-1]
    for _T in range(args.pick_T_num):
        datareader.data['features_T%d' % _T] = np.concatenate(
            (datareader.data['features_T%d' % _T], _extra[:, _T].astype(np.float32)), axis=2)
    print('extra channels: %d (from %s)' % (args.extra_ch, _extra_path))
args.in_features = 4 + args.extra_ch


# dice_M = torch.from_numpy(np.load('./data/Dice_facebook.npy')).to(args.device)'''
s = rep(s, "# dice_M = torch.from_numpy(np.load('./data/Dice_facebook.npy')).to(args.device)",
        EXTRA, 1, 'main-extra')

s = rep(s, 'GCN(in_features=4,', 'GCN(in_features=args.in_features,', 1, 'main-gcn-in')

s = rep(s, 'GAT_model = GAT(nfeat=8, nhid=-1, nclass=2, dropout=0, alpha=0.01, nheads=args.nhead).to(args.device)',
        '''GAT_model = GAT(nfeat=8, nhid=-1, nclass=2, dropout=0, alpha=0.01, nheads=args.nhead).to(args.device)

    # [\\u79fb\\u690d] \\u795e\\u7ecf\\u77ed\\u65f6\\u8bb0\\u5fc6\\uff1aepisode \\u8f68\\u8ff9 + \\u9010\\u8282\\u70b9\\u95e8\\u63a7\\uff0c\\u6b8b\\u5dee\\u76f8\\u52a0\\u6ce8\\u5165
    MEMORY = NodeShortTermMemory(in_dim=args.in_features, d_mem=args.mem_dim).to(args.device) \\
        if args.use_memory else None''', 1, 'main-gat-mem')

s = rep(s, """        {'params': liner.parameters(), 'lr': args.lr_GRU},
    ])""",
        """        {'params': liner.parameters(), 'lr': args.lr_GRU},
    ] + ([{'params': MEMORY.parameters(), 'lr': args.lr}] if MEMORY is not None else []))""",
        1, 'main-opt')

s = rep(s, '        tran_model.train()',
        '        tran_model.train()\n        if MEMORY is not None:\n            MEMORY.train()', 1, 'main-trainmode')

s = rep(s, '    tran_model.eval()',
        '    tran_model.eval()\n    if MEMORY is not None:\n        MEMORY.eval()', 1, 'main-evalmode')

s = rep(s, '        pred = pred.transpose(1, 2) + output',
        '''        pred = pred.transpose(1, 2) + output
        if MEMORY is not None:
            pred = pred + MEMORY(data[3])   # [\\u79fb\\u690d] \\u8f68\\u8ff9\\u8bb0\\u5fc6\\u6b8b\\u5dee\\u6ce8\\u5165''', 2, 'main-mem-forward')

write(p, s)
print('all patches applied')
