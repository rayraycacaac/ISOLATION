dataset='Facebook'
isRegular=True


model='GAT'
lr_GCN_CU=float(0.003)
lr_GCN_Fea=float(-0.01)
lr_GRU=float(0.005)
lr_GAT=float(0.001)
lr_correction=float(0.02)
lr_decay_steps='25,35'
wd=float(1e-4)
dropout=float(0.2)
filters='16'
output_GCN=1
output_GRU=2


nhead=4
filter_scale=1
n_hidden=0
n_hidden_edge=16
degree=False
epochs=20
batch_size=8
bn=False
folds=10
threads=0
log_interval=10
device='cuda'
seed=111
shuffle_nodes=False
torch_geom=False
adj_sq=False
behavior_identity=True
visualize=False
use_cont_node_attr=True
alpha=0.2
using_ATT=False
pick_T_num=5
ndim = 3
source_num = 404
data_Max_Min_processing = True
# int(math.sqrt(args.network_verNum))
bi_GRU=True
GAT=True



network_verNum=4039
graph_num=1000
Nodes_total_NUM = 4039* 1000


# ---- Transformer 主干（tf/ 版本新增）----
tf_dim=32
tf_head=4
tf_layer=2

