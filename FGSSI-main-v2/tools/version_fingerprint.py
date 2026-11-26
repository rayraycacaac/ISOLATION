# -*- coding: utf-8 -*-
"""打印一次实验的"身份指纹"，用于两台机器/两个人之间对齐复现。

用法：
  python tools/version_fingerprint.py
  python tools/version_fingerprint.py --data-root data_design/persistent

输出：git 版本、环境变量、关键超参、数据集文件哈希。
任何一项不同，结果就没有可比性。
"""
import argparse
import hashlib
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def sh(cmd):
    try:
        return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                              shell=False).stdout.strip()
    except Exception as e:
        return '<error: %s>' % e


def file_hash(path, n=1 << 20):
    """只哈希前 1MB + 文件大小，避免读 300MB 的 npy。"""
    if not os.path.exists(path):
        return 'MISSING'
    h = hashlib.md5()
    size = os.path.getsize(path)
    with open(path, 'rb') as f:
        h.update(f.read(n))
    h.update(str(size).encode())
    return '%s(size=%d)' % (h.hexdigest()[:10], size)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', default=None)
    a = ap.parse_args()

    import args as A
    data_root = a.data_root or os.environ.get('FGSSI_DATA_ROOT', './data')

    print('=' * 62)
    print('GIT')
    print('  HEAD     :', sh(['git', 'rev-parse', '--short', 'HEAD']) or '<not a repo>')
    print('  branch   :', sh(['git', 'branch', '--show-current']))
    dirty = sh(['git', 'status', '--porcelain']).splitlines()
    print('  dirty    :', len(dirty), 'file(s)')
    print('  remote   :', sh(['git', 'remote', '-v']) or '<none>')

    print('ENV (FGSSI_*)')
    envs = {k: v for k, v in os.environ.items() if k.startswith(('FGSSI_', 'AGENT_'))}
    if envs:
        for k, v in sorted(envs.items()):
            print('  %-22s %s' % (k, v))
    else:
        print('  <none set>')

    print('ARGS')
    for k in ['dataset', 'network_verNum', 'graph_num', 'source_num', 'pick_T_num',
              'epochs', 'folds', 'batch_size', 'seed', 'filters', 'nhead',
              'lr', 'lr_GCN_CU', 'lr_GRU', 'lr_GAT']:
        print('  %-22s %s' % (k, getattr(A, k, '<missing>')))

    print('DATA ROOT:', data_root)
    ds = getattr(A, 'dataset', 'Facebook')
    files = [
        ('labels', os.path.join(data_root, ds, '%s_graph_labels.txt' % ds)),
        ('snapshots', os.path.join(data_root, ds, '%s_snapshots.txt' % ds)),
        ('static_Feas', os.path.join(data_root, 'static_Feas_facebook.npy')),
        ('static_Feas_4567', os.path.join(data_root, 'static_Feas_facebook_4567.npy')),
        ('Dice', os.path.join(data_root, 'Dice_facebook.npy')),
    ]
    for name, p in files:
        print('  %-18s %s' % (name, file_hash(p)))

    try:
        import torch
        print('TORCH  :', torch.__version__, 'cuda:', torch.cuda.is_available(),
              'devices:', torch.cuda.device_count())
    except Exception:
        pass
    print('=' * 62)


if __name__ == '__main__':
    main()
