# -*- coding: utf-8 -*-
"""P0：在固定预算（4 折 × 3 epoch）下把基线、全部算子、神经记忆模块各评测一次，
落一张表，供后续策略对照离线回放（避免 4 策略 × 9 算子 = 36 次重训）。

用法：
  python -m agent.sweep --folds 4 --epochs 3 --out data/agent_cache/sweep_4f3e.json
断点续跑：已存在的条目会跳过。
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent import ops as OPS
from agent.evaluate import run_eval

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, 'data', 'agent_cache')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--folds', type=int, default=4)
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--out', default=os.path.join(CACHE, 'sweep.json'))
    ap.add_argument('--skip-memory', action='store_true')
    a = ap.parse_args()

    os.makedirs(CACHE, exist_ok=True)
    table = {}
    if os.path.exists(a.out):
        with open(a.out, 'r', encoding='utf-8') as f:
            table = json.load(f)

    A, deg, pairs = OPS.load_graph()
    snap = OPS.load_snapshots()

    jobs = [('__baseline__', None, None)]
    for name in OPS.OPS:
        p = os.path.join(CACHE, 'ch_%s.npy' % name)
        if not os.path.exists(p):
            np.save(p, OPS.compute(name, A, deg, snap, None))
        jobs.append((name, p, None))
    if not a.skip_memory:
        jobs.append(('__memory__', None, {'FGSSI_MEMORY': '1', 'FGSSI_MEM_DIM': '8'}))

    for name, npy, env in jobs:
        if name in table:
            print('[skip] %s  F=%.4f' % (name, table[name]['f']))
            continue
        t0 = time.time()
        try:
            f, scores, _ = run_eval(npy, folds=a.folds, epochs=a.epochs, extra_env=env)
            table[name] = {'f': f, 'folds_F': [round(s, 4) for s in scores],
                           'folds': a.folds, 'epochs': a.epochs}
            print('[done] %-22s F=%.4f  folds=%s  %.0fs'
                  % (name, f, table[name]['folds_F'], time.time() - t0), flush=True)
        except Exception as e:
            table[name] = {'error': str(e)[:300]}
            print('[fail] %-22s %s' % (name, e), flush=True)
        with open(a.out, 'w', encoding='utf-8') as f:
            json.dump(table, f, ensure_ascii=False, indent=2)

    base = table.get('__baseline__', {}).get('f')
    print('\n=== table (delta vs baseline %.4f) ===' % (base or 0))
    for k, v in sorted(table.items(), key=lambda kv: -kv[1].get('f', -9)):
        if 'f' in v:
            print('%-22s %.4f  %+.4f' % (k, v['f'], (v['f'] - base) if base else 0))


if __name__ == '__main__':
    main()
