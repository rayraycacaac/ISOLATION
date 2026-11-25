# -*- coding: utf-8 -*-
"""智能体主循环：本地小模型 + 双层记忆 + 传播记忆算子库。

用法：
  python -m agent.run_agent --trials 6 --model deepseek-r1:1.5b --folds 2 --epochs 1
  python -m agent.run_agent --trials 6 --no-llm          # 纯规则对照

输出统一用英文，避免 GBK 控制台乱码。
"""

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent import ops as OPS
from agent.evaluate import run_eval
from agent.llm import OllamaLLM
from agent.memory import LongTermMemory, ShortTermMemory

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = OPS.CACHE   # 跟随 AGENT_ROOT/AGENT_CACHE，移植场景直接指向目标代码的数据目录

PRIORITY = ['nbr_support', 'nbr_early_gap', 'first_inf_time', 'frontier',
            'nbr_frontier_ratio', 'time_since_infection', 'kcore', 'pagerank', 'clustering']


def channel_path(name):
    return os.path.join(CACHE, 'ch_%s.npy' % name)


def ensure_channel(name, A, deg, snap):
    p = channel_path(name)
    if os.path.exists(p):
        return p
    t0 = time.time()
    ch = OPS.compute(name, A, deg, snap, None)
    os.makedirs(CACHE, exist_ok=True)
    np.save(p, ch)
    print('   channel %-20s shape=%s  %.1fs  %.1f MB'
          % (name, ch.shape, time.time() - t0, ch.nbytes / 1e6))
    return p


def rule_fallback(short, long_stats):
    tried = short.tried()
    untried = [o for o in PRIORITY if o not in tried]
    if not untried:
        return None
    scored = [(long_stats.get(o, {}).get('mean_delta', -99), o) for o in untried]
    scored.sort(key=lambda x: -x[0])
    if scored[0][0] > -99:
        return scored[0][1]
    return untried[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trials', type=int, default=6)
    ap.add_argument('--model', default=None, help='单模型（兼容旧用法）')
    ap.add_argument('--models', default='qwen3:8b,deepseek-r1:1.5b',
                    help='按优先级排列的本地模型链，前一个失败/解析不出就换下一个')
    ap.add_argument('--folds', type=int, default=4)
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--no-llm', action='store_true', help='rule-based control, no LLM')
    ap.add_argument('--baseline', type=float, default=None, help='reuse a known baseline')
    a = ap.parse_args()

    t_start = time.time()
    print('=== load graph & snapshots ===')
    A, deg, pairs = OPS.load_graph()
    snap = OPS.load_snapshots()
    print('   nodes=%d edges=%d snapshots=%s' % (OPS.N_NODES, len(pairs), snap.shape))

    long_mem = LongTermMemory()
    short_mem = ShortTermMemory()

    llms = []
    if not a.no_llm:
        chain = [a.model] if a.model else [m.strip() for m in a.models.split(',') if m.strip()]
        for m in chain:
            client = OllamaLLM(model=m)
            ok, names = client.available()
            if ok:
                llms.append(client)
                print('   LLM[%d]: %s ready' % (len(llms), m))
            else:
                print('   !! %s not available (installed: %s)' % (m, ', '.join(names)))
        if not llms:
            print('   !! no local model available, fallback to rules')

    cfg = {'folds': a.folds, 'epochs': a.epochs}
    if a.baseline is not None:
        baseline = a.baseline
        print('=== baseline (given): %.4f ===' % baseline)
    elif long_mem.data.get('baseline_cfg') == cfg and long_mem.data.get('baseline') is not None:
        baseline = long_mem.data['baseline']
        print('=== baseline (from memory): %.4f ===' % baseline)
    else:
        print('=== measure baseline (folds=%d epochs=%d) ===' % (a.folds, a.epochs))
        t0 = time.time()
        baseline, scores, _ = run_eval(None, folds=a.folds, epochs=a.epochs)
        print('   baseline F=%.4f  folds=%s  %.0fs'
              % (baseline, [round(s, 4) for s in scores], time.time() - t0))

    model_ops = OPS.describe_all()
    for rnd in range(1, a.trials + 1):
        print('\n--- round %d/%d ---' % (rnd, a.trials))
        name, reason, raw, used_fallback = None, '', '', True
        # 小模型很难遵守"别选已试过的"，所以直接把已试过的算子从候选里剔除
        cands = {k: v for k, v in model_ops.items() if k not in short_mem.tried()}
        if not cands:
            print('   all operators tried, stop.')
            break
        chosen_model = ''
        for client in llms:
            name, reason, raw, used_fallback = client.choose_operator(
                cands, long_mem.all_stats(), set(), baseline)
            if name is not None:
                chosen_model = client.model
                break
            print('   %s output unparsable, try next model. raw=%r' % (client.model, raw[:80]))
        if name is None:
            name = rule_fallback(short_mem, long_mem.all_stats())
            used_fallback = True
        if name is None:
            print('   all operators tried, stop.')
            break

        src = 'rule' if used_fallback else ('llm:' + chosen_model if chosen_model else 'llm')
        reason = reason or ''
        print('   pick: %-20s (%s) %s' % (name, src, reason[:40]))
        if raw:
            print('   llm raw: %r' % raw[:90].replace('\n', ' '))

        p = ensure_channel(name, A, deg, snap)
        t0 = time.time()
        f, scores, _ = run_eval(p, folds=a.folds, epochs=a.epochs)
        delta = f - baseline
        print('   F=%.4f  delta=%+.4f  folds=%s  %.0fs'
              % (f, delta, [round(s, 4) for s in scores], time.time() - t0))

        short_mem.record(name, f, delta)
        long_mem.record(name, delta, baseline,
                        meta={'cfg': cfg, 'folds_F': [round(s, 4) for s in scores]})

    print('\n=== this round (sorted by F) ===')
    print('%-22s %8s %9s' % ('operator', 'F', 'delta'))
    for t in short_mem.summary():
        print('%-22s %8.4f %+9.4f' % (t['op'], t['f'], t['delta']))
    best = short_mem.best()
    if best:
        print('\nbest: %s  F=%.4f (delta=%+.4f)  channel=%s'
              % (best['op'], best['f'], best['delta'], channel_path(best['op'])))

    print('\n=== long-term memory (cumulative) ===')
    for k, v in sorted(long_mem.all_stats().items(), key=lambda kv: -kv[1].get('mean_delta', -9)):
        print('%-22s trials=%d  mean=%+.4f  best=%+.4f'
              % (k, v['trials'], v.get('mean_delta', 0), v.get('best', 0)))

    print('\ntotal %.1fs, LLM calls=%d' % (time.time() - t_start, sum(c.calls for c in llms)))


if __name__ == '__main__':
    main()
