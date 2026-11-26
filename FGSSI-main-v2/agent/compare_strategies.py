# -*- coding: utf-8 -*-
"""P0：在固定预算下比较四种筛选策略（离线回放，不重复训练）。

输入：agent.sweep 产出的表（每个算子单独加入后的 F）。
输出：各策略在预算 B 内"找到的最好算子"的 F 与排名。

策略：
  llm      本地模型逐轮选择（看到长期记忆里的历史 ΔF）
  priority 人工先验顺序（no-llm 规则）
  random   随机选，重复 N 次取均值
  oracle   直接取真实最好的 B 个（上界，不算策略）

注意：预算 B 小于候选数时，"选择能力"才有意义；B=9 时所有策略等价。
"""

import argparse
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent import ops as OPS
from agent.llm import OllamaLLM

PRIORITY = ['first_inf_time', 'nbr_early_gap', 'nbr_support', 'frontier',
            'nbr_frontier_ratio', 'time_since_infection', 'kcore', 'pagerank', 'clustering']


def load_table(path):
    with open(path, 'r', encoding='utf-8') as f:
        t = json.load(f)
    base = t.get('__baseline__', {}).get('f')
    ops = {k: v['f'] for k, v in t.items()
           if not k.startswith('__') and 'f' in v and k in OPS.OPS}
    return base, ops, t


def score(picked, ops_tbl, base):
    return max(ops_tbl[o] for o in picked), max(picked, key=lambda o: ops_tbl[o])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--table', default='data/agent_cache/sweep_4f3e.json')
    ap.add_argument('--budget', type=int, default=3)
    ap.add_argument('--model', default='qwen3:8b')
    ap.add_argument('--repeats', type=int, default=500)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()

    base, ops_tbl, full = load_table(a.table)
    if not ops_tbl:
        raise SystemExit('表里没有可用的算子结果，先跑 agent.sweep')
    names = list(ops_tbl.keys())
    print('baseline=%.4f  candidates=%d  budget=%d' % (base, len(names), a.budget))
    print('--- 单算子表现（4 折 × 3 epoch）---')
    for k in sorted(ops_tbl, key=lambda x: -ops_tbl[x]):
        print('  %-22s %.4f  %+.4f' % (k, ops_tbl[k], ops_tbl[k] - base))
    if '__memory__' in full and 'f' in full['__memory__']:
        mf = full['__memory__']['f']
        print('  %-22s %.4f  %+.4f   <- 神经短时记忆（episode 轨迹 + 门控）'
              % ('[neural memory]', mf, mf - base))

    B = min(a.budget, len(names))
    results = {}

    # ---- oracle ----
    top = sorted(ops_tbl, key=lambda k: -ops_tbl[k])[:B]
    results['oracle'] = {'best_F': max(ops_tbl[o] for o in top), 'picked': top}

    # ---- priority ----
    pr = [o for o in PRIORITY if o in ops_tbl][:B]
    results['priority'] = {'best_F': max(ops_tbl[o] for o in pr), 'picked': pr}

    # ---- ucb (UCB1, 冷启动先探索未试过的) ----
    def ucb_play(budget, c=1.2):
        n = {k: 0 for k in names}
        s = {k: 0.0 for k in names}
        picked = []
        for t in range(1, budget + 1):
            best, best_score = None, -1e9
            for k in names:
                if k in picked:
                    continue
                if n[k] == 0:
                    sc = 1e6 - names.index(k)          # 未试过：按索引顺序优先探索
                else:
                    mu = s[k] / n[k]
                    sc = mu + c * np.sqrt(np.log(t) / n[k])
                if sc > best_score:
                    best, best_score = k, sc
            picked.append(best)
            n[best] += 1
            s[best] += (ops_tbl[best] - base)          # 奖励 = ΔF
        return picked

    ucb_pick = ucb_play(B)
    results['ucb'] = {'best_F': max(ops_tbl[o] for o in ucb_pick), 'picked': ucb_pick}

    # ---- random ----
    rng = random.Random(a.seed)
    bests = []
    for _ in range(a.repeats):
        pick = rng.sample(names, B)
        bests.append(max(ops_tbl[o] for o in pick))
    results['random'] = {'best_F': float(np.mean(bests)), 'std': float(np.std(bests)),
                         'picked': None}

    # ---- llm ----
    try:
        llm = OllamaLLM(a.model)
        ok, avail = llm.available()
        if not ok:
            llm = OllamaLLM('deepseek-r1:1.5b')
            ok, avail = llm.available()
        if not ok:
            raise RuntimeError('no local model available: %s' % avail)
        picked, stats = [], {}
        for rnd in range(B):
            cands = {k: OPS.OPS[k]['desc'] for k in names if k not in picked}
            name, reason, raw, fb = llm.choose_operator(
                cands, stats, set(picked), base)
            if name is None:
                name = next(k for k in PRIORITY if k in cands)
            picked.append(name)
            stats[name] = {'trials': 1, 'mean_delta': ops_tbl[name] - base, 'best': ops_tbl[name] - base}
            print('  [llm] round %d: %-22s %s' % (rnd + 1, name, (reason or '')[:40]))
        results['llm'] = {'best_F': max(ops_tbl[o] for o in picked), 'picked': picked,
                          'model': llm.model, 'calls': llm.calls}
    except Exception as e:
        print('  [llm] 跳过：%s' % e)

    print('\n=== 策略对照（预算 %d，指标：找到的最好算子 F）===' % B)
    print('%-10s %8s  %s' % ('strategy', 'best_F', 'picked'))
    for k in ['oracle', 'llm', 'ucb', 'priority', 'random']:
        if k not in results:
            continue
        r = results[k]
        extra = ''
        if k == 'random':
            extra = '  (mean over %d draws, std=%.4f)' % (a.repeats, r['std'])
        print('%-10s %8.4f  %s%s' % (k, r['best_F'], r.get('picked') or '…', extra))

    out = os.path.join(os.path.dirname(a.table), 'strategy_compare.json')
    with open(out, 'w', encoding='utf-8') as f:
        json.dump({'baseline': base, 'table': ops_tbl, 'results': results}, f,
                  ensure_ascii=False, indent=2)
    print('\nsaved -> %s' % out)


if __name__ == '__main__':
    main()
