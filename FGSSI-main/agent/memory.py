# -*- coding: utf-8 -*-
"""智能体的双层记忆。

短期记忆：本轮已经试过的算子与 ΔF（决定"别再试同一个"）。
长期记忆：跨轮次的算子统计（trials / 平均 ΔF / 最好 / 最差），落盘 JSON，
          让下一次运行（甚至换数据集后）还能复用"哪些记忆类特征有用"。
"""

import json
import os
import time

ROOT = os.environ.get('AGENT_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# 按数据集隔离，避免 Facebook 与 Karate 的统计互相污染
_DATASET = os.environ.get('AGENT_DATASET', 'Facebook')
PATH = os.environ.get('AGENT_MEMORY_FILE',
                      os.path.join(ROOT, 'data', 'agent_memory_%s.json' % _DATASET))


class LongTermMemory:
    def __init__(self, path=PATH):
        self.path = path
        self.data = {'operators': {}, 'baseline': None, 'rounds': []}
        if os.path.exists(path):
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    self.data.update(json.load(f))
            except Exception:
                pass

    # ---------------- 读写 ----------------
    def stats(self, name):
        return self.data['operators'].get(name, {})

    def all_stats(self):
        return self.data['operators']

    def record(self, name, delta, baseline, meta=None):
        s = self.data['operators'].setdefault(name, {'trials': 0, 'sum_delta': 0.0, 'best': -9.9, 'worst': 9.9})
        s['trials'] += 1
        s['sum_delta'] += delta
        s['mean_delta'] = s['sum_delta'] / s['trials']
        s['best'] = max(s.get('best', -9.9), delta)
        s['worst'] = min(s.get('worst', 9.9), delta)
        s['last'] = delta
        s['updated'] = time.strftime('%Y-%m-%d %H:%M:%S')
        if meta:
            s.setdefault('notes', []).append(meta)
        self.data['baseline'] = baseline
        self.data['rounds'].append({'t': time.strftime('%Y-%m-%d %H:%M:%S'),
                                    'op': name, 'delta': delta, 'baseline': baseline})
        self.data['rounds'] = self.data['rounds'][-200:]
        self.save()

    def save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, 'w', encoding='utf-8') as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2)


class ShortTermMemory:
    """本轮（一次搜索会话）内的试验记录。"""

    def __init__(self):
        self.trials = []          # [{'op':..., 'delta':..., 'f':...}]

    def tried(self):
        return {t['op'] for t in self.trials}

    def record(self, op, f_score, delta):
        self.trials.append({'op': op, 'f': f_score, 'delta': delta})

    def best(self):
        return max(self.trials, key=lambda t: t['f']) if self.trials else None

    def summary(self):
        return sorted(self.trials, key=lambda t: -t['f'])
