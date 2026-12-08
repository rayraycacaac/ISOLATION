# -*- coding: utf-8 -*-
"""合并"断点续跑"的多段日志，输出最终 10 折对照表与配对检验。"""
import sys

from analyze_full import parse, mean, std

TF = 'runs_full/tf_10f20e.log'
BASE_PARTS = ['runs_full/base_10f20e.log', 'runs_full/base_10f20e_part2.log']


def merged(paths):
    d = {}
    for p in paths:
        for item in parse(p):
            d[item['fold']] = item['f']     # 同一折以后跑的为准
    return d


def main():
    tf = merged([TF])
    base = merged(BASE_PARTS)

    print('=== TemporalTransformer（%d 折）===' % len(tf))
    for k in sorted(tf):
        print('  fold %2d  %.4f' % (k, tf[k]))
    a = [tf[k] for k in sorted(tf)]
    print('  mean=%.4f  std=%.4f  min=%.4f  max=%.4f' % (mean(a), std(a), min(a), max(a)))

    print('\n=== 基线 GRU+GAT（%d 折）===' % len(base))
    for k in sorted(base):
        print('  fold %2d  %.4f' % (k, base[k]))
    b = [base[k] for k in sorted(base)]
    print('  mean=%.4f  std=%.4f  min=%.4f  max=%.4f' % (mean(b), std(b), min(b), max(b)))

    common = sorted(set(tf) & set(base))
    if common:
        diffs = [tf[k] - base[k] for k in common]
        print('\n=== 逐折配对（Transformer - 基线），%d 折 ===' % len(common))
        for k in common:
            print('  fold %2d  A=%.4f  B=%.4f  diff=%+.4f' % (k, tf[k], base[k], tf[k] - base[k]))
        md, sd = mean(diffs), std(diffs)
        t = md / (sd / len(diffs) ** 0.5) if sd > 0 else float('inf')
        wins = sum(1 for d in diffs if d > 0)
        print('  mean diff=%+.4f  std=%.4f  t=%.2f  A wins %d/%d' % (md, sd, t, wins, len(diffs)))


if __name__ == '__main__':
    main()
