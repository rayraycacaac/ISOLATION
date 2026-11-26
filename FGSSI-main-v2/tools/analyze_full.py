# -*- coding: utf-8 -*-
"""解析完整实验日志，输出逐折 F、均值/标准差、配对比较。

用法：python tools/analyze_full.py runs_full/tf_10f20e.log runs_full/base_10f20e.log
"""
import re
import sys


def _read_text(path):
    """PowerShell 的 `*>` 默认写 UTF-16；这里按 BOM/可解码性自动识别。"""
    raw = open(path, 'rb').read()
    for enc in ('utf-16', 'utf-8-sig', 'utf-8'):
        try:
            text = raw.decode(enc)
        except (UnicodeDecodeError, UnicodeError):
            continue
        if 'FOLD' in text or 'Test acc' in text:
            return text
    return raw.decode('utf-8', errors='replace')


def parse(path):
    folds, cur = [], None
    for line in _read_text(path).splitlines():
        m = re.search(r'FOLD (\d+)/\d+, train (\d+), test (\d+)', line)
        if m:
            cur = {'fold': int(m.group(1))}
            continue
        m = re.search(r'Test acc:\s*\[\s*(\d+)/(\d+)\s*\(100%\)\].*?F-score:\s*([0-9.]+)', line)
        if m and m.group(1) == m.group(2) and cur is not None:
            cur['f'] = float(m.group(3))
            folds.append(cur)
            cur = None
    return folds


def mean(xs):
    return sum(xs) / len(xs) if xs else float('nan')


def std(xs):
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5


def main(paths):
    res = {}
    for p in paths:
        folds = parse(p)
        res[p] = folds
        print('\n=== %s ===' % p)
        if not folds:
            print('  （还没有完成的折）')
            continue
        for d in folds:
            print('  fold %2d  F=%.4f' % (d['fold'], d['f']))
        fs = [d['f'] for d in folds]
        print('  -> n=%d  mean=%.4f  std=%.4f  min=%.4f  max=%.4f'
              % (len(fs), mean(fs), std(fs), min(fs), max(fs)))

    if len(paths) == 2:
        a, b = res[paths[0]], res[paths[1]]
        fa = {d['fold']: d['f'] for d in a}
        fb = {d['fold']: d['f'] for d in b}
        common = sorted(set(fa) & set(fb))
        if common:
            diffs = [fa[k] - fb[k] for k in common]
            print('\n=== paired comparison (A - B), %d folds ===' % len(common))
            for k in common:
                print('  fold %2d  A=%.4f  B=%.4f  diff=%+.4f' % (k, fa[k], fb[k], fa[k] - fb[k]))
            md, sd = mean(diffs), std(diffs)
            t = md / (sd / len(diffs) ** 0.5) if sd > 0 else float('inf')
            wins = sum(1 for d in diffs if d > 0)
            print('  -> mean diff=%+.4f  std=%.4f  t=%.2f  A wins %d/%d'
                  % (md, sd, t, wins, len(diffs)))


if __name__ == '__main__':
    main(sys.argv[1:])
