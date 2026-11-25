# -*- coding: utf-8 -*-
"""跑一次真实训练评测，解析 F-score。

用子进程调 main.py（它本身是个脚本，不好 import），通过环境变量注入增量通道。
"""

import os
import re
import subprocess
import sys

ROOT = os.environ.get('AGENT_CODE_DIR', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CWD = os.environ.get('AGENT_CWD', ROOT)   # main.py 里的 ./data 是相对工作目录的
# 只取"整折跑完"那一行：Test acc: [N/N (100%)] ... F-score:x.xxxx
# （main.py 每个 batch 都会打印滚动平均值，不能拿来当结果）
F_RE = re.compile(r'Test acc:\s*\[\s*(\d+)/(\d+)\s*\(100%\)\].*?F-score:\s*([0-9]*\.?[0-9]+)')


def run_eval(extra_npy=None, folds=2, epochs=1, timeout=2400, python=None, quiet=True,
             extra_env=None):
    env = os.environ.copy()
    env['FGSSI_FOLDS'] = str(folds)
    env['FGSSI_EPOCHS'] = str(epochs)
    env['FGSSI_FEATURES'] = 'temporal'
    env['PYTHONIOENCODING'] = 'utf-8'
    env.pop('FGSSI_PROFILE', None)
    if extra_env:
        env.update({k: str(v) for k, v in extra_env.items()})
    if extra_npy:
        env['FGSSI_EXTRA_NPY'] = extra_npy
    else:
        env.pop('FGSSI_EXTRA_NPY', None)

    proc = subprocess.run(
        [python or sys.executable, os.path.join(ROOT, 'main.py')],
        cwd=CWD, env=env, timeout=timeout,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    out = proc.stdout.decode('utf-8', errors='replace')
    scores = [float(m.group(3)) for m in F_RE.finditer(out) if m.group(1) == m.group(2)]
    if not scores:
        tail = '\n'.join(out.strip().splitlines()[-15:])
        raise RuntimeError('evaluation produced no F-score (exit=%s)\n%s' % (proc.returncode, tail))
    mean = sum(scores) / len(scores)
    return mean, scores, out
